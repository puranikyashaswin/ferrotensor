//! `POST /v1/embeddings` of `serve` for an encoder model.
//!
//! The connection threads parse the request and put it on a queue; the main
//! thread owns the model and embeds one request at a time, as for chat.

use super::{
    field, send_api_error, start_embed_listener, ApiError, ApiResult, JobSocket, ServeArgs,
    WRITE_TIMEOUT,
};
use crate::embed::engine::{EmbedEngine, EmbedError, Embedded, MAX_INPUTS};
use crate::http::{self, Limits, LIMITS};
use crate::{unmet, Result};
use serde_json::{json, Value};
use std::io::{self, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{SyncSender, TrySendError};
use std::time::Instant;

/// The limits of an embeddings server: a body of 16 MiB, since 2,048 texts of
/// a few KB each do not fit the 1 MiB of chat.
pub(super) const EMBED_LIMITS: Limits = Limits {
    body: 16 * 1024 * 1024,
    ..LIMITS
};

/// The most bytes one write call gets, so that the deadline is checked often.
const WRITE_PIECE: usize = 64 * 1024;

/// How the vectors of a reply are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EncodingFormat {
    /// Arrays of numbers.
    Float,
    /// Little-endian `f32` bytes in base64.
    Base64,
}

/// A checked embeddings request.
#[derive(Debug, PartialEq)]
pub(super) struct EmbedRequest {
    pub(super) input: Vec<String>,
    pub(super) format: EncodingFormat,
}

/// An embeddings request that waits for the model, and the connection to
/// answer on.
pub(super) struct EmbedJob {
    pub(super) request: EmbedRequest,
    pub(super) stream: TcpStream,
}

/// Whether `value` is an integer, or a non-empty array of such values at any
/// depth: the shapes with which a client sends token ids.
fn is_token_ids(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.is_i64() || number.is_u64(),
        Value::Array(items) => !items.is_empty() && items.iter().all(is_token_ids),
        _ => false,
    }
}

impl EmbedRequest {
    /// Reads a request body. Unknown fields are ignored, a `null` field counts
    /// as absent, and the value of `model` is not checked.
    ///
    /// # Errors
    /// A 400 error that names the field.
    pub(super) fn parse(body: &[u8], dimensions: usize) -> ApiResult<Self> {
        let value: Value = serde_json::from_slice(body)
            .map_err(|e| ApiError::invalid(format!("the body is not valid JSON: {e}")))?;
        let Some(obj) = value.as_object() else {
            return Err(ApiError::invalid("the body must be a JSON object"));
        };
        let input = match field(obj, "input") {
            Some(value) if is_token_ids(value) => {
                return Err(ApiError::invalid(
                    "input as token ids is not supported: send the texts as strings (some client libraries tokenize first; turn that off)",
                ));
            }
            Some(Value::String(text)) => vec![text.clone()],
            Some(Value::Array(items)) if !items.is_empty() => items
                .iter()
                .map(|item| item.as_str().map(str::to_owned))
                .collect::<Option<Vec<String>>>()
                .ok_or_else(input_shape)?,
            _ => return Err(input_shape()),
        };
        if input.len() > MAX_INPUTS {
            return Err(ApiError::invalid(format!(
                "input holds {} texts; at most {MAX_INPUTS} per request",
                input.len()
            )));
        }
        if let Some(index) = input.iter().position(String::is_empty) {
            return Err(ApiError::invalid(format!("input[{index}] is empty")));
        }
        if field(obj, "model").is_some_and(|model| !model.is_string()) {
            return Err(ApiError::invalid("model must be a string"));
        }
        let format = match field(obj, "encoding_format").map(Value::as_str) {
            None | Some(Some("float")) => EncodingFormat::Float,
            Some(Some("base64")) => EncodingFormat::Base64,
            Some(_) => {
                return Err(ApiError::invalid(
                    "encoding_format must be \"float\" or \"base64\"",
                ))
            }
        };
        if let Some(asked) = field(obj, "dimensions") {
            if asked.as_u64() != u64::try_from(dimensions).ok() {
                return Err(ApiError::invalid(format!(
                    "dimensions must be {dimensions}, the size of this model's vectors; it cannot shorten them"
                )));
            }
        }
        Ok(Self { input, format })
    }
}

fn input_shape() -> ApiError {
    ApiError::invalid("input must be a string or a non-empty array of strings")
}

/// The reply body: one `embedding` object per input, in input order.
pub(super) fn response_json(name: &str, out: &Embedded, format: EncodingFormat) -> Value {
    let data: Vec<Value> = out
        .vectors
        .iter()
        .enumerate()
        .map(|(index, vector)| {
            let embedding = match format {
                EncodingFormat::Float => {
                    Value::Array(vector.iter().map(|&x| Value::from(x)).collect())
                }
                EncodingFormat::Base64 => Value::String(base64_f32(vector)),
            };
            json!({"object": "embedding", "index": index, "embedding": embedding})
        })
        .collect();
    let tokens: usize = out.tokens.iter().sum();
    json!({
        "object": "list",
        "data": data,
        "model": name,
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        "truncated_indices": out.truncated_indices(),
    })
}

/// The little-endian bytes of `vector` in base64, the form the OpenAI client
/// decodes as `float32`.
pub(super) fn base64_f32(vector: &[f32]) -> String {
    let bytes: Vec<u8> = vector.iter().flat_map(|x| x.to_le_bytes()).collect();
    base64(&bytes)
}

/// Standard base64 (RFC 4648, with `=` padding). There is no base64 crate in
/// the dependencies, and this is all the server needs.
fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let byte = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
        let group = (byte(0) << 16) | (byte(1) << 8) | byte(2);
        // A chunk of n bytes gives n + 1 characters, and `=` fills the rest.
        for position in 0..4_usize {
            if position <= chunk.len() {
                let sextet = (group >> (18 - 6 * position)) & 63;
                out.push(char::from(
                    ALPHABET.get(sextet as usize).copied().unwrap_or(b'A'),
                ));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Writes `bytes` in pieces, and fails once `deadline` has passed.
///
/// One `write` call is limited by the socket's write timeout, so a client
/// that takes a few bytes every few seconds would hold the model thread for
/// long; this bounds the whole reply.
fn write_all_by(writer: &mut impl Write, bytes: &[u8], deadline: Instant) -> io::Result<()> {
    for piece in bytes.chunks(WRITE_PIECE) {
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "the client reads too slowly",
            ));
        }
        writer.write_all(piece)?;
    }
    writer.flush()
}

/// Sends a 200 reply with a JSON body.
fn send_embeddings(stream: &mut TcpStream, value: &Value) -> io::Result<()> {
    let body = serde_json::to_vec(value).map_err(io::Error::other)?;
    let mut reply = Vec::with_capacity(body.len() + 256);
    http::write_response(&mut reply, 200, "application/json", &[], &body)?;
    write_all_by(stream, &reply, Instant::now() + WRITE_TIMEOUT)
}

/// Checks a request and puts it on the queue for the model.
pub(super) fn enqueue(
    body: &[u8],
    mut stream: TcpStream,
    sender: &SyncSender<EmbedJob>,
    dimensions: usize,
) -> io::Result<()> {
    let request = match EmbedRequest::parse(body, dimensions) {
        Ok(request) => request,
        Err(error) => return send_api_error(&mut stream, &error),
    };
    match sender.try_send(EmbedJob { request, stream }) {
        Ok(()) => Ok(()),
        Err(TrySendError::Full(mut job)) => send_api_error(
            &mut job.stream,
            &ApiError::new(503, "the server is busy; try again"),
        ),
        Err(TrySendError::Disconnected(mut job)) => send_api_error(
            &mut job.stream,
            &ApiError::new(500, "the server is shutting down"),
        ),
    }
}

/// Answers one job with `embed`.
///
/// # Errors
/// The device error of `embed`, after the client got a 500: the device does
/// not come back, so the server ends.
pub(super) fn answer<F>(embed: F, name: &str, job: EmbedJob) -> Result<()>
where
    F: FnOnce(&[String]) -> std::result::Result<Embedded, EmbedError>,
{
    // A client that left while it waited costs no GPU time.
    let Some(mut socket) = JobSocket::accept(job.stream) else {
        return Ok(());
    };
    let sent = match embed(&job.request.input) {
        Ok(out) => send_embeddings(
            socket.stream_mut(),
            &response_json(name, &out, job.request.format),
        ),
        Err(EmbedError::Input(message)) => {
            send_api_error(socket.stream_mut(), &ApiError::invalid(message))
        }
        Err(EmbedError::Device(error)) => {
            let error = EmbedError::Device(error);
            if let Err(e) =
                send_api_error(socket.stream_mut(), &ApiError::new(500, error.to_string()))
            {
                log::debug!("cannot send the error reply: {e}");
            }
            return Err(error.into());
        }
    };
    if let Err(e) = sent {
        log::debug!("cannot send the reply: {e}");
    }
    Ok(())
}

/// Serves `/v1/embeddings` with the encoder named by `args` until the
/// process ends.
///
/// # Errors
/// Unmet for a flag that is for decoders only; the usual loading errors
/// otherwise; the device error of a request.
pub(super) async fn run(args: ServeArgs, listener: TcpListener) -> Result<()> {
    if args.lora.is_some() {
        return Err(unmet("--lora is for decoder models only"));
    }
    if args.prompt_cache.is_some() {
        return Err(unmet("--prompt-cache is for qwen4_moe models only"));
    }
    if args.qwen4.read_ahead != crate::ReadAheadArg::Off {
        return Err(unmet("--read-ahead is for qwen4_moe models only"));
    }
    let engine = EmbedEngine::load(&args.model, args.encoder).await?;
    let addr = listener.local_addr()?;
    let (_shared, jobs, acceptor) =
        start_embed_listener(listener, engine.name().to_owned(), engine.dimensions())?;
    eprintln!("listening on http://{addr}");
    // The queue has a sender in the listener thread, so this loop runs until
    // the process is stopped.
    while let Ok(job) = jobs.recv() {
        answer(|texts| engine.embed(texts, true), engine.name(), job)?;
    }
    acceptor
        .join()
        .map_err(|_| "the listener thread panicked")?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::serve::REPLY_WRITE_TIMEOUT;
    use std::io::Read;
    use std::net::Shutdown;
    use std::sync::mpsc::sync_channel;
    use std::time::Duration;

    #[test]
    fn base64_matches_the_rfc_4648_strings_and_python_floats() {
        // RFC 4648 section 10, which covers every padding length.
        for (text, expected) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64(text.as_bytes()), expected, "{text:?}");
        }
        // Computed with Python: base64.b64encode(struct.pack("<f", ...)).
        assert_eq!(base64_f32(&[]), "");
        assert_eq!(base64_f32(&[1.0]), "AACAPw==");
        assert_eq!(base64_f32(&[-2.0, 0.5]), "AAAAwAAAAD8=");
        assert_eq!(base64_f32(&[0.1]), "zczMPQ==");
    }

    fn parse(body: &str) -> ApiResult<EmbedRequest> {
        EmbedRequest::parse(body.as_bytes(), 32)
    }

    fn rejected(body: &str) -> String {
        let error = parse(body).unwrap_err();
        assert_eq!(error.status, 400, "{body}");
        error.message
    }

    #[test]
    fn a_request_has_a_string_or_a_list_of_strings() {
        let one = parse(r#"{"input": "hello"}"#).unwrap();
        assert_eq!(one.input, ["hello"]);
        assert_eq!(one.format, EncodingFormat::Float);
        let two = parse(r#"{"input": ["a", "b"], "model": "x", "user": "u", "other": 1}"#).unwrap();
        assert_eq!(two.input, ["a", "b"]);
        // A null field counts as absent.
        let null = parse(r#"{"input": "a", "encoding_format": null, "dimensions": null}"#).unwrap();
        assert_eq!(null.format, EncodingFormat::Float);
        for body in [
            r#"{}"#,
            r#"{"input": null}"#,
            r#"{"input": []}"#,
            r#"{"input": ["a", 3]}"#,
            r#"{"input": {"a": 1}}"#,
            r#"{"input": true}"#,
        ] {
            assert_eq!(
                rejected(body),
                "input must be a string or a non-empty array of strings",
                "{body}"
            );
        }
        assert!(rejected("[1]").contains("must be a JSON object"));
        assert!(rejected("{").contains("not valid JSON"));
        assert_eq!(rejected(r#"{"input": ["a", ""]}"#), "input[1] is empty");
        assert_eq!(rejected(r#"{"input": ""}"#), "input[0] is empty");
    }

    #[test]
    fn token_ids_are_refused_at_any_depth() {
        for body in [
            r#"{"input": [1, 2]}"#,
            r#"{"input": [[1, 2]]}"#,
            r#"{"input": 5}"#,
            r#"{"input": [[[1], [2, 3]]]}"#,
        ] {
            assert!(rejected(body).starts_with("input as token ids is not supported"));
        }
    }

    #[test]
    fn the_most_texts_is_2048() {
        let texts = |n: usize| format!(r#"{{"input": [{}]}}"#, vec![r#""a""#; n].join(","));
        assert_eq!(parse(&texts(2048)).unwrap().input.len(), 2048);
        assert_eq!(
            rejected(&texts(2049)),
            "input holds 2049 texts; at most 2048 per request"
        );
    }

    #[test]
    fn encoding_format_model_and_dimensions_are_checked() {
        let base64 = parse(r#"{"input": "a", "encoding_format": "base64"}"#).unwrap();
        assert_eq!(base64.format, EncodingFormat::Base64);
        let float = parse(r#"{"input": "a", "encoding_format": "float"}"#).unwrap();
        assert_eq!(float.format, EncodingFormat::Float);
        for body in [
            r#"{"input": "a", "encoding_format": "int8"}"#,
            r#"{"input": "a", "encoding_format": 1}"#,
        ] {
            assert_eq!(
                rejected(body),
                "encoding_format must be \"float\" or \"base64\""
            );
        }
        assert_eq!(
            rejected(r#"{"input": "a", "model": 5}"#),
            "model must be a string"
        );
        assert!(parse(r#"{"input": "a", "dimensions": 32}"#).is_ok());
        for asked in ["16", "33", "\"32\"", "32.5"] {
            let message = rejected(&format!(r#"{{"input": "a", "dimensions": {asked}}}"#));
            assert!(
                message.starts_with("dimensions must be 32, the size of this model's vectors"),
                "{asked}: {message}"
            );
        }
    }

    fn embedded() -> Embedded {
        Embedded {
            vectors: vec![vec![1.0, -2.0], vec![0.5, 0.25]],
            tokens: vec![4, 7],
            truncated: vec![false, true],
        }
    }

    #[test]
    fn the_response_lists_every_vector_in_order_with_the_token_count() {
        let out = embedded();
        let float = response_json("tiny", &out, EncodingFormat::Float);
        assert_eq!(float["object"], "list");
        assert_eq!(float["model"], "tiny");
        assert_eq!(
            float["usage"],
            json!({"prompt_tokens": 11, "total_tokens": 11})
        );
        assert_eq!(float["truncated_indices"], json!([1]));
        let data = float["data"].as_array().unwrap();
        assert_eq!(data.len(), 2);
        for (i, item) in data.iter().enumerate() {
            assert_eq!(item["index"], i);
            assert_eq!(item["object"], "embedding");
        }
        assert_eq!(data[0]["embedding"], json!([1.0, -2.0]));
        assert_eq!(data[1]["embedding"], json!([0.5, 0.25]));

        let encoded = response_json("tiny", &out, EncodingFormat::Base64);
        let data = encoded["data"].as_array().unwrap();
        assert_eq!(data[0]["embedding"], "AACAPwAAAMA=");
        for (item, vector) in data.iter().zip(&out.vectors) {
            assert_eq!(item["embedding"], base64_f32(vector));
        }
        assert_eq!(encoded["usage"], float["usage"]);
    }

    #[test]
    fn an_f32_in_the_response_reads_back_as_the_same_f32() {
        let out = Embedded {
            vectors: vec![vec![0.1, -0.333_333_34, 1.0e-7, 16_777_216.0]],
            tokens: vec![3],
            truncated: vec![false],
        };
        let text = serde_json::to_string(&response_json("m", &out, EncodingFormat::Float)).unwrap();
        let back: Value = serde_json::from_str(&text).unwrap();
        let read: Vec<f32> = back["data"][0]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(read, out.vectors[0]);
    }

    /// A job on a connected pair, and the client's end.
    fn job(body: &str) -> (EmbedJob, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let (stream, _) = listener.accept().unwrap();
        let request = EmbedRequest::parse(body.as_bytes(), 2).unwrap();
        (EmbedJob { request, stream }, client)
    }

    fn reply(mut client: TcpStream) -> (u16, Value) {
        let mut bytes = Vec::new();
        client.read_to_end(&mut bytes).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        let (head, body) = text.split_once("\r\n\r\n").unwrap();
        let status = head.split(' ').nth(1).unwrap().parse().unwrap();
        (status, serde_json::from_str(body).unwrap())
    }

    #[test]
    fn answer_sends_the_vectors_and_goes_on() {
        let (job, client) = job(r#"{"input": ["a", "b"]}"#);
        let mut seen = Vec::new();
        let result = answer(
            |texts| {
                seen = texts.to_vec();
                Ok(embedded())
            },
            "tiny",
            job,
        );
        assert!(result.is_ok());
        assert_eq!(seen, ["a", "b"]);
        let (status, body) = reply(client);
        assert_eq!(status, 200);
        assert_eq!(body["data"][1]["embedding"], json!([0.5, 0.25]));
    }

    #[test]
    fn an_input_error_is_a_400_and_the_loop_goes_on() {
        let (job, client) = job(r#"{"input": "a"}"#);
        let result = answer(
            |_| Err(EmbedError::Input("a text of 9 tokens does not fit".into())),
            "tiny",
            job,
        );
        assert!(result.is_ok());
        let (status, body) = reply(client);
        assert_eq!(status, 400);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["message"], "a text of 9 tokens does not fit");
    }

    #[test]
    fn a_device_error_is_a_500_and_ends_the_loop_with_an_error() {
        let (job, client) = job(r#"{"input": "a"}"#);
        let result = answer(
            |_| {
                Err(EmbedError::Device(
                    ferrotensor_graph::EncodeError::Internal("lost".into()),
                ))
            },
            "tiny",
            job,
        );
        assert!(result.is_err());
        let (status, body) = reply(client);
        assert_eq!(status, 500);
        assert_eq!(body["error"]["type"], "server_error");
        assert!(body["error"]["message"].as_str().unwrap().contains("lost"));
    }

    #[test]
    fn a_client_that_left_costs_no_embedding() {
        let (job, client) = job(r#"{"input": "a"}"#);
        client.shutdown(Shutdown::Both).unwrap();
        drop(client);
        let mut called = false;
        let result = answer(
            |_| {
                called = true;
                Ok(embedded())
            },
            "tiny",
            job,
        );
        assert!(result.is_ok());
        assert!(!called);
    }

    #[test]
    fn a_reader_that_never_reads_is_given_up_on_at_the_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut stream, _) = listener.accept().unwrap();
        // One blocked write ends at its own timeout; the deadline ends the loop.
        stream
            .set_write_timeout(Some(Duration::from_secs(1)))
            .unwrap();
        let bytes = vec![0_u8; 32 * 1024 * 1024];
        let start = Instant::now();
        let result = write_all_by(&mut stream, &bytes, start + Duration::from_secs(1));
        assert!(result.is_err());
        assert!(start.elapsed() < REPLY_WRITE_TIMEOUT + Duration::from_secs(1));
    }

    #[test]
    fn enqueue_answers_a_bad_body_and_a_full_queue() {
        let (sender, jobs) = sync_channel(0);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (stream, _) = listener.accept().unwrap();
        enqueue(br#"{"input": []}"#, stream, &sender, 2).unwrap();
        let (status, body) = reply(client);
        assert_eq!(status, 400);
        assert!(body["error"]["message"].as_str().unwrap().contains("input"));
        assert!(jobs.try_recv().is_err());

        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (stream, _) = listener.accept().unwrap();
        enqueue(br#"{"input": "a"}"#, stream, &sender, 2).unwrap();
        let (status, body) = reply(client);
        assert_eq!(status, 503);
        assert_eq!(body["error"]["type"], "server_error");
    }
}
