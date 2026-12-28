//! End-to-end HTTP SSE test for `ferrotensor serve` routing Qwen4 through `Floor`.
//!
//! Reads `FERROTENSOR_QWEN4_TINY_FIXTURE` and `FERROTENSOR_QWEN4_DRAFT_FIXTURE`.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

struct ServerGuard {
    child: Child,
    addr: String,
}

impl ServerGuard {
    fn start(model: &Path, extra: &[&str]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
            .args([
                "serve",
                "--model",
                model.to_str().expect("utf8 path"),
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--max-batch",
                "4",
                "--context",
                "512",
                "--cache-gb",
                "0.1",
                "--temperature",
                "0",
                "--max-tokens-cap",
                "8",
                "--f32-kv-cache",
                "--f32-weights",
            ])
            .args(extra)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn ferrotensor serve");

        let stderr = child.stderr.take().expect("stderr");
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let reader = BufReader::new(stderr);
            let mut err_lines = Vec::new();
            let mut listening = false;
            for line in reader.lines().map_while(Result::ok) {
                if let Some(rest) = line.strip_prefix("listening on http://") {
                    listening = true;
                    let _ = tx.send(Ok(rest.trim().to_owned()));
                } else if !listening {
                    err_lines.push(line);
                }
            }
            if !listening {
                let _ = tx.send(Err(format!(
                    "server exited before listening; stderr:\n{}",
                    err_lines.join("\n")
                )));
            }
        });
        let addr = rx
            .recv_timeout(Duration::from_secs(90))
            .expect("server listen timeout")
            .expect("server started");

        // Confirm /health returns 200 before firing chat requests.
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok((status, _)) = http_request(&addr, "GET", "/health", None) {
                if status == 200 {
                    break;
                }
            }
            assert!(Instant::now() < deadline, "/health did not return 200");
            thread::sleep(Duration::from_millis(50));
        }
        Self { child, addr }
    }
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn http_request(
    addr: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> std::io::Result<(u16, String)> {
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes())?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| std::io::Error::other("missing HTTP header separator"))?;
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| std::io::Error::other("missing HTTP status"))?
        .parse()
        .map_err(std::io::Error::other)?;
    Ok((status, body.to_owned()))
}

fn parse_sse(body: &str) -> (String, usize, usize, bool) {
    let mut content = String::new();
    let mut cached = 0usize;
    let mut completion = 0usize;
    let mut done = false;
    for chunk in body.split("\n\n") {
        let Some(data) = chunk.trim().strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            done = true;
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(data).expect("valid SSE JSON");
        if let Some(usage) = val.get("usage") {
            cached = usage["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap_or(0) as usize;
            completion = usage["completion_tokens"].as_u64().unwrap_or(0) as usize;
        }
        if let Some(delta) = val["choices"]
            .get(0)
            .and_then(|c| c["delta"]["content"].as_str())
        {
            content.push_str(delta);
        }
    }
    (content, cached, completion, done)
}

fn check_four_concurrent_requests(label: &str, model_dir: &Path, extra: &[&str]) {
    let server = ServerGuard::start(model_dir, extra);
    // Keep the shared system prompt at or above MIN_BRANCH (256 tokens on the
    // byte-level fixture tokenizer) while staying inside --context 512 so Floor
    // saves a shared branch state that survives four-way state eviction.
    let shared_system = "You are a concise calculator that answers directly. ".repeat(6);
    let users = [
        "Compute 1+1 and reply.",
        "Compute 2+2 and reply.",
        "Compute 3+3 and reply.",
        "Compute 4+4 and reply.",
    ];
    let bodies: Vec<String> = users
        .iter()
        .map(|u| {
            serde_json::json!({
                "messages": [
                    {"role": "system", "content": shared_system},
                    {"role": "user", "content": u}
                ],
                "max_tokens": 6,
                "temperature": 0,
                "stream": true,
                "stream_options": {"include_usage": true}
            })
            .to_string()
        })
        .collect();

    // Sequential reference outputs (also warms shared system prefix cache).
    let mut expected = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        let (status, resp) = http_request(&server.addr, "POST", "/v1/chat/completions", Some(body))
            .expect("single request");
        assert_eq!(status, 200, "{label} single {i}: {resp}");
        let (text, cached, completion, done) = parse_sse(&resp);
        assert!(done, "{label} single {i} missing [DONE]");
        assert!(completion > 0, "{label} single {i} empty completion");
        if i >= 2 {
            assert!(
                cached >= 256,
                "{label} single {i} expected shared branch prefix hit (>= 256), got cached={cached}"
            );
        }
        expected.push(text);
    }

    // Fire all 4 requests concurrently against the same server.
    let concurrent: Vec<(u16, String)> = thread::scope(|scope| {
        let handles: Vec<_> = bodies
            .iter()
            .map(|body| {
                let addr = &server.addr;
                scope.spawn(move || {
                    http_request(addr, "POST", "/v1/chat/completions", Some(body))
                        .expect("concurrent request")
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("join"))
            .collect()
    });

    for (i, ((status, resp), want)) in concurrent.iter().zip(&expected).enumerate() {
        assert_eq!(*status, 200, "{label} concurrent {i}: {resp}");
        let (got, cached, completion, done) = parse_sse(resp);
        assert!(done, "{label} concurrent {i} missing [DONE]");
        assert!(completion > 0, "{label} concurrent {i} empty completion");
        assert!(
            cached >= 256,
            "{label} concurrent {i} expected shared prefix cache hit (>= 256), got cached={cached}"
        );
        assert_eq!(&got, want, "{label} concurrent {i} text mismatch");
    }
    eprintln!("{label}: 4 concurrent SSE requests matched single-request outputs");
}

fn require_fixture(var: &str) -> Option<PathBuf> {
    let required = std::env::var("FERROTENSOR_CI_QWEN4_SUITE").as_deref() == Ok("fast");
    match std::env::var(var) {
        Ok(val) => {
            let trimmed = val.trim();
            assert!(!trimmed.is_empty(), "{var} is set but empty");
            let path = PathBuf::from(trimmed);
            assert!(
                path.exists(),
                "{var} points to missing path {}",
                path.display()
            );
            Some(path)
        }
        Err(_) if required => panic!("CI requires {var} to be set, but it is missing"),
        Err(_) => {
            eprintln!("skipping: {var} is not set");
            None
        }
    }
}

struct TempChatDir(PathBuf);

impl Drop for TempChatDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Copies a tiny Qwen4 fixture directory into a temporary folder with Qwen4
/// chat and tool markers registered in `tokenizer.json` (ids 250..=255) so
/// `ferrotensor serve` can render chat prompts without altering the raw
/// byte-level fixture required by `qwen4_generate`.
fn prepare_chat_fixture(label: &str, src: &Path) -> TempChatDir {
    const TAGS: &[(u64, &str)] = &[
        (250, "</think>"),
        (251, "<think>"),
        (252, "</tool_call>"),
        (253, "<tool_call>"),
        (254, "<|im_start|>"),
        (255, "<|im_end|>"),
    ];
    let dir = std::env::temp_dir().join(format!("ft-serve-qwen4-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp chat fixture dir");
    for file in ["config.json", "model.safetensors"] {
        std::fs::copy(src.join(file), dir.join(file))
            .unwrap_or_else(|e| panic!("copy {file} from {}: {e}", src.display()));
    }
    let tok_src = std::fs::read_to_string(src.join("tokenizer.json")).expect("read tokenizer.json");
    let mut json: serde_json::Value = serde_json::from_str(&tok_src).expect("parse tokenizer.json");
    let vocab = json["model"]["vocab"]
        .as_object_mut()
        .expect("tokenizer model.vocab object");
    vocab.retain(|k, v| {
        let id_clash = v.as_u64().is_some_and(|id| (250..=255).contains(&id));
        let key_clash = TAGS.iter().any(|&(_, tag)| tag == k);
        !id_clash && !key_clash
    });
    let mut added = Vec::with_capacity(TAGS.len());
    for &(id, tag) in TAGS {
        vocab.insert(tag.to_owned(), serde_json::json!(id));
        added.push(serde_json::json!({
            "id": id,
            "content": tag,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    }
    json["added_tokens"] = serde_json::Value::Array(added);
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string_pretty(&json).expect("serialize tokenizer.json"),
    )
    .expect("write tokenizer.json");
    TempChatDir(dir)
}

#[test]
#[ignore = "needs GPU and fixture env vars"]
fn serve_four_concurrent_sse_requests_on_tiny_and_draft() {
    let Some(tiny) = require_fixture("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let Some(draft) = require_fixture("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
        return;
    };
    let tiny_chat = prepare_chat_fixture("tiny", &tiny);
    let draft_chat = prepare_chat_fixture("draft", &draft);
    check_four_concurrent_requests("tiny", &tiny_chat.0, &[]);

    check_four_concurrent_requests("draft", &draft_chat.0, &[]);
    check_four_concurrent_requests("draft_no_draft", &draft_chat.0, &["--no-draft"]);
}
