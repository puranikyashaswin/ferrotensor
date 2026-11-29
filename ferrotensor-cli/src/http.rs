//! The HTTP/1.1 side of `ferrotensor serve`: a bounded request parser and the
//! response writers, on `std::io` alone.
//!
//! Only what the server needs is here: a request line, headers and a body
//! with a `Content-Length`. Every size is limited, every read can time out,
//! and every malformed request is an [`HttpError`], never a panic.

use std::fmt;
use std::io::{self, BufRead, Read, Write};
use std::time::Instant;

/// Size limits of one request.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Bytes of the request line, line end included (longer is 414).
    pub request_line: usize,
    /// Bytes of all header lines together (longer is 431).
    pub headers: usize,
    /// Number of header lines (more is 431).
    pub header_count: usize,
    /// Bytes of the body (longer is 413).
    pub body: usize,
}

/// The limits `serve` uses.
pub const LIMITS: Limits = Limits {
    request_line: 8 * 1024,
    headers: 16 * 1024,
    header_count: 64,
    body: 1024 * 1024,
};

/// A parsed request: the method, the path without its query, the headers the
/// server checks, and the body.
#[derive(Debug)]
pub struct Request {
    /// The method as sent, such as `GET`.
    pub method: String,
    /// The target up to the first `?`.
    pub path: String,
    /// The `Host` header, trimmed; `None` when the request has none.
    pub host: Option<String>,
    /// The `Origin` header, trimmed; `None` when the request has none.
    pub origin: Option<String>,
    /// The `Content-Type` header, trimmed; `None` when the request has none.
    pub content_type: Option<String>,
    /// The bytes after the headers, as many as `Content-Length` said.
    pub body: Vec<u8>,
}

/// Why a request could not be read.
#[derive(Debug)]
pub enum HttpError {
    /// The peer closed the connection before it sent anything.
    Closed,
    /// A read timed out or the request took too long: 408.
    Timeout,
    /// The request is malformed: 400.
    BadRequest(String),
    /// The body has no usable `Content-Length` (or is chunked): 411.
    LengthRequired(String),
    /// The body is over the limit: 413.
    PayloadTooLarge(String),
    /// The request line is over the limit: 414.
    UriTooLong,
    /// The headers are over the limit: 431.
    HeadersTooLarge(String),
    /// An `Expect` value other than `100-continue`: 417.
    ExpectationFailed(String),
    /// A protocol version other than HTTP/1.0 and HTTP/1.1: 505.
    VersionNotSupported(String),
    /// The connection broke: nothing can be sent back.
    Io(io::Error),
}

impl HttpError {
    /// The status to answer with, or `None` when no answer can be sent.
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::Closed | Self::Io(_) => None,
            Self::BadRequest(_) => Some(400),
            Self::Timeout => Some(408),
            Self::LengthRequired(_) => Some(411),
            Self::PayloadTooLarge(_) => Some(413),
            Self::UriTooLong => Some(414),
            Self::ExpectationFailed(_) => Some(417),
            Self::HeadersTooLarge(_) => Some(431),
            Self::VersionNotSupported(_) => Some(505),
        }
    }

    fn from_io(error: io::Error) -> Self {
        match error.kind() {
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => Self::Timeout,
            _ => Self::Io(error),
        }
    }
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Closed => f.write_str("the connection closed before a request arrived"),
            Self::Timeout => f.write_str("the request took too long to arrive"),
            Self::BadRequest(m)
            | Self::LengthRequired(m)
            | Self::PayloadTooLarge(m)
            | Self::HeadersTooLarge(m)
            | Self::ExpectationFailed(m)
            | Self::VersionNotSupported(m) => f.write_str(m),
            Self::UriTooLong => f.write_str("the request line is too long"),
            Self::Io(e) => write!(f, "the connection failed: {e}"),
        }
    }
}

/// A reader that fails with `TimedOut` once `deadline` has passed, so a peer
/// that sends one byte at a time cannot hold a connection open.
pub struct Deadline<R> {
    inner: R,
    deadline: Instant,
}

impl<R> Deadline<R> {
    /// Wraps `inner`; reads fail from `deadline` on.
    pub fn new(inner: R, deadline: Instant) -> Self {
        Self { inner, deadline }
    }
}

impl<R: Read> Read for Deadline<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if Instant::now() >= self.deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "the request took too long",
            ));
        }
        self.inner.read(buf)
    }
}

/// One line of the request head.
enum Line {
    /// The line without its line end.
    Text(String),
    /// The input ended before any byte of the line.
    End,
    /// The line is longer than the limit.
    TooLong,
}

/// Reads one line of at most `limit` bytes, line end included. A bare LF
/// ends a line as well as CRLF.
fn read_line(reader: &mut impl BufRead, limit: usize) -> Result<Line, HttpError> {
    let mut line: Vec<u8> = Vec::new();
    loop {
        let available = match reader.fill_buf() {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(HttpError::from_io(e)),
        };
        if available.is_empty() {
            if line.is_empty() {
                return Ok(Line::End);
            }
            return Err(HttpError::BadRequest(
                "the request ended inside a line".to_string(),
            ));
        }
        let (take, done) = match available.iter().position(|&b| b == b'\n') {
            Some(i) => (i + 1, true),
            None => (available.len(), false),
        };
        if line.len() + take > limit {
            return Ok(Line::TooLong);
        }
        line.extend_from_slice(&available[..take]);
        reader.consume(take);
        if done {
            break;
        }
    }
    line.pop();
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    String::from_utf8(line)
        .map(Line::Text)
        .map_err(|_| HttpError::BadRequest("the request head is not valid UTF-8".to_string()))
}

/// Whether `b` may appear in a header name or a method.
fn is_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)
}

/// Splits a request line into its method and target, checking the version.
fn parse_request_line(line: &str) -> Result<(&str, &str), HttpError> {
    let mut parts = line.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(HttpError::BadRequest("malformed request line".to_string()));
    };
    if method.is_empty() || !method.bytes().all(|b| b.is_ascii_uppercase()) {
        return Err(HttpError::BadRequest(
            "malformed request method".to_string(),
        ));
    }
    if !target.starts_with('/') || target.bytes().any(|b| b <= b' ' || b == 0x7f) {
        return Err(HttpError::BadRequest(
            "malformed request target".to_string(),
        ));
    }
    match version {
        "HTTP/1.1" | "HTTP/1.0" => Ok((method, target)),
        v if v.strip_prefix("HTTP/").is_some_and(|n| {
            let n = n.as_bytes();
            n.len() == 3 && n[0].is_ascii_digit() && n[1] == b'.' && n[2].is_ascii_digit()
        }) =>
        {
            Err(HttpError::VersionNotSupported(format!(
                "{v} is not supported; use HTTP/1.1"
            )))
        }
        _ => Err(HttpError::BadRequest("malformed HTTP version".to_string())),
    }
}

/// A `Content-Length` value.
fn parse_length(value: &str) -> Result<usize, HttpError> {
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(HttpError::BadRequest(
            "Content-Length is not a number".to_string(),
        ));
    }
    value.parse::<usize>().map_err(|_| {
        HttpError::PayloadTooLarge(
            "Content-Length is larger than any body this server reads".into(),
        )
    })
}

/// Stores a header that may appear once; a second one is a 400, because two
/// values leave it open which one a proxy and this server each take.
fn set_once(slot: &mut Option<String>, name: &str, value: &str) -> Result<(), HttpError> {
    if slot.is_some() {
        return Err(HttpError::BadRequest(format!(
            "two {name} headers in one request"
        )));
    }
    *slot = Some(value.to_string());
    Ok(())
}

/// Reads one request from `reader` within `limits`. When the client asked
/// for `Expect: 100-continue` and the body is acceptable, writes the interim
/// reply to `writer` before it reads the body.
///
/// # Errors
/// An [`HttpError`] naming the first limit or rule the request breaks.
pub fn read_request(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
    limits: &Limits,
) -> Result<Request, HttpError> {
    let line = match read_line(reader, limits.request_line)? {
        Line::Text(line) => line,
        Line::End => return Err(HttpError::Closed),
        Line::TooLong => return Err(HttpError::UriTooLong),
    };
    let (method, target) = parse_request_line(&line)?;
    let too_large = || {
        HttpError::HeadersTooLarge(format!(
            "the headers are larger than {} bytes or {} lines",
            limits.headers, limits.header_count
        ))
    };
    let mut content_length: Option<usize> = None;
    let mut transfer_encoding = false;
    let mut expect_continue = false;
    let mut host: Option<String> = None;
    let mut origin: Option<String> = None;
    let mut content_type: Option<String> = None;
    let mut used = 0usize;
    let mut count = 0usize;
    loop {
        let raw = match read_line(reader, limits.headers)? {
            Line::Text(raw) => raw,
            Line::End => {
                return Err(HttpError::BadRequest(
                    "the request ended inside the headers".to_string(),
                ))
            }
            Line::TooLong => return Err(too_large()),
        };
        used += raw.len() + 2;
        if raw.is_empty() {
            break;
        }
        count += 1;
        if used > limits.headers || count > limits.header_count {
            return Err(too_large());
        }
        let Some((name, value)) = raw.split_once(':') else {
            return Err(HttpError::BadRequest("malformed header line".to_string()));
        };
        if name.is_empty() || !name.bytes().all(is_token_byte) {
            return Err(HttpError::BadRequest("malformed header name".to_string()));
        }
        let value = value.trim_matches([' ', '\t']);
        match name.to_ascii_lowercase().as_str() {
            "content-length" => {
                let length = parse_length(value)?;
                if content_length.is_some_and(|earlier| earlier != length) {
                    return Err(HttpError::BadRequest(
                        "two Content-Length headers disagree".to_string(),
                    ));
                }
                content_length = Some(length);
            }
            "transfer-encoding" => transfer_encoding = true,
            "host" => set_once(&mut host, "Host", value)?,
            "origin" => set_once(&mut origin, "Origin", value)?,
            "content-type" => set_once(&mut content_type, "Content-Type", value)?,
            "expect" if value.eq_ignore_ascii_case("100-continue") => expect_continue = true,
            "expect" => {
                return Err(HttpError::ExpectationFailed(format!(
                    "the Expect value {value:?} is not supported"
                )))
            }
            _ => {}
        }
    }
    if transfer_encoding {
        return Err(if content_length.is_some() {
            HttpError::BadRequest("both Transfer-Encoding and Content-Length are set".to_string())
        } else {
            HttpError::LengthRequired(
                "chunked request bodies are not supported; send a Content-Length".to_string(),
            )
        });
    }
    let length = match content_length {
        Some(length) => length,
        None if matches!(method, "POST" | "PUT" | "PATCH") => {
            return Err(HttpError::LengthRequired(
                "a Content-Length header is required".to_string(),
            ))
        }
        None => 0,
    };
    if length > limits.body {
        return Err(HttpError::PayloadTooLarge(format!(
            "the body is {length} bytes; the limit is {} bytes",
            limits.body
        )));
    }
    if length > 0 && expect_continue {
        writer
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .and_then(|()| writer.flush())
            .map_err(HttpError::from_io)?;
    }
    let mut body = Vec::new();
    if length > 0 {
        Read::take(&mut *reader, length as u64)
            .read_to_end(&mut body)
            .map_err(HttpError::from_io)?;
        if body.len() < length {
            return Err(HttpError::BadRequest(
                "the body is shorter than its Content-Length".to_string(),
            ));
        }
    }
    let path = target.split_once('?').map_or(target, |(path, _)| path);
    Ok(Request {
        method: method.to_string(),
        path: path.to_string(),
        host,
        origin,
        content_type,
        body,
    })
}

/// The reason phrase of a status code.
fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Content Too Large",
        414 => "URI Too Long",
        415 => "Unsupported Media Type",
        417 => "Expectation Failed",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Error",
    }
}

/// Writes a whole response with a `Content-Length` and `Connection: close`;
/// `extra` holds more header lines, such as `Allow`.
///
/// # Errors
/// When the connection cannot be written to.
pub fn write_response(
    writer: &mut impl Write,
    status: u16,
    content_type: &str,
    extra: &[(&str, &str)],
    body: &[u8],
) -> io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
        reason(status),
        body.len()
    );
    for (name, value) in extra {
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    writer.write_all(head.as_bytes())?;
    writer.write_all(body)?;
    writer.flush()
}

/// Writes the head of a server-sent events response; the body follows as
/// `data:` events and ends when the connection closes.
///
/// # Errors
/// When the connection cannot be written to.
pub fn write_event_stream_head(writer: &mut impl Write) -> io::Result<()> {
    writer.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
    )?;
    writer.flush()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    fn parse(input: &[u8]) -> Result<Request, HttpError> {
        read_request(&mut BufReader::new(input), &mut Vec::new(), &LIMITS)
    }

    fn post(body: &str) -> String {
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    /// Gives one byte per read, then stops with `end`.
    struct Drip {
        data: Vec<u8>,
        at: usize,
        end: io::ErrorKind,
    }

    impl Read for Drip {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            match (self.data.get(self.at), buf.first_mut()) {
                (Some(&byte), Some(slot)) => {
                    *slot = byte;
                    self.at += 1;
                    Ok(1)
                }
                (None, _) if self.end == io::ErrorKind::UnexpectedEof => Ok(0),
                (None, _) => Err(io::Error::from(self.end)),
                (_, None) => Ok(0),
            }
        }
    }

    fn drip(data: &str, end: io::ErrorKind) -> BufReader<Drip> {
        let drip = Drip {
            data: data.as_bytes().to_vec(),
            at: 0,
            end,
        };
        BufReader::with_capacity(1, drip)
    }

    #[test]
    fn reads_a_get_without_a_body() {
        let r = parse(b"GET /health?x=1 HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        assert_eq!((r.method.as_str(), r.path.as_str()), ("GET", "/health"));
        assert!(r.body.is_empty());
    }

    #[test]
    fn reads_a_post_body_of_exactly_its_length() {
        let text = post("{\"a\":1}");
        let r = parse(format!("{text}EXTRA").as_bytes()).unwrap();
        assert_eq!(r.method, "POST");
        assert_eq!(r.path, "/v1/chat/completions");
        assert_eq!(r.body, b"{\"a\":1}");
    }

    #[test]
    fn the_host_origin_and_content_type_headers_are_kept_trimmed() {
        let r = parse(
            b"POST /p HTTP/1.1\r\nHOST:  localhost:8080 \r\norigin:\thttp://localhost:3000\r\ncontent-TYPE: application/json; charset=utf-8\r\nContent-Length: 0\r\n\r\n",
        )
        .unwrap();
        assert_eq!(r.host.as_deref(), Some("localhost:8080"));
        assert_eq!(r.origin.as_deref(), Some("http://localhost:3000"));
        assert_eq!(
            r.content_type.as_deref(),
            Some("application/json; charset=utf-8")
        );
        let bare = parse(b"GET /health HTTP/1.0\r\n\r\n").unwrap();
        assert!(bare.host.is_none() && bare.origin.is_none() && bare.content_type.is_none());
    }

    #[test]
    fn a_header_sent_twice_is_a_400() {
        for name in ["Host", "Origin", "Content-Type"] {
            let raw = format!("GET /health HTTP/1.1\r\n{name}: a\r\n{name}: a\r\n\r\n");
            let error = parse(raw.as_bytes()).unwrap_err();
            assert_eq!(error.status(), Some(400), "{name}");
            assert!(error.to_string().contains(name), "{error}");
        }
    }

    #[test]
    fn a_bare_lf_and_odd_header_spacing_are_accepted() {
        let r = parse(b"POST /p HTTP/1.0\nconTent-LENGTH:\t 3 \n\nabc").unwrap();
        assert_eq!(r.body, b"abc");
    }

    #[test]
    fn one_byte_reads_give_the_same_request() {
        let text = post("hello world");
        let mut reader = drip(&text, io::ErrorKind::UnexpectedEof);
        let r = read_request(&mut reader, &mut Vec::new(), &LIMITS).unwrap();
        assert_eq!(r.body, b"hello world");
    }

    #[test]
    fn a_stalled_reader_is_a_timeout_in_the_head_and_in_the_body() {
        for (data, kind) in [
            ("GET /health HTTP/1.1\r\nHost:", io::ErrorKind::WouldBlock),
            (
                "POST /p HTTP/1.1\r\nContent-Length: 9\r\n\r\nabc",
                io::ErrorKind::TimedOut,
            ),
        ] {
            let mut reader = drip(data, kind);
            let e = read_request(&mut reader, &mut Vec::new(), &LIMITS).unwrap_err();
            assert!(matches!(e, HttpError::Timeout), "{data:?}: {e:?}");
            assert_eq!(e.status(), Some(408));
        }
    }

    #[test]
    fn a_reader_that_passed_its_deadline_times_out() {
        let late = Deadline::new(&b"GET / HTTP/1.1\r\n\r\n"[..], Instant::now());
        let e = read_request(&mut BufReader::new(late), &mut Vec::new(), &LIMITS).unwrap_err();
        assert!(matches!(e, HttpError::Timeout), "{e:?}");
        let soon = Instant::now() + std::time::Duration::from_secs(60);
        let on_time = Deadline::new(&b"GET / HTTP/1.1\r\n\r\n"[..], soon);
        assert!(read_request(&mut BufReader::new(on_time), &mut Vec::new(), &LIMITS).is_ok());
    }

    #[test]
    fn a_closed_connection_is_not_an_error_to_answer() {
        let e = parse(b"").unwrap_err();
        assert!(matches!(e, HttpError::Closed), "{e:?}");
        assert_eq!(e.status(), None);
    }

    #[test]
    fn a_request_cut_off_inside_a_line_or_the_body_is_a_400() {
        for input in [
            &b"GET /health HT"[..],
            &b"GET /health HTTP/1.1\r\nHost: x"[..],
            &b"GET /health HTTP/1.1\r\nHost: x\r\n"[..],
            &b"POST /p HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc"[..],
        ] {
            let e = parse(input).unwrap_err();
            assert_eq!(e.status(), Some(400), "{input:?}: {e:?}");
        }
    }

    #[test]
    fn a_body_over_the_limit_is_a_413_before_it_is_read() {
        let head = format!(
            "POST /p HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            LIMITS.body + 1
        );
        let e = parse(head.as_bytes()).unwrap_err();
        assert!(matches!(e, HttpError::PayloadTooLarge(_)), "{e:?}");
        assert_eq!(e.status(), Some(413));
        // A body of exactly the limit is read.
        let body = "a".repeat(LIMITS.body);
        assert_eq!(
            parse(post(&body).as_bytes()).unwrap().body.len(),
            LIMITS.body
        );
    }

    #[test]
    fn a_content_length_too_big_for_usize_is_a_413() {
        let e = parse(b"POST /p HTTP/1.1\r\nContent-Length: 99999999999999999999999\r\n\r\n")
            .unwrap_err();
        assert_eq!(e.status(), Some(413), "{e:?}");
    }

    #[test]
    fn a_post_without_content_length_is_a_411() {
        for method in ["POST", "PUT", "PATCH"] {
            let e =
                parse(format!("{method} /p HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes()).unwrap_err();
            assert_eq!(e.status(), Some(411), "{method}: {e:?}");
        }
    }

    #[test]
    fn a_chunked_body_is_a_411_and_chunked_with_a_length_is_a_400() {
        let chunked =
            b"POST /p HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n";
        assert_eq!(parse(chunked).unwrap_err().status(), Some(411));
        let both =
            b"POST /p HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 3\r\n\r\nabc";
        assert_eq!(parse(both).unwrap_err().status(), Some(400));
    }

    #[test]
    fn a_bad_content_length_is_a_400() {
        for value in ["", "abc", "-1", "+3", "1 2", "0x10"] {
            let input = format!("POST /p HTTP/1.1\r\nContent-Length: {value}\r\n\r\n");
            let e = parse(input.as_bytes()).unwrap_err();
            assert_eq!(e.status(), Some(400), "{value:?}: {e:?}");
        }
        let two = b"POST /p HTTP/1.1\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\nabcd";
        assert_eq!(parse(two).unwrap_err().status(), Some(400));
        let same = b"POST /p HTTP/1.1\r\nContent-Length: 3\r\nContent-Length: 3\r\n\r\nabc";
        assert_eq!(parse(same).unwrap().body, b"abc");
    }

    #[test]
    fn bad_request_lines_are_a_400() {
        for line in [
            "",
            "GET",
            "GET /health",
            "GET  /health HTTP/1.1",
            "GET /health HTTP/1.1 extra",
            "get /health HTTP/1.1",
            "GET health HTTP/1.1",
            "GET * HTTP/1.1",
            "GET http://x/health HTTP/1.1",
            "GET /he\u{7f}alth HTTP/1.1",
            "GET /health FTP/1.1",
            "GET /health HTTP/one",
            "\u{1}\u{2}\u{3}",
        ] {
            let e = parse(format!("{line}\r\n\r\n").as_bytes()).unwrap_err();
            assert_eq!(e.status(), Some(400), "{line:?}: {e:?}");
        }
    }

    #[test]
    fn another_http_version_is_a_505() {
        for version in ["HTTP/2.0", "HTTP/0.9", "HTTP/1.2"] {
            let e = parse(format!("GET /health {version}\r\n\r\n").as_bytes()).unwrap_err();
            assert_eq!(e.status(), Some(505), "{version}: {e:?}");
        }
    }

    #[test]
    fn a_request_line_over_the_limit_is_a_414() {
        let long = format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(LIMITS.request_line));
        let e = parse(long.as_bytes()).unwrap_err();
        assert_eq!(e.status(), Some(414), "{e:?}");
        // The limit counts bytes, so a request line that never ends is cut off too.
        let endless = vec![b'a'; 4 * LIMITS.request_line];
        assert_eq!(parse(&endless).unwrap_err().status(), Some(414));
    }

    #[test]
    fn header_limits_are_a_431() {
        let many: String = (0..=LIMITS.header_count)
            .map(|i| format!("X-{i}: v\r\n"))
            .collect();
        let e = parse(format!("GET / HTTP/1.1\r\n{many}\r\n").as_bytes()).unwrap_err();
        assert_eq!(e.status(), Some(431), "{e:?}");

        let few = Limits {
            header_count: 2,
            ..LIMITS
        };
        let input = b"GET / HTTP/1.1\r\nA: 1\r\nB: 2\r\nC: 3\r\n\r\n";
        let e = read_request(&mut BufReader::new(&input[..]), &mut Vec::new(), &few).unwrap_err();
        assert_eq!(e.status(), Some(431), "{e:?}");

        let big = format!(
            "GET / HTTP/1.1\r\nA: {}\r\n\r\n",
            "x".repeat(LIMITS.headers)
        );
        assert_eq!(parse(big.as_bytes()).unwrap_err().status(), Some(431));

        // Many lines that each fit, together over the budget.
        let line = format!("A: {}\r\n", "x".repeat(1000));
        let total = line.repeat(20);
        let e = parse(format!("GET / HTTP/1.1\r\n{total}\r\n").as_bytes()).unwrap_err();
        assert_eq!(e.status(), Some(431), "{e:?}");
    }

    #[test]
    fn bad_header_lines_are_a_400() {
        for header in [
            "NoColon",
            ": value",
            "Bad Name: v",
            " Folded: v",
            "Na\u{1}me: v",
        ] {
            let e = parse(format!("GET / HTTP/1.1\r\n{header}\r\n\r\n").as_bytes()).unwrap_err();
            assert_eq!(e.status(), Some(400), "{header:?}: {e:?}");
        }
        let e = parse(b"GET / HTTP/1.1\r\nX: \xff\xfe\r\n\r\n").unwrap_err();
        assert_eq!(e.status(), Some(400), "{e:?}");
    }

    #[test]
    fn expect_100_continue_is_answered_before_the_body() {
        let input = b"POST /p HTTP/1.1\r\nExpect: 100-Continue\r\nContent-Length: 2\r\n\r\nhi";
        let mut out = Vec::new();
        let r = read_request(&mut BufReader::new(&input[..]), &mut out, &LIMITS).unwrap();
        assert_eq!(r.body, b"hi");
        assert_eq!(out, b"HTTP/1.1 100 Continue\r\n\r\n");

        // Nothing is sent for a body that is refused.
        let big = format!(
            "POST /p HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
            LIMITS.body + 1
        );
        let mut out = Vec::new();
        let e = read_request(&mut BufReader::new(big.as_bytes()), &mut out, &LIMITS).unwrap_err();
        assert_eq!(e.status(), Some(413));
        assert!(out.is_empty());

        let other = b"POST /p HTTP/1.1\r\nExpect: magic\r\nContent-Length: 2\r\n\r\nhi";
        assert_eq!(parse(other).unwrap_err().status(), Some(417));
    }

    #[test]
    fn a_broken_connection_has_no_status() {
        let mut reader = drip("GET / HTTP/1.1\r\nA:", io::ErrorKind::ConnectionReset);
        let e = read_request(&mut reader, &mut Vec::new(), &LIMITS).unwrap_err();
        assert!(matches!(e, HttpError::Io(_)), "{e:?}");
        assert_eq!(e.status(), None);
    }

    #[test]
    fn a_response_has_a_status_line_length_and_close() {
        let mut out = Vec::new();
        write_response(
            &mut out,
            405,
            "application/json",
            &[("Allow", "GET")],
            b"{}",
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(
            text,
            "HTTP/1.1 405 Method Not Allowed\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\nAllow: GET\r\n\r\n{}"
        );
        for status in [
            200, 400, 403, 404, 405, 408, 411, 413, 414, 415, 417, 431, 500, 503, 505,
        ] {
            assert_ne!(reason(status), "Error", "{status}");
        }
    }

    #[test]
    fn an_event_stream_head_has_no_length() {
        let mut out = Cursor::new(Vec::new());
        write_event_stream_head(&mut out).unwrap();
        let text = String::from_utf8(out.into_inner()).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
        assert!(text.contains("Content-Type: text/event-stream\r\n"));
        assert!(!text.contains("Content-Length"));
        assert!(text.ends_with("\r\n\r\n"));
    }
}
