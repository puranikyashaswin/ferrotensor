#![allow(dead_code)]
#![allow(clippy::expect_used, clippy::panic)]
//! Shared fixtures: a tiny randomly initialised Llama-style model directory
//! (config, weights, tokenizer) and a token dataset for the CLI tests.

use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const VOCAB: usize = 64;
pub const HIDDEN: usize = 32;
pub const HEADS: usize = 4;
pub const KV_HEADS: usize = 2;
pub const LAYERS: usize = 2;
pub const FFN: usize = 64;

/// A fresh directory under the system temp dir, removed on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        // The clock can repeat within one process (microsecond ticks on macOS),
        // so a counter keeps parallel tests out of each other's directory.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-cli-{tag}-{}-{nanos}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).expect("create temp dir");
        Self(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Deterministic values in `[-scale, scale)`.
pub fn pseudo_random(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Write `config.json` and `model.safetensors` of a tiny Llama-style model
/// (tied embeddings, grouped-query attention) into `dir`.
pub fn write_tiny_llama(dir: &Path) {
    write_tiny_llama_with_norm(dir, 1.0);
}

/// [`write_tiny_llama`] with every RMSNorm weight set to `norm`. A `norm` past
/// 65,504 sends the activations that feed the projections out of the f16
/// range, which the cooperative-matrix kernels cannot hold.
pub fn write_tiny_llama_with_norm(dir: &Path, norm: f32) {
    let config = serde_json::json!({
        "model_type": "llama",
        "hidden_size": HIDDEN,
        "intermediate_size": FFN,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "num_hidden_layers": LAYERS,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true,
    });
    std::fs::write(dir.join("config.json"), config.to_string()).expect("write config");

    let kv = HIDDEN / HEADS * KV_HEADS;
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut seed = 1;
    // scale 0 means a norm weight: all `norm`, which is 1 for a plain model.
    let mut add = |name: &str, shape: Vec<usize>, scale: f32| {
        let n = shape.iter().product();
        seed += 1;
        let values = if scale == 0.0 {
            vec![norm; n]
        } else {
            pseudo_random(n, seed, scale)
        };
        tensors.push((name.to_string(), shape, values));
    };
    add("model.embed_tokens.weight", vec![VOCAB, HIDDEN], 0.5);
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        add(
            &format!("{p}.self_attn.q_proj.weight"),
            vec![HIDDEN, HIDDEN],
            0.2,
        );
        add(
            &format!("{p}.self_attn.k_proj.weight"),
            vec![kv, HIDDEN],
            0.2,
        );
        add(
            &format!("{p}.self_attn.v_proj.weight"),
            vec![kv, HIDDEN],
            0.2,
        );
        add(
            &format!("{p}.self_attn.o_proj.weight"),
            vec![HIDDEN, HIDDEN],
            0.2,
        );
        add(&format!("{p}.mlp.gate_proj.weight"), vec![FFN, HIDDEN], 0.2);
        add(&format!("{p}.mlp.up_proj.weight"), vec![FFN, HIDDEN], 0.2);
        add(&format!("{p}.mlp.down_proj.weight"), vec![HIDDEN, FFN], 0.2);
        add(&format!("{p}.input_layernorm.weight"), vec![HIDDEN], 0.0);
        add(
            &format!("{p}.post_attention_layernorm.weight"),
            vec![HIDDEN],
            0.0,
        );
    }
    add("model.norm.weight", vec![HIDDEN], 0.0);

    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .into_iter()
        .map(|(n, s, v)| (n, s, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect();
    let views: HashMap<String, safetensors::tensor::TensorView<'_>> = bytes
        .iter()
        .map(|(n, s, b)| {
            (
                n.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), b)
                    .expect("tensor view"),
            )
        })
        .collect();
    let data = safetensors::tensor::serialize(views, &None).expect("serialize");
    std::fs::write(dir.join("model.safetensors"), data).expect("write weights");
}

/// Write a word-level `tokenizer.json` with `VOCAB` entries into `dir`:
/// ids 0..=3 are `<pad>`, `<s>`, `</s>`, `<unk>`; id `n >= 4` is the word `w{n}`.
pub fn write_tiny_tokenizer(dir: &Path) {
    let mut vocab = serde_json::Map::new();
    for (id, tok) in ["<pad>", "<s>", "</s>", "<unk>"].iter().enumerate() {
        vocab.insert((*tok).to_string(), serde_json::json!(id));
    }
    for id in 4..VOCAB {
        vocab.insert(format!("w{id}"), serde_json::json!(id));
    }
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).expect("write tokenizer");
}

/// Write the tokenizer of [`write_tiny_tokenizer`] with the last two ids
/// replaced by the ChatML special tokens `<|im_start|>` (62) and
/// `<|im_end|>` (63).
pub fn write_tiny_chatml_tokenizer(dir: &Path) {
    write_tiny_tokenizer(dir);
    let path = dir.join("tokenizer.json");
    let mut json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read tokenizer"))
            .expect("parse tokenizer");
    let mut added = Vec::new();
    for (id, token) in [(62, "<|im_start|>"), (63, "<|im_end|>")] {
        let vocab = json["model"]["vocab"].as_object_mut().expect("vocab");
        vocab.remove(&format!("w{id}"));
        vocab.insert(token.to_string(), serde_json::json!(id));
        added.push(serde_json::json!({
            "id": id, "content": token, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true
        }));
    }
    json["added_tokens"] = serde_json::Value::Array(added);
    std::fs::write(path, json.to_string()).expect("write tokenizer");
}

/// Write `count` token ids (cycling through 4..VOCAB) as little-endian u32
/// to `path`: a `--task pretrain` dataset.
pub fn write_token_bin(path: &Path, count: usize) {
    let bytes: Vec<u8> = (0..count)
        .flat_map(|i| ((4 + i % (VOCAB - 4)) as u32).to_le_bytes())
        .collect();
    std::fs::write(path, bytes).expect("write tokens");
}

/// A running `ferrotensor serve` on a free port, killed when dropped.
pub struct Server {
    child: std::process::Child,
    /// Where to connect: the loopback address and the port it listens on.
    pub addr: String,
    /// What the server printed to stderr before it listened.
    pub log: String,
    /// Reads all that the server prints to stderr until it ends.
    reader: Option<std::thread::JoinHandle<String>>,
}

impl Server {
    /// Starts `serve` on the tiny model with greedy sampling and an f32 KV
    /// cache, as the `chat` runs it is compared with.
    pub fn start(model: &Path, extra: &[&str]) -> Self {
        Self::start_with(model, extra, |_| {})
    }

    /// [`start`](Self::start) after `set` has changed the command, such as its environment.
    pub fn start_with(model: &Path, extra: &[&str], set: impl FnOnce(&mut Command)) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_ferrotensor"));
        set(&mut command);
        let mut child = command
            .args(["serve", "--port", "0", "--model"])
            .arg(model)
            .args([
                "--temperature",
                "0",
                "--f32-kv-cache",
                "--max-new-tokens",
                "4",
            ])
            .args(extra)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("run the ferrotensor binary");
        let stderr = child.stderr.take().expect("piped stderr");
        let (sender, receiver) = std::sync::mpsc::channel::<Result<(String, String), String>>();
        let reader = std::thread::spawn(move || {
            use std::io::BufRead as _;
            let mut log = String::new();
            let mut sent = false;
            for line in std::io::BufReader::new(stderr).lines() {
                let Ok(line) = line else { break };
                // After it listens, the lines are still read, so that a full
                // pipe never blocks the server.
                if let Some(addr) = line.strip_prefix("listening on http://").filter(|_| !sent) {
                    sent = true;
                    if sender.send(Ok((addr.to_owned(), log.clone()))).is_err() {
                        break;
                    }
                }
                log.push_str(&line);
                log.push('\n');
            }
            if !sent && sender.send(Err(log.clone())).is_err() {
                // Nobody waits any more: the test ended first.
                eprintln!("the server log has no reader");
            }
            log
        });
        let listening = receiver
            .recv_timeout(std::time::Duration::from_secs(300))
            .expect("the server printed neither `listening` nor ended");
        let (addr, log) = listening.unwrap_or_else(|log| panic!("the server ended: {log}"));
        let port = addr.rsplit(':').next().expect("a port").to_owned();
        Self {
            child,
            addr: format!("127.0.0.1:{port}"),
            log,
            reader: Some(reader),
        }
    }

    /// Ends the server and returns all that it printed to stderr.
    pub fn stop(mut self) -> String {
        self.end();
        let reader = self.reader.take().expect("the server ends once");
        reader.join().expect("read the log of the server")
    }

    fn end(&mut self) {
        if let Err(e) = self.child.kill() {
            eprintln!("cannot stop the server: {e}");
        }
        if let Err(e) = self.child.wait() {
            eprintln!("cannot wait for the server: {e}");
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.end();
    }
}

/// Sends one HTTP request and reads the reply to the end of the connection;
/// returns the status code and the body.
pub fn http(addr: &str, request: &str) -> (u16, String) {
    use std::io::Read as _;
    let mut stream = std::net::TcpStream::connect(addr).expect("connect to the server");
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(120)))
        .expect("set a read timeout");
    stream
        .write_all(request.as_bytes())
        .expect("send the request");
    let mut bytes = Vec::new();
    stream.read_to_end(&mut bytes).expect("read the reply");
    let reply = String::from_utf8(bytes).expect("a UTF-8 reply");
    let (head, body) = reply.split_once("\r\n\r\n").expect("a response head");
    let status = head
        .split(' ')
        .nth(1)
        .expect("a status")
        .parse()
        .expect("a status number");
    (status, body.to_owned())
}

/// Posts `body` as JSON; returns the status code and the body of the reply.
pub fn http_post(addr: &str, path: &str, body: &str) -> (u16, String) {
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    http(addr, &request)
}

/// The JSON of a body.
pub fn json_body(body: &str) -> serde_json::Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("not JSON ({e}): {body}"))
}

/// The events of a stream: the JSON of each `data:` line, without the final
/// `[DONE]`, which must be the last line.
pub fn stream_events(body: &str) -> Vec<serde_json::Value> {
    assert!(body.ends_with("data: [DONE]\n\n"), "no [DONE]: {body}");
    body.split("\n\n")
        .filter(|event| !event.is_empty() && *event != "data: [DONE]")
        .map(|event| json_body(event.strip_prefix("data: ").expect("a data line")))
        .collect()
}
