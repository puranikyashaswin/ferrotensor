//! Loading a checkpoint uploads the same bytes as the original upload path.
//!
//! A tiny Llama-style checkpoint is written in each source dtype (F32, F16,
//! BF16), with tied and with separate `lm_head` weights, and built with f16
//! weights on and off. The GPU contents of `lm_head` and of one linear weight
//! are read back and compared byte for byte with what the original path
//! produced: read as f32, transpose into a second f32 copy, then upload the
//! copy as f32 or convert it to f16 (kept below as a test-only reference).
//! The host copy of the embedding table that the builder hands the model
//! is compared with the table read back from the GPU. A frozen table is
//! stored at the linear weight type (f16 with f16 weights) and is uploaded
//! as f32 again when it becomes trainable; an f16 table a caller marks as
//! trainable by hand is gathered by value, and the optimizer refuses a
//! parameter that still points at the f16 buffer.
//! These tests need a GPU adapter, so they are `#[ignore]`d.

#![allow(clippy::expect_used, clippy::panic)]

use crate::lfm::{Lfm2LayerOp, Lfm2Model};
use crate::model_builder::Lfm2ModelBuilder;
use crate::paged::{CacheLimits, Conversations, Part, Wanted};
use ferrotensor_autograd::{AdamW, Tensor};
use ferrotensor_backend::{ComputeEngine, DType, UnifiedTensor, WgpuContext};
use ferrotensor_loader::{ModelLoader, WeightsContext};
use safetensors::Dtype;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const VOCAB: usize = 13;
const HIDDEN: usize = 8;
const HEADS: usize = 2;
const FFN: usize = 12;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        // The clock can repeat within one process (microsecond ticks on macOS),
        // so a counter keeps parallel tests out of each other's directory.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-graph-{tag}-{}-{nanos}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Deterministic bit patterns: every value class (NaNs with payloads,
/// infinities, subnormals, zeros) turns up among them.
fn random_bits(n: usize, seed: u64) -> Vec<u64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        })
        .collect()
}

/// Raw little-endian bytes of `n` elements of `dtype`, starting with the
/// special values of that format.
fn tensor_bytes(dtype: Dtype, n: usize, seed: u64) -> Vec<u8> {
    let bits = random_bits(n, seed);
    match dtype {
        Dtype::F32 => {
            let edges = [
                0.0f32,
                -0.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(0x7fc1_2345), // NaN with payload
                f32::from_bits(0xff80_0001), // negative signalling NaN
                f32::from_bits(1),           // subnormal
                -f32::from_bits(0x0040_0000),
                65520.0, // overflows f16
                -1e10,
                2f32.powi(-25), // rounds to zero in f16
                f32::MAX,
            ];
            (0..n)
                .map(|i| {
                    edges
                        .get(i)
                        .copied()
                        .unwrap_or(f32::from_bits(bits[i] as u32))
                })
                .flat_map(f32::to_le_bytes)
                .collect()
        }
        Dtype::F16 | Dtype::BF16 => {
            let edges: [u16; 8] = [
                0x0000, 0x8000, 0x7c00, 0xfc00, 0x7e01, 0x0001, 0x7f81, 0xff80,
            ];
            (0..n)
                .map(|i| edges.get(i).copied().unwrap_or(bits[i] as u16))
                .flat_map(u16::to_le_bytes)
                .collect()
        }
        other => panic!("no test data for {other:?}"),
    }
}

/// Writes `config.json` and `model.safetensors` of a one-layer Llama-style
/// model whose weights are stored as `dtype`; `lm_head.weight` is written
/// only when `tied` is false.
fn write_checkpoint(dir: &Path, dtype: Dtype, tied: bool) {
    write_checkpoint_with(dir, dtype, tied, |n, seed| tensor_bytes(dtype, n, seed));
}

/// [`write_checkpoint`] with each tensor's bytes made by `bytes(n, seed)`.
fn write_checkpoint_with(
    dir: &Path,
    dtype: Dtype,
    tied: bool,
    bytes: impl Fn(usize, u64) -> Vec<u8>,
) {
    let config = serde_json::json!({
        "model_type": "llama",
        "hidden_size": HIDDEN,
        "intermediate_size": FFN,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "num_hidden_layers": 1,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": tied,
    });
    std::fs::write(dir.join("config.json"), config.to_string()).expect("write config");

    let mut shapes: Vec<(&str, Vec<usize>)> = vec![
        ("model.embed_tokens.weight", vec![VOCAB, HIDDEN]),
        (
            "model.layers.0.self_attn.q_proj.weight",
            vec![HIDDEN, HIDDEN],
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            vec![HIDDEN, HIDDEN],
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            vec![HIDDEN, HIDDEN],
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            vec![HIDDEN, HIDDEN],
        ),
        ("model.layers.0.mlp.gate_proj.weight", vec![FFN, HIDDEN]),
        ("model.layers.0.mlp.up_proj.weight", vec![FFN, HIDDEN]),
        ("model.layers.0.mlp.down_proj.weight", vec![HIDDEN, FFN]),
        ("model.layers.0.input_layernorm.weight", vec![HIDDEN]),
        (
            "model.layers.0.post_attention_layernorm.weight",
            vec![HIDDEN],
        ),
        ("model.norm.weight", vec![HIDDEN]),
    ];
    if !tied {
        shapes.push(("lm_head.weight", vec![VOCAB, HIDDEN]));
    }
    let data: Vec<(&str, Vec<usize>, Vec<u8>)> = shapes
        .into_iter()
        .enumerate()
        .map(|(i, (name, shape))| {
            let n = shape.iter().product();
            (name, shape, bytes(n, i as u64 + 7))
        })
        .collect();
    let views: HashMap<String, safetensors::tensor::TensorView<'_>> = data
        .iter()
        .map(|(name, shape, bytes)| {
            let view = safetensors::tensor::TensorView::new(dtype, shape.clone(), bytes)
                .expect("tensor view");
            (name.to_string(), view)
        })
        .collect();
    let file = safetensors::tensor::serialize(views, &None).expect("serialize");
    std::fs::write(dir.join("model.safetensors"), file).expect("write weights");
}

/// Little-endian f32 bytes of `n` finite values in `[-0.5, 0.5)`: 4-bit
/// storage rejects NaN and infinities.
fn finite_f32_bytes(n: usize, seed: u64) -> Vec<u8> {
    random_bits(n, seed)
        .into_iter()
        .flat_map(|b| ((b >> 40) as f32 / (1u64 << 24) as f32 - 0.5).to_le_bytes())
        .collect()
}

/// The bytes the builder uploaded for a `[rows, cols]` linear weight before
/// it streamed the conversion: a transposed f32 copy, then its bytes as
/// `UnifiedTensor::new` reads them, or the f16 bytes
/// `UnifiedTensor::from_f32_as_f16` builds from it.
fn old_upload_bytes(values: &[f32], rows: usize, cols: usize, f16: bool) -> Vec<u8> {
    let mut transposed = vec![0.0f32; values.len()];
    for row in 0..rows {
        for col in 0..cols {
            transposed[col * rows + row] = values[row * cols + col];
        }
    }
    if f16 {
        let mut bytes: Vec<u8> = transposed
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        bytes.resize(bytes.len().next_multiple_of(4).max(4), 0);
        bytes
    } else {
        transposed.iter().flat_map(|v| v.to_ne_bytes()).collect()
    }
}

struct Gpu {
    ctx: Arc<WgpuContext>,
    engine: Arc<ComputeEngine>,
}

fn gpu() -> Gpu {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = Arc::new(ComputeEngine::new(&ctx));
    Gpu { ctx, engine }
}

fn build(gpu: &Gpu, dir: &Path, f16: bool) -> (Lfm2Model, WeightsContext) {
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).expect("weights");
    let model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_f16_weights(f16)
        .build()
        .expect("build");
    (model, weights)
}

/// The raw bytes of a GPU tensor.
fn gpu_bytes(ctx: &WgpuContext, t: &UnifiedTensor) -> Vec<u8> {
    let words = pollster::block_on(t.to_vec(ctx)).expect("GPU readback");
    words.iter().flat_map(|w| w.to_ne_bytes()).collect()
}

fn assert_bytes_eq(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{what}: byte length");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        panic!("{what}: first differing byte at {i}");
    }
}

/// The bytes `UnifiedTensor::from_f32_as_f16` uploads for `values`.
fn f16_upload_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes: Vec<u8> = values
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect();
    bytes.resize(bytes.len().next_multiple_of(4).max(4), 0);
    bytes
}

/// `values` rounded to f16 and widened again.
fn through_f16(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|&v| half::f16::from_f32(v).to_f32())
        .collect()
}

/// Equal bit for bit, except that any NaN equals any NaN (f16 keeps no
/// payload that a widened NaN could have).
fn assert_values_eq(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g} is not NaN");
        } else {
            assert_eq!(g.to_bits(), w.to_bits(), "{what}[{i}]: {g} against {w}");
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn uploaded_weights_match_the_old_path_in_every_dtype() {
    let gpu = gpu();
    for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for tied in [true, false] {
            let dir = TempDir::new("upload-bytes");
            write_checkpoint(&dir.0, dtype, tied);
            for f16 in [false, true] {
                let case = format!("{dtype:?}, tied {tied}, f16 weights {f16}");
                let (mut model, weights) = build(&gpu, &dir.0, f16);

                let head_source = if tied {
                    "model.embed_tokens.weight"
                } else {
                    "lm_head.weight"
                };
                let (values, shape) = weights.read_f32_tensor(head_source).expect("read");
                let want = old_upload_bytes(&values, shape[0], shape[1], f16);
                if tied && f16 {
                    // A frozen f16 tied head reads the table it already has.
                    assert!(model.lm_head.transposed, "tied head ({case})");
                    assert!(
                        Arc::ptr_eq(&model.lm_head.weight.data, &model.embed_tokens.data),
                        "the tied head must share the table ({case})"
                    );
                    let got = gpu_bytes(&gpu.ctx, &model.lm_head.weight.data);
                    assert_bytes_eq(
                        &format!("tied head ({case})"),
                        &got,
                        &f16_upload_bytes(&values),
                    );
                    assert_eq!(model.lm_head.weight.data.shape, vec![VOCAB, HIDDEN]);
                    // The copy a trainable head would get is the old upload.
                    model.untie_head().expect("untie");
                } else {
                    assert!(!model.lm_head.transposed, "head ({case})");
                }
                let got = gpu_bytes(&gpu.ctx, &model.lm_head.weight.data);
                assert_bytes_eq(&format!("lm_head ({case})"), &got, &want);
                assert_eq!(model.lm_head.weight.data.shape, vec![HIDDEN, VOCAB]);
                assert_eq!(
                    (model.lm_head.in_features(), model.lm_head.out_features()),
                    (HIDDEN, VOCAB)
                );

                // Every 2-D linear weight of the block: square ones and the
                // wide and tall MLP matrices, whose transposes differ in shape.
                let Lfm2LayerOp::Attention(attn) = &model.layers[0].op else {
                    panic!("layer 0 is not attention");
                };
                let mlp = &model.layers[0].mlp;
                let linears = [
                    ("self_attn.q_proj", &attn.q_proj, [HIDDEN, HIDDEN]),
                    ("self_attn.k_proj", &attn.k_proj, [HIDDEN, HIDDEN]),
                    ("self_attn.v_proj", &attn.v_proj, [HIDDEN, HIDDEN]),
                    ("self_attn.o_proj", &attn.o_proj, [HIDDEN, HIDDEN]),
                    (
                        "mlp.gate_proj",
                        mlp.gate_proj.as_ref().expect("a Llama MLP has a gate"),
                        [HIDDEN, FFN],
                    ),
                    ("mlp.up_proj", &mlp.up_proj, [HIDDEN, FFN]),
                    ("mlp.down_proj", &mlp.down_proj, [FFN, HIDDEN]),
                ];
                for (name, linear, uploaded_shape) in linears {
                    let (values, shape) = weights
                        .read_f32_tensor(&format!("model.layers.0.{name}.weight"))
                        .expect("read");
                    let want = old_upload_bytes(&values, shape[0], shape[1], f16);
                    let got = gpu_bytes(&gpu.ctx, &linear.weight.data);
                    assert_bytes_eq(&format!("{name} ({case})"), &got, &want);
                    assert_eq!(linear.weight.data.shape, uploaded_shape, "{name}");
                    let dtype = if f16 { DType::FP16 } else { DType::FP32 };
                    assert_eq!(linear.weight.data.dtype, dtype, "{name} ({case})");
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn host_embeddings_come_from_the_checkpoint_and_match_the_gpu_table() {
    let gpu = gpu();
    for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let dir = TempDir::new("embed-host");
        write_checkpoint(&dir.0, dtype, true);
        for f16 in [false, true] {
            let (model, weights) = build(&gpu, &dir.0, f16);
            // Filled by the builder, so the first forward pass finds it and
            // does not read the table back from the GPU.
            let host = model
                .host_embeddings()
                .expect("the builder fills the host table");
            let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_ne_bytes()).collect();
            let gpu_table = gpu_bytes(&gpu.ctx, &model.embed_tokens.data);
            let what = format!("embed_host ({dtype:?}, f16 weights {f16})");
            if f16 {
                // The host copy is the f16 upload, widened: the lookup on the
                // host and the gather on the GPU read the same numbers.
                let widened = pollster::block_on(model.embed_tokens.data.to_vec_widened(&gpu.ctx))
                    .expect("GPU readback");
                assert_values_eq(&what, &host, &widened);
                assert_bytes_eq(&what, &gpu_table, &f16_upload_bytes(&host));
                let (table, _) = weights
                    .read_f32_tensor("model.embed_tokens.weight")
                    .expect("read");
                assert_values_eq(&what, &host, &through_f16(&table));
            } else {
                assert_bytes_eq(&what, &host_bytes, &gpu_table);
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_frozen_table_is_stored_at_the_linear_weight_type() {
    let gpu = gpu();
    let dir = TempDir::new("embed-dtype");
    write_checkpoint(&dir.0, Dtype::F32, true);
    for (f16, trainable_base, want) in [
        (true, false, DType::FP16),
        (false, false, DType::FP32),
        (true, true, DType::FP32),
    ] {
        let config = ModelLoader::load_config(dir.0.join("config.json")).expect("config");
        let mut weights = WeightsContext::new();
        weights.load_model_dir(&dir.0).expect("weights");
        let model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
            .with_f16_weights(f16)
            .with_trainable_base(trainable_base)
            .build()
            .expect("build");
        let case = format!("f16 weights {f16}, trainable base {trainable_base}");
        assert_eq!(model.embed_tokens.data.dtype, want, "{case}");
        let element = if want == DType::FP16 { 2 } else { 4 };
        assert_eq!(
            model.embed_tokens.data.size_in_bytes(),
            (VOCAB * HIDDEN * element) as u64,
            "{case}"
        );
        assert_eq!(model.embed_tokens.data.shape, vec![VOCAB, HIDDEN], "{case}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_frozen_f16_table_becomes_f32_when_it_trains() {
    let gpu = gpu();
    for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let dir = TempDir::new("embed-widen");
        write_checkpoint(&dir.0, dtype, true);
        let (model, weights) = build(&gpu, &dir.0, true);
        assert_eq!(model.embed_tokens.data.dtype, DType::FP16);
        let (table, _) = weights
            .read_f32_tensor("model.embed_tokens.weight")
            .expect("read");
        let model = model.with_trainable_embedding(true).expect("widen");
        let case = format!("{dtype:?}");
        assert!(model.embed_tokens.requires_grad, "{case}");
        assert_eq!(model.embed_tokens.data.dtype, DType::FP32, "{case}");
        assert_eq!(model.embed_tokens.data.shape, vec![VOCAB, HIDDEN], "{case}");
        // The host copy of the f16 table, which is the checkpoint rounded to
        // f16: the model keeps the function it computed while frozen.
        let table = through_f16(&table);
        let table_bytes: Vec<u8> = table.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let gpu_table = gpu_bytes(&gpu.ctx, &model.embed_tokens.data);
        assert_bytes_eq(&format!("embed_tokens ({case})"), &gpu_table, &table_bytes);
        assert!(model.host_embeddings().is_none(), "{case}");
        // The tied head still reads the f16 table it had, which is no longer
        // `embed_tokens`; its own copy holds the same values.
        let got = gpu_bytes(&gpu.ctx, &model.lm_head.weight.data);
        assert_bytes_eq(
            &format!("lm_head ({case})"),
            &got,
            &f16_upload_bytes(&table),
        );
        assert!(!Arc::ptr_eq(
            &model.lm_head.weight.data,
            &model.embed_tokens.data
        ));
        let mut model = model;
        model.untie_head().expect("untie");
        let want = old_upload_bytes(&table, VOCAB, HIDDEN, true);
        let got = gpu_bytes(&gpu.ctx, &model.lm_head.weight.data);
        assert_bytes_eq(&format!("untied lm_head ({case})"), &got, &want);
    }
}

/// Values that f16 holds exactly and that are not all alike: multiples of
/// 0.25 from -0.75 to 0.75.
fn exact_f16_bytes(n: usize, _seed: u64) -> Vec<u8> {
    (0..n)
        .flat_map(|i| (0.25 * ((i % 7) as f32 - 3.0)).to_le_bytes())
        .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn a_parameter_taken_before_the_table_widens_is_refused_by_the_optimizer() {
    let gpu = gpu();
    let dir = TempDir::new("embed-stale");
    write_checkpoint_with(&dir.0, Dtype::F32, true, exact_f16_bytes);
    let (model, weights) = build(&gpu, &dir.0, true);
    let (table, _) = weights
        .read_f32_tensor("model.embed_tokens.weight")
        .expect("read");
    // The order the CLI uses, with the other calls swapped: the parameter
    // is taken first, so it points at the f16 buffer.
    let stale = model.named_params()["model.embed_tokens.weight"].clone();
    assert_eq!(stale.data.dtype, DType::FP16);
    let model = model
        .with_trainable_base_weights(|name| name == "model.embed_tokens.weight")
        .expect("trainable");
    assert_eq!(model.embed_tokens.data.dtype, DType::FP32);
    assert_eq!(stale.data.dtype, DType::FP16);

    let ones = vec![1.0; VOCAB * HIDDEN];
    let shape = [VOCAB, HIDDEN];
    *stale.grad.borrow_mut() = Some(UnifiedTensor::new(&gpu.ctx, &ones, &shape));
    let mut optimizer = AdamW::new(gpu.engine.clone(), 0.1);
    let err = optimizer
        .try_step(std::slice::from_ref(&stale))
        .expect_err("an f16 parameter is refused");
    assert!(err.contains("f32 parameters"), "{err}");
    assert!(err.contains("FP16"), "{err}");
    // Nothing was written into the f16 buffer.
    let kept = pollster::block_on(stale.data.to_vec_widened(&gpu.ctx)).expect("GPU readback");
    assert_values_eq("refused table", &kept, &table);

    // The model's own table is f32 and takes the step. The gradient is one
    // everywhere, so the first AdamW step moves each value by lr (0.1) and
    // by the decay lr * weight_decay (0.01) * value.
    let current = model.embed_tokens.clone();
    *current.grad.borrow_mut() = Some(UnifiedTensor::new(&gpu.ctx, &ones, &shape));
    optimizer
        .try_step(std::slice::from_ref(&current))
        .expect("an f32 parameter steps");
    let updated = pollster::block_on(current.data.to_vec(&gpu.ctx)).expect("GPU readback");
    for (i, (got, old)) in updated.iter().zip(&table).enumerate() {
        let want = old - 0.1 * (1.0 + 0.01 * old);
        assert!((got - want).abs() < 1e-5, "[{i}]: {got} against {want}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn an_f16_table_marked_trainable_by_hand_is_gathered_by_value() {
    let gpu = gpu();
    let dir = TempDir::new("embed-by-hand");
    write_checkpoint(&dir.0, Dtype::F32, true);
    let (mut model, weights) = build(&gpu, &dir.0, true);
    let (table, _) = weights
        .read_f32_tensor("model.embed_tokens.weight")
        .expect("read");
    assert_eq!(model.embed_tokens.data.dtype, DType::FP16);
    // `embed_tokens` is public: this sends the lookup to the GPU path, which
    // takes the host path for a table that is not f32.
    model.embed_tokens.requires_grad = true;
    let out = Tensor::embedding_gpu(&model.embed_tokens, &[&[3_u32, 0, 12][..]], &gpu.engine);
    let got = pollster::block_on(out.data.to_vec(&gpu.ctx)).expect("GPU readback");
    let rounded = through_f16(&table);
    let want: Vec<f32> = [3, 0, 12]
        .iter()
        .flat_map(|&id| rounded[id * HIDDEN..(id + 1) * HIDDEN].iter().copied())
        .collect();
    assert_eq!(out.data.shape, vec![1, 3, HIDDEN]);
    assert_values_eq("gathered rows", &got, &want);
}

#[test]
#[ignore = "needs a GPU"]
fn models_assembled_by_hand_still_read_the_table_back_on_first_use() {
    let gpu = gpu();
    for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let dir = TempDir::new("embed-lazy");
        write_checkpoint(&dir.0, dtype, true);
        for f16 in [false, true] {
            let (built, weights) = build(&gpu, &dir.0, f16);
            let (table, _) = weights
                .read_f32_tensor("model.embed_tokens.weight")
                .expect("read");
            // An f16 table read back is the checkpoint rounded to f16.
            let want = if f16 { through_f16(&table) } else { table };
            let model = Lfm2Model::new(
                built.embed_tokens,
                built.embedding_norm,
                built.layers,
                built.norm_f,
                built.lm_head,
            );
            assert!(model.host_embeddings().is_none());
            let _ = model.forward(&gpu.engine, &[1, 2, 3], 0, None, None);
            let host = model.host_embeddings().expect("filled on first use");
            assert_values_eq(&format!("embed_host ({dtype:?}, f16 {f16})"), &host, &want);

            // Made trainable with no host copy, it is widened from the GPU.
            model.clear_host_embeddings();
            let model = model.with_trainable_embedding(true).expect("widen");
            assert_eq!(model.embed_tokens.data.dtype, DType::FP32);
            let widened =
                pollster::block_on(model.embed_tokens.data.to_vec(&gpu.ctx)).expect("GPU readback");
            assert_values_eq(&format!("widened ({dtype:?}, f16 {f16})"), &widened, &want);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn q4_load_keeps_the_tied_head_and_host_table_unquantised_without_the_file() {
    let gpu = gpu();
    let dir = TempDir::new("q4-tied");
    write_checkpoint_with(&dir.0, Dtype::F32, true, finite_f32_bytes);
    let config = ModelLoader::load_config(dir.0.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&dir.0).expect("weights");
    // Read before the build too: the build then reads pages that were
    // released after this read, which must fault them in unchanged.
    let (table, shape) = weights
        .read_f32_tensor("model.embed_tokens.weight")
        .expect("read");
    let model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_f16_weights(true)
        .with_q4_weights(true)
        .build()
        .expect("build");
    // Unmapped and deleted, as the CLI drops the checkpoint once the model
    // is built: nothing below may read the file.
    drop(weights);
    std::fs::remove_file(dir.0.join("model.safetensors")).expect("delete weights");

    // The table is never 4-bit; with f16 weights it is stored as f16.
    assert_eq!(model.embed_tokens.data.dtype, DType::FP16);
    let gpu_table = gpu_bytes(&gpu.ctx, &model.embed_tokens.data);
    assert_bytes_eq("embed_tokens (q4)", &gpu_table, &f16_upload_bytes(&table));
    let host = model
        .host_embeddings()
        .expect("the builder fills the host table");
    // The f16 table, widened.
    assert_values_eq("embed_host (q4)", &host, &through_f16(&table));

    // The tied head follows the f16 setting, never 4-bit.
    assert_eq!(model.lm_head.weight.data.dtype, DType::FP16);
    // The default selection leaves the head out, so it reads the f16 table.
    assert!(model.lm_head.transposed);
    let got = gpu_bytes(&gpu.ctx, &model.lm_head.weight.data);
    assert_bytes_eq("lm_head (q4)", &got, &f16_upload_bytes(&table));
    let mut untied = model;
    untied.untie_head().expect("untie");
    let want = old_upload_bytes(&table, shape[0], shape[1], true);
    let got = gpu_bytes(&gpu.ctx, &untied.lm_head.weight.data);
    assert_bytes_eq("untied lm_head (q4)", &got, &want);
    let model = untied;

    let Lfm2LayerOp::Attention(attn) = &model.layers[0].op else {
        panic!("layer 0 is not attention");
    };
    assert_eq!(attn.q_proj.weight.data.dtype, DType::Q4);

    let logits = model.forward(&gpu.engine, &[1, 2, 3], 0, None, None);
    let values = pollster::block_on(logits.data.to_vec(&gpu.ctx)).expect("GPU readback");
    assert!(!values.is_empty() && values.len().is_multiple_of(VOCAB));
    assert!(values.iter().all(|v| v.is_finite()), "non-finite logits");
}

fn write_safetensors_f32(dir: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
    let raw: Vec<(&str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(name, shape, vals)| {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            (*name, shape.clone(), bytes)
        })
        .collect();
    let views: HashMap<String, safetensors::tensor::TensorView<'_>> = raw
        .iter()
        .map(|(name, shape, bytes)| {
            (
                (*name).to_string(),
                safetensors::tensor::TensorView::new(Dtype::F32, shape.clone(), bytes)
                    .expect("tensor view"),
            )
        })
        .collect();
    let encoded = safetensors::serialize(&views, &None).expect("serialize safetensors");
    std::fs::write(dir.join("model.safetensors"), encoded).expect("write safetensors");
}

fn det_f32(n: usize, seed: u64) -> Vec<f32> {
    random_bits(n, seed)
        .into_iter()
        .map(|b| (((b & 0xffff) as f32) / 65535.0 - 0.5) * 0.4)
        .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn fused_qkv_and_gate_up_checkpoint_matches_split_logits_bit_for_bit() {
    let gpu = gpu();
    let hidden = 8usize;
    let n_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / n_heads;
    let q_out = n_heads * head_dim;
    let kv_out = kv_heads * head_dim;
    let inter = 12usize;

    let embed = det_f32(VOCAB * hidden, 10);
    let q_w = det_f32(q_out * hidden, 11);
    let k_w = det_f32(kv_out * hidden, 12);
    let v_w = det_f32(kv_out * hidden, 13);
    let q_b = det_f32(q_out, 14);
    let k_b = det_f32(kv_out, 15);
    let v_b = det_f32(kv_out, 16);
    let o_w = det_f32(hidden * hidden, 17);
    let gate_w = det_f32(inter * hidden, 18);
    let up_w = det_f32(inter * hidden, 19);
    let gate_b = det_f32(inter, 20);
    let up_b = det_f32(inter, 21);
    let down_w = det_f32(hidden * inter, 22);
    let in_norm = vec![1.0f32; hidden];
    let post_norm = vec![1.0f32; hidden];
    let final_norm = vec![1.0f32; hidden];

    let mut qkv_w = Vec::with_capacity((q_out + 2 * kv_out) * hidden);
    qkv_w.extend_from_slice(&q_w);
    qkv_w.extend_from_slice(&k_w);
    qkv_w.extend_from_slice(&v_w);
    let mut qkv_b = Vec::with_capacity(q_out + 2 * kv_out);
    qkv_b.extend_from_slice(&q_b);
    qkv_b.extend_from_slice(&k_b);
    qkv_b.extend_from_slice(&v_b);

    let mut gate_up_w = Vec::with_capacity(2 * inter * hidden);
    gate_up_w.extend_from_slice(&gate_w);
    gate_up_w.extend_from_slice(&up_w);
    let mut gate_up_b = Vec::with_capacity(2 * inter);
    gate_up_b.extend_from_slice(&gate_b);
    gate_up_b.extend_from_slice(&up_b);

    let split_dir = TempDir::new("split-qkv");
    let fused_dir = TempDir::new("fused-qkv");
    let base_cfg = |model_type: &str| {
        serde_json::json!({
            "model_type": model_type,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_attention_heads": n_heads,
            "num_key_value_heads": kv_heads,
            "num_hidden_layers": 1,
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-5,
            "sliding_window": null,
            "tie_word_embeddings": true,
        })
    };
    std::fs::write(
        split_dir.0.join("config.json"),
        base_cfg("llama").to_string(),
    )
    .expect("write split config");
    std::fs::write(
        fused_dir.0.join("config.json"),
        base_cfg("phi3").to_string(),
    )
    .expect("write fused config");

    write_safetensors_f32(
        &split_dir.0,
        &[
            (
                "model.embed_tokens.weight",
                vec![VOCAB, hidden],
                embed.clone(),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                vec![q_out, hidden],
                q_w,
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                vec![kv_out, hidden],
                k_w,
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                vec![kv_out, hidden],
                v_w,
            ),
            ("model.layers.0.self_attn.q_proj.bias", vec![q_out], q_b),
            ("model.layers.0.self_attn.k_proj.bias", vec![kv_out], k_b),
            ("model.layers.0.self_attn.v_proj.bias", vec![kv_out], v_b),
            (
                "model.layers.0.self_attn.o_proj.weight",
                vec![hidden, hidden],
                o_w.clone(),
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                vec![inter, hidden],
                gate_w,
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                vec![inter, hidden],
                up_w,
            ),
            ("model.layers.0.mlp.gate_proj.bias", vec![inter], gate_b),
            ("model.layers.0.mlp.up_proj.bias", vec![inter], up_b),
            (
                "model.layers.0.mlp.down_proj.weight",
                vec![hidden, inter],
                down_w.clone(),
            ),
            (
                "model.layers.0.input_layernorm.weight",
                vec![hidden],
                in_norm.clone(),
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                vec![hidden],
                post_norm.clone(),
            ),
            ("model.norm.weight", vec![hidden], final_norm.clone()),
        ],
    );
    write_safetensors_f32(
        &fused_dir.0,
        &[
            ("model.embed_tokens.weight", vec![VOCAB, hidden], embed),
            (
                "model.layers.0.self_attn.qkv_proj.weight",
                vec![q_out + 2 * kv_out, hidden],
                qkv_w,
            ),
            (
                "model.layers.0.self_attn.qkv_proj.bias",
                vec![q_out + 2 * kv_out],
                qkv_b,
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                vec![hidden, hidden],
                o_w,
            ),
            (
                "model.layers.0.mlp.gate_up_proj.weight",
                vec![2 * inter, hidden],
                gate_up_w,
            ),
            (
                "model.layers.0.mlp.gate_up_proj.bias",
                vec![2 * inter],
                gate_up_b,
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                vec![hidden, inter],
                down_w,
            ),
            (
                "model.layers.0.input_layernorm.weight",
                vec![hidden],
                in_norm,
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                vec![hidden],
                post_norm,
            ),
            ("model.norm.weight", vec![hidden], final_norm),
        ],
    );

    for f16 in [false, true] {
        let load = |dir: &Path| {
            let cfg = ModelLoader::load_config(dir.join("config.json")).expect("cfg");
            let mut w = WeightsContext::new();
            w.load_model_dir(dir).expect("weights");
            Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
                .with_f16_weights(f16)
                .build()
                .expect("build")
        };
        let split_model = load(&split_dir.0);
        let fused_model = load(&fused_dir.0);
        let a = split_model.forward(&gpu.engine, &[1, 2, 3], 0, None, None);
        let b = fused_model.forward(&gpu.engine, &[1, 2, 3], 0, None, None);
        let va = pollster::block_on(a.data.to_vec(&gpu.ctx)).expect("readback split");
        let vb = pollster::block_on(b.data.to_vec(&gpu.ctx)).expect("readback fused");
        assert_values_eq(&format!("fused vs split (f16={f16})"), &vb, &va);
    }

    // PEFT Phi-3 target names ("qkv_proj", "gate_up_proj") attach LoRA to all split projections.
    let cfg = ModelLoader::load_config(fused_dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&fused_dir.0).expect("weights");
    let lora_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .with_lora(crate::model_builder::LoRaConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: vec!["qkv_proj".into(), "gate_up_proj".into()],
        })
        .build()
        .expect("build with lora");
    let Lfm2LayerOp::Attention(attn) = &lora_model.layers[0].op else {
        panic!("expected attention");
    };
    assert!(attn.q_proj.lora.is_some());
    assert!(attn.k_proj.lora.is_some());
    assert!(attn.v_proj.lora.is_some());
    assert!(lora_model.layers[0]
        .mlp
        .gate_proj
        .as_ref()
        .expect("gate")
        .lora
        .is_some());
    assert!(lora_model.layers[0].mlp.up_proj.lora.is_some());
}

/// The next tokens of two conversations that run side by side, and how many steps failed; a
/// step that fails runs again.
fn two_replies(gpu: &Gpu, model: &Lfm2Model) -> (Vec<Vec<u32>>, usize) {
    let limits = CacheLimits {
        bytes: 1 << 20,
        context: 64,
        chunk: 64,
        dtype: DType::FP32,
        max_states: None,
    };
    let mut cache = Conversations::new(model, &gpu.engine, limits).expect("cache");
    let mut next = [vec![1, 2, 3], vec![4, 5, 6]];
    let mut sequences = next
        .each_ref()
        .map(|prompt| cache.begin(&gpu.engine, prompt, 32).expect("room").sequence);
    let (mut replies, mut failed) = (vec![Vec::new(); 2], 0);
    while replies[0].len() < 16 && failed < 4 {
        let ids = next.iter().zip(&mut sequences);
        let mut parts: Vec<Part<'_>> = ids
            .map(|(ids, sequence)| Part {
                sequence,
                ids,
                logits: Wanted::Last,
            })
            .collect();
        let ran = gpu.ctx.catch_faults(|| {
            let logits = cache.run(model, &gpu.engine, &mut parts)?.ok_or("logits")?;
            pollster::block_on(logits.data.to_vec(&gpu.ctx)).map_err(|e| e.to_string())
        });
        let Ok(Ok(logits)) = ran else {
            gpu.ctx.pool.clear();
            failed += 1;
            continue;
        };
        for (i, row) in logits.chunks(VOCAB).enumerate() {
            cache.advance(&mut sequences[i], &next[i]).expect("ran");
            let best = (0..VOCAB).max_by(|&a, &b| row[a].total_cmp(&row[b]));
            next[i] = vec![best.expect("a token") as u32];
            replies[i].push(next[i][0]);
        }
    }
    (replies, failed)
}

/// The copies are kept, so they must not go to the GPU with a step that it may drop.
#[test]
#[ignore = "needs a GPU"]
fn copies_of_joined_weights_outlive_the_step_that_made_them() {
    let (gpu, dir) = (gpu(), TempDir::new("lost_copies"));
    write_checkpoint_with(&dir.0, Dtype::F32, true, finite_f32_bytes);
    let model = || {
        let (mut model, _weights) = build(&gpu, &dir.0, true);
        assert_eq!(model.enable_fused_decode(&gpu.engine), Ok((1, 1)));
        model
    };
    let (replies, _) = two_replies(&gpu, &model());
    let (ctx, model) = (&gpu.ctx, model());
    let step = ctx.catch_faults(|| {
        let Lfm2LayerOp::Attention(attention) = &model.layers[0].op else {
            panic!("expected attention");
        };
        let copies = attention.fused.decode.try_restored(ctx);
        assert!(copies.expect("copies").is_some());
        let too_large = ctx.device.limits().max_buffer_size as usize / 4 + 1024;
        let refused = UnifiedTensor::empty_unpooled(ctx, &[too_large], DType::FP32);
        let out = UnifiedTensor::empty(ctx, &[1]);
        ctx.copy_buffer_range(refused.buffer(), 0, out.buffer(), 0, 4);
        ctx.flush();
    });
    assert!(step.is_err());
    assert_eq!(two_replies(&gpu, &model), (replies, 0));
}

#[test]
#[ignore = "needs a GPU"]
fn copies_of_joined_weights_that_are_refused_are_made_again() {
    let (gpu, dir) = (gpu(), TempDir::new("refused_copies"));
    write_checkpoint_with(&dir.0, Dtype::F32, true, finite_f32_bytes);
    let model = || {
        let (mut model, _weights) = build(&gpu, &dir.0, true);
        assert_eq!(model.enable_fused_decode(&gpu.engine), Ok((1, 1)));
        model
    };
    let (replies, _) = two_replies(&gpu, &model());
    let refused = model();
    let Lfm2LayerOp::Attention(attention) = &refused.layers[0].op else {
        panic!("a layer without attention");
    };
    attention.fused.decode.refuse_copy.set(true);
    assert_eq!(two_replies(&gpu, &refused), (replies, 1));
}

#[test]
#[ignore = "needs a GPU"]
fn geglu_gated_mlp_forward_and_backward_match_f64_reference() {
    let gpu = gpu();
    let dir = TempDir::new("geglu");
    let config = serde_json::json!({
        "model_type": "llama",
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": HIDDEN,
        "intermediate_size": FFN,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "num_hidden_layers": 1,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": true,
    });
    std::fs::write(dir.0.join("config.json"), config.to_string()).expect("config");

    let gate_w = det_f32(FFN * HIDDEN, 31);
    let up_w = det_f32(FFN * HIDDEN, 32);
    let down_w = det_f32(HIDDEN * FFN, 33);
    write_safetensors_f32(
        &dir.0,
        &[
            (
                "model.embed_tokens.weight",
                vec![VOCAB, HIDDEN],
                det_f32(VOCAB * HIDDEN, 30),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                vec![HIDDEN, HIDDEN],
                det_f32(HIDDEN * HIDDEN, 34),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                vec![HIDDEN, HIDDEN],
                det_f32(HIDDEN * HIDDEN, 35),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                vec![HIDDEN, HIDDEN],
                det_f32(HIDDEN * HIDDEN, 36),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                vec![HIDDEN, HIDDEN],
                det_f32(HIDDEN * HIDDEN, 37),
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                vec![FFN, HIDDEN],
                gate_w.clone(),
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                vec![FFN, HIDDEN],
                up_w.clone(),
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                vec![HIDDEN, FFN],
                down_w.clone(),
            ),
            (
                "model.layers.0.input_layernorm.weight",
                vec![HIDDEN],
                vec![1.0f32; HIDDEN],
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                vec![HIDDEN],
                vec![1.0f32; HIDDEN],
            ),
            ("model.norm.weight", vec![HIDDEN], vec![1.0f32; HIDDEN]),
        ],
    );

    let cfg = ModelLoader::load_config(dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&dir.0).expect("weights");
    let mut model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .with_trainable_base(true)
        .build()
        .expect("build geglu");
    assert_eq!(model.layers[0].mlp.act, crate::family::Act::GeluTanh);
    // SiLU-specific fused decode must refuse non-SiLU MLPs cleanly.
    assert!(!model.layers[0]
        .mlp
        .enable_fused_decode(&gpu.ctx, &gpu.engine)
        .expect("fuse decode check"));

    let x_vals = det_f32(2 * HIDDEN, 40);
    let x = Tensor::new(
        gpu.ctx.clone(),
        UnifiedTensor::new(&gpu.ctx, &x_vals, &[2, HIDDEN]),
    );
    let y = model.layers[0].mlp.forward(&gpu.engine, &x);
    let got = pollster::block_on(y.data.to_vec(&gpu.ctx)).expect("readback y");

    // f64 reference: down(gelu_tanh(x @ gate^T) * (x @ up^T))
    let c = (2.0f64 / std::f64::consts::PI).sqrt();
    let mut want = vec![0.0f64; 2 * HIDDEN];
    for r in 0..2 {
        let mut h = [0.0f64; FFN];
        for j in 0..FFN {
            let mut g = 0.0f64;
            let mut u = 0.0f64;
            for k in 0..HIDDEN {
                let xv = f64::from(x_vals[r * HIDDEN + k]);
                g += xv * f64::from(gate_w[j * HIDDEN + k]);
                u += xv * f64::from(up_w[j * HIDDEN + k]);
            }
            let gelu = 0.5 * g * (1.0 + (c * (g + 0.044715 * g * g * g)).tanh());
            h[j] = gelu * u;
        }
        for o in 0..HIDDEN {
            let mut s = 0.0f64;
            for j in 0..FFN {
                s += h[j] * f64::from(down_w[o * FFN + j]);
            }
            want[r * HIDDEN + o] = s;
        }
    }
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        let err = (f64::from(g) - w).abs();
        assert!(err < 1e-5, "geglu[{i}] got {g}, want {w}, err {err}");
    }

    // Backward produces finite non-zero gradients for gate, up and down weights.
    y.backward(&gpu.engine);
    let mlp = &model.layers[0].mlp;
    for (label, param) in [
        ("gate_proj", &mlp.gate_proj.as_ref().expect("gate").weight),
        ("up_proj", &mlp.up_proj.weight),
        ("down_proj", &mlp.down_proj.weight),
    ] {
        let grad_ref = param.grad.borrow();
        let grad = grad_ref.as_ref().expect(label);
        let vals = pollster::block_on(grad.to_vec(&gpu.ctx)).expect("readback grad");
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "{label} non-finite grad"
        );
        assert!(vals.iter().any(|v| v.abs() > 1e-7), "{label} all-zero grad");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn pre_quantized_checkpoints_are_rejected_early_with_clear_message() {
    let gpu = gpu();
    let weights = WeightsContext::new();
    let base = r#""model_type":"llama","hidden_size":8,"intermediate_size":12,"num_attention_heads":2,"num_hidden_layers":1,"vocab_size":13"#;
    for extra in [
        r#""quantization":{"group_size":64,"bits":4}"#,
        r#""quantization_config":{"quant_method":"gptq","bits":4,"group_size":-1}"#,
        r#""quantization_config":{"quant_method":"awq","bits":4,"group_size":128}"#,
        r#""quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true}"#,
    ] {
        let json = format!("{{{base},{extra}}}");
        let cfg = ModelLoader::config_from_bytes(Path::new("config.json"), json.as_bytes())
            .expect("parse pre-quantized config");
        let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, cfg)
            .build()
            .err()
            .expect("pre-quantized config must fail");
        let msg = err.to_string();
        assert!(msg.contains("already quantized"), "{extra}: {msg}");
        assert!(msg.contains("F16 or BF16"), "{extra}: {msg}");
    }
}

/// A vocab_size other than the rows of the token table, or of a separate
/// `lm_head`, ends the load with both numbers. One more panicked in the
/// forward and one fewer gave wrong text.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_vocab_size_that_does_not_fit_the_weights_is_refused() {
    let gpu = gpu();
    for (tied, vocab, tensor) in [
        (true, VOCAB + 1, "model.embed_tokens.weight"),
        (true, VOCAB - 1, "model.embed_tokens.weight"),
        (false, VOCAB + 3, "model.embed_tokens.weight"),
    ] {
        let dir = TempDir::new("vocab-rows");
        write_checkpoint(&dir.0, Dtype::F32, tied);
        let path = dir.0.join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read config")).expect("json");
        config["vocab_size"] = vocab.into();
        std::fs::write(&path, config.to_string()).expect("write config");
        let config = ModelLoader::load_config(&path).expect("config");
        let mut weights = WeightsContext::new();
        weights.load_model_dir(&dir.0).expect("weights");
        let error = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
            .build()
            .err()
            .expect("the vocab_size does not fit")
            .to_string();
        let numbers =
            format!("{VOCAB} rows, one per token, but config.json gives vocab_size {vocab}");
        assert!(
            error.contains(tensor) && error.contains(&numbers),
            "{error}"
        );
    }

    // A separate head with fewer rows than the table.
    let dir = TempDir::new("vocab-rows-head");
    write_checkpoint(&dir.0, Dtype::F32, false);
    let file = dir.0.join("model.safetensors");
    let bytes = std::fs::read(&file).expect("read weights");
    let stored = safetensors::SafeTensors::deserialize(&bytes).expect("parse weights");
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = stored
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            let values: Vec<f32> = view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            (name, view.shape().to_vec(), values)
        })
        .collect();
    for (name, shape, values) in &mut tensors {
        if name == "lm_head.weight" {
            shape[0] = VOCAB - 2;
            values.truncate((VOCAB - 2) * HIDDEN);
        }
    }
    let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
        .collect();
    write_safetensors_f32(&dir.0, &borrowed);
    let config = ModelLoader::load_config(dir.0.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&dir.0).expect("weights");
    let error = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build()
        .err()
        .expect("the head does not fit")
        .to_string();
    let numbers = format!(
        "lm_head) has {} rows, one per token, but config.json gives vocab_size {VOCAB}",
        VOCAB - 2
    );
    assert!(error.contains(&numbers), "{error}");
}

#[test]
#[ignore = "needs a GPU"]
fn every_model_offered_by_download_model_script_passes_model_builder() {
    let script_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("scripts")
        .join("download_model.sh");
    let script = std::fs::read_to_string(&script_path).expect("read download_model.sh");
    let offered: Vec<&str> = script
        .lines()
        .filter_map(|line| {
            let name = line.trim().strip_suffix(')')?;
            (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric())).then_some(name)
        })
        .collect();
    assert!(!offered.is_empty());

    let gpu = gpu();
    for model in offered {
        let dir = TempDir::new(&format!("download-script-{model}"));
        match model {
            "tinyllama" => write_checkpoint(&dir.0, Dtype::F16, false),
            other => panic!("unhandled model in scripts/download_model.sh: {other}"),
        }
        let cfg = ModelLoader::load_config(dir.0.join("config.json")).expect("config");
        let mut w = WeightsContext::new();
        w.load_model_dir(&dir.0).expect("weights");
        let _built = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
            .build()
            .expect("offered model must build");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn opt_checkpoint_loads_with_prefix_offset_biases_and_lora() {
    let gpu = gpu();
    let max_pos = 16usize;
    let offset = crate::family::OPT_POSITION_OFFSET;

    for (prefix, tied) in [("model.", true), ("", false)] {
        let dir = TempDir::new(&format!("opt-load-{tied}"));
        let config = serde_json::json!({
            "model_type": "opt",
            "hidden_size": HIDDEN,
            "ffn_dim": FFN,
            "num_attention_heads": HEADS,
            "num_hidden_layers": 1,
            "max_position_embeddings": max_pos,
            "vocab_size": VOCAB,
            "activation_function": "relu",
            "do_layer_norm_before": true,
            "enable_bias": true,
            "layer_norm_elementwise_affine": true,
            "_remove_final_layer_norm": false,
            "word_embed_proj_dim": HIDDEN,
            "layerdrop": 0.0,
            "tie_word_embeddings": tied,
        });
        std::fs::write(dir.0.join("config.json"), config.to_string()).expect("config");

        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                format!("{prefix}decoder.embed_tokens.weight"),
                vec![VOCAB, HIDDEN],
                det_f32(VOCAB * HIDDEN, 1),
            ),
            (
                format!("{prefix}decoder.embed_positions.weight"),
                vec![max_pos + offset, HIDDEN],
                det_f32((max_pos + offset) * HIDDEN, 2),
            ),
            (
                format!("{prefix}decoder.final_layer_norm.weight"),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ),
            (
                format!("{prefix}decoder.final_layer_norm.bias"),
                vec![HIDDEN],
                vec![0.0; HIDDEN],
            ),
            (
                format!("{prefix}decoder.layers.0.self_attn_layer_norm.weight"),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ),
            (
                format!("{prefix}decoder.layers.0.self_attn_layer_norm.bias"),
                vec![HIDDEN],
                vec![0.0; HIDDEN],
            ),
            (
                format!("{prefix}decoder.layers.0.final_layer_norm.weight"),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ),
            (
                format!("{prefix}decoder.layers.0.final_layer_norm.bias"),
                vec![HIDDEN],
                vec![0.0; HIDDEN],
            ),
        ];
        for (i, name) in ["q_proj", "k_proj", "v_proj", "out_proj"]
            .into_iter()
            .enumerate()
        {
            let seed = 10 + i as u64;
            tensors.push((
                format!("{prefix}decoder.layers.0.self_attn.{name}.weight"),
                vec![HIDDEN, HIDDEN],
                det_f32(HIDDEN * HIDDEN, seed),
            ));
            tensors.push((
                format!("{prefix}decoder.layers.0.self_attn.{name}.bias"),
                vec![HIDDEN],
                det_f32(HIDDEN, seed + 20),
            ));
        }
        tensors.push((
            format!("{prefix}decoder.layers.0.fc1.weight"),
            vec![FFN, HIDDEN],
            det_f32(FFN * HIDDEN, 40),
        ));
        tensors.push((
            format!("{prefix}decoder.layers.0.fc1.bias"),
            vec![FFN],
            det_f32(FFN, 41),
        ));
        tensors.push((
            format!("{prefix}decoder.layers.0.fc2.weight"),
            vec![HIDDEN, FFN],
            det_f32(HIDDEN * FFN, 42),
        ));
        tensors.push((
            format!("{prefix}decoder.layers.0.fc2.bias"),
            vec![HIDDEN],
            det_f32(HIDDEN, 43),
        ));
        if !tied {
            tensors.push((
                "lm_head.weight".to_string(),
                vec![VOCAB, HIDDEN],
                det_f32(VOCAB * HIDDEN, 50),
            ));
        }
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        write_safetensors_f32(&dir.0, &borrowed);

        let cfg = ModelLoader::load_config(dir.0.join("config.json")).expect("cfg");
        let mut w = WeightsContext::new();
        w.load_model_dir(&dir.0).expect("weights");
        let mut model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
            .with_lora(crate::model_builder::LoRaConfig {
                rank: 2,
                alpha: 4.0,
                target_modules: ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
                    .into_iter()
                    .map(String::from)
                    .collect(),
            })
            .build()
            .expect("build opt");

        assert_eq!(model.architecture(), crate::family::Architecture::Opt);
        assert_eq!(model.embed_positions_offset, offset);
        assert_eq!(
            model
                .embed_positions
                .as_ref()
                .expect("positions")
                .data
                .shape,
            [max_pos + offset, HIDDEN]
        );
        assert!(!model.supports_token_buffer(&gpu.engine));
        assert_eq!(
            model
                .enable_fused_decode(&gpu.engine)
                .expect("fused decode"),
            (0, 0)
        );
        assert_eq!(
            model
                .enable_fused_projections(&gpu.engine, crate::FusedMode::Force)
                .expect("fused proj"),
            0
        );
        let Lfm2LayerOp::Attention(attn) = &model.layers[0].op else {
            panic!("expected attention");
        };
        assert!(!attn.rope);
        for lin in [&attn.q_proj, &attn.k_proj, &attn.v_proj, &attn.o_proj] {
            assert!(lin.bias.is_some());
            assert!(lin.lora.is_some());
        }
        assert!(model.layers[0].mlp.gate_proj.is_none());
        assert_eq!(model.layers[0].mlp.act, crate::family::Act::Relu);
        assert!(model.layers[0].mlp.up_proj.bias.is_some());
        assert!(model.layers[0].mlp.up_proj.lora.is_some());
        assert!(model.layers[0].mlp.down_proj.bias.is_some());
        assert!(model.layers[0].mlp.down_proj.lora.is_some());
        let lora_names = model.named_lora_params();
        assert_eq!(lora_names.len(), 12);
        assert!(lora_names.contains_key("model.layers.0.fc1.lora_A.weight"));
        assert!(lora_names.contains_key("model.layers.0.fc2.lora_B.weight"));
        assert!(lora_names.contains_key("model.layers.0.self_attn.out_proj.lora_A.weight"));

        // Forward with offset 2 differs from offset 0.
        let logits_with = model.forward(&gpu.engine, &[1, 2, 3], 0, None, None);
        let vals_with = pollster::block_on(logits_with.data.to_vec(&gpu.ctx)).expect("readback");
        assert!(vals_with.iter().all(|v| v.is_finite()));
        model.embed_positions_offset = 0;
        let logits_without = model.forward(&gpu.engine, &[1, 2, 3], 0, None, None);
        let vals_without =
            pollster::block_on(logits_without.data.to_vec(&gpu.ctx)).expect("readback");
        let max_diff = vals_with
            .iter()
            .zip(&vals_without)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "offset 2 must change logits: max_diff={max_diff}"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn gpt_neox_checkpoint_loads_heads_partial_rope_and_parallel_residual() {
    let gpu = gpu();
    for (prefix, head_name, parallel) in [
        ("gpt_neox.", "embed_out.weight", true),
        ("", "lm_head.weight", false),
    ] {
        let dir = TempDir::new(&format!("gpt-neox-load-{parallel}"));
        let config = serde_json::json!({
            "model_type": "gpt_neox",
            "hidden_size": HIDDEN,
            "intermediate_size": FFN,
            "num_attention_heads": HEADS,
            "num_hidden_layers": 1,
            "max_position_embeddings": 32,
            "vocab_size": VOCAB,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-5,
            "rotary_pct": 0.5,
            "rotary_emb_base": 10000.0,
            "use_parallel_residual": parallel,
            "attention_bias": true,
            "tie_word_embeddings": false
        });
        std::fs::write(dir.0.join("config.json"), config.to_string()).expect("config");

        let tensors = vec![
            (
                format!("{prefix}embed_in.weight"),
                vec![VOCAB, HIDDEN],
                det_f32(VOCAB * HIDDEN, 1),
            ),
            (
                format!("{prefix}layers.0.input_layernorm.weight"),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ),
            (
                format!("{prefix}layers.0.input_layernorm.bias"),
                vec![HIDDEN],
                vec![0.0; HIDDEN],
            ),
            (
                format!("{prefix}layers.0.post_attention_layernorm.weight"),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ),
            (
                format!("{prefix}layers.0.post_attention_layernorm.bias"),
                vec![HIDDEN],
                vec![0.0; HIDDEN],
            ),
            (
                format!("{prefix}layers.0.attention.query_key_value.weight"),
                vec![3 * HIDDEN, HIDDEN],
                det_f32(3 * HIDDEN * HIDDEN, 2),
            ),
            (
                format!("{prefix}layers.0.attention.query_key_value.bias"),
                vec![3 * HIDDEN],
                det_f32(3 * HIDDEN, 3),
            ),
            (
                format!("{prefix}layers.0.attention.dense.weight"),
                vec![HIDDEN, HIDDEN],
                det_f32(HIDDEN * HIDDEN, 4),
            ),
            (
                format!("{prefix}layers.0.attention.dense.bias"),
                vec![HIDDEN],
                det_f32(HIDDEN, 5),
            ),
            // Unread buffers from older checkpoints.
            (
                format!("{prefix}layers.0.attention.bias"),
                vec![1, 1, 4, 4],
                vec![1.0; 16],
            ),
            (
                format!("{prefix}layers.0.attention.masked_bias"),
                vec![1],
                vec![-1e9],
            ),
            (
                format!("{prefix}layers.0.attention.rotary_emb.inv_freq"),
                vec![1],
                vec![1.0],
            ),
            (
                format!("{prefix}layers.0.mlp.dense_h_to_4h.weight"),
                vec![FFN, HIDDEN],
                det_f32(FFN * HIDDEN, 6),
            ),
            (
                format!("{prefix}layers.0.mlp.dense_h_to_4h.bias"),
                vec![FFN],
                det_f32(FFN, 7),
            ),
            (
                format!("{prefix}layers.0.mlp.dense_4h_to_h.weight"),
                vec![HIDDEN, FFN],
                det_f32(HIDDEN * FFN, 8),
            ),
            (
                format!("{prefix}layers.0.mlp.dense_4h_to_h.bias"),
                vec![HIDDEN],
                det_f32(HIDDEN, 9),
            ),
            (
                format!("{prefix}final_layer_norm.weight"),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ),
            (
                format!("{prefix}final_layer_norm.bias"),
                vec![HIDDEN],
                vec![0.0; HIDDEN],
            ),
            (
                head_name.to_string(),
                vec![VOCAB, HIDDEN],
                det_f32(VOCAB * HIDDEN, 10),
            ),
        ];
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        write_safetensors_f32(&dir.0, &borrowed);

        let cfg = ModelLoader::load_config(dir.0.join("config.json")).expect("cfg");
        let mut w = WeightsContext::new();
        w.load_model_dir(&dir.0).expect("weights");
        let mut model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
            .build()
            .expect("build gpt_neox");

        let read = w.tensors_read();
        for suffix in [
            ".attention.bias",
            ".attention.masked_bias",
            ".attention.rotary_emb.inv_freq",
        ] {
            assert!(
                !read.iter().any(|n| n.ends_with(suffix)),
                "buffer {suffix} should not be read: {read:?}"
            );
        }
        assert_eq!(model.architecture(), crate::family::Architecture::GptNeoX);
        assert_eq!(model.layers[0].parallel_residual, parallel);
        assert_eq!(model.layers[0].mlp.act, crate::family::Act::GeluErf);
        let Lfm2LayerOp::Attention(attn) = &model.layers[0].op else {
            panic!("expected attention");
        };
        assert_eq!(attn.head_dim, HIDDEN / HEADS);
        assert_eq!(attn.rotary_dim, HIDDEN / HEADS / 2);
        assert_eq!(
            model
                .enable_fused_projections(&gpu.engine, crate::FusedMode::Force)
                .expect("fused proj"),
            0
        );
        assert_eq!(
            model
                .enable_fused_decode(&gpu.engine)
                .expect("fused decode"),
            (0, 0)
        );
        let out = model.forward(&gpu.engine, &[1, 2, 3], 0, None, None);
        let vals = pollster::block_on(out.data.to_vec(&gpu.ctx)).expect("readback");
        assert!(vals.iter().all(|v| v.is_finite()));
    }

    // Helper to build a one-layer GPT-NeoX tensor list with chosen prefix and heads.
    let neox_tensors = |prefix: &str, heads: &[&str]| -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut t = vec![
            (
                format!("{prefix}embed_in.weight"),
                vec![VOCAB, HIDDEN],
                det_f32(VOCAB * HIDDEN, 1),
            ),
            (
                format!("{prefix}layers.0.input_layernorm.weight"),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ),
            (
                format!("{prefix}layers.0.input_layernorm.bias"),
                vec![HIDDEN],
                vec![0.0; HIDDEN],
            ),
            (
                format!("{prefix}layers.0.post_attention_layernorm.weight"),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ),
            (
                format!("{prefix}layers.0.post_attention_layernorm.bias"),
                vec![HIDDEN],
                vec![0.0; HIDDEN],
            ),
            (
                format!("{prefix}layers.0.attention.query_key_value.weight"),
                vec![3 * HIDDEN, HIDDEN],
                det_f32(3 * HIDDEN * HIDDEN, 2),
            ),
            (
                format!("{prefix}layers.0.attention.query_key_value.bias"),
                vec![3 * HIDDEN],
                det_f32(3 * HIDDEN, 3),
            ),
            (
                format!("{prefix}layers.0.attention.dense.weight"),
                vec![HIDDEN, HIDDEN],
                det_f32(HIDDEN * HIDDEN, 4),
            ),
            (
                format!("{prefix}layers.0.attention.dense.bias"),
                vec![HIDDEN],
                det_f32(HIDDEN, 5),
            ),
            (
                format!("{prefix}layers.0.mlp.dense_h_to_4h.weight"),
                vec![FFN, HIDDEN],
                det_f32(FFN * HIDDEN, 6),
            ),
            (
                format!("{prefix}layers.0.mlp.dense_h_to_4h.bias"),
                vec![FFN],
                det_f32(FFN, 7),
            ),
            (
                format!("{prefix}layers.0.mlp.dense_4h_to_h.weight"),
                vec![HIDDEN, FFN],
                det_f32(HIDDEN * FFN, 8),
            ),
            (
                format!("{prefix}layers.0.mlp.dense_4h_to_h.bias"),
                vec![HIDDEN],
                det_f32(HIDDEN, 9),
            ),
            (
                format!("{prefix}final_layer_norm.weight"),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ),
            (
                format!("{prefix}final_layer_norm.bias"),
                vec![HIDDEN],
                vec![0.0; HIDDEN],
            ),
        ];
        for (idx, head) in heads.iter().enumerate() {
            t.push((
                (*head).to_string(),
                vec![VOCAB, HIDDEN],
                det_f32(VOCAB * HIDDEN, 10 + idx as u64),
            ));
        }
        t
    };

    // Both embed_out.weight and lm_head.weight must be refused by name.
    let both_dir = TempDir::new("gpt-neox-both-heads");
    let cfg_json = serde_json::json!({
        "model_type": "gpt_neox",
        "hidden_size": HIDDEN,
        "intermediate_size": FFN,
        "num_attention_heads": HEADS,
        "num_hidden_layers": 1,
        "max_position_embeddings": 32,
        "rotary_pct": 0.5,
        "vocab_size": VOCAB,
        "tie_word_embeddings": false
    });
    std::fs::write(both_dir.0.join("config.json"), cfg_json.to_string()).expect("config");
    let both_tensors = neox_tensors("gpt_neox.", &["embed_out.weight", "lm_head.weight"]);
    let both_borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = both_tensors
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
        .collect();
    write_safetensors_f32(&both_dir.0, &both_borrowed);
    let cfg = ModelLoader::load_config(both_dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&both_dir.0).expect("weights");
    let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .err()
        .expect("both heads must be refused")
        .to_string();
    assert!(
        err.contains("embed_out.weight") && err.contains("lm_head.weight"),
        "{err}"
    );

    // Missing head with default tie_word_embeddings (false) must be refused; true ties to embed_in.
    let no_head_dir = TempDir::new("gpt-neox-no-head");
    let no_head_tensors = neox_tensors("gpt_neox.", &[]);
    let no_head_borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = no_head_tensors
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
        .collect();
    write_safetensors_f32(&no_head_dir.0, &no_head_borrowed);
    std::fs::write(no_head_dir.0.join("config.json"), cfg_json.to_string()).expect("config");
    let cfg = ModelLoader::load_config(no_head_dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&no_head_dir.0).expect("weights");
    let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .err()
        .expect("missing untied head must be refused")
        .to_string();
    assert!(
        err.contains("embed_out.weight") && err.contains("tie_word_embeddings"),
        "{err}"
    );

    let mut tied_json = cfg_json;
    tied_json["tie_word_embeddings"] = serde_json::json!(true);
    std::fs::write(no_head_dir.0.join("config.json"), tied_json.to_string()).expect("config");
    let cfg = ModelLoader::load_config(no_head_dir.0.join("config.json")).expect("cfg");
    let tied_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .expect("tied gpt_neox must build");
    let out = tied_model.forward(&gpu.engine, &[1, 2, 3], 0, None, None);
    let vals = pollster::block_on(out.data.to_vec(&gpu.ctx)).expect("readback");
    assert!(vals.iter().all(|v| v.is_finite()));
}

/// Head counts in `config.json` that fit each other but not the weights end the
/// load with an error that names the tensor, not with a panic in the forward.
#[test]
#[ignore = "needs a GPU adapter"]
fn head_counts_that_do_not_fit_the_weights_are_refused() {
    let gpu = gpu();
    for (key, value, tensor) in [
        ("num_key_value_heads", 1, "model.layers.0.self_attn.k_proj"),
        ("head_dim", 2, "model.layers.0.self_attn.q_proj"),
    ] {
        let dir = TempDir::new("head-counts");
        write_checkpoint(&dir.0, Dtype::F32, true);
        let path = dir.0.join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read config")).expect("json");
        config[key] = value.into();
        std::fs::write(&path, config.to_string()).expect("write config");
        let config = ModelLoader::load_config(&path).expect("config");
        let mut weights = WeightsContext::new();
        weights.load_model_dir(&dir.0).expect("weights");
        let error = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
            .build()
            .err()
            .expect("the head count does not fit")
            .to_string();
        assert!(error.contains(tensor) && error.contains(key), "{error}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn starcoder2_checkpoint_loads_biases_window_and_refuses_bad_bias_sets() {
    let gpu = gpu();
    let starcoder2_tensors = |linear_biases: &[&str], head: bool| {
        let mut t = vec![
            (
                "model.embed_tokens.weight".to_string(),
                vec![VOCAB, HIDDEN],
                det_f32(VOCAB * HIDDEN, 1),
            ),
            (
                "model.layers.0.input_layernorm.weight".to_string(),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ),
            (
                "model.layers.0.input_layernorm.bias".to_string(),
                vec![HIDDEN],
                vec![0.0; HIDDEN],
            ),
            (
                "model.layers.0.post_attention_layernorm.weight".to_string(),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ),
            (
                "model.layers.0.post_attention_layernorm.bias".to_string(),
                vec![HIDDEN],
                vec![0.0; HIDDEN],
            ),
            (
                "model.norm.weight".to_string(),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ),
            (
                "model.norm.bias".to_string(),
                vec![HIDDEN],
                vec![0.0; HIDDEN],
            ),
        ];
        for (idx, (name, shape)) in [
            ("self_attn.q_proj", [HIDDEN, HIDDEN]),
            ("self_attn.k_proj", [HIDDEN, HIDDEN]),
            ("self_attn.v_proj", [HIDDEN, HIDDEN]),
            ("self_attn.o_proj", [HIDDEN, HIDDEN]),
            ("mlp.c_fc", [FFN, HIDDEN]),
            ("mlp.c_proj", [HIDDEN, FFN]),
        ]
        .into_iter()
        .enumerate()
        {
            let seed = 10 + idx as u64;
            t.push((
                format!("model.layers.0.{name}.weight"),
                shape.to_vec(),
                det_f32(shape[0] * shape[1], seed),
            ));
            if linear_biases.contains(&name) {
                t.push((
                    format!("model.layers.0.{name}.bias"),
                    vec![shape[0]],
                    det_f32(shape[0], seed + 20),
                ));
            }
        }
        if head {
            t.push((
                "lm_head.weight".to_string(),
                vec![VOCAB, HIDDEN],
                det_f32(VOCAB * HIDDEN, 50),
            ));
        }
        t
    };
    let write = |dir: &Path, cfg: &serde_json::Value, biases: &[&str], head: bool| {
        std::fs::write(dir.join("config.json"), cfg.to_string()).expect("config");
        let tensors = starcoder2_tensors(biases, head);
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        write_safetensors_f32(dir, &borrowed);
    };
    let all_biases = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.c_fc",
        "mlp.c_proj",
    ];
    let expected_qkv_decode = usize::from(gpu.engine.fused_decode_ready(&gpu.ctx));

    // Biased StarCoder2 with a sliding window shorter than the sequence.
    let biased_dir = TempDir::new("starcoder2-biased");
    let biased_cfg = serde_json::json!({
        "model_type": "starcoder2",
        "hidden_size": HIDDEN,
        "intermediate_size": FFN,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "num_hidden_layers": 1,
        "max_position_embeddings": 32,
        "vocab_size": VOCAB,
        "hidden_act": "gelu_pytorch_tanh",
        "norm_epsilon": 1e-5,
        "rope_theta": 100000.0,
        "sliding_window": 4,
        "use_bias": true,
        "norm_type": "layer_norm",
        "mlp_type": "default",
        "tie_word_embeddings": true
    });
    write(&biased_dir.0, &biased_cfg, &all_biases, false);
    let cfg = ModelLoader::load_config(biased_dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&biased_dir.0).expect("weights");
    let mut model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .expect("build biased starcoder2");
    assert_eq!(
        model.architecture(),
        crate::family::Architecture::Starcoder2
    );
    assert!(model.embed_positions.is_none());
    assert!(model.lm_head.bias.is_none());
    assert!(model.norm_f.bias.is_some());
    assert!(model.layers[0].operator_norm.bias.is_some());
    assert!(model.layers[0]
        .ffn_norm
        .as_ref()
        .expect("ffn_norm")
        .bias
        .is_some());
    assert!(model.layers[0].mlp.gate_proj.is_none());
    assert_eq!(model.layers[0].mlp.act, crate::family::Act::GeluTanh);
    assert!(model.layers[0].mlp.up_proj.bias.is_some());
    assert!(model.layers[0].mlp.down_proj.bias.is_some());
    {
        let Lfm2LayerOp::Attention(attn) = &model.layers[0].op else {
            panic!("expected attention");
        };
        assert_eq!(attn.window, Some(4));
        for lin in [&attn.q_proj, &attn.k_proj, &attn.v_proj, &attn.o_proj] {
            assert!(lin.bias.is_some());
        }
    }
    assert_eq!(
        model
            .enable_fused_projections_with(
                &gpu.engine,
                crate::FusedMode::Force,
                crate::FuseChoice::ON,
                0
            )
            .expect("fused proj"),
        (0, 0)
    );
    let ids = [1u32, 2, 3, 4, 5, 6];
    let full = model.forward(&gpu.engine, &ids, 0, None, None);
    let full_vals = pollster::block_on(full.data.to_vec(&gpu.ctx)).expect("readback full");
    assert!(full_vals.iter().all(|v| v.is_finite()));
    assert_eq!(
        model
            .enable_fused_decode(&gpu.engine)
            .expect("fused decode"),
        (expected_qkv_decode, 0)
    );
    let decoded = ferrotensor_autograd::no_grad(|| {
        let mut cache = model.new_kv_cache(ids.len()).expect("kv cache");
        let prefill = model.forward(&gpu.engine, &ids[..3], 0, Some(&mut cache), None);
        let mut out = pollster::block_on(prefill.data.to_vec(&gpu.ctx)).expect("readback prefill");
        for pos in 3..ids.len() {
            let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
            out.extend(pollster::block_on(step.data.to_vec(&gpu.ctx)).expect("readback step"));
        }
        out
    });
    for (i, (&got, &want)) in decoded.iter().zip(&full_vals).enumerate() {
        assert!(
            (got - want).abs() < 1e-4,
            "starcoder2 kv[{i}]: {got} vs {want}"
        );
    }

    let cfg = ModelLoader::load_config(biased_dir.0.join("config.json")).expect("cfg");
    let lora_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .with_lora(crate::model_builder::LoRaConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", "c_fc", "c_proj"]
                .into_iter()
                .map(String::from)
                .collect(),
        })
        .build()
        .expect("build starcoder2 with lora");
    let lora_names = lora_model.named_lora_params();
    assert_eq!(lora_names.len(), 12);
    assert!(lora_names.contains_key("model.layers.0.self_attn.o_proj.lora_A.weight"));
    assert!(lora_names.contains_key("model.layers.0.mlp.c_fc.lora_A.weight"));
    assert!(lora_names.contains_key("model.layers.0.mlp.c_proj.lora_B.weight"));

    // Unbiased StarCoder2: fused QKV training projection turns on in f16.
    let nobias_dir = TempDir::new("starcoder2-nobias");
    let mut nobias_cfg = biased_cfg.clone();
    nobias_cfg["use_bias"] = serde_json::json!(false);
    nobias_cfg["sliding_window"] = serde_json::Value::Null;
    write(&nobias_dir.0, &nobias_cfg, &[], false);
    let cfg = ModelLoader::load_config(nobias_dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&nobias_dir.0).expect("weights");
    let mut model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg.clone())
        .with_f16_weights(true)
        .build()
        .expect("build unbiased starcoder2");
    {
        let Lfm2LayerOp::Attention(attn) = &model.layers[0].op else {
            panic!("expected attention");
        };
        assert_eq!(attn.window, None);
        for lin in [&attn.q_proj, &attn.k_proj, &attn.v_proj, &attn.o_proj] {
            assert!(lin.bias.is_none());
        }
    }
    assert!(model.layers[0].mlp.up_proj.bias.is_none());
    assert!(model.layers[0].mlp.down_proj.bias.is_none());
    assert_eq!(
        model
            .enable_fused_projections_with(
                &gpu.engine,
                crate::FusedMode::Force,
                crate::FuseChoice::ON,
                0
            )
            .expect("fused proj"),
        (1, 0)
    );
    let mut decode_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .expect("build unbiased starcoder2 for decode");
    assert_eq!(
        decode_model
            .enable_fused_decode(&gpu.engine)
            .expect("fused decode"),
        (expected_qkv_decode, 0)
    );
    let out = decode_model.forward(&gpu.engine, &[1, 2, 3], 0, None, None);
    let vals = pollster::block_on(out.data.to_vec(&gpu.ctx)).expect("readback");
    assert!(vals.iter().all(|v| v.is_finite()));

    // Omitted keys use transformers 5.27.1 defaults.
    let minimal_dir = TempDir::new("starcoder2-defaults");
    let minimal_cfg = serde_json::json!({
        "model_type": "starcoder2",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": FFN,
        "num_hidden_layers": 1,
        "num_attention_heads": HEADS
    });
    write(&minimal_dir.0, &minimal_cfg, &all_biases, false);
    let cfg = ModelLoader::load_config(minimal_dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&minimal_dir.0).expect("weights");
    let default_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .expect("build minimal starcoder2");
    assert_eq!(
        default_model.layers[0].mlp.act,
        crate::family::Act::GeluTanh
    );
    let Lfm2LayerOp::Attention(attn) = &default_model.layers[0].op else {
        panic!("expected attention");
    };
    assert_eq!(attn.num_kv_heads, 2);
    assert_eq!(attn.window, None);
    assert!(attn.q_proj.bias.is_some());

    // Refusals: missing bias, unexpected bias and missing untied head.
    let missing_bias_dir = TempDir::new("starcoder2-missing-bias");
    write(&missing_bias_dir.0, &biased_cfg, &all_biases[..5], false);
    let cfg = ModelLoader::load_config(missing_bias_dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&missing_bias_dir.0).expect("weights");
    let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .err()
        .expect("missing bias must be refused")
        .to_string();
    assert!(err.contains("model.layers.0.mlp.c_proj.bias"), "{err}");

    let extra_bias_dir = TempDir::new("starcoder2-extra-bias");
    write(&extra_bias_dir.0, &nobias_cfg, &["self_attn.q_proj"], false);
    let cfg = ModelLoader::load_config(extra_bias_dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&extra_bias_dir.0).expect("weights");
    let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .err()
        .expect("unexpected bias must be refused")
        .to_string();
    assert!(
        err.contains("model.layers.0.self_attn.q_proj.bias") && err.contains("use_bias"),
        "{err}"
    );

    let untied_dir = TempDir::new("starcoder2-no-head");
    let mut untied_cfg = biased_cfg;
    untied_cfg["tie_word_embeddings"] = serde_json::json!(false);
    write(&untied_dir.0, &untied_cfg, &all_biases, false);
    let cfg = ModelLoader::load_config(untied_dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&untied_dir.0).expect("weights");
    let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .err()
        .expect("missing untied head must be refused")
        .to_string();
    assert!(
        err.contains("lm_head.weight") && err.contains("tie_word_embeddings"),
        "{err}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn phi_checkpoint_loads_shared_norm_head_bias_and_refuses_bad_configs() {
    let gpu = gpu();
    let hidden = 40usize;
    let heads = 2usize;
    let kv_heads = 2usize;
    let ffn = 64usize;
    let all_biases = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.dense",
        "mlp.fc1",
        "mlp.fc2",
    ];
    let write = |dir: &Path,
                 cfg: &serde_json::Value,
                 biases: &[&str],
                 head_weight: bool,
                 head_bias: bool,
                 extra: &[(&str, Vec<usize>, Vec<f32>)]| {
        std::fs::write(dir.join("config.json"), cfg.to_string()).expect("config");
        let mut t = vec![
            (
                "model.embed_tokens.weight".to_string(),
                vec![VOCAB, hidden],
                det_f32(VOCAB * hidden, 1),
            ),
            (
                "model.layers.0.input_layernorm.weight".to_string(),
                vec![hidden],
                vec![1.0; hidden],
            ),
            (
                "model.layers.0.input_layernorm.bias".to_string(),
                vec![hidden],
                det_f32(hidden, 2),
            ),
            (
                "model.final_layernorm.weight".to_string(),
                vec![hidden],
                vec![1.0; hidden],
            ),
            (
                "model.final_layernorm.bias".to_string(),
                vec![hidden],
                det_f32(hidden, 3),
            ),
        ];
        for (idx, (name, shape)) in [
            ("self_attn.q_proj", [hidden, hidden]),
            ("self_attn.k_proj", [hidden, hidden]),
            ("self_attn.v_proj", [hidden, hidden]),
            ("self_attn.dense", [hidden, hidden]),
            ("mlp.fc1", [ffn, hidden]),
            ("mlp.fc2", [hidden, ffn]),
        ]
        .into_iter()
        .enumerate()
        {
            let seed = 10 + idx as u64;
            t.push((
                format!("model.layers.0.{name}.weight"),
                shape.to_vec(),
                det_f32(shape[0] * shape[1], seed),
            ));
            if biases.contains(&name) {
                t.push((
                    format!("model.layers.0.{name}.bias"),
                    vec![shape[0]],
                    det_f32(shape[0], seed + 20),
                ));
            }
        }
        if head_weight {
            t.push((
                "lm_head.weight".to_string(),
                vec![VOCAB, hidden],
                det_f32(VOCAB * hidden, 50),
            ));
        }
        if head_bias {
            t.push(("lm_head.bias".to_string(), vec![VOCAB], det_f32(VOCAB, 51)));
        }
        for (name, shape, vals) in extra {
            t.push(((*name).to_string(), shape.clone(), vals.clone()));
        }
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = t
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        write_safetensors_f32(dir, &borrowed);
    };

    let base_cfg = serde_json::json!({
        "model_type": "phi",
        "hidden_size": hidden,
        "intermediate_size": ffn,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "num_hidden_layers": 1,
        "max_position_embeddings": 32,
        "vocab_size": VOCAB,
        "hidden_act": "gelu_new",
        "layer_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.4,
        "qk_layernorm": false,
        "tie_word_embeddings": false
    });

    let dir = TempDir::new("phi-valid");
    write(&dir.0, &base_cfg, &all_biases, true, true, &[]);
    let cfg = ModelLoader::load_config(dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&dir.0).expect("weights");
    let mut model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .expect("build phi");
    assert_eq!(model.architecture(), crate::family::Architecture::Phi);
    assert!(model.embed_positions.is_none());
    assert!(model.lm_head.bias.is_some());
    assert!(model.norm_f.bias.is_some());
    assert!(model.layers[0].operator_norm.bias.is_some());
    assert!(model.layers[0].ffn_norm.is_none());
    assert!(model.layers[0].parallel_residual);
    assert!(model.layers[0].mlp.gate_proj.is_none());
    assert_eq!(model.layers[0].mlp.act, crate::family::Act::GeluTanh);
    assert!(model.layers[0].mlp.up_proj.bias.is_some());
    assert!(model.layers[0].mlp.down_proj.bias.is_some());
    {
        let Lfm2LayerOp::Attention(attn) = &model.layers[0].op else {
            panic!("expected attention");
        };
        assert_eq!(attn.head_dim, 20);
        assert_eq!(attn.rotary_dim, 8);
        assert_eq!(attn.window, None);
        for lin in [&attn.q_proj, &attn.k_proj, &attn.v_proj, &attn.o_proj] {
            assert!(lin.bias.is_some());
        }
    }
    let named = model.named_params();
    assert!(named.contains_key("lm_head.bias"));
    assert!(!named
        .keys()
        .any(|k| k.contains("post_attention_layernorm") || k.contains("ffn_norm")));
    assert_eq!(
        model
            .enable_fused_projections_with(
                &gpu.engine,
                crate::FusedMode::Force,
                crate::FuseChoice::ON,
                0
            )
            .expect("fused proj"),
        (0, 0)
    );
    assert_eq!(
        model
            .enable_fused_decode(&gpu.engine)
            .expect("fused decode"),
        (0, 0)
    );
    let ids = [1u32, 2, 3, 4, 5, 6];
    let full = model.forward(&gpu.engine, &ids, 0, None, None);
    let full_vals = pollster::block_on(full.data.to_vec(&gpu.ctx)).expect("readback full");
    assert!(full_vals.iter().all(|v| v.is_finite()));
    let decoded = ferrotensor_autograd::no_grad(|| {
        let mut cache = model.new_kv_cache(ids.len()).expect("kv cache");
        let prefill = model.forward(&gpu.engine, &ids[..3], 0, Some(&mut cache), None);
        let mut out = pollster::block_on(prefill.data.to_vec(&gpu.ctx)).expect("readback prefill");
        for pos in 3..ids.len() {
            let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
            out.extend(pollster::block_on(step.data.to_vec(&gpu.ctx)).expect("readback step"));
        }
        out
    });
    for (i, (&got, &want)) in decoded.iter().zip(&full_vals).enumerate() {
        assert!((got - want).abs() < 1e-4, "phi kv[{i}]: {got} vs {want}");
    }

    let cfg = ModelLoader::load_config(dir.0.join("config.json")).expect("cfg");
    let lora_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .with_lora(crate::model_builder::LoRaConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
                .into_iter()
                .map(String::from)
                .collect(),
        })
        .build()
        .expect("build phi with lora");
    let lora_names = lora_model.named_lora_params();
    assert_eq!(lora_names.len(), 12);
    assert!(lora_names.contains_key("model.layers.0.self_attn.dense.lora_A.weight"));
    assert!(lora_names.contains_key("model.layers.0.mlp.fc1.lora_A.weight"));
    assert!(lora_names.contains_key("model.layers.0.mlp.fc2.lora_B.weight"));

    // The llama3 table covers the rotated part of each head only. A factor of
    // 1 leaves every frequency as it is.
    for (factor, same) in [(1.0, true), (8.0, false)] {
        let scaled_dir = TempDir::new("phi-llama3");
        let mut scaled_cfg = base_cfg.clone();
        scaled_cfg["rope_scaling"] = serde_json::json!({
            "rope_type": "llama3",
            "factor": factor,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8
        });
        write(&scaled_dir.0, &scaled_cfg, &all_biases, true, true, &[]);
        let cfg = ModelLoader::load_config(scaled_dir.0.join("config.json")).expect("cfg");
        let scaled = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
            .build()
            .expect("build phi with llama3 rope");
        let out = scaled.forward(&gpu.engine, &ids, 0, None, None);
        let vals = pollster::block_on(out.data.to_vec(&gpu.ctx)).expect("readback scaled");
        let moved = vals
            .iter()
            .zip(&full_vals)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert_eq!(moved < 1e-4, same, "llama3 factor {factor} moved {moved}");
    }

    // Omitted keys use transformers 5.27.1 defaults (partial_rotary_factor 0.5).
    let minimal_dir = TempDir::new("phi-defaults");
    let minimal_cfg = serde_json::json!({
        "model_type": "phi",
        "vocab_size": VOCAB,
        "hidden_size": hidden,
        "intermediate_size": ffn,
        "num_hidden_layers": 1,
        "num_attention_heads": heads
    });
    write(&minimal_dir.0, &minimal_cfg, &all_biases, true, true, &[]);
    let cfg = ModelLoader::load_config(minimal_dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&minimal_dir.0).expect("weights");
    let default_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .expect("build minimal phi");
    assert_eq!(
        default_model.layers[0].mlp.act,
        crate::family::Act::GeluTanh
    );
    assert!(default_model.layers[0].ffn_norm.is_none());
    assert!(default_model.layers[0].parallel_residual);
    let Lfm2LayerOp::Attention(attn) = &default_model.layers[0].op else {
        panic!("expected attention");
    };
    assert_eq!(attn.num_kv_heads, heads);
    assert_eq!(attn.rotary_dim, 10);

    // Refusals: qk_layernorm, tie_word_embeddings, missing lm_head weight/bias,
    // missing projection bias and unexpected q_layernorm tensor.
    let expect_refused = |tag: &str,
                          cfg: &serde_json::Value,
                          biases: &[&str],
                          head_weight: bool,
                          head_bias: bool,
                          extra: &[(&str, Vec<usize>, Vec<f32>)],
                          needle: &str| {
        let d = TempDir::new(tag);
        write(&d.0, cfg, biases, head_weight, head_bias, extra);
        let loaded = ModelLoader::load_config(d.0.join("config.json")).expect("cfg");
        let mut weights = WeightsContext::new();
        weights.load_model_dir(&d.0).expect("weights");
        let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, loaded)
            .build()
            .err()
            .unwrap_or_else(|| panic!("{tag} must be refused"))
            .to_string();
        assert!(err.contains(needle), "{tag}: {err}");
    };

    let mut qk_cfg = base_cfg.clone();
    qk_cfg["qk_layernorm"] = serde_json::json!(true);
    expect_refused(
        "phi-qk-norm",
        &qk_cfg,
        &all_biases,
        true,
        true,
        &[],
        "qk_layernorm",
    );

    let mut tied_cfg = base_cfg.clone();
    tied_cfg["tie_word_embeddings"] = serde_json::json!(true);
    expect_refused(
        "phi-tied",
        &tied_cfg,
        &all_biases,
        false,
        true,
        &[],
        "tie_word_embeddings",
    );

    expect_refused(
        "phi-no-head-weight",
        &base_cfg,
        &all_biases,
        false,
        true,
        &[],
        "lm_head.weight",
    );
    expect_refused(
        "phi-no-head-bias",
        &base_cfg,
        &all_biases,
        true,
        false,
        &[],
        "lm_head.bias",
    );
    expect_refused(
        "phi-missing-bias",
        &base_cfg,
        &all_biases[..5],
        true,
        true,
        &[],
        "model.layers.0.mlp.fc2.bias",
    );
    expect_refused(
        "phi-extra-q-norm",
        &base_cfg,
        &all_biases,
        true,
        true,
        &[(
            "model.layers.0.self_attn.q_layernorm.weight",
            vec![20],
            vec![1.0; 20],
        )],
        "q_layernorm",
    );
}

#[test]
#[ignore = "needs a GPU"]
fn stablelm_checkpoint_loads_variants_defaults_and_refuses_bad_configs() {
    let gpu = gpu();
    let hidden = 64usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / heads;
    let kv_out = kv_heads * head_dim;
    let ffn = 64usize;
    let qkv_names = ["q_proj", "k_proj", "v_proj"];
    let write = |dir: &Path,
                 cfg: &serde_json::Value,
                 qkv_biases: &[&str],
                 parallel: bool,
                 head_weight: bool,
                 head_bias: bool,
                 extra: &[(&str, Vec<usize>, Vec<f32>)]| {
        std::fs::write(dir.join("config.json"), cfg.to_string()).expect("config");
        let mut t = vec![
            (
                "model.embed_tokens.weight".to_string(),
                vec![VOCAB, hidden],
                det_f32(VOCAB * hidden, 1),
            ),
            (
                "model.layers.0.input_layernorm.weight".to_string(),
                vec![hidden],
                vec![1.0; hidden],
            ),
            (
                "model.layers.0.input_layernorm.bias".to_string(),
                vec![hidden],
                det_f32(hidden, 2),
            ),
            (
                "model.norm.weight".to_string(),
                vec![hidden],
                vec![1.0; hidden],
            ),
            (
                "model.norm.bias".to_string(),
                vec![hidden],
                det_f32(hidden, 3),
            ),
        ];
        if !parallel {
            t.push((
                "model.layers.0.post_attention_layernorm.weight".to_string(),
                vec![hidden],
                vec![1.0; hidden],
            ));
            t.push((
                "model.layers.0.post_attention_layernorm.bias".to_string(),
                vec![hidden],
                det_f32(hidden, 4),
            ));
        }
        for (idx, (name, shape)) in [
            ("self_attn.q_proj", [hidden, hidden]),
            ("self_attn.k_proj", [kv_out, hidden]),
            ("self_attn.v_proj", [kv_out, hidden]),
            ("self_attn.o_proj", [hidden, hidden]),
            ("mlp.gate_proj", [ffn, hidden]),
            ("mlp.up_proj", [ffn, hidden]),
            ("mlp.down_proj", [hidden, ffn]),
        ]
        .into_iter()
        .enumerate()
        {
            let seed = 10 + idx as u64;
            t.push((
                format!("model.layers.0.{name}.weight"),
                shape.to_vec(),
                det_f32(shape[0] * shape[1], seed),
            ));
            if let Some(short) = name.strip_prefix("self_attn.") {
                if qkv_biases.contains(&short) {
                    t.push((
                        format!("model.layers.0.{name}.bias"),
                        vec![shape[0]],
                        det_f32(shape[0], seed + 20),
                    ));
                }
            }
        }
        if head_weight {
            t.push((
                "lm_head.weight".to_string(),
                vec![VOCAB, hidden],
                det_f32(VOCAB * hidden, 50),
            ));
        }
        if head_bias {
            t.push(("lm_head.bias".to_string(), vec![VOCAB], det_f32(VOCAB, 51)));
        }
        for (name, shape, vals) in extra {
            t.push(((*name).to_string(), shape.clone(), vals.clone()));
        }
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = t
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        write_safetensors_f32(dir, &borrowed);
    };

    let base_cfg = serde_json::json!({
        "model_type": "stablelm",
        "hidden_size": hidden,
        "intermediate_size": ffn,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "num_hidden_layers": 1,
        "max_position_embeddings": 32,
        "vocab_size": VOCAB,
        "hidden_act": "silu",
        "layer_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
        "use_qkv_bias": true,
        "qk_layernorm": false,
        "use_parallel_residual": false,
        "tie_word_embeddings": false
    });

    let ids = [1u32, 2, 3, 4, 5, 6];
    let check_kv = |m: &Lfm2Model, label: &str| -> Vec<f32> {
        let full = m.forward(&gpu.engine, &ids, 0, None, None);
        let full_vals = pollster::block_on(full.data.to_vec(&gpu.ctx)).expect("readback full");
        assert!(
            full_vals.iter().all(|v| v.is_finite()),
            "{label}: non-finite"
        );
        let decoded = ferrotensor_autograd::no_grad(|| {
            let mut cache = m.new_kv_cache(ids.len()).expect("kv cache");
            let prefill = m.forward(&gpu.engine, &ids[..3], 0, Some(&mut cache), None);
            let mut out =
                pollster::block_on(prefill.data.to_vec(&gpu.ctx)).expect("readback prefill");
            for pos in 3..ids.len() {
                let step = m.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
                out.extend(pollster::block_on(step.data.to_vec(&gpu.ctx)).expect("readback step"));
            }
            out
        });
        for (i, (&got, &want)) in decoded.iter().zip(&full_vals).enumerate() {
            assert!(
                (got - want).abs() < 1e-4,
                "{label} kv[{i}]: {got} vs {want}"
            );
        }
        full_vals
    };

    // Sequential, biased QKV, untied head.
    let dir = TempDir::new("stablelm-seq");
    write(&dir.0, &base_cfg, &qkv_names, false, true, false, &[]);
    let cfg = ModelLoader::load_config(dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&dir.0).expect("weights");
    let mut model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg.clone())
        .build()
        .expect("build stablelm sequential");
    assert_eq!(model.architecture(), crate::family::Architecture::StableLm);
    assert!(model.embed_positions.is_none());
    assert!(model.embedding_norm.is_none());
    assert!(model.lm_head.bias.is_none());
    assert!(model.norm_f.bias.is_some());
    assert!(model.layers[0].operator_norm.bias.is_some());
    assert!(model.layers[0]
        .ffn_norm
        .as_ref()
        .is_some_and(|n| n.bias.is_some()));
    assert!(!model.layers[0].parallel_residual);
    assert!(model.layers[0].mlp.gate_proj.is_some());
    assert_eq!(model.layers[0].mlp.act, crate::family::Act::Silu);
    assert!(model.layers[0]
        .mlp
        .gate_proj
        .as_ref()
        .is_some_and(|l| l.bias.is_none()));
    assert!(model.layers[0].mlp.up_proj.bias.is_none());
    assert!(model.layers[0].mlp.down_proj.bias.is_none());
    {
        let Lfm2LayerOp::Attention(attn) = &model.layers[0].op else {
            panic!("expected attention");
        };
        assert_eq!(attn.head_dim, head_dim);
        assert_eq!(attn.rotary_dim, 4);
        assert_eq!(attn.num_kv_heads, kv_heads);
        assert_eq!(attn.window, None);
        for lin in [&attn.q_proj, &attn.k_proj, &attn.v_proj] {
            assert!(lin.bias.is_some());
        }
        assert!(attn.o_proj.bias.is_none());
    }
    let named = model.named_params();
    assert!(named.contains_key("model.layers.0.post_attention_layernorm.weight"));
    assert!(!named.contains_key("lm_head.bias"));
    let full_vals = check_kv(&model, "stablelm sequential");

    // Partial RoPE leaves QKV unfused while the bias-free SiLU MLP fuses.
    let expected_mlp_decode = usize::from(gpu.engine.fused_decode_ready(&gpu.ctx));
    assert_eq!(
        model
            .enable_fused_decode(&gpu.engine)
            .expect("fused decode"),
        (0, expected_mlp_decode)
    );
    let _ = check_kv(&model, "stablelm sequential fused decode");

    let mut fused_proj = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .with_f16_weights(true)
        .with_lora(crate::model_builder::LoRaConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"]
                .into_iter()
                .map(String::from)
                .collect(),
        })
        .build()
        .expect("build stablelm f16");
    assert_eq!(
        fused_proj
            .enable_fused_projections_with(
                &gpu.engine,
                crate::FusedMode::Force,
                crate::FuseChoice::ON,
                0
            )
            .expect("fused proj"),
        (0, 1)
    );

    // Parallel, bias-free QKV, untied head.
    let par_dir = TempDir::new("stablelm-par");
    let mut par_cfg = base_cfg.clone();
    par_cfg["use_parallel_residual"] = serde_json::json!(true);
    par_cfg["use_qkv_bias"] = serde_json::json!(false);
    write(&par_dir.0, &par_cfg, &[], true, true, false, &[]);
    let cfg = ModelLoader::load_config(par_dir.0.join("config.json")).expect("cfg");
    let mut par_w = WeightsContext::new();
    par_w.load_model_dir(&par_dir.0).expect("weights");
    let par_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &par_w, cfg)
        .build()
        .expect("build stablelm parallel");
    assert!(par_model.layers[0].ffn_norm.is_none());
    assert!(par_model.layers[0].parallel_residual);
    {
        let Lfm2LayerOp::Attention(attn) = &par_model.layers[0].op else {
            panic!("expected attention");
        };
        for lin in [&attn.q_proj, &attn.k_proj, &attn.v_proj, &attn.o_proj] {
            assert!(lin.bias.is_none());
        }
    }
    let par_named = par_model.named_params();
    assert!(!par_named
        .keys()
        .any(|k| k.contains("post_attention_layernorm") || k.contains("ffn_norm")));
    let _ = check_kv(&par_model, "stablelm parallel");

    // Tied head loads cleanly without lm_head.weight.
    let tied_dir = TempDir::new("stablelm-tied");
    let mut tied_cfg = base_cfg.clone();
    tied_cfg["tie_word_embeddings"] = serde_json::json!(true);
    write(&tied_dir.0, &tied_cfg, &qkv_names, false, false, false, &[]);
    let cfg = ModelLoader::load_config(tied_dir.0.join("config.json")).expect("cfg");
    let mut tied_w = WeightsContext::new();
    tied_w.load_model_dir(&tied_dir.0).expect("weights");
    let tied_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &tied_w, cfg)
        .build()
        .expect("build stablelm tied");
    assert_eq!(
        (
            tied_model.lm_head.in_features(),
            tied_model.lm_head.out_features()
        ),
        (hidden, VOCAB)
    );
    assert!(tied_model.lm_head.bias.is_none());
    let _ = check_kv(&tied_model, "stablelm tied");

    // The llama3 table covers the rotated part of each head only. A factor of
    // 1 leaves every frequency as it is.
    for (factor, same) in [(1.0, true), (8.0, false)] {
        let scaled_dir = TempDir::new("stablelm-llama3");
        let mut scaled_cfg = base_cfg.clone();
        scaled_cfg["rope_scaling"] = serde_json::json!({
            "rope_type": "llama3",
            "factor": factor,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8
        });
        write(
            &scaled_dir.0,
            &scaled_cfg,
            &qkv_names,
            false,
            true,
            false,
            &[],
        );
        let cfg = ModelLoader::load_config(scaled_dir.0.join("config.json")).expect("cfg");
        let scaled = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
            .build()
            .expect("build stablelm with llama3 rope");
        let out = scaled.forward(&gpu.engine, &ids, 0, None, None);
        let vals = pollster::block_on(out.data.to_vec(&gpu.ctx)).expect("readback scaled");
        let moved = vals
            .iter()
            .zip(&full_vals)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert_eq!(moved < 1e-4, same, "llama3 factor {factor} moved {moved}");
    }

    // Omitted keys use transformers 5.27.1 defaults (partial_rotary_factor
    // 0.25, use_qkv_bias false, use_parallel_residual false,
    // tie_word_embeddings false, max_position_embeddings 4096).
    let minimal_dir = TempDir::new("stablelm-defaults");
    let minimal_cfg = serde_json::json!({
        "model_type": "stablelm",
        "vocab_size": VOCAB,
        "hidden_size": hidden,
        "intermediate_size": ffn,
        "num_hidden_layers": 1,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads
    });
    write(&minimal_dir.0, &minimal_cfg, &[], false, true, false, &[]);
    let cfg = ModelLoader::load_config(minimal_dir.0.join("config.json")).expect("cfg");
    assert_eq!(cfg.max_position_embeddings, Some(4096));
    assert_eq!(cfg.tie_word_embeddings, Some(false));
    let mut min_w = WeightsContext::new();
    min_w.load_model_dir(&minimal_dir.0).expect("weights");
    let default_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &min_w, cfg)
        .build()
        .expect("build minimal stablelm");
    assert_eq!(default_model.layers[0].mlp.act, crate::family::Act::Silu);
    assert!(default_model.layers[0].ffn_norm.is_some());
    assert!(!default_model.layers[0].parallel_residual);
    let Lfm2LayerOp::Attention(attn) = &default_model.layers[0].op else {
        panic!("expected attention");
    };
    assert_eq!(attn.num_kv_heads, kv_heads);
    assert_eq!(attn.rotary_dim, 4);
    assert!(attn.q_proj.bias.is_none());
    assert!(attn.k_proj.bias.is_none());
    assert!(attn.v_proj.bias.is_none());

    // Refusals: every unsupported config option and invalid tensor layout.
    let expect_refused = |tag: &str,
                          cfg: &serde_json::Value,
                          qkv_biases: &[&str],
                          parallel: bool,
                          head_weight: bool,
                          head_bias: bool,
                          extra: &[(&str, Vec<usize>, Vec<f32>)],
                          needles: &[&str]| {
        let d = TempDir::new(tag);
        write(
            d.0.as_path(),
            cfg,
            qkv_biases,
            parallel,
            head_weight,
            head_bias,
            extra,
        );
        let loaded = ModelLoader::load_config(d.0.join("config.json")).expect("cfg");
        let mut weights = WeightsContext::new();
        weights.load_model_dir(&d.0).expect("weights");
        let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, loaded)
            .build()
            .err()
            .unwrap_or_else(|| panic!("{tag} must be refused"))
            .to_string();
        for needle in needles {
            assert!(err.contains(needle), "{tag}: {err}");
        }
    };

    for (tag, key, value, needles) in [
        (
            "stablelm-qk-norm",
            "qk_layernorm",
            serde_json::json!(true),
            &["qk_layernorm"][..],
        ),
        (
            "stablelm-rope-factor-zero",
            "partial_rotary_factor",
            serde_json::json!(0.0),
            &["partial_rotary_factor"],
        ),
        (
            "stablelm-rope-dim-zero",
            "partial_rotary_factor",
            serde_json::json!(0.05),
            &["rotary_dim"],
        ),
        (
            "stablelm-rope-dim-odd",
            "partial_rotary_factor",
            serde_json::json!(0.1),
            &["rotary_dim"],
        ),
        (
            "stablelm-rope-theta-zero",
            "rope_theta",
            serde_json::json!(0.0),
            &["rope_theta"],
        ),
        (
            "stablelm-head-dim-wide",
            "head_dim",
            serde_json::json!(144),
            &["head_dim"],
        ),
        (
            "stablelm-head-dim-mismatch",
            "head_dim",
            serde_json::json!(8),
            &["must equal hidden_size"],
        ),
        (
            "stablelm-sliding-flag",
            "use_sliding_window",
            serde_json::json!(true),
            &["use_sliding_window"],
        ),
        (
            "stablelm-layer-types-len",
            "layer_types",
            serde_json::json!(["full_attention", "full_attention"]),
            &["layer_types"],
        ),
        (
            "stablelm-layer-types-sliding",
            "layer_types",
            serde_json::json!(["sliding_attention"]),
            &["only full attention"],
        ),
        (
            "stablelm-hidden-act",
            "hidden_act",
            serde_json::json!("gelu_unknown"),
            &["hidden_act"],
        ),
        (
            "stablelm-rope-scaling",
            "rope_scaling",
            serde_json::json!({"rope_type": "yarn", "factor": 2.0}),
            &["rope_scaling"],
        ),
    ] {
        let mut cfg = base_cfg.clone();
        cfg[key] = value;
        expect_refused(tag, &cfg, &qkv_names, false, true, false, &[], needles);
    }

    expect_refused(
        "stablelm-missing-q-bias",
        &base_cfg,
        &["k_proj", "v_proj"],
        false,
        true,
        false,
        &[],
        &["model.layers.0.self_attn.q_proj.bias"],
    );
    expect_refused(
        "stablelm-extra-q-bias",
        &par_cfg,
        &["q_proj"],
        true,
        true,
        false,
        &[],
        &[
            "model.layers.0.self_attn.q_proj.bias",
            "use_qkv_bias is false",
        ],
    );
    for (tag, extra_name, extra_len) in [
        (
            "stablelm-extra-o-bias",
            "model.layers.0.self_attn.o_proj.bias",
            hidden,
        ),
        (
            "stablelm-extra-gate-bias",
            "model.layers.0.mlp.gate_proj.bias",
            ffn,
        ),
        (
            "stablelm-extra-up-bias",
            "model.layers.0.mlp.up_proj.bias",
            ffn,
        ),
        (
            "stablelm-extra-down-bias",
            "model.layers.0.mlp.down_proj.bias",
            hidden,
        ),
    ] {
        expect_refused(
            tag,
            &base_cfg,
            &qkv_names,
            false,
            true,
            false,
            &[(extra_name, vec![extra_len], vec![0.0; extra_len])],
            &[extra_name, "no bias"],
        );
    }
    expect_refused(
        "stablelm-extra-head-bias",
        &base_cfg,
        &qkv_names,
        false,
        true,
        true,
        &[],
        &["lm_head.bias", "no bias"],
    );
    expect_refused(
        "stablelm-extra-post-ln",
        &par_cfg,
        &[],
        true,
        true,
        false,
        &[(
            "model.layers.0.post_attention_layernorm.weight",
            vec![hidden],
            vec![1.0; hidden],
        )],
        &[
            "post_attention_layernorm.weight",
            "use_parallel_residual is true",
        ],
    );
    for (tag, norm_name) in [
        (
            "stablelm-extra-q-norm-per-head",
            "model.layers.0.self_attn.q_layernorm.norms.0.weight",
        ),
        (
            "stablelm-extra-k-norm-per-head",
            "model.layers.0.self_attn.k_layernorm.norms.0.weight",
        ),
        (
            "stablelm-extra-q-norm-weight",
            "model.layers.0.self_attn.q_layernorm.weight",
        ),
    ] {
        expect_refused(
            tag,
            &base_cfg,
            &qkv_names,
            false,
            true,
            false,
            &[(norm_name, vec![head_dim], vec![1.0; head_dim])],
            &[norm_name, "qk_layernorm is false"],
        );
    }
    expect_refused(
        "stablelm-missing-head-weight",
        &base_cfg,
        &qkv_names,
        false,
        false,
        false,
        &[],
        &["lm_head.weight", "tie_word_embeddings is false"],
    );
}

#[test]
#[ignore = "needs a GPU"]
fn olmo2_checkpoint_loads_variants_defaults_and_refuses_bad_configs() {
    let gpu = gpu();
    let hidden = 64usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / heads;
    let kv_out = kv_heads * head_dim;
    let ffn = 128usize;
    let write = |dir: &Path,
                 cfg: &serde_json::Value,
                 attention_bias: bool,
                 head_weight: bool,
                 kv_width: usize,
                 extra: &[(&str, Vec<usize>, Vec<f32>)]| {
        std::fs::write(dir.join("config.json"), cfg.to_string()).expect("config");
        let mut t = vec![
            (
                "model.embed_tokens.weight".to_string(),
                vec![VOCAB, hidden],
                det_f32(VOCAB * hidden, 1),
            ),
            (
                "model.norm.weight".to_string(),
                vec![hidden],
                vec![1.0; hidden],
            ),
        ];
        let mut seed = 10u64;
        for layer in 0..2 {
            let p = format!("model.layers.{layer}");
            for (name, shape) in [
                ("self_attn.q_proj", [hidden, hidden]),
                ("self_attn.k_proj", [kv_width, hidden]),
                ("self_attn.v_proj", [kv_width, hidden]),
                ("self_attn.o_proj", [hidden, hidden]),
                ("mlp.gate_proj", [ffn, hidden]),
                ("mlp.up_proj", [ffn, hidden]),
                ("mlp.down_proj", [hidden, ffn]),
            ] {
                seed += 1;
                t.push((
                    format!("{p}.{name}.weight"),
                    shape.to_vec(),
                    det_f32(shape[0] * shape[1], seed),
                ));
                if attention_bias && name.starts_with("self_attn.") {
                    t.push((
                        format!("{p}.{name}.bias"),
                        vec![shape[0]],
                        det_f32(shape[0], seed + 50),
                    ));
                }
            }
            t.push((
                format!("{p}.self_attn.q_norm.weight"),
                vec![hidden],
                vec![1.0; hidden],
            ));
            t.push((
                format!("{p}.self_attn.k_norm.weight"),
                vec![kv_width],
                vec![1.0; kv_width],
            ));
            t.push((
                format!("{p}.post_attention_layernorm.weight"),
                vec![hidden],
                vec![1.0; hidden],
            ));
            t.push((
                format!("{p}.post_feedforward_layernorm.weight"),
                vec![hidden],
                vec![1.0; hidden],
            ));
        }
        if head_weight {
            t.push((
                "lm_head.weight".to_string(),
                vec![VOCAB, hidden],
                det_f32(VOCAB * hidden, 50),
            ));
        }
        // An `extra` name already in `t` replaces it; an empty shape removes
        // it; a new name is appended.
        for (name, shape, vals) in extra {
            if let Some(i) = t.iter().position(|(n, _, _)| n == name) {
                if shape.is_empty() {
                    t.remove(i);
                } else {
                    t[i] = ((*name).to_string(), shape.clone(), vals.clone());
                }
            } else {
                t.push(((*name).to_string(), shape.clone(), vals.clone()));
            }
        }
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = t
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        write_safetensors_f32(dir, &borrowed);
    };

    let base_cfg = serde_json::json!({
        "model_type": "olmo2",
        "hidden_size": hidden,
        "intermediate_size": ffn,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "num_hidden_layers": 2,
        "max_position_embeddings": 128,
        "vocab_size": VOCAB,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 500000.0,
        "attention_bias": false,
        "tie_word_embeddings": false
    });

    let ids = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let check_kv = |m: &Lfm2Model, label: &str| -> Vec<f32> {
        let full = m.forward(&gpu.engine, &ids, 0, None, None);
        let full_vals = pollster::block_on(full.data.to_vec(&gpu.ctx)).expect("readback full");
        assert!(
            full_vals.iter().all(|v| v.is_finite()),
            "{label}: non-finite"
        );
        let decoded = ferrotensor_autograd::no_grad(|| {
            let mut cache = m.new_kv_cache(ids.len()).expect("kv cache");
            let prefill = m.forward(&gpu.engine, &ids[..3], 0, Some(&mut cache), None);
            let mut out =
                pollster::block_on(prefill.data.to_vec(&gpu.ctx)).expect("readback prefill");
            for pos in 3..ids.len() {
                let step = m.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
                out.extend(pollster::block_on(step.data.to_vec(&gpu.ctx)).expect("readback step"));
            }
            out
        });
        for (i, (&got, &want)) in decoded.iter().zip(&full_vals).enumerate() {
            assert!(
                (got - want).abs() < 1e-4,
                "{label} kv[{i}]: {got} vs {want}"
            );
        }
        full_vals
    };

    // No biases, untied head.
    let dir = TempDir::new("olmo2-base");
    write(&dir.0, &base_cfg, false, true, kv_out, &[]);
    let cfg = ModelLoader::load_config(dir.0.join("config.json")).expect("cfg");
    assert_eq!(cfg.num_hidden_layers, 2);
    let mut w = WeightsContext::new();
    w.load_model_dir(&dir.0).expect("weights");
    let model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg.clone())
        .build()
        .expect("build olmo2 base");
    assert_eq!(model.architecture(), crate::family::Architecture::Olmo2);
    assert!(model.lm_head.bias.is_none());
    assert!(model.layers.iter().all(|l| l.post_norm));
    assert!(model.layers[0].ffn_norm.is_some());
    assert!(model.layers[0].operator_norm.bias.is_none());
    {
        let Lfm2LayerOp::Attention(attn) = &model.layers[0].op else {
            panic!("expected attention");
        };
        assert_eq!(attn.head_dim, head_dim);
        assert_eq!(attn.rotary_dim, head_dim);
        assert_eq!(attn.num_kv_heads, kv_heads);
        assert_eq!(
            attn.q_norm.as_ref().expect("q_norm").weight.data.shape,
            [hidden]
        );
        assert_eq!(
            attn.k_norm.as_ref().expect("k_norm").weight.data.shape,
            [kv_out]
        );
        for lin in [&attn.q_proj, &attn.k_proj, &attn.v_proj, &attn.o_proj] {
            assert!(lin.bias.is_none());
        }
    }
    let named = model.named_params();
    assert!(named.contains_key("model.layers.0.self_attn.q_norm.weight"));
    assert!(named.contains_key("model.layers.0.self_attn.k_norm.weight"));
    assert!(named.contains_key("model.layers.0.post_attention_layernorm.weight"));
    assert!(named.contains_key("model.layers.0.post_feedforward_layernorm.weight"));
    assert!(!named.keys().any(|k| k.contains("input_layernorm")));
    let values = check_kv(&model, "olmo2 base");

    // attention_bias true: QKV and O projections carry a bias, MLP does not.
    let biased_dir = TempDir::new("olmo2-biased");
    let mut biased_cfg = base_cfg.clone();
    biased_cfg["attention_bias"] = serde_json::json!(true);
    write(&biased_dir.0, &biased_cfg, true, true, kv_out, &[]);
    let cfg = ModelLoader::load_config(biased_dir.0.join("config.json")).expect("cfg");
    let mut biased_w = WeightsContext::new();
    biased_w.load_model_dir(&biased_dir.0).expect("weights");
    let biased_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &biased_w, cfg)
        .build()
        .expect("build olmo2 biased");
    {
        let Lfm2LayerOp::Attention(attn) = &biased_model.layers[0].op else {
            panic!("expected attention");
        };
        for lin in [&attn.q_proj, &attn.k_proj, &attn.v_proj, &attn.o_proj] {
            assert!(lin.bias.is_some());
        }
    }
    assert!(biased_model.layers[0]
        .mlp
        .gate_proj
        .as_ref()
        .is_some_and(|l| l.bias.is_none()));
    assert!(biased_model.layers[0].mlp.up_proj.bias.is_none());
    assert!(biased_model.layers[0].mlp.down_proj.bias.is_none());
    let biased_values = check_kv(&biased_model, "olmo2 attention_bias");
    assert!(biased_values
        .iter()
        .zip(&values)
        .any(|(a, b)| (a - b).abs() > 1e-6));

    // f16 weights stay finite and close to the f32 pass.
    let base_loaded = ModelLoader::load_config(dir.0.join("config.json")).expect("cfg");
    let f16_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, base_loaded)
        .with_f16_weights(true)
        .build()
        .expect("build olmo2 f16");
    let f16_vals = pollster::block_on(
        f16_model
            .forward(&gpu.engine, &ids, 0, None, None)
            .data
            .to_vec(&gpu.ctx),
    )
    .expect("readback f16");
    assert_eq!(f16_vals.len(), values.len());
    assert!(f16_vals.iter().all(|v| v.is_finite()));
    let moved = f16_vals
        .iter()
        .zip(&values)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(moved < 5e-2, "f16 weights moved the logits by {moved}");

    // Tied head loads without lm_head.weight.
    let tied_dir = TempDir::new("olmo2-tied");
    let mut tied_cfg = base_cfg.clone();
    tied_cfg["tie_word_embeddings"] = serde_json::json!(true);
    write(&tied_dir.0, &tied_cfg, false, false, kv_out, &[]);
    let cfg = ModelLoader::load_config(tied_dir.0.join("config.json")).expect("cfg");
    let mut tied_w = WeightsContext::new();
    tied_w.load_model_dir(&tied_dir.0).expect("weights");
    let tied_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &tied_w, cfg)
        .build()
        .expect("build olmo2 tied");
    assert_eq!(
        (
            tied_model.lm_head.in_features(),
            tied_model.lm_head.out_features()
        ),
        (hidden, VOCAB)
    );
    assert!(tied_model.lm_head.bias.is_none());
    let _ = check_kv(&tied_model, "olmo2 tied");

    // Minimal config: transformers 5.27.1 defaults. Omitted keys fill from
    // the defaults (rms_norm_eps 1e-5, rope_theta 10000, attention_bias false,
    // max_position_embeddings 2048, num_key_value_heads = num_attention_heads).
    let min_dir = TempDir::new("olmo2-defaults");
    let min_cfg = serde_json::json!({
        "model_type": "olmo2",
        "hidden_size": hidden,
        "intermediate_size": ffn,
        "num_attention_heads": heads,
        "num_hidden_layers": 2,
        "vocab_size": VOCAB,
        "tie_word_embeddings": true
    });
    // Without num_key_value_heads, the config defaults to one key/value head
    // per query head, so k and v have hidden rows.
    write(&min_dir.0, &min_cfg, false, false, hidden, &[]);
    let cfg = ModelLoader::load_config(min_dir.0.join("config.json")).expect("cfg");
    assert_eq!(cfg.norm_eps, 1e-5);
    assert_eq!(cfg.tie_word_embeddings, Some(true));
    assert_eq!(cfg.max_position_embeddings, Some(2048));
    assert_eq!(cfg.attention_bias, None);
    assert_eq!(cfg.num_key_value_heads, None);
    assert_eq!(cfg.rope_theta, None);
    let mut min_w = WeightsContext::new();
    min_w.load_model_dir(&min_dir.0).expect("weights");
    let min_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &min_w, cfg)
        .build()
        .expect("build olmo2 defaults");
    assert!(min_model.layers[0].post_norm);
    assert!(min_model.layers[0]
        .ffn_norm
        .as_ref()
        .is_some_and(|n| (n.eps - 1e-5).abs() < 1e-9));
    let _ = check_kv(&min_model, "olmo2 defaults");

    // Packed rows: OLMo 2 post_norm blocks the packed path, so
    // `forward_batch_head_rows_packed` returns None. The padded batch's logits
    // for the real tokens equal each row run alone through `forward`.
    let first: Vec<u32> = ids[..6].to_vec();
    let second: Vec<u32> = ids[..5].to_vec();
    let mut second_padded = second.clone();
    second_padded.resize(first.len(), second[second.len() - 1]);
    let rows: [&[u32]; 2] = [&first, &second_padded];
    let lens = [first.len(), second.len()];
    let head: Vec<u32> = (0..(first.len() + second.len()) as u32).collect();
    let padded = model.forward_batch_head_rows(&gpu.engine, &rows, None, &head);
    let padded_vals = pollster::block_on(padded.data.to_vec(&gpu.ctx)).expect("readback padded");
    let packed = model.forward_batch_head_rows_packed(&gpu.engine, (&rows, &lens), None, &head);
    assert!(
        packed.is_none(),
        "olmo2 post_norm rows must fall back to the padded batch"
    );
    let vocab = VOCAB;
    let mut row = 0;
    for (s, &len) in lens.iter().enumerate() {
        let alone = model.forward(&gpu.engine, &rows[s][..len], 0, None, None);
        let alone_vals = pollster::block_on(alone.data.to_vec(&gpu.ctx)).expect("readback alone");
        assert_eq!(alone_vals.len(), len * vocab);
        for p in 0..len {
            let got = &padded_vals[(row + p) * vocab..(row + p + 1) * vocab];
            let want = &alone_vals[p * vocab..(p + 1) * vocab];
            for (a, b) in got.iter().zip(want) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "olmo2 batch row {s} pos {p}: {a} vs {b}"
                );
            }
        }
        row += rows[0].len();
    }

    // The paged path refuses by name.
    let refused = <Lfm2Model as crate::paged::PagedModel>::layer_shapes(&model)
        .expect_err("olmo2 post_norm is refused by the paged path");
    assert!(
        refused.contains("norms after attention and MLP"),
        "olmo2 paged refusal: {refused}"
    );
    assert!(refused.contains("OLMo 2"), "olmo2 paged refusal: {refused}");

    // Refusals.
    let expect_refused = |tag: &str,
                          cfg: &serde_json::Value,
                          attention_bias: bool,
                          head_weight: bool,
                          extra: &[(&str, Vec<usize>, Vec<f32>)],
                          needles: &[&str]| {
        let d = TempDir::new(tag);
        write(
            d.0.as_path(),
            cfg,
            attention_bias,
            head_weight,
            kv_out,
            extra,
        );
        let loaded = ModelLoader::load_config(d.0.join("config.json")).expect("cfg");
        let mut weights = WeightsContext::new();
        weights.load_model_dir(&d.0).expect("weights");
        let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, loaded)
            .build()
            .err()
            .unwrap_or_else(|| panic!("{tag} must be refused"))
            .to_string();
        for needle in needles {
            assert!(err.contains(needle), "{tag}: {err}");
        }
    };

    expect_refused(
        "olmo2-missing-q-norm",
        &base_cfg,
        false,
        true,
        &[("model.layers.0.self_attn.q_norm.weight", vec![], vec![])],
        &["model.layers.0.self_attn.q_norm.weight", "is missing"],
    );
    expect_refused(
        "olmo2-missing-k-norm",
        &base_cfg,
        false,
        true,
        &[("model.layers.1.self_attn.k_norm.weight", vec![], vec![])],
        &["model.layers.1.self_attn.k_norm.weight", "is missing"],
    );
    expect_refused(
        "olmo2-missing-post-ffn-norm",
        &base_cfg,
        false,
        true,
        &[(
            "model.layers.0.post_feedforward_layernorm.weight",
            vec![],
            vec![],
        )],
        &[
            "model.layers.0.post_feedforward_layernorm.weight",
            "is missing",
        ],
    );
    expect_refused(
        "olmo2-q-norm-shape",
        &base_cfg,
        false,
        true,
        &[(
            "model.layers.0.self_attn.q_norm.weight",
            vec![head_dim],
            vec![1.0; head_dim],
        )],
        &[
            "model.layers.0.self_attn.q_norm.weight",
            "one weight per value",
        ],
    );
    expect_refused(
        "olmo2-extra-input-ln",
        &base_cfg,
        false,
        true,
        &[(
            "model.layers.0.input_layernorm.weight",
            vec![hidden],
            vec![1.0; hidden],
        )],
        &[
            "model.layers.0.input_layernorm.weight",
            "no norm before attention",
        ],
    );
    expect_refused(
        "olmo2-extra-q-bias",
        &base_cfg,
        false,
        true,
        &[(
            "model.layers.0.self_attn.q_proj.bias",
            vec![hidden],
            vec![0.0; hidden],
        )],
        &[
            "model.layers.0.self_attn.q_proj.bias",
            "attention_bias is false",
        ],
    );
    expect_refused(
        "olmo2-missing-lm-head",
        &base_cfg,
        false,
        false,
        &[],
        &["lm_head.weight", "tie_word_embeddings is false"],
    );
    let mut sliding_cfg = base_cfg.clone();
    sliding_cfg["layer_types"] = serde_json::json!(["full_attention", "sliding_attention"]);
    expect_refused(
        "olmo2-sliding-layer",
        &sliding_cfg,
        false,
        true,
        &[],
        &["sliding_attention", "only full attention"],
    );
}

#[test]
#[ignore = "needs a GPU"]
fn falcon_checkpoint_loads_prime_heads_mqa_and_refuses_bad_configs() {
    let gpu = gpu();
    let heads = 5usize;
    let head_dim = 8usize;
    let hidden = heads * head_dim;
    let kv_heads = 1usize;
    let kv_out = kv_heads * head_dim;
    let ffn = 64usize;
    let write = |dir: &Path,
                 prefix: &str,
                 cfg: &serde_json::Value,
                 mlp_ffn: usize,
                 head_weight: bool,
                 extra: &[(&str, Vec<usize>, Vec<f32>)]| {
        std::fs::write(dir.join("config.json"), cfg.to_string()).expect("config");
        let mut t = vec![
            (
                format!("{prefix}word_embeddings.weight"),
                vec![VOCAB, hidden],
                det_f32(VOCAB * hidden, 1),
            ),
            (
                format!("{prefix}h.0.input_layernorm.weight"),
                vec![hidden],
                vec![1.0; hidden],
            ),
            (
                format!("{prefix}h.0.input_layernorm.bias"),
                vec![hidden],
                det_f32(hidden, 2),
            ),
            (
                format!("{prefix}h.0.self_attention.query_key_value.weight"),
                vec![hidden + 2 * kv_out, hidden],
                det_f32((hidden + 2 * kv_out) * hidden, 3),
            ),
            (
                format!("{prefix}h.0.self_attention.dense.weight"),
                vec![hidden, hidden],
                det_f32(hidden * hidden, 4),
            ),
            (
                format!("{prefix}h.0.mlp.dense_h_to_4h.weight"),
                vec![mlp_ffn, hidden],
                det_f32(mlp_ffn * hidden, 5),
            ),
            (
                format!("{prefix}h.0.mlp.dense_4h_to_h.weight"),
                vec![hidden, mlp_ffn],
                det_f32(hidden * mlp_ffn, 6),
            ),
            (
                format!("{prefix}ln_f.weight"),
                vec![hidden],
                vec![1.0; hidden],
            ),
            (
                format!("{prefix}ln_f.bias"),
                vec![hidden],
                det_f32(hidden, 7),
            ),
        ];
        if head_weight {
            t.push((
                "lm_head.weight".to_string(),
                vec![VOCAB, hidden],
                det_f32(VOCAB * hidden, 8),
            ));
        }
        for (name, shape, vals) in extra {
            t.push(((*name).to_string(), shape.clone(), vals.clone()));
        }
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = t
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        write_safetensors_f32(dir, &borrowed);
    };

    let base_cfg = serde_json::json!({
        "model_type": "falcon",
        "hidden_size": hidden,
        "ffn_hidden_size": ffn,
        "num_attention_heads": heads,
        "num_kv_heads": heads,
        "num_hidden_layers": 1,
        "max_position_embeddings": 32,
        "vocab_size": VOCAB,
        "layer_norm_epsilon": 1e-5,
        "activation": "gelu",
        "rope_theta": 10000.0,
        "multi_query": true,
        "parallel_attn": true,
        "new_decoder_architecture": false,
        "alibi": false,
        "bias": false,
        "tie_word_embeddings": true
    });

    let dir = TempDir::new("falcon-prime-heads");
    write(&dir.0, "transformer.", &base_cfg, ffn, false, &[]);
    let cfg = ModelLoader::load_config(dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&dir.0).expect("weights");
    let mut model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .expect("build falcon");
    assert_eq!(model.architecture(), crate::family::Architecture::Falcon);
    assert!(model.embed_positions.is_none());
    assert!(model.embedding_norm.is_none());
    assert!(model.lm_head.bias.is_none());
    assert!(model.norm_f.bias.is_some());
    assert!(model.layers[0].operator_norm.bias.is_some());
    assert!(model.layers[0].ffn_norm.is_none());
    assert!(model.layers[0].parallel_residual);
    assert!(model.layers[0].mlp.gate_proj.is_none());
    assert_eq!(model.layers[0].mlp.act, crate::family::Act::GeluErf);
    assert_eq!(model.layers[0].mlp.up_proj.out_features(), ffn);
    assert!(model.layers[0].mlp.up_proj.bias.is_none());
    assert!(model.layers[0].mlp.down_proj.bias.is_none());
    {
        let Lfm2LayerOp::Attention(attn) = &model.layers[0].op else {
            panic!("expected attention");
        };
        assert_eq!(attn.n_heads, heads);
        assert_eq!(attn.num_kv_heads, kv_heads);
        assert_eq!(attn.head_dim, head_dim);
        assert_eq!(attn.rotary_dim, head_dim);
        assert_eq!(attn.window, None);
        assert!(attn.alibi.is_none());
        for lin in [&attn.q_proj, &attn.k_proj, &attn.v_proj, &attn.o_proj] {
            assert!(lin.bias.is_none());
        }
    }
    let named = model.named_params();
    assert!(!named
        .keys()
        .any(|k| k.contains("post_attention_layernorm") || k.contains("ffn_norm")));

    let ids = [1u32, 2, 3, 4, 5, 6];
    let full = model.forward(&gpu.engine, &ids, 0, None, None);
    let full_vals = pollster::block_on(full.data.to_vec(&gpu.ctx)).expect("readback full");
    assert!(full_vals.iter().all(|v| v.is_finite()));

    let cached_decode = |m: &Lfm2Model| {
        ferrotensor_autograd::no_grad(|| {
            let mut cache = m.new_kv_cache(ids.len()).expect("kv cache");
            let prefill = m.forward(&gpu.engine, &ids[..3], 0, Some(&mut cache), None);
            let mut out =
                pollster::block_on(prefill.data.to_vec(&gpu.ctx)).expect("readback prefill");
            for pos in 3..ids.len() {
                let step = m.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
                out.extend(pollster::block_on(step.data.to_vec(&gpu.ctx)).expect("readback step"));
            }
            out
        })
    };

    let unfused_decoded = cached_decode(&model);
    for (i, (&got, &want)) in unfused_decoded.iter().zip(&full_vals).enumerate() {
        assert!(
            (got - want).abs() < 1e-4,
            "falcon unfused kv[{i}]: {got} vs {want}"
        );
    }

    let expected_qkv_decode = usize::from(gpu.engine.fused_decode_ready(&gpu.ctx));
    assert_eq!(
        model
            .enable_fused_decode(&gpu.engine)
            .expect("fused decode"),
        (expected_qkv_decode, 0)
    );
    let fused_decoded = cached_decode(&model);
    for (i, (&got, &want)) in fused_decoded.iter().zip(&full_vals).enumerate() {
        assert!(
            (got - want).abs() < 1e-4,
            "falcon fused kv[{i}]: {got} vs {want}"
        );
    }

    let cfg = ModelLoader::load_config(dir.0.join("config.json")).expect("cfg");
    let lora_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg.clone())
        .with_lora(crate::model_builder::LoRaConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: [
                "q_proj",
                "k_proj",
                "v_proj",
                "self_attention.dense",
                "dense_h_to_4h",
                "dense_4h_to_h",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
        })
        .build()
        .expect("build falcon with lora");
    let lora_names = lora_model.named_lora_params();
    assert_eq!(lora_names.len(), 12);
    assert!(lora_names.contains_key("model.layers.0.self_attn.dense.lora_A.weight"));
    assert!(lora_names.contains_key("model.layers.0.mlp.dense_h_to_4h.lora_A.weight"));
    assert!(lora_names.contains_key("model.layers.0.mlp.dense_4h_to_h.lora_B.weight"));

    let mut fused_proj_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .with_f16_weights(true)
        .with_lora(crate::model_builder::LoRaConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: ["q_proj", "k_proj", "v_proj"]
                .into_iter()
                .map(String::from)
                .collect(),
        })
        .build()
        .expect("build falcon f16");
    assert_eq!(
        fused_proj_model
            .enable_fused_projections_with(
                &gpu.engine,
                crate::FusedMode::Force,
                crate::FuseChoice::ON,
                0
            )
            .expect("fused proj"),
        (1, 0)
    );

    // Unprefixed bare FalconModel weights match the prefixed checkpoint.
    let bare_dir = TempDir::new("falcon-bare");
    write(&bare_dir.0, "", &base_cfg, ffn, false, &[]);
    let cfg = ModelLoader::load_config(bare_dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&bare_dir.0).expect("weights");
    let bare_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .expect("build bare falcon");
    let bare_full = bare_model.forward(&gpu.engine, &ids, 0, None, None);
    let bare_vals = pollster::block_on(bare_full.data.to_vec(&gpu.ctx)).expect("readback bare");
    assert_values_eq("falcon bare vs prefixed", &bare_vals, &full_vals);

    // Omitted keys use transformers 5.27.1 defaults (ffn_hidden_size = 4 * hidden).
    let minimal_dir = TempDir::new("falcon-defaults");
    let minimal_cfg = serde_json::json!({
        "model_type": "falcon",
        "vocab_size": VOCAB,
        "hidden_size": hidden,
        "num_hidden_layers": 1,
        "num_attention_heads": heads
    });
    write(
        &minimal_dir.0,
        "transformer.",
        &minimal_cfg,
        4 * hidden,
        false,
        &[],
    );
    let cfg = ModelLoader::load_config(minimal_dir.0.join("config.json")).expect("cfg");
    let mut w = WeightsContext::new();
    w.load_model_dir(&minimal_dir.0).expect("weights");
    let default_model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, cfg)
        .build()
        .expect("build minimal falcon");
    assert_eq!(default_model.layers[0].mlp.act, crate::family::Act::GeluErf);
    assert_eq!(
        default_model.layers[0].mlp.up_proj.out_features(),
        4 * hidden
    );
    assert!(default_model.layers[0].ffn_norm.is_none());
    assert!(default_model.layers[0].parallel_residual);
    let Lfm2LayerOp::Attention(attn) = &default_model.layers[0].op else {
        panic!("expected attention");
    };
    assert_eq!(attn.num_kv_heads, 1);
    assert_eq!(attn.rotary_dim, head_dim);

    // Refusals: non-7b options, missing untied head and unexpected biases.
    let expect_refused = |tag: &str,
                          cfg: &serde_json::Value,
                          head_weight: bool,
                          extra: &[(&str, Vec<usize>, Vec<f32>)],
                          needle: &str| {
        let d = TempDir::new(tag);
        write(&d.0, "transformer.", cfg, ffn, head_weight, extra);
        let loaded = ModelLoader::load_config(d.0.join("config.json")).expect("cfg");
        let mut weights = WeightsContext::new();
        weights.load_model_dir(&d.0).expect("weights");
        let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, loaded)
            .build()
            .err()
            .unwrap_or_else(|| panic!("{tag} must be refused"))
            .to_string();
        assert!(err.contains(needle), "{tag}: {err}");
    };

    for (tag, key, value) in [
        (
            "falcon-new-arch",
            "new_decoder_architecture",
            serde_json::json!(true),
        ),
        ("falcon-no-mqa", "multi_query", serde_json::json!(false)),
        ("falcon-seq-attn", "parallel_attn", serde_json::json!(false)),
        ("falcon-alibi", "alibi", serde_json::json!(true)),
        ("falcon-bias", "bias", serde_json::json!(true)),
        (
            "falcon-two-ln",
            "num_ln_in_parallel_attn",
            serde_json::json!(2),
        ),
        (
            "falcon-post-ln",
            "apply_residual_connection_post_layernorm",
            serde_json::json!(true),
        ),
    ] {
        let mut cfg = base_cfg.clone();
        cfg[key] = value;
        expect_refused(tag, &cfg, false, &[], key);
    }

    let mut untied_cfg = base_cfg.clone();
    untied_cfg["tie_word_embeddings"] = serde_json::json!(false);
    expect_refused("falcon-no-head", &untied_cfg, false, &[], "lm_head.weight");
    expect_refused(
        "falcon-qkv-bias",
        &base_cfg,
        false,
        &[(
            "transformer.h.0.self_attention.query_key_value.bias",
            vec![hidden + 2 * kv_out],
            vec![0.0; hidden + 2 * kv_out],
        )],
        "query_key_value.bias",
    );
    expect_refused(
        "falcon-head-bias",
        &untied_cfg,
        true,
        &[("lm_head.bias", vec![VOCAB], vec![0.0; VOCAB])],
        "lm_head.bias",
    );
}

#[test]
#[ignore = "needs a GPU"]
fn alibi_table_for_longer_sequence_grows_and_is_shared() {
    let gpu = gpu();
    for heads in [4usize, 6] {
        let alibi = crate::Alibi::new(&gpu.ctx, heads, crate::ALIBI_DEFAULT_POSITIONS);
        let cloned = alibi.clone();

        let short = alibi.table_for(&gpu.ctx, 2);
        let exact = alibi.table_for(&gpu.ctx, 2048);
        assert_eq!(short.shape, [1, heads, 1, 2048]);
        assert_eq!(exact.shape, [1, heads, 1, 2048]);
        assert!(std::ptr::eq(short.buffer(), exact.buffer()));

        let grown = alibi.table_for(&gpu.ctx, 2049);
        assert_eq!(grown.shape, [1, heads, 1, 4096]);
        assert!(!std::ptr::eq(grown.buffer(), exact.buffer()));
        let vals = pollster::block_on(grown.to_vec(&gpu.ctx)).expect("readback");
        assert_eq!(vals.len(), heads * 4096);
        for (h, &slope) in alibi.slopes().iter().enumerate() {
            for k in 0..4096 {
                assert_eq!(vals[h * 4096 + k], slope * k as f32, "head {h}, key {k}");
            }
        }

        let reused = cloned.table_for(&gpu.ctx, 2050);
        assert_eq!(reused.shape, [1, heads, 1, 4096]);
        assert!(std::ptr::eq(grown.buffer(), reused.buffer()));
    }
}
