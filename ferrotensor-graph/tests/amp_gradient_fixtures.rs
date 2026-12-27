//! The float16 (PyTorch AMP) gradient fixtures are whole and agree with their
//! own metadata.
//!
//! `python scripts/gen_gradient_fixtures.py --amp` writes
//! `expected_amp.safetensors` and `cases_amp.json` beside the float32
//! fixtures. This test reads them and the committed float32 ones; it builds no
//! model and needs no GPU.

#![allow(clippy::expect_used, clippy::panic)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

/// `(shape, values)` by name.
type Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Tokens per sequence and vocabulary size of the fixture model.
const SEQ: usize = 8;
const VOCAB: usize = 32;

#[derive(serde::Deserialize, PartialEq, Debug)]
struct Batch {
    rows: Vec<Vec<u32>>,
    targets: Vec<Vec<u32>>,
    masks: Vec<Vec<u8>>,
    trainable_base: bool,
}

#[derive(serde::Deserialize)]
struct F32Fixture {
    cases: BTreeMap<String, F32Case>,
}

#[derive(serde::Deserialize)]
struct F32Case {
    #[serde(flatten)]
    batch: Batch,
    loss: f64,
}

#[derive(serde::Deserialize)]
struct AmpFixture {
    generator: String,
    torch: String,
    device: String,
    dtype: String,
    master_weights: String,
    lora_rank: usize,
    lora_alpha: f64,
    grad_scaler: GradScaler,
    rel_floor: f64,
    largest_gradient_difference: Difference,
    layer_dtypes: BTreeMap<String, String>,
    op_dtypes: BTreeMap<String, Vec<String>>,
    expected_amp_fnv1a64: String,
    cases: BTreeMap<String, AmpCase>,
    overflow: Overflow,
}

#[derive(serde::Deserialize)]
struct GradScaler {
    init_scale: f64,
    backoff_factor: f64,
}

#[derive(serde::Deserialize)]
struct Difference {
    max_abs: f64,
    max_rel: f64,
}

#[derive(serde::Deserialize)]
struct AmpCase {
    #[serde(flatten)]
    batch: Batch,
    loss: f64,
    f32_loss: f64,
    loss_difference: f64,
    loss_scale: f64,
    skipped_steps: i32,
    differences: BTreeMap<String, Difference>,
}

#[derive(serde::Deserialize)]
struct Overflow {
    #[serde(flatten)]
    batch: Batch,
    scaled_weights: BTreeMap<String, f64>,
    loss: Option<f64>,
    overflow_at: String,
    non_finite_gradients: Vec<String>,
    loss_scale_before: f64,
    loss_scale_after: f64,
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn read_bytes(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

fn f32_tensors(bytes: &[u8]) -> Tensors {
    let file = safetensors::SafeTensors::deserialize(bytes).expect("safetensors");
    let mut out = Tensors::new();
    for (name, view) in file.tensors() {
        assert_eq!(view.dtype(), safetensors::Dtype::F32, "{name} is not f32");
        let values: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert!(values.iter().all(|v| v.is_finite()), "{name} is not finite");
        out.insert(name, (view.shape().to_vec(), values));
    }
    out
}

/// The largest absolute and relative difference, taken as the script takes them.
fn difference(amp: &[f32], reference: &[f32], rel_floor: f64) -> Difference {
    let mut largest = Difference {
        max_abs: 0.0,
        max_rel: 0.0,
    };
    for (&a, &e) in amp.iter().zip(reference) {
        let abs = (f64::from(a) - f64::from(e)).abs();
        largest.max_abs = largest.max_abs.max(abs);
        let size = f64::from(e).abs();
        if size > rel_floor {
            largest.max_rel = largest.max_rel.max(abs / size);
        }
    }
    largest
}

fn assert_close(computed: f64, stored: f64, what: &str) {
    assert!(
        (computed - stored).abs() <= 1e-9 * stored.abs() + 1e-12,
        "{what}: the file gives {computed:e}, its metadata {stored:e}"
    );
}

/// FNV-1a of the bytes, as the script stores it.
fn fnv1a64(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{hash:016x}")
}

#[test]
fn amp_fixture_is_whole_and_agrees_with_its_metadata() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gradient_parity");
    let amp: AmpFixture = read_json(&dir.join("cases_amp.json"));
    let float32: F32Fixture = read_json(&dir.join("cases.json"));
    let bytes = read_bytes(&dir.join("expected_amp.safetensors"));
    let tensors = f32_tensors(&bytes);
    let committed = f32_tensors(&read_bytes(&dir.join("expected.safetensors")));

    assert_eq!(amp.generator, "scripts/gen_gradient_fixtures.py --amp");
    assert!(!amp.torch.is_empty() && !amp.device.is_empty());
    assert_eq!(
        (amp.dtype.as_str(), amp.master_weights.as_str()),
        ("float16", "float32")
    );
    assert_eq!((amp.lora_rank, amp.lora_alpha), (4, 8.0));
    let scaler = &amp.grad_scaler;
    assert_eq!((scaler.init_scale, scaler.backoff_factor), (65536.0, 0.5));
    // Matrix products ran in float16, the norms and the loss in float32.
    for (layer, dtype) in [
        ("model.layers.0.self_attn.q_proj", "float16"),
        ("model.layers.1.mlp.down_proj", "float16"),
        ("lm_head", "float16"),
        ("model.norm.weight", "float32"),
    ] {
        assert_eq!(
            amp.layer_dtypes.get(layer).map(String::as_str),
            Some(dtype),
            "{layer}"
        );
    }
    for op in ["softmax", "cross_entropy"] {
        assert_eq!(
            amp.op_dtypes.get(op),
            Some(&vec!["float32".to_string()]),
            "{op}"
        );
    }

    let cases: Vec<&str> = amp.cases.keys().map(String::as_str).collect();
    assert_eq!(cases, ["batch", "batch4", "full", "masked", "single"]);
    let mut names = BTreeSet::new();
    let mut largest = Difference {
        max_abs: 0.0,
        max_rel: 0.0,
    };
    for (case, entry) in &amp.cases {
        let rows = entry.batch.rows.len();
        // A case of the float32 fixtures is the same batch with the same
        // float32 loss; the others carry their float32 values themselves.
        let shared = float32.cases.get(case);
        if let Some(reference) = shared {
            assert_eq!(entry.batch, reference.batch, "{case}");
            assert_eq!(entry.f32_loss, reference.loss, "{case}");
        }
        assert_close(
            (entry.loss - entry.f32_loss).abs(),
            entry.loss_difference,
            case,
        );
        let scale = scaler.init_scale * scaler.backoff_factor.powi(entry.skipped_steps);
        assert_eq!(entry.loss_scale, scale, "{case}");

        for (name, stored) in &entry.differences {
            let key = match name.as_str() {
                "logits" => format!("logits.{case}"),
                name => format!("grad.{case}.{name}"),
            };
            let (shape, values) = tensors
                .get(&key)
                .unwrap_or_else(|| panic!("no tensor {key}"));
            let reference = match shared {
                Some(_) => committed.get(&key),
                None => tensors.get(&format!("f32.{key}")),
            };
            let (f32_shape, f32_values) =
                reference.unwrap_or_else(|| panic!("no float32 value of {key}"));
            assert_eq!(shape, f32_shape, "{key}");
            let computed = difference(values, f32_values, amp.rel_floor);
            assert_close(computed.max_abs, stored.max_abs, &key);
            assert_close(computed.max_rel, stored.max_rel, &key);
            if name == "logits" {
                assert_eq!(shape, &[rows, SEQ, VOCAB], "{key}");
                for &v in values {
                    assert_eq!(half::f16::from_f32(v).to_f32(), v, "{key} is not float16");
                }
            } else {
                largest.max_abs = largest.max_abs.max(computed.max_abs);
                largest.max_rel = largest.max_rel.max(computed.max_rel);
            }
            if shared.is_none() {
                names.insert(format!("f32.{key}"));
            }
            names.insert(key);
        }
    }
    let stored: BTreeSet<String> = tensors.keys().cloned().collect();
    assert_eq!(stored, names, "tensors of expected_amp.safetensors");
    for key in committed.keys().filter(|k| k.starts_with("grad.")) {
        assert!(names.contains(key), "no float16 value of {key}");
    }
    let overall = &amp.largest_gradient_difference;
    assert_close(largest.max_abs, overall.max_abs, "largest max_abs");
    assert_close(largest.max_rel, overall.max_rel, "largest max_rel");

    // The first two rows of `batch4` are the `batch` case, and no row reads
    // another: its float32 logits are those of the committed fixture.
    let two = &committed["logits.batch"].1;
    let four = &tensors["f32.logits.batch4"].1;
    assert_eq!(amp.cases["batch4"].batch.rows.len(), 4);
    assert_eq!(
        amp.cases["batch4"].batch.rows[..2],
        float32.cases["batch"].batch.rows
    );
    for (i, (a, b)) in four.iter().zip(two).enumerate() {
        assert!((a - b).abs() <= 1e-5, "logit {i}: {a} against {b}");
    }

    let overflow = &amp.overflow;
    assert_eq!(overflow.batch, float32.cases["batch"].batch);
    assert_eq!(
        overflow
            .scaled_weights
            .get("model.layers.0.mlp.up_proj.weight"),
        Some(&262_144.0)
    );
    assert_eq!(overflow.overflow_at, "model.layers.0.mlp.up_proj");
    assert_eq!(overflow.loss, None);
    assert!(!overflow.non_finite_gradients.is_empty());
    for gradient in &overflow.non_finite_gradients {
        let key = format!("grad.batch.{gradient}");
        assert!(committed.contains_key(&key), "{key}");
    }
    assert_eq!(
        (overflow.loss_scale_before, overflow.loss_scale_after),
        (65536.0, 32768.0)
    );

    // Last, so that a check above names a wrong value first.
    assert_eq!(
        fnv1a64(&bytes),
        amp.expected_amp_fnv1a64,
        "expected_amp.safetensors changed"
    );
}
