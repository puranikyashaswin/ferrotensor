//! The draft head of Muse Glimmer 1.5 as the builder stores it, against its
//! checkpoint: the product of every matrix with random inputs, every norm,
//! convolution and table, and the first step of the head's pass against
//! `scripts/muse_draft_reference.py`. Run it with:
//!
//! ```text
//! FERROTENSOR_MUSE_DRAFT_FIXTURE=DIR FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test -p ferrotensor-graph --test gpu_muse_draft -- --ignored --test-threads=1
//! ```
//!
//! where `DIR` holds a head in the released INT4 layout (`config.json` and
//! `model.safetensors`, and the script's `expected.safetensors` for the last
//! check), or several such directories separated by `:`; without it the test is
//! skipped.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{DType, UnifiedTensor};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::muse_draft::MuseDraft;
use ferrotensor_graph::Linear;
use ferrotensor_loader::draft_config::load_draft_config;
use ferrotensor_loader::WeightsContext;
use safetensors::{Dtype, SafeTensors};
use std::path::{Path, PathBuf};

fn fixtures() -> Vec<PathBuf> {
    std::env::var("FERROTENSOR_MUSE_DRAFT_FIXTURE")
        .map(|v| {
            v.split(':')
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default()
}

fn pairs(bytes: &[u8]) -> impl Iterator<Item = [u8; 2]> + '_ {
    let (pairs, _) = bytes.as_chunks::<2>();
    pairs.iter().copied()
}

/// The values of a BF16 tensor, which are exact in f32.
fn bf16(st: &SafeTensors<'_>, name: &str) -> Vec<f32> {
    let t = st.tensor(name).unwrap();
    assert_eq!(t.dtype(), Dtype::BF16, "{name}");
    pairs(t.data())
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
        .collect()
}

/// Writes a row of a weight, by its index.
type DecodeRow = Box<dyn Fn(usize, &mut [f64])>;

/// `rows` rows of inputs `x` times the transposed weight `[n, k]` of `prefix`, in
/// f64: an INT4 one with the minimum of each group rounded once to f16, as the
/// 4-bit format holds it.
fn product(st: &SafeTensors<'_>, prefix: &str, x: &[f32], rows: usize) -> Vec<f64> {
    let k = x.len() / rows;
    let decode: DecodeRow = match st.tensor(&format!("{prefix}.weight")) {
        Ok(t) => {
            let w = bf16(st, &format!("{prefix}.weight"));
            assert_eq!(t.shape()[1], k, "{prefix}");
            Box::new(move |row, out| {
                for (o, w) in out.iter_mut().zip(&w[row * k..]) {
                    *o = f64::from(*w);
                }
            })
        }
        Err(_) => {
            let codes = st.tensor(&format!("{prefix}.weight_packed")).unwrap();
            assert_eq!(codes.shape()[1] * 2, k, "{prefix}");
            let halves = |part: &str| -> Vec<f32> {
                let t = st.tensor(&format!("{prefix}.{part}")).unwrap();
                pairs(t.data())
                    .map(|b| half::f16::from_le_bytes(b).to_f32())
                    .collect()
            };
            let (scales, offsets) = (halves("weight_scale"), halves("weight_offset"));
            let codes = codes.data().to_vec();
            Box::new(move |row, out| {
                for (i, o) in out.iter_mut().enumerate() {
                    let group = row * (k / 256) + i / 256;
                    let byte = codes[(row * k + i) / 2];
                    let code = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
                    let min = half::f16::from_f32(offsets[group] * scales[group]);
                    *o = f64::from(code) * f64::from(scales[group]) + f64::from(min.to_f32());
                }
            })
        }
    };
    let shape = |name: String| st.tensor(&name).map(|t| t.shape()[0]);
    let n = shape(format!("{prefix}.weight"))
        .or_else(|_| shape(format!("{prefix}.weight_packed")))
        .unwrap();
    let mut out = vec![0.0; rows * n];
    let mut weight = vec![0.0; k];
    for col in 0..n {
        decode(col, &mut weight);
        for (row, x) in x.chunks(k).enumerate() {
            out[row * n + col] = x.iter().zip(&weight).map(|(x, w)| f64::from(*x) * w).sum();
        }
    }
    out
}

fn random(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6_364_136_223_846_793_005) | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Largest difference over the largest expected magnitude.
fn rel_err(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1e-300f64, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .map(|(a, b)| (f64::from(*a) - b).abs())
        .fold(0.0, f64::max)
        / scale
}

struct Checked<'a> {
    gpu: &'a common::Gpu,
    st: SafeTensors<'a>,
    worst: f64,
    matrices: usize,
}

impl Checked<'_> {
    /// The values of `t`, whose f16 pairs come back as the bits of an f32.
    fn read(&self, t: &UnifiedTensor) -> Vec<f32> {
        let words = pollster::block_on(t.to_vec(&self.gpu.ctx)).unwrap();
        if t.dtype != DType::FP16 {
            return words;
        }
        let halves = |w: f32| [w.to_bits() as u16, (w.to_bits() >> 16) as u16];
        let halves = words.into_iter().flat_map(halves);
        halves.map(|h| half::f16::from_bits(h).to_f32()).collect()
    }

    /// The stored `weight` against the columns of the checkpoint's `prefixes`.
    fn matrix(&mut self, weight: &Linear, prefixes: &[String]) {
        const ROWS: usize = 2;
        let (k, n) = (weight.in_features(), weight.out_features());
        let x = random(ROWS * k, 31 + self.matrices as u64);
        let input = UnifiedTensor::new(&self.gpu.ctx, &x, &[1, ROWS, k]);
        let input = Tensor::frozen(self.gpu.ctx.clone(), input);
        let got = self.read(&weight.forward(&self.gpu.engine, &input).data);
        let mut want = vec![0.0; ROWS * n];
        let mut first = 0;
        for prefix in prefixes {
            let part = product(&self.st, prefix, &x, ROWS);
            let width = part.len() / ROWS;
            for (row, part) in part.chunks(width).enumerate() {
                want[row * n + first..][..width].copy_from_slice(part);
            }
            first += width;
            self.matrices += 1;
        }
        assert_eq!(first, n, "{prefixes:?}");
        let err = rel_err(&got, &want);
        // A float matrix is stored in f16, which holds every bf16 down to 2^-14.
        assert!(err < 1e-5, "{prefixes:?}: {err:.2e}");
        self.worst = self.worst.max(err);
    }

    /// A tensor kept as it is, or in f16, whose smallest step is 2^-24.
    fn values(&self, got: &UnifiedTensor, name: &str) {
        let (got, want) = (self.read(got), bf16(&self.st, name));
        assert_eq!(got.len(), want.len(), "{name}");
        let off = |(g, w): (&f32, &f32)| (g - w).abs() > 2f32.powi(-25);
        assert!(!got.iter().zip(&want).any(off), "{name}");
    }
}

fn check(gpu: &common::Gpu, dir: &Path, head: &MuseDraft) {
    let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
    let mut c = Checked {
        gpu,
        st: SafeTensors::deserialize(&bytes).unwrap(),
        worst: 0.0,
        matrices: 0,
    };
    c.matrix(&head.fc, &["fc".into()]);
    c.values(&head.context_norm.weight.data, "hidden_norm.weight");
    c.values(&head.norm.weight.data, "norm.weight");
    let mut context_kv = Vec::new();
    for (l, layer) in head.layers.iter().enumerate() {
        let at = |names: &[&str]| -> Vec<String> {
            names.iter().map(|n| format!("layers.{l}.{n}")).collect()
        };
        let (q, k, v) = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj");
        c.matrix(&layer.qkv, &at(&[q, k, v]));
        context_kv.extend(at(&[k, v]));
        c.matrix(&layer.o_proj, &at(&["self_attn.o_proj"]));
        let gate_up = at(&["mlp.gate_proj", "mlp.up_proj"]);
        for (weight, names) in layer
            .gate_up
            .iter()
            .zip(gate_up.chunks(2 / layer.gate_up.len()))
        {
            c.matrix(weight, names);
        }
        c.matrix(&layer.down_proj, &at(&["mlp.down_proj"]));
        for (norm, name) in [
            (&layer.input_norm, "input_layernorm"),
            (&layer.post_norm, "post_attention_layernorm"),
        ] {
            c.values(&norm.weight.data, &format!("layers.{l}.{name}.weight"));
        }
        let norms =
            ["q_norm", "k_norm"].map(|n| bf16(&c.st, &format!("layers.{l}.self_attn.{n}.weight")));
        assert_eq!(c.read(&layer.head_norms), norms.concat(), "layer {l}");
        for (conv, name) in [
            (&layer.attention_conv, "attention_conv"),
            (&layer.mlp_conv, "mlp_conv"),
        ] {
            c.values(&conv.base, &format!("layers.{l}.{name}.base_kernel"));
            c.matrix(&conv.share, &at(&[&format!("{name}.kernel_projection")]));
        }
    }
    c.matrix(&head.context_kv, &context_kv);
    let selector = "candidate_selector";
    c.matrix(
        &head.selector.hidden,
        &[format!("{selector}.hidden_projection")],
    );
    for (table, name) in [
        (&head.selector.previous, "predecessor_codebook"),
        (&head.selector.next, "successor_codebook"),
    ] {
        let want = bf16(&c.st, &format!("{selector}.{name}"));
        assert!(table.iter().map(|v| v.to_f32()).eq(want), "{name}");
    }
    eprintln!(
        "{}: {} matrices within {:.2e} of the checkpoint's",
        dir.display(),
        c.matrices,
        c.worst
    );
}

/// The first step of the head's pass on the reference's layer outputs.
fn check_context(gpu: &common::Gpu, dir: &Path, head: &MuseDraft) {
    let Ok(bytes) = std::fs::read(dir.join("expected.safetensors")) else {
        return;
    };
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let read = |name: &str| -> (Vec<f32>, Vec<usize>) {
        let t = st.tensor(name).unwrap();
        let (quads, _) = t.data().as_chunks::<4>();
        let values = quads.iter().map(|q| f32::from_le_bytes(*q)).collect();
        (values, t.shape().to_vec())
    };
    let ((states, shape), (want, _)) = (read("states"), read("context"));
    let tensors: Vec<Tensor> = states
        .chunks(shape[1] * shape[2])
        .map(|s| {
            let t = UnifiedTensor::new(&gpu.ctx, s, &[1, shape[1], shape[2]]);
            Tensor::frozen(gpu.ctx.clone(), t)
        })
        .collect();
    let got = head.context(&gpu.engine, &tensors);
    let got = pollster::block_on(got.data.to_vec(&gpu.ctx)).unwrap();
    let want: Vec<f64> = want.into_iter().map(f64::from).collect();
    let err = rel_err(&got, &want);
    eprintln!("{}: the context within {err:.2e}", dir.display());
    assert!(err < 1e-5, "{}: {err}", dir.display());
}

#[test]
#[ignore = "needs a GPU"]
fn the_stored_head_is_the_checkpoints() {
    let dirs = fixtures();
    if dirs.is_empty() {
        eprintln!("FERROTENSOR_MUSE_DRAFT_FIXTURE is not set: skipped");
        return;
    }
    let gpu = common::gpu();
    // Products to f32 accuracy, on a device with cooperative matrices too.
    let active = gpu.engine.coop_matmul_active();
    gpu.engine.set_coop_routed(false);
    for dir in dirs {
        let (config, draft) = load_draft_config(&dir.join("config.json")).unwrap();
        let mut weights = WeightsContext::new();
        weights
            .load_file(dir.join("model.safetensors").to_str().unwrap())
            .unwrap();
        let head = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
            .build_muse_draft(&draft)
            .unwrap();
        check(&gpu, &dir, &head);
        check_context(&gpu, &dir, &head);
    }
    gpu.engine.set_coop_routed(active);
}
