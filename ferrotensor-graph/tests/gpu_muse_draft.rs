//! The draft head of Muse Glimmer 1.5. As the builder stores it, against its
//! checkpoint: the product of every matrix with random inputs, every norm,
//! convolution and table. What it computes, against the float64 reference of
//! `scripts/muse_draft_reference.py`: the context, the candidates with their logits
//! and the drafted tokens. And the text of Muse with it, which is that of Muse
//! alone. Run with:
//!
//! ```text
//! FERROTENSOR_MUSE_TINY_FIXTURE=MUSE_DIR \
//! FERROTENSOR_MUSE_DRAFT_FIXTURE=DRAFT_DIR FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test -p ferrotensor-graph --test gpu_muse_draft -- --ignored --test-threads=1
//! ```
//!
//! where `MUSE_DIR` is an INT4 checkpoint of `scripts/muse_reference.py` and
//! `DRAFT_DIR` the head made for it. Without them the tests print a skip line, or
//! fail when `FERROTENSOR_REQUIRE_FIXTURES=1`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "../../ferrotensor-backend/tests/support/mod.rs"]
mod support;

use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{DType, TopRow, UnifiedTensor, PAGE};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::muse::MuseModel;
use ferrotensor_graph::muse_draft::{DraftedMuse, MuseDraft};
use ferrotensor_graph::paged::{
    CacheLimits, Conversations, Drafter, PagedModel, Part, Sequence, Step, Wanted,
};
use ferrotensor_graph::Linear;
use ferrotensor_loader::draft_config::load_draft_config;
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::WeightsContext;
use safetensors::{Dtype, SafeTensors};
use std::path::{Path, PathBuf};

const MUSE: &str = "FERROTENSOR_MUSE_TINY_FIXTURE";
const DRAFT: &str = "FERROTENSOR_MUSE_DRAFT_FIXTURE";

/// The INT4 one of the Muse fixtures. Without one the test is skipped, as without a
/// fixture.
fn int4_muse_dir() -> Option<PathBuf> {
    let dirs = support::fixture_dirs(MUSE)?;
    let int4 = dirs.into_iter().find(|dir| {
        let mut weights = WeightsContext::new();
        weights.load_model_dir(dir).unwrap();
        let packed = "model.language_model.embed_tokens.weight_packed";
        weights.get_tensor_info(packed).unwrap().is_some()
    });
    if int4.is_none() {
        let required = std::env::var("FERROTENSOR_REQUIRE_FIXTURES").is_ok_and(|v| v == "1");
        assert!(!required, "{MUSE} names no INT4 checkpoint");
        eprintln!("skipped: {MUSE} names no INT4 checkpoint");
    }
    int4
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

/// NaN-safe largest difference over the largest expected magnitude.
fn rel_err(got: &[f32], want: &[f64]) -> f64 {
    support::max_rel_diff_f64(got, want, 1e-300)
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
        assert!(err.is_finite() && err < 1e-5, "{prefixes:?}: {err:.2e}");
        self.worst = self.worst.max(err);
    }

    /// A tensor kept as it is, or in f16, whose smallest step is 2^-24.
    fn values(&self, got: &UnifiedTensor, name: &str) {
        let (got, want) = (self.read(got), bf16(&self.st, name));
        assert_eq!(got.len(), want.len(), "{name}");
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                g.is_finite() && (g - w).abs() <= 2f32.powi(-25),
                "{name}[{i}]: got {g}, want {w}"
            );
        }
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
        let stored = c.st.tensor(&format!("{selector}.{name}")).unwrap();
        let want = pairs(stored.data()).map(u16::from_le_bytes);
        assert!(table.iter().copied().eq(want), "{name}");
    }
    eprintln!(
        "{}: {} matrices within {:.2e} of the checkpoint's",
        dir.display(),
        c.matrices,
        c.worst
    );
}

fn read_expected_f32(st: &SafeTensors<'_>, name: &str) -> (Vec<f32>, Vec<usize>) {
    let t = st.tensor(name).unwrap();
    let (quads, _) = t.data().as_chunks::<4>();
    let values = quads.iter().map(|q| f32::from_le_bytes(*q)).collect();
    (values, t.shape().to_vec())
}

/// The first step of the head's pass on the reference's layer outputs.
fn check_context(gpu: &common::Gpu, dir: &Path, head: &MuseDraft) {
    let bytes = std::fs::read(dir.join("expected.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let ((states, shape), (want, _)) = (
        read_expected_f32(&st, "states"),
        read_expected_f32(&st, "context"),
    );
    let tensors: Vec<Tensor> = states
        .chunks(shape[1] * shape[2])
        .map(|s| {
            let t = UnifiedTensor::new(&gpu.ctx, s, &[1, shape[1], shape[2]]);
            Tensor::frozen(gpu.ctx.clone(), t)
        })
        .collect();
    let got = head.context(&gpu.engine, &tensors).unwrap();
    let got = pollster::block_on(got.data.to_vec(&gpu.ctx)).unwrap();
    let want: Vec<f64> = want.into_iter().map(f64::from).collect();
    let err = rel_err(&got, &want);
    eprintln!("{}: the context within {err:.2e}", dir.display());
    assert!(err.is_finite() && err < 1e-5, "{}: {err}", dir.display());
}

fn load_draft(gpu: &common::Gpu, dir: &Path) -> MuseDraft {
    let (config, draft) = load_draft_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).unwrap();
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_muse_draft(&draft)
        .unwrap()
}

/// Muse, its draft head and the directory of the head.
fn load_muse_and_draft(gpu: &common::Gpu) -> Option<(MuseModel, MuseDraft, PathBuf)> {
    let muse_dir = int4_muse_dir()?;
    let draft_dir = support::fixture_dir(DRAFT)?;
    let (config, muse) = load_muse_config(&muse_dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&muse_dir).unwrap();
    let muse = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_muse(&muse)
        .unwrap();
    Some((muse, load_draft(gpu, &draft_dir), draft_dir))
}

fn argmax_rows(gpu: &common::Gpu, logits: &Tensor) -> Vec<u32> {
    let shape = &logits.data.shape;
    let rows = shape.iter().product::<usize>() / shape.last().copied().unwrap_or(1).max(1);
    let best = UnifiedTensor::empty(&gpu.ctx, &[rows]);
    gpu.engine.argmax_rows(&gpu.ctx, &logits.data, &best);
    pollster::block_on(best.to_vec(&gpu.ctx))
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn cache(model: &dyn PagedModel, gpu: &common::Gpu, bytes: u64) -> Conversations {
    let limits = CacheLimits {
        bytes,
        context: 1024,
        chunk: 64,
        dtype: DType::FP32,
        max_states: None,
    };
    Conversations::new(model, &gpu.engine, limits).unwrap()
}

fn read_all(gpu: &common::Gpu, tensors: &[UnifiedTensor]) -> Vec<Vec<f32>> {
    let read = |t: &UnifiedTensor| pollster::block_on(t.to_vec(&gpu.ctx)).unwrap();
    tensors.iter().map(read).collect()
}

/// Runs `ids` in one step and returns the most likely token after each.
fn run(
    (gpu, model, convs): (&common::Gpu, &dyn PagedModel, &mut Conversations),
    sequence: &mut Sequence,
    ids: &[u32],
) -> Vec<u32> {
    let part = Part {
        sequence,
        ids,
        logits: Wanted::All,
    };
    let logits = convs.run(model, &gpu.engine, &mut [part]).unwrap();
    argmax_rows(gpu, &logits.unwrap())
}

#[test]
#[ignore = "needs a GPU"]
fn the_stored_head_is_the_checkpoints() {
    let Some(dir) = support::fixture_dir(DRAFT) else {
        return;
    };
    let gpu = common::gpu();
    // Products to f32 accuracy, on a device with cooperative matrices too.
    gpu.engine.set_coop_routed(false);
    let head = load_draft(&gpu, &dir);
    check(&gpu, &dir, &head);
    check_context(&gpu, &dir, &head);
}

#[test]
#[ignore = "needs a GPU"]
fn the_candidates_and_the_drafted_tokens_are_the_references() {
    let gpu = common::gpu();
    let Some((muse, draft, dir)) = load_muse_and_draft(&gpu) else {
        return;
    };
    gpu.engine.set_coop_routed(false);
    let (block, top_k) = (draft.config.block_size, draft.config.selector_top_k);
    let drafted = DraftedMuse::new(muse, draft).unwrap();

    let bytes = std::fs::read(dir.join("expected.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let ids = |name| -> Vec<u32> {
        let (values, _) = read_expected_f32(&st, name);
        values.into_iter().map(|v| v as u32).collect()
    };
    let (tokens, at) = (ids("tokens"), ids("at"));
    let (candidates, want_drafted) = (ids("candidates"), ids("drafted"));
    let (want_logits, shape) = read_expected_f32(&st, "logits");
    assert_eq!(shape, [at.len(), block - 1, top_k]);

    // A sequence for each position of the reference, and all their blocks in one pass.
    let mut convs = cache(&drafted, &gpu, 64 << 20);
    let mut sequences: Vec<Sequence> = at
        .iter()
        .map(|&p| {
            let before = &tokens[..p as usize];
            let begin = convs.begin(&gpu.engine, before, before.len() + block);
            let mut sequence = begin.unwrap().sequence;
            for ids in before.chunks(64) {
                run((&gpu, &drafted, &mut convs), &mut sequence, ids);
                convs.advance(&mut sequence, ids).unwrap();
            }
            sequence
        })
        .collect();
    // One of the blocks begins in a page and ends in the next.
    let crosses = |p: usize| p / PAGE < (p + block - 1) / PAGE;
    assert!(at.iter().any(|&p| crosses(p as usize)));
    let last: Vec<u32> = at.iter().map(|&p| tokens[p as usize]).collect();
    let mut blocks: Vec<(&mut Sequence, u32)> =
        sequences.iter_mut().zip(last.iter().copied()).collect();
    let pass = convs.draft(&drafted, &gpu.engine, &mut blocks).unwrap();
    let read = read_all(&gpu, &pass.tensors);

    // The kernel may give more of the largest values of a row than were asked for.
    let entries: Vec<(u32, f32)> = TopRow::parse(&read[0])
        .iter()
        .flat_map(|top| top.as_ref().unwrap().entries[..top_k].to_vec())
        .collect();
    let (got, got_logits): (Vec<u32>, Vec<f32>) = entries.into_iter().unzip();
    assert_eq!(got, candidates);
    let want: Vec<f64> = want_logits.into_iter().map(f64::from).collect();
    let err = rel_err(&got_logits, &want);
    eprintln!("the candidates' logits within {err:.2e} of the largest");
    assert!(err < 1e-4, "{err}");
    assert_eq!(pass.choose(&drafted, &read).concat(), want_drafted);
}

#[test]
#[ignore = "needs a GPU"]
fn muse_with_its_draft_head_writes_the_text_of_muse_alone() {
    let gpu = common::gpu();
    let Some((muse, draft, dir)) = load_muse_and_draft(&gpu) else {
        return;
    };
    // The most likely tokens of steps of one row and of several are the same on the f32
    // kernels alone.
    gpu.engine.set_coop_routed(false);
    let bytes = std::fs::read(dir.join("expected.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let (tokens, _) = read_expected_f32(&st, "tokens");
    let prompt: Vec<u32> = tokens.into_iter().take(6).map(|v| v as u32).collect();
    const NEW: usize = 16;

    let mut convs = cache(&muse, &gpu, 64 << 20);
    let begin = convs.begin(&gpu.engine, &prompt, prompt.len() + NEW);
    let mut sequence = begin.unwrap().sequence;
    let mut alone: Vec<u32> = Vec::new();
    while alone.len() < NEW {
        let ids = match alone.last() {
            None => prompt.clone(),
            Some(&last) => vec![last],
        };
        let after = run((&gpu, &muse, &mut convs), &mut sequence, &ids);
        convs.advance(&mut sequence, &ids).unwrap();
        let next = *after.last().unwrap();
        alone.push(next);
    }

    // The proposals of a head with random weights are hardly ever right, so the second
    // round takes the first three of each block from the text above and a wrong fourth.
    let vocab = muse.vocab_size().unwrap() as u32;
    let drafted = DraftedMuse::new(muse, draft).unwrap();
    for right in [0, 3] {
        let mut convs = cache(&drafted, &gpu, 64 << 20);
        let total = prompt.len() + NEW + drafted.block();
        let mut sequence = convs.begin(&gpu.engine, &prompt, total).unwrap().sequence;
        let after = run((&gpu, &drafted, &mut convs), &mut sequence, &prompt);
        convs.advance(&mut sequence, &prompt).unwrap();
        let mut text = vec![*after.last().unwrap()];
        let mut accepted = 0;
        while text.len() < NEW {
            let last = *text.last().unwrap();
            let pass = convs
                .draft(&drafted, &gpu.engine, &mut [(&mut sequence, last)])
                .unwrap();
            let read = read_all(&gpu, &pass.tensors);
            let mut proposed = pass.choose(&drafted, &read).concat();
            assert_eq!(proposed.len(), drafted.block() - 1);
            if right > 0 {
                let known = &alone[text.len()..];
                for (i, token) in proposed.iter_mut().enumerate() {
                    let known = known.get(i).copied().unwrap_or(0);
                    *token = if i < right {
                        known
                    } else {
                        (known + 1) % vocab
                    };
                }
            }
            let ids = [&[last], &proposed[..]].concat();
            let after = run((&gpu, &drafted, &mut convs), &mut sequence, &ids);
            let same = proposed.iter().zip(&after).take_while(|(p, a)| p == a);
            let same = same.count();
            convs.advance(&mut sequence, &ids[..=same]).unwrap();
            text.extend(&after[..=same]);
            accepted += same;
        }
        text.truncate(NEW);
        assert_eq!(text, alone, "{right} right proposals in a block");
        assert!(accepted >= right, "{accepted} proposals accepted");
        convs.finish(sequence);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_head_that_does_not_fit_the_model_is_refused() {
    let gpu = common::gpu();
    let Some((mut muse, mut draft, _)) = load_muse_and_draft(&gpu) else {
        return;
    };
    // A token more than Muse has.
    let rank = draft.config.selector_rank;
    draft.selector.previous.extend(vec![0; rank]);
    let err = DraftedMuse::new(muse, draft).err().unwrap();
    assert!(err.contains("vocabulary"), "{err}");

    // A layer that Muse does not have.
    (muse, draft, _) = load_muse_and_draft(&gpu).unwrap();
    let reads = *draft.config.target_layer_ids.last().unwrap();
    muse.layers.truncate(reads);
    let err = DraftedMuse::new(muse, draft).err().unwrap();
    assert!(err.contains(&format!("layer {reads}")), "{err}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_head_with_weights_that_it_does_not_read_is_refused() {
    let (Some(muse), Some(dir)) = (int4_muse_dir(), support::fixture_dir(DRAFT)) else {
        return;
    };
    let gpu = common::gpu();
    // An output head of its own would give other proposals than Muse's.
    let (config, draft) = load_draft_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_file(dir.join("model.safetensors")).unwrap();
    let both = common::TempDir::new("muse-draft-and-head");
    let other = both.path().join("other.safetensors");
    std::fs::copy(muse.join("model.safetensors"), &other).unwrap();
    weights.load_file(&other).unwrap();
    let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_muse_draft(&draft)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("does not read"), "{err}");
    assert!(err.contains("lm_head.weight_packed"), "{err}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_device_that_cannot_build_the_convolution_is_refused_before_the_weights_are_read() {
    let Some(dir) = support::fixture_dir(DRAFT) else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.refuse_muse_kernels("no such shader");
    let (config, draft) = load_draft_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&dir).unwrap();
    let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_muse_draft(&draft)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("convolution of a draft head"), "{err}");
    assert!(err.contains("no such shader"), "{err}");
    assert!(weights.tensors_read().is_empty());
}

#[test]
#[ignore = "needs a GPU"]
fn a_block_goes_into_the_reserved_pages_and_gives_them_back() {
    let gpu = common::gpu();
    let Some((muse, draft, _)) = load_muse_and_draft(&gpu) else {
        return;
    };
    let drafted = DraftedMuse::new(muse, draft).unwrap();
    let block = drafted.block();
    let mut convs = cache(&drafted, &gpu, 64 << 20);
    let mut begin = |filled: usize, total: usize| {
        let mut sequence = convs.begin(&gpu.engine, &[1], total).unwrap().sequence;
        convs.pretend(&mut sequence, &vec![1; filled]).unwrap();
        sequence
    };
    // At the end of a page: the one has room for the block, which starts a new page, and
    // the other was begun for one token less.
    let (mut room, mut full) = (begin(PAGE, PAGE + block), begin(PAGE, PAGE + block - 1));
    let held = convs.book().held();
    let pass = convs
        .draft(&drafted, &gpu.engine, &mut [(&mut full, 1), (&mut room, 2)])
        .unwrap();
    assert_eq!(convs.book().held(), held);
    let read = read_all(&gpu, &pass.tensors);
    let proposed = pass.choose(&drafted, &read);
    assert_eq!([proposed[0].len(), proposed[1].len()], [0, block - 1]);

    // Nobody has room: no pass, and no error.
    let pass = convs
        .draft(&drafted, &gpu.engine, &mut [(&mut full, 1)])
        .unwrap();
    assert!(pass.tensors.is_empty());
    assert_eq!(pass.choose(&drafted, &[]), [[0u32; 0]]);

    // A sequence of another cache.
    let mut other = cache(&drafted, &gpu, 64 << 20);
    let mut foreign = other.begin(&gpu.engine, &[1], 64).unwrap().sequence;
    let refused = convs.draft(&drafted, &gpu.engine, &mut [(&mut foreign, 1)]);
    assert!(refused.is_err());
}

/// A head whose pass fails.
struct Broken(std::ops::Range<usize>);

impl Drafter for Broken {
    fn block(&self) -> usize {
        8
    }

    fn layers(&self) -> std::ops::Range<usize> {
        self.0.clone()
    }

    fn draft_step(
        &self,
        _engine: &ferrotensor_backend::ComputeEngine,
        _last: &[u32],
        _step: Step<'_>,
    ) -> Result<Vec<UnifiedTensor>, String> {
        Err("the pass broke".into())
    }

    fn choose(&self, last: &[u32], _read: &[Vec<f32>]) -> Vec<Vec<u32>> {
        vec![Vec::new(); last.len()]
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_draft_pass_that_fails_returns_its_error_and_its_pages() {
    let gpu = common::gpu();
    let Some((muse, _, _)) = load_muse_and_draft(&gpu) else {
        return;
    };
    let mut convs = cache(&muse, &gpu, 64 << 20);
    let mut sequence = convs.begin(&gpu.engine, &[1], 2 * PAGE).unwrap().sequence;
    convs.pretend(&mut sequence, &[1; PAGE]).unwrap();
    let held = convs.book().held();
    let mut draft = |head: Broken| {
        let pass = convs.draft(&head, &gpu.engine, &mut [(&mut sequence, 1)]);
        assert_eq!(convs.book().held(), held);
        pass.err().unwrap()
    };
    let err = draft(Broken(0..1));
    assert!(err.contains("the pass broke"), "{err}");
    // Layers that the cache does not have.
    let err = draft(Broken(0..99));
    assert!(err.contains("0..99"), "{err}");
}
