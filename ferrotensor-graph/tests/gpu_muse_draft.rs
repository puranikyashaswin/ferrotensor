//! The draft head of Muse Glimmer 1.5 as the builder stores it, against its
//! checkpoint: the product of every matrix with random inputs, every norm,
//! convolution and table, the reference context, full draft proposal parity
//! (`candidates`, `logits`, `drafted` from `scripts/muse_draft_reference.py`),
//! end-to-end speculative decoding parity, and boundary/refusal tests. Run with:
//!
//! ```text
//! FERROTENSOR_MUSE_TINY_FIXTURE=MUSE_DIR \
//! FERROTENSOR_MUSE_DRAFT_FIXTURE=DRAFT_DIR FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test -p ferrotensor-graph --test gpu_muse_draft -- --ignored --test-threads=1
//! ```
//!
//! Set `FERROTENSOR_REQUIRE_FIXTURES=1` to fail when fixtures are missing;
//! otherwise missing fixtures print a skip line.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "../../ferrotensor-backend/tests/support/mod.rs"]
mod support;

use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{DType, TopRow, UnifiedTensor};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::muse::MuseModel;
use ferrotensor_graph::muse_draft::{DraftedMuse, MuseDraft};
use ferrotensor_graph::paged::{CacheLimits, Conversations, Drafter, Part, Proposal, Step, Wanted};
use ferrotensor_graph::Linear;
use ferrotensor_loader::draft_config::load_draft_config;
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::WeightsContext;
use safetensors::{Dtype, SafeTensors};
use std::path::{Path, PathBuf};

fn draft_fixtures() -> Option<Vec<PathBuf>> {
    let dirs = support::fixture_dirs("FERROTENSOR_MUSE_DRAFT_FIXTURE")?;
    for dir in &dirs {
        for file in ["config.json", "model.safetensors", "expected.safetensors"] {
            assert!(
                dir.join(file).is_file(),
                "Muse draft {file} missing in {}",
                dir.display()
            );
        }
    }
    Some(dirs)
}

fn int4_muse_dir() -> Option<PathBuf> {
    let dirs = support::fixture_dirs("FERROTENSOR_MUSE_TINY_FIXTURE")?;
    let found = dirs.into_iter().find(|d| {
        let mut w = WeightsContext::new();
        w.load_model_dir(d).is_ok()
            && w.get_tensor_info("model.language_model.embed_tokens.weight_packed")
                .ok()
                .flatten()
                .is_some()
    });
    if found.is_none() {
        assert!(
            std::env::var("FERROTENSOR_REQUIRE_FIXTURES").ok().as_deref() != Some("1"),
            "need an INT4 Muse fixture in FERROTENSOR_MUSE_TINY_FIXTURE when FERROTENSOR_REQUIRE_FIXTURES=1"
        );
        eprintln!("skipped: FERROTENSOR_MUSE_TINY_FIXTURE has no INT4 fixture");
    }
    found
}

fn assert_close_f64(label: &str, got: &[f32], want: &[f64], atol: f64, rtol: f64) {
    let abs = support::max_abs_diff_f64(got, want);
    let rel = support::max_rel_diff_f64(got, want, 1e-12);
    assert!(
        abs.is_finite() && (abs <= atol || rel <= rtol),
        "{label}: max_abs={abs:.3e} (atol {atol:.3e}), max_rel={rel:.3e} (rtol {rtol:.3e})"
    );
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

fn read_expected_f32(st: &SafeTensors<'_>, name: &str) -> (Vec<f32>, Vec<usize>) {
    let t = st.tensor(name).unwrap();
    let (quads, _) = t.data().as_chunks::<4>();
    let values = quads.iter().map(|q| f32::from_le_bytes(*q)).collect();
    (values, t.shape().to_vec())
}

/// The first step of the head's pass on the reference's layer outputs.
fn check_context(gpu: &common::Gpu, dir: &Path, head: &MuseDraft) {
    let path = dir.join("expected.safetensors");
    assert!(path.is_file(), "missing {}", path.display());
    let bytes = std::fs::read(&path).unwrap();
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

fn load_muse_and_draft(gpu: &common::Gpu) -> Option<(MuseModel, MuseDraft, PathBuf, PathBuf)> {
    let muse_dir = int4_muse_dir()?;
    let draft_dir = draft_fixtures()?.into_iter().next().unwrap();
    let (m_cfg, muse_cfg) = load_muse_config(&muse_dir.join("config.json")).unwrap();
    let mut m_weights = WeightsContext::new();
    m_weights.load_model_dir(&muse_dir).unwrap();
    let muse = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &m_weights, m_cfg)
        .build_muse(&muse_cfg)
        .unwrap();
    let (d_cfg, draft_cfg) = load_draft_config(&draft_dir.join("config.json")).unwrap();
    let mut d_weights = WeightsContext::new();
    d_weights
        .load_file(draft_dir.join("model.safetensors").to_str().unwrap())
        .unwrap();
    let draft = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &d_weights, d_cfg)
        .build_muse_draft(&draft_cfg)
        .unwrap();
    Some((muse, draft, muse_dir, draft_dir))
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

struct F32Products<'a> {
    engine: &'a ferrotensor_backend::ComputeEngine,
    restore: bool,
}

impl<'a> F32Products<'a> {
    fn new(engine: &'a ferrotensor_backend::ComputeEngine) -> Self {
        let restore = engine.coop_matmul_active();
        engine.set_coop_routed(false);
        Self { engine, restore }
    }
}

impl Drop for F32Products<'_> {
    fn drop(&mut self) {
        self.engine.set_coop_routed(self.restore);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_stored_head_is_the_checkpoints() {
    let Some(dirs) = draft_fixtures() else {
        return;
    };
    let gpu = common::gpu();
    // Products to f32 accuracy, on a device with cooperative matrices too.
    let _f32 = F32Products::new(&gpu.engine);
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
}

#[test]
#[ignore = "needs a GPU"]
fn drafted_muse_matches_reference_candidates_logits_and_proposals() {
    let gpu = common::gpu();
    let Some((muse, draft, _, draft_dir)) = load_muse_and_draft(&gpu) else {
        return;
    };
    let _f32 = F32Products::new(&gpu.engine);
    let block_size = draft.config.block_size;
    let top_k = draft.config.selector_top_k;
    let drafted = DraftedMuse::new(muse, draft).unwrap();

    let expected_path = draft_dir.join("expected.safetensors");
    assert!(
        expected_path.is_file(),
        "missing {}",
        expected_path.display()
    );
    let bytes = std::fs::read(&expected_path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let tokens: Vec<u32> = read_expected_f32(&st, "tokens")
        .0
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let at: Vec<usize> = read_expected_f32(&st, "at")
        .0
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let (want_cands, cand_shape) = read_expected_f32(&st, "candidates");
    let (want_logits, logit_shape) = read_expected_f32(&st, "logits");
    let (want_drafted, draft_shape) = read_expected_f32(&st, "drafted");
    assert_eq!(cand_shape, vec![at.len(), block_size - 1, top_k]);
    assert_eq!(logit_shape, vec![at.len(), block_size - 1, top_k]);
    assert_eq!(draft_shape, vec![at.len(), block_size - 1]);

    let mut convs = Conversations::new(
        &drafted,
        &gpu.engine,
        CacheLimits {
            bytes: 64 * 1024 * 1024,
            context: tokens.len() + block_size + 16,
            chunk: 32,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();

    // Prepare one sequence per reference position in `at`, running `tokens[..p]` so the
    // draft context matches positions `0..p`, then draft all 4 positions in one batch.
    let mut seqs = Vec::with_capacity(at.len());
    let mut last_tokens = Vec::with_capacity(at.len());
    for &p in &at {
        let mut seq = convs
            .begin(&gpu.engine, &tokens[..p], tokens.len() + block_size)
            .unwrap()
            .sequence;
        let _ = convs
            .run(
                &drafted,
                &gpu.engine,
                &mut [Part {
                    sequence: &mut seq,
                    ids: &tokens[..p],
                    logits: Wanted::None,
                }],
            )
            .unwrap();
        convs.advance(&mut seq, &tokens[..p]).unwrap();
        seqs.push(seq);
        last_tokens.push(tokens[p]);
    }
    let pass = {
        let mut blocks: Vec<(&mut _, u32)> = seqs
            .iter_mut()
            .zip(&last_tokens)
            .map(|(s, &tok)| (s, tok))
            .collect();
        convs.draft(&drafted, &gpu.engine, &mut blocks).unwrap()
    };
    assert_eq!(pass.included, (0..at.len()).collect::<Vec<_>>());
    let read: Vec<Vec<f32>> = pass
        .tensors
        .iter()
        .map(|t| pollster::block_on(t.to_vec(&gpu.ctx)).unwrap())
        .collect();

    // Check top-k candidates and unscaled logits against expected.safetensors.
    let tops = TopRow::parse(&read[0]);
    let rows_per_block = block_size - 1;
    assert_eq!(tops.len(), at.len() * rows_per_block);
    let mut got_logits = Vec::with_capacity(want_logits.len());
    for (row_idx, top) in tops.iter().enumerate() {
        let top = top
            .as_ref()
            .unwrap_or_else(|| panic!("row {row_idx} returned no top-k candidates"));
        assert_eq!(top.entries.len(), top_k);
        for (k, &(tok, logit)) in top.entries.iter().enumerate() {
            let flat = row_idx * top_k + k;
            let want_tok = want_cands[flat] as u32;
            assert_eq!(
                tok, want_tok,
                "candidate mismatch at row {row_idx} rank {k} (got {tok}, want {want_tok})"
            );
            got_logits.push(logit);
        }
    }
    let want_logits_f64: Vec<f64> = want_logits.iter().map(|&v| f64::from(v)).collect();
    assert_close_f64(
        "draft top-k logits vs reference",
        &got_logits,
        &want_logits_f64,
        2e-3,
        2e-4,
    );

    // Check chosen drafted token proposals against expected.safetensors["drafted"].
    let proposals = pass.choose(&drafted, &last_tokens, &read);
    assert_eq!(proposals.len(), at.len());
    for (i, (got_block, want_block)) in proposals
        .iter()
        .zip(want_drafted.chunks(rows_per_block))
        .enumerate()
    {
        let got_ids: Vec<u32> = got_block.iter().map(|p| p.id).collect();
        let want_ids: Vec<u32> = want_block.iter().map(|&v| v as u32).collect();
        assert_eq!(
            got_ids, want_ids,
            "drafted tokens differ at position at[{i}]={}",
            at[i]
        );
        for p in got_block {
            assert!(
                p.sure.is_finite() && p.sure > 0.0 && p.sure <= 1.0001,
                "invalid confidence {}",
                p.sure
            );
        }
    }
    for seq in seqs {
        convs.finish(seq);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn drafted_muse_speculative_decode_matches_greedy_muse() {
    let gpu = common::gpu();
    let Some((muse, draft, _, draft_dir)) = load_muse_and_draft(&gpu) else {
        return;
    };
    let _f32 = F32Products::new(&gpu.engine);
    let vocab = muse.vocab_size() as u32;

    let bytes = std::fs::read(draft_dir.join("expected.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let prompt: Vec<u32> = read_expected_f32(&st, "tokens")
        .0
        .into_iter()
        .take(6)
        .map(|v| v as u32)
        .collect();
    const NEW_TOKENS: usize = 16;

    // 1) Baseline greedy decoding on contiguous MuseModel.
    let cache = muse.new_kv_cache(&gpu.ctx, prompt.len() + NEW_TOKENS + 1);
    let first = argmax_rows(
        &gpu,
        &muse
            .forward_last_row(&gpu.ctx, &gpu.engine, &prompt, 0, Some(&cache))
            .unwrap(),
    )[0];
    let mut baseline = vec![first];
    let mut next = first;
    while baseline.len() < NEW_TOKENS {
        let pos = prompt.len() + baseline.len() - 1;
        next = argmax_rows(
            &gpu,
            &muse
                .forward_last_row(&gpu.ctx, &gpu.engine, &[next], pos, Some(&cache))
                .unwrap(),
        )[0];
        baseline.push(next);
    }
    drop(cache);

    // 2) Speculative decoding through Conversations + DraftedMuse:
    //    (a) Real DraftedMuse proposals (verify offered > 0 and exact match with baseline).
    //    (b) Acceptance-exercising run where prefix proposals match target tokens
    //        (verify multi-token accepted >= 3 through real draft_step + run + advance).
    let drafted = DraftedMuse::new(muse, draft).unwrap();
    for force_accept in [false, true] {
        let mut convs = Conversations::new(
            &drafted,
            &gpu.engine,
            CacheLimits {
                bytes: 64 * 1024 * 1024,
                context: prompt.len() + NEW_TOKENS + drafted.block() + 8,
                chunk: 32,
                dtype: DType::FP32,
                max_states: None,
            },
        )
        .unwrap();
        let mut seq = convs
            .begin(
                &gpu.engine,
                &prompt,
                prompt.len() + NEW_TOKENS + drafted.block(),
            )
            .unwrap()
            .sequence;
        let p_logits = convs
            .run(
                &drafted,
                &gpu.engine,
                &mut [Part {
                    sequence: &mut seq,
                    ids: &prompt,
                    logits: Wanted::Last,
                }],
            )
            .unwrap()
            .unwrap();
        convs.advance(&mut seq, &prompt).unwrap();
        let mut next = argmax_rows(&gpu, &p_logits)[0];
        let mut spec = vec![next];
        let mut offered_total = 0usize;
        let mut accepted_total = 0usize;
        while spec.len() < NEW_TOKENS {
            let remaining = NEW_TOKENS - spec.len();
            let pass = convs
                .draft(&drafted, &gpu.engine, &mut [(&mut seq, next)])
                .unwrap();
            assert_eq!(pass.included, vec![0]);
            let read: Vec<Vec<f32>> = pass
                .tensors
                .iter()
                .map(|t| pollster::block_on(t.to_vec(&gpu.ctx)).unwrap())
                .collect();
            let mut props = pass
                .choose(&drafted, &[next], &read)
                .into_iter()
                .next()
                .unwrap_or_default();
            if force_accept {
                let start = spec.len();
                let take = 3.min(remaining).min(props.len());
                for (i, p) in props.iter_mut().take(take).enumerate() {
                    p.id = baseline[start + i];
                }
                if take < props.len() {
                    let tok = baseline.get(start + take).copied().unwrap_or(0);
                    props[take].id = (tok + 1) % vocab;
                }
            }
            let mut verify = Vec::with_capacity(1 + props.len());
            verify.push(next);
            for p in props.iter().take(remaining) {
                verify.push(p.id);
            }
            let k = verify.len() - 1;
            offered_total += k;
            let v_logits = convs
                .run(
                    &drafted,
                    &gpu.engine,
                    &mut [Part {
                        sequence: &mut seq,
                        ids: &verify,
                        logits: Wanted::All,
                    }],
                )
                .unwrap()
                .unwrap();
            let preds = argmax_rows(&gpu, &v_logits);
            let mut accepted = 0;
            while accepted < k && preds[accepted] == verify[accepted + 1] {
                accepted += 1;
            }
            accepted_total += accepted;
            convs.advance(&mut seq, &verify[..=accepted]).unwrap();
            for &tok in &verify[1..=accepted] {
                spec.push(tok);
                if spec.len() >= NEW_TOKENS {
                    break;
                }
            }
            if spec.len() < NEW_TOKENS {
                next = preds[accepted];
                spec.push(next);
            }
        }
        convs.finish(seq);
        assert!(offered_total > 0, "draft head must offer tokens");
        if force_accept {
            assert!(
                accepted_total >= 3,
                "speculative multi-token acceptance must accept >= 3 tokens, got {accepted_total}"
            );
        }
        assert_eq!(
            spec, baseline,
            "speculative decoding (force_accept={force_accept}) must match greedy Muse token for token"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn drafted_muse_refuses_vocab_mismatch() {
    let gpu = common::gpu();
    let Some((muse, mut draft, _, _)) = load_muse_and_draft(&gpu) else {
        return;
    };
    let rank = draft.config.selector_rank;
    // Grow the draft vocabulary past Muse's vocab_size.
    draft
        .selector
        .previous
        .extend(vec![half::bf16::from_f32(0.0); rank]);
    draft
        .selector
        .next
        .extend(vec![half::bf16::from_f32(0.0); rank]);
    let err = DraftedMuse::new(muse, draft)
        .err()
        .expect("draft head with larger vocabulary than Muse must be refused");
    assert!(err.contains("vocabulary"), "unexpected error: {err}");
}

#[test]
#[ignore = "needs a GPU"]
fn conversations_draft_near_page_limit_handles_free_pages_and_partial_batches() {
    let gpu = common::gpu();
    let Some((muse, draft, _, _)) = load_muse_and_draft(&gpu) else {
        return;
    };
    let drafted = DraftedMuse::new(muse, draft).unwrap();
    // Measure the exact byte footprint of a 2-conversation cache (each total = 512)
    // so reservations fill 100% of every pool.
    let mut probe = Conversations::new(
        &drafted,
        &gpu.engine,
        CacheLimits {
            bytes: 64 * 1024 * 1024,
            context: 1024,
            chunk: 16,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let s1 = probe.begin(&gpu.engine, &[1], 512).unwrap().sequence;
    let s2 = probe.begin(&gpu.engine, &[2], 512).unwrap().sequence;
    let exact_bytes = probe.bytes();
    probe.finish(s1);
    probe.finish(s2);

    // 1) Two conversations sharing a tightly capped cache whose reservations are 100% full:
    //    - When conv B still leaves physical pages free, conv A takes a free page past its
    //      page boundary so BOTH conversations draft.
    let mut shared = Conversations::new(
        &drafted,
        &gpu.engine,
        CacheLimits {
            bytes: exact_bytes,
            context: 1024,
            chunk: 16,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let mut seq_a = shared.begin(&gpu.engine, &[1], 512).unwrap().sequence;
    let mut seq_b = shared.begin(&gpu.engine, &[2], 512).unwrap().sequence;
    // Advance seq_a right to a page boundary (128 tokens) so drafting a block requires
    // a fresh temporary page, while seq_b stays at 1 token leaving free physical pages.
    shared.pretend(&mut seq_a, &[1u32; 128]).unwrap();
    shared.pretend(&mut seq_b, &[2]).unwrap();
    let both = shared
        .draft(
            &drafted,
            &gpu.engine,
            &mut [(&mut seq_a, 1), (&mut seq_b, 2)],
        )
        .unwrap();
    assert_eq!(
        both.included,
        vec![0, 1],
        "free physical pages must allow both conversations to draft even when reservations are full"
    );
    shared.finish(seq_a);
    shared.finish(seq_b);

    // 2) Full physical exhaustion in a pool: use a single-page-per-conversation tight cache
    //    (each sequence holds its 1 draft page at 128 tokens vs 10 tokens) so 0 physical
    //    pages remain free: ONLY the sequence needing a 2nd page is skipped while its sibling
    //    (which fits inside its 1 page) STILL drafts!
    let mut probe1 = Conversations::new(
        &drafted,
        &gpu.engine,
        CacheLimits {
            bytes: 64 * 1024 * 1024,
            context: 256,
            chunk: 16,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let p1 = probe1.begin(&gpu.engine, &[1], 128).unwrap().sequence;
    let p2 = probe1.begin(&gpu.engine, &[2], 128).unwrap().sequence;
    let two_page_bytes = probe1.bytes();
    probe1.finish(p1);
    probe1.finish(p2);

    let mut full = Conversations::new(
        &drafted,
        &gpu.engine,
        CacheLimits {
            bytes: two_page_bytes,
            context: 256,
            chunk: 16,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let mut sa = full.begin(&gpu.engine, &[1], 128).unwrap().sequence;
    let mut sb = full.begin(&gpu.engine, &[2], 128).unwrap().sequence;
    // `sa` at 128 tokens holds 1 page and needs a 2nd page for drafting a block;
    // `sb` at 10 tokens holds 1 page and fits a draft block inside that 1st page!
    full.pretend(&mut sa, &[1u32; 128]).unwrap();
    full.pretend(&mut sb, &[2u32; 10]).unwrap();
    let partial = full
        .draft(&drafted, &gpu.engine, &mut [(&mut sa, 1), (&mut sb, 2)])
        .unwrap();
    assert_eq!(
        partial.included,
        vec![1],
        "only the sequence that cannot get a page goes without a draft; sibling still drafts"
    );
    let read: Vec<Vec<f32>> = partial
        .tensors
        .iter()
        .map(|t| pollster::block_on(t.to_vec(&gpu.ctx)).unwrap())
        .collect();
    let props = partial.choose(&drafted, &[1, 2], &read);
    assert!(props[0].is_empty(), "skipped conversation gets empty draft");
    assert!(
        !props[1].is_empty(),
        "sibling conversation still receives proposals"
    );
    full.finish(sa);
    full.finish(sb);

    // 3) With headroom in cache bytes, drafting grows the cache cleanly and succeeds.
    let mut roomy = Conversations::new(
        &drafted,
        &gpu.engine,
        CacheLimits {
            bytes: two_page_bytes * 2,
            context: 512,
            chunk: 16,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let mut seq2 = roomy.begin(&gpu.engine, &[1], 128).unwrap().sequence;
    roomy.pretend(&mut seq2, &[1u32; 128]).unwrap();
    let grown = roomy
        .draft(&drafted, &gpu.engine, &mut [(&mut seq2, 1)])
        .unwrap();
    assert_eq!(
        grown.included,
        vec![0],
        "drafting past initial total should grow cache when within caps"
    );
    roomy.finish(seq2);
}

#[test]
#[ignore = "needs a GPU"]
fn conversations_draft_out_of_range_layers_returns_err_without_panicking() {
    struct TooDeepDrafter;
    impl Drafter for TooDeepDrafter {
        fn block(&self) -> usize {
            8
        }
        fn layers(&self) -> std::ops::Range<usize> {
            0..99
        }
        fn draft_step(
            &self,
            _engine: &ferrotensor_backend::ComputeEngine,
            _last: &[u32],
            _step: Step<'_>,
        ) -> Result<Vec<UnifiedTensor>, String> {
            Ok(Vec::new())
        }
        fn choose(&self, last: &[u32], _read: &[Vec<f32>]) -> Vec<Vec<Proposal>> {
            vec![Vec::new(); last.len()]
        }
    }
    let gpu = common::gpu();
    let Some((muse, _, _, _)) = load_muse_and_draft(&gpu) else {
        return;
    };
    let mut convs = Conversations::new(
        &muse,
        &gpu.engine,
        CacheLimits {
            bytes: 32 * 1024 * 1024,
            context: 256,
            chunk: 16,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let mut seq = convs.begin(&gpu.engine, &[1], 64).unwrap().sequence;
    convs.pretend(&mut seq, &[1]).unwrap();
    let res = convs.draft(&TooDeepDrafter, &gpu.engine, &mut [(&mut seq, 1)]);
    assert!(
        res.is_err(),
        "a drafter referencing layers outside the cache must return Err instead of panicking"
    );
    convs.finish(seq);
}

#[test]
#[ignore = "needs a GPU"]
fn conversations_draft_releases_borrowed_pages_immediately_for_sibling_run() {
    let gpu = common::gpu();
    let Some((muse, draft, _, _)) = load_muse_and_draft(&gpu) else {
        return;
    };
    let drafted = DraftedMuse::new(muse, draft).unwrap();
    // Measure exact bytes for 2 conversations reserving 4 pages each (total = 512 each)
    // so reservations fill 100% of every pool.
    let mut probe = Conversations::new(
        &drafted,
        &gpu.engine,
        CacheLimits {
            bytes: 64 * 1024 * 1024,
            context: 1024,
            chunk: 16,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let p1 = probe.begin(&gpu.engine, &[1], 512).unwrap().sequence;
    let p2 = probe.begin(&gpu.engine, &[2], 512).unwrap().sequence;
    let exact_bytes = probe.bytes();
    probe.finish(p1);
    probe.finish(p2);

    let mut convs = Conversations::new(
        &drafted,
        &gpu.engine,
        CacheLimits {
            bytes: exact_bytes,
            context: 1024,
            chunk: 16,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let mut seq_a = convs.begin(&gpu.engine, &[1], 512).unwrap().sequence;
    let mut seq_b = convs.begin(&gpu.engine, &[2], 512).unwrap().sequence;
    // seq_a holds all 4 of its reserved pages (512 tokens); seq_b holds 3 of its 4 reserved
    // pages (384 tokens), leaving exactly 1 physically free page in the pool (seq_b's 4th).
    convs.pretend(&mut seq_a, &[1u32; 512]).unwrap();
    convs.pretend(&mut seq_b, &[2u32; 384]).unwrap();

    // Drafting seq_a borrows that last physically free page beyond seq_a's reservation and
    // MUST release it on Ok before returning.
    let pass = convs
        .draft(&drafted, &gpu.engine, &mut [(&mut seq_a, 1)])
        .unwrap();
    assert_eq!(pass.included, vec![0]);

    // Sibling seq_b immediately extends into its 4th reserved page (384 -> 385); this would
    // fail with "the pages of pool 0 are all in use" if draft() kept the borrowed page.
    let _ = convs
        .run(
            &drafted,
            &gpu.engine,
            &mut [Part {
                sequence: &mut seq_b,
                ids: &[2],
                logits: Wanted::None,
            }],
        )
        .expect("sibling run into its reserved page must succeed immediately after Ok draft()");
    convs.advance(&mut seq_b, &[2]).unwrap();
    convs.finish(seq_a);
    convs.finish(seq_b);
}
