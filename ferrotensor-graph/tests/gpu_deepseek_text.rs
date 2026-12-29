//! DeepSeek-V4.1-Flash's text model at reduced size against the float64 reference of the
//! released formula, layer by layer.
//!
//! ```text
//! python3 -I scripts/deepseek_reference.py DIR
//! FERROTENSOR_DEEPSEEK_TEXT_FIXTURE=DIR FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test -p ferrotensor-graph --test gpu_deepseek_text -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod support;

use ferrotensor_backend::DEEPSEEK_MIXES;
use ferrotensor_graph::deepseek::engram::DEEPSEEK_V41_FLASH_MULTIPLIERS;
use ferrotensor_graph::deepseek::text::{DeepseekText, Handed, Seen};
use ferrotensor_loader::deepseek_config::TextConfig;
use ferrotensor_loader::mx_checkpoint::MxCheckpoint;
use half::bf16;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The reference's file of expected values.
struct Expected(Vec<u8>);

impl Expected {
    fn open(path: &Path) -> Self {
        Self(std::fs::read(path).unwrap())
    }

    fn floats(&self, name: &str) -> Vec<f32> {
        let file = safetensors::SafeTensors::deserialize(&self.0).unwrap();
        let (values, _) = file.tensor(name).expect(name).data().as_chunks::<4>();
        values.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    fn integers(&self, name: &str) -> (Vec<i64>, Vec<usize>) {
        let file = safetensors::SafeTensors::deserialize(&self.0).unwrap();
        let tensor = file.tensor(name).expect(name);
        let (values, _) = tensor.data().as_chunks::<8>();
        let values = values.iter().map(|b| i64::from_le_bytes(*b)).collect();
        (values, tensor.shape().to_vec())
    }
}

/// The largest difference, of the largest value (NaN/non-finite returns `INFINITY`).
fn apart(got: &[f32], want: &[f32]) -> f64 {
    let want_f64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
    support::max_rel_diff_f64(got, &want_f64, f64::MIN_POSITIVE)
}

#[test]
fn apart_rejects_nan_and_non_finite() {
    assert!(!apart(&[1.0, f32::NAN], &[1.0, 2.0]).is_finite());
    assert!(!apart(&[1.0, f32::INFINITY], &[1.0, 2.0]).is_finite());
    assert!(!apart(&[1.0, 2.0], &[1.0, f32::NAN]).is_finite());
    assert!(apart(&[1.0, 2.0], &[1.0, 2.0]) < 1e-12);
}

/// What a pass over `layers` gives at every step, held against the reference's values for
/// `level`: the largest difference, and where.
struct Check<'a> {
    gpu: &'a common::Gpu,
    expected: &'a Expected,
    level: &'a str,
    exact_choice: bool,
    worst: (f64, String),
    choice_diff_rows: usize,
}

impl Check<'_> {
    fn see(&mut self, name: &str, seen: Seen<'_>) -> Result<(), String> {
        let name = format!("{}.{name}", self.level);
        match seen {
            Seen::Tensor(t) => {
                let got = pollster::block_on(t.to_vec(&self.gpu.ctx)).map_err(|e| e.to_string())?;
                let far = apart(&got, &self.expected.floats(&name));
                eprintln!("  {name:32} {far:.2e}");
                if !far.is_finite() || far > self.worst.0 {
                    self.worst = (far, name);
                }
            }
            Seen::Choice(choice) => {
                let (want, shape) = self.expected.integers(&name);
                assert_eq!(
                    choice.len(),
                    shape[0],
                    "{name}: expected {} rows, got {}",
                    shape[0],
                    choice.len()
                );
                for (row, (got, want)) in choice.iter().zip(want.chunks(shape[1])).enumerate() {
                    let seen = want.iter().filter(|v| **v >= 0);
                    let want: Vec<u32> = seen.map(|v| *v as u32).collect();
                    if self.exact_choice {
                        assert_eq!(*got, want, "{name}, row {row}");
                    } else if *got != want {
                        self.choice_diff_rows += 1;
                    }
                }
            }
        }
        Ok(())
    }
}

fn top1_agreement(got: &[f32], want: &[f32], vocab: usize) -> usize {
    assert_eq!(got.len(), want.len());
    let argmax = |row: &[f32]| {
        row.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
    };
    got.chunks_exact(vocab)
        .zip(want.chunks_exact(vocab))
        .filter(|(g, w)| argmax(g) == argmax(w))
        .count()
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_DEEPSEEK_TEXT_FIXTURE"]
fn every_layer_gives_what_the_released_formula_gives() {
    let Some(dir) = support::fixture_dir("FERROTENSOR_DEEPSEEK_TEXT_FIXTURE") else {
        return;
    };
    let gpu = common::gpu();
    let coop = gpu.engine.coop_matmul_active();
    let json = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let config = TextConfig::read(&json).unwrap();
    let checkpoint = Arc::new(MxCheckpoint::open(dir.join("model.safetensors")).unwrap());
    let expected = Expected::open(&dir.join("expected.safetensors"));
    let (multipliers, shape) = expected.integers("hash_multipliers");
    let multipliers: Vec<Vec<i64>> = multipliers.chunks(shape[1]).map(<[i64]>::to_vec).collect();
    let load = |gpu: &common::Gpu, layers, experts| {
        let (on, m) = ((&gpu.ctx, &gpu.engine), multipliers.clone());
        DeepseekText::load(on, &checkpoint, &config, m, (layers, experts)).unwrap()
    };
    let ids: Vec<u32> = expected
        .integers("input_ids")
        .0
        .iter()
        .map(|v| *v as u32)
        .collect();
    let map = expected.integers("token_map").0;
    let compressed: Vec<i64> = ids.iter().map(|&id| map[id as usize]).collect();
    let pad = map[2];
    // Slots for all experts.
    let model = load(&gpu, 0..config.n_layers, config.n_routed_experts);
    let hashes = model.hashes(&compressed, pad).unwrap();
    let want: Vec<u64> = expected
        .integers("hash_ids")
        .0
        .iter()
        .map(|v| *v as u64)
        .collect();
    assert_eq!(hashes, want, "the rows of the n-gram tables");
    for (level, rounded) in [("exact", false), ("stores", true)] {
        let ov_before = pollster::block_on(gpu.engine.coop_f16_overflows(&gpu.ctx)).unwrap();
        let mut check = Check {
            gpu: &gpu,
            expected: &expected,
            level,
            exact_choice: !coop || !rounded,
            worst: (0.0, String::new()),
            choice_diff_rows: 0,
        };
        let mut see = |name: &str, seen: Seen<'_>| check.see(name, seen);
        let logits = model
            .forward(&ids, (&compressed, pad), rounded, &mut see)
            .unwrap();
        let logits = pollster::block_on(logits.to_vec(&gpu.ctx)).unwrap();
        let ov_after = pollster::block_on(gpu.engine.coop_f16_overflows(&gpu.ctx)).unwrap();
        assert_eq!(
            ov_after, ov_before,
            "{level}: clean fixture triggered cooperative f16 overflow"
        );
        let ref_logits = expected.floats(&format!("logits.{level}"));
        let far = apart(&logits, &ref_logits);
        let same_top1 = top1_agreement(&logits, &ref_logits, config.vocab_size);
        eprintln!(
            "{level} (coop={coop}): {} layers, {} tokens, logits {far:.2e} of the largest apart, top1 {same_top1}/{}, choice_diff_rows {}; the worst on the way {:.2e} in {}",
            config.n_layers,
            ids.len(),
            ids.len(),
            check.choice_diff_rows,
            check.worst.0,
            check.worst.1
        );
        if !coop {
            assert!(
                far < 2e-5 && check.worst.0 < 2e-5,
                "{level}: {far}, {:?}",
                check.worst
            );
        } else if !rounded {
            // Cooperative matmul stages activations in f16 (about 5e-4 relative per projection).
            assert!(
                far < 1e-2 && check.worst.0 < 1e-2,
                "{level} (coop): {far}, {:?}",
                check.worst
            );
            assert!(
                same_top1 + 1 >= ids.len(),
                "{level} (coop): top1 {same_top1}/{}",
                ids.len()
            );
        } else {
            // With FP4 store/index rounding, f16 staging can tip boundary FP4 index codes.
            assert!(
                far.is_finite() && far < 5e-2,
                "{level} (coop): {far}, {:?}",
                check.worst
            );
            assert!(
                same_top1 + 4 >= ids.len(),
                "{level} (coop): top1 {same_top1}/{}",
                ids.len()
            );
        }
        // The same bits from two runs of layers on two devices, cut where the second reads the
        // store and the choice of the first, with room for as many experts as a token needs.
        let other = common::gpu();
        let few = config.n_activated_experts;
        let one = load(&gpu, 0..3, few);
        let two = load(&other, 3..config.n_layers, few);
        let nothing = &mut |_: &str, _: Seen<'_>| Ok(());
        let start = one.start(&ids).unwrap();
        let handed = one.run(start, &hashes, rounded, nothing).unwrap();
        let handed = two.run(handed, &hashes, rounded, nothing).unwrap();
        let cut = two.logits(&handed).unwrap();
        let cut = pollster::block_on(cut.to_vec(&other.ctx)).unwrap();
        assert_eq!(cut, logits, "{level}: in two runs of layers on two devices");
    }
}

/// How far a layer may be off the reference when an FP8 cache value lies near a
/// midpoint and rounds to the neighboring code in f32.
const TIPPED: f64 = 5e-3;

/// Waits for a file that the reference writes, at most half an hour.
fn wait_for(path: &Path) {
    let start = Instant::now();
    while !path.exists() {
        assert!(
            start.elapsed().as_secs() < 1800,
            "{} did not come",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// The published weights, layer after layer, against the reference's pass over them.
/// `FERROTENSOR_DEEPSEEK_CHECKPOINT` names a directory with the checkpoint's files, in which
/// only the parts have to be there that the pass reads. `FERROTENSOR_DEEPSEEK_RUN` names one
/// with `config.json`, then the prompt in `expected.safetensors` and what the reference gives in
/// `layer-N.safetensors` for each layer. The reference may still be running: a layer's file
/// is waited for, and `done-N` is written when the layer has been compared, so that the parts
/// of the checkpoint it read can go.
#[test]
#[ignore = "needs a GPU and parts of the published checkpoint"]
fn the_published_weights_give_what_the_reference_gives() {
    let Some(weights) = support::fixture_dir("FERROTENSOR_DEEPSEEK_CHECKPOINT") else {
        return;
    };
    let Some(run) = support::fixture_dir("FERROTENSOR_DEEPSEEK_RUN") else {
        return;
    };
    let gpu = common::gpu();
    let coop = gpu.engine.coop_matmul_active();
    let prompt = run.join("expected.safetensors");
    wait_for(&prompt);
    let config = std::fs::read_to_string(run.join("config.json")).unwrap();
    let config = TextConfig::read(&config).unwrap();
    let checkpoint = Arc::new(MxCheckpoint::open(&weights).unwrap());
    let expected = Expected::open(&prompt);
    let ids: Vec<u32> = expected
        .integers("input_ids")
        .0
        .iter()
        .map(|v| *v as u32)
        .collect();
    let (compressed, pad) = (
        expected.integers("compressed").0,
        expected.integers("pad").0[0],
    );
    let layers = usize::try_from(expected.integers("layers").0[0]).unwrap();
    let multipliers = DEEPSEEK_V41_FLASH_MULTIPLIERS.map(|m| m.to_vec()).to_vec();
    let mut worst = (0.0, String::new());
    let mut handed = None;
    for l in 0..layers {
        let path = run.join(format!("layer-{l}.safetensors"));
        wait_for(&path);
        let start = Instant::now();
        let want = Expected::open(&path);
        let mut check = Check {
            gpu: &gpu,
            expected: &want,
            level: "stores",
            exact_choice: !coop,
            worst: (0.0, String::new()),
            choice_diff_rows: 0,
        };
        // One layer at a time on the device, with the experts of six tokens at most.
        let (on, m) = ((&gpu.ctx, &gpu.engine), multipliers.clone());
        let model = DeepseekText::load(on, &checkpoint, &config, m, (l..l + 1, 36)).unwrap();
        let hashes = model.hashes(&compressed, pad).unwrap();
        let rows: Vec<u64> = expected
            .integers("hash_ids")
            .0
            .iter()
            .map(|v| *v as u64)
            .collect();
        assert_eq!(hashes, rows, "the rows of the n-gram tables");
        let before = handed.take().unwrap_or_else(|| model.start(&ids).unwrap());
        let mut see = |name: &str, seen: Seen<'_>| check.see(name, seen);
        let after = model.run(before, &hashes, true, &mut see).unwrap();
        eprintln!(
            "layer {l}: worst {:.2e}, {:.1} s",
            check.worst.0,
            start.elapsed().as_secs_f64()
        );
        if l + 1 == config.n_layers {
            let logits = model.logits(&after).unwrap();
            let logits = pollster::block_on(logits.to_vec(&gpu.ctx)).unwrap();
            let far = apart(&logits, &want.floats("logits"));
            let last = &logits[logits.len() - config.vocab_size..];
            let mut best: Vec<usize> = (0..last.len()).collect();
            best.sort_by(|&a, &b| last[b].total_cmp(&last[a]));
            let best: Vec<(usize, f32)> = best[..5].iter().map(|&i| (i, last[i])).collect();
            eprintln!("logits {far:.2e} of the largest apart, the best next tokens {best:?}");
            assert!(far < TIPPED, "{far}");
            let want = want.floats("logits");
            let want = &want[want.len() - config.vocab_size..];
            let first = (0..want.len()).max_by(|&a, &b| want[a].total_cmp(&want[b]));
            assert_eq!(Some(best[0].0), first, "the next token");
        }
        handed = Some(after);
        if check.worst.0 > worst.0 {
            worst = check.worst;
        }
        std::fs::write(run.join(format!("done-{l}")), []).unwrap();
    }
    let (far, name) = &worst;
    eprintln!(
        "{layers} layers, {} tokens: the worst {far:.2e} in {name}",
        ids.len()
    );
    assert!(*far < TIPPED, "{far} in {name}");
}

fn write_tiny_deepseek_checkpoint(
    dir: &Path,
    filename: &str,
    mutate: impl FnOnce(&mut Vec<(&'static str, Vec<usize>, Vec<f32>)>),
) -> PathBuf {
    let mut tensors: Vec<(&'static str, Vec<usize>, Vec<f32>)> = vec![
        ("embed.weight", vec![32, 64], vec![0.25; 32 * 64]),
        ("head.weight", vec![32, 64], vec![0.25; 32 * 64]),
        ("norm.weight", vec![64], vec![1.0; 64]),
        ("layers.0.attn_norm.weight", vec![64], vec![1.0; 64]),
        ("layers.0.ffn_norm.weight", vec![64], vec![1.0; 64]),
        (
            "layers.0.hc_attn_fn",
            vec![DEEPSEEK_MIXES, 256],
            vec![0.0; DEEPSEEK_MIXES * 256],
        ),
        (
            "layers.0.hc_ffn_fn",
            vec![DEEPSEEK_MIXES, 256],
            vec![0.0; DEEPSEEK_MIXES * 256],
        ),
        ("layers.0.hc_attn_scale", vec![3], vec![1.0; 3]),
        ("layers.0.hc_ffn_scale", vec![3], vec![1.0; 3]),
        (
            "layers.0.hc_attn_base",
            vec![DEEPSEEK_MIXES],
            vec![0.0; DEEPSEEK_MIXES],
        ),
        (
            "layers.0.hc_ffn_base",
            vec![DEEPSEEK_MIXES],
            vec![0.0; DEEPSEEK_MIXES],
        ),
        ("layers.0.attn.attn_sink", vec![2], vec![0.0; 2]),
        (
            "layers.0.attn.wq_a.weight",
            vec![32, 64],
            vec![0.25; 32 * 64],
        ),
        ("layers.0.attn.q_norm.weight", vec![32], vec![1.0; 32]),
        (
            "layers.0.attn.wq_b.weight",
            vec![64, 32],
            vec![0.25; 64 * 32],
        ),
        (
            "layers.0.attn.wkv.weight",
            vec![32, 64],
            vec![0.25; 32 * 64],
        ),
        ("layers.0.attn.kv_norm.weight", vec![32], vec![1.0; 32]),
        (
            "layers.0.attn.wo_a.weight",
            vec![32, 32],
            vec![0.25; 32 * 32],
        ),
        (
            "layers.0.attn.wo_b.weight",
            vec![64, 32],
            vec![0.25; 64 * 32],
        ),
        ("layers.0.ffn.gate.weight", vec![2, 64], vec![0.25; 2 * 64]),
        ("layers.0.ffn.gate.bias", vec![2], vec![0.0; 2]),
        (
            "layers.0.ffn.experts.0.w1.weight",
            vec![32, 64],
            vec![0.25; 32 * 64],
        ),
        (
            "layers.0.ffn.experts.0.w3.weight",
            vec![32, 64],
            vec![0.25; 32 * 64],
        ),
        (
            "layers.0.ffn.experts.0.w2.weight",
            vec![64, 32],
            vec![0.25; 64 * 32],
        ),
        (
            "layers.0.ffn.experts.1.w1.weight",
            vec![32, 64],
            vec![0.25; 32 * 64],
        ),
        (
            "layers.0.ffn.experts.1.w3.weight",
            vec![32, 64],
            vec![0.25; 32 * 64],
        ),
        (
            "layers.0.ffn.experts.1.w2.weight",
            vec![64, 32],
            vec![0.25; 64 * 32],
        ),
        (
            "layers.0.ffn.shared_experts.w1.weight",
            vec![32, 64],
            vec![0.25; 32 * 64],
        ),
        (
            "layers.0.ffn.shared_experts.w3.weight",
            vec![32, 64],
            vec![0.25; 32 * 64],
        ),
        (
            "layers.0.ffn.shared_experts.w2.weight",
            vec![64, 32],
            vec![0.25; 64 * 32],
        ),
        (
            "layers.0.engram.embed.weight",
            vec![120, 8],
            vec![0.25; 120 * 8],
        ),
        (
            "layers.0.engram.wkv.weight",
            vec![320, 32],
            vec![0.25; 320 * 32],
        ),
        ("layers.0.engram.q_weight", vec![4, 64], vec![0.25; 4 * 64]),
        ("layers.0.engram.k_weight", vec![4, 64], vec![0.25; 4 * 64]),
    ];
    mutate(&mut tensors);
    let (mut head, mut data) = (serde_json::Map::new(), Vec::new());
    for (name, shape, values) in tensors {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let at = [data.len(), data.len() + bytes.len()];
        head.insert(
            name.to_string(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": at}),
        );
        data.extend_from_slice(&bytes);
    }
    let head = serde_json::Value::Object(head).to_string();
    let size = (head.len() as u64).to_le_bytes();
    let path = dir.join(filename);
    std::fs::write(&path, [&size[..], head.as_bytes(), &data].concat()).unwrap();
    path
}

#[test]
#[ignore = "needs a GPU"]
fn invalid_shapes_non_exact_experts_bad_multipliers_and_bad_inputs_return_err() {
    let gpu = common::gpu();
    let dir = common::TempDir::new("ds-validate");
    let config = TextConfig::read(
        r#"{"vocab_size": 32, "dim": 64, "n_layers": 1, "moe_inter_dim": 32,
        "n_routed_experts": 2, "n_activated_experts": 1, "route_scale": 1.5,
        "swiglu_limit": 10.0, "n_heads": 2, "head_dim": 32, "rope_head_dim": 16,
        "q_lora_rank": 32, "o_groups": 2, "o_lora_rank": 16, "norm_eps": 1e-6,
        "window_size": 4, "compress_ratios": [0], "kv_source_layers": [],
        "index_source_layers": [], "rope_theta": 10000, "compress_rope_theta": 160000,
        "original_seq_len": 16, "rope_factor": 16, "beta_fast": 32, "beta_slow": 1,
        "index_n_heads": 2, "index_head_dim": 32, "index_topk": 2,
        "candidate_source_layer": -1, "candidate_topk_blocks": 0, "candidate_block_size": 0,
        "hc_mult": 4, "hc_sinkhorn_iters": 4, "hc_eps": 1e-6, "engram_layer_ids": [0],
        "engram_max_ngram_size": 3, "engram_vocab_size": 20, "engram_n_heads": 2,
        "engram_head_dim": 8}"#,
    )
    .unwrap();
    let mult = vec![vec![3i64, 5, 7]];
    let on = (&gpu.ctx, &gpu.engine);

    // 1. Valid checkpoint loads; bad multipliers and bad public inputs return Err.
    let valid_path = write_tiny_deepseek_checkpoint(dir.path(), "valid.safetensors", |_| {});
    let valid_cp = Arc::new(MxCheckpoint::open(&valid_path).unwrap());
    for bad_mult in [vec![], vec![vec![3, 5]], vec![vec![3, 5, 7], vec![3, 5, 7]]] {
        let err = DeepseekText::load(on, &valid_cp, &config, bad_mult, (0..1, 2))
            .err()
            .expect("bad multipliers must fail");
        assert!(err.contains("multipliers"), "{err}");
    }
    let model = DeepseekText::load(on, &valid_cp, &config, mult.clone(), (0..1, 2)).unwrap();
    let mut noop = |_: &str, _: Seen<'_>| Ok(());
    assert!(model.forward(&[], (&[], 0), false, &mut noop).is_err());
    assert!(model.forward(&[1, 2], (&[1], 0), false, &mut noop).is_err());
    assert!(model.start(&[]).is_err(), "empty ids must fail in start");
    assert!(model.hashes(&[], 0).is_err(), "empty compressed must fail");
    assert!(model.hashes(&[1], -1).is_err(), "negative pad must fail");
    let start_handed = model.start(&[1, 2]).unwrap();
    let hashes = model.hashes(&[1, 2], 0).unwrap();
    assert!(
        model
            .run(Handed::default(), &hashes, false, &mut noop)
            .is_err(),
        "empty Handed::default must fail in run"
    );
    assert!(
        model
            .run(
                start_handed.clone(),
                &hashes[..hashes.len() - 1],
                false,
                &mut noop
            )
            .is_err(),
        "truncated hashes must fail in run"
    );
    assert!(
        model.logits(&start_handed).is_err(),
        "logits before final layer must fail"
    );
    let after = model.run(start_handed, &hashes, false, &mut noop).unwrap();
    assert!(
        model.run(after.clone(), &hashes, false, &mut noop).is_err(),
        "re-running layer 0 with post-layer-0 Handed must fail"
    );
    let logits = model.logits(&after).unwrap();
    let logits = pollster::block_on(logits.to_vec(&gpu.ctx)).unwrap();
    assert_eq!(logits.len(), 2 * config.vocab_size);
    assert!(logits.iter().all(|v| v.is_finite()));

    // 2. Swapped attn.wq_b.weight and head.weight are rejected before loading.
    for (target, swapped) in [
        ("layers.0.attn.wq_b.weight", vec![32, 64]),
        ("head.weight", vec![64, 32]),
    ] {
        let p = write_tiny_deepseek_checkpoint(
            dir.path(),
            &format!("swap-{target}.safetensors"),
            |t| {
                for (name, shape, _) in t.iter_mut() {
                    if *name == target {
                        *shape = swapped.clone();
                    }
                }
            },
        );
        let cp = Arc::new(MxCheckpoint::open(&p).unwrap());
        let err = DeepseekText::load(on, &cp, &config, mult.clone(), (0..1, 2))
            .err()
            .expect("swapped weight must fail");
        assert!(err.contains(target), "{err}");
    }

    // 3. Non-exact f16 value in shared expert is rejected at load naming the weight.
    let shared_bad =
        write_tiny_deepseek_checkpoint(dir.path(), "shared-inexact.safetensors", |t| {
            for (name, _, vals) in t.iter_mut() {
                if *name == "layers.0.ffn.shared_experts.w3.weight" {
                    vals[0] = 1.0 + 2.0f32.powi(-14);
                }
            }
        });
    let cp = Arc::new(MxCheckpoint::open(&shared_bad).unwrap());
    let err = DeepseekText::load(on, &cp, &config, mult.clone(), (0..1, 2))
        .err()
        .expect("inexact shared expert must fail");
    assert!(
        err.contains("layers.0.ffn.shared_experts.w3.weight"),
        "{err}"
    );

    // 4. Non-exact f16 value in routed experts is rejected when loaded, naming the weight.
    let routed_bad =
        write_tiny_deepseek_checkpoint(dir.path(), "routed-inexact.safetensors", |t| {
            for (name, _, vals) in t.iter_mut() {
                if *name == "layers.0.ffn.experts.0.w1.weight"
                    || *name == "layers.0.ffn.experts.1.w1.weight"
                {
                    vals[0] = 1.0 + 2.0f32.powi(-14);
                }
            }
        });
    let cp = Arc::new(MxCheckpoint::open(&routed_bad).unwrap());
    let model = DeepseekText::load(on, &cp, &config, mult.clone(), (0..1, 2)).unwrap();
    let err = model
        .forward(&[1], (&[1], 0), false, &mut noop)
        .expect_err("inexact routed expert must fail");
    assert!(err.contains(".w1.weight"), "{err}");

    // 5. Long-text logits above device storage-binding limit return Err before allocating.
    {
        let big_vocab = 131_072usize;
        let big_cfg = TextConfig::read(
            r#"{"vocab_size": 131072, "dim": 64, "n_layers": 1, "moe_inter_dim": 32,
            "n_routed_experts": 2, "n_activated_experts": 1, "route_scale": 1.5,
            "swiglu_limit": 10.0, "n_heads": 2, "head_dim": 32, "rope_head_dim": 16,
            "q_lora_rank": 32, "o_groups": 2, "o_lora_rank": 16, "norm_eps": 1e-6,
            "window_size": 4, "compress_ratios": [0], "kv_source_layers": [],
            "index_source_layers": [], "rope_theta": 10000, "compress_rope_theta": 160000,
            "original_seq_len": 16, "rope_factor": 16, "beta_fast": 32, "beta_slow": 1,
            "index_n_heads": 2, "index_head_dim": 32, "index_topk": 2,
            "candidate_source_layer": -1, "candidate_topk_blocks": 0, "candidate_block_size": 0,
            "hc_mult": 4, "hc_sinkhorn_iters": 4, "hc_eps": 1e-6, "engram_layer_ids": [0],
            "engram_max_ngram_size": 3, "engram_vocab_size": 20, "engram_n_heads": 2,
            "engram_head_dim": 8}"#,
        )
        .unwrap();
        let big_path =
            write_large_vocab_fp8_head_checkpoint(dir.path(), "big-vocab.safetensors", big_vocab);
        let big_cp = Arc::new(MxCheckpoint::open(&big_path).unwrap());
        let big_model = DeepseekText::load(on, &big_cp, &big_cfg, mult.clone(), (0..1, 1)).unwrap();
        let max_bind = gpu.ctx.max_storage_binding_bytes();
        let over_rows = (max_bind as usize / (big_vocab * 4)) + 1;
        let ids = vec![0u32; over_rows];
        let compressed = vec![0i64; over_rows];
        let start = big_model.start(&ids).unwrap();
        let over_hashes = big_model.hashes(&compressed, 0).unwrap();
        let handed = big_model
            .run(start, &over_hashes, false, &mut noop)
            .unwrap();
        let err = big_model
            .logits(&handed)
            .expect_err("oversized logits must return Err without panicking");
        assert!(
            err.contains("deepseek logits output") && err.contains("storage binding"),
            "{err}"
        );
    }

    // 6. Cooperative f16 overflow fallback on devices where cooperative matmul is active.
    {
        let ov_gpu = common::gpu();
        if ov_gpu.engine.coop_matmul_active() {
            let ov_path =
                write_tiny_deepseek_checkpoint(dir.path(), "coop-overflow.safetensors", |t| {
                    for (name, _, vals) in t.iter_mut() {
                        if *name == "layers.0.attn_norm.weight" {
                            vals.fill(100_000.0);
                        }
                    }
                });
            let ov_cp = Arc::new(MxCheckpoint::open(&ov_path).unwrap());
            let ov_model = DeepseekText::load(
                (&ov_gpu.ctx, &ov_gpu.engine),
                &ov_cp,
                &config,
                mult,
                (0..1, 2),
            )
            .unwrap();
            let logits = ov_model
                .forward(&[1, 2], (&[1, 2], 0), false, &mut noop)
                .unwrap();
            let logits = pollster::block_on(logits.to_vec(&ov_gpu.ctx)).unwrap();
            assert!(
                !ov_gpu.engine.coop_matmul_active(),
                "overflow fallback must disable cooperative matmuls"
            );
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "fallback retry on f32 must produce finite logits"
            );
        } else {
            eprintln!("skipped: cooperative f16 overflow fallback requires coop_matmul_active");
        }
    }
}

fn write_raw_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let (mut head, mut data) = (serde_json::Map::new(), Vec::new());
    for (name, dtype, shape, bytes) in tensors {
        let at = [data.len(), data.len() + bytes.len()];
        head.insert(
            (*name).to_string(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": at}),
        );
        data.extend_from_slice(bytes);
    }
    let head = serde_json::Value::Object(head).to_string();
    let size = (head.len() as u64).to_le_bytes();
    std::fs::write(path, [&size[..], head.as_bytes(), &data].concat()).unwrap();
}

fn write_large_vocab_fp8_head_checkpoint(dir: &Path, filename: &str, vocab: usize) -> PathBuf {
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let fp8_zero_codes = vec![0x38u8; vocab * 64]; // 1.0 in E4M3
    let fp8_scales = vec![127u8 - 4; vocab.div_ceil(32) * 2]; // 2^-4 = 0.0625
    let mut tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
        (
            "embed.weight",
            "F8_E4M3",
            vec![vocab, 64],
            fp8_zero_codes.clone(),
        ),
        (
            "embed.scale",
            "F8_E8M0",
            vec![vocab.div_ceil(32), 2],
            fp8_scales.clone(),
        ),
        ("head.weight", "F8_E4M3", vec![vocab, 64], fp8_zero_codes),
        (
            "head.scale",
            "F8_E8M0",
            vec![vocab.div_ceil(32), 2],
            fp8_scales,
        ),
        ("norm.weight", "F32", vec![64], f32_bytes(&vec![1.0; 64])),
        (
            "layers.0.attn_norm.weight",
            "F32",
            vec![64],
            f32_bytes(&vec![1.0; 64]),
        ),
        (
            "layers.0.ffn_norm.weight",
            "F32",
            vec![64],
            f32_bytes(&vec![1.0; 64]),
        ),
        (
            "layers.0.hc_attn_fn",
            "F32",
            vec![DEEPSEEK_MIXES, 256],
            f32_bytes(&vec![0.0; DEEPSEEK_MIXES * 256]),
        ),
        (
            "layers.0.hc_ffn_fn",
            "F32",
            vec![DEEPSEEK_MIXES, 256],
            f32_bytes(&vec![0.0; DEEPSEEK_MIXES * 256]),
        ),
        (
            "layers.0.hc_attn_scale",
            "F32",
            vec![3],
            f32_bytes(&[1.0; 3]),
        ),
        (
            "layers.0.hc_ffn_scale",
            "F32",
            vec![3],
            f32_bytes(&[1.0; 3]),
        ),
        (
            "layers.0.hc_attn_base",
            "F32",
            vec![DEEPSEEK_MIXES],
            f32_bytes(&[0.0; DEEPSEEK_MIXES]),
        ),
        (
            "layers.0.hc_ffn_base",
            "F32",
            vec![DEEPSEEK_MIXES],
            f32_bytes(&[0.0; DEEPSEEK_MIXES]),
        ),
        (
            "layers.0.attn.attn_sink",
            "F32",
            vec![2],
            f32_bytes(&[0.0; 2]),
        ),
        (
            "layers.0.attn.wq_a.weight",
            "F32",
            vec![32, 64],
            f32_bytes(&vec![0.25; 32 * 64]),
        ),
        (
            "layers.0.attn.q_norm.weight",
            "F32",
            vec![32],
            f32_bytes(&[1.0; 32]),
        ),
        (
            "layers.0.attn.wq_b.weight",
            "F32",
            vec![64, 32],
            f32_bytes(&vec![0.25; 64 * 32]),
        ),
        (
            "layers.0.attn.wkv.weight",
            "F32",
            vec![32, 64],
            f32_bytes(&vec![0.25; 32 * 64]),
        ),
        (
            "layers.0.attn.kv_norm.weight",
            "F32",
            vec![32],
            f32_bytes(&[1.0; 32]),
        ),
        (
            "layers.0.attn.wo_a.weight",
            "F32",
            vec![32, 32],
            f32_bytes(&vec![0.25; 32 * 32]),
        ),
        (
            "layers.0.attn.wo_b.weight",
            "F32",
            vec![64, 32],
            f32_bytes(&vec![0.25; 64 * 32]),
        ),
        (
            "layers.0.ffn.gate.weight",
            "F32",
            vec![2, 64],
            f32_bytes(&vec![0.25; 2 * 64]),
        ),
        (
            "layers.0.ffn.gate.bias",
            "F32",
            vec![2],
            f32_bytes(&[0.0; 2]),
        ),
        (
            "layers.0.engram.embed.weight",
            "F32",
            vec![120, 8],
            f32_bytes(&vec![0.25; 120 * 8]),
        ),
        (
            "layers.0.engram.wkv.weight",
            "F32",
            vec![320, 32],
            f32_bytes(&vec![0.25; 320 * 32]),
        ),
        (
            "layers.0.engram.q_weight",
            "F32",
            vec![4, 64],
            f32_bytes(&vec![0.25; 4 * 64]),
        ),
        (
            "layers.0.engram.k_weight",
            "F32",
            vec![4, 64],
            f32_bytes(&vec![0.25; 4 * 64]),
        ),
    ];
    for name in [
        "layers.0.ffn.experts.0.w1.weight",
        "layers.0.ffn.experts.0.w3.weight",
        "layers.0.ffn.experts.1.w1.weight",
        "layers.0.ffn.experts.1.w3.weight",
        "layers.0.ffn.shared_experts.w1.weight",
        "layers.0.ffn.shared_experts.w3.weight",
    ] {
        tensors.push((name, "F32", vec![32, 64], f32_bytes(&vec![0.25; 32 * 64])));
    }
    for name in [
        "layers.0.ffn.experts.0.w2.weight",
        "layers.0.ffn.experts.1.w2.weight",
        "layers.0.ffn.shared_experts.w2.weight",
    ] {
        tensors.push((name, "F32", vec![64, 32], f32_bytes(&vec![0.25; 64 * 32])));
    }
    let path = dir.join(filename);
    write_raw_safetensors(&path, &tensors);
    path
}

#[test]
#[ignore = "needs a GPU"]
fn published_fp4_and_fp8_formats_match_decoded_f32_checkpoint() {
    let gpu = common::gpu();
    let dir = common::TempDir::new("ds-published-formats");
    let config = TextConfig::read(
        r#"{"vocab_size": 48, "dim": 64, "n_layers": 1, "moe_inter_dim": 32,
        "n_routed_experts": 2, "n_activated_experts": 1, "route_scale": 1.5,
        "swiglu_limit": 10.0, "n_heads": 2, "head_dim": 32, "rope_head_dim": 16,
        "q_lora_rank": 32, "o_groups": 2, "o_lora_rank": 16, "norm_eps": 1e-6,
        "window_size": 4, "compress_ratios": [2], "kv_source_layers": [0],
        "index_source_layers": [0], "rope_theta": 10000, "compress_rope_theta": 160000,
        "original_seq_len": 16, "rope_factor": 16, "beta_fast": 32, "beta_slow": 1,
        "index_n_heads": 2, "index_head_dim": 32, "index_topk": 2,
        "candidate_source_layer": -1, "candidate_topk_blocks": 0, "candidate_block_size": 0,
        "hc_mult": 4, "hc_sinkhorn_iters": 4, "hc_eps": 1e-6, "engram_layer_ids": [0],
        "engram_max_ngram_size": 3, "engram_vocab_size": 20, "engram_n_heads": 2,
        "engram_head_dim": 8}"#,
    )
    .unwrap();
    let mult = vec![vec![3i64, 5, 7]];

    struct PubBuilder {
        seed: u64,
        raw: Vec<(&'static str, &'static str, Vec<usize>, Vec<u8>)>,
    }
    impl PubBuilder {
        fn next_u32(&mut self) -> u32 {
            self.seed = self
                .seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.seed >> 32) as u32
        }
        fn rand_vec(&mut self, n: usize, scale: f32, bias: f32) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    let u = ((self.next_u32() >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
                    u * scale + bias
                })
                .collect()
        }
        fn push_fp8_tile(
            &mut self,
            w_name: &'static str,
            s_name: &'static str,
            rows: usize,
            cols: usize,
        ) {
            let codes: Vec<u8> = (0..rows * cols)
                .map(|_| {
                    let b = (self.next_u32() & 0x7f) as u8;
                    let code = if b == 0x7f { 0x38 } else { b };
                    if (self.next_u32() & 1) == 0 {
                        code
                    } else {
                        code | 0x80
                    }
                })
                .collect();
            let (br, bc) = (rows.div_ceil(32), cols.div_ceil(32));
            let scales: Vec<u8> = (0..br * bc)
                .map(|_| (127 - 10) + (self.next_u32() % 5) as u8)
                .collect();
            self.raw.push((w_name, "F8_E4M3", vec![rows, cols], codes));
            self.raw.push((s_name, "F8_E8M0", vec![br, bc], scales));
        }
        fn push_fp8_row(
            &mut self,
            w_name: &'static str,
            s_name: &'static str,
            rows: usize,
            cols: usize,
        ) {
            let codes: Vec<u8> = (0..rows * cols)
                .map(|_| {
                    let b = (self.next_u32() & 0x7f) as u8;
                    let code = if b == 0x7f { 0x38 } else { b };
                    if (self.next_u32() & 1) == 0 {
                        code
                    } else {
                        code | 0x80
                    }
                })
                .collect();
            let bc = cols.div_ceil(32);
            let scales: Vec<u8> = (0..rows * bc)
                .map(|_| (127 - 10) + (self.next_u32() % 5) as u8)
                .collect();
            self.raw.push((w_name, "F8_E4M3", vec![rows, cols], codes));
            self.raw.push((s_name, "F8_E8M0", vec![rows, bc], scales));
        }
        fn push_fp4(
            &mut self,
            w_name: &'static str,
            s_name: &'static str,
            rows: usize,
            cols: usize,
        ) {
            let codes: Vec<u8> = (0..rows * cols / 2)
                .map(|_| self.next_u32() as u8)
                .collect();
            let scales: Vec<u8> = (0..rows * cols / 32)
                .map(|_| (127 - 8) + (self.next_u32() % 5) as u8)
                .collect();
            self.raw.push((w_name, "I8", vec![rows, cols / 2], codes));
            self.raw
                .push((s_name, "F8_E8M0", vec![rows, cols / 32], scales));
        }
    }

    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let bf16_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
            .collect()
    };

    let mut b = PubBuilder {
        seed: 0x5eed_cafe_u64,
        raw: Vec::new(),
    };

    // Embeddings, head, norms, hyper-connection weights, compressor, indexer, router.
    let v = b.rand_vec(48 * 64, 0.5, 0.0);
    b.raw
        .push(("embed.weight", "BF16", vec![48, 64], bf16_bytes(&v)));
    let v = b.rand_vec(48 * 64, 0.2, 0.0);
    b.raw
        .push(("head.weight", "BF16", vec![48, 64], bf16_bytes(&v)));
    let v = b.rand_vec(64, 0.1, 1.0);
    b.raw
        .push(("norm.weight", "BF16", vec![64], bf16_bytes(&v)));
    let v = b.rand_vec(64, 0.1, 1.0);
    b.raw.push((
        "layers.0.attn_norm.weight",
        "BF16",
        vec![64],
        bf16_bytes(&v),
    ));
    let v = b.rand_vec(64, 0.1, 1.0);
    b.raw
        .push(("layers.0.ffn_norm.weight", "BF16", vec![64], bf16_bytes(&v)));
    let v = b.rand_vec(DEEPSEEK_MIXES * 256, 0.05, 0.0);
    b.raw.push((
        "layers.0.hc_attn_fn",
        "F32",
        vec![DEEPSEEK_MIXES, 256],
        f32_bytes(&v),
    ));
    let v = b.rand_vec(DEEPSEEK_MIXES * 256, 0.05, 0.0);
    b.raw.push((
        "layers.0.hc_ffn_fn",
        "F32",
        vec![DEEPSEEK_MIXES, 256],
        f32_bytes(&v),
    ));
    b.raw.push((
        "layers.0.hc_attn_scale",
        "F32",
        vec![3],
        f32_bytes(&[0.8, 1.1, 0.9]),
    ));
    b.raw.push((
        "layers.0.hc_ffn_scale",
        "F32",
        vec![3],
        f32_bytes(&[0.9, 1.0, 0.8]),
    ));
    let v = b.rand_vec(DEEPSEEK_MIXES, 0.5, 0.0);
    b.raw.push((
        "layers.0.hc_attn_base",
        "F32",
        vec![DEEPSEEK_MIXES],
        f32_bytes(&v),
    ));
    let v = b.rand_vec(DEEPSEEK_MIXES, 0.5, 0.0);
    b.raw.push((
        "layers.0.hc_ffn_base",
        "F32",
        vec![DEEPSEEK_MIXES],
        f32_bytes(&v),
    ));
    b.raw.push((
        "layers.0.attn.attn_sink",
        "F32",
        vec![2],
        f32_bytes(&[0.1, -0.2]),
    ));
    let v = b.rand_vec(32, 0.1, 1.0);
    b.raw.push((
        "layers.0.attn.q_norm.weight",
        "BF16",
        vec![32],
        bf16_bytes(&v),
    ));
    let v = b.rand_vec(32, 0.1, 1.0);
    b.raw.push((
        "layers.0.attn.kv_norm.weight",
        "BF16",
        vec![32],
        bf16_bytes(&v),
    ));
    let v = b.rand_vec(32 * 32, 0.2, 0.0);
    b.raw.push((
        "layers.0.attn.wo_a.weight",
        "BF16",
        vec![32, 32],
        bf16_bytes(&v),
    ));
    let v = b.rand_vec(32 * 64, 0.2, 0.0);
    b.raw.push((
        "layers.0.attn.compressor.wkv.weight",
        "BF16",
        vec![32, 64],
        bf16_bytes(&v),
    ));
    let v = b.rand_vec(32 * 64, 0.2, 0.0);
    b.raw.push((
        "layers.0.attn.compressor.wgate.weight",
        "BF16",
        vec![32, 64],
        bf16_bytes(&v),
    ));
    let v = b.rand_vec(32, 0.1, 1.0);
    b.raw.push((
        "layers.0.attn.compressor.norm.weight",
        "BF16",
        vec![32],
        bf16_bytes(&v),
    ));
    let v = b.rand_vec(32 * 32, 0.2, 0.0);
    b.raw.push((
        "layers.0.attn.indexer.wk.weight",
        "BF16",
        vec![32, 32],
        bf16_bytes(&v),
    ));
    let v = b.rand_vec(32, 0.1, 1.0);
    b.raw.push((
        "layers.0.attn.indexer.k_norm.weight",
        "BF16",
        vec![32],
        bf16_bytes(&v),
    ));
    let v = b.rand_vec(2 * 64, 0.2, 0.1);
    b.raw.push((
        "layers.0.attn.indexer.weights_proj.weight",
        "BF16",
        vec![2, 64],
        bf16_bytes(&v),
    ));
    let v = b.rand_vec(2 * 64, 0.3, 0.0);
    b.raw.push((
        "layers.0.ffn.gate.weight",
        "BF16",
        vec![2, 64],
        bf16_bytes(&v),
    ));
    b.raw.push((
        "layers.0.ffn.gate.bias",
        "F32",
        vec![2],
        f32_bytes(&[0.5, -0.5]),
    ));
    let v = b.rand_vec(4 * 64, 0.1, 1.0);
    b.raw.push((
        "layers.0.engram.q_weight",
        "BF16",
        vec![4, 64],
        bf16_bytes(&v),
    ));
    let v = b.rand_vec(4 * 64, 0.1, 1.0);
    b.raw.push((
        "layers.0.engram.k_weight",
        "BF16",
        vec![4, 64],
        bf16_bytes(&v),
    ));

    // Published FP8 (tile-scaled and row-scaled) weights.
    b.push_fp8_tile(
        "layers.0.attn.wq_a.weight",
        "layers.0.attn.wq_a.scale",
        32,
        64,
    );
    b.push_fp8_tile(
        "layers.0.attn.wq_b.weight",
        "layers.0.attn.wq_b.scale",
        64,
        32,
    );
    b.push_fp8_tile(
        "layers.0.attn.wkv.weight",
        "layers.0.attn.wkv.scale",
        32,
        64,
    );
    b.push_fp8_tile(
        "layers.0.attn.wo_b.weight",
        "layers.0.attn.wo_b.scale",
        64,
        32,
    );
    b.push_fp8_tile(
        "layers.0.attn.indexer.wq_b.weight",
        "layers.0.attn.indexer.wq_b.scale",
        64,
        32,
    );
    b.push_fp8_tile(
        "layers.0.ffn.shared_experts.w1.weight",
        "layers.0.ffn.shared_experts.w1.scale",
        32,
        64,
    );
    b.push_fp8_tile(
        "layers.0.ffn.shared_experts.w3.weight",
        "layers.0.ffn.shared_experts.w3.scale",
        32,
        64,
    );
    b.push_fp8_tile(
        "layers.0.ffn.shared_experts.w2.weight",
        "layers.0.ffn.shared_experts.w2.scale",
        64,
        32,
    );
    b.push_fp8_tile(
        "layers.0.engram.wkv.weight",
        "layers.0.engram.wkv.scale",
        320,
        32,
    );
    b.push_fp8_row(
        "layers.0.engram.embed.weight",
        "layers.0.engram.embed.scale",
        120,
        8,
    );

    // Published MXFP4 routed experts (triggers ExpertEncoding::Fp4 inside DeepseekText).
    b.push_fp4(
        "layers.0.ffn.experts.0.w1.weight",
        "layers.0.ffn.experts.0.w1.scale",
        32,
        64,
    );
    b.push_fp4(
        "layers.0.ffn.experts.0.w3.weight",
        "layers.0.ffn.experts.0.w3.scale",
        32,
        64,
    );
    b.push_fp4(
        "layers.0.ffn.experts.0.w2.weight",
        "layers.0.ffn.experts.0.w2.scale",
        64,
        32,
    );
    b.push_fp4(
        "layers.0.ffn.experts.1.w1.weight",
        "layers.0.ffn.experts.1.w1.scale",
        32,
        64,
    );
    b.push_fp4(
        "layers.0.ffn.experts.1.w3.weight",
        "layers.0.ffn.experts.1.w3.scale",
        32,
        64,
    );
    b.push_fp4(
        "layers.0.ffn.experts.1.w2.weight",
        "layers.0.ffn.experts.1.w2.scale",
        64,
        32,
    );

    let raw = b.raw;

    let pub_path = dir.path().join("published.safetensors");
    write_raw_safetensors(&pub_path, &raw);
    let pub_cp = Arc::new(MxCheckpoint::open(&pub_path).unwrap());
    assert!(
        pub_cp.fp4("layers.0.ffn.experts.0.w1.weight").is_some(),
        "routed expert must be recognized as published FP4"
    );

    // Build an identical checkpoint with every weight decoded to F32 (so routed experts use F16 slots).
    let mut f32_raw: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, _, _, _) in &raw {
        if name.ends_with(".scale") {
            continue;
        }
        let decoded = pub_cp.values(name).unwrap();
        f32_raw.push((
            (*name).to_string(),
            "F32",
            decoded.shape,
            f32_bytes(&decoded.values),
        ));
    }
    let f32_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = f32_raw
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    let f32_path = dir.path().join("decoded.safetensors");
    write_raw_safetensors(&f32_path, &f32_refs);
    let f32_cp = Arc::new(MxCheckpoint::open(&f32_path).unwrap());
    assert!(f32_cp.fp4("layers.0.ffn.experts.0.w1.weight").is_none());

    let on = (&gpu.ctx, &gpu.engine);
    let pub_model = DeepseekText::load(on, &pub_cp, &config, mult.clone(), (0..1, 2)).unwrap();
    let f32_model = DeepseekText::load(on, &f32_cp, &config, mult, (0..1, 2)).unwrap();

    let ids = [3u32, 7, 11, 15, 7, 11];
    let compressed = [3i64, 7, 11, 15, 7, 11];
    let mut pub_choice = Vec::new();
    let mut f32_choice = Vec::new();
    let pub_logits = pub_model
        .forward(&ids, (&compressed, 2), true, &mut |_, seen| {
            if let Seen::Choice(c) = seen {
                pub_choice = c.to_vec();
            }
            Ok(())
        })
        .unwrap();
    let f32_logits = f32_model
        .forward(&ids, (&compressed, 2), true, &mut |_, seen| {
            if let Seen::Choice(c) = seen {
                f32_choice = c.to_vec();
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(pub_choice, f32_choice, "index choices must match");
    let pub_v = pollster::block_on(pub_logits.to_vec(&gpu.ctx)).unwrap();
    let f32_v = pollster::block_on(f32_logits.to_vec(&gpu.ctx)).unwrap();
    let diff = apart(&pub_v, &f32_v);
    eprintln!("published FP4+FP8 vs decoded F32 logits diff: {diff:.3e}");
    assert!(
        diff < 2e-5,
        "published FP4+FP8 diverged from decoded F32: {diff}"
    );
}
