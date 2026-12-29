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
use ferrotensor_graph::deepseek::text::{DeepseekText, Seen};
use ferrotensor_loader::deepseek_config::TextConfig;
use ferrotensor_loader::mx_checkpoint::MxCheckpoint;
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
    worst: (f64, String),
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
                for (row, (got, want)) in choice.iter().zip(want.chunks(shape[1])).enumerate() {
                    let seen = want.iter().filter(|v| **v >= 0);
                    let want: Vec<u32> = seen.map(|v| *v as u32).collect();
                    assert_eq!(*got, want, "{name}, row {row}");
                }
            }
        }
        Ok(())
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_DEEPSEEK_TEXT_FIXTURE"]
fn every_layer_gives_what_the_released_formula_gives() {
    let Some(dir) = support::fixture_dir("FERROTENSOR_DEEPSEEK_TEXT_FIXTURE") else {
        return;
    };
    let gpu = common::gpu();
    // The products on cooperative matrices round to f16.
    gpu.engine.set_coop_routed(false);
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
    let hashes = model.hashes(&compressed, pad);
    let want: Vec<u64> = expected
        .integers("hash_ids")
        .0
        .iter()
        .map(|v| *v as u64)
        .collect();
    assert_eq!(hashes, want, "the rows of the n-gram tables");
    for (level, rounded) in [("exact", false), ("stores", true)] {
        let mut check = Check {
            gpu: &gpu,
            expected: &expected,
            level,
            worst: (0.0, String::new()),
        };
        let mut see = |name: &str, seen: Seen<'_>| check.see(name, seen);
        let logits = model
            .forward(&ids, (&compressed, pad), rounded, &mut see)
            .unwrap();
        let logits = pollster::block_on(logits.to_vec(&gpu.ctx)).unwrap();
        let far = apart(&logits, &expected.floats(&format!("logits.{level}")));
        eprintln!(
            "{level}: {} layers, {} tokens, logits {far:.2e} of the largest apart; the worst on the way {:.2e} in {}",
            config.n_layers,
            ids.len(),
            check.worst.0,
            check.worst.1
        );
        assert!(
            far < 2e-5 && check.worst.0 < 2e-5,
            "{level}: {far}, {:?}",
            check.worst
        );
        // The same bits from two runs of layers on two devices, cut where the second reads the
        // store and the choice of the first, with room for as many experts as a token needs.
        let other = common::gpu();
        other.engine.set_coop_routed(false);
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

/// How far a layer may be off the reference. A value of the window that lies next to the
/// middle of two FP8 values can round the other way in f32, and one of them moves a layer's
/// attention by up to 1e-3 of its largest value; from there on every layer has it. For six
/// tokens of the published model the first 28 layers agree to 1.3e-6, then this happens in
/// layers 28 and 31, and the worst after that is 1.1e-3.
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
    let dir = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let (Some(weights), Some(run)) = (
        dir("FERROTENSOR_DEEPSEEK_CHECKPOINT"),
        dir("FERROTENSOR_DEEPSEEK_RUN"),
    ) else {
        eprintln!(
            "FERROTENSOR_DEEPSEEK_CHECKPOINT or FERROTENSOR_DEEPSEEK_RUN is not set: skipped"
        );
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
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
            worst: (0.0, String::new()),
        };
        // One layer at a time on the device, with the experts of six tokens at most.
        let (on, m) = ((&gpu.ctx, &gpu.engine), multipliers.clone());
        let model = DeepseekText::load(on, &checkpoint, &config, m, (l..l + 1, 36)).unwrap();
        let hashes = model.hashes(&compressed, pad);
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
    gpu.engine.set_coop_routed(false);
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

    // 1. Valid checkpoint loads; bad multipliers and empty/mismatched forward inputs return Err.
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
    let logits = model
        .forward(&[1, 2], (&[1, 2], 0), false, &mut noop)
        .unwrap();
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
    let model = DeepseekText::load(on, &cp, &config, mult, (0..1, 2)).unwrap();
    let err = model
        .forward(&[1], (&[1], 0), false, &mut noop)
        .expect_err("inexact routed expert must fail");
    assert!(err.contains(".w1.weight"), "{err}");
}
