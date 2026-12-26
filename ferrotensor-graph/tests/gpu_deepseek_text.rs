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

/// The largest difference, of the largest value.
fn apart(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let far = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    f64::from(far.fold(0f32, f32::max)) / f64::from(top)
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
                if far > self.worst.0 {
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
    let Some(dir) = std::env::var_os("FERROTENSOR_DEEPSEEK_TEXT_FIXTURE").map(PathBuf::from) else {
        eprintln!("FERROTENSOR_DEEPSEEK_TEXT_FIXTURE is not set: skipped");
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
