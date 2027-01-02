//! What a training run does around its checkpoints: SIGTERM and SIGUSR1, which
//! SLURM and spot instances send before they stop a job, the place in the data
//! that a checkpoint records, and the thread that writes the files.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use ferrotensor_autograd::Tensor;
use ferrotensor_backend::StagingPool;
use ferrotensor_trainer::snapshot::{
    finish_interrupted_save, write_checkpoint, CheckpointTarget, CheckpointWriter, SaveState,
};
use ferrotensor_trainer::{DpoStats, Trainer};
use serde::{Deserialize, Serialize};

/// Set by SIGTERM or SIGUSR1; the training loop reads it after every
/// micro-batch. Another signal sets it again, so it cannot cut the write of
/// the checkpoint short.
#[derive(Default)]
pub(crate) struct Preemption {
    signal: Arc<AtomicUsize>,
    /// Stands in for a signal in tests: it arrives after this many trained
    /// micro-batches.
    #[cfg(test)]
    pub(crate) after_micro_batches: Option<usize>,
    /// Slows every checkpoint write in tests, so that one is still running
    /// when the next thing happens.
    #[cfg(test)]
    pub(crate) write_delay: std::time::Duration,
    /// Saves of the run that had to wait for the write before them, counted
    /// for the tests.
    #[cfg(test)]
    pub(crate) waited: Arc<AtomicUsize>,
}

impl Preemption {
    /// Takes over SIGTERM and SIGUSR1 for the rest of the process. Windows has
    /// neither, and Ctrl-C works there as before.
    pub(crate) fn listen(&self) -> std::io::Result<()> {
        #[cfg(unix)]
        for signal in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGUSR1] {
            signal_hook::flag::register_usize(signal, Arc::clone(&self.signal), signal as usize)?;
        }
        Ok(())
    }

    /// The name of the signal that arrived.
    pub(crate) fn requested(&self) -> Option<&'static str> {
        match self.signal.load(Ordering::SeqCst) {
            0 => None,
            n if n == signal_hook::consts::SIGTERM as usize => Some("SIGTERM"),
            _ => Some("SIGUSR1"),
        }
    }

    /// Counts the trained micro-batches for the stand-in signal of the tests.
    #[cfg(test)]
    pub(crate) fn micro_batch_done(&self, trained: usize) {
        if self.after_micro_batches == Some(trained) {
            self.signal
                .store(signal_hook::consts::SIGTERM as usize, Ordering::SeqCst);
        }
    }
}

/// A run that SIGTERM or SIGUSR1 stopped after a micro-batch, once its
/// checkpoint was on disk; exits with 0, as a scheduler expects.
#[derive(Debug)]
pub(crate) struct Preempted {
    /// `SIGTERM` or `SIGUSR1`.
    pub(crate) signal: &'static str,
    /// Optimizer steps done.
    pub(crate) step: usize,
    /// Sequences already trained into the next step.
    pub(crate) sequences: usize,
    /// Sequences in one step.
    pub(crate) window: usize,
    /// The file that was saved, the one `--resume` takes.
    pub(crate) saved: PathBuf,
    /// The flag that continues this run; `pretrain` has its own.
    pub(crate) resume: String,
}

impl Preempted {
    /// Writes the hint to stderr, and with `--json` the object to stdout.
    pub(crate) fn report(&self, json: bool) {
        eprintln!("{}", self.hint());
        if json {
            let object = serde_json::json!({
                "preempted": self.signal,
                "step": self.step,
                "saved": self.saved,
                "resume": self.resume,
            });
            println!("{object:#}");
        }
    }

    /// The one line `main` writes to stderr.
    pub(crate) fn hint(&self) -> String {
        let into = if self.sequences > 0 {
            format!(
                " and {} of {} sequences into the next",
                self.sequences, self.window
            )
        } else {
            String::new()
        };
        format!(
            "preempted ({}) at step {}{into}: saved {}; continue with {}",
            self.signal,
            self.step,
            self.saved.display(),
            self.resume
        )
    }
}

impl std::fmt::Display for Preempted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "preempted ({}) at step {}", self.signal, self.step)
    }
}

impl std::error::Error for Preempted {}

/// The settings that fix the order of a run's micro-batches and where its
/// accumulation windows close. A saved position is used only by a run with the
/// same ones.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RunShape {
    pub(crate) task: String,
    pub(crate) batch_size: usize,
    pub(crate) sequences_per_step: usize,
    pub(crate) length_buckets: bool,
    pub(crate) examples: usize,
    pub(crate) supervised_tokens: usize,
    /// A digest of the tokens and the mask of the data, in its order.
    pub(crate) data_digest: u64,
}

/// A pair's [`DpoStats`], floats as bits so that JSON keeps them exactly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SavedPair {
    loss: u32,
    chosen_reward: u32,
    rejected_reward: u32,
    margin: u32,
    tokens: usize,
    optimizer_step: bool,
    grad_norm: Option<u32>,
    lr: Option<u32>,
}

impl From<&DpoStats> for SavedPair {
    fn from(s: &DpoStats) -> Self {
        Self {
            loss: s.loss.to_bits(),
            chosen_reward: s.chosen_reward.to_bits(),
            rejected_reward: s.rejected_reward.to_bits(),
            margin: s.margin.to_bits(),
            tokens: s.tokens,
            optimizer_step: s.optimizer_step,
            grad_norm: s.grad_norm.map(f32::to_bits),
            lr: s.lr.map(f32::to_bits),
        }
    }
}

impl From<&SavedPair> for DpoStats {
    fn from(s: &SavedPair) -> Self {
        Self {
            loss: f32::from_bits(s.loss),
            chosen_reward: f32::from_bits(s.chosen_reward),
            rejected_reward: f32::from_bits(s.rejected_reward),
            margin: f32::from_bits(s.margin),
            tokens: s.tokens,
            optimizer_step: s.optimizer_step,
            grad_norm: s.grad_norm.map(f32::from_bits),
            lr: s.lr.map(f32::from_bits),
        }
    }
}

/// Where a run stands in its data, and what its next log line averages.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Position {
    pub(crate) shape: RunShape,
    /// The epoch of the last micro-batch taken, from 0.
    pub(crate) epoch: usize,
    /// Micro-batches of that epoch taken.
    pub(crate) batches: usize,
    /// The bits of the f64 sum of loss times tokens since the last log line.
    loss_sum: u64,
    /// Supervised tokens since the last log line.
    tokens: usize,
    /// Sequences since the last log line.
    sequences: usize,
    /// The preference pairs since the last log line.
    pairs: Vec<SavedPair>,
    /// The bits of the lowest logged loss.
    best: Option<u32>,
}

impl Position {
    /// The position after `batches` micro-batches of `epoch`, with the log
    /// line the run is averaging: its loss sum, tokens and sequences, its
    /// preference pairs, and the lowest loss logged before it.
    pub(crate) fn new(
        shape: &RunShape,
        (epoch, batches): (usize, usize),
        (loss_sum, tokens, sequences): (f64, usize, usize),
        pairs: &[DpoStats],
        best: Option<f32>,
    ) -> Self {
        Self {
            shape: shape.clone(),
            epoch,
            batches,
            loss_sum: loss_sum.to_bits(),
            tokens,
            sequences,
            pairs: pairs.iter().map(SavedPair::from).collect(),
            best: best.map(f32::to_bits),
        }
    }

    /// The loss sum, tokens and sequences of the log line.
    pub(crate) fn window(&self) -> (f64, usize, usize) {
        (f64::from_bits(self.loss_sum), self.tokens, self.sequences)
    }

    /// The preference pairs of the log line.
    pub(crate) fn pairs(&self) -> impl Iterator<Item = DpoStats> + '_ {
        self.pairs.iter().map(DpoStats::from)
    }

    /// The lowest loss logged before the log line.
    pub(crate) fn best(&self) -> Option<f32> {
        self.best.map(f32::from_bits)
    }
}

/// Completes a save of `adapter` that a kill cut short, before anything reads
/// it. Files that the save of the state file did not leave there are kept.
///
/// # Errors
/// A state file that cannot be read, a failed write, or a `.state.json` that
/// does not belong to the state file, whose optimizer state the run would load.
pub(crate) fn finish_save(adapter: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let state = crate::state_path_for(adapter);
    match finish_interrupted_save(adapter, &state)? {
        SaveState::Whole => {}
        SaveState::Completed => eprintln!(
            "resume: the last save of {} was cut short; completed it",
            adapter.display()
        ),
        SaveState::Mismatched(found) if state.is_file() => {
            return Err(crate::unmet(format!(
                "cannot resume {}: {found}. Nothing was changed. Copy the adapter, .state.json \
                 and .state.safetensors of one save together, or move {} away to resume from the \
                 adapter's weights alone",
                adapter.display(),
                state.display()
            )));
        }
        SaveState::Mismatched(found) => eprintln!(
            "warning: {found}. Nothing was changed, and the run resumes from the weights in {} \
             alone",
            adapter.display()
        ),
    }
    Ok(())
}

/// Periodic saves at most this many steps apart keep their staging buffers for
/// the next one. Making them costs about as much as a training step, so further
/// apart it is under 1 percent, and the host memory is better given back.
const KEEP_STAGING_UP_TO: usize = 100;

/// Writes a run's checkpoints on a background thread, one at a time.
#[derive(Default)]
pub(crate) struct Saver {
    writer: CheckpointWriter,
    /// The staging buffers kept from one save to the next, if they are.
    staging: Option<StagingPool>,
    #[cfg(test)]
    delay: std::time::Duration,
    #[cfg(test)]
    waited: Arc<AtomicUsize>,
}

impl Saver {
    /// A saver for a run that saves every `save_every` steps, 0 for one with
    /// no periodic save. Its writes take as long as `preemption` asks, in
    /// tests.
    pub(crate) fn new(preemption: &Preemption, save_every: usize) -> Self {
        #[cfg(not(test))]
        let _ = preemption;
        Self {
            writer: CheckpointWriter::default(),
            staging: (1..=KEEP_STAGING_UP_TO)
                .contains(&save_every)
                .then(StagingPool::default),
            #[cfg(test)]
            delay: preemption.write_delay,
            #[cfg(test)]
            waited: Arc::clone(&preemption.waited),
        }
    }

    /// Asks the GPU for one copy of the state of `trainer` and writes it to
    /// every target, in order. Training does not wait for the copy: the writer
    /// thread does. A write still running ends first, so the host holds at
    /// most one copy.
    ///
    /// # Errors
    /// The error of the write before (its readback included), or a parameter
    /// that is not f32.
    pub(crate) fn save(
        &mut self,
        trainer: &Trainer,
        params: &HashMap<String, Tensor>,
        targets: Vec<CheckpointTarget>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if targets.is_empty() {
            return Ok(());
        }
        #[cfg(test)]
        let asked = std::time::Instant::now();
        self.writer.wait()?;
        #[cfg(test)]
        if asked.elapsed() >= std::time::Duration::from_millis(100) {
            self.waited.fetch_add(1, Ordering::SeqCst);
        }
        let pending = trainer.start_capture(params, self.staging.as_ref())?;
        #[cfg(test)]
        let delay = self.delay;
        self.writer.submit(move || {
            #[cfg(test)]
            std::thread::sleep(delay);
            let snapshot = pending.finish().map_err(|e| e.to_string())?;
            targets
                .iter()
                .try_for_each(|target| write_checkpoint(&snapshot, target))
        })?;
        Ok(())
    }

    /// The result of a write that has finished.
    ///
    /// # Errors
    /// The error of that write.
    pub(crate) fn poll(&mut self) -> Result<(), String> {
        self.writer.poll()
    }

    /// Waits for the write in flight.
    ///
    /// # Errors
    /// The error of that write.
    pub(crate) fn wait(&mut self) -> Result<(), String> {
        self.writer.wait()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    use clap::Parser;
    use ferrotensor_loader::tokenizer::{byte_level_tokenizer_json, BYTE_LEVEL_VOCAB_SIZE};
    use ferrotensor_trainer::pretrain::{write_random_llama, LlamaSize};

    use super::*;
    use crate::{state_path_for, train_with_flag, Cli, Command, Exit};

    #[test]
    fn a_position_survives_json_bit_for_bit() {
        let pair = DpoStats {
            loss: f32::NAN,
            chosen_reward: 0.1,
            rejected_reward: -0.2,
            margin: 0.1 + 0.2,
            tokens: 7,
            optimizer_step: true,
            grad_norm: Some(1.5e-7),
            lr: None,
        };
        let shape = RunShape {
            task: "dpo".to_string(),
            batch_size: 3,
            sequences_per_step: 6,
            length_buckets: true,
            examples: 8,
            supervised_tokens: 100,
            data_digest: u64::MAX - 1,
        };
        let position = Position::new(&shape, (2, 7), (0.1 + 0.2, 5, 3), &[pair], Some(0.3));
        let text = serde_json::to_value(&position).unwrap().to_string();
        let back: Position = serde_json::from_str(&text).unwrap();
        assert_eq!(back, position);
        assert_eq!(back.shape, shape);
        assert_eq!((back.epoch, back.batches), (2, 7));
        let (loss_sum, tokens, sequences) = back.window();
        assert_eq!(loss_sum.to_bits(), (0.1f64 + 0.2).to_bits());
        assert_eq!((tokens, sequences), (5, 3));
        assert_eq!(back.best(), Some(0.3));
        let pairs: Vec<DpoStats> = back.pairs().collect();
        assert_eq!(pairs.len(), 1);
        assert!(pairs[0].loss.is_nan());
        assert_eq!(pairs[0].margin.to_bits(), (0.1f32 + 0.2).to_bits());
        assert_eq!(
            (pairs[0].tokens, pairs[0].grad_norm, pairs[0].lr),
            (7, Some(1.5e-7), None)
        );
    }

    #[test]
    fn the_hint_names_the_signal_the_place_and_the_command() {
        let mid_window = Preempted {
            signal: "SIGUSR1",
            step: 12,
            sequences: 3,
            window: 8,
            saved: PathBuf::from("out/a.safetensors"),
            resume: "--resume out/a.safetensors".to_string(),
        };
        assert_eq!(
            mid_window.hint(),
            "preempted (SIGUSR1) at step 12 and 3 of 8 sequences into the next: saved \
             out/a.safetensors; continue with --resume out/a.safetensors"
        );
        let at_a_step = Preempted {
            signal: "SIGTERM",
            sequences: 0,
            ..mid_window
        };
        assert_eq!(
            at_a_step.hint(),
            "preempted (SIGTERM) at step 12: saved out/a.safetensors; continue with \
             --resume out/a.safetensors"
        );
        assert_eq!(Exit::for_error(&at_a_step), Exit::Success);
    }

    #[cfg(unix)]
    #[test]
    fn sigusr1_sets_the_flag_instead_of_ending_the_process() {
        let preemption = Preemption::default();
        preemption.listen().unwrap();
        assert_eq!(preemption.requested(), None);
        signal_hook::low_level::raise(signal_hook::consts::SIGUSR1).unwrap();
        assert_eq!(preemption.requested(), Some("SIGUSR1"));
    }

    /// A one-block byte-level model with attention dropout, so that every
    /// training loss depends on the step counters; eight examples of tokens
    /// and five preference pairs. Removed on drop.
    struct Fixture(PathBuf);

    impl Fixture {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("ferrotensor-preempt-{tag}-{}", std::process::id()));
            let model = dir.join("model");
            std::fs::create_dir_all(&model).unwrap();
            let size = LlamaSize {
                layers: 1,
                hidden: 16,
                heads: 2,
                mlp_hidden: 32,
                context: 64,
                vocab: BYTE_LEVEL_VOCAB_SIZE,
            };
            write_random_llama(&model, &size, 0).unwrap();
            std::fs::write(
                model.join("tokenizer.json"),
                byte_level_tokenizer_json().to_string(),
            )
            .unwrap();
            let config = model.join("config.json");
            let mut json: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&config).unwrap()).unwrap();
            json["attention_dropout"] = 0.2.into();
            std::fs::write(&config, json.to_string()).unwrap();
            // Eight windows of 16 tokens, one every 15.
            let tokens: Vec<u8> = (0..121u32)
                .flat_map(|i| ((i * 7 + 3) % 200).to_le_bytes())
                .collect();
            std::fs::write(dir.join("tokens.bin"), tokens).unwrap();
            // One token that training never sees and the random model rates
            // high: its loss rises as training goes on, so the first
            // evaluation stays the best one.
            std::fs::write(dir.join("rising.bin"), 258u32.to_le_bytes().repeat(121)).unwrap();
            let pairs: String = (0..5)
                .map(|i| {
                    format!(
                        "{{\"prompt\": \"q{i}\", \"chosen\": \"yes {i}\", \"rejected\": \"no {i}\"}}\n"
                    )
                })
                .collect();
            std::fs::write(dir.join("pairs.jsonl"), pairs).unwrap();
            Self(dir)
        }

        fn path(&self, name: &str) -> String {
            self.0.join(name).display().to_string()
        }

        /// A `train` command line that writes into `out`.
        fn args(&self, out: &str, extra: &[&str]) -> Vec<String> {
            let mut args: Vec<String> = [
                "ferrotensor",
                "train",
                "--seq-len",
                "16",
                "--warmup-steps",
                "2",
                "--lr",
                "1e-2",
                "--log-every",
                "2",
            ]
            .map(String::from)
            .to_vec();
            args.extend([
                "--model".to_string(),
                self.path("model"),
                "--out".to_string(),
                self.path(out),
            ]);
            args.extend(extra.iter().map(|a| a.to_string()));
            args
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Trains with `args` under `preemption` and returns where it stopped.
    fn train(args: &[String], preemption: &Preemption) -> Option<Preempted> {
        let cli = Cli::try_parse_from(args).unwrap();
        let Command::Train(args) = cli.command else {
            panic!("not a train command");
        };
        let no_interrupt = Arc::new(AtomicBool::new(false));
        match pollster::block_on(train_with_flag(*args, &no_interrupt, false, preemption)) {
            Ok(_) => None,
            Err(error) => {
                assert_eq!(Exit::for_error(error.as_ref()), Exit::Success, "{error}");
                Some(*error.downcast::<Preempted>().unwrap())
            }
        }
    }

    /// The training lines of `metrics.jsonl`, without their timings.
    fn rows(out: &str) -> Vec<serde_json::Value> {
        std::fs::read_to_string(Path::new(out).join("metrics.jsonl"))
            .unwrap()
            .lines()
            .filter_map(|line| {
                let mut row: serde_json::Value = serde_json::from_str(line).unwrap();
                let object = row.as_object_mut().unwrap();
                object.remove("seconds");
                object.remove("elapsed");
                object.contains_key("loss").then_some(row)
            })
            .collect()
    }

    /// Every tensor of a safetensors file, by name.
    fn tensors(path: &Path) -> BTreeMap<String, (Vec<usize>, Vec<u8>)> {
        let bytes = std::fs::read(path).unwrap();
        safetensors::SafeTensors::deserialize(&bytes)
            .unwrap()
            .tensors()
            .into_iter()
            .map(|(name, view)| (name, (view.shape().to_vec(), view.data().to_vec())))
            .collect()
    }

    type Tensors = BTreeMap<String, (Vec<usize>, Vec<u8>)>;

    /// The tensors of the checkpoint `file` in `out` and of its state file
    /// (weights, optimizer moments and the gradients of an open window), and
    /// its `.state.json` without the id of the save.
    fn checkpoint(out: &str, file: &str) -> ([Tensors; 2], serde_json::Value) {
        let adapter = Path::new(out).join(file);
        let state = state_path_for(&adapter);
        let mut record: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&state).unwrap()).unwrap();
        assert!(record.as_object_mut().unwrap().remove("save_id").is_some());
        let state = state.with_extension("safetensors");
        ([tensors(&adapter), tensors(&state)], record)
    }

    /// Trains `extra` once without a stop, and once in four runs: stopped
    /// after four micro-batches, then stopped while the write of a
    /// `--save-every` checkpoint is still running, then stopped one
    /// micro-batch later with one save, then to the end. Before the last run
    /// the adapter and `.state.json` are put back to what that one save found,
    /// as a kill right after the rename of its state file leaves them. The
    /// four runs must log the lines of the one run and end with its files.
    /// `stops` are the (step, sequences, window) of the first two stops.
    fn assert_stopped_runs_match_one_run(
        fixture: &Fixture,
        extra: &[&str],
        stops: [(usize, usize, usize); 2],
        files: &[&str],
    ) {
        assert!(train(&fixture.args("whole", extra), &Preemption::default()).is_none());

        let args = fixture.args("parts", extra);
        let first = Preemption {
            after_micro_batches: Some(4),
            ..Preemption::default()
        };
        let stop = train(&args, &first).expect("the first stop");
        assert_eq!((stop.step, stop.sequences, stop.window), stops[0]);
        let saved = stop.saved.display().to_string();

        let mut args = args;
        args.extend(["--resume".to_string(), saved]);
        let second = Preemption {
            after_micro_batches: Some(2),
            write_delay: Duration::from_millis(400),
            ..Preemption::default()
        };
        let mut every_step = args.clone();
        if !extra.contains(&"--save-every") {
            every_step.extend(["--save-every".to_string(), "1".to_string()]);
        }
        let stop = train(&every_step, &second).expect("the second stop");
        assert_eq!((stop.step, stop.sequences, stop.window), stops[1]);
        assert!(
            second.waited.load(Ordering::SeqCst) >= 1,
            "the stop must come while a write is running"
        );

        let before: Vec<(PathBuf, Vec<u8>)> = [stop.saved.clone(), state_path_for(&stop.saved)]
            .into_iter()
            .map(|path| {
                let bytes = std::fs::read(&path).unwrap();
                (path, bytes)
            })
            .collect();
        let mut once = args.clone();
        if let Some(at) = once.iter().position(|a| a == "--save-every") {
            once.drain(at..at + 2);
        }
        let third = Preemption {
            after_micro_batches: Some(1),
            ..Preemption::default()
        };
        train(&once, &third).expect("the third stop");
        for (path, bytes) in before {
            std::fs::write(path, bytes).unwrap();
        }
        assert!(train(&args, &Preemption::default()).is_none());

        let (whole, parts) = (fixture.path("whole"), fixture.path("parts"));
        let expected = rows(&whole);
        assert!(expected.len() >= 3, "{expected:?}");
        assert_eq!(rows(&parts), expected);
        for file in files {
            assert_eq!(checkpoint(&parts, file), checkpoint(&whole, file), "{file}");
        }
    }

    /// The test gate with stand-in signals. Batches of 3, 3 and 2 sequences in
    /// windows of 6 leave most micro-batches ending inside a window.
    #[test]
    #[ignore = "needs a GPU"]
    fn stopped_runs_train_the_same_steps_as_one_run() {
        let fixture = Fixture::new("sft");
        let data = fixture.path("tokens.bin");
        let extra = [
            "--data",
            data.as_str(),
            "--task",
            "pretrain",
            "--batch-size",
            "3",
            "--grad-accum",
            "2",
            "--max-steps",
            "10",
        ];
        assert_stopped_runs_match_one_run(
            &fixture,
            &extra,
            [(1, 5, 6), (2, 4, 6)],
            &["lora_adapters.safetensors"],
        );
    }

    /// The DPO log line averages every pair since the last one, across a stop.
    #[test]
    #[ignore = "needs a GPU"]
    fn stopped_dpo_runs_train_the_same_steps_as_one_run() {
        let fixture = Fixture::new("dpo");
        let data = fixture.path("pairs.jsonl");
        let extra = [
            "--data",
            data.as_str(),
            "--task",
            "dpo",
            "--no-chat-template",
            "--batch-size",
            "2",
            "--grad-accum",
            "2",
            "--max-steps",
            "6",
        ];
        assert_stopped_runs_match_one_run(
            &fixture,
            &extra,
            [(1, 3, 4), (2, 2, 4)],
            &["lora_adapters.safetensors"],
        );
    }

    /// The best step and its loss come back with a resume: the `--keep-best`
    /// adapter and the last one end as in one run.
    #[test]
    #[ignore = "needs a GPU"]
    fn stopped_keep_best_runs_keep_the_same_best_step() {
        let fixture = Fixture::new("keep-best");
        let data = fixture.path("tokens.bin");
        let rising = fixture.path("rising.bin");
        let extra = [
            "--data",
            data.as_str(),
            "--eval-data",
            rising.as_str(),
            "--eval-every",
            "2",
            "--keep-best",
            "--save-every",
            "1",
            "--task",
            "pretrain",
            "--batch-size",
            "3",
            "--grad-accum",
            "2",
            "--max-steps",
            "8",
        ];
        assert_stopped_runs_match_one_run(
            &fixture,
            &extra,
            [(1, 5, 6), (2, 4, 6)],
            &[
                "lora_adapters.safetensors",
                "lora_adapters.last.safetensors",
            ],
        );
        // The first evaluation stays the best one, so a resume that forgot it
        // would have kept a later step.
        let adapter = Path::new(&fixture.path("whole")).join("lora_adapters.safetensors");
        let kept = ferrotensor_trainer::checkpoint::read_kept_best(&adapter)
            .unwrap()
            .expect("a kept best");
        assert_eq!(kept.step, 2);
    }

    /// A stop in the first accumulation window saves a checkpoint that has no
    /// optimizer step yet; the resume still ends like one run.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_stop_before_the_first_step_resumes_as_one_run() {
        let fixture = Fixture::new("first-window");
        let data = fixture.path("tokens.bin");
        let extra = [
            "--data",
            data.as_str(),
            "--task",
            "pretrain",
            "--batch-size",
            "3",
            "--grad-accum",
            "2",
            "--max-steps",
            "6",
        ];
        assert!(train(&fixture.args("whole", &extra), &Preemption::default()).is_none());
        let mut args = fixture.args("parts", &extra);
        let first = Preemption {
            after_micro_batches: Some(1),
            ..Preemption::default()
        };
        let stop = train(&args, &first).expect("the stop");
        assert_eq!((stop.step, stop.sequences, stop.window), (0, 3, 6));
        args.extend(["--resume".to_string(), stop.saved.display().to_string()]);
        assert!(train(&args, &Preemption::default()).is_none());
        let (whole, parts) = (fixture.path("whole"), fixture.path("parts"));
        assert_eq!(rows(&parts), rows(&whole));
        let file = "lora_adapters.safetensors";
        assert_eq!(checkpoint(&parts, file), checkpoint(&whole, file));
    }

    /// Stops inside the last window of a run, which the data does not fill,
    /// and between its last sequence and its step.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_run_stopped_in_its_unfilled_last_window_ends_like_one_run() {
        let fixture = Fixture::new("last-window");
        let (tokens, pairs) = (fixture.path("tokens.bin"), fixture.path("pairs.jsonl"));
        let sft = [
            "--data",
            tokens.as_str(),
            "--task",
            "pretrain",
            "--batch-size",
            "1",
            "--grad-accum",
            "5",
            "--epochs",
            "3",
        ];
        let dpo = [
            "--data",
            pairs.as_str(),
            "--task",
            "dpo",
            "--no-chat-template",
            "--batch-size",
            "1",
            "--grad-accum",
            "3",
            "--epochs",
            "1",
        ];
        // 24 sequences in windows of 5, and 5 pairs in windows of 3.
        for (name, extra, stop_after, stops, steps) in [
            ("sft", &sft[..], [22, 2], [(4, 2, 5), (4, 4, 5)], 5),
            ("dpo", &dpo[..], [4, 1], [(1, 1, 3), (1, 2, 3)], 2),
        ] {
            let (whole, parts) = (format!("whole-{name}"), format!("parts-{name}"));
            assert!(train(&fixture.args(&whole, extra), &Preemption::default()).is_none());
            let mut args = fixture.args(&parts, extra);
            for (after, at) in stop_after.into_iter().zip(stops) {
                let preemption = Preemption {
                    after_micro_batches: Some(after),
                    ..Preemption::default()
                };
                let stop = train(&args, &preemption).expect("a stop");
                assert_eq!((stop.step, stop.sequences, stop.window), at, "{name}");
                if !args.contains(&"--resume".to_string()) {
                    args.extend(["--resume".to_string(), stop.saved.display().to_string()]);
                }
            }
            assert!(train(&args, &Preemption::default()).is_none());
            // Nothing is left: it saves again and changes nothing.
            assert!(train(&args, &Preemption::default()).is_none());
            let (whole, parts) = (fixture.path(&whole), fixture.path(&parts));
            let expected = rows(&whole);
            assert_eq!(expected.last().unwrap()["step"], steps, "{expected:?}");
            assert_eq!(rows(&parts), expected);
            let file = "lora_adapters.safetensors";
            assert_eq!(checkpoint(&parts, file), checkpoint(&whole, file), "{name}");
        }
    }

    /// A resume with more epochs, after the step of an unfilled last window or
    /// from inside it, trains on every sequence once per epoch.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_resume_with_more_epochs_counts_no_sequence_twice() {
        let fixture = Fixture::new("more-epochs");
        let data = fixture.path("tokens.bin");
        let extra = [
            "--data",
            data.as_str(),
            "--task",
            "pretrain",
            "--batch-size",
            "1",
            "--grad-accum",
            "5",
        ];
        // 8 sequences of 15 targets: windows of 5, 3, 5 and 3, or of 5, 5, 5
        // and 1 when the second window was still open.
        for (out, stop_after) in [("finished", None), ("stopped", Some(7))] {
            let mut args = fixture.args(out, &extra);
            let preemption = Preemption {
                after_micro_batches: stop_after,
                ..Preemption::default()
            };
            let stop = train(&args, &preemption).map(|stop| (stop.step, stop.sequences));
            assert_eq!(stop, stop_after.map(|_| (1, 2)));
            let saved = Path::new(&fixture.path(out)).join("lora_adapters.safetensors");
            args.extend(["--resume".to_string(), saved.display().to_string()]);
            args.extend(["--epochs".to_string(), "2".to_string()]);
            assert!(train(&args, &Preemption::default()).is_none());
            let log = rows(&fixture.path(out));
            assert_eq!(log.last().unwrap()["step"], 4, "{log:?}");
            let tokens: u64 = log.iter().map(|row| row["tokens"].as_u64().unwrap()).sum();
            assert_eq!(tokens, 2 * 8 * 15, "{out}: {log:?}");
        }
    }

    /// Trains every weight of a model whose last norm is `norm` with the loss
    /// scaler of `f16-mixed` and the flags `extra`.
    fn train_scaled(
        fixture: &Fixture,
        norm: f32,
        extra: &[&str],
        preemption: &Preemption,
    ) -> Result<crate::TrainSummary, Box<dyn std::error::Error>> {
        let model = Path::new(&fixture.path("model")).join("model.safetensors");
        let mut bytes = std::fs::read(&model).unwrap();
        let place = {
            let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
            let data = tensors.tensor("model.norm.weight").unwrap().data();
            let start = data.as_ptr() as usize - bytes.as_ptr() as usize;
            start..start + data.len()
        };
        for value in bytes[place].as_chunks_mut::<4>().0 {
            *value = norm.to_le_bytes();
        }
        std::fs::write(&model, bytes).unwrap();

        let data = fixture.path("tokens.bin");
        let all = ["--train-modules", "full", "--task", "pretrain", "--data"];
        let extra = [&all[..], &[data.as_str()], extra].concat();
        let cli = Cli::try_parse_from(fixture.args("out", &extra)).unwrap();
        let Command::Train(mut args) = cli.command else {
            panic!("not a train command");
        };
        args.precision = crate::pretrain::Precision::F16Mixed;
        let no_interrupt = Arc::new(AtomicBool::new(false));
        let run = train_with_flag(*args, &no_interrupt, false, preemption);
        pollster::block_on(run)
    }

    /// A run loses no step to its loss scale. But no scale helps the activations of a last norm of
    /// 1e15 where a product of them runs on cooperative matrices, in f16: such a run leaves those
    /// after that many steps.
    fn assert_lost_steps(scaler: &crate::LossScalerRecord) {
        let left = u64::from(ferrotensor_trainer::COOP_FALLBACK_SKIPS);
        let lost = scaler.skipped_steps;
        assert!(
            lost == 0 || lost == left && scaler.f16_overflows > 0,
            "{lost} steps lost, {} overflows",
            scaler.f16_overflows
        );
    }

    /// Three sequences in one window of 8.
    const ONE_WINDOW: [&str; 6] = [
        "--max-samples",
        "3",
        "--batch-size",
        "8",
        "--grad-accum",
        "1",
    ];

    /// Gradients past the range of f32 at the first loss scales: a run of one
    /// window takes its step at a lower scale.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_run_whose_only_step_overflows_takes_it_at_a_lower_loss_scale() {
        let fixture = Fixture::new("scaled");
        let summary = train_scaled(&fixture, 1e15, &ONE_WINDOW, &Preemption::default());
        let summary = summary.unwrap();
        assert_eq!(summary.steps, 1);
        let scaler = summary.loss_scaler.expect("a loss scaler");
        assert_lost_steps(&scaler);
        assert!(scaler.scale < 65536.0);
    }

    /// With a loss scaler, a run whose gradients are never finite goes over
    /// its data until the guard against skipped steps stops it. That error
    /// too says that nothing was trained, and no weights are saved.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_scaled_run_without_a_step_saves_nothing() {
        let fixture = Fixture::new("scaled-nan");
        let error = train_scaled(&fixture, f32::NAN, &ONE_WINDOW, &Preemption::default())
            .expect_err("no step is possible");
        assert_eq!(Exit::for_error(error.as_ref()), Exit::RuntimeError);
        let error = error.to_string();
        assert!(error.contains("32 optimizer steps in a row"), "{error}");
        assert!(error.contains("nothing was trained"), "{error}");
        let out = fixture.path("out");
        let left: Vec<_> = std::fs::read_dir(out).unwrap().flatten().collect();
        let left = left.iter().filter(|f| f.file_name() != "metrics.jsonl");
        assert_eq!(left.count(), 0);
    }

    /// A run of whole epochs whose first step overflows takes the planned
    /// steps: the held-out loss after the last one is measured once, and a
    /// signal that comes with it finds a finished run.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_last_step_after_an_overflow_ends_the_run() {
        let fixture = Fixture::new("last-after-skip");
        let held_out = fixture.path("rising.bin");
        let extra = [
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--epochs",
            "2",
            "--eval-data",
            held_out.as_str(),
            "--eval-every",
            "1",
        ];
        let with_last = Preemption {
            after_micro_batches: Some(16),
            ..Preemption::default()
        };
        let summary = train_scaled(&fixture, 1e15, &extra, &with_last).unwrap();
        let scaler = summary.loss_scaler.expect("a loss scaler");
        assert_lost_steps(&scaler);
        assert_eq!(summary.steps + scaler.skipped_steps as usize, 16);
        let log = std::fs::read_to_string(Path::new(&fixture.path("out")).join("metrics.jsonl"));
        let last = format!("\"step\":{}}}", summary.steps);
        let log = log.unwrap();
        let evaluated = log
            .lines()
            .filter(|l| l.contains("eval_loss") && l.ends_with(&last));
        assert_eq!(evaluated.count(), 1, "{log}");
    }

    /// Nothing is saved for the last step beside the end of the run, and a
    /// signal that comes with it finds a finished run.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_last_step_ends_the_run() {
        let fixture = Fixture::new("last-step");
        let data = fixture.path("tokens.bin");
        // 8 sequences in 3 epochs: 4 full windows of 6, closed by the ninth
        // batch, and 5 windows of 5, the last closed after the last batch.
        for (out, batch, accum, after, steps) in
            [("full", "3", "2", 9, "4"), ("rest", "1", "5", 25, "5")]
        {
            let extra = [
                "--data",
                data.as_str(),
                "--task",
                "pretrain",
                "--batch-size",
                batch,
                "--grad-accum",
                accum,
                "--epochs",
                "3",
                "--save-every",
                steps,
            ];
            let with_last = Preemption {
                after_micro_batches: Some(after),
                ..Preemption::default()
            };
            let stop = train(&fixture.args(out, &extra), &with_last);
            assert!(stop.is_none(), "{out}: {stop:?}");
            let slow = Preemption {
                write_delay: Duration::from_millis(400),
                ..Preemption::default()
            };
            let again = format!("{out}-again");
            assert!(train(&fixture.args(&again, &extra), &slow).is_none());
            assert_eq!(slow.waited.load(Ordering::SeqCst), 0, "{out}: two saves");
            let log = rows(&fixture.path(&again));
            assert_eq!(log.last().unwrap()["step"].to_string(), steps, "{log:?}");
        }
    }
}
