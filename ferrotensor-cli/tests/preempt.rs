//! The preemption gate: the built `ferrotensor` binary is stopped by real
//! signals in the middle of a run, resumed, and compared with a run that was
//! never stopped: the same log lines and the same files, bit for bit.

#![cfg(unix)]
#![allow(clippy::expect_used, clippy::panic)]

mod common;

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use common::{write_tiny_llama, write_tiny_tokenizer, write_token_bin, TempDir};
use ferrotensor_trainer::checkpoint::TrainingCheckpoint;

/// Longer than any step or model load here; a run that says nothing for this
/// long hangs.
const SILENCE: Duration = Duration::from_secs(300);

/// A running `ferrotensor`, whose stderr arrives line by line.
struct Running {
    child: Child,
    lines: Receiver<String>,
    stderr: String,
}

struct Finished {
    status: ExitStatus,
    stdout: String,
    stderr: String,
}

impl Running {
    fn start(args: &[&str]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start ferrotensor");
        let stderr = child.stderr.take().expect("stderr");
        let (send, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines() {
                let line = line.expect("stderr is text");
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            lines,
            stderr: String::new(),
        }
    }

    /// The next line of stderr, or `None` once the process has closed it.
    fn line(&mut self) -> Option<String> {
        match self.lines.recv_timeout(SILENCE) {
            Ok(line) => {
                self.stderr.push_str(&line);
                self.stderr.push('\n');
                Some(line)
            }
            Err(RecvTimeoutError::Disconnected) => None,
            Err(RecvTimeoutError::Timeout) => {
                self.child.kill().expect("kill");
                panic!("ferrotensor said nothing for {SILENCE:?}:\n{}", self.stderr)
            }
        }
    }

    /// Reads up to the log line of `step` or of a later one.
    fn wait_for_step(&mut self, step: usize) {
        while let Some(line) = self.line() {
            if logged_step(&line).is_some_and(|logged| logged >= step) {
                return;
            }
        }
        panic!("the run ended before step {step}:\n{}", self.stderr);
    }

    /// Sends `signal` to the process; false when it has already ended.
    fn signal(&self, signal: &str) -> bool {
        Command::new("kill")
            .arg(format!("-{signal}"))
            .arg(self.child.id().to_string())
            .status()
            .expect("run kill")
            .success()
    }

    fn finish(mut self) -> Finished {
        while self.line().is_some() {}
        let mut stdout = String::new();
        self.child
            .stdout
            .take()
            .expect("stdout")
            .read_to_string(&mut stdout)
            .expect("read stdout");
        Finished {
            status: self.child.wait().expect("wait"),
            stdout,
            stderr: self.stderr,
        }
    }
}

/// The step of a line of the training log.
fn logged_step(line: &str) -> Option<usize> {
    let (head, _) = line.split_once('|')?;
    head.trim().parse().ok()
}

/// A resume that does not take up the position skips the data of the trained
/// steps instead, which can give the same numbers, so its warning fails a test
/// by itself.
fn assert_position_taken_up(done: &Finished) {
    assert!(!done.stderr.contains("has no position"), "{}", done.stderr);
}

/// A run that nothing stops.
fn run_to_the_end(args: &[&str]) -> Finished {
    let done = Running::start(args).finish();
    assert_eq!(done.status.code(), Some(0), "{}", done.stderr);
    done
}

/// Starts `args`, sends `signals` once the log line of `step` is out, and
/// checks the exit status 0 and the object of a preempted run, which it
/// returns.
fn preempt(args: &[&str], step: usize, signals: &[&str]) -> serde_json::Value {
    let mut running = Running::start(args);
    running.wait_for_step(step);
    let (first, more) = signals.split_first().expect("a signal");
    assert!(running.signal(first), "kill -{first}");
    for signal in more {
        // The process may be gone by now, which is as good.
        running.signal(signal);
    }
    stopped(&running.finish(), signals)
}

/// Checks the exit status 0 and the object of a run preempted by one of
/// `signals`, and returns the object.
fn stopped(done: &Finished, signals: &[&str]) -> serde_json::Value {
    assert_eq!(done.status.code(), Some(0), "{}", done.stderr);
    let stopped: serde_json::Value = serde_json::from_str(&done.stdout)
        .unwrap_or_else(|e| panic!("{e}: {}\n{}", done.stdout, done.stderr));
    let name = stopped["preempted"].as_str().expect("the signal");
    assert!(
        signals.iter().any(|s| format!("SIG{s}") == name),
        "{stopped}"
    );
    assert!(
        done.stderr
            .contains(&format!("preempted ({name}) at step ")),
        "{}",
        done.stderr
    );
    assert_position_taken_up(done);
    stopped
}

/// A save held in flight by a named pipe at the path its state file is written
/// to: the first byte of that file, and the pipe's read end. While the read end
/// is open and not read from, the writer is blocked and is told of no error.
struct HeldSave {
    path: PathBuf,
    read_end: std::fs::File,
    first: u8,
}

impl HeldSave {
    /// Returns once `running` has opened the pipe at `path` and written into
    /// it. Fails when the run ends without having done so.
    fn at(path: &Path, running: &mut Running) -> Self {
        let (send, started) = channel();
        let reader = path.to_path_buf();
        std::thread::spawn(move || {
            let mut file = std::fs::File::open(reader).expect("open the pipe");
            let mut byte = [0u8];
            file.read_exact(&mut byte).expect("the first byte");
            send.send((file, byte[0])).expect("hand over the pipe");
        });
        let asked = Instant::now();
        let (read_end, first) = loop {
            // Asked before the wait: what the run wrote before it ended
            // arrives within that wait.
            let ended = running.child.try_wait().expect("the child");
            if let Ok(held) = started.recv_timeout(Duration::from_secs(1)) {
                break held;
            }
            if let Some(status) = ended {
                while running.line().is_some() {}
                panic!(
                    "the run ended ({status}) before a save was written to {}:\n{}",
                    path.display(),
                    running.stderr
                );
            }
            assert!(asked.elapsed() < SILENCE, "no save within {SILENCE:?}");
        };
        Self {
            path: path.to_path_buf(),
            read_end,
            first,
        }
    }

    /// Lets the save go on. Once it has written everything, the writer syncs
    /// and renames what is at its path, which a pipe does not allow: a file
    /// takes the pipe's place, and what comes out of the pipe goes into it.
    fn release(mut self) {
        std::fs::remove_file(&self.path).expect("remove the pipe");
        let mut file = std::fs::File::create(&self.path).expect("a file in its place");
        file.write_all(&[self.first]).expect("the first byte");
        std::io::copy(&mut self.read_end, &mut file).expect("the rest of the save");
    }
}

fn mkfifo(path: &Path) {
    let made = Command::new("mkfifo").arg(path).status();
    assert!(made.expect("run mkfifo").success());
}

fn text(path: &Path) -> &str {
    path.to_str().expect("a UTF-8 path")
}

/// The training lines of `metrics.jsonl` in `out`, without their timings.
fn rows(out: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(out.join("metrics.jsonl"))
        .expect("metrics.jsonl")
        .lines()
        .filter_map(|line| {
            let mut row: serde_json::Value = serde_json::from_str(line).expect("a JSON line");
            let object = row.as_object_mut().expect("an object");
            object.remove("seconds");
            object.remove("elapsed");
            object.contains_key("loss").then_some(row)
        })
        .collect()
}

type Tensors = BTreeMap<String, (Vec<usize>, Vec<u8>)>;

fn tensors(path: &Path) -> Tensors {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    safetensors::SafeTensors::deserialize(&bytes)
        .expect("safetensors")
        .tensors()
        .into_iter()
        .map(|(name, view)| (name, (view.shape().to_vec(), view.data().to_vec())))
        .collect()
}

/// The tensors of the checkpoint `file` in `out` and of its state file, and
/// its `.state.json` without the id of the save.
fn checkpoint(out: &Path, file: &str) -> ([Tensors; 2], serde_json::Value) {
    let record = std::fs::read_to_string(out.join(format!("{file}.state.json")));
    let mut record: serde_json::Value =
        serde_json::from_str(&record.expect("state.json")).expect("JSON");
    let id = record.as_object_mut().and_then(|r| r.remove("save_id"));
    assert!(id.is_some(), "{record}");
    // `pretrain` trains a model and tokens that it writes into the output
    // directory, so their paths differ between the two runs.
    record["training_state"]["model_path"].take();
    record["training_state"]["dataset_path"].take();
    (
        [
            tensors(&out.join(file)),
            tensors(&out.join(format!("{file}.state.safetensors"))),
        ],
        record,
    )
}

/// The tiny llama with attention dropout, so that every loss depends on the
/// step counters, and 481 tokens: 32 examples of 16.
struct Fixture {
    dir: TempDir,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let dir = TempDir::new(tag);
        let model = dir.path().join("model");
        std::fs::create_dir_all(&model).expect("model dir");
        write_tiny_llama(&model);
        write_tiny_tokenizer(&model);
        let config = model.join("config.json");
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&config).expect("config"))
                .expect("config JSON");
        json["attention_dropout"] = 0.2.into();
        std::fs::write(&config, json.to_string()).expect("write config");
        write_token_bin(&dir.path().join("tokens.bin"), 481);
        Self { dir }
    }

    fn path(&self, name: &str) -> String {
        text(&self.dir.path().join(name)).to_string()
    }

    /// `command` on the model and the tokens, into `out`, one log line per
    /// step. A step takes 11 sequences and an epoch has batches of 11, 11 and
    /// 10, so from step 3 to step 31 no step ends where a batch does, and a
    /// resume that skips data in place of the position trains other weights.
    fn args(&self, command: &str, out: &str, extra: &[&str]) -> Vec<String> {
        let mut args: Vec<String> = [
            command,
            "--task",
            "pretrain",
            "--seq-len",
            "16",
            "--batch-size",
            "11",
            "--grad-accum",
            "1",
            "--log-every",
            "1",
            "--warmup-steps",
            "2",
            "--lr",
            "1e-2",
            "--max-steps",
            "60",
            "--json",
        ]
        .map(String::from)
        .to_vec();
        args.extend([
            "--model".to_string(),
            self.path("model"),
            "--data".to_string(),
            self.path("tokens.bin"),
            "--out".to_string(),
            self.path(out),
        ]);
        args.extend(extra.iter().map(|a| a.to_string()));
        args
    }
}

fn refs(args: &[String]) -> Vec<&str> {
    args.iter().map(String::as_str).collect()
}

/// SIGTERM, more signals while the checkpoint is being written, a resume that
/// Ctrl-C (SIGINT) stops, and a resume to the end.
#[test]
#[ignore = "needs a GPU"]
fn a_preempted_and_an_interrupted_train_run_end_like_one_run() {
    let fixture = Fixture::new("preempt-train");
    let whole = fixture.args("train", "whole", &[]);
    run_to_the_end(&refs(&whole));

    let parts = fixture.args("train", "parts", &[]);
    let stopped = preempt(&refs(&parts), 4, &["TERM", "TERM", "USR1"]);
    let step = stopped["step"].as_u64().expect("a step") as usize;
    assert!((4..50).contains(&step), "{stopped}");
    let saved = stopped["saved"].as_str().expect("the file").to_string();
    assert!(saved.ends_with("lora_adapters.safetensors"), "{saved}");
    assert_eq!(stopped["resume"], format!("--resume {saved}"));

    let mut resumed = parts.clone();
    resumed.extend(["--resume".to_string(), saved]);
    let mut running = Running::start(&refs(&resumed));
    running.wait_for_step(step + 3);
    assert!(running.signal("INT"));
    let done = running.finish();
    assert_eq!(done.status.code(), Some(130), "{}", done.stderr);
    assert!(
        done.stderr.contains("interrupted at step"),
        "{}",
        done.stderr
    );
    assert_position_taken_up(&done);

    assert_position_taken_up(&run_to_the_end(&refs(&resumed)));
    let (whole, parts) = (
        fixture.dir.path().join("whole"),
        fixture.dir.path().join("parts"),
    );
    let expected = rows(&whole);
    assert_eq!(expected.len(), 60);
    assert_eq!(rows(&parts), expected);
    let file = "lora_adapters.safetensors";
    assert_eq!(checkpoint(&parts, file), checkpoint(&whole, file));
}

/// `finetune` plans its settings and then trains like `train`.
#[test]
#[ignore = "needs a GPU"]
fn a_preempted_finetune_run_ends_like_one_run() {
    let fixture = Fixture::new("preempt-finetune");
    let extra = ["--lora-rank", "4", "--memory-mib", "100000"];
    let whole = fixture.args("finetune", "whole", &extra);
    let summary = run_to_the_end(&refs(&whole)).stdout;
    let summary: serde_json::Value = serde_json::from_str(&summary).expect("summary");
    assert_eq!(summary["chosen"]["batch_size"], 11, "{summary}");
    assert_eq!(summary["grad_accum"], 1, "{summary}");

    let parts = fixture.args("finetune", "parts", &extra);
    let stopped = preempt(&refs(&parts), 4, &["USR1"]);
    let saved = stopped["saved"].as_str().expect("the file").to_string();
    let mut resumed = parts.clone();
    resumed.extend(["--resume".to_string(), saved]);
    assert_position_taken_up(&run_to_the_end(&refs(&resumed)));

    let (whole, parts) = (
        fixture.dir.path().join("whole"),
        fixture.dir.path().join("parts"),
    );
    let expected = rows(&whole);
    assert_eq!(expected.len(), 60);
    assert_eq!(rows(&parts), expected);
    let file = "lora_adapters.safetensors";
    assert_eq!(checkpoint(&parts, file), checkpoint(&whole, file));
}

/// A text corpus of short lines that differ from each other: about 30 examples
/// of 16, so an epoch ends in a batch short of 11.
fn corpus(dir: &Path) -> String {
    let lines: String = (0..16)
        .map(|i| {
            format!(
                "line {i}: the {} fox {} {}.\n",
                ["red", "grey", "quick"][i % 3],
                i * i,
                i * 7
            )
        })
        .collect();
    let path = dir.join("corpus.txt");
    std::fs::write(&path, lines).expect("write corpus");
    text(&path).to_string()
}

/// `pretrain` of a new model into `out`.
fn pretrain_args(data: &str, out: &Path, extra: &[&str]) -> Vec<String> {
    let mut args: Vec<String> = [
        "pretrain",
        "--heads",
        "2",
        "--context",
        "16",
        "--batch-size",
        "11",
        "--grad-accum",
        "1",
        "--log-every",
        "1",
        "--warmup-steps",
        "2",
        "--lr",
        "1e-2",
        "--json",
        "--data",
        data,
        "--out",
        text(out),
    ]
    .map(String::from)
    .to_vec();
    args.extend(extra.iter().map(|a| a.to_string()));
    args
}

/// `pretrain` with tied embeddings, the default, with f32 weights, with f16
/// copies and a loss scaler, and with Muon: stopped twice, it ends with the
/// losses, the weights, the moments and the model of one run.
#[test]
#[ignore = "needs a GPU"]
fn preempted_pretrain_runs_end_like_one_run() {
    let dir = TempDir::new("preempt-pretrain");
    let data = corpus(dir.path());
    for (precision, optimizer) in [("f32", "adamw"), ("f16-mixed", "adamw"), ("f32", "muon")] {
        let extra = [
            "--layers",
            "1",
            "--hidden",
            "16",
            "--max-steps",
            "60",
            "--precision",
            precision,
            "--optimizer",
            optimizer,
        ];
        let run = format!("{precision}-{optimizer}");
        let whole = dir.path().join(format!("whole-{run}"));
        let summary = run_to_the_end(&refs(&pretrain_args(&data, &whole, &extra))).stdout;
        let summary: serde_json::Value = serde_json::from_str(&summary).expect("summary");
        assert_eq!(summary["precision"], precision, "{summary}");
        assert_eq!(summary["optimizer"], optimizer, "{summary}");

        let parts = dir.path().join(format!("parts-{run}"));
        let args = pretrain_args(&data, &parts, &extra);
        let stopped = preempt(&refs(&args), 4, &["TERM"]);
        assert_eq!(stopped["resume"], "pretrain --resume with the same flags");
        assert!(
            !parts.join("model.safetensors").exists(),
            "a preempted run does not export"
        );
        let step = stopped["step"].as_u64().expect("a step") as usize;
        let mut resumed = args.clone();
        resumed.push("--resume".to_string());
        preempt(&refs(&resumed), step + 5, &["USR1"]);
        assert_position_taken_up(&run_to_the_end(&refs(&resumed)));

        let expected = rows(&whole);
        assert_eq!(expected.len(), 60);
        assert_eq!(rows(&parts), expected, "{run}");
        let file = "trained_weights.safetensors";
        // One table is the embedding and the head, so no head is saved.
        let saved = tensors(&parts.join(file));
        assert!(saved.contains_key("model.embed_tokens.weight"), "{run}");
        assert!(!saved.contains_key("lm_head.weight"), "{run}");
        assert_eq!(checkpoint(&parts, file), checkpoint(&whole, file), "{run}");
        // Two runs that end alike write the same bytes, so a checksum can
        // tell whether they did.
        for file in [file, "model.safetensors"] {
            let read = |out: &Path| std::fs::read(out.join(file)).expect("an output file");
            assert!(
                read(&parts) == read(&whole),
                "{run}: {file} differs in its bytes"
            );
        }
    }
}

/// A checkpoint that cannot be written ends the run with exit status 1 and an
/// error that names it.
#[test]
#[ignore = "needs a GPU"]
fn a_checkpoint_that_cannot_be_written_fails_the_run() {
    let fixture = Fixture::new("preempt-write-error");
    // The state file is written under this name first; a directory of the
    // name makes that write fail.
    let blocked = "out/lora_adapters.safetensors.state.safetensors.tmp";
    std::fs::create_dir_all(fixture.dir.path().join(blocked)).expect("a directory in the way");
    let args = fixture.args("train", "out", &["--save-every", "5"]);
    let done = Running::start(&refs(&args)).finish();
    assert_eq!(done.status.code(), Some(1), "{}", done.stderr);
    let report: serde_json::Value = serde_json::from_str(&done.stdout)
        .unwrap_or_else(|e| panic!("{e}: {}\n{}", done.stdout, done.stderr));
    let error = report["error"].as_str().expect("the error");
    assert!(error.contains("cannot save the checkpoint"), "{error}");
    assert!(error.contains("lora_adapters.safetensors"), "{error}");
    assert!(rows(&fixture.dir.path().join("out")).len() < 60);
}

/// SIGKILL while the writer thread is inside a write: the checkpoint before
/// stays whole and resumes. A named pipe stands where the writer puts its
/// temporary file, so the write stops after the pipe's buffer and stays there.
/// The pipe is made before the run starts, and the checkpoint before is the
/// one a shorter run ended with, so the test never races the run.
#[test]
#[ignore = "needs a GPU"]
fn a_kill_during_a_write_leaves_the_checkpoint_before() {
    let dir = TempDir::new("preempt-kill");
    let data = corpus(dir.path());
    let run = |out: &Path, steps: &str, resume: &[&str]| {
        let model = ["--layers", "1", "--hidden", "64", "--save-every", "1"];
        let extra = [&model[..], &["--max-steps", steps], resume].concat();
        pretrain_args(&data, out, &extra)
    };
    // Two runs of 30 steps make the same checkpoint. From its own, `whole` goes
    // on to step 60 with nothing in its way.
    let (whole, parts) = (dir.path().join("whole"), dir.path().join("parts"));
    for out in [&whole, &parts] {
        run_to_the_end(&refs(&run(out, "30", &[])));
    }
    assert_position_taken_up(&run_to_the_end(&refs(&run(&whole, "60", &["--resume"]))));

    let files = [
        "trained_weights.safetensors",
        "trained_weights.safetensors.state.safetensors",
        "trained_weights.safetensors.state.json",
    ]
    .map(|name| parts.join(name));
    let read = || {
        files
            .each_ref()
            .map(|file| std::fs::read(file).expect("a file of the checkpoint"))
    };
    let before = read();
    let size = before[1].len();
    assert!(
        size > 1 << 16,
        "a write of {size} bytes does not fill a pipe"
    );
    let pipe = parts.join("trained_weights.safetensors.state.safetensors.tmp");
    mkfifo(&pipe);

    let resumed = run(&parts, "60", &["--resume"]);
    let mut running = Running::start(&refs(&resumed));
    let held = HeldSave::at(&pipe, &mut running);
    running.child.kill().expect("SIGKILL");
    let done = running.finish();
    assert_eq!(done.status.signal(), Some(9), "{}", done.stderr);
    drop(held);

    assert!(read() == before, "the kill changed the checkpoint");
    let saved = TrainingCheckpoint::load(&files[2]).expect("the checkpoint before");
    assert_eq!(saved.training_state.step, 30);

    std::fs::remove_file(&pipe).expect("remove the pipe");
    // The log holds lines of the killed run past step 30; only the next run's
    // are compared.
    std::fs::remove_file(parts.join("metrics.jsonl")).expect("remove the log");
    assert_position_taken_up(&run_to_the_end(&refs(&resumed)));

    assert_eq!(rows(&whole).len(), 60);
    assert_eq!(rows(&parts), rows(&whole)[30..]);
    let file = "trained_weights.safetensors";
    assert_eq!(checkpoint(&parts, file), checkpoint(&whole, file));
}

/// SIGTERM while a save is in flight: a periodic one, then the one that an
/// earlier SIGTERM asked for. The run stays until the save is done, ends with
/// exit status 0 and a checkpoint of the step it reports, and a resume from it
/// ends like a run that was never stopped.
#[test]
#[ignore = "needs a GPU"]
fn a_signal_during_a_save_ends_with_a_checkpoint_that_resumes() {
    let dir = TempDir::new("preempt-in-flight");
    let data = corpus(dir.path());
    let run = |out: &Path, every: &str, resume: &[&str]| {
        let model = ["--layers", "1", "--hidden", "64", "--save-every", every];
        let extra = [&model[..], &["--max-steps", "200"], resume].concat();
        pretrain_args(&data, out, &extra)
    };
    let whole = dir.path().join("whole");
    run_to_the_end(&refs(&run(&whole, "1000", &[])));
    let file = "trained_weights.safetensors";

    for periodic in [true, false] {
        let parts = dir.path().join(format!("parts-{periodic}"));
        std::fs::create_dir(&parts).expect("create the run's folder");
        let pipe = parts.join(format!("{file}.state.safetensors.tmp"));
        mkfifo(&pipe);
        let every = if periodic { "2" } else { "1000" };
        let mut running = Running::start(&refs(&run(&parts, every, &[])));
        // A state file is larger than a pipe holds, so the save stays in
        // flight until it is released.
        let held = if periodic {
            let held = HeldSave::at(&pipe, &mut running);
            assert!(running.signal("TERM"));
            held
        } else {
            running.wait_for_step(2);
            assert!(running.signal("TERM"));
            let held = HeldSave::at(&pipe, &mut running);
            assert!(running.signal("TERM"));
            held
        };
        std::thread::sleep(Duration::from_secs(1));
        assert!(
            running.child.try_wait().expect("the child").is_none(),
            "the run ended with a save in flight, periodic: {periodic}"
        );
        held.release();
        let step = stopped(&running.finish(), &["TERM"])["step"]
            .as_u64()
            .expect("the step");

        let saved = TrainingCheckpoint::load(parts.join(format!("{file}.state.json")))
            .expect("the checkpoint of the signal");
        assert_eq!(saved.training_state.step as u64, step);
        let moments = parts.join(format!("{file}.state.safetensors"));
        let size = std::fs::metadata(moments).expect("the state file").len();
        assert!(
            size > 1 << 16,
            "a write of {size} bytes does not fill a pipe"
        );
        let resumed = run_to_the_end(&refs(&run(&parts, every, &["--resume"])));
        assert_position_taken_up(&resumed);
        assert_eq!(rows(&parts), rows(&whole));
        assert_eq!(checkpoint(&parts, file), checkpoint(&whole, file));
    }
}

/// The layout of 0.7.6, moments and `.state.json` without the position,
/// resumes with a warning that the data position is rebuilt by skipping.
#[test]
#[ignore = "needs a GPU"]
fn a_checkpoint_without_a_position_still_resumes() {
    let fixture = Fixture::new("preempt-old");
    let args = fixture.args("train", "out", &[]);
    let stopped = preempt(&refs(&args), 4, &["TERM"]);
    let step = stopped["step"].as_u64().expect("a step");
    let saved = stopped["saved"].as_str().expect("the file").to_string();

    let state = format!("{saved}.state.json");
    TrainingCheckpoint::load(&state)
        .expect("load")
        .save(&state)
        .expect("save in the old layout");
    let mut resumed = args.clone();
    resumed.extend(["--resume".to_string(), saved]);
    let done = run_to_the_end(&refs(&resumed));
    assert!(
        done.stderr.contains("has no position in the data"),
        "{}",
        done.stderr
    );
    assert!(
        done.stderr
            .contains(&format!("continuing at step {step}\n")),
        "{}",
        done.stderr
    );
    let summary: serde_json::Value = serde_json::from_str(&done.stdout).expect("summary");
    assert_eq!(summary["steps"], 60);
}

/// Another run's adapter and `.state.json` beside the state file of this one,
/// whose save did not replace them: the resume says so, exits 2 and changes
/// nothing.
#[test]
#[ignore = "needs a GPU"]
fn a_resume_beside_files_of_another_run_changes_nothing() {
    let fixture = Fixture::new("preempt-foreign");
    let saved_by = |out: &str, step: usize| {
        let stopped = preempt(&refs(&fixture.args("train", out, &[])), step, &["TERM"]);
        stopped["saved"].as_str().expect("the file").to_string()
    };
    let saved = saved_by("ours", 2);
    let other = saved_by("theirs", 4);
    let state = format!("{saved}.state.json");
    std::fs::copy(&other, &saved).expect("copy the adapter");
    std::fs::copy(format!("{other}.state.json"), &state).expect("copy the record");
    let files = || [&saved, &state].map(|path| std::fs::read(path).expect("a file"));
    let before = files();

    let mut resumed = fixture.args("train", "ours", &[]);
    resumed.extend(["--resume".to_string(), saved.clone()]);
    let done = Running::start(&refs(&resumed)).finish();
    assert_eq!(done.status.code(), Some(2), "{}", done.stderr);
    let report: serde_json::Value = serde_json::from_str(&done.stdout)
        .unwrap_or_else(|e| panic!("{e}: {}\n{}", done.stdout, done.stderr));
    let error = report["error"].as_str().expect("the error");
    let named = format!("does not match {saved} and {state}. Nothing was changed.");
    assert!(error.contains(&named), "{error}");
    assert!(error.contains(&format!("move {state} away")), "{error}");
    assert_eq!(files(), before);
}

/// The counts of the data do not tell it apart: a resume on the same tokens in
/// another order does not take up the position, and says so.
#[test]
#[ignore = "needs a GPU"]
fn a_resume_on_reordered_data_does_not_take_up_the_position() {
    let fixture = Fixture::new("preempt-reordered");
    let mut args = fixture.args("train", "out", &[]);
    let stopped = preempt(&refs(&args), 4, &["TERM"]);
    let saved = stopped["saved"].as_str().expect("the file").to_string();
    let data = fixture.dir.path().join("tokens.bin");
    let tokens = std::fs::read(&data).expect("tokens");
    let reordered = tokens
        .as_chunks::<4>()
        .0
        .iter()
        .rev()
        .copied()
        .collect::<Vec<_>>();
    let reordered = reordered.concat();
    assert_ne!(reordered, tokens);
    std::fs::write(&data, reordered).expect("write tokens");

    args.extend(["--resume".to_string(), saved]);
    let done = run_to_the_end(&refs(&args));
    assert!(
        done.stderr
            .contains("has no position in the data that this run can use"),
        "{}",
        done.stderr
    );
}

fn set_flag(args: &mut [String], flag: &str, value: &str) {
    let at = args
        .iter()
        .position(|a| a == flag)
        .expect("flag present in Fixture::args");
    args[at + 1] = value.to_string();
}

/// Real-process SIGKILL after a periodic save (steps logged past the last
/// checkpoint) followed by `--resume` without touching any files in `--out`.
#[test]
#[ignore = "needs a GPU"]
fn a_sigkill_after_a_periodic_save_resumes_cleanly_without_manual_cleanup() {
    let fixture = Fixture::new("sigkill-train-metrics");
    // Give plenty of headroom past the first periodic save (step 25) so the
    // background writer finishes renaming the checkpoint before a second save
    // or normal exit can race SIGKILL on loaded CI runners.
    let extra = ["--save-every", "25"];
    let whole_args = fixture.args("train", "whole", &extra);
    run_to_the_end(&refs(&whole_args));

    let (whole, parts) = (
        fixture.dir.path().join("whole"),
        fixture.dir.path().join("parts"),
    );
    let adapter = parts.join("lora_adapters.safetensors");
    let state_json = parts.join("lora_adapters.safetensors.state.json");

    let parts_args = fixture.args("train", "parts", &extra);
    let mut running = Running::start(&refs(&parts_args));
    // Wait until step 28 is logged (a metrics row is written after its log
    // line, so steps 26 and 27 are sure to be in `metrics.jsonl` past the
    // step 25 periodic checkpoint), then wait for the background
    // CheckpointWriter to finish renaming both the adapter and its final
    // `.state.json` before sending SIGKILL.
    running.wait_for_step(28);
    let deadline = Instant::now() + Duration::from_secs(60);
    while !(adapter.is_file() && state_json.is_file()) {
        if let Some(status) = running.child.try_wait().expect("poll child") {
            while running.line().is_some() {}
            panic!(
                "child exited ({status}) before periodic checkpoint appeared at {} and {}:\n{}",
                adapter.display(),
                state_json.display(),
                running.stderr
            );
        }
        if Instant::now() >= deadline {
            let _ = running.child.kill();
            let done = running.finish();
            panic!(
                "timed out after 60s waiting for periodic checkpoint {} and {}:\n{}",
                adapter.display(),
                state_json.display(),
                done.stderr
            );
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    running.child.kill().expect("SIGKILL");
    let killed = running.finish();
    assert_eq!(killed.status.signal(), Some(9), "{}", killed.stderr);

    // Resume directly as a user would after SIGKILL: delete nothing in `parts`.
    let mut resumed = parts_args.clone();
    resumed.extend(["--resume".to_string(), text(&adapter).to_string()]);
    let done = run_to_the_end(&refs(&resumed));
    assert_position_taken_up(&done);
    assert!(
        done.stderr.contains("continuing at step 25")
            || done.stderr.contains("continuing at step 50"),
        "expected resume to continue at step 25 or 50:\n{}",
        done.stderr
    );

    // Check 1: final checkpoint tensors and state match an uninterrupted run.
    let file = "lora_adapters.safetensors";
    assert_eq!(
        checkpoint(&parts, file),
        checkpoint(&whole, file),
        "checkpoint after SIGKILL + resume diverged from uninterrupted run"
    );

    // Check 2: metrics.jsonl matches an uninterrupted run (no duplicate steps
    // from steps logged between the last saved checkpoint and SIGKILL).
    let expected_rows = rows(&whole);
    let actual_rows = rows(&parts);
    assert_eq!(
        actual_rows,
        expected_rows,
        "metrics.jsonl after SIGKILL + resume has {} rows (expected {}): steps={:?}",
        actual_rows.len(),
        expected_rows.len(),
        actual_rows
            .iter()
            .map(|r| r["step"].as_u64())
            .collect::<Vec<_>>()
    );
}

/// SIGKILL right after `lora_adapters.safetensors.state.safetensors` is
/// renamed for the `--keep-best` step, before `lora_adapters.safetensors` and
/// `.state.json` are renamed, followed by resuming from
/// `lora_adapters.last.safetensors` when no later step beats it.
#[test]
#[ignore = "needs a GPU"]
fn a_sigkill_mid_keep_best_save_repairs_best_when_resuming_from_last() {
    let fixture = Fixture::new("sigkill-keep-best");
    // Construct a rising-loss eval file (different token stream from tokens.bin)
    // so step 2 is the unique best checkpoint and steps 4 and 6 do not overwrite it.
    let rising_path = fixture.dir.path().join("rising.bin");
    std::fs::write(&rising_path, 3u32.to_le_bytes().repeat(121)).expect("write rising.bin");
    let eval_data = text(&rising_path).to_string();

    let extra = [
        "--eval-data",
        eval_data.as_str(),
        "--eval-every",
        "2",
        "--keep-best",
        "--save-every",
        "1",
    ];
    let mut whole_args = fixture.args("train", "whole", &extra);
    set_flag(&mut whole_args, "--max-steps", "6");
    run_to_the_end(&refs(&whole_args));
    let whole = fixture.dir.path().join("whole");
    let whole_best =
        ferrotensor_trainer::checkpoint::read_kept_best(whole.join("lora_adapters.safetensors"))
            .expect("read whole best")
            .expect("whole kept best");
    assert_eq!(
        whole_best.step, 2,
        "expected step 2 to be the unique best step on rising.bin"
    );

    // Run `parts` with the exact same --max-steps 6 and stop via SIGTERM after
    // step 3 so step 2's best (`lora_adapters.safetensors`) and step 3's
    // periodic (`lora_adapters.last.safetensors`) both exist.
    let mut parts_args = fixture.args("train", "parts", &extra);
    set_flag(&mut parts_args, "--max-steps", "6");
    let stopped = preempt(&refs(&parts_args), 3, &["TERM"]);
    let saved_last = stopped["saved"].as_str().expect("saved").to_string();
    assert!(
        saved_last.ends_with("lora_adapters.last.safetensors"),
        "{saved_last}"
    );

    let parts = fixture.dir.path().join("parts");
    let best = parts.join("lora_adapters.safetensors");
    let best_state = parts.join("lora_adapters.safetensors.state.json");
    assert!(best.is_file(), "step 2 best adapter should exist");
    assert!(
        parts
            .join("lora_adapters.safetensors.state.safetensors")
            .is_file(),
        "step 2 best state file should exist"
    );

    // Simulate SIGKILL right after `lora_adapters.safetensors.state.safetensors`
    // was renamed into place for the first best step (step 2), before
    // `lora_adapters.safetensors` and `lora_adapters.safetensors.state.json`
    // were written.
    std::fs::remove_file(&best).expect("remove best adapter to simulate mid-save SIGKILL");
    std::fs::remove_file(&best_state).expect("remove best state json to simulate mid-save SIGKILL");

    // Resume from `lora_adapters.last.safetensors` to step 6.
    let mut resumed = parts_args.clone();
    resumed.extend(["--resume".to_string(), saved_last]);
    let done = run_to_the_end(&refs(&resumed));
    assert_position_taken_up(&done);

    // `lora_adapters.safetensors` should have been repaired from its intact
    // `.state.safetensors` file (matching `whole`).
    assert!(
        best.is_file(),
        "best checkpoint {} stayed missing after resuming from .last even though its .state.safetensors was intact",
        best.display()
    );
    assert_eq!(
        checkpoint(&parts, "lora_adapters.safetensors"),
        checkpoint(&whole, "lora_adapters.safetensors"),
        "best checkpoint after resuming from .last differed from uninterrupted run"
    );
}

/// SIGKILL before the first checkpoint is saved leaves partial/uncheckpointed
/// rows in `metrics.jsonl` and no checkpoint file yet. Restarting into the
/// same `--out` directory both without `--resume` and with `--resume` (and
/// under `--keep-best --resume lora_adapters.last.safetensors` both before any
/// save and when only `lora_adapters.safetensors` exists) must finish cleanly
/// with matching weights and every training step once and in order.
#[test]
#[ignore = "needs a GPU"]
fn a_sigkill_before_the_first_save_restarts_cleanly_with_and_without_resume() {
    let fixture = Fixture::new("sigkill-pre-save");
    let extra = ["--save-every", "4"];
    let mut whole_args = fixture.args("train", "whole", &extra);
    set_flag(&mut whole_args, "--max-steps", "6");
    run_to_the_end(&refs(&whole_args));
    let whole = fixture.dir.path().join("whole");
    let expected_rows = rows(&whole);

    // (a) Kill after step 2 (before any save), then restart WITHOUT --resume.
    // Give the killed run 100,000 steps before its first save so a fast GPU or
    // delayed parent wakeup cannot reach a checkpoint or exit before SIGKILL.
    let mut no_resume_args = fixture.args("train", "no-resume", &extra);
    set_flag(&mut no_resume_args, "--max-steps", "6");
    let mut no_resume_kill_args = no_resume_args.clone();
    set_flag(&mut no_resume_kill_args, "--save-every", "100000");
    set_flag(&mut no_resume_kill_args, "--max-steps", "100000");
    let mut running = Running::start(&refs(&no_resume_kill_args));
    running.wait_for_step(2);
    running.child.kill().expect("SIGKILL");
    let killed = running.finish();
    assert_eq!(killed.status.signal(), Some(9), "{}", killed.stderr);

    let no_resume_dir = fixture.dir.path().join("no-resume");
    assert!(
        !no_resume_dir.join("lora_adapters.safetensors").exists(),
        "no checkpoint should exist before the first save"
    );
    assert!(
        no_resume_dir.join("metrics.jsonl").is_file(),
        "metrics.jsonl should hold uncheckpointed steps before SIGKILL"
    );
    run_to_the_end(&refs(&no_resume_args));
    assert_eq!(
        checkpoint(&no_resume_dir, "lora_adapters.safetensors"),
        checkpoint(&whole, "lora_adapters.safetensors")
    );
    assert_eq!(
        rows(&no_resume_dir),
        expected_rows,
        "non-resume restart after pre-save SIGKILL must not duplicate steps in metrics.jsonl"
    );

    // (b) Kill after step 2 (before any save), then restart WITH --resume.
    let mut with_resume_args = fixture.args("train", "with-resume", &extra);
    set_flag(&mut with_resume_args, "--max-steps", "6");
    let mut with_resume_kill_args = with_resume_args.clone();
    set_flag(&mut with_resume_kill_args, "--save-every", "100000");
    set_flag(&mut with_resume_kill_args, "--max-steps", "100000");
    let mut running = Running::start(&refs(&with_resume_kill_args));
    running.wait_for_step(2);
    running.child.kill().expect("SIGKILL");
    let killed = running.finish();
    assert_eq!(killed.status.signal(), Some(9), "{}", killed.stderr);

    let with_resume_dir = fixture.dir.path().join("with-resume");
    let adapter = with_resume_dir.join("lora_adapters.safetensors");
    assert!(
        !adapter.exists(),
        "no checkpoint should exist before the first save"
    );
    let mut resumed = with_resume_args.clone();
    resumed.extend(["--resume".to_string(), text(&adapter).to_string()]);
    run_to_the_end(&refs(&resumed));
    assert_eq!(
        checkpoint(&with_resume_dir, "lora_adapters.safetensors"),
        checkpoint(&whole, "lora_adapters.safetensors")
    );
    assert_eq!(
        rows(&with_resume_dir),
        expected_rows,
        "--resume restart after pre-save SIGKILL must keep every step once and in order"
    );

    // (c) --keep-best with --resume lora_adapters.last.safetensors:
    //     (i) after a pre-save SIGKILL before any checkpoint exists, and
    //     (ii) after a 1-step run that wrote lora_adapters.safetensors without .last.
    let rising_path = fixture.dir.path().join("rising.bin");
    std::fs::write(&rising_path, 3u32.to_le_bytes().repeat(121)).expect("write rising.bin");
    let eval_data = text(&rising_path).to_string();
    let kb_extra = [
        "--eval-data",
        eval_data.as_str(),
        "--eval-every",
        "2",
        "--keep-best",
        "--save-every",
        "4",
    ];
    let mut whole_kb_args = fixture.args("train", "whole-kb", &kb_extra);
    set_flag(&mut whole_kb_args, "--max-steps", "6");
    run_to_the_end(&refs(&whole_kb_args));
    let whole_kb = fixture.dir.path().join("whole-kb");
    let whole_kb_rows = rows(&whole_kb);
    let whole_kb_best =
        ferrotensor_trainer::checkpoint::read_kept_best(whole_kb.join("lora_adapters.safetensors"))
            .expect("read whole_kb best")
            .expect("whole_kb kept best");

    // (c-i) Pre-save SIGKILL under --keep-best, then --resume .last.
    let mut kb_kill_args = fixture.args("train", "kb-pre-save", &kb_extra);
    set_flag(&mut kb_kill_args, "--max-steps", "6");
    let mut kb_kill_run_args = kb_kill_args.clone();
    set_flag(&mut kb_kill_run_args, "--save-every", "100000");
    set_flag(&mut kb_kill_run_args, "--eval-every", "100000");
    set_flag(&mut kb_kill_run_args, "--max-steps", "100000");
    let mut running = Running::start(&refs(&kb_kill_run_args));
    running.wait_for_step(1);
    running.child.kill().expect("SIGKILL");
    let killed = running.finish();
    assert_eq!(killed.status.signal(), Some(9), "{}", killed.stderr);

    let kb_kill_dir = fixture.dir.path().join("kb-pre-save");
    let kb_last = kb_kill_dir.join("lora_adapters.last.safetensors");
    assert!(
        !kb_kill_dir.join("lora_adapters.safetensors").exists(),
        "no checkpoint before the first save"
    );
    let mut kb_resumed = kb_kill_args.clone();
    kb_resumed.extend(["--resume".to_string(), text(&kb_last).to_string()]);
    run_to_the_end(&refs(&kb_resumed));
    assert_eq!(
        ferrotensor_trainer::checkpoint::read_kept_best(
            kb_kill_dir.join("lora_adapters.safetensors")
        )
        .expect("read kb_kill best"),
        Some(whole_kb_best)
    );
    assert_eq!(
        checkpoint(&kb_kill_dir, "lora_adapters.safetensors"),
        checkpoint(&whole_kb, "lora_adapters.safetensors")
    );
    assert_eq!(rows(&kb_kill_dir), whole_kb_rows);

    // (c-ii) 1-step --keep-best run writes lora_adapters.safetensors without .last;
    //        restarting to step 6 with --resume lora_adapters.last.safetensors continues cleanly.
    let mut kb_seed_args = fixture.args("train", "kb-seed1", &kb_extra);
    set_flag(&mut kb_seed_args, "--max-steps", "1");
    run_to_the_end(&refs(&kb_seed_args));
    let kb_seed_dir = fixture.dir.path().join("kb-seed1");
    let kb_seed_last = kb_seed_dir.join("lora_adapters.last.safetensors");
    assert!(
        kb_seed_dir.join("lora_adapters.safetensors").is_file(),
        "1-step --keep-best run writes lora_adapters.safetensors"
    );
    assert!(
        !kb_seed_last.exists(),
        "1-step --keep-best run does not write .last.safetensors"
    );
    let mut kb_seed_resume = fixture.args("train", "kb-seed1", &kb_extra);
    set_flag(&mut kb_seed_resume, "--max-steps", "6");
    kb_seed_resume.extend(["--resume".to_string(), text(&kb_seed_last).to_string()]);
    run_to_the_end(&refs(&kb_seed_resume));
    let seed_steps: Vec<u64> = rows(&kb_seed_dir)
        .iter()
        .map(|r| r["step"].as_u64().expect("step"))
        .collect();
    assert_eq!(seed_steps, (1..=6).collect::<Vec<u64>>());
}

/// Twenty-two consecutive real SIGKILL interruptions across pre-first-save
/// (restarting both without `--resume` and with `--resume`) and post-save
/// `--keep-best` steps must recover the exact reference best checkpoint and
/// leave every training step once and in strictly increasing order in
/// `metrics.jsonl`.
#[test]
#[ignore = "needs a GPU"]
fn twenty_two_hard_kills_leave_the_best_step_and_ordered_metrics() {
    let fixture = Fixture::new("sigkill-22x-ordered");
    let rising_path = fixture.dir.path().join("rising.bin");
    std::fs::write(&rising_path, 3u32.to_le_bytes().repeat(121)).expect("write rising.bin");
    let eval_data = text(&rising_path).to_string();

    let extra_every1 = [
        "--eval-data",
        eval_data.as_str(),
        "--eval-every",
        "2",
        "--keep-best",
        "--save-every",
        "1",
    ];
    let extra_every4 = [
        "--eval-data",
        eval_data.as_str(),
        "--eval-every",
        "2",
        "--keep-best",
        "--save-every",
        "4",
    ];
    // The 22 killed runs share these steps, and one with no steps left ends
    // before its kill. 40 steps were not always enough on Metal.
    let max_steps = 120usize;
    let max_steps_s = max_steps.to_string();

    let mut whole_args = fixture.args("train", "whole", &extra_every1);
    set_flag(&mut whole_args, "--max-steps", &max_steps_s);
    run_to_the_end(&refs(&whole_args));
    let whole = fixture.dir.path().join("whole");
    let whole_best =
        ferrotensor_trainer::checkpoint::read_kept_best(whole.join("lora_adapters.safetensors"))
            .expect("read whole best")
            .expect("whole kept best");
    let expected_rows = rows(&whole);
    assert_eq!(expected_rows.len(), max_steps);

    let parts = fixture.dir.path().join("parts");
    let last_ckpt = parts.join("lora_adapters.last.safetensors");
    for k in 0..22usize {
        // Kills 0..=2 happen before any checkpoint exists (--save-every 4):
        // k=0 initial run, k=1 restart without --resume, k=2 restart with --resume .last.
        // Kills 3..22 run with --save-every 1 and --resume .last across step, eval, and best moments.
        let mut cmd = if k < 3 {
            fixture.args("train", "parts", &extra_every4)
        } else {
            fixture.args("train", "parts", &extra_every1)
        };
        set_flag(&mut cmd, "--max-steps", &max_steps_s);
        if k >= 2 {
            cmd.extend(["--resume".to_string(), text(&last_ckpt).to_string()]);
        }

        let mut running = Running::start(&refs(&cmd));
        let mut steps_seen = 0usize;
        let delay = Duration::from_millis(((k * 17) % 35) as u64);
        while let Some(line) = running.line() {
            if logged_step(&line).is_some() {
                steps_seen += 1;
                if k < 3 || k % 3 == 0 || steps_seen >= 2 {
                    if k >= 3 {
                        std::thread::sleep(delay);
                    }
                    break;
                }
            } else if k >= 3
                && (k % 3 == 1 && line.contains("eval @") || k % 3 == 2 && line.contains("best:"))
            {
                std::thread::sleep(delay);
                break;
            }
        }
        let _ = running.child.kill();
        let done = running.finish();
        assert_eq!(
            done.status.signal(),
            Some(9),
            "run {k} ended before its kill ({}), {steps_seen} steps seen, {} of {max_steps} rows written: {}",
            done.status,
            rows(&parts).len(),
            done.stderr
        );
    }

    let mut finish_args = fixture.args("train", "parts", &extra_every1);
    set_flag(&mut finish_args, "--max-steps", &max_steps_s);
    finish_args.extend(["--resume".to_string(), text(&last_ckpt).to_string()]);
    run_to_the_end(&refs(&finish_args));

    assert_eq!(
        ferrotensor_trainer::checkpoint::read_kept_best(parts.join("lora_adapters.safetensors"))
            .expect("read parts best"),
        Some(whole_best),
        "kept best metadata diverged after 22 SIGKILL interruptions"
    );
    assert_eq!(
        checkpoint(&parts, "lora_adapters.safetensors"),
        checkpoint(&whole, "lora_adapters.safetensors"),
        "best checkpoint tensors diverged after 22 SIGKILL interruptions"
    );

    let actual_rows = rows(&parts);
    let actual_steps: Vec<u64> = actual_rows
        .iter()
        .map(|r| r["step"].as_u64().expect("step"))
        .collect();
    let expected_steps: Vec<u64> = (1..=(max_steps as u64)).collect();
    assert_eq!(
        actual_steps, expected_steps,
        "metrics.jsonl must list every step 1..={max_steps} once and in order"
    );
    assert_eq!(actual_rows, expected_rows);
}

#[test]
#[ignore = "needs a GPU"]
fn resume_without_state_file_preserves_metrics_history_and_trims_partial_tail() {
    let fixture = Fixture::new("resume-no-state-metrics");
    let mut run1 = fixture.args("train", "run", &["--save-every", "3"]);
    set_flag(&mut run1, "--max-steps", "3");
    run_to_the_end(&refs(&run1));

    let out = fixture.dir.path().join("run");
    let adapter = out.join("lora_adapters.safetensors");
    assert!(adapter.is_file());
    for sidecar in [
        out.join("lora_adapters.safetensors.state.json"),
        out.join("lora_adapters.safetensors.state.safetensors"),
    ] {
        let _ = std::fs::remove_file(sidecar);
    }

    let metrics_path = out.join("metrics.jsonl");
    {
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&metrics_path)
            .expect("open metrics.jsonl");
        f.write_all(b"{\"step\":99,\"partial")
            .expect("write partial tail");
    }

    let mut run2 = fixture.args("train", "run", &["--save-every", "2"]);
    set_flag(&mut run2, "--max-steps", "2");
    run2.extend(["--resume".to_string(), text(&adapter).to_string()]);
    run_to_the_end(&refs(&run2));

    let steps: Vec<u64> = rows(&out)
        .iter()
        .map(|r| r["step"].as_u64().expect("step"))
        .collect();
    assert_eq!(
        steps,
        vec![1, 2, 3, 1, 2],
        "weights-only resume without .state.json must preserve earlier metrics rows and trim only the partial tail"
    );
}
