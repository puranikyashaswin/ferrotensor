use super::*;

fn text(micro: Micro) -> Batch {
    match micro {
        Micro::Text(batch) => *batch,
        Micro::Pairs(_) => panic!("not a text batch"),
    }
}

/// A dataset of sequences with `lens` tokens, supervised on all but the
/// first one.
fn dataset(lens: &[usize]) -> TextDataset {
    let mut data = TextDataset::new();
    for (s, &len) in (0u32..).zip(lens) {
        let ids: Vec<u32> = (0..len as u32).map(|i| 100 * s + i + 1).collect();
        data.add_sample(ids.clone(), ids);
    }
    data
}

fn batches(lens: &[usize], batch: usize) -> impl Iterator<Item = Micro> {
    DataLoader::new_with_pad_token(dataset(lens), batch, false, 9).map(|b| Micro::Text(Box::new(b)))
}

#[test]
fn gathered_batches_equal_one_loader_batch_of_their_sequences() {
    let lens = [3, 7, 2, 5, 9, 4, 6];
    for (batch, per_pass) in [(1, 4), (1, 2), (2, 2), (1, 7), (2, 4)] {
        let mut rest = batches(&lens, batch);
        let mut reference = batches(&lens, batch * per_pass);
        let mut passes = 0;
        while let Some(first) = rest.next() {
            let got = text(gather(first, &mut rest, per_pass, usize::MAX, 9).expect("same kind"));
            let want = text(reference.next().expect("as many passes"));
            assert_eq!(got.input_ids, want.input_ids, "{batch} {per_pass}");
            assert_eq!(got.target_ids, want.target_ids);
            assert_eq!(got.padded_input_ids, want.padded_input_ids);
            assert_eq!(got.padded_target_ids, want.padded_target_ids);
            assert_eq!(got.attention_mask, want.attention_mask);
            assert_eq!(got.loss_masks, want.loss_masks);
            assert_eq!(got.batch_size, want.batch_size);
            assert_eq!(got.max_seq_len, want.max_seq_len);
            passes += 1;
        }
        assert!(reference.next().is_none(), "{batch} {per_pass}");
        // The last, shorter pass is there: nothing is dropped.
        assert_eq!(passes, lens.len().div_ceil(batch * per_pass));
    }
}

#[test]
fn a_pass_stops_at_the_sequences_left_before_the_step() {
    let mut rest = batches(&[3; 8], 1);
    let first = rest.next().expect("batches");
    let pass = text(gather(first, &mut rest, 4, 3, 9).expect("same kind"));
    assert_eq!(pass.batch_size, 3);
    assert_eq!(rest.count(), 5, "the rest stays for the next step");
}

#[test]
fn text_and_pairs_do_not_join() {
    let first = batches(&[3], 1).next().expect("one");
    let mut rest = std::iter::once(Micro::Pairs(Vec::new()));
    assert!(gather(first, &mut rest, 2, 8, 0).is_err());
}

#[test]
fn per_pass_is_auto_or_a_count() {
    assert_eq!(parse_per_pass("auto"), Ok(PerPass::Auto));
    assert_eq!(parse_per_pass("AUTO"), Ok(PerPass::Auto));
    assert_eq!(parse_per_pass("1"), Ok(PerPass::Fixed(1)));
    assert_eq!(parse_per_pass("8"), Ok(PerPass::Fixed(8)));
    assert!(parse_per_pass("0").is_err());
    assert!(parse_per_pass("-2").is_err());
    assert!(parse_per_pass("two").is_err());
}

#[test]
fn a_single_sequence_runs_padded_and_a_batch_runs_its_real_rows() {
    let shape = |rows, real, longest| Shape {
        rows,
        real,
        longest,
    };
    assert_eq!(Pass::of(shape(1, 49, 49), true, 0), pass(1, 64, 64));
    assert_eq!(Pass::of(shape(2, 80, 49), true, 0), pass(2, 80, 128));
    assert_eq!(Pass::of(shape(3, 120, 49), true, 0), pass(3, 120, 147));
    assert_eq!(Pass::of(shape(3, 147, 49), true, 0), pass(3, 147, 147));
    assert_eq!(Pass::of(shape(3, 120, 49), false, 0), pass(3, 147, 147));
    assert_eq!(Pass::of(shape(3, 120, 49), true, 32), pass(3, 120, 192));
    assert_eq!(Pass::of(Shape::default(), true, 0), Pass::default());
}

fn pass(rows: usize, active: usize, padded: usize) -> Pass {
    Pass {
        rows,
        active,
        padded,
    }
}

#[test]
fn the_walk_finds_the_largest_pass_the_order_forms() {
    let lens = [10, 100, 10, 10, 60, 60];
    let order = |_: u64| -> Vec<usize> { (0..lens.len()).collect() };
    let row = |i: usize| Shape::row(lens[i]);
    let all = walk_passes(3, 1, 6, order, row, true, 1).expect("short walk");
    assert_eq!(
        all,
        [pass(1, 100, 100), pass(2, 120, 200), pass(3, 130, 300)]
    );
    // Sequences after the last step do not count.
    let two = walk_passes(3, 1, 2, order, row, true, 1).expect("short walk");
    assert_eq!(
        two,
        [pass(1, 100, 100), pass(2, 110, 200), pass(2, 110, 200)]
    );
    // A loader batch of two is one step of the walk.
    let pairs = walk_passes(2, 2, 6, order, row, true, 1).expect("short walk");
    assert_eq!(pairs, [pass(2, 120, 200), pass(4, 140, 400)]);
}

#[test]
fn a_pass_never_crosses_an_epoch() {
    let lens = [10, 10, 90];
    let order = |epoch: u64| {
        if epoch == 0 {
            vec![0, 1, 2]
        } else {
            vec![2, 0, 1]
        }
    };
    let row = |i: usize| Shape::row(lens[i]);
    let passes = walk_passes(2, 1, 6, order, row, true, 1).expect("short walk");
    assert_eq!(passes, [pass(1, 90, 90), pass(2, 100, 180)]);
}

#[test]
fn a_walk_over_samples_that_never_train_ends() {
    let order = |_: u64| vec![0, 1];
    let passes = walk_passes(2, 1, 4, order, |_| Shape::default(), true, 0);
    assert_eq!(passes, Some(vec![Pass::default(); 2]));
}

#[test]
fn without_the_order_the_longest_sequences_bound_the_pass() {
    let passes = longest_passes(3, 1, vec![5, 100, 7], true, 1);
    assert_eq!(
        passes,
        [pass(1, 100, 100), pass(2, 107, 200), pass(3, 112, 300)]
    );
}

#[test]
fn rows_leave_out_what_the_trainer_skips() {
    let mut data = dataset(&[1, 4]);
    data.add_example(ferrotensor_trainer::TrainingExample {
        input_ids: vec![1, 2, 3],
        target_ids: vec![2, 3, 4],
        loss_mask: vec![0, 0, 0],
    });
    assert_eq!(text_row(&data, 0), Shape::default(), "one token");
    assert_eq!(text_row(&data, 1), Shape::row(4));
    assert_eq!(text_row(&data, 2), Shape::default(), "nothing supervised");
    let pair = PreferencePair::from_tokens(&[1, 2], &[3, 4, 5], &[6], 16).expect("fits");
    let shape = pair_row(&pair);
    assert_eq!(shape.rows, 2);
    assert_eq!(
        shape.real,
        pair.chosen.input_ids.len() + pair.rejected.input_ids.len()
    );
}

#[test]
fn candidates_are_the_fewest_batches_for_each_count_of_passes() {
    assert_eq!(candidates(8, 8), [8, 4, 3, 2]);
    assert_eq!(candidates(8, 4), [4, 3, 2]);
    assert_eq!(candidates(7, 7), [7, 4, 3, 2]);
    assert_eq!(candidates(6, 4), [3, 2]);
    assert_eq!(candidates(2, 2), [2]);
    assert!(candidates(1, 1).is_empty());
}

/// A failure a test asks for in the next guarded pass of its thread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Fault {
    /// What wgpu panics with when an allocation fails.
    OutOfMemory,
    /// The device is gone and wgpu has told its callback, as when a driver
    /// drops it: the work of the pass and its readbacks fail.
    DeviceLost,
    /// A panic that has nothing to do with memory.
    Unrelated,
}

thread_local! {
    pub(super) static FAULT: std::cell::Cell<Option<Fault>> =
        const { std::cell::Cell::new(None) };
}

pub(super) fn inject_fault(ctx: &WgpuContext) {
    match FAULT.take() {
        Some(Fault::OutOfMemory) => panic!("wgpu error: Out of Memory"),
        Some(Fault::DeviceLost) => {
            ctx.device.destroy();
            let _ = ctx.device.poll(ferrotensor_backend::wgpu::PollType::Poll);
        }
        Some(Fault::Unrelated) => panic!("index out of bounds"),
        None => {}
    }
}

/// The processes of a `--world-size` run write one metrics.jsonl, so one that
/// starts again must not cut off what the others wrote in the meantime.
#[test]
fn starting_again_keeps_the_rows_of_other_processes() {
    let name = format!("ferrotensor-pack-rows-{}.jsonl", std::process::id());
    let metrics = std::env::temp_dir().join(name);
    for (processes, kept) in [(1, "old\n"), (2, "old\nnew\n")] {
        std::fs::write(&metrics, "old\nnew\n").expect("write the rows");
        cut_rows_of_failed_run(&metrics, 4, processes).expect("cut the rows");
        let rows = std::fs::read_to_string(&metrics).expect("read the rows");
        assert_eq!(rows, kept, "{processes} processes");
    }
    std::fs::remove_file(&metrics).expect("remove the rows");
}

/// The `train` arguments the command line `train` followed by `rest` gives.
fn train_args(rest: &[&str]) -> TrainArgs {
    use clap::Parser;
    let line = ["ferrotensor", "train"].iter().chain(rest).copied();
    match crate::Cli::try_parse_from(line) {
        Ok(crate::Cli {
            command: crate::Command::Train(args),
        }) => *args,
        other => panic!("not a train command: {other:?}"),
    }
}

/// A hand-set number of batches whose pass binds too large a buffer, or takes
/// too many dispatch groups, is taken down to the largest that fits.
#[test]
fn a_hand_set_number_is_bound_and_dispatch_checked() {
    let args = train_args(&["--model", "m", "--data", "d", "--grad-accum", "8"]);
    let config = smollm2_1_7b();
    let worst = l4_passes();
    let mut estimator = smollm2_estimator(&args, &config);
    assert_eq!(estimator.at_most(&worst, 8), (8, None));
    estimator.binding_limit = estimator.largest_binding(worst[7], None) - 1;
    let (k, why) = estimator.at_most(&worst, 8);
    assert_eq!(k, 4, "{why:?}");
    assert!(why.is_some_and(|why| why.contains("binds at most")));
    assert!(estimator.need(&worst, 8, false).is_err());
    // 8 sequences of 32 heads take 256 dispatch groups.
    estimator.binding_limit = u64::MAX;
    estimator.group_limit = 255;
    let (k, why) = estimator.at_most(&worst, 8);
    assert_eq!(k, 4, "{why:?}");
    assert!(why.is_some_and(|why| why.contains("workgroups")));
    // One batch per pass is what a run does anyway.
    estimator.binding_limit = 0;
    assert_eq!(estimator.at_most(&worst, 1), (1, None));
}

fn smollm2_1_7b() -> Lfm2Config {
    serde_json::from_value(serde_json::json!({
        "hidden_size": 2048, "intermediate_size": 8192, "num_attention_heads": 32,
        "num_key_value_heads": 32, "num_hidden_layers": 24, "vocab_size": 49152,
        "max_position_embeddings": 8192,
    }))
    .expect("config")
}

/// The estimator of a LoRA run of SmolLM2-1.7B on an L4.
fn smollm2_estimator<'a>(args: &'a TrainArgs, config: &'a Lfm2Config) -> Estimator<'a> {
    Estimator {
        args,
        config,
        size: LlamaSize {
            layers: 24,
            hidden: 2048,
            heads: 32,
            mlp_hidden: 8192,
            context: 8192,
            vocab: 49_152,
        },
        tied: false,
        lora: true,
        precision: plan::Precision::F16,
        adapter_mib: 48,
        extra_values: 0,
        margin: 0.15,
        binding_limit: u64::MAX,
        group_limit: 65_535,
        head_rows: None,
    }
}

/// The largest passes of 1 to 8 batches of that run.
fn l4_passes() -> [Pass; 8] {
    let one = pass(1, 224, 224);
    let two = pass(2, 319, 448);
    let four = pass(4, 542, 812);
    let eight = pass(8, 878, 1624);
    [one, two, four, four, eight, eight, eight, eight]
}

/// `need()` against figures worked by hand from the pass shapes of the
/// SmolLM2-1.7B LoRA run on an L4 (`--seq-len 256 --batch-size 1
/// --grad-accum 8 --no-length-buckets`), whose nvidia-smi peaks at 1, 2, 4
/// and 8 batches per pass lay between the last two columns.
#[test]
fn need_is_above_the_peaks_a_card_measured_and_not_far_above() {
    let args = train_args(&["--model", "m", "--data", "d", "--grad-accum", "8"]);
    let config = smollm2_1_7b();
    let estimator = smollm2_estimator(&args, &config);
    let worst = l4_passes();
    for (k, peak, budget, lowest, highest) in [
        (1, 7461, 8778, 5688, 6017),
        (2, 8584, 10_099, 6229, 6529),
        (4, 10_571, 12_437, 7464, 7540),
        (8, 12_517, 14_726, 10_024, 10_418),
    ] {
        let need = estimator.need(&worst, k, false).expect("a need");
        assert_eq!(need, Need { peak, budget }, "{k} per pass");
        // At least 1.2 times the highest peak measured, at most 1.45 times
        // the lowest.
        assert!(
            need.peak * 10 >= highest * 12 && need.peak * 20 <= lowest * 29,
            "{k} per pass: {need:?}"
        );
    }
}

/// The `train` arguments of the run [`l4_passes`] is of, with `rest`.
fn l4_args(rest: &[&str]) -> TrainArgs {
    let mut line = vec!["--model", "m", "--data", "d", "--grad-accum", "8"];
    line.extend(rest);
    train_args(&line)
}

/// Unless the memory hint asks for speed, the passes taken stay within
/// [`PEAK_BOUND`] of one batch per pass, with block checkpointing where the
/// activations of a pass need it.
#[test]
fn the_memory_hint_holds_the_peak_near_that_of_one_batch_per_pass() {
    let (args, config) = (l4_args(&[]), smollm2_1_7b());
    let mut estimator = smollm2_estimator(&args, &config);
    estimator.head_rows = Some(224);
    let worst = l4_passes();
    let free = Ok((22_000, "free"));
    let one = estimator.need(&worst, 1, false).expect("a need").peak;
    let (taken, why) = estimator.auto(&worst, 8, free.clone(), true);
    assert_eq!(taken, Some((8, true)), "{why}");
    let need = estimator.need(&worst, 8, true).expect("a need");
    assert!(need.peak * 10 <= one * 11, "{need:?} against {one}");
    // For speed, the most batches that fit are taken as they are.
    let (taken, why) = estimator.auto(&worst, 8, free, false);
    assert_eq!(taken, Some((8, false)), "{why}");
    let plain = estimator.need(&worst, 8, false).expect("a need");
    assert!(plain.peak * 10 > one * 11, "{plain:?} against {one}");
}

/// Block checkpointing costs a replay of every block, so it is added only to
/// passes of many small batches; larger batches stay within the bound with
/// fewer of them.
#[test]
fn checkpointing_is_added_only_to_passes_of_many_small_batches() {
    let (args, config) = (l4_args(&[]), smollm2_1_7b());
    let estimator = smollm2_estimator(&args, &config);
    let worst = l4_passes();
    assert!(!estimator.may_checkpoint(&worst, 3));
    assert!(estimator.may_checkpoint(&worst, 4));
    let batches = |tokens: usize| [1, 2, 4, 4, 8, 8, 8, 8].map(|k| pass(k, k * tokens, k * tokens));
    assert!(estimator.may_checkpoint(&batches(512), 8));
    assert!(!estimator.may_checkpoint(&batches(513), 8));
    let (taken, why) = estimator.auto(&batches(1000), 8, Ok((1 << 40, "free")), true);
    assert_eq!(taken, None);
    assert!(
        why.contains("over 1.1 times") && why.contains("FERROTENSOR_MEMORY_HINT=performance"),
        "{why}"
    );
    // Asked for, it is on already and nothing is added.
    let asked = l4_args(&["--checkpoint-blocks"]);
    let estimator = smollm2_estimator(&asked, &config);
    assert!(!estimator.may_checkpoint(&worst, 8));
    let (taken, why) = estimator.auto(&worst, 8, Ok((22_000, "free")), true);
    assert_eq!(taken, Some((8, true)), "{why}");
}

/// A resumed run takes the recorded count, with block checkpointing where
/// `auto` would add it.
#[test]
fn a_resumed_count_takes_checkpointing_where_auto_would() {
    let (args, config) = (l4_args(&[]), smollm2_1_7b());
    let estimator = smollm2_estimator(&args, &config);
    let worst = l4_passes();
    let free = || Ok((22_000, "free"));
    assert!(estimator.needs_checkpoint(&worst, 8, free()));
    assert!(estimator.needs_checkpoint(&worst, 4, free()));
    assert!(!estimator.needs_checkpoint(&worst, 2, free()));
    // Batches that add little stay within the bound without it, unless the
    // free memory does not hold them.
    let small = [1, 2, 4, 4, 8, 8, 8, 8].map(|k| pass(k, k * 8, k * 8));
    assert!(!estimator.needs_checkpoint(&small, 8, free()));
    let tight = estimator.need(&small, 8, false).expect("a need").budget - 1;
    assert!(estimator.needs_checkpoint(&small, 8, Ok((tight, "free"))));
}

/// A head in chunks holds the logits of one chunk and not of the pass; one
/// batch per pass is as it was.
#[test]
fn a_chunked_head_lowers_what_a_merged_pass_needs() {
    let (args, config) = (l4_args(&[]), smollm2_1_7b());
    let mut estimator = smollm2_estimator(&args, &config);
    let worst = l4_passes();
    let need = |e: &Estimator<'_>, k| e.need(&worst, k, false).expect("a need").peak;
    let (one, eight) = (need(&estimator, 1), need(&estimator, 8));
    let binding = estimator.largest_binding(worst[7], None);
    estimator.head_rows = Some(224);
    assert_eq!(need(&estimator, 1), one);
    // Logits and their gradient of 878 - 224 rows, counted at
    // [`INCREMENT_FACTOR`].
    let rows = (878 - 224) * 49_152 * 8 / MIB;
    let saved = eight - need(&estimator, 8);
    assert!(
        saved * 10 >= rows * 7 - 10 && saved <= rows,
        "{saved} of {rows} MiB"
    );
    assert!(estimator.largest_binding(worst[7], Some(224)) < binding);
}

#[test]
fn only_the_performance_hint_leaves_the_peak_unbounded() {
    assert!(bounded(None));
    assert!(bounded(Some("")));
    assert!(bounded(Some("memory-usage")));
    assert!(bounded(Some("64-256")));
    assert!(!bounded(Some("performance")));
    assert!(!bounded(Some(" performance ")));
}

/// Need grows with the batches per pass; 2 fit under 6000 MiB, 4 under
/// 9000.
fn made_up(k: usize) -> std::result::Result<Need, String> {
    let budget = 4000 + 1000 * k as u64;
    Ok(Need {
        peak: budget - 500,
        budget,
    })
}

/// [`pick`] over `counts` with neither checkpointing nor a bound on the peak:
/// the count taken, 1 without one.
fn pick_count(
    counts: &[usize],
    allowed: std::result::Result<(u64, &str), String>,
    need: impl Fn(usize) -> std::result::Result<Need, String>,
) -> (usize, String) {
    let options: Vec<(usize, bool)> = counts.iter().map(|&k| (k, false)).collect();
    let (taken, why) = pick(&options, allowed, None, |k, _| need(k));
    (taken.map_or(1, |(k, _)| k), why)
}

#[test]
fn the_largest_count_that_fits_is_taken() {
    let (k, why) = pick_count(&[8, 4, 3, 2], Ok((9000, "free")), made_up);
    assert_eq!(k, 4, "{why}");
    assert!(
        why.contains("7500 MiB") && why.contains("9000 MiB free"),
        "{why}"
    );
    assert_eq!(
        pick_count(&[8, 4, 3, 2], Ok((12_000, "free")), made_up).0,
        8
    );
    assert_eq!(pick_count(&[8, 4, 3, 2], Ok((7999, "free")), made_up).0, 3);
}

#[test]
fn when_nothing_fits_the_pass_stays_one_batch() {
    let (k, why) = pick_count(&[8, 4, 3, 2], Ok((5000, "free")), made_up);
    assert_eq!(k, 1);
    assert_eq!(
        why,
        "2 per pass would need 6000 MiB with the margin, 5000 MiB free"
    );
    let unbound = |_| Err("too large a buffer".to_string());
    assert_eq!(
        pick_count(&[2], Ok((1 << 40, "free")), unbound),
        (1, "too large a buffer".to_string())
    );
}

#[test]
fn without_a_reading_of_free_memory_the_pass_stays_one_batch() {
    let (k, why) = pick_count(&[8, 2], Err("no driver".into()), made_up);
    assert_eq!(k, 1);
    assert!(
        why.contains("no driver") && why.contains("--batches-per-pass"),
        "{why}"
    );
}

fn memory(user: Option<u64>, device: Option<u64>, free: Option<u64>) -> Memory {
    Memory {
        user,
        device,
        free: free.ok_or_else(|| "no reading".to_string()),
        held: 1000,
    }
}

#[test]
fn a_budget_given_bounds_the_free_memory_and_the_reverse() {
    let allowed = |m: Memory| m.allowed().expect("a figure").0;
    // A budget below what is there holds; above it, what is there does.
    assert_eq!(
        allowed(memory(Some(8000), Some(23_000), Some(20_000))),
        8000
    );
    assert_eq!(allowed(memory(Some(30_000), None, Some(20_000))), 21_000);
    assert_eq!(allowed(memory(Some(8000), None, None)), 8000);
    // Without one: free plus held, and never more than the device's.
    assert_eq!(allowed(memory(None, Some(23_000), Some(20_000))), 21_000);
    assert_eq!(allowed(memory(None, Some(16_000), Some(20_000))), 16_000);
    assert_eq!(allowed(memory(None, None, Some(20_000))), 21_000);
    assert_eq!(
        memory(None, Some(16_000), None).allowed(),
        Err("no reading".into())
    );
    // A budget set lowers what is picked.
    let pick_with = |m: Memory| pick_count(&[8, 4, 2], m.allowed(), made_up).0;
    assert_eq!(pick_with(memory(None, None, Some(20_000))), 8);
    assert_eq!(pick_with(memory(Some(9000), None, Some(20_000))), 4);
    assert_eq!(pick_with(memory(Some(4000), None, Some(20_000))), 1);
}

/// An integrated GPU's small share beside a card: the card at the adapter's bus
/// id is read, and never another one in its place.
#[test]
fn the_driver_reading_is_of_the_card_the_run_uses() {
    let cards = std::env::temp_dir().join(format!("ft-pack-drm-{}", std::process::id()));
    for (card, slot, total, used) in [
        ("card0", "0000:0b:00.0", 512, 100),
        ("card1", "0000:03:00.0", 16384, 384),
    ] {
        let device = cards.join(card).join("device");
        std::fs::create_dir_all(&device).expect("a card directory");
        for (name, text) in [
            ("uevent", format!("DRIVER=amdgpu\nPCI_SLOT_NAME={slot}\n")),
            ("mem_info_vram_total", format!("{}\n", total * MIB)),
            ("mem_info_vram_used", format!("{}\n", used * MIB)),
        ] {
            std::fs::write(device.join(name), text).expect("a sysfs file");
        }
    }
    let read = |bus_id| driver_free_mib(&cards, bus_id);
    assert_eq!(read("0000:03:00.0"), Ok(16000));
    assert_eq!(read("0000:0B:00.0"), Ok(412));
    // A card of the run that the driver does not list, or has no address.
    assert!(read("0000:07:00.0").is_err());
    assert!(read("").is_err());
    // A card at its address that does not report its memory, as an Intel card
    // does not, beside one that does.
    let silent = cards.join("card2").join("device");
    std::fs::create_dir_all(&silent).expect("a card directory");
    std::fs::write(silent.join("uevent"), "PCI_SLOT_NAME=0000:07:00.0\n").expect("a sysfs file");
    assert_eq!(
        read("0000:07:00.0"),
        Err("this GPU's driver does not report its free memory".into())
    );
    std::fs::remove_dir_all(&cards).expect("remove the cards");
    assert!(driver_free_mib(&cards, "0000:03:00.0").is_err());
}

#[test]
fn free_memory_is_read_from_meminfo_and_vm_stat() {
    let meminfo = "MemTotal:       16384000 kB\nMemFree:  100 kB\nMemAvailable:    2048000 kB\n";
    assert_eq!(parse_meminfo_available_mib(meminfo), Ok(2000));
    assert!(parse_meminfo_available_mib("MemTotal: 1 kB\n").is_err());
    let vm_stat = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
                   Pages free:                               6400.\n\
                   Pages active:                           999999.\n\
                   Pages inactive:                          12800.\n\
                   Pages speculative:                        6400.\n";
    assert_eq!(parse_vm_stat_free_mib(vm_stat), Ok(400));
    assert!(parse_vm_stat_free_mib("Pages free: 1.\n").is_err());
}

/// A run that takes several batches per pass does what a run with one does.
/// The reference is the run with one, which `gather` leaves as it is: one
/// sequence at a time through the trainer's unpacked path.
mod gpu {
    use super::*;
    use crate::{build_model_sharing, load_base, select_train_params, Device, ModelArgs, Q4Args};
    use ferrotensor_autograd::{AdamW, Optimizer};
    use ferrotensor_backend::KernelTiming;
    use ferrotensor_graph::lfm::Lfm2Model;
    use ferrotensor_loader::tokenizer::{byte_level_tokenizer_json, BYTE_LEVEL_VOCAB_SIZE};
    use ferrotensor_loader::WeightsContext;
    use ferrotensor_trainer::checkpoint::{LoraMetadata, TrainingState};
    use ferrotensor_trainer::pretrain::{write_random_llama, write_random_tied_llama};
    use ferrotensor_trainer::TrainingExample;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    /// Largest relative difference of a loss, gradient or weight on the plain
    /// kernels. What is left below it is f32 rounding: a pass adds the terms of
    /// a gradient in one sum where separate passes add one sum per sequence.
    const TOLERANCE: f64 = 1e-5;

    /// The bound of a loss with cooperative matrices, whose kernels round
    /// activations to f16 and pick their tiles by the rows of a pass.
    /// SmolLM2-1.7B on an L4, 8 batches per pass against 1: step-1 loss
    /// 0.8341301679611206 against 0.8342909812927246 (1.9e-4 apart, relative),
    /// within 3.8e-4 over 60 steps. With cooperative matrices off:
    /// 0.8341430425643921 against 0.834142804145813 (2.9e-7).
    const COOP_LOSS_TOLERANCE: f64 = 5e-4;

    /// The bound of a gradient, weight or logit with cooperative matrices, from
    /// the same runs: the gradient norm was within 0.32 percent over 60 steps.
    /// The card did not measure them tensor by tensor.
    const COOP_TOLERANCE: f64 = 5e-3;

    /// The bounds of a loss and of everything else, on the kernels that run.
    fn bounds(coop: bool) -> (f64, f64) {
        if coop {
            (COOP_LOSS_TOLERANCE, COOP_TOLERANCE)
        } else {
            (TOLERANCE, TOLERANCE)
        }
    }

    /// The optimizer of a run.
    #[derive(Clone, Copy)]
    struct Step {
        lr: f32,
        eps: f32,
    }

    /// AdamW as `train` runs it. It divides each element of a gradient by that
    /// element's own size, so the rounding of a near-zero element can move its
    /// weight by far more than 1e-5.
    const ADAMW: Step = Step {
        lr: 1e-2,
        eps: 1e-8,
    };

    /// AdamW with an eps of 1: the update changes by about `lr` times what the
    /// gradient changes by, so the weights show the gradients' own differences.
    const PROPORTIONAL: Step = Step { lr: 0.5, eps: 1.0 };

    type Tensors = BTreeMap<String, Vec<f32>>;

    /// What one optimizer step saw and left.
    struct Recorded {
        grads: Tensors,
        weights: Tensors,
    }

    fn read(ctx: &Arc<WgpuContext>, tensor: &ferrotensor_backend::UnifiedTensor) -> Vec<f32> {
        pollster::block_on(tensor.to_vec(ctx)).expect("GPU readback")
    }

    /// A random two-block byte-level model with its tokenizer.
    fn model_dir(tag: &str) -> PathBuf {
        model_dir_of(tag, 32)
    }

    /// [`model_dir`] at hidden width `hidden`.
    fn model_dir_of(tag: &str, hidden: usize) -> PathBuf {
        written_model(tag, hidden, false)
    }

    /// [`model_dir_of`], with tied embeddings when `tied`.
    fn written_model(tag: &str, hidden: usize, tied: bool) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-pack-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("model directory");
        let size = LlamaSize {
            layers: 2,
            hidden,
            heads: 4,
            mlp_hidden: 2 * hidden,
            context: 128,
            vocab: BYTE_LEVEL_VOCAB_SIZE,
        };
        let write = if tied {
            write_random_tied_llama
        } else {
            write_random_llama
        };
        write(&dir, &size, 3).expect("model");
        let tokenizer = byte_level_tokenizer_json().to_string();
        std::fs::write(dir.join("tokenizer.json"), tokenizer).expect("tokenizer");
        dir
    }

    fn base(dir: &Path, f32_weights: bool) -> Loaded {
        let args = ModelArgs {
            model: dir.to_path_buf(),
            device: Device::Auto,
            f32_weights,
            f16_weights: false,
            q4_weights: false,
            q8_weights: false,
            q4: Q4Args::default(),
        };
        pollster::block_on(load_base(&args, KernelTiming::Off)).expect("base model")
    }

    #[derive(Clone, Copy)]
    struct Setup {
        /// `--train-modules`.
        modules: &'static str,
        accum: usize,
        batch: usize,
        length_buckets: bool,
        /// `--length-bucket`, 0 without it.
        padding: usize,
        pad_token: u32,
        clip: Option<f32>,
        checkpoint: bool,
        step: Step,
        /// The model on disk has tied embeddings, as `pretrain` writes it.
        tied: bool,
        /// Rows per chunk of the head, 0 for a whole head.
        head_rows: usize,
    }

    const LORA: Setup = Setup {
        modules: "lora",
        accum: 8,
        batch: 1,
        length_buckets: false,
        padding: 0,
        pad_token: 0,
        clip: None,
        checkpoint: false,
        step: PROPORTIONAL,
        tied: false,
        head_rows: 0,
    };

    const FULL: Setup = Setup {
        modules: "full",
        ..LORA
    };

    /// Full training of a model whose embedding table is also its head.
    const TIED: Setup = Setup { tied: true, ..FULL };

    /// The model of `dir` as `train` builds it, and the tensors it trains in
    /// name order.
    fn trainable(base: &Loaded, dir: &Path, setup: Setup) -> (Lfm2Model, Vec<String>, Vec<Tensor>) {
        let mut weights = WeightsContext::new();
        weights.load_model_dir(dir).expect("weights");
        base.weights.set(Some(weights));
        let lora = setup.modules == "lora";
        let meta = LoraMetadata {
            rank: 4,
            alpha: 8.0,
            target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]
                .map(String::from)
                .to_vec(),
            trained_modules: None,
            pissa_base: None,
        };
        // As `pretrain` builds it: a head with no tensor of its own trains as
        // one with the embedding table.
        let model = build_model_sharing(base, lora.then_some(&meta), !lora, !lora).expect("model");
        let named = select_train_params(&model, setup.modules).expect("parameters");
        let model = if lora {
            model
        } else {
            model
                .with_trainable_base_weights(|name| named.contains_key(name))
                .expect("trainable weights")
        };
        let model = model.with_block_checkpointing(setup.checkpoint);
        let mut names: Vec<String> = named.keys().cloned().collect();
        names.sort();
        let params = names.iter().map(|n| named[n].clone()).collect();
        (model, names, params)
    }

    fn tensors(ctx: &Arc<WgpuContext>, names: &[String], params: &[Tensor]) -> Tensors {
        names
            .iter()
            .zip(params)
            .map(|(name, p)| (name.clone(), read(ctx, &p.data)))
            .collect()
    }

    /// AdamW that keeps what it is given and what it leaves.
    struct Recording {
        inner: AdamW,
        names: Vec<String>,
        ctx: Arc<WgpuContext>,
        log: Arc<Mutex<Vec<Recorded>>>,
    }

    impl Optimizer for Recording {
        fn step(&mut self, params: &[Tensor]) {
            let grads = self
                .names
                .iter()
                .zip(params)
                .map(|(name, p)| {
                    let grad = p
                        .grad
                        .borrow()
                        .clone()
                        .expect("every tensor has a gradient");
                    (name.clone(), read(&self.ctx, &grad))
                })
                .collect();
            self.inner.step(params);
            let weights = tensors(&self.ctx, &self.names, params);
            let step = Recorded { grads, weights };
            self.log.lock().expect("log").push(step);
        }

        fn zero_grad(&mut self, params: &[Tensor]) {
            self.inner.zero_grad(params);
        }

        fn set_lr(&mut self, lr: f32) {
            self.inner.set_lr(lr);
        }
    }

    /// 24 sequences of 2 to 33 tokens. Some are supervised on their second
    /// half only, some on their last token only.
    fn corpus() -> TextDataset {
        const LENS: [usize; 24] = [
            9, 23, 4, 31, 16, 7, 28, 12, 3, 19, 26, 5, 14, 33, 8, 21, 11, 30, 6, 17, 24, 2, 13, 27,
        ];
        let mut data = TextDataset::new();
        for (s, len) in LENS.into_iter().enumerate() {
            let ids: Vec<u32> = (0..=len)
                .map(|i| ((s * 31 + i * 7 + 5) % 256) as u32)
                .collect();
            let mut loss_mask = vec![1u8; len];
            if s % 3 == 0 {
                loss_mask[..len / 2].fill(0);
            }
            if s % 5 == 2 {
                loss_mask[..len - 1].fill(0);
            }
            data.add_example(TrainingExample {
                input_ids: ids[..len].to_vec(),
                target_ids: ids[1..].to_vec(),
                loss_mask,
            });
        }
        data
    }

    #[derive(Default)]
    struct Outcome {
        /// The loss of each optimizer step as `train` logs it.
        steps: Vec<f64>,
        /// Each sequence's loss (each pair's for DPO), in training order.
        losses: Vec<f32>,
        /// The chosen and rejected rewards of each DPO pair.
        rewards: Vec<f32>,
        /// The gradient norm of each step.
        norms: Vec<f32>,
        /// The optimizer steps, when recorded.
        recorded: Vec<Recorded>,
        passes: usize,
        /// Dispatches of each optimizer step.
        dispatches: Vec<u64>,
        /// Whether matmuls ran on cooperative matrices.
        coop: bool,
    }

    fn trainer(
        base: &Loaded,
        model: Lfm2Model,
        names: &[String],
        setup: Setup,
        record: bool,
    ) -> (Trainer, Arc<Mutex<Vec<Recorded>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut adamw = AdamW::new(base.engine.clone(), setup.step.lr);
        adamw.eps = setup.step.eps;
        let optimizer: Box<dyn Optimizer> = if record {
            Box::new(Recording {
                inner: adamw,
                names: names.to_vec(),
                ctx: base.ctx.clone(),
                log: log.clone(),
            })
        } else {
            Box::new(adamw)
        };
        let mut trainer = Trainer::new(model, optimizer, base.ctx.clone(), base.engine.clone())
            .with_grad_accum_steps(setup.batch * setup.accum)
            .with_length_bucket(setup.padding)
            .with_deferred_loss_readback();
        if let Some(clip) = setup.clip {
            trainer = trainer.with_clip_grad_norm(clip);
        }
        if setup.head_rows > 0 {
            trainer = trainer.with_head_chunk_rows(setup.head_rows);
        }
        (trainer, log)
    }

    /// Trains one pass over the corpus, rounded up to whole optimizer steps,
    /// as `train` does with `per_pass` batches per pass.
    fn run(base: &Loaded, dir: &Path, setup: Setup, per_pass: usize, record: bool) -> Outcome {
        let (model, names, params) = trainable(base, dir, setup);
        let (mut trainer, log) = trainer(base, model, &names, setup, record);
        let data = corpus();
        let steps = data.len().div_ceil(setup.batch * setup.accum);
        let mut loader =
            DataLoader::new_with_pad_token(data, setup.batch, true, setup.pad_token).with_seed(7);
        if setup.length_buckets {
            loader = loader.with_length_buckets();
        }
        let mut out = Outcome {
            coop: base.engine.coop_matmul_active(),
            ..Outcome::default()
        };
        let (mut loss, mut tokens) = (0.0f64, 0usize);
        let mut before = base.ctx.gpu_counters();
        'run: for epoch in 0.. {
            loader.set_epoch(epoch);
            loader.reset();
            let mut batches = (&mut loader).map(|b| Micro::Text(Box::new(b)));
            while let Some(first) = batches.next() {
                let room = trainer.sequences_to_next_step();
                let pass = gather(first, &mut batches, per_pass, room, setup.pad_token)
                    .expect("same kind");
                out.passes += 1;
                for s in trainer.train_batch(&text(pass), &params).expect("train") {
                    out.losses.push(s.loss);
                    loss += f64::from(s.loss) * s.tokens as f64;
                    tokens += s.tokens;
                    if s.optimizer_step {
                        out.steps.push(loss / tokens.max(1) as f64);
                        out.norms.push(s.grad_norm.expect("a norm"));
                        (loss, tokens) = (0.0, 0);
                        let now = base.ctx.gpu_counters();
                        out.dispatches.push(now.since(&before).dispatches);
                        before = now;
                        if out.steps.len() == steps {
                            break 'run;
                        }
                    }
                }
            }
        }
        out.recorded = std::mem::take(&mut *log.lock().expect("log"));
        out
    }

    /// The largest difference between `got` and `want`, relative to the
    /// largest value of `want`.
    fn relative(want: &[f32], got: &[f32]) -> f64 {
        assert_eq!(want.len(), got.len());
        let scale = want.iter().fold(0.0f64, |m, &w| m.max(f64::from(w).abs()));
        let difference = want.iter().zip(got).fold(0.0f64, |m, (&w, &g)| {
            m.max((f64::from(w) - f64::from(g)).abs())
        });
        if scale == 0.0 {
            difference
        } else {
            difference / scale
        }
    }

    /// The largest [`relative`] difference over the tensors, which must be
    /// within `limit`.
    fn worst_tensor(want: &Tensors, got: &Tensors, limit: f64, what: &str) -> f64 {
        assert_eq!(want.len(), got.len(), "{what}: tensors");
        want.iter().fold(0.0, |worst: f64, (name, w)| {
            let d = relative(w, &got[name]);
            assert!(d <= limit, "{what} of {name}: {d:e}");
            worst.max(d)
        })
    }

    /// The same losses: of each step and of each sequence.
    fn assert_same_losses(want: &Outcome, got: &Outcome, what: &str) -> f64 {
        assert_eq!(want.steps.len(), got.steps.len(), "{what}: steps");
        assert_eq!(want.losses.len(), got.losses.len(), "{what}: sequences");
        let (limit, _) = bounds(got.coop);
        let mut worst = 0.0f64;
        for (step, (&w, &g)) in want.steps.iter().zip(&got.steps).enumerate() {
            let d = (w - g).abs() / w.abs();
            assert!(d <= limit, "{what}: loss of step {step}: {g} for {w}");
            worst = worst.max(d);
        }
        for (i, (&w, &g)) in want.losses.iter().zip(&got.losses).enumerate() {
            let d = relative(&[w], &[g]);
            assert!(d <= limit, "{what}: loss of sequence {i}: {g} for {w}");
            worst = worst.max(d);
        }
        worst
    }

    /// Asserts that `got` did what `want` did, within [`bounds`].
    fn assert_same(want: &Outcome, got: &Outcome, what: &str) {
        let loss = assert_same_losses(want, got, what);
        let (_, limit) = bounds(got.coop);
        // A reward is the difference of two log-probabilities, each larger
        // than 1 here, so it is held to the bound of 1 and not of itself.
        assert_eq!(want.rewards.len(), got.rewards.len(), "{what}: rewards");
        for (i, (&w, &g)) in want.rewards.iter().zip(&got.rewards).enumerate() {
            let d = (f64::from(w) - f64::from(g)).abs();
            assert!(d <= limit, "{what}: reward {i}: {g} for {w}");
        }
        for (step, (&w, &g)) in want.norms.iter().zip(&got.norms).enumerate() {
            let d = relative(&[w], &[g]);
            assert!(
                d <= limit,
                "{what}: gradient norm of step {step}: {g} for {w}"
            );
        }
        assert_eq!(want.recorded.len(), got.recorded.len(), "{what}: recorded");
        let (mut gradient, mut weight) = (0.0f64, 0.0f64);
        for (step, (w, g)) in want.recorded.iter().zip(&got.recorded).enumerate() {
            let what = format!("{what}: step {step}, gradient");
            gradient = gradient.max(worst_tensor(&w.grads, &g.grads, limit, &what));
            let what = what.replace("gradient", "weight");
            weight = weight.max(worst_tensor(&w.weights, &g.weights, limit, &what));
        }
        eprintln!(
            "{what}: {} passes for {}; largest relative differences: loss {loss:.1e}, gradient \
             {gradient:.1e}, weight {weight:.1e}",
            got.passes, want.passes
        );
    }

    /// A run whose weights did not move would compare nothing.
    fn assert_weights_moved(run: &Outcome) {
        let (first, last) = (&run.recorded[0], run.recorded.last().expect("a step"));
        let moved = first
            .weights
            .iter()
            .any(|(name, w)| relative(w, &last.weights[name]) > 1e-2);
        assert!(moved, "the later steps move the weights");
    }

    /// Runs `setup` with one batch per pass and with each of `per_pass`, and
    /// asserts they did the same in the given count of passes.
    fn assert_parity(name: &str, f32_weights: bool, setup: Setup, per_pass: &[(usize, usize)]) {
        let dir = written_model(name, 32, setup.tied);
        let base = base(&dir, f32_weights);
        let one = run(&base, &dir, setup, 1, true);
        assert_eq!(one.recorded.len(), one.steps.len(), "every step recorded");
        assert_weights_moved(&one);
        for &(k, passes) in per_pass {
            let merged = run(&base, &dir, setup, k, true);
            assert_eq!(merged.passes, passes, "{name}: passes at {k} per pass");
            assert_same(&one, &merged, &format!("{name}, {k} batches per pass"));
        }
        std::fs::remove_dir_all(&dir).expect("remove the model");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn lora_training_is_the_same_with_2_4_and_8_batches_per_pass() {
        assert_parity("lora", true, LORA, &[(2, 12), (4, 6), (8, 3)]);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn full_parameter_training_is_the_same_with_2_4_and_8_batches_per_pass() {
        assert_parity("full", true, FULL, &[(2, 12), (4, 6), (8, 3)]);
    }

    /// The one gradient of a tied table takes what the lookup and the head
    /// add, whether the batches run in one pass or in one pass each.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_tied_model_trains_the_same_with_2_4_and_8_batches_per_pass() {
        assert_parity("tied", true, TIED, &[(2, 12), (4, 6), (8, 3)]);
    }

    /// The estimate holds the table of a tied model once: an untied model of
    /// the same size also holds its head, with a gradient and two moments.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_estimate_of_a_tied_model_counts_its_table_once() {
        let args = train_args(&[
            "--model",
            "m",
            "--data",
            "d",
            "--train-modules",
            "full",
            "--grad-accum",
            "8",
        ]);
        let dataset = corpus();
        let [tied, untied] = [true, false].map(|is_tied| {
            let dir = written_model(&format!("table-{is_tied}"), 512, is_tied);
            let base = base(&dir, true);
            let setup = Setup {
                tied: is_tied,
                ..FULL
            };
            let (model, names, params) = trainable(&base, &dir, setup);
            let (trainer, _) = trainer(&base, model, &names, setup, false);
            let params: HashMap<String, Tensor> = names.into_iter().zip(params).collect();
            let run = Run {
                resumed: None,
                args: &args,
                base: &base,
                trainer: &trainer,
                params: &params,
                dataset: &dataset,
                pairs: &[],
                total_steps: 3,
                bounded: true,
            };
            let estimator = Estimator::new(&run, adapter_report(&base.ctx).as_ref());
            assert_eq!(estimator.tied, is_tied);
            let need = estimator
                .need(&[pass(1, 33, 33)], 1, false)
                .expect("a need");
            std::fs::remove_dir_all(&dir).expect("remove the model");
            need
        });
        // Value, gradient and two moments of f32: 16 bytes a value.
        let table = (16 * BYTE_LEVEL_VOCAB_SIZE * 512) as u64 / MIB;
        let saved = untied.peak - tied.peak;
        assert!(
            saved == table || saved == table + 1,
            "{saved} MiB saved, the table is {table}"
        );
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn lora_on_f16_frozen_weights_is_the_same_with_8_batches_per_pass() {
        assert_parity("f16", false, LORA, &[(8, 3)]);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn an_accumulation_that_the_pass_does_not_divide_keeps_every_sequence() {
        // 24 sequences make three and a half steps of 7: the last step takes
        // the sequences left of the first epoch and four of the second.
        let setup = Setup { accum: 7, ..LORA };
        // A step takes 4 passes at 2, 2 at 4 and 1 at 7; a pass also ends
        // with its epoch, which the last step crosses.
        assert_parity("seven", true, setup, &[(2, 16), (4, 8), (7, 5)]);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn batches_of_2_with_length_buckets_clipping_and_checkpointing_are_the_same() {
        let batched = Setup {
            accum: 4,
            batch: 2,
            length_buckets: true,
            padding: 16,
            ..LORA
        };
        // 3 batches of 2 reach 6 of 8 sequences, the fourth ends the step.
        assert_parity("batched", true, batched, &[(3, 6), (4, 3)]);
        let clipped = Setup {
            clip: Some(0.05),
            ..LORA
        };
        assert_parity("clipped", true, clipped, &[(4, 6)]);
        let checkpointed = Setup {
            checkpoint: true,
            ..LORA
        };
        assert_parity("checkpointed", true, checkpointed, &[(4, 6)]);
    }

    /// With the optimizer `train` runs, the losses stay within the tolerance
    /// over all steps, and so does the first step's gradient. Later weights
    /// differ by more (printed), which [`ADAMW`] explains.
    #[test]
    #[ignore = "needs a GPU"]
    fn adamw_keeps_the_losses_and_the_first_gradient() {
        for (name, setup) in [("adamw-lora", LORA), ("adamw-full", FULL)] {
            let dir = model_dir(name);
            let base = base(&dir, true);
            let setup = Setup {
                step: ADAMW,
                ..setup
            };
            let one = run(&base, &dir, setup, 1, true);
            let eight = run(&base, &dir, setup, 8, true);
            let loss = assert_same_losses(&one, &eight, name);
            let (_, limit) = bounds(eight.coop);
            let gradient = worst_tensor(
                &one.recorded[0].grads,
                &eight.recorded[0].grads,
                limit,
                name,
            );
            let weight = one
                .recorded
                .iter()
                .zip(&eight.recorded)
                .fold(0.0f64, |m, (w, g)| {
                    w.weights
                        .iter()
                        .fold(m, |m, (tensor, w)| m.max(relative(w, &g.weights[tensor])))
                });
            eprintln!(
                "{name}: loss {loss:.1e}, first gradient {gradient:.1e}, weight {weight:.1e}"
            );
            std::fs::remove_dir_all(&dir).expect("remove the model");
        }
    }

    /// A pass of `k` batches of one is the loader's batch of `k`, bit for bit.
    #[test]
    #[ignore = "needs a GPU"]
    fn merged_batches_are_bit_for_bit_the_loaders_batch() {
        let dir = model_dir("loader-batch");
        let base = base(&dir, true);
        let merged = run(&base, &dir, LORA, 8, true);
        let batch = Setup {
            accum: 1,
            batch: 8,
            ..LORA
        };
        let loader = run(&base, &dir, batch, 1, true);
        assert_eq!(merged.losses, loader.losses);
        assert_eq!(merged.recorded.len(), loader.recorded.len());
        for (a, b) in merged.recorded.iter().zip(&loader.recorded) {
            assert_eq!(a.grads, b.grads);
            assert_eq!(a.weights, b.weights);
        }
        std::fs::remove_dir_all(&dir).expect("remove the model");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn what_a_padded_position_holds_changes_nothing() {
        let dir = model_dir("padding");
        let base = base(&dir, true);
        let other = Setup {
            pad_token: 200,
            ..LORA
        };
        let a = run(&base, &dir, LORA, 8, true);
        let b = run(&base, &dir, other, 8, true);
        assert_eq!(a.losses, b.losses);
        for (a, b) in a.recorded.iter().zip(&b.recorded) {
            assert_eq!(a.grads, b.grads);
            assert_eq!(a.weights, b.weights);
        }
        std::fs::remove_dir_all(&dir).expect("remove the model");
    }

    /// The logits of a sequence's own positions do not depend on what shares
    /// its batch or on the padding after it, on f32 and on f16 frozen weights.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_sequence_has_the_same_logits_alone_and_inside_a_padded_batch() {
        let sequences: Vec<Vec<u32>> = [9u32, 2, 33, 17]
            .iter()
            .map(|&len| (0..len).map(|i| (len * 31 + i * 7) % 256).collect())
            .collect();
        for f32_weights in [true, false] {
            let dir = model_dir(if f32_weights {
                "alone-f32"
            } else {
                "alone-f16"
            });
            let base = base(&dir, f32_weights);
            let (model, _, _) = trainable(&base, &dir, LORA);
            let (_, limit) = bounds(base.engine.coop_matmul_active());
            let mut worst = 0.0f64;
            for pad in [0u32, 200] {
                let padded: Vec<Vec<u32>> = sequences
                    .iter()
                    .map(|s| {
                        let mut row = s.clone();
                        row.resize(33, pad);
                        row
                    })
                    .collect();
                let rows: Vec<&[u32]> = padded.iter().map(Vec::as_slice).collect();
                let together = model.forward_batch_with_dropout(&base.engine, &rows, None);
                let together = read(&base.ctx, &together.data);
                let row = together.len() / sequences.len();
                for (s, got) in sequences.iter().zip(together.chunks(row)) {
                    let alone = model.forward(&base.engine, s, 0, None, None);
                    let alone = read(&base.ctx, &alone.data);
                    let d = relative(&alone, &got[..alone.len()]);
                    assert!(d <= limit, "{} tokens, pad {pad}: {d:e}", s.len());
                    worst = worst.max(d);
                }
            }
            eprintln!("logits alone and in a padded batch, f32 weights {f32_weights}: {worst:.1e}");
            std::fs::remove_dir_all(&dir).expect("remove the model");
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_step_takes_fewer_dispatches_with_more_batches_per_pass() {
        let dir = model_dir("dispatches");
        let base = base(&dir, true);
        let steps: Vec<Vec<u64>> = [1, 2, 4, 8]
            .into_iter()
            .map(|k| run(&base, &dir, LORA, k, false).dispatches)
            .collect();
        eprintln!("dispatches per step at 1, 2, 4 and 8 batches per pass: {steps:?}");
        for (fewer, more) in steps.iter().zip(&steps[1..]) {
            assert!(
                fewer.iter().zip(more).all(|(a, b)| b < a),
                "fewer with more per pass: {steps:?}"
            );
        }
        let (one, eight) = (&steps[0], &steps[3]);
        assert!(
            one.iter().zip(eight).all(|(a, b)| b * 4 < *a),
            "8 per pass take under a quarter: {steps:?}"
        );
        // The exact counts, where the kernels do not depend on the hardware.
        if format!("{:?}", base.ctx.adapter.get_info().device_type) == "Cpu" {
            let counts = [858, 482, 242, 122].map(|n| vec![n; 3]);
            assert_eq!(steps, counts);
        }
        std::fs::remove_dir_all(&dir).expect("remove the model");
    }

    /// 16 preference pairs whose prompts and responses differ in length.
    fn pairs() -> Vec<PreferencePair> {
        (0..16u32)
            .map(|p| {
                let tokens = |len: u32, salt: u32| -> Vec<u32> {
                    (0..len).map(|i| (p * 29 + salt + i * 11) % 256).collect()
                };
                let prompt = tokens(2 + p * 5 % 11, 3);
                let chosen = tokens(1 + p * 7 % 9, 97);
                let rejected = tokens(1 + p * 3 % 13, 151);
                PreferencePair::from_tokens(&prompt, &chosen, &rejected, 64).expect("fits")
            })
            .collect()
    }

    /// Two epochs of DPO over [`pairs`] with `per_pass` pairs per pass.
    fn run_dpo(base: &Loaded, dir: &Path, per_pass: usize) -> Outcome {
        let (model, names, params) = trainable(base, dir, LORA);
        let (mut trainer, log) = trainer(base, model, &names, LORA, true);
        let pairs = pairs();
        let mut out = Outcome {
            coop: base.engine.coop_matmul_active(),
            ..Outcome::default()
        };
        for epoch in 0..2 {
            let mut batches = crate::dpo::epoch_batches(&pairs, 1, 7, epoch).map(Micro::Pairs);
            while let Some(first) = batches.next() {
                let room = trainer.sequences_to_next_step();
                let pass = gather(first, &mut batches, per_pass, room, 0).expect("same kind");
                let Micro::Pairs(chunk) = pass else {
                    panic!("not pairs")
                };
                out.passes += 1;
                for s in trainer.train_dpo(&chunk, 0.5, &params).expect("train") {
                    out.losses.push(s.loss);
                    out.rewards.extend([s.chosen_reward, s.rejected_reward]);
                    if let Some(norm) = s.grad_norm {
                        out.steps.push(f64::from(s.loss));
                        out.norms.push(norm);
                    }
                }
            }
        }
        out.recorded = std::mem::take(&mut *log.lock().expect("log"));
        out
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn dpo_training_is_the_same_with_2_and_4_pairs_per_pass() {
        let dir = model_dir("dpo");
        let base = base(&dir, true);
        let one = run_dpo(&base, &dir, 1);
        assert_eq!((one.passes, one.steps.len()), (32, 4));
        assert_weights_moved(&one);
        // The adapters move the policy off the reference after the first step.
        assert!(one.rewards.iter().skip(8 * 2).any(|&r| r != 0.0));
        for (k, passes) in [(2, 16), (4, 8)] {
            let merged = run_dpo(&base, &dir, k);
            assert_eq!(merged.passes, passes, "passes at {k} pairs per pass");
            assert_same(&one, &merged, &format!("dpo, {k} pairs per pass"));
        }
        std::fs::remove_dir_all(&dir).expect("remove the model");
    }

    /// The same losses, gradient norms, gradients and weights, bit for bit.
    fn assert_bits(want: &Outcome, got: &Outcome, what: &str) {
        assert_eq!(want.steps, got.steps, "{what}: step losses");
        assert_eq!(want.losses, got.losses, "{what}: losses");
        assert_eq!(want.norms, got.norms, "{what}: gradient norms");
        assert_eq!(want.recorded.len(), got.recorded.len(), "{what}: recorded");
        for (step, (w, g)) in want.recorded.iter().zip(&got.recorded).enumerate() {
            assert!(w.grads == g.grads, "{what}: step {step}, gradients");
            assert!(w.weights == g.weights, "{what}: step {step}, weights");
        }
    }

    /// Every step of `got` took more dispatches than that of `want`, so what
    /// was to differ between them did.
    fn assert_more_dispatches(want: &Outcome, got: &Outcome, what: &str) {
        assert!(
            want.dispatches
                .iter()
                .zip(&got.dispatches)
                .all(|(a, b)| b > a),
            "{what}: {:?} dispatches against {:?}",
            got.dispatches,
            want.dispatches
        );
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn block_checkpointing_changes_no_bit_of_a_merged_pass() {
        for (name, setup) in [
            ("ckpt-lora", LORA),
            ("ckpt-full", FULL),
            ("ckpt-tied", TIED),
        ] {
            let dir = written_model(name, 32, setup.tied);
            let base = base(&dir, true);
            let whole = run(&base, &dir, setup, 8, true);
            assert_weights_moved(&whole);
            let replayed = Setup {
                checkpoint: true,
                ..setup
            };
            let replayed = run(&base, &dir, replayed, 8, true);
            assert_bits(&whole, &replayed, name);
            assert_more_dispatches(&whole, &replayed, name);
            std::fs::remove_dir_all(&dir).expect("remove the model");
        }
    }

    /// The head over chunks of a merged pass's rows gives what the whole head
    /// gives, to rounding: its matrix products take other shapes, and a head
    /// that trains adds its gradient chunk by chunk.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_chunked_head_gives_what_the_whole_head_gives() {
        for (name, setup) in [
            ("head-lora", LORA),
            ("head-full", FULL),
            ("head-tied", TIED),
        ] {
            let dir = written_model(name, 32, setup.tied);
            let base = base(&dir, true);
            let whole = run(&base, &dir, setup, 8, true);
            assert_weights_moved(&whole);
            for head_rows in [7, 33] {
                let what = format!("{name}, chunks of {head_rows} rows");
                let chunked = Setup { head_rows, ..setup };
                let chunked = run(&base, &dir, chunked, 8, true);
                assert_more_dispatches(&whole, &chunked, &what);
                assert_same(&whole, &chunked, &what);
            }
            std::fs::remove_dir_all(&dir).expect("remove the model");
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn the_choice_sets_its_checkpointing_and_head_chunk_on_the_trainer() {
        let dir = model_dir("apply");
        let base = base(&dir, true);
        let (model, names, _) = trainable(&base, &dir, LORA);
        let (trainer, _) = trainer(&base, model, &names, LORA, false);
        let trainer = Chosen::ONE.apply(trainer);
        assert!(!trainer.model.block_checkpointing());
        assert_eq!(trainer.head_chunk_rows, None);
        let chosen = Chosen {
            checkpoint: true,
            head_rows: Some(7),
            ..Chosen::ONE
        };
        let trainer = chosen.apply(trainer);
        assert!(trainer.model.block_checkpointing());
        assert_eq!(trainer.head_chunk_rows, Some(7));
        std::fs::remove_dir_all(&dir).expect("remove the model");
    }

    /// The head of a merged pass runs in chunks of the largest batch's padded
    /// rows, unless the memory hint asks for speed; one batch per pass and DPO
    /// are left as they were.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_merged_pass_takes_the_head_in_chunks_of_one_batch() {
        let dir = model_dir("chunks");
        let base = base(&dir, true);
        let (model, names, params) = trainable(&base, &dir, LORA);
        let (trainer, _) = trainer(&base, model, &names, LORA, false);
        let params: HashMap<String, Tensor> = names.into_iter().zip(params).collect();
        let dataset = corpus();
        let pairs = pairs();
        let loader = || DataLoader::new_with_pad_token(corpus(), 1, true, 0).with_seed(7);
        let chosen = |line: &[&str], bounded: bool| {
            let mut all = vec!["--model", "m", "--data", "d", "--grad-accum", "8"];
            all.extend(line);
            let args = train_args(&all);
            let run = Run {
                resumed: None,
                args: &args,
                base: &base,
                trainer: &trainer,
                params: &params,
                dataset: &dataset,
                pairs: &pairs,
                total_steps: 3,
                bounded,
            };
            let chosen = choose(&run, &mut loader());
            (chosen.per_pass, chosen.head_rows, chosen.checkpoint)
        };
        let set = ["--batches-per-pass", "8"];
        // One batch of the corpus pads its longest sequence, of 33 tokens, to
        // this many rows.
        let rows = padded_length(33, 1, 0);
        assert_eq!(chosen(&set, true), (8, Some(rows), false));
        assert_eq!(chosen(&set, false), (8, None, false));
        assert_eq!(chosen(&["--batches-per-pass", "1"], true), (1, None, false));
        let dpo = ["--batches-per-pass", "4", "--task", "dpo"];
        assert_eq!(chosen(&dpo, true), (4, None, false));
        std::fs::remove_dir_all(&dir).expect("remove the model");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_memory_budget_holds_the_batches_per_pass_below_the_accumulation() {
        // Wide enough that the sizes of pass need different figures.
        let dir = model_dir_of("budget", 256);
        let base = base(&dir, false);
        let (model, names, params) = trainable(&base, &dir, LORA);
        let (trainer, _) = trainer(&base, model, &names, LORA, false);
        let params: HashMap<String, Tensor> = names.into_iter().zip(params).collect();
        let dataset = corpus();
        let loader = || DataLoader::new_with_pad_token(corpus(), 1, true, 0).with_seed(7);
        let mut args = train_args(&["--model", "m", "--data", "d", "--grad-accum", "8"]);
        let (two, four, eight) = {
            let run = Run {
                resumed: None,
                args: &args,
                base: &base,
                trainer: &trainer,
                params: &params,
                dataset: &dataset,
                pairs: &[],
                total_steps: 3,
                bounded: false,
            };
            let estimator = Estimator::new(&run, adapter_report(&base.ctx).as_ref());
            let worst = largest_passes(&run, &mut loader(), 8);
            let budget = |k| estimator.need(&worst, k, false).expect("a need").budget;
            (budget(2), budget(4), budget(8))
        };
        assert!(two <= four && four < eight, "{two} {four} {eight}");
        for (budget, want) in [(two - 1, 1), (four, 4), (eight, 8)] {
            args.memory_budget_mib = Some(budget);
            let run = Run {
                resumed: None,
                args: &args,
                base: &base,
                trainer: &trainer,
                params: &params,
                dataset: &dataset,
                pairs: &[],
                total_steps: 3,
                bounded: false,
            };
            let chosen = choose(&run, &mut loader());
            assert_eq!(chosen.per_pass, want, "{budget} MiB");
        }
        std::fs::remove_dir_all(&dir).expect("remove the model");
    }

    /// What a `train` run wrote: its batches per pass, the step, loss and
    /// held-out loss of each metrics row, and the header and weights of the
    /// adapter file.
    #[derive(Debug, PartialEq)]
    struct Trained {
        per_pass: Option<usize>,
        rows: Vec<(Option<u64>, Option<f64>, Option<f64>)>,
        header: serde_json::Value,
        weights: Vec<u8>,
    }

    /// The header and the data of a safetensors file. The header lists its
    /// metadata in no fixed order, so two files compare as parsed JSON.
    fn safetensors_parts(path: &Path) -> (serde_json::Value, Vec<u8>) {
        let bytes = std::fs::read(path).expect("a safetensors file");
        let len = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
        let header = serde_json::from_slice(&bytes[8..8 + len]).expect("a JSON header");
        (header, bytes[8 + len..].to_vec())
    }

    /// 8 examples of unlike length for `train` in `dir`.
    fn write_tiny_data(dir: &Path) {
        let data: String = (0..8)
            .map(|i| {
                let response = "ab ".repeat(1 + i * 3 % 5);
                format!("{{\"prompt\": \"line {i}:\", \"response\": \"{response}\"}}\n")
            })
            .collect();
        std::fs::write(dir.join("train.jsonl"), data).expect("data");
    }

    /// The `train` line for `steps` steps on the model and data of `dir` into
    /// `out`, 4 batches per step.
    fn tiny_line(dir: &Path, out: &Path, per_pass: &str, steps: &str) -> Vec<String> {
        let text = |path: &Path| path.to_str().expect("utf-8 path").to_string();
        [
            "--model",
            &text(dir),
            "--data",
            &text(&dir.join("train.jsonl")),
            "--eval-data",
            &text(&dir.join("train.jsonl")),
            "--eval-every",
            "1",
            "--out",
            &text(out),
            "--no-chat-template",
            "--grad-accum",
            "4",
            "--max-steps",
            steps,
            "--warmup-steps",
            "0",
            "--lr",
            "1e-2",
            "--log-every",
            "1",
            "--batches-per-pass",
            per_pass,
        ]
        .map(String::from)
        .to_vec()
    }

    fn refs(line: &[String]) -> Vec<&str> {
        line.iter().map(String::as_str).collect()
    }

    /// What the run into `out` wrote.
    fn trained(out: &Path, per_pass: Option<usize>) -> Trained {
        let rows = std::fs::read_to_string(out.join("metrics.jsonl"))
            .expect("metrics.jsonl")
            .lines()
            .map(|line| {
                let row: serde_json::Value = serde_json::from_str(line).expect("a JSON row");
                let loss = row["loss"].as_f64();
                (row["step"].as_u64(), loss, row["eval_loss"].as_f64())
            })
            .collect();
        let (header, weights) = safetensors_parts(&out.join("lora_adapters.safetensors"));
        Trained {
            per_pass,
            rows,
            header,
            weights,
        }
    }

    /// Two steps of `train` on the model and data of `dir`, into `dir/name`.
    fn train_tiny(dir: &Path, name: &str, per_pass: &str) -> Trained {
        let out = dir.join(name);
        let line = tiny_line(dir, &out, per_pass, "2");
        let summary = pollster::block_on(crate::train(train_args(&refs(&line)))).expect("train");
        trained(&out, summary.batches_per_pass)
    }

    /// A run stopped after its first step and resumed takes the batches per
    /// pass its checkpoint records, not what it would choose, and repeats the
    /// run that was not stopped bit for bit.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_resumed_run_repeats_the_one_it_continues_at_the_recorded_batches_per_pass() {
        let dir = model_dir("resume");
        write_tiny_data(&dir);
        let run = |out: &Path, per_pass: &str, more: &[&str]| {
            let mut line = tiny_line(&dir, out, per_pass, "3");
            line.extend(more.iter().map(|s| s.to_string()));
            train_args(&refs(&line))
        };
        let whole = dir.join("whole");
        let summary = pollster::block_on(crate::train(run(&whole, "2", &[]))).expect("train");
        let whole = trained(&whole, summary.batches_per_pass);
        assert_eq!(whole.per_pass, Some(2));

        // The flag is set, so this run stops after its first step.
        let out = dir.join("stopped");
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let error = pollster::block_on(crate::train_with_flag(run(&out, "2", &[]), &flag, false))
            .expect_err("stopped");
        assert!(
            error.downcast_ref::<crate::Interrupted>().is_some(),
            "{error}"
        );
        let state = TrainingState::load(out.join("training_state.json")).expect("state");
        assert_eq!((state.step, state.batches_per_pass), (1, Some(2)));

        // Left to choose, a run of this size takes all 4 batches in a pass.
        assert_eq!(train_tiny(&dir, "chosen", "auto").per_pass, Some(4));
        let adapter = out.join("lora_adapters.safetensors");
        let adapter = adapter.to_str().expect("utf-8 path");
        let resume = run(&out, "auto", &["--resume", adapter]);
        let summary = pollster::block_on(crate::train(resume)).expect("resumed");
        let resumed = trained(&out, summary.batches_per_pass);
        assert_eq!(resumed.per_pass, Some(2));
        let later = |run: &Trained| -> Vec<_> {
            run.rows
                .iter()
                .filter(|row| row.0.is_some_and(|step| step > 1))
                .cloned()
                .collect()
        };
        assert_eq!(later(&resumed).len(), 4, "{:?}", resumed.rows);
        assert_eq!(later(&resumed), later(&whole));
        assert_eq!(resumed.header, whole.header);
        assert!(resumed.weights == whole.weights, "the adapters differ");
        std::fs::remove_dir_all(&dir).expect("remove the model");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_first_merged_step_that_fails_for_memory_runs_again_with_one_batch_per_pass() {
        let dir = model_dir("fallback");
        write_tiny_data(&dir);
        let one = train_tiny(&dir, "one", "1");
        assert_eq!(one.per_pass, None);
        assert_eq!(train_tiny(&dir, "merged", "4").per_pass, Some(4));

        for fault in [Fault::OutOfMemory, Fault::DeviceLost] {
            FAULT.set(Some(fault));
            let again = train_tiny(&dir, &format!("{fault:?}"), "4");
            assert_eq!(FAULT.get(), None, "the merged pass ran");
            // The same rows and weights, bit for bit, as without merged passes.
            assert_eq!(again, one, "{fault:?}");
        }

        // Another failure is not taken for one of memory.
        FAULT.set(Some(Fault::Unrelated));
        let unrelated = std::panic::catch_unwind(|| train_tiny(&dir, "unrelated", "4"));
        assert!(unrelated.is_err());
        std::fs::remove_dir_all(&dir).expect("remove the model");
    }
}
