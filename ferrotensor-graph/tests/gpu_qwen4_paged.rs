//! Qwen4 over a cache in pages against what `transformers` computes for a reduced model.
//!
//! ```text
//! python3 scripts/qwen4_reference.py FIXTURE
//! FERROTENSOR_RUN_GPU_TESTS=1 FERROTENSOR_QWEN4_PAGED_FIXTURE=FIXTURE \
//!   cargo test -p ferrotensor-graph --test gpu_qwen4_paged -- --ignored --test-threads=1 --nocapture
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "../../ferrotensor-backend/tests/support/mod.rs"]
mod support;
mod texts;

use common::Gpu;
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::q4::{self, Q4Group};
use ferrotensor_backend::{q8, wgpu, ComputeEngine, DType, ExpertEncoding, WgpuContext, PAGE};
use ferrotensor_graph::paged::{LayerShape, PagedModel, Part, StateShape, Step, Wanted};
use ferrotensor_graph::qwen4::{
    DirSource, Qwen4Error, Qwen4Model, Qwen4Options, Qwen4PagedModel, Qwen4PagedOptions,
    Qwen4Source, RawExperts,
};
use ferrotensor_loader::q4pack::Q4Rows;
use ferrotensor_loader::q8side::Q8Rows;
use ferrotensor_loader::qwen4_config::{Qwen4Config, Qwen4LayerKind};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use texts::{
    assert_near, cache, expected, logits, on_each_product, side_by_side_and_from_kept_places,
    the_last_row_or_none_as_asked, F32_BOUND, TOKENS, VOCAB,
};

fn fixture() -> Option<PathBuf> {
    let dirs = support::fixture_dirs("FERROTENSOR_QWEN4_PAGED_FIXTURE")?;
    dirs.into_iter().next()
}

fn config(dir: &Path) -> Qwen4Config {
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    Qwen4Config::from_json(&text).unwrap()
}

fn load(gpu: &Gpu, dir: &Path, options: Qwen4PagedOptions) -> Result<Qwen4PagedModel, Qwen4Error> {
    let source = Arc::new(DirSource::open(dir).unwrap());
    Qwen4PagedModel::load(gpu.ctx.clone(), &gpu.engine, config(dir), source, options)
}

type Change = Box<dyn Fn(&str, &mut Vec<f32>) + Send + Sync>;

/// The checkpoint of the reduced model, handed out in another way.
struct Changed {
    base: DirSource,
    /// Bits of the weights that a pack or a sidecar has in 4 or 8 of them, or 0.
    bits: usize,
    /// What becomes of the values of a tensor, by its name.
    change: Change,
    /// What becomes of the name that is asked for.
    rename: fn(&str) -> String,
}

impl Changed {
    fn new(dir: &Path) -> Self {
        Self {
            base: DirSource::open(dir).unwrap(),
            bits: 0,
            change: Box::new(|_, _| ()),
            rename: str::to_string,
        }
    }

    /// The model with the weights in f32 that are not in fewer bits.
    fn load(self, gpu: &Gpu, config: Qwen4Config) -> Qwen4PagedModel {
        let options = whole(false);
        Qwen4PagedModel::load(
            gpu.ctx.clone(),
            &gpu.engine,
            config,
            Arc::new(self),
            options,
        )
        .unwrap()
    }

    /// Whether a pack has `name` in 4 bits, as `KEPT` of the script says.
    fn is_packed(name: &str) -> bool {
        let kept = [
            "mlp.gate.",
            "shared_expert_gate.",
            "hyper_connection",
            "in_proj_a.",
            "in_proj_b.",
            "indexer.",
            "conv1d.",
            "ngram_embedding.",
        ];
        name.contains(".layers.") && !kept.iter().any(|part| name.contains(part))
    }
}

/// The largest group that divides a row, as the writer of a pack takes it.
fn group_of(cols: usize) -> Q4Group {
    let size = [64, 32, 16].into_iter().find(|g| cols.is_multiple_of(*g));
    Q4Group::new(size.unwrap()).unwrap()
}

impl Qwen4Source for Changed {
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.base.shape(&(self.rename)(name))
    }

    fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
        let mut values = self.base.tensor(&(self.rename)(name))?;
        (self.change)(name, &mut values);
        Ok(values)
    }

    fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
        let cols = self.shape(name).unwrap()[1];
        Ok(self.tensor(name)?[first * cols..(first + count) * cols].to_vec())
    }

    fn q4_rows(&self, name: &str, first: usize, rows: usize) -> Result<Option<Q4Rows>, Qwen4Error> {
        let shape = self.shape(name).unwrap();
        if self.bits != 4 || shape.len() != 2 || !Self::is_packed(name) {
            return Ok(None);
        }
        let (cols, group) = (shape[1], group_of(shape[1]));
        let words = q4::quantize_rows(&self.rows(name, first, rows)?, rows, cols, group).unwrap();
        let group = group.size();
        Ok(Some(Q4Rows {
            words,
            rows,
            cols,
            group,
        }))
    }

    fn q8_rows(&self, name: &str, first: usize, rows: usize) -> Result<Option<Q8Rows>, Qwen4Error> {
        let shape = self.shape(name).unwrap();
        if self.bits != 8 || shape.len() != 2 || !Self::is_packed(name) {
            return Ok(None);
        }
        let cols = shape[1];
        let words = q8::quantize_rows(&self.rows(name, first, rows)?, rows, cols).unwrap();
        Ok(Some(Q8Rows { words, rows, cols }))
    }

    fn expert(&self, layer: usize, expert: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
        self.base.expert(layer, expert)
    }

    fn raw_experts(&self) -> Option<RawExperts> {
        let entry_bytes = ExpertEncoding::Q4 { group: 64 }.slot_bytes(64, 64);
        (self.bits == 4).then_some(RawExperts {
            group: 64,
            entry_bytes,
        })
    }

    fn expert_raw(&self, layer: usize, expert: usize, buf: &mut [u8]) -> Result<(), Qwen4Error> {
        let (gate_up, down) = self.expert(layer, expert)?;
        let (gate, up) = gate_up.split_at(gate_up.len() / 2);
        let section = ExpertEncoding::q4_section_bytes(64, 64, 64);
        for (out, part) in buf.chunks_mut(section).zip([gate, up, &down]) {
            let words = q4::quantize_rows(part, 64, 64, group_of(64)).unwrap();
            let bytes: &[u8] = bytemuck::cast_slice(&words);
            out[..bytes.len()].copy_from_slice(bytes);
        }
        Ok(())
    }
}

/// Room for the whole texts, with weights in f32 or f16.
fn whole(f16_weights: bool) -> Qwen4PagedOptions {
    Qwen4PagedOptions {
        f16_weights,
        positions: TOKENS,
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn the_reduced_model_gives_what_the_reference_gives() {
    let Some(dir) = fixture() else {
        return;
    };
    let (gpu, want) = (common::gpu(), expected(&dir));
    for f16 in [false, true] {
        let model = load(&gpu, &dir, whole(f16)).unwrap();
        on_each_product(&gpu, |products, bound| {
            // Token by token as far as into the second page.
            for (n, chunk) in [(TOKENS, TOKENS), (TOKENS, 33), (PAGE + 6, 1)] {
                let got = logits(&gpu, &model, &want.ids[0][..n], chunk);
                let label = format!("f16 weights {f16}, {products}, {n} by {chunk}");
                assert_near(&label, &got, &want.logits[0][..n * VOCAB], bound);
            }
        });
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn the_bytes_of_the_weights_are_known_before_they_are_loaded() {
    let Some(dir) = fixture() else {
        return;
    };
    let (gpu, config) = (common::gpu(), config(&dir));
    let short = config.dense_tokens();
    for (bits, f16_weights, positions) in [
        (0, false, TOKENS),
        (0, true, TOKENS),
        (0, true, short),
        (4, true, TOKENS),
        (8, true, TOKENS),
    ] {
        if bits == 8 && !gpu.engine.q8_available(&gpu.ctx) {
            continue;
        }
        let source = Arc::new(Changed {
            bits,
            ..Changed::new(&dir)
        });
        let options = Qwen4PagedOptions {
            f16_weights,
            positions,
        };
        let said = Qwen4PagedModel::weight_bytes(&config, source.as_ref(), options).unwrap();
        let before = gpu.ctx.memory().live_bytes();
        let (ctx, config) = (gpu.ctx.clone(), config.clone());
        let model = Qwen4PagedModel::load(ctx, &gpu.engine, config, source, options).unwrap();
        let held = gpu.ctx.memory().live_bytes() - before;
        drop(model);
        println!("{bits} bits, f16 {f16_weights}, {positions} positions: {said} said, {held} held");
        // The model also holds the sizes that kernels read, a few bytes each.
        assert!(held.abs_diff(said) < said / 500, "{said} said, {held} held");
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn texts_side_by_side_and_from_kept_places_give_what_the_reference_gives() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    let model = load(&gpu, &dir, whole(false)).unwrap();
    side_by_side_and_from_kept_places(&gpu, &model, &expected(&dir), "Qwen4");
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn a_step_gives_the_last_row_or_none_as_its_parts_ask() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    let model = load(&gpu, &dir, whole(false)).unwrap();
    the_last_row_or_none_as_asked(&gpu, &model, &expected(&dir), "Qwen4");
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn a_model_for_short_texts_has_no_indexer_and_gives_the_same() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    let positions = config(&dir).dense_tokens();
    let options = Qwen4PagedOptions {
        f16_weights: false,
        positions,
    };
    let (want, model) = (expected(&dir), load(&gpu, &dir, options).unwrap());
    let shapes = model.layer_shapes().unwrap();
    assert!(shapes.iter().all(|shape| shape.page_aux_f32 == 0));
    // The cache takes no longer sequence than the model was loaded for.
    assert_eq!(cache(&gpu, &model, DType::FP32).limits().context, positions);
    let got = logits(&gpu, &model, &want.ids[0][..positions], 20);
    let label = format!("{positions} tokens without an indexer");
    assert_near(
        &label,
        &got,
        &want.logits[0][..positions * VOCAB],
        F32_BOUND,
    );
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn weights_in_4_bits_give_what_the_reference_gives_for_the_decoded_ones() {
    let Some(dir) = fixture() else {
        return;
    };
    let (gpu, want) = (common::gpu(), expected(&dir));
    let packed = Changed {
        bits: 4,
        ..Changed::new(&dir)
    };
    let model = packed.load(&gpu, config(&dir));
    on_each_product(&gpu, |products, bound| {
        let got = logits(&gpu, &model, &want.ids[0], 40);
        assert_near(&format!("4 bits, {products}"), &got, &want.logits_q4, bound);
    });
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn weights_in_8_bits_give_what_the_decoded_ones_give() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    if !gpu.engine.q8_available(&gpu.ctx) {
        eprintln!("skipped: this device has no 8-bit kernel");
        return;
    }
    gpu.engine.set_coop_routed(false);
    // A sidecar gives the decoded values where it is asked for values.
    let source = |bits: usize| {
        let shapes = DirSource::open(&dir).unwrap();
        let change = move |name: &str, values: &mut Vec<f32>| {
            let shape = shapes.shape(name).unwrap();
            let (&[rows, cols], true) = (&shape[..], Changed::is_packed(name)) else {
                return;
            };
            let words = q8::quantize_rows(values, rows, cols).unwrap();
            let by_input = q8::dequantize(&words, cols, rows);
            for (i, value) in values.iter_mut().enumerate() {
                *value = by_input[(i % cols) * rows + i / cols];
            }
        };
        let change = Box::new(change);
        Changed {
            bits,
            change,
            ..Changed::new(&dir)
        }
    };
    let ids = &expected(&dir).ids[0][..90];
    let want = logits(&gpu, &source(0).load(&gpu, config(&dir)), ids, 90);
    let want: Vec<f64> = want.into_iter().map(f64::from).collect();
    let got = logits(&gpu, &source(8).load(&gpu, config(&dir)), ids, 90);
    assert_near("8 bits", &got, &want, F32_BOUND);
}

/// The reference has n-grams of up to 3 tokens. The same table serves those of 2 with twice
/// the heads; a step then looks back at one token, not two.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn n_grams_of_two_tokens_go_on_from_one_step_to_the_next() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    let config = Qwen4Config {
        ngram_size: 2,
        heads_per_ngram: 16,
        ..config(&dir)
    };
    let model = Changed::new(&dir).load(&gpu, config);
    let ids = &expected(&dir).ids[0][..40];
    let whole = logits(&gpu, &model, ids, 40).into_iter().map(f64::from);
    let whole: Vec<f64> = whole.collect();
    assert_near(
        "n-grams of 2",
        &logits(&gpu, &model, ids, 1),
        &whole,
        F32_BOUND,
    );
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn a_token_outside_the_vocabulary_is_refused() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    let model = load(&gpu, &dir, whole(true)).unwrap();
    let mut cache = cache(&gpu, &model, DType::FP32);
    let ids = [1, VOCAB as u32];
    let mut sequence = cache.begin(&gpu.engine, &ids, 2).unwrap().sequence;
    let mut parts = [Part {
        sequence: &mut sequence,
        ids: &ids,
        logits: Wanted::Last,
    }];
    let refused = cache.run(&model, &gpu.engine, &mut parts);
    let err = refused.expect_err("there is no token 300");
    assert!(err.contains("outside vocabulary"), "{err}");
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn a_tied_head_is_the_token_table() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    let tied = Qwen4Config {
        tie_word_embeddings: true,
        ..config(&dir)
    };
    let named = Changed {
        rename: |name| name.replace("lm_head", "model.embed_tokens"),
        ..Changed::new(&dir)
    };
    let ids = [5, 6, 7, 8];
    let want = logits(&gpu, &named.load(&gpu, config(&dir)), &ids, 4);
    let got = logits(&gpu, &Changed::new(&dir).load(&gpu, tied), &ids, 4);
    assert_eq!(got, want);
}

/// A token whose hidden state is not a number spoils the logits of every later token also
/// where only the indexer decides whether they see it: the model is one attention layer,
/// so nothing else hands the value on. One conversation by itself ends at that token.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn a_value_that_is_no_number_is_chosen_by_the_indexer() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    let mut ids = expected(&dir).ids[1].clone();
    ids.iter_mut().filter(|id| **id == 7).for_each(|id| *id = 8);
    ids[90] = 7;
    let spoiled = || Changed {
        change: Box::new(|name, values| {
            if name == "model.embed_tokens.weight" {
                values[7 * 64..8 * 64].fill(f32::NAN);
            }
        }),
        rename: |name| name.replace("layers.0.", "layers.2."),
        ..Changed::new(&dir)
    };
    let one_layer = Qwen4Config {
        layers: 1,
        layer_kinds: vec![Qwen4LayerKind::Attention],
        ple_layer_ids: Vec::new(),
        ..config(&dir)
    };
    let model = spoiled().load(&gpu, one_layer.clone());
    let got = logits(&gpu, &model, &ids, 50);
    let spoiled_values = |row: &[f32]| row.iter().filter(|v| v.is_nan()).count();
    let got: Vec<usize> = got.chunks(VOCAB).map(spoiled_values).collect();
    let want: Vec<usize> = (0..TOKENS)
        .map(|place| if place < 90 { 0 } else { VOCAB })
        .collect();
    assert_eq!(got, want);

    let options = Qwen4Options {
        f16_weights: false,
        positions: TOKENS,
        ..Qwen4Options::default()
    };
    let mut model = Qwen4Model::build(&gpu.ctx, one_layer, Arc::new(spoiled()), options).unwrap();
    let refused = ids.iter().enumerate().find_map(|(place, &id)| {
        let error = model.step(&gpu.ctx, &gpu.engine, id).err()?;
        Some((place, error.0))
    });
    assert_eq!(refused, Some((90, "a router logit is NaN".to_string())));
}

/// A model around another that hands on what every model must say, and the states.
struct Wrapped(Qwen4PagedModel);

impl PagedModel for Wrapped {
    fn device(&self) -> &Arc<WgpuContext> {
        self.0.device()
    }

    fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
        self.0.layer_shapes()
    }

    fn state_shapes(&self) -> Vec<StateShape> {
        self.0.state_shapes()
    }

    fn forward_step(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        outputs: &[u32],
    ) -> Result<Tensor, String> {
        self.0.forward_step(engine, ids, step, outputs)
    }
}

/// The words before a text are the n-gram layer's own affair: no wrapper can forget them.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn a_wrapper_that_says_no_more_than_it_must_gives_the_same() {
    let Some(dir) = fixture() else {
        return;
    };
    let (gpu, want) = (common::gpu(), expected(&dir));
    gpu.engine.set_coop_routed(false);
    let model = Wrapped(load(&gpu, &dir, whole(false)).unwrap());
    let got = logits(&gpu, &model, &want.ids[0], 33);
    assert_near("wrapped", &got, &want.logits[0], F32_BOUND);
}

/// A model for short texts has no indexer, so it refuses a longer one itself: a wrapper
/// does not have to say how long a text may become.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn a_step_past_the_positions_of_a_model_is_refused_by_the_model() {
    let Some(dir) = fixture() else {
        return;
    };
    let (gpu, want) = (common::gpu(), expected(&dir));
    let positions = config(&dir).dense_tokens();
    let options = Qwen4PagedOptions {
        f16_weights: false,
        positions,
    };
    let model = Wrapped(load(&gpu, &dir, options).unwrap());
    let mut cache = cache(&gpu, &model, DType::FP32);
    let ids = &want.ids[0][..=positions];
    // Where a text run in `steps` is refused, and why.
    let mut refusal = |steps: &[usize]| {
        let mut sequence = cache.begin(&gpu.engine, ids, ids.len()).unwrap().sequence;
        let mut ids = ids;
        for &rows in steps {
            let (now, later) = ids.split_at(rows);
            let mut parts = [Part {
                sequence: &mut sequence,
                ids: now,
                logits: Wanted::Last,
            }];
            if let Err(error) = cache.run(&model, &gpu.engine, &mut parts) {
                cache.finish(sequence);
                return Some((positions + 1 - ids.len(), error));
            }
            cache.advance(&mut sequence, now).unwrap();
            ids = later;
        }
        cache.finish(sequence);
        None
    };
    assert_eq!(refusal(&[positions]), None);
    // One token more, after the others and with them.
    for (steps, place) in [(vec![positions, 1], positions), (vec![positions + 1], 0)] {
        let (at, error) = refusal(&steps).expect("a token past the last position");
        assert_eq!(at, place, "{error}");
        assert!(error.contains("loaded for 67 positions"), "{error}");
    }
}

/// Weights in 8 bits need a kernel of their own. Where a device refuses it, so does the
/// load, before it reads one.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn weights_in_8_bits_are_refused_where_their_kernel_is() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    let sealed = Sealed {
        in_8_bits: true,
        ..Sealed::new(&dir)
    };
    // The engine asks once, here a device that allows one thread in a workgroup.
    let mut narrow = pollster::block_on(WgpuContext::new());
    let limits = wgpu::Limits {
        max_compute_invocations_per_workgroup: 1,
        ..wgpu::Limits::downlevel_defaults()
    };
    let (device, queue) =
        pollster::block_on(narrow.adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))
        .unwrap();
    (narrow.device, narrow.queue) = (Arc::new(device), Arc::new(queue));
    assert!(!gpu.engine.q8_available(&narrow));
    let (ctx, source) = (gpu.ctx.clone(), Arc::new(sealed));
    let model = Qwen4PagedModel::load(ctx, &gpu.engine, config(&dir), source, whole(false));
    let error = model.err().expect("nothing can be read").0;
    assert!(error.contains("in 8 bits"), "{error}");
}

/// A checkpoint whose tensors can be named and measured but not read.
struct Sealed {
    base: DirSource,
    shapes: Shapes,
    /// Bytes of an expert that a pack would have in 4 bits, or 0.
    entry_bytes: usize,
    /// Whether the matrices of a sidecar are there.
    in_8_bits: bool,
}

/// What becomes of the shape of a tensor, by its name.
type Shapes = fn(&str, Vec<usize>) -> Option<Vec<usize>>;

impl Sealed {
    fn new(dir: &Path) -> Self {
        Self {
            base: DirSource::open(dir).unwrap(),
            shapes: |_, shape| Some(shape),
            entry_bytes: 0,
            in_8_bits: false,
        }
    }
}

impl Qwen4Source for Sealed {
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        (self.shapes)(name, self.base.shape(name)?)
    }

    fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
        Err(Qwen4Error(format!("{name} was read")))
    }

    fn rows(&self, name: &str, _: usize, _: usize) -> Result<Vec<f32>, Qwen4Error> {
        self.tensor(name)
    }

    fn q8_rows(&self, name: &str, _: usize, rows: usize) -> Result<Option<Q8Rows>, Qwen4Error> {
        match self.shape(name) {
            Some(shape) if self.in_8_bits && shape.len() == 2 && Changed::is_packed(name) => {
                let (words, cols) = (Vec::new(), shape[1]);
                if rows > 0 {
                    return Err(Qwen4Error(format!("{name} was read")));
                }
                Ok(Some(Q8Rows { words, rows, cols }))
            }
            _ => Ok(None),
        }
    }

    fn expert(&self, _: usize, _: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
        Err(Qwen4Error("an expert was read".to_string()))
    }

    fn raw_experts(&self) -> Option<RawExperts> {
        let entry_bytes = self.entry_bytes;
        (entry_bytes > 0).then_some(RawExperts {
            group: 64,
            entry_bytes,
        })
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn what_a_step_does_not_do_is_refused_before_a_weight_is_read() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    let refusal = |set: fn(&mut Qwen4Config), positions: usize, shapes: Shapes, entry: usize| {
        let mut config = config(&dir);
        set(&mut config);
        let source = Arc::new(Sealed {
            shapes,
            entry_bytes: entry,
            ..Sealed::new(&dir)
        });
        let options = Qwen4PagedOptions {
            f16_weights: true,
            positions,
        };
        let (ctx, engine) = (gpu.ctx.clone(), &gpu.engine);
        let model = Qwen4PagedModel::load(ctx, engine, config, source, options);
        model.err().expect("nothing can be read").0
    };
    let all: Shapes = |_, shape| Some(shape);
    let says = |error: String, what: &str| assert!(error.contains(what), "{what}: {error}");
    // Nothing to refuse: the first weight is read.
    says(refusal(|_| (), 300, all, 0), "was read");
    says(refusal(|_| (), 0, all, 0), "sequences of 0 positions");
    says(refusal(|_| (), 4097, all, 0), "made for 1 to 4096");
    says(
        refusal(|c| c.ngram_size = 4, 300, all, 0),
        "knows the last 2 tokens",
    );
    says(
        refusal(|c| c.indexer.heads = 99, 300, all, 0),
        "99 indexer heads",
    );
    says(
        refusal(|c| c.ple_conv_taps = 99, 300, all, 0),
        "convolution",
    );
    says(refusal(|c| c.linear_key_dim = 7, 300, all, 0), "key");
    says(
        refusal(|c| c.head_dim = 1024, 300, all, 0),
        "attention over pages",
    );
    says(refusal(|c| c.top_k = 0, 300, all, 0), "experts");
    says(
        refusal(|c| c.indexer.group = 3, 300, all, 0),
        "whole groups",
    );
    says(refusal(|_| (), 300, all, 5), "takes 5 bytes");
    let gone: Shapes = |name, shape| (name != "model.layers.4.mlp.gate.weight").then_some(shape);
    says(
        refusal(|_| (), 300, gone, 0),
        "model.layers.4.mlp.gate.weight is missing",
    );
    let turned: Shapes = |name, mut shape| {
        if name == "model.layers.0.linear_attn.out_proj.weight" {
            shape[0] += 1;
        }
        Some(shape)
    };
    says(
        refusal(|_| (), 300, turned, 0),
        "out_proj.weight is [65, 64], not [64, 64]",
    );
    let index: Shapes = |name, shape| (!name.contains("indexer.q_layernorm")).then_some(shape);
    says(
        refusal(|_| (), 300, index, 0),
        "indexer.q_layernorm.weight is missing",
    );
    let narrow: Shapes = |name, mut shape| {
        if name.contains(".shared_expert.") {
            let width = shape.iter_mut().find(|n| **n == 128);
            *width.unwrap() = 126;
        }
        Some(shape)
    };
    says(
        refusal(|c| c.shared_inter = 126, 300, narrow, 0),
        "inter 126 must be multiples of 4",
    );
    // A model for short texts needs no indexer.
    says(refusal(|_| (), 67, index, 0), "was read");
}

/// A step writes its states beside those that it reads, so until it is taken in it can run
/// again: after a refusal of memory, and after an overflow of f16.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn a_step_that_runs_again_gives_the_same_bits() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    let (want, model) = (expected(&dir), load(&gpu, &dir, whole(false)).unwrap());
    let ids = &want.ids[0];
    // Within a page, over the end of one, and with the indexer from token 67 on.
    for (from, to) in [(10, 20), (60, 75), (120, 140), (201, 202)] {
        let mut cache = cache(&gpu, &model, DType::FP32);
        let mut sequence = cache.begin(&gpu.engine, ids, TOKENS).unwrap().sequence;
        let mut run = |range: Range<usize>, times: usize| {
            let logits: Vec<Vec<f32>> = (0..times)
                .map(|_| {
                    let mut parts = [Part {
                        sequence: &mut sequence,
                        ids: &ids[range.clone()],
                        logits: Wanted::All,
                    }];
                    let out = cache.run(&model, &gpu.engine, &mut parts).unwrap().unwrap();
                    pollster::block_on(out.data.to_vec(&gpu.ctx)).unwrap()
                })
                .collect();
            cache.advance(&mut sequence, &ids[range.clone()]).unwrap();
            let want = &want.logits[0][range.start * VOCAB..range.end * VOCAB];
            for (time, logits) in logits.iter().enumerate() {
                assert_near(&format!("{range:?}, time {time}"), logits, want, F32_BOUND);
            }
            assert!(logits.windows(2).all(|two| two[0] == two[1]), "{range:?}");
        };
        run(0..from, 1);
        run(from..to, 3);
        run(to..to + 20, 1);
    }
}
