//! The three texts that a reference script writes for a reduced model of the library, and
//! the ways to run them over a cache in pages.

#![allow(dead_code)]

use crate::common::Gpu;
use crate::support;
use ferrotensor_backend::DType;
use ferrotensor_graph::paged::{CacheLimits, Conversations, PagedModel, Part, Sequence, Wanted};
use safetensors::SafeTensors;
use std::path::Path;

/// Tokens of a text.
pub const TOKENS: usize = 300;
/// The vocabulary of the reduced models.
pub const VOCAB: usize = 300;

/// What the script wrote for a reduced model.
pub struct Expected {
    /// Three texts. The second has nothing in common with the first, and the third starts
    /// like the first.
    pub ids: Vec<Vec<u32>>,
    /// The logits of every token of each, `[tokens, VOCAB]`.
    pub logits: Vec<Vec<f64>>,
    /// The same with every key and value rounded to f16.
    pub logits_f16_cache: Vec<Vec<f64>>,
    /// Those of the first text with the weights that 4 bits decode to.
    pub logits_q4: Vec<f64>,
}

impl Expected {
    /// The tokens with which the first and the third text start.
    pub fn shared(&self) -> usize {
        let both = self.ids[0].iter().zip(&self.ids[2]);
        both.take_while(|(a, b)| a == b).count()
    }
}

pub fn expected(dir: &Path) -> Expected {
    let bytes = std::fs::read(dir.join("expected.safetensors")).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let words = |name: &str| {
        file.tensor(name)
            .unwrap()
            .data()
            .as_chunks::<8>()
            .0
            .to_vec()
    };
    let values =
        |name: &str| -> Vec<f64> { words(name).into_iter().map(f64::from_le_bytes).collect() };
    let ids = words("ids").into_iter().map(i64::from_le_bytes);
    let ids: Vec<u32> = ids.map(|id| id as u32).collect();
    let texts = |name: &str| -> Vec<Vec<f64>> {
        let all = values(name);
        all.chunks(TOKENS * VOCAB).map(<[f64]>::to_vec).collect()
    };
    Expected {
        ids: ids.chunks(TOKENS).map(<[u32]>::to_vec).collect(),
        logits: texts("logits"),
        logits_f16_cache: texts("logits_f16_cache"),
        logits_q4: values("logits_q4"),
    }
}

pub fn cache(gpu: &Gpu, model: &dyn PagedModel, dtype: DType) -> Conversations {
    let limits = CacheLimits {
        bytes: 64 << 20,
        context: TOKENS,
        chunk: TOKENS,
        dtype,
        max_states: None,
    };
    Conversations::new(model, &gpu.engine, limits).unwrap()
}

/// The logits of every token of `ids`, run in steps of `chunk`.
pub fn logits(gpu: &Gpu, model: &dyn PagedModel, ids: &[u32], chunk: usize) -> Vec<f32> {
    let mut cache = cache(gpu, model, DType::FP32);
    let mut sequence = cache.begin(&gpu.engine, ids, ids.len()).unwrap().sequence;
    let mut all = Vec::new();
    for ids in ids.chunks(chunk) {
        let mut parts = [Part {
            sequence: &mut sequence,
            ids,
            logits: Wanted::All,
        }];
        let logits = cache.run(model, &gpu.engine, &mut parts).unwrap().unwrap();
        all.extend(pollster::block_on(logits.data.to_vec(&gpu.ctx)).unwrap());
        cache.advance(&mut sequence, ids).unwrap();
    }
    all
}

/// The largest error of `got` over the largest value of `want`, which is less than `bound`.
pub fn assert_near(label: &str, got: &[f32], want: &[f64], bound: f64) {
    let rel = support::max_rel_diff_f64(got, want, 1e-12);
    eprintln!("{label}: rel {rel:.2e}, bound {bound:.2e}");
    assert!(rel < bound, "{label}: rel {rel:.2e} >= {bound:.2e}");
}

/// The largest error on the f32 kernels, over the largest logit. The library in f32 is up
/// to 1.6e-6 off its own f64 logits for these models.
pub const F32_BOUND: f64 = 1e-5;

/// The same with products of f16-rounded operands, as for the other families. The library
/// moves by up to 6.6e-4 when it rounds them.
pub const F16_BOUND: f64 = 5e-3;

/// Runs `test` on the f32 kernels, and where the device has cooperative matrices again on
/// those, each time with the bound that holds there.
pub fn on_each_product(gpu: &Gpu, test: impl Fn(&str, f64)) {
    gpu.engine.enable_inference_coop_quant();
    let cooperative = gpu.engine.coop_matmul_active();
    gpu.engine.set_coop_routed(false);
    test("f32 products", F32_BOUND);
    if cooperative {
        gpu.engine.set_coop_routed(true);
        test("f16 cooperative products", F16_BOUND);
    }
    // For the next model.
    gpu.engine.set_coop_routed(cooperative);
}

/// A cache with texts of the script in it, held to the reference.
struct Talks<'a> {
    gpu: &'a Gpu,
    model: &'a dyn PagedModel,
    ids: &'a [Vec<u32>],
    want: &'a [Vec<f64>],
    cache: Conversations,
    label: String,
    bound: f64,
}

impl Talks<'_> {
    /// Starts the text `text`, of which the cache has the first `kept` tokens.
    fn begin(&mut self, text: usize, kept: usize) -> Sequence {
        let ids = &self.ids[text];
        let begin = self.cache.begin(&self.gpu.engine, ids, TOKENS).unwrap();
        assert_eq!(begin.sequence.len(), kept, "{}, text {text}", self.label);
        begin.sequence
    }

    /// Runs the next tokens of each text of `parts` in one step, as many as its number
    /// says, and holds all their logits to the reference.
    fn step(&mut self, parts: &mut [(usize, &mut Sequence, usize)]) {
        let ids: Vec<&[u32]> = parts
            .iter()
            .map(|(text, sequence, rows)| &self.ids[*text][sequence.len()..][..*rows])
            .collect();
        let mut run: Vec<Part<'_>> = parts
            .iter_mut()
            .zip(&ids)
            .map(|((_, sequence, _), ids)| Part {
                sequence,
                ids,
                logits: Wanted::All,
            })
            .collect();
        let engine = &self.gpu.engine;
        let out = self.cache.run(self.model, engine, &mut run).unwrap();
        let got = pollster::block_on(out.unwrap().data.to_vec(&self.gpu.ctx)).unwrap();
        let mut rows = got.chunks(VOCAB);
        for (part, ((text, sequence, _), ids)) in parts.iter_mut().zip(&ids).enumerate() {
            let (from, to) = (sequence.len(), sequence.len() + ids.len());
            let label = format!("{}, part {part}, text {text} {from}..{to}", self.label);
            let got: Vec<f32> = rows.by_ref().take(ids.len()).flatten().copied().collect();
            let want = &self.want[*text][from * VOCAB..to * VOCAB];
            assert_near(&label, &got, want, self.bound);
            self.cache.advance(sequence, ids).unwrap();
        }
    }
}

/// Two texts and a third one that starts like the first, in unequal parts, with the next
/// turn of a kept text and from the place where the third left the first.
pub fn side_by_side_and_from_kept_places(
    gpu: &Gpu,
    model: &dyn PagedModel,
    want: &Expected,
    label: &str,
) {
    let shared = want.shared();
    let stateful = !model.state_shapes().is_empty();
    for (dtype, logits, bound) in [
        (DType::FP32, &want.logits, F32_BOUND),
        // A key between two f16 can go to the other one here than in f64.
        (DType::FP16, &want.logits_f16_cache, 5e-5),
    ] {
        let mut talks = Talks {
            gpu,
            model,
            ids: &want.ids,
            want: logits,
            cache: cache(gpu, model, dtype),
            label: format!("{label}, {dtype:?} cache"),
            bound,
        };
        let (mut a, mut b) = (talks.begin(0, 0), talks.begin(1, 0));
        // Unequal parts, the texts in the other order, one token each, and each alone.
        talks.step(&mut [(0, &mut a, 100), (1, &mut b, 1)]);
        talks.step(&mut [(1, &mut b, 50), (0, &mut a, 1)]);
        talks.step(&mut [(0, &mut a, 1), (1, &mut b, 1)]);
        talks.step(&mut [(1, &mut b, 60)]);
        talks.step(&mut [(0, &mut a, 99)]);
        // The next turn of the first text goes on after its 201 tokens, that of the second
        // after 202. An indexer takes 4 tokens at a time, so the kept states hold a part of
        // such a group; at 200 they would hold none.
        talks.cache.keep(&gpu.engine, &a);
        talks.cache.finish(a);
        let mut a = talks.begin(0, 201);
        // A state cannot go back to where the third text parts from the first, so that
        // one starts anew and leaves a state there.
        let mut c = talks.begin(2, if stateful { 0 } else { shared });
        if stateful {
            talks.step(&mut [(0, &mut a, 50), (1, &mut b, 90), (2, &mut c, shared)]);
        } else {
            talks.step(&mut [(0, &mut a, 50), (1, &mut b, 90)]);
        }
        talks.cache.keep_branch(&gpu.engine, &c);
        talks.cache.keep(&gpu.engine, &b);
        talks.cache.finish(b);
        talks.step(&mut [(2, &mut c, 30), (0, &mut a, 49)]);
        talks.cache.finish(a);
        let (mut b, mut d) = (talks.begin(1, 202), talks.begin(2, shared));
        // To the end of every text.
        talks.step(&mut [
            (1, &mut b, TOKENS - 202),
            (2, &mut d, TOKENS - shared),
            (2, &mut c, TOKENS - shared - 30),
        ]);
    }
}

/// Steps whose parts ask for the logits of their last row or of none.
pub fn the_last_row_or_none_as_asked(
    gpu: &Gpu,
    model: &dyn PagedModel,
    want: &Expected,
    label: &str,
) {
    let mut cache = cache(gpu, model, DType::FP32);
    let [mut a, mut b] = [0, 1].map(|text| {
        let begin = cache.begin(&gpu.engine, &want.ids[text], TOKENS);
        begin.unwrap().sequence
    });
    // The tokens of each text in a step, and whether it asks for its last row. A step
    // without any gives nothing, before the first token and between two others.
    for [of_a, of_b] in [
        [(0, true), (0, false)],
        [(50, false), (20, false)],
        [(1, false), (30, true)],
        [(0, true), (0, true)],
        [(0, true), (7, true)],
        [(40, true), (1, true)],
    ] {
        let (mut parts, mut last) = (Vec::new(), Vec::new());
        for (text, sequence, (rows, asks)) in [(0, &mut a, of_a), (1, &mut b, of_b)] {
            let end = sequence.len() + rows;
            if asks && rows > 0 {
                last.extend_from_slice(&want.logits[text][(end - 1) * VOCAB..end * VOCAB]);
            }
            parts.push(Part {
                ids: &want.ids[text][sequence.len()..end],
                sequence,
                logits: if asks { Wanted::Last } else { Wanted::None },
            });
        }
        let out = cache.run(model, &gpu.engine, &mut parts).unwrap();
        for part in parts {
            cache.advance(part.sequence, part.ids).unwrap();
        }
        assert_eq!(out.is_some(), !last.is_empty());
        if let Some(out) = out {
            let got = pollster::block_on(out.data.to_vec(&gpu.ctx)).unwrap();
            let label = format!("{label}, {of_a:?} and {of_b:?}");
            assert_near(&label, &got, &last, F32_BOUND);
        }
    }
}
