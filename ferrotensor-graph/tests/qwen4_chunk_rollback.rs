//! Self-contained GPU test reaching the recurrent-state rollback in
//! `Qwen4Model::prefill_chunked` and `advance_chunked` (`chunk.rs`).
//!
//! Uses an in-memory 2-layer `Qwen4Source` (layer 0 Gated DeltaNet + PLE,
//! layer 1 QSA indexed attention) with Q8 projections on layer 1 and a large
//! layer-1 hyper-connection norm weight (`2.0e5`) so multi-row cooperative
//! matrix staging overflows `f16` while `f32` stays finite.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

#[path = "../../ferrotensor-backend/tests/support/mod.rs"]
mod support;

use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::qwen4::{
    required_tensors, ChunkEvent, ChunkStep, MtpChainOptions, Qwen4Error, Qwen4Model, Qwen4Options,
    Qwen4Source,
};
use ferrotensor_loader::q4pack::Q4Rows;
use ferrotensor_loader::q8side::Q8Rows;
use ferrotensor_loader::qwen4_config::Qwen4Config;
use std::collections::HashMap;
use std::sync::Arc;

const HIDDEN: usize = 128;
const STREAMS: usize = 2;
const TOTAL: usize = HIDDEN * STREAMS;
const LOWRANK: usize = 16;
const HEADS: usize = 1;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 64;
const EXPERTS: usize = 8;
const TOP_K: usize = 2;
const MOE_INTER: usize = 16;
const SHARED_INTER: usize = 16;
const LIN_KH: usize = 2;
const LIN_VH: usize = 2;
const LIN_KD: usize = 16;
const LIN_VD: usize = 16;
const LIN_TAPS: usize = 4;
const VOCAB: usize = 64;
const PLE_DIM: usize = 32;
const HEADS_PER_NGRAM: usize = 8;
const PLE_TAPS: usize = 4;
const IX_HEADS: usize = 1;
const IX_DIM: usize = 64;

fn det_values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn synthetic_config(mtp_layers: usize) -> Qwen4Config {
    let text = format!(
        r#"{{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "text_config": {{
                "bos_token_id": 1,
                "eos_token_id": 1,
                "full_attention_interval": 2,
                "hc_count": {STREAMS},
                "hc_lowrank": {LOWRANK},
                "head_dim": {HEAD_DIM},
                "heads_per_ngram": {HEADS_PER_NGRAM},
                "hidden_size": {HIDDEN},
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "indexer_head_dim": {IX_DIM},
                "indexer_kv_heads": 1,
                "indexer_n_heads": {IX_HEADS},
                "layer_types": ["linear_attention", "indexed_attention"],
                "linear_conv_kernel_dim": {LIN_TAPS},
                "linear_key_head_dim": {LIN_KD},
                "linear_num_key_heads": {LIN_KH},
                "linear_num_value_heads": {LIN_VH},
                "linear_value_head_dim": {LIN_VD},
                "make_ngram_vocab_size_divisible_by": 512,
                "max_position_embeddings": 256,
                "moe_intermediate_size": {MOE_INTER},
                "mtp_num_hidden_layers": {mtp_layers},
                "ngram_size": 3,
                "ngram_vocab_size_base": 64,
                "norm_topk_prob": true,
                "num_attention_heads": {HEADS},
                "num_experts": {EXPERTS},
                "num_experts_per_tok": {TOP_K},
                "num_hidden_layers": 2,
                "num_key_value_heads": {KV_HEADS},
                "partial_rotary_factor": 0.5,
                "ple_conv_kernel_size": {PLE_TAPS},
                "ple_embed_dim": {PLE_DIM},
                "ple_layer_ids": [1],
                "rms_norm_eps": 1e-5,
                "rope_parameters": {{
                    "partial_rotary_factor": 0.5,
                    "rope_theta": 10000.0
                }},
                "shared_expert_intermediate_size": {SHARED_INTER},
                "split_ngram_parts": 1,
                "tie_word_embeddings": false,
                "vocab_size": {VOCAB}
            }}
        }}"#
    );
    Qwen4Config::from_json(&text).expect("synthetic config")
}

struct SyntheticQwen4Source {
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
    experts: HashMap<(usize, usize), (Vec<f32>, Vec<f32>)>,
    q8_names: Vec<String>,
}

struct TensorBuilder {
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
    seed: u64,
}

impl TensorBuilder {
    fn new() -> Self {
        Self {
            tensors: HashMap::new(),
            seed: 10,
        }
    }

    fn add(&mut self, name: String, shape: Vec<usize>, scale: f32) {
        let n: usize = shape.iter().product();
        self.seed += 1;
        self.tensors
            .insert(name, (shape, det_values(n, self.seed, scale)));
    }

    fn add_const(&mut self, name: String, shape: Vec<usize>, val: f32) {
        let n: usize = shape.iter().product();
        self.tensors.insert(name, (shape, vec![val; n]));
    }

    fn add_hc(&mut self, prefix: &str, inject: bool, norm_val: f32) {
        self.add_const(format!("{prefix}.hc_norm.weight"), vec![TOTAL], norm_val);
        self.add(
            format!("{prefix}.input_mix_weight_down.weight"),
            vec![LOWRANK, TOTAL],
            0.05,
        );
        self.add(
            format!("{prefix}.input_mix_weight_up.weight"),
            vec![TOTAL, LOWRANK],
            0.05,
        );
        if inject {
            self.add(
                format!("{prefix}.block_inject_weight.weight"),
                vec![STREAMS, TOTAL],
                0.05,
            );
        }
    }
}

impl SyntheticQwen4Source {
    fn new(layer1_attn_hc_norm: f32, with_mtp: bool, mtp_nan_weight: bool) -> Self {
        let mut b = TensorBuilder::new();
        b.add("model.embed_tokens.weight".into(), vec![VOCAB, HIDDEN], 0.2);
        b.add("lm_head.weight".into(), vec![VOCAB, HIDDEN], 0.05);

        let mut q8_names = Vec::new();
        let mut experts = HashMap::new();
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            let attn_norm = if l == 1 { layer1_attn_hc_norm } else { 0.5 };
            b.add_hc(&format!("{p}.attn_hyper_connection"), true, attn_norm);
            b.add_hc(&format!("{p}.mlp_hyper_connection"), true, 0.5);

            if l == 0 {
                // Layer 0: Gated DeltaNet + PLE
                let conv_ch = 2 * LIN_KH * LIN_KD + LIN_VH * LIN_VD;
                let v_tot = LIN_VH * LIN_VD;
                b.add(
                    format!("{p}.linear_attn.in_proj_qkv.weight"),
                    vec![conv_ch, HIDDEN],
                    0.05,
                );
                b.add(
                    format!("{p}.linear_attn.in_proj_z.weight"),
                    vec![v_tot, HIDDEN],
                    0.05,
                );
                b.add(
                    format!("{p}.linear_attn.in_proj_b.weight"),
                    vec![LIN_VH, HIDDEN],
                    0.05,
                );
                b.add(
                    format!("{p}.linear_attn.in_proj_a.weight"),
                    vec![LIN_VH, HIDDEN],
                    0.05,
                );
                b.add(
                    format!("{p}.linear_attn.out_proj.weight"),
                    vec![HIDDEN, v_tot],
                    0.05,
                );
                b.add(
                    format!("{p}.linear_attn.conv1d.weight"),
                    vec![conv_ch, 1, LIN_TAPS],
                    0.05,
                );
                b.add_const(format!("{p}.linear_attn.A_log"), vec![LIN_VH], -1.0);
                b.add_const(format!("{p}.linear_attn.dt_bias"), vec![LIN_VH], 0.1);
                b.add_const(format!("{p}.linear_attn.norm.weight"), vec![LIN_VD], 1.0);

                // PLE on layer 0 (4 heads of dim 8 -> embed_dim = 32, padded_rows <= 512)
                let ple = format!("{p}.ple");
                b.add(format!("{ple}.key_proj.weight"), vec![TOTAL, PLE_DIM], 0.05);
                b.add(
                    format!("{ple}.value_proj.weight"),
                    vec![HIDDEN, PLE_DIM],
                    0.05,
                );
                b.add_const(format!("{ple}.norm_key.weight"), vec![TOTAL], 1.0);
                b.add_const(format!("{ple}.norm_query.weight"), vec![TOTAL], 1.0);
                b.add_const(format!("{ple}.norm_conv.weight"), vec![TOTAL], 1.0);
                b.add(
                    format!("{ple}.conv1d.weight"),
                    vec![TOTAL, 1, PLE_TAPS],
                    0.05,
                );
                // Padded n-gram table: 2048 rows x 2 dims (ngram_size=3 -> 2 orders x 8 heads = 16).
                b.add(
                    format!("{ple}.ple_embedding.ngram_embedding.shard_0.weight"),
                    vec![2048, 2],
                    0.05,
                );
            } else {
                // Layer 1: QSA indexed attention; store q_proj as Q8 so multi-row
                // cooperative matmul activates from M >= 2 when coop_quant is on.
                let q_name = format!("{p}.self_attn.q_proj.weight");
                q8_names.push(q_name.clone());
                b.add(q_name, vec![HEADS * 2 * HEAD_DIM, HIDDEN], 0.05);
                b.add(
                    format!("{p}.self_attn.k_proj.weight"),
                    vec![KV_HEADS * HEAD_DIM, HIDDEN],
                    0.05,
                );
                b.add(
                    format!("{p}.self_attn.v_proj.weight"),
                    vec![KV_HEADS * HEAD_DIM, HIDDEN],
                    0.05,
                );
                b.add(
                    format!("{p}.self_attn.o_proj.weight"),
                    vec![HIDDEN, HEADS * HEAD_DIM],
                    0.05,
                );
                b.add_const(format!("{p}.self_attn.q_norm.weight"), vec![HEAD_DIM], 0.5);
                b.add_const(format!("{p}.self_attn.k_norm.weight"), vec![HEAD_DIM], 0.5);
                b.add(
                    format!("{p}.self_attn.indexer.index_qk_proj.weight"),
                    vec![(IX_HEADS + 1) * IX_DIM, HIDDEN],
                    0.05,
                );
                b.add_const(
                    format!("{p}.self_attn.indexer.q_layernorm.weight"),
                    vec![IX_DIM],
                    0.5,
                );
                b.add_const(
                    format!("{p}.self_attn.indexer.k_layernorm.weight"),
                    vec![IX_DIM],
                    0.5,
                );
            }

            b.add(format!("{p}.mlp.gate.weight"), vec![EXPERTS, HIDDEN], 0.05);
            b.add(
                format!("{p}.mlp.shared_expert_gate.weight"),
                vec![1, HIDDEN],
                0.05,
            );
            b.add(
                format!("{p}.mlp.shared_expert.gate_proj.weight"),
                vec![SHARED_INTER, HIDDEN],
                0.05,
            );
            b.add(
                format!("{p}.mlp.shared_expert.up_proj.weight"),
                vec![SHARED_INTER, HIDDEN],
                0.05,
            );
            b.add(
                format!("{p}.mlp.shared_expert.down_proj.weight"),
                vec![HIDDEN, SHARED_INTER],
                0.05,
            );
            for e in 0..EXPERTS {
                b.seed += 3;
                let gu = det_values(2 * MOE_INTER * HIDDEN, b.seed, 0.05);
                let dn = det_values(HIDDEN * MOE_INTER, b.seed + 1, 0.05);
                experts.insert((l, e), (gu, dn));
            }
        }
        b.add_hc("model.hyper_connection_mixer", false, 0.5);

        if with_mtp {
            b.add_const("mtp.pre_fc_norm_embedding.weight".into(), vec![HIDDEN], 0.5);
            b.add_const("mtp.pre_fc_norm_hidden.weight".into(), vec![TOTAL], 0.5);
            b.add("mtp.fc_embedding.weight".into(), vec![HIDDEN, HIDDEN], 0.05);
            b.add("mtp.fc_hidden.weight".into(), vec![HIDDEN, HIDDEN], 0.05);
            let m = "mtp.layers.0";
            b.add_hc(&format!("{m}.attn_hyper_connection"), true, 0.5);
            b.add_hc(&format!("{m}.mlp_hyper_connection"), true, 0.5);
            b.add(
                format!("{m}.self_attn.q_proj.weight"),
                vec![HEADS * 2 * HEAD_DIM, HIDDEN],
                0.05,
            );
            b.add(
                format!("{m}.self_attn.k_proj.weight"),
                vec![KV_HEADS * HEAD_DIM, HIDDEN],
                0.05,
            );
            b.add(
                format!("{m}.self_attn.v_proj.weight"),
                vec![KV_HEADS * HEAD_DIM, HIDDEN],
                0.05,
            );
            b.add(
                format!("{m}.self_attn.o_proj.weight"),
                vec![HIDDEN, HEADS * HEAD_DIM],
                0.05,
            );
            b.add_const(format!("{m}.self_attn.q_norm.weight"), vec![HEAD_DIM], 0.5);
            b.add_const(format!("{m}.self_attn.k_norm.weight"), vec![HEAD_DIM], 0.5);
            b.add(
                format!("{m}.self_attn.indexer.index_qk_proj.weight"),
                vec![(IX_HEADS + 1) * IX_DIM, HIDDEN],
                0.05,
            );
            b.add_const(
                format!("{m}.self_attn.indexer.q_layernorm.weight"),
                vec![IX_DIM],
                0.5,
            );
            b.add_const(
                format!("{m}.self_attn.indexer.k_layernorm.weight"),
                vec![IX_DIM],
                0.5,
            );
            b.add(format!("{m}.mlp.gate.weight"), vec![EXPERTS, HIDDEN], 0.05);
            b.add(
                format!("{m}.mlp.shared_expert_gate.weight"),
                vec![1, HIDDEN],
                0.05,
            );
            b.add(
                format!("{m}.mlp.shared_expert.gate_proj.weight"),
                vec![SHARED_INTER, HIDDEN],
                0.05,
            );
            b.add(
                format!("{m}.mlp.shared_expert.up_proj.weight"),
                vec![SHARED_INTER, HIDDEN],
                0.05,
            );
            b.add(
                format!("{m}.mlp.shared_expert.down_proj.weight"),
                vec![HIDDEN, SHARED_INTER],
                0.05,
            );
            b.add(
                format!("{m}.mlp.experts.gate_up_proj"),
                vec![EXPERTS * 2 * MOE_INTER, HIDDEN],
                0.05,
            );
            b.add(
                format!("{m}.mlp.experts.down_proj"),
                vec![EXPERTS * HIDDEN, MOE_INTER],
                0.05,
            );
            b.add_hc(
                "mtp.hyper_connection_mixer",
                false,
                if mtp_nan_weight { f32::NAN } else { 0.5 },
            );
        }

        Self {
            tensors: b.tensors,
            experts,
            q8_names,
        }
    }
}

impl Qwen4Source for SyntheticQwen4Source {
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.tensors.get(name).map(|(s, _)| s.clone())
    }

    fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
        self.tensors
            .get(name)
            .map(|(_, v)| v.clone())
            .ok_or_else(|| Qwen4Error(format!("missing tensor {name}")))
    }

    fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
        let (shape, data) = self
            .tensors
            .get(name)
            .ok_or_else(|| Qwen4Error(format!("missing tensor {name}")))?;
        let cols = shape[1];
        let start = first * cols;
        let end = (first + count) * cols;
        Ok(data[start..end].to_vec())
    }

    fn q8_rows(
        &self,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Option<Q8Rows>, Qwen4Error> {
        if !self.q8_names.iter().any(|n| n == name) {
            return Ok(None);
        }
        let (shape, data) = self
            .tensors
            .get(name)
            .ok_or_else(|| Qwen4Error(format!("missing tensor {name}")))?;
        let cols = shape[1];
        let slice = &data[first * cols..(first + count) * cols];
        // `Proj::load` expects Q8 words quantized for `x @ W^T` (`[cols, count]` transposed).
        let mut trans = vec![0.0f32; cols * count];
        for r in 0..count {
            for c in 0..cols {
                trans[c * count + r] = slice[r * cols + c];
            }
        }
        let words = ferrotensor_backend::q8::quantize(&trans, cols, count)
            .map_err(|e| Qwen4Error(e.to_string()))?;
        Ok(Some(Q8Rows {
            words,
            rows: count,
            cols,
        }))
    }

    fn q4_rows(
        &self,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Option<Q4Rows>, Qwen4Error> {
        if !matches!(
            name,
            "mtp.layers.0.mlp.experts.gate_up_proj" | "mtp.layers.0.mlp.experts.down_proj"
        ) {
            return Ok(None);
        }
        let (shape, data) = self
            .tensors
            .get(name)
            .ok_or_else(|| Qwen4Error(format!("missing tensor {name}")))?;
        let cols = shape[1];
        let slice = &data[first * cols..(first + count) * cols];
        let group =
            ferrotensor_backend::q4::Q4Group::new(16).map_err(|e| Qwen4Error(e.to_string()))?;
        let words = ferrotensor_backend::q4::quantize_rows(slice, count, cols, group)
            .map_err(|e| Qwen4Error(e.to_string()))?;
        Ok(Some(Q4Rows {
            words,
            rows: count,
            cols,
            group: 16,
        }))
    }

    fn expert(&self, layer: usize, expert: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
        self.experts
            .get(&(layer, expert))
            .cloned()
            .ok_or_else(|| Qwen4Error(format!("missing expert ({layer}, {expert})")))
    }
}

fn max_rel_diff(got: &[f32], want: &[f32]) -> f64 {
    let want_f64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
    support::max_rel_diff_f64(got, &want_f64, 1e-12)
}

#[test]
#[ignore = "needs a GPU"]
fn chunked_prefill_and_advance_roll_back_recurrent_states_on_f16_overflow() {
    let ctx = pollster::block_on(WgpuContext::new());
    let Some(coop_engine) = ComputeEngine::new_coop_sixteen_or_emulated(&ctx) else {
        eprintln!("chunked_prefill_and_advance_roll_back_recurrent_states_on_f16_overflow: skipped (adapter lacks f16 shaders)");
        return;
    };
    let config = synthetic_config(0);
    // 2.0e5 on layer 1's attn_hc.hc_norm drives > 65,504 into layer 1's Q8 q_proj,
    // overflowing f16 staging on multi-row cooperative matmul while f32 stays finite.
    let source: Arc<dyn Qwen4Source> = Arc::new(SyntheticQwen4Source::new(2.0e5, false, false));
    for spec in required_tensors(&config).expect("required tensors") {
        let shape = source
            .shape(&spec.name)
            .unwrap_or_else(|| panic!("missing synthetic tensor {}", spec.name));
        assert!(
            spec.accepts(&shape),
            "synthetic tensor {} has shape {shape:?}, expected {:?}",
            spec.name,
            spec.shape
        );
    }
    let opts = Qwen4Options {
        f16_weights: false,
        positions: 48,
        expert_slots: 0,
        q4_experts: false,
        ..Qwen4Options::default()
    };

    // Clean f32 reference engine.
    let f32_engine = ComputeEngine::new(&ctx);
    f32_engine.disable_coop();

    let prompt: Vec<u32> = (0..17).map(|i| (i * 5 + 3) % VOCAB as u32).collect();
    let follow: Vec<u32> = vec![11, 23, 37];

    // Check that FERROTENSOR_COOP_QUANT off (coop_quant_active == false) does zero
    // counter waits during advance_chunked even on a coop-capable engine.
    {
        let mut model =
            Qwen4Model::build(&ctx, config.clone(), source.clone(), opts).expect("build no-guard");
        assert!(!coop_engine.coop_quant_active());
        ctx.flush();
        let before = ctx.gpu_counters();
        model
            .advance_chunked(&ctx, &coop_engine, &prompt[..8], 4)
            .expect("advance without coop_quant");
        assert_eq!(
            ctx.gpu_counters().since(&before).readbacks,
            0,
            "advance_chunked must not wait or read back when coop_quant is off"
        );
    }

    // Case A: pos == 0 (RecurrentBackup::Empty) overflow in prefill_chunked.
    {
        let coop_a = ComputeEngine::new_coop_sixteen_or_emulated(&ctx).expect("coop engine A");
        coop_a.enable_inference_coop_quant();
        assert!(coop_a.coop_quant_active());

        let mut got_model =
            Qwen4Model::build(&ctx, config.clone(), source.clone(), opts).expect("got A");
        let mut ref_model =
            Qwen4Model::build(&ctx, config.clone(), source.clone(), opts).expect("ref A");

        let got = got_model
            .prefill_chunked(&ctx, &coop_a, &prompt[..12], 4)
            .expect("prefill_chunked rollback from pos 0");
        let want = ref_model
            .prefill_chunked(&ctx, &f32_engine, &prompt[..12], 4)
            .expect("ref prefill_chunked");
        assert!(
            got_model.take_coop_overflows() > 0,
            "expected f16 overflow to trigger rollback from pos == 0"
        );
        assert!(
            !coop_a.coop_matmul_active(),
            "overflow must disable coop for the rest of the process"
        );
        let rel = max_rel_diff(&got, &want);
        assert!(rel <= 1e-6, "Case A prefill rel_diff {rel:e} > 1e-6");
        for &tok in &follow {
            let g = got_model.step(&ctx, &coop_a, tok).expect("follow got A");
            let w = ref_model
                .step(&ctx, &f32_engine, tok)
                .expect("follow ref A");
            let rel = max_rel_diff(&g, &w);
            assert!(rel <= 1e-6, "Case A follow rel_diff {rel:e} > 1e-6");
        }
    }

    // Case B: pos == 5 > 0 (RecurrentBackup::Saved — GDN, PLE history/conv, QSA krows)
    // overflow in prefill_chunked across 3 chunks of 4 tokens.
    {
        let coop_b = ComputeEngine::new_coop_sixteen_or_emulated(&ctx).expect("coop engine B");
        coop_b.enable_inference_coop_quant();
        assert!(coop_b.coop_quant_active());

        let mut got_model =
            Qwen4Model::build(&ctx, config.clone(), source.clone(), opts).expect("got B");
        let mut ref_model =
            Qwen4Model::build(&ctx, config.clone(), source.clone(), opts).expect("ref B");

        // Populate GDN recurrent states, PLE conv + history, and QSA krows with 5 1-token steps
        // (1-token steps bypass coop matmul so coop stays active entering pos == 5).
        for &tok in &prompt[..5] {
            got_model.advance(&ctx, &coop_b, tok).expect("seed got");
            ref_model.advance(&ctx, &f32_engine, tok).expect("seed ref");
        }
        assert!(coop_b.coop_quant_active(), "coop must still be on at pos=5");

        let got = got_model
            .prefill_chunked(&ctx, &coop_b, &prompt[5..17], 4)
            .expect("prefill_chunked rollback from pos 5");
        let want = ref_model
            .prefill_chunked(&ctx, &f32_engine, &prompt[5..17], 4)
            .expect("ref prefill_chunked from pos 5");
        assert!(
            got_model.take_coop_overflows() > 0,
            "expected f16 overflow to trigger RecurrentBackup::Saved rollback from pos == 5"
        );
        assert!(
            !coop_b.coop_matmul_active(),
            "overflow must disable coop after rollback"
        );
        assert_eq!(got_model.position(), 17);
        assert_eq!(got_model.expert_stats(), ref_model.expert_stats());
        let rel = max_rel_diff(&got, &want);
        assert!(rel <= 1e-6, "Case B prefill rel_diff {rel:e} > 1e-6");
        for &tok in &follow {
            let g = got_model.step(&ctx, &coop_b, tok).expect("follow got B");
            let w = ref_model
                .step(&ctx, &f32_engine, tok)
                .expect("follow ref B");
            let rel = max_rel_diff(&g, &w);
            assert!(rel <= 1e-6, "Case B follow rel_diff {rel:e} > 1e-6");
        }
    }

    // Case C: f16_weights == true with coop_quant OFF still guards f16 cooperative matmuls.
    {
        let opts_f16 = Qwen4Options {
            f16_weights: true,
            ..opts
        };
        let coop_c = ComputeEngine::new_coop_sixteen_or_emulated(&ctx).expect("coop engine C");
        assert!(
            !coop_c.coop_quant_active() && coop_c.coop_matmul_active(),
            "Case C needs coop_quant off while f16 coop matmul stays on"
        );
        let mut got_model =
            Qwen4Model::build(&ctx, config.clone(), source.clone(), opts_f16).expect("got C");
        let mut ref_model =
            Qwen4Model::build(&ctx, config.clone(), source.clone(), opts_f16).expect("ref C");

        let got = got_model
            .prefill_chunked(&ctx, &coop_c, &prompt[..12], 4)
            .expect("f16_weights prefill_chunked rollback with coop_quant off");
        let want = ref_model
            .prefill_chunked(&ctx, &f32_engine, &prompt[..12], 4)
            .expect("ref f16_weights prefill_chunked");
        assert!(
            got_model.take_coop_overflows() > 0,
            "expected f16_weights overflow to trigger rollback even with coop_quant off"
        );
        assert!(
            !coop_c.coop_matmul_active(),
            "overflow must disable coop after f16_weights rollback"
        );
        let rel = max_rel_diff(&got, &want);
        assert!(
            rel <= 1e-3,
            "Case C f16_weights prefill rel_diff {rel:e} > 1e-3"
        );
    }

    // Case D: prefill_chunked_with notifies Rollback on overflow and never swallows an on_chunk Err.
    {
        let coop_d = ComputeEngine::new_coop_sixteen_or_emulated(&ctx).expect("coop engine D");
        coop_d.enable_inference_coop_quant();
        let mut got_model =
            Qwen4Model::build(&ctx, config.clone(), source.clone(), opts).expect("got D");
        let mut saw_rollback = false;
        let err = got_model
            .prefill_chunked_with(&ctx, &coop_d, &prompt[..12], 4, |_, ev| match ev {
                ChunkEvent::Ran(_) => Err(Qwen4Error("caller aborted".to_string())),
                ChunkEvent::Rollback => {
                    saw_rollback = true;
                    Ok(ChunkStep::Continue)
                }
            })
            .expect_err("on_chunk error must not be swallowed by an earlier overflow");
        assert_eq!(err.0, "caller aborted");
        assert!(saw_rollback, "caller must receive Rollback after overflow");
        assert_eq!(
            got_model.position(),
            0,
            "state must be restored on error after overflow"
        );
        assert!(!coop_d.coop_matmul_active());
    }

    // Case E: returning ChunkStep::Stop on ChunkEvent::Rollback stops without replaying.
    {
        let coop_e = ComputeEngine::new_coop_sixteen_or_emulated(&ctx).expect("coop engine E");
        coop_e.enable_inference_coop_quant();
        let mut got_model =
            Qwen4Model::build(&ctx, config.clone(), source.clone(), opts).expect("got E");
        let mut ran_after_rollback = 0usize;
        let mut saw_rollback = false;
        let out = got_model
            .prefill_chunked_with(&ctx, &coop_e, &prompt[..12], 4, |_, ev| match ev {
                ChunkEvent::Ran(n) => {
                    if saw_rollback {
                        ran_after_rollback += n;
                    }
                    Ok(ChunkStep::Continue)
                }
                ChunkEvent::Rollback => {
                    saw_rollback = true;
                    Ok(ChunkStep::Stop)
                }
            })
            .expect("ChunkStep::Stop on Rollback must succeed cleanly");
        assert!(saw_rollback);
        assert!(out.is_empty());
        assert_eq!(ran_after_rollback, 0, "must not replay after Rollback Stop");
        assert_eq!(got_model.position(), 0);
        assert!(!coop_e.coop_matmul_active());
    }

    // Case F: streamed experts (expert_slots = 4 < 8) + pos-0 rollback resets slot LRU
    // timestamps and counters (`hits`, `misses`, `tick`, `used`), matching reference logits
    // and keeping post-rollback miss count and resident slot tracking consistent.
    {
        let streamed_opts = Qwen4Options {
            expert_slots: 4,
            ..opts
        };
        let coop_f = ComputeEngine::new_coop_sixteen_or_emulated(&ctx).expect("coop engine F");
        coop_f.enable_inference_coop_quant();
        let mut got_model =
            Qwen4Model::build(&ctx, config.clone(), source.clone(), streamed_opts).expect("got F");
        let mut ref_model = Qwen4Model::build(&ctx, config, source, streamed_opts).expect("ref F");

        // Warm up slot LRU timestamps via an initial pass and reset to pos=0 so stale high
        // `used` timestamps would linger if pos-0 rollback only zeroed `tick`.
        for &tok in &prompt[..6] {
            got_model.advance(&ctx, &coop_f, tok).expect("warm");
        }
        got_model.reset(&ctx);
        assert_eq!(got_model.position(), 0);

        let got = got_model
            .prefill_chunked(&ctx, &coop_f, &prompt[..12], 4)
            .expect("streamed pos-0 rollback");
        let want = ref_model
            .prefill_chunked(&ctx, &f32_engine, &prompt[..12], 4)
            .expect("streamed ref");
        assert!(got_model.take_coop_overflows() > 0);
        let rel = max_rel_diff(&got, &want);
        assert!(rel <= 1e-6, "Case F streamed rel_diff {rel:e} > 1e-6");
        for &tok in &follow {
            let g = got_model.step(&ctx, &coop_f, tok).expect("got F follow");
            let w = ref_model
                .step(&ctx, &f32_engine, tok)
                .expect("ref F follow");
            let rel = max_rel_diff(&g, &w);
            assert!(rel <= 1e-6, "Case F follow rel_diff {rel:e} > 1e-6");
        }
        // Pos-0 rollback must reset `hits`, `misses`, `layer_tokens`, and `used` timestamps so
        // warm slots never evict freshly loaded experts ahead of stale warm-up slots.
        let got_stats = got_model.expert_stats();
        let ref_stats = ref_model.expert_stats();
        assert_eq!(
            got_stats.layer_tokens, ref_stats.layer_tokens,
            "pos-0 rollback must reset layer_tokens instead of double-counting rolled-back chunks"
        );
        assert_eq!(
            got_stats.hits + got_stats.misses,
            ref_stats.hits + ref_stats.misses,
            "total expert picks must match after pos-0 rollback"
        );
        assert!(
            got_stats.misses <= ref_stats.misses,
            "stale warm-up LRU timestamps must not cause extra evictions (got misses={} > cold ref misses={})",
            got_stats.misses,
            ref_stats.misses
        );
        for l in 0..got_model.config().layers {
            assert_eq!(
                got_model.resident_experts(l),
                ref_model.resident_experts(l),
                "layer {l}: resident experts after replay + follow must match LRU order"
            );
        }
    }

    // Case G: advance_chunked overflow rollback with an active MTP draft head (mtp_layers = 1),
    // plus MTP draft head rejecting NaN logits cleanly (Ok(None)/Ok(vec![])) instead of Err.
    {
        let mtp_cfg = synthetic_config(1);
        let mtp_src: Arc<dyn Qwen4Source> = Arc::new(SyntheticQwen4Source::new(2.0e5, true, false));
        let coop_g = ComputeEngine::new_coop_sixteen_or_emulated(&ctx).expect("coop engine G");
        coop_g.enable_inference_coop_quant();

        let mut got_model =
            Qwen4Model::build(&ctx, mtp_cfg.clone(), mtp_src.clone(), opts).expect("got G");
        let mut ref_model = Qwen4Model::build(&ctx, mtp_cfg.clone(), mtp_src, opts).expect("ref G");
        got_model.enable_mtp(&ctx, 4, false).expect("got mtp");
        ref_model.enable_mtp(&ctx, 4, false).expect("ref mtp");

        // Seed 4 tokens via step + mtp_next(fill) so MTP KV cache is populated entering pos=4.
        for pair in prompt[..5].windows(2) {
            got_model.step(&ctx, &coop_g, pair[0]).expect("seed got");
            got_model
                .mtp_next(&ctx, &coop_g, pair[1], false)
                .expect("seed got mtp");
            ref_model
                .step(&ctx, &f32_engine, pair[0])
                .expect("seed ref");
            ref_model
                .mtp_next(&ctx, &f32_engine, pair[1], false)
                .expect("seed ref mtp");
        }
        // Run advance_chunked over a single 4-token chunk (max 1 chunk with MTP enabled),
        // triggering f16 overflow and RecurrentBackup::Saved rollback, then mtp_fill + mtp_next.
        got_model
            .advance_chunked(&ctx, &coop_g, &prompt[4..8], 4)
            .expect("advance_chunked rollback with mtp");
        ref_model
            .advance_chunked(&ctx, &f32_engine, &prompt[4..8], 4)
            .expect("ref advance_chunked with mtp");
        assert!(got_model.take_coop_overflows() > 0);
        got_model
            .mtp_fill(&ctx, &coop_g, &prompt[5..9])
            .expect("got mtp_fill");
        ref_model
            .mtp_fill(&ctx, &f32_engine, &prompt[5..9])
            .expect("ref mtp_fill");
        let g_next = got_model
            .step(&ctx, &coop_g, prompt[8])
            .expect("got step after advance_chunked");
        let r_next = ref_model
            .step(&ctx, &f32_engine, prompt[8])
            .expect("ref step after advance_chunked");
        let rel = max_rel_diff(&g_next, &r_next);
        assert!(
            rel.is_finite() && rel <= 1e-6,
            "Case G advance_chunked+MTP rel_diff {rel:e} > 1e-6"
        );
        let g_guess = got_model
            .mtp_next(&ctx, &coop_g, prompt[9], true)
            .expect("got mtp guess");
        let r_guess = ref_model
            .mtp_next(&ctx, &f32_engine, prompt[9], true)
            .expect("ref mtp guess");
        assert_eq!(
            g_guess, r_guess,
            "MTP draft guess must match after rollback"
        );

        // NaN weights in MTP head must drop the draft guess (Ok(None)/Ok(vec![])) rather than Err.
        let nan_src: Arc<dyn Qwen4Source> = Arc::new(SyntheticQwen4Source::new(0.5, true, true));
        let mut nan_model = Qwen4Model::build(&ctx, mtp_cfg, nan_src, opts).expect("nan mtp");
        nan_model
            .enable_mtp(&ctx, 0, false)
            .expect("enable nan mtp");
        nan_model
            .enable_mtp_chain(
                &ctx,
                0..0,
                MtpChainOptions {
                    exact: true,
                    ..MtpChainOptions::default()
                },
            )
            .expect("enable nan chain");
        nan_model
            .step(&ctx, &f32_engine, prompt[0])
            .expect("step 0");
        assert_eq!(
            nan_model
                .mtp_next(&ctx, &f32_engine, prompt[1], true)
                .expect("NaN draft must return Ok(None), not Err"),
            None
        );
        assert!(nan_model
            .mtp_chain(&ctx, &f32_engine, &[prompt[1]], 2)
            .expect("NaN chain draft must return Ok(empty), not Err")
            .is_empty());
    }
}
