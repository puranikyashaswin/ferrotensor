//! GPU integration tests for `Qwen4PagedModel` and its autoregressive MTP `Drafter`.
//!
//! All tests are `#[ignore]`d and read fixtures from environment variables:
//! - `FERROTENSOR_QWEN4_TINY_FIXTURE`
//! - `FERROTENSOR_QWEN4_TINY_PACK`
//! - `FERROTENSOR_QWEN4_ASYM_FIXTURE`
//! - `FERROTENSOR_QWEN4_DRAFT_FIXTURE`

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

#[path = "../../ferrotensor-backend/tests/support/mod.rs"]
mod support;

use ferrotensor_backend::{ComputeEngine, DType, UnifiedTensor, WgpuContext, PAGE};
use ferrotensor_graph::paged::{
    CacheLimits, Conversations, Drafter, PagedModel, Part, Refused, Sequence, Wanted,
};
use ferrotensor_graph::qwen4::{
    reject_nan_logits, DirSource, MtpChainOptions, NgramConfig, NgramHasher, NgramRows, PackSource,
    Qwen4Error, Qwen4Model, Qwen4Options, Qwen4PagedModel, Qwen4PagedOptions, Qwen4Source,
    SourceRows,
};
use ferrotensor_loader::q8side::Q8Rows;
use ferrotensor_loader::qwen4_config::{Qwen4Config, Qwen4LayerKind};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn fixture_dir(var: &str) -> Option<PathBuf> {
    support::fixture_dir(var)
}

fn fixture_file(var: &str) -> Option<PathBuf> {
    let Some(val) = std::env::var_os(var) else {
        assert!(
            std::env::var("FERROTENSOR_REQUIRE_FIXTURES")
                .ok()
                .as_deref()
                != Some("1"),
            "{var} is required when FERROTENSOR_REQUIRE_FIXTURES=1"
        );
        eprintln!("skipped: {var} is not set");
        return None;
    };
    let path = PathBuf::from(val);
    assert!(
        !path.as_os_str().is_empty() && path.is_file(),
        "{var} does not point to an existing file: {}",
        path.display()
    );
    Some(path)
}

struct Npy {
    shape: Vec<usize>,
    data: Vec<f64>,
}

fn read_npy(path: &Path) -> Npy {
    assert!(
        path.is_file(),
        "missing numpy reference array: {}",
        path.display()
    );
    let bytes = std::fs::read(path).expect("npy file");
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let (header_len, start) = if bytes[6] == 1 {
        (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    };
    let header = std::str::from_utf8(&bytes[start..start + header_len]).expect("header");
    let descr = header
        .split("'descr': '")
        .nth(1)
        .and_then(|s| s.split('\'').next())
        .expect("descr");
    assert!(!header.contains("'fortran_order': True"));
    let shape_text = header
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .expect("shape");
    let shape: Vec<usize> = shape_text
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let body = &bytes[start + header_len..];
    let data: Vec<f64> = match descr {
        "<f4" => body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect(),
        "<f8" => body
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect(),
        "<i8" => body
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b) as f64)
            .collect(),
        other => panic!("unsupported npy type {other}"),
    };
    assert_eq!(data.len(), shape.iter().product::<usize>());
    Npy { shape, data }
}

fn load_config(dir: &Path) -> Qwen4Config {
    let text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    Qwen4Config::from_json(&text).expect("config")
}

fn load_pack_config(pack: &Path) -> Qwen4Config {
    let source = PackSource::open(pack).expect("pack");
    let bytes = source
        .pack()
        .blob("config.json")
        .expect("blob")
        .expect("config.json in pack");
    let text = std::str::from_utf8(bytes).expect("utf8 config");
    Qwen4Config::from_json(text).expect("config")
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(a.0.cmp(&b.0)))
        .expect("non-empty logits")
        .0
}

fn max_rel_diff(got: &[f32], want: &[f32]) -> f64 {
    let want_f64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
    support::max_rel_diff_f64(got, &want_f64, 1e-12)
}

fn max_rel_diff_f64_ref(got: &[f32], want: &[f64]) -> f64 {
    support::max_rel_diff_f64(got, want, 1e-12)
}

fn max_rel_seq_f64(got: &[Vec<f32>], want: &[Vec<f64>]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut worst = 0.0f64;
    for (g, w) in got.iter().zip(want) {
        let r = max_rel_diff_f64_ref(g, w);
        if !r.is_finite() {
            return r;
        }
        worst = worst.max(r);
    }
    worst
}

fn max_rel_seq_f32(got: &[Vec<f32>], want: &[Vec<f32>]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut worst = 0.0f64;
    for (g, w) in got.iter().zip(want) {
        let r = max_rel_diff(g, w);
        if !r.is_finite() {
            return r;
        }
        worst = worst.max(r);
    }
    worst
}

/// Independent pure-CPU IEEE-754 `f64` reference forward pass for Qwen4 checkpoints
/// (both `DirSource` and `PackSource`), covering PLE n-gram layers, hyper-connections,
/// Gated DeltaNet, full / QSA-indexed attention, MoE + shared expert, and `lm_head`.
fn qwen4_cpu_f64_logits(
    config: &Qwen4Config,
    source: Arc<dyn Qwen4Source>,
    positions: usize,
    tokens: &[u32],
) -> Vec<Vec<f64>> {
    fn matvec(w: &[f32], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        let mut out = vec![0.0f64; rows];
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let mut sum = 0.0f64;
            for c in 0..cols {
                sum += f64::from(row[c]) * x[c];
            }
            out[r] = sum;
        }
        out
    }
    fn rms_norm_1p(x: &[f64], w: &[f32], eps: f64) -> Vec<f64> {
        let mean = x.iter().map(|&v| v * v).sum::<f64>() / x.len() as f64;
        let inv = 1.0 / (mean + eps).sqrt();
        x.iter()
            .zip(w)
            .map(|(&v, &wi)| v * inv * (1.0 + f64::from(wi)))
            .collect()
    }
    fn group_rms_norm_1p(
        x: &[f64],
        w: &[f32],
        hidden: usize,
        streams: usize,
        eps: f64,
    ) -> Vec<f64> {
        let mut out = Vec::with_capacity(hidden * streams);
        for g in 0..streams {
            let sl = g * hidden..(g + 1) * hidden;
            out.extend(rms_norm_1p(&x[sl.clone()], &w[sl], eps));
        }
        out
    }
    fn silu(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }
    fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }
    fn softplus(x: f64) -> f64 {
        x.max(0.0) + (-x.abs()).exp().ln_1p()
    }
    fn apply_rope(v: &mut [f64], rot_dim: usize, pos: usize, theta: f64) {
        let half = rot_dim / 2;
        for i in 0..half {
            let angle = (pos as f64) * theta.powf(-2.0 * (i as f64) / (rot_dim as f64));
            let (s, c) = angle.sin_cos();
            let a = v[i];
            let b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = a * s + b * c;
        }
    }

    struct HcWeights {
        norm: Vec<f32>,
        down: Vec<f32>,
        up: Vec<f32>,
        inject: Option<Vec<f32>>,
    }
    impl HcWeights {
        fn load(source: &dyn Qwen4Source, name: &str, has_inject: bool) -> Self {
            Self {
                norm: source.tensor(&format!("{name}.hc_norm.weight")).unwrap(),
                down: source
                    .tensor(&format!("{name}.input_mix_weight_down.weight"))
                    .unwrap(),
                up: source
                    .tensor(&format!("{name}.input_mix_weight_up.weight"))
                    .unwrap(),
                inject: has_inject.then(|| {
                    source
                        .tensor(&format!("{name}.block_inject_weight.weight"))
                        .unwrap()
                }),
            }
        }
        fn mix(
            &self,
            x: &[f64],
            hidden: usize,
            streams: usize,
            lowrank: usize,
            eps: f64,
        ) -> (Vec<f64>, Option<Vec<f64>>) {
            let total = hidden * streams;
            let inv_s = 1.0 / streams as f64;
            let n = group_rms_norm_1p(x, &self.norm, hidden, streams, eps);
            let low: Vec<f64> = matvec(&self.down, &n, lowrank, total)
                .into_iter()
                .map(|v| silu(v * inv_s))
                .collect();
            let up: Vec<f64> = matvec(&self.up, &low, total, lowrank)
                .into_iter()
                .map(sigmoid)
                .collect();
            let mut block_in = vec![0.0f64; hidden];
            for c in 0..hidden {
                let mut sum = 0.0f64;
                for g in 0..streams {
                    sum += up[g * hidden + c] * n[g * hidden + c];
                }
                block_in[c] = sum * inv_s;
            }
            let coef = self.inject.as_ref().map(|inj| {
                matvec(inj, &n, streams, total)
                    .into_iter()
                    .map(|v| sigmoid(v * inv_s))
                    .collect()
            });
            (block_in, coef)
        }
    }

    struct PleState {
        hasher: NgramHasher,
        table: SourceRows,
        row_dim: usize,
        embed_dim: usize,
        taps: usize,
        dilation: usize,
        key_proj: Vec<f32>,
        value_proj: Vec<f32>,
        norm_key: Vec<f32>,
        norm_query: Vec<f32>,
        norm_conv: Vec<f32>,
        conv1d: Vec<f32>,
        hist: Vec<Vec<f64>>,
    }

    struct DeltaState {
        in_qkv: Vec<f32>,
        in_z: Vec<f32>,
        in_b: Vec<f32>,
        in_a: Vec<f32>,
        conv1d: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        norm: Vec<f32>,
        out_proj: Vec<f32>,
        conv_hist: Vec<Vec<f64>>,
        rec: Vec<Vec<Vec<f64>>>,
    }

    struct IndexerState {
        proj: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        krows: Vec<Vec<f64>>,
        keys: Vec<Vec<f64>>,
    }

    struct AttnState {
        q_proj: Vec<f32>,
        k_proj: Vec<f32>,
        v_proj: Vec<f32>,
        o_proj: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        k_cache: Vec<Vec<Vec<f64>>>,
        v_cache: Vec<Vec<Vec<f64>>>,
        indexer: Option<IndexerState>,
    }

    enum MixerState {
        Linear(Box<DeltaState>),
        Attention(Box<AttnState>),
    }

    struct MoeWeights {
        router: Vec<f32>,
        experts: Vec<(Vec<f32>, Vec<f32>)>,
        sh_gate_w: Vec<f32>,
        sh_gate: Vec<f32>,
        sh_up: Vec<f32>,
        sh_down: Vec<f32>,
    }

    struct LayerState {
        ple: Option<PleState>,
        attn_hc: HcWeights,
        mlp_hc: HcWeights,
        mixer: MixerState,
        moe: MoeWeights,
    }

    let hidden = config.hidden;
    let streams = config.hc_streams;
    let total = hidden * streams;
    let eps = f64::from(config.eps);
    let mut layers = Vec::with_capacity(config.layers);
    for l in 0..config.layers {
        let p = format!("model.layers.{l}");
        let ple = if config.has_ple(l) {
            let nc = NgramConfig::from_model(config, l);
            let hasher = NgramHasher::new(&nc).unwrap();
            let table = SourceRows::new(
                source.clone(),
                &format!("{p}.ple.ple_embedding.ngram_embedding"),
                config.ngram_shards,
            )
            .unwrap();
            let span = (nc.conv_taps - 1) * nc.ngram_size;
            Some(PleState {
                hasher,
                table,
                row_dim: nc.row_dim(),
                embed_dim: nc.embed_dim,
                taps: nc.conv_taps,
                dilation: nc.ngram_size,
                key_proj: source.tensor(&format!("{p}.ple.key_proj.weight")).unwrap(),
                value_proj: source
                    .tensor(&format!("{p}.ple.value_proj.weight"))
                    .unwrap(),
                norm_key: source.tensor(&format!("{p}.ple.norm_key.weight")).unwrap(),
                norm_query: source
                    .tensor(&format!("{p}.ple.norm_query.weight"))
                    .unwrap(),
                norm_conv: source.tensor(&format!("{p}.ple.norm_conv.weight")).unwrap(),
                conv1d: source.tensor(&format!("{p}.ple.conv1d.weight")).unwrap(),
                hist: vec![vec![0.0f64; total]; span + 1],
            })
        } else {
            None
        };
        let mixer = match config.layer_kinds[l] {
            Qwen4LayerKind::Linear => {
                let lp = format!("{p}.linear_attn");
                let channels = 2 * config.linear_key_heads * config.linear_key_dim
                    + config.linear_value_heads * config.linear_value_dim;
                MixerState::Linear(Box::new(DeltaState {
                    in_qkv: source.tensor(&format!("{lp}.in_proj_qkv.weight")).unwrap(),
                    in_z: source.tensor(&format!("{lp}.in_proj_z.weight")).unwrap(),
                    in_b: source.tensor(&format!("{lp}.in_proj_b.weight")).unwrap(),
                    in_a: source.tensor(&format!("{lp}.in_proj_a.weight")).unwrap(),
                    conv1d: source.tensor(&format!("{lp}.conv1d.weight")).unwrap(),
                    a_log: source.tensor(&format!("{lp}.A_log")).unwrap(),
                    dt_bias: source.tensor(&format!("{lp}.dt_bias")).unwrap(),
                    norm: source.tensor(&format!("{lp}.norm.weight")).unwrap(),
                    out_proj: source.tensor(&format!("{lp}.out_proj.weight")).unwrap(),
                    conv_hist: vec![vec![0.0f64; channels]; config.linear_conv_taps],
                    rec: vec![
                        vec![vec![0.0f64; config.linear_key_dim]; config.linear_value_dim];
                        config.linear_value_heads
                    ],
                }))
            }
            Qwen4LayerKind::Attention => {
                let ap = format!("{p}.self_attn");
                let indexer = (positions > config.dense_tokens()).then(|| {
                    let ix = config.indexer;
                    IndexerState {
                        proj: source
                            .tensor(&format!("{ap}.indexer.index_qk_proj.weight"))
                            .unwrap(),
                        q_norm: source
                            .tensor(&format!("{ap}.indexer.q_layernorm.weight"))
                            .unwrap(),
                        k_norm: source
                            .tensor(&format!("{ap}.indexer.k_layernorm.weight"))
                            .unwrap(),
                        krows: vec![vec![0.0f64; ix.head_dim]; ix.group],
                        keys: Vec::new(),
                    }
                });
                MixerState::Attention(Box::new(AttnState {
                    q_proj: source.tensor(&format!("{ap}.q_proj.weight")).unwrap(),
                    k_proj: source.tensor(&format!("{ap}.k_proj.weight")).unwrap(),
                    v_proj: source.tensor(&format!("{ap}.v_proj.weight")).unwrap(),
                    o_proj: source.tensor(&format!("{ap}.o_proj.weight")).unwrap(),
                    q_norm: source.tensor(&format!("{ap}.q_norm.weight")).unwrap(),
                    k_norm: source.tensor(&format!("{ap}.k_norm.weight")).unwrap(),
                    k_cache: vec![Vec::new(); config.kv_heads],
                    v_cache: vec![Vec::new(); config.kv_heads],
                    indexer,
                }))
            }
        };
        let experts = (0..config.experts)
            .map(|e| source.expert(l, e).unwrap())
            .collect();
        let moe = MoeWeights {
            router: source.tensor(&format!("{p}.mlp.gate.weight")).unwrap(),
            experts,
            sh_gate_w: source
                .tensor(&format!("{p}.mlp.shared_expert_gate.weight"))
                .unwrap(),
            sh_gate: source
                .tensor(&format!("{p}.mlp.shared_expert.gate_proj.weight"))
                .unwrap(),
            sh_up: source
                .tensor(&format!("{p}.mlp.shared_expert.up_proj.weight"))
                .unwrap(),
            sh_down: source
                .tensor(&format!("{p}.mlp.shared_expert.down_proj.weight"))
                .unwrap(),
        };
        layers.push(LayerState {
            ple,
            attn_hc: HcWeights::load(source.as_ref(), &format!("{p}.attn_hyper_connection"), true),
            mlp_hc: HcWeights::load(source.as_ref(), &format!("{p}.mlp_hyper_connection"), true),
            mixer,
            moe,
        });
    }
    let final_hc = HcWeights::load(source.as_ref(), "model.hyper_connection_mixer", false);
    let head_name = if source.shape("lm_head.weight").is_some() {
        "lm_head.weight"
    } else {
        "model.embed_tokens.weight"
    };
    let lm_head = source.rows(head_name, 0, config.vocab).unwrap();

    let mut out_logits = Vec::with_capacity(tokens.len());
    for (pos, &tok) in tokens.iter().enumerate() {
        let emb_row = source
            .rows("model.embed_tokens.weight", tok as usize, 1)
            .unwrap();
        let mut x = Vec::with_capacity(total);
        for _ in 0..streams {
            x.extend(emb_row.iter().map(|&v| f64::from(v)));
        }
        for layer in &mut layers {
            if let Some(ple) = &mut layer.ple {
                let ids = ple.hasher.next_ids(tok);
                let mut emb = vec![0.0f64; ple.embed_dim];
                let mut buf = vec![0.0f32; ple.row_dim];
                for (&id, chunk) in ids.iter().zip(emb.chunks_exact_mut(ple.row_dim)) {
                    ple.table.read_row(id, &mut buf).unwrap();
                    for (dst, &src) in chunk.iter_mut().zip(&buf) {
                        *dst = f64::from(src);
                    }
                }
                let key = matvec(&ple.key_proj, &emb, total, ple.embed_dim);
                let key_norm = group_rms_norm_1p(&key, &ple.norm_key, hidden, streams, eps);
                let val = matvec(&ple.value_proj, &emb, hidden, ple.embed_dim);
                let q_norm = group_rms_norm_1p(&x, &ple.norm_query, hidden, streams, eps);
                let mut gated = vec![0.0f64; total];
                let inv_sqrt_h = 1.0 / (hidden as f64).sqrt();
                for g in 0..streams {
                    let mut dot = 0.0f64;
                    for c in 0..hidden {
                        dot += key_norm[g * hidden + c] * q_norm[g * hidden + c];
                    }
                    let raw = dot * inv_sqrt_h;
                    let sign = if raw > 0.0 {
                        1.0
                    } else if raw < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    let gate = sigmoid(raw.abs().max(1e-6).sqrt() * sign);
                    for c in 0..hidden {
                        gated[g * hidden + c] = val[c] * gate;
                    }
                }
                let gated_norm = group_rms_norm_1p(&gated, &ple.norm_conv, hidden, streams, eps);
                ple.hist.remove(0);
                ple.hist.push(gated_norm);
                let mut conv = vec![0.0f64; total];
                for c in 0..total {
                    let mut sum = 0.0f64;
                    for k in 0..ple.taps {
                        sum +=
                            f64::from(ple.conv1d[c * ple.taps + k]) * ple.hist[k * ple.dilation][c];
                    }
                    conv[c] = silu(sum);
                }
                for i in 0..total {
                    x[i] += gated[i] + conv[i];
                }
            }

            let (attn_in, attn_coef) =
                layer
                    .attn_hc
                    .mix(&x, hidden, streams, config.hc_lowrank, eps);
            let attn_block = match &mut layer.mixer {
                MixerState::Linear(gdn) => {
                    let kh = config.linear_key_heads;
                    let vh = config.linear_value_heads;
                    let kd = config.linear_key_dim;
                    let vd = config.linear_value_dim;
                    let channels = 2 * kh * kd + vh * vd;
                    let qkv_raw = matvec(&gdn.in_qkv, &attn_in, channels, hidden);
                    let z = matvec(&gdn.in_z, &attn_in, vh * vd, hidden);
                    let b_raw = matvec(&gdn.in_b, &attn_in, vh, hidden);
                    let a_raw = matvec(&gdn.in_a, &attn_in, vh, hidden);
                    gdn.conv_hist.remove(0);
                    gdn.conv_hist.push(qkv_raw);
                    let taps = config.linear_conv_taps;
                    let mut qkv = vec![0.0f64; channels];
                    for c in 0..channels {
                        let mut sum = 0.0f64;
                        for k in 0..taps {
                            sum += f64::from(gdn.conv1d[c * taps + k]) * gdn.conv_hist[k][c];
                        }
                        qkv[c] = silu(sum);
                    }
                    let mut q_unit = vec![vec![0.0f64; kd]; kh];
                    let mut k_unit = vec![vec![0.0f64; kd]; kh];
                    for h in 0..kh {
                        let qs = &qkv[h * kd..(h + 1) * kd];
                        let ks = &qkv[(kh + h) * kd..(kh + h + 1) * kd];
                        let q_inv = 1.0 / (qs.iter().map(|&v| v * v).sum::<f64>() + 1e-6).sqrt();
                        let k_inv = 1.0 / (ks.iter().map(|&v| v * v).sum::<f64>() + 1e-6).sqrt();
                        for d in 0..kd {
                            q_unit[h][d] = qs[d] * q_inv;
                            k_unit[h][d] = ks[d] * k_inv;
                        }
                    }
                    let v_base = 2 * kh * kd;
                    let q_scale = 1.0 / (kd as f64).sqrt();
                    let mut gated = vec![0.0f64; vh * vd];
                    for h in 0..vh {
                        let k_idx = h / (vh / kh);
                        let decay = (-f64::from(gdn.a_log[h]).exp()
                            * softplus(a_raw[h] + f64::from(gdn.dt_bias[h])))
                        .exp();
                        let beta = sigmoid(b_raw[h]);
                        let mut core = vec![0.0f64; vd];
                        for j in 0..vd {
                            let s_row = &mut gdn.rec[h][j];
                            let mut seen = 0.0f64;
                            for d in 0..kd {
                                seen += s_row[d] * k_unit[k_idx][d];
                            }
                            let change = beta * (qkv[v_base + h * vd + j] - decay * seen);
                            let mut out_j = 0.0f64;
                            for d in 0..kd {
                                s_row[d] = s_row[d] * decay + k_unit[k_idx][d] * change;
                                out_j += s_row[d] * q_unit[k_idx][d];
                            }
                            core[j] = out_j * q_scale;
                        }
                        let mean = core.iter().map(|&v| v * v).sum::<f64>() / vd as f64;
                        let inv = 1.0 / (mean + eps).sqrt();
                        for j in 0..vd {
                            gated[h * vd + j] =
                                core[j] * inv * f64::from(gdn.norm[j]) * sigmoid(z[h * vd + j]);
                        }
                    }
                    matvec(&gdn.out_proj, &gated, hidden, vh * vd)
                }
                MixerState::Attention(attn) => {
                    let heads = config.heads;
                    let kv_heads = config.kv_heads;
                    let d = config.head_dim;
                    let qg = matvec(&attn.q_proj, &attn_in, heads * 2 * d, hidden);
                    let k_raw = matvec(&attn.k_proj, &attn_in, kv_heads * d, hidden);
                    let v_raw = matvec(&attn.v_proj, &attn_in, kv_heads * d, hidden);
                    let mut qs = Vec::with_capacity(heads);
                    let mut gates = Vec::with_capacity(heads);
                    for h in 0..heads {
                        let base = h * 2 * d;
                        let mut q_h = rms_norm_1p(&qg[base..base + d], &attn.q_norm, eps);
                        apply_rope(&mut q_h, config.rot_dim, pos, config.rope_theta);
                        qs.push(q_h);
                        gates.push(qg[base + d..base + 2 * d].to_vec());
                    }
                    for kh in 0..kv_heads {
                        let base = kh * d;
                        let mut k_h = rms_norm_1p(&k_raw[base..base + d], &attn.k_norm, eps);
                        apply_rope(&mut k_h, config.rot_dim, pos, config.rope_theta);
                        attn.k_cache[kh].push(k_h);
                        attn.v_cache[kh].push(v_raw[base..base + d].to_vec());
                    }
                    let visible: Vec<usize> = if let Some(ix_state) = &mut attn.indexer {
                        let ix = config.indexer;
                        let ix_qk = matvec(
                            &ix_state.proj,
                            &attn_in,
                            (ix.heads + 1) * ix.head_dim,
                            hidden,
                        );
                        let phase = pos % ix.group;
                        ix_state.krows[phase] =
                            ix_qk[ix.heads * ix.head_dim..(ix.heads + 1) * ix.head_dim].to_vec();
                        if phase + 1 == ix.group {
                            let mut mean_k = vec![0.0f64; ix.head_dim];
                            for krow in ix_state.krows.iter().take(ix.group) {
                                for c in 0..ix.head_dim {
                                    mean_k[c] += krow[c];
                                }
                            }
                            for v in &mut mean_k {
                                *v /= ix.group as f64;
                            }
                            let mut gk = rms_norm_1p(&mean_k, &ix_state.k_norm, eps);
                            apply_rope(&mut gk, config.rot_dim, pos - phase, config.rope_theta);
                            ix_state.keys.push(gk);
                        }
                        let groups = (pos + 1) / ix.group;
                        let take = ix.budget / ix.group;
                        if groups > take {
                            let mut iqs = Vec::with_capacity(ix.heads);
                            for h in 0..ix.heads {
                                let mut iq = rms_norm_1p(
                                    &ix_qk[h * ix.head_dim..(h + 1) * ix.head_dim],
                                    &ix_state.q_norm,
                                    eps,
                                );
                                apply_rope(&mut iq, config.rot_dim, pos, config.rope_theta);
                                iqs.push(iq);
                            }
                            let ix_scale = 1.0 / (ix.head_dim as f64).sqrt();
                            let mut scored: Vec<(usize, f64)> = (0..groups)
                                .map(|g| {
                                    let mut tot = 0.0f64;
                                    for iq in &iqs {
                                        let dot: f64 = iq
                                            .iter()
                                            .zip(&ix_state.keys[g])
                                            .map(|(a, b)| a * b)
                                            .sum();
                                        tot += dot.max(0.0);
                                    }
                                    (g, tot * ix_scale)
                                })
                                .collect();
                            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                            let mut chosen: Vec<usize> =
                                scored[..take].iter().map(|&(g, _)| g).collect();
                            chosen.sort_unstable();
                            let mut keep =
                                Vec::with_capacity(take * ix.group + (pos + 1) % ix.group);
                            for g in chosen {
                                for j in 0..ix.group {
                                    keep.push(g * ix.group + j);
                                }
                            }
                            for p_idx in groups * ix.group..=pos {
                                keep.push(p_idx);
                            }
                            keep
                        } else {
                            (0..=pos).collect()
                        }
                    } else {
                        (0..=pos).collect()
                    };
                    let scale = 1.0 / (d as f64).sqrt();
                    let group_size = heads / kv_heads;
                    let mut attended = vec![0.0f64; heads * d];
                    for h in 0..heads {
                        let kh = h / group_size;
                        let scores: Vec<f64> = visible
                            .iter()
                            .map(|&p_idx| {
                                qs[h]
                                    .iter()
                                    .zip(&attn.k_cache[kh][p_idx])
                                    .map(|(a, b)| a * b)
                                    .sum::<f64>()
                                    * scale
                            })
                            .collect();
                        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - top).exp()).collect();
                        let denom: f64 = exps.iter().sum();
                        for (w, &p_idx) in exps.iter().zip(&visible) {
                            let wt = w / denom;
                            for c in 0..d {
                                attended[h * d + c] += wt * attn.v_cache[kh][p_idx][c];
                            }
                        }
                        for c in 0..d {
                            attended[h * d + c] *= sigmoid(gates[h][c]);
                        }
                    }
                    matvec(&attn.o_proj, &attended, hidden, heads * d)
                }
            };
            let coef = attn_coef.unwrap();
            for g in 0..streams {
                for c in 0..hidden {
                    x[g * hidden + c] += 2.0 * coef[g] * attn_block[c];
                }
            }

            let (mlp_in, mlp_coef) = layer
                .mlp_hc
                .mix(&x, hidden, streams, config.hc_lowrank, eps);
            let r_logits = matvec(&layer.moe.router, &mlp_in, config.experts, hidden);
            let mut order: Vec<usize> = (0..config.experts).collect();
            order.sort_by(|&a, &b| r_logits[b].total_cmp(&r_logits[a]).then_with(|| a.cmp(&b)));
            let top_idx = &order[..config.top_k];
            let r_top = r_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let denom: f64 = if config.norm_topk_prob {
                top_idx.iter().map(|&e| (r_logits[e] - r_top).exp()).sum()
            } else {
                r_logits.iter().map(|&v| (v - r_top).exp()).sum()
            };
            let mut moe_out = vec![0.0f64; hidden];
            for &e in top_idx {
                let wt = (r_logits[e] - r_top).exp() / denom;
                let (gu, down) = &layer.moe.experts[e];
                let inter = config.moe_inter;
                let g_v = matvec(&gu[..inter * hidden], &mlp_in, inter, hidden);
                let u_v = matvec(&gu[inter * hidden..], &mlp_in, inter, hidden);
                let act: Vec<f64> = g_v
                    .iter()
                    .zip(&u_v)
                    .map(|(&gv, &uv)| silu(gv) * uv)
                    .collect();
                let part = matvec(down, &act, hidden, inter);
                for c in 0..hidden {
                    moe_out[c] += wt * part[c];
                }
            }
            let sh_inter = config.shared_inter;
            let sh_g = matvec(&layer.moe.sh_gate, &mlp_in, sh_inter, hidden);
            let sh_u = matvec(&layer.moe.sh_up, &mlp_in, sh_inter, hidden);
            let sh_act: Vec<f64> = sh_g
                .iter()
                .zip(&sh_u)
                .map(|(&gv, &uv)| silu(gv) * uv)
                .collect();
            let sh_out = matvec(&layer.moe.sh_down, &sh_act, hidden, sh_inter);
            let sh_dot: f64 = layer
                .moe
                .sh_gate_w
                .iter()
                .zip(&mlp_in)
                .map(|(&w, &v)| f64::from(w) * v)
                .sum();
            let sh_scale = sigmoid(sh_dot);
            for c in 0..hidden {
                moe_out[c] += sh_scale * sh_out[c];
            }
            let mcoef = mlp_coef.unwrap();
            for g in 0..streams {
                for c in 0..hidden {
                    x[g * hidden + c] += 2.0 * mcoef[g] * moe_out[c];
                }
            }
        }
        let (final_in, _) = final_hc.mix(&x, hidden, streams, config.hc_lowrank, eps);
        out_logits.push(matvec(&lm_head, &final_in, config.vocab, hidden));
    }
    out_logits
}

/// Checks `paged` and `develop` (`Qwen4Model`) side by side against an independent
/// IEEE-754 `f64` reference `exact_ref`, enforcing strict `ours_vs_f64 <= 2 * ordinary_vs_f64`
/// (zero arbitrary floor) and matching argmax on every position.
fn check_fp16_kv_against_exact_ref(
    label: &str,
    develop: &[Vec<f32>],
    paged: &[Vec<f32>],
    exact_ref: &[Vec<f64>],
) {
    assert_eq!(develop.len(), exact_ref.len(), "{label}: develop len");
    assert_eq!(paged.len(), exact_ref.len(), "{label}: paged len");
    let dev_rel = max_rel_seq_f64(develop, exact_ref);
    let paged_rel = max_rel_seq_f64(paged, exact_ref);
    let pair_rel = max_rel_seq_f32(paged, develop);
    let limit = 2.0 * dev_rel;
    eprintln!(
        "{label}: ordinary_vs_f64={dev_rel:.3e} ours_vs_f64={paged_rel:.3e} ours_vs_ordinary={pair_rel:.3e} (limit=2*ordinary={limit:.3e})"
    );
    assert!(
        dev_rel.is_finite() && paged_rel.is_finite() && paged_rel <= limit,
        "{label}: ours_vs_f64={paged_rel:e} > 2*ordinary_vs_f64 ({limit:e}) [ordinary_vs_f64={dev_rel:e}, ours_vs_ordinary={pair_rel:e}]"
    );
    for (t, (g, d)) in paged.iter().zip(develop).enumerate() {
        assert_eq!(argmax(g), argmax(d), "{label} pos={t}: argmax mismatch");
    }
}

fn ref_logits(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    config: &Qwen4Config,
    source: Arc<dyn Qwen4Source>,
    positions: usize,
    tokens: &[u32],
) -> Vec<Vec<f32>> {
    let options = Qwen4Options {
        f16_weights: false,
        positions,
        expert_slots: 0,
        q4_experts: true,
        ..Qwen4Options::default()
    };
    let mut model = Qwen4Model::build(ctx, config.clone(), source, options).expect("build ref");
    let mut out = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        out.push(model.step(ctx, engine, tok).expect("ref step"));
    }
    out
}

fn run_one(
    engine: &ComputeEngine,
    model: &Qwen4PagedModel,
    cache: &mut Conversations,
    seq: &mut Sequence,
    ids: &[u32],
    logits: Wanted,
) -> Option<Vec<f32>> {
    let mut parts = [Part {
        sequence: seq,
        ids,
        logits,
    }];
    cache
        .run(model, engine, &mut parts)
        .expect("run")
        .map(|t| model.read_logits(&t).expect("read logits"))
}

fn step_and_advance(
    engine: &ComputeEngine,
    model: &Qwen4PagedModel,
    cache: &mut Conversations,
    seq: &mut Sequence,
    ids: &[u32],
) -> Vec<f32> {
    let logits = run_one(engine, model, cache, seq, ids, Wanted::Last).expect("logits");
    cache
        .advance_model(model, engine, seq, ids)
        .expect("advance_model");
    logits
}

fn check_follow(
    engine: &ComputeEngine,
    model: &Qwen4PagedModel,
    cache: &mut Conversations,
    seq: &mut Sequence,
    follow: &[u32],
    (develop, exact_f64): (&[Vec<f32>], &[Vec<f64>]),
    label: &str,
) {
    let mut got = Vec::with_capacity(follow.len());
    for &tok in follow {
        got.push(step_and_advance(
            engine,
            model,
            cache,
            seq,
            std::slice::from_ref(&tok),
        ));
    }
    check_fp16_kv_against_exact_ref(label, develop, &got, exact_f64);
}

fn check_logits_parity(label: &str, got: &[Vec<f32>], want: &[Vec<f32>], tol: f64) {
    assert_eq!(got.len(), want.len(), "{label}: len");
    for (t, (g, w)) in got.iter().zip(want).enumerate() {
        let rel = max_rel_diff(g, w);
        assert!(
            rel.is_finite() && rel <= tol,
            "{label} pos={t}: rel_diff={rel:e} > {tol:e}"
        );
        assert_eq!(argmax(g), argmax(w), "{label} pos={t}: argmax mismatch");
    }
}

fn paged_logits_seq(
    engine: &ComputeEngine,
    model: &Qwen4PagedModel,
    cache: &mut Conversations,
    tokens: &[u32],
    chunk: usize,
    keep_at: Option<usize>,
) -> (Vec<Vec<f32>>, usize) {
    let begin = cache
        .begin(engine, tokens, tokens.len() + 8)
        .expect("begin");
    let reused = begin.sequence.len();
    let mut seq = begin.sequence;
    let mut out = Vec::new();
    let mut cursor = reused;
    let vocab = model.config().vocab;
    while cursor < tokens.len() {
        let mut take = chunk.min(tokens.len() - cursor);
        if let Some(k) = keep_at {
            if cursor < k && cursor + take > k {
                take = k - cursor;
            }
        }
        let slice = &tokens[cursor..cursor + take];
        let flat = run_one(engine, model, cache, &mut seq, slice, Wanted::All).expect("logits");
        out.extend(flat.chunks_exact(vocab).map(ToOwned::to_owned));
        cache
            .advance_model(model, engine, &mut seq, slice)
            .expect("advance_model");
        model.clear_verification_scratch();
        cursor += take;
        if keep_at == Some(cursor) {
            cache.keep(engine, &seq);
        }
    }
    cache.keep(engine, &seq);
    cache.finish(seq);
    (out, reused)
}

fn check_single_parity(
    label: &str,
    config: &Qwen4Config,
    source: Arc<dyn Qwen4Source>,
    tokens: &[u32],
) {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 256;
    let develop = ref_logits(&ctx, &engine, config, source.clone(), positions, tokens);
    let exact_ref = qwen4_cpu_f64_logits(config, source.clone(), positions, tokens);
    let paged = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source,
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: config.mtp_layers == 1,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load paged");
    let limits_f32 = CacheLimits {
        bytes: 128 << 20,
        context: positions,
        chunk: 64,
        dtype: DType::FP32,
        max_states: Some(16),
    };
    let mut cache_f32_1 = Conversations::new(&paged, &engine, limits_f32).expect("cache f32");
    let (f32_base, _) = paged_logits_seq(&engine, &paged, &mut cache_f32_1, tokens, 1, None);
    for chunk in [tokens.len(), 5] {
        let mut cache_f32 = Conversations::new(&paged, &engine, limits_f32).expect("cache f32");
        let (got_f32, _) = paged_logits_seq(&engine, &paged, &mut cache_f32, tokens, chunk, None);
        check_logits_parity(
            &format!("{label} FP32-KV chunk={chunk} vs chunk=1"),
            &got_f32,
            &f32_base,
            2e-6,
        );
    }

    let limits = CacheLimits {
        bytes: 128 << 20,
        context: positions,
        chunk: 64,
        dtype: DType::FP16,
        max_states: Some(16),
    };

    for chunk in [tokens.len(), 5, 1] {
        let mut cache = Conversations::new(&paged, &engine, limits).expect("cache");
        let (got, reused) = paged_logits_seq(&engine, &paged, &mut cache, tokens, chunk, None);
        assert_eq!(reused, 0);
        check_fp16_kv_against_exact_ref(
            &format!("{label} FP16-KV chunk={chunk} cache=off"),
            &develop,
            &got,
            &exact_ref,
        );
    }

    let mut cache = Conversations::new(&paged, &engine, limits).expect("cache");
    let split = 9;
    let (_, reused0) = paged_logits_seq(&engine, &paged, &mut cache, &tokens[..split], 4, None);
    assert_eq!(reused0, 0);
    let (got_tail, reused1) = paged_logits_seq(&engine, &paged, &mut cache, tokens, 3, Some(split));
    assert_eq!(reused1, split);
    check_fp16_kv_against_exact_ref(
        &format!("{label} FP16-KV cache=on"),
        &develop[split..],
        &got_tail,
        &exact_ref[split..],
    );
}

/// Compares both `develop`'s `Qwen4Model` and `Qwen4PagedModel` against the exact
/// PyTorch `transformers` reference (`logits_{run}.npy`) for FP32-KV and FP16-KV
/// (both `f16_weights = false` and default `f16_weights = true`), printing
/// `develop_vs_ref`, `paged_vs_ref`, and `paged_vs_develop` and enforcing
/// `paged_vs_ref <= 2 * develop_vs_ref`.
fn check_transformers_ref_all_modes(label: &str, dir: &Path) {
    let config = load_config(dir);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(dir).expect("dir"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 64;
    let tokens_npy = read_npy(&dir.join("tokens.npy"));
    let (runs, seq) = (tokens_npy.shape[0], tokens_npy.shape[1]);

    // 1. FP32 weights + FP32 KV cache: exact match to transformers reference (<= 5e-6).
    let paged_f32 = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source.clone(),
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: false,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load paged f32 for py ref");
    let limits_f32 = CacheLimits {
        bytes: 128 << 20,
        context: positions,
        chunk: 64,
        dtype: DType::FP32,
        max_states: Some(8),
    };
    let mut f64_runs: Vec<Vec<Vec<f64>>> = Vec::with_capacity(runs);
    for run in 0..runs {
        let want_py = read_npy(&dir.join(format!("logits_{run}.npy")));
        let tok_seq: Vec<u32> = (0..seq)
            .map(|t| tokens_npy.data[run * seq + t] as u32)
            .collect();
        let cpu_f64 = qwen4_cpu_f64_logits(&config, source.clone(), positions, &tok_seq);
        // Cross-check the independent CPU f64 reference against PyTorch transformers f32 logits.
        let mut f64_vs_py = 0.0f64;
        for (t, row) in cpu_f64.iter().enumerate() {
            let py_row = &want_py.data[t * config.vocab..(t + 1) * config.vocab];
            let py_f32: Vec<f32> = py_row.iter().map(|&v| v as f32).collect();
            f64_vs_py = f64_vs_py.max(max_rel_diff_f64_ref(&py_f32, row));
        }
        assert!(
            f64_vs_py.is_finite() && f64_vs_py <= 5e-6,
            "{label} run={run}: CPU f64 ref vs transformers f32 diverged: {f64_vs_py:e}"
        );
        f64_runs.push(cpu_f64);
    }

    let mut worst_f32 = 0.0f64;
    for (run, exact_ref) in f64_runs.iter().enumerate() {
        let tok_seq: Vec<u32> = (0..seq)
            .map(|t| tokens_npy.data[run * seq + t] as u32)
            .collect();
        for chunk in [seq, 5, 1] {
            let mut cache = Conversations::new(&paged_f32, &engine, limits_f32).expect("cache");
            let (got, _) = paged_logits_seq(&engine, &paged_f32, &mut cache, &tok_seq, chunk, None);
            for (t, g) in got.iter().enumerate() {
                let rel = max_rel_diff_f64_ref(g, &exact_ref[t]);
                assert!(
                    rel.is_finite() && rel <= 5e-6,
                    "{label} FP32-KV run={run} chunk={chunk} pos={t} vs f64 ref: rel={rel:e} > 5e-6"
                );
                worst_f32 = worst_f32.max(rel);
            }
        }
    }
    eprintln!(
        "{label}: FP32-weights FP32-KV vs independent f64 ref: worst_rel={worst_f32:.3e} <= 5e-6"
    );

    // 2. FP16 KV cache (both f16_weights=false and default f16_weights=true):
    // compare BOTH develop's Qwen4Model and Qwen4PagedModel against the exact transformers
    // reference so the limit is grounded at 2 * develop_vs_ref.
    let limits_f16 = CacheLimits {
        bytes: 128 << 20,
        context: positions,
        chunk: 64,
        dtype: DType::FP16,
        max_states: Some(8),
    };
    let paged_f16 = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source.clone(),
        Qwen4PagedOptions {
            f16_weights: true,
            positions,
            draft: false,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load paged f16 for py ref");

    for (f16_weights, paged_model) in [(false, &paged_f32), (true, &paged_f16)] {
        let mut dev_worst = 0.0f64;
        let mut paged_worst = 0.0f64;
        let mut pair_worst = 0.0f64;
        for (run, exact_ref) in f64_runs.iter().enumerate() {
            let tok_seq: Vec<u32> = (0..seq)
                .map(|t| tokens_npy.data[run * seq + t] as u32)
                .collect();
            // Run develop's own Qwen4Model (1-row step AND chunk=5 prefill_chunked for f16).
            let mut dev_step_model = Qwen4Model::build(
                &ctx,
                config.clone(),
                source.clone(),
                Qwen4Options {
                    f16_weights,
                    positions,
                    expert_slots: 0,
                    q4_experts: true,
                    ..Qwen4Options::default()
                },
            )
            .expect("build develop ref");
            let mut dev_step = Vec::with_capacity(seq);
            for &tok in &tok_seq {
                dev_step.push(dev_step_model.step(&ctx, &engine, tok).expect("dev step"));
            }
            dev_worst = dev_worst.max(max_rel_seq_f64(&dev_step, exact_ref));

            // Also run develop's multi-row prefill_chunked (chunk=seq and chunk=5) so
            // ordinary_vs_f64 captures multi-row cooperative rounding on the final row too.
            for dev_chunk in [seq, 5] {
                let mut dev_chunk_model = Qwen4Model::build(
                    &ctx,
                    config.clone(),
                    source.clone(),
                    Qwen4Options {
                        f16_weights,
                        positions,
                        expert_slots: 0,
                        q4_experts: true,
                        ..Qwen4Options::default()
                    },
                )
                .expect("build develop chunk ref");
                let dev_last = dev_chunk_model
                    .prefill_chunked(&ctx, &engine, &tok_seq, dev_chunk)
                    .expect("dev chunk");
                dev_worst = dev_worst.max(max_rel_diff_f64_ref(&dev_last, &exact_ref[seq - 1]));
            }

            for chunk in [seq, 5, 1] {
                let mut cache =
                    Conversations::new(paged_model, &engine, limits_f16).expect("cache");
                let (got, _) =
                    paged_logits_seq(&engine, paged_model, &mut cache, &tok_seq, chunk, None);
                paged_worst = paged_worst.max(max_rel_seq_f64(&got, exact_ref));
                pair_worst = pair_worst.max(max_rel_seq_f32(&got, &dev_step));
                for (t, (g, d)) in got.iter().zip(&dev_step).enumerate() {
                    assert_eq!(
                        argmax(g),
                        argmax(d),
                        "{label} f16_weights={f16_weights} FP16-KV run={run} chunk={chunk} pos={t}: argmax mismatch"
                    );
                }
            }
        }
        let limit = 2.0 * dev_worst;
        eprintln!(
            "{label} (f16_weights={f16_weights}, FP16-KV) vs independent f64 ref: \
             ordinary_vs_f64={dev_worst:.3e} ours_vs_f64={paged_worst:.3e} \
             ours_vs_ordinary={pair_worst:.3e} (limit=2*ordinary={limit:.3e})"
        );
        assert!(
            dev_worst.is_finite() && paged_worst.is_finite() && paged_worst <= limit,
            "{label} f16_weights={f16_weights} FP16-KV: ours_vs_f64={paged_worst:e} > 2*ordinary_vs_f64 ({limit:e}) \
             [ordinary_vs_f64={dev_worst:e}, ours_vs_ordinary={pair_worst:e}]"
        );
    }
}

#[test]
#[ignore = "needs GPU and FERROTENSOR_QWEN4_TINY_FIXTURE + FERROTENSOR_QWEN4_TINY_PACK"]
fn single_sequence_parity_vs_qwen4_model() {
    let tokens: Vec<u32> = (0..18).map(|i| (i * 13 + 7) % 256).collect();
    let Some(tiny) = fixture_dir("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let Some(pack) = fixture_file("FERROTENSOR_QWEN4_TINY_PACK") else {
        return;
    };

    check_transformers_ref_all_modes("tiny", &tiny);
    check_single_parity(
        "tiny",
        &load_config(&tiny),
        Arc::new(DirSource::open(&tiny).expect("tiny dir")),
        &tokens,
    );
    check_single_parity(
        "tiny.ft.gguf",
        &load_pack_config(&pack),
        Arc::new(PackSource::open(&pack).expect("tiny pack")),
        &tokens,
    );
}

#[test]
#[ignore = "needs GPU and FERROTENSOR_QWEN4_ASYM_FIXTURE"]
fn single_sequence_parity_asym_fixture() {
    let tokens: Vec<u32> = (0..18).map(|i| (i * 13 + 7) % 256).collect();
    let Some(asym) = fixture_dir("FERROTENSOR_QWEN4_ASYM_FIXTURE") else {
        return;
    };
    check_transformers_ref_all_modes("tiny_asym", &asym);
    check_single_parity(
        "tiny_asym",
        &load_config(&asym),
        Arc::new(DirSource::open(&asym).expect("asym dir")),
        &tokens,
    );
}

#[test]
#[ignore = "needs GPU and FERROTENSOR_QWEN4_TINY_FIXTURE + FERROTENSOR_QWEN4_TINY_PACK"]
fn default_f16_weights_parity_vs_qwen4_model() {
    let Some(tiny) = fixture_dir("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let Some(pack) = fixture_file("FERROTENSOR_QWEN4_TINY_PACK") else {
        return;
    };
    let tokens: Vec<u32> = (0..18).map(|i| (i * 13 + 7) % 256).collect();
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 128;

    for (label, config, source) in [
        (
            "tiny_f16_weights",
            load_config(&tiny),
            Arc::new(DirSource::open(&tiny).expect("tiny dir")) as Arc<dyn Qwen4Source>,
        ),
        (
            "pack_f16_weights",
            load_pack_config(&pack),
            Arc::new(PackSource::open(&pack).expect("tiny pack")) as Arc<dyn Qwen4Source>,
        ),
    ] {
        // Independent pure-CPU IEEE-754 f64 reference for this source.
        let exact_ref = qwen4_cpu_f64_logits(&config, source.clone(), positions, &tokens);

        // develop's f16_weights + FP16-KV path (1-row step AND chunk=5 prefill_chunked).
        let mut ref_model = Qwen4Model::build(
            &ctx,
            config.clone(),
            source.clone(),
            Qwen4Options {
                f16_weights: true,
                positions,
                expert_slots: 0,
                q4_experts: true,
                ..Qwen4Options::default()
            },
        )
        .expect("build f16 ref");
        let mut dev_step = Vec::with_capacity(tokens.len());
        for &tok in &tokens {
            dev_step.push(ref_model.step(&ctx, &engine, tok).expect("ref step"));
        }
        let mut dev_chunk_model = Qwen4Model::build(
            &ctx,
            config.clone(),
            source.clone(),
            Qwen4Options {
                f16_weights: true,
                positions,
                expert_slots: 0,
                q4_experts: true,
                ..Qwen4Options::default()
            },
        )
        .expect("build f16 chunk ref");
        let dev_chunk_last = dev_chunk_model
            .prefill_chunked(&ctx, &engine, &tokens, 5)
            .expect("dev chunk");
        let dev_rel = max_rel_seq_f64(&dev_step, &exact_ref).max(max_rel_diff_f64_ref(
            &dev_chunk_last,
            &exact_ref[tokens.len() - 1],
        ));

        // Exercise default Qwen4PagedOptions (f16_weights = true).
        let opts = Qwen4PagedOptions {
            positions,
            draft: false,
            ..Qwen4PagedOptions::default()
        };
        assert!(opts.f16_weights);
        let paged =
            Qwen4PagedModel::load(ctx.clone(), &engine, config, source, opts).expect("load f16");
        let limits = CacheLimits {
            bytes: 128 << 20,
            context: positions,
            chunk: 64,
            dtype: DType::FP16,
            max_states: Some(8),
        };
        let mut cache = Conversations::new(&paged, &engine, limits).expect("cache");
        let (got, _) = paged_logits_seq(&engine, &paged, &mut cache, &tokens, 5, None);
        let paged_rel = max_rel_seq_f64(&got, &exact_ref);
        let pair_rel = max_rel_seq_f32(&got, &dev_step);
        let limit = 2.0 * dev_rel;
        eprintln!(
            "{label}: ordinary_vs_f64={dev_rel:.3e} ours_vs_f64={paged_rel:.3e} ours_vs_ordinary={pair_rel:.3e} (limit=2*ordinary={limit:.3e})"
        );
        assert!(
            dev_rel.is_finite() && paged_rel.is_finite() && paged_rel <= limit,
            "{label}: ours_vs_f64={paged_rel:e} > 2*ordinary_vs_f64 ({limit:e})"
        );
        for (t, (g, d)) in got.iter().zip(&dev_step).enumerate() {
            assert_eq!(argmax(g), argmax(d), "{label} pos={t}: argmax mismatch");
        }
    }
}

#[test]
#[ignore = "needs GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn concurrent_four_sequences_prefix_cache_and_page_boundary() {
    let Some(draft) = fixture_dir("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
        return;
    };
    let config = load_config(&draft);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&draft).expect("draft dir"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 256;
    let model = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config,
        source,
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: true,
            draft_depth: 2,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load draft paged");
    assert!(model.has_mtp());
    let shapes = model.layer_shapes().expect("shapes");
    assert_eq!(shapes.len(), 2);
    assert!(!shapes[0].draft && shapes[1].draft);

    let limits = CacheLimits {
        bytes: 256 << 20,
        context: positions,
        chunk: 256,
        dtype: DType::FP32,
        max_states: Some(16),
    };

    // T1: exact page boundary T = PAGE (128). Keep a 128-token prefix, then branch two
    // sibling sequences from it and verify group 1 (draft) copies partial page 0 while
    // group 0 (main) shares full page 0 in place.
    let prefix: Vec<u32> = (0..PAGE).map(|i| (i * 5 + 3) as u32 % 256).collect();
    let mut prompts: Vec<Vec<u32>> = (0..4)
        .map(|s| {
            let mut p = prefix.clone();
            p.extend((0..4).map(|j| ((s * 31 + j * 11 + 19) % 256) as u32));
            p
        })
        .collect();
    prompts[3].truncate(24);
    prompts[3].extend((0..6).map(|j| (90 + j) as u32));

    // Independent baseline tokens (6 greedy decode steps per prompt).
    let decode_steps = 6;
    let mut solo_cache = Conversations::new(&model, &engine, limits).expect("solo cache");
    let mut solo_tokens = Vec::new();
    for prompt in &prompts {
        let mut seq = solo_cache
            .begin(&engine, prompt, prompt.len() + decode_steps + 4)
            .expect("solo begin")
            .sequence;
        let rem = &prompt[seq.len()..];
        let mut last = argmax(&step_and_advance(
            &engine,
            &model,
            &mut solo_cache,
            &mut seq,
            rem,
        )) as u32;
        let mut gen = vec![last];
        for _ in 1..decode_steps {
            last = argmax(&step_and_advance(
                &engine,
                &model,
                &mut solo_cache,
                &mut seq,
                std::slice::from_ref(&last),
            )) as u32;
            gen.push(last);
        }
        solo_cache.finish(seq);
        solo_tokens.push(gen);
    }

    // Concurrent batch with shared exact-boundary prefix kept at T = PAGE.
    let mut batch_cache = Conversations::new(&model, &engine, limits).expect("batch cache");
    {
        let mut s0 = batch_cache
            .begin(&engine, &prefix, PAGE + 16)
            .expect("prefix begin")
            .sequence;
        step_and_advance(&engine, &model, &mut batch_cache, &mut s0, &prefix);
        batch_cache.keep(&engine, &s0);
        batch_cache.finish(s0);
    }

    let mut seqs = Vec::new();
    let mut reused = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        let begin = batch_cache
            .begin(&engine, prompt, prompt.len() + decode_steps + 4)
            .expect("batch begin");
        if i < 3 {
            assert_eq!(begin.sequence.len(), PAGE, "seq {i} reuses exact page");
            assert_eq!(begin.copies.len(), 1, "seq {i} copies draft partial page");
            assert_eq!(begin.copies[0].group, 1);
        }
        reused.push(begin.sequence.len());
        seqs.push(begin.sequence);
    }
    let mut gen_lists: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let step_batch = |cache: &mut Conversations, seqs: &mut [Sequence], slices: &[&[u32]]| {
        let mut parts: Vec<Part<'_>> = seqs
            .iter_mut()
            .zip(slices)
            .map(|(sequence, ids)| Part {
                sequence,
                ids,
                logits: Wanted::Last,
            })
            .collect();
        let flat = model
            .read_logits(
                &cache
                    .run(&model, &engine, &mut parts)
                    .expect("batch")
                    .expect("logits"),
            )
            .expect("read");
        let vocab = model.config().vocab;
        let mut picked = Vec::with_capacity(slices.len());
        for (i, ids) in slices.iter().enumerate() {
            let id = argmax(&flat[i * vocab..(i + 1) * vocab]) as u32;
            cache
                .advance_model(&model, &engine, &mut seqs[i], ids)
                .expect("adv");
            picked.push(id);
        }
        picked
    };

    // Step 0: mixed prefill of all 4 sequences (3 short tails + 1 longer prompt).
    let rems: Vec<&[u32]> = prompts
        .iter()
        .zip(&seqs)
        .map(|(p, s)| &p[s.len()..])
        .collect();
    let mut last_ids = step_batch(&mut batch_cache, &mut seqs, &rems);
    for (g, &id) in gen_lists.iter_mut().zip(&last_ids) {
        g.push(id);
    }

    // Exercise MTP draft across the 3 sequences at T = 132 (past the exact boundary)
    // to confirm draft writes do not corrupt sibling caches.
    {
        let mut blocks: Vec<_> = seqs
            .iter_mut()
            .take(3)
            .zip(last_ids.iter().copied())
            .collect();
        let draft_out = batch_cache
            .draft(&model, &engine, &mut blocks)
            .expect("draft past page boundary");
        assert_eq!(draft_out.included, vec![0, 1, 2]);
        assert_eq!(draft_out.tensors.len(), 2);
    }

    // Decode steps 1..decode_steps in one batch across all 4 sequences.
    for _ in 1..decode_steps {
        let cur = last_ids.clone();
        let slices: Vec<&[u32]> = cur.iter().map(std::slice::from_ref).collect();
        last_ids = step_batch(&mut batch_cache, &mut seqs, &slices);
        for (g, &id) in gen_lists.iter_mut().zip(&last_ids) {
            g.push(id);
        }
    }
    for seq in seqs {
        batch_cache.finish(seq);
    }
    assert_eq!(gen_lists, solo_tokens, "reused={reused:?}");
    eprintln!("concurrent N=4 + T1 page boundary passed (reused={reused:?})");
}

#[test]
#[ignore = "needs GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn drafter_partial_acceptance_all_counts_and_empty_guard() {
    let Some(draft) = fixture_dir("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
        return;
    };
    let config = load_config(&draft);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&draft).expect("draft dir"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 128;
    let model = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source.clone(),
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: true,
            draft_depth: 4,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load draft");
    let block = model.block();
    assert_eq!(block, 5);
    let limits = CacheLimits {
        bytes: 128 << 20,
        context: positions,
        chunk: 64,
        dtype: DType::FP16,
        max_states: Some(16),
    };

    // T2: len == 0 guard must return empty proposals safely.
    {
        let mut cache = Conversations::new(&model, &engine, limits).expect("cache");
        let mut empty = cache.begin(&engine, &[1, 2], 32).expect("begin").sequence;
        assert!(empty.is_empty());
        let out = cache
            .draft(&model, &engine, &mut [(&mut empty, 1)])
            .expect("empty draft");
        assert!(out.tensors.is_empty());
        assert!(out.included.is_empty());
        cache.finish(empty);
    }

    // Batched drafter check over 2 sequences returns K=4 tensors in one submission.
    {
        let mut cache = Conversations::new(&model, &engine, limits).expect("cache");
        let mut s0 = cache.begin(&engine, &[5, 6], 32).expect("b0").sequence;
        let mut s1 = cache.begin(&engine, &[9, 10, 11], 32).expect("b1").sequence;
        let mut parts = [
            Part {
                sequence: &mut s0,
                ids: &[5, 6],
                logits: Wanted::Last,
            },
            Part {
                sequence: &mut s1,
                ids: &[9, 10, 11],
                logits: Wanted::Last,
            },
        ];
        let _ = cache.run(&model, &engine, &mut parts).expect("prefill");
        cache
            .advance_model(&model, &engine, &mut s0, &[5, 6])
            .expect("adv0");
        cache
            .advance_model(&model, &engine, &mut s1, &[9, 10, 11])
            .expect("adv1");
        let last = [7u32, 12u32];
        let mut blocks = [(&mut s0, last[0]), (&mut s1, last[1])];
        let pass = cache.draft(&model, &engine, &mut blocks).expect("draft");
        assert_eq!(pass.included, vec![0, 1]);
        assert_eq!(pass.tensors.len(), 4);
        let refs: Vec<&UnifiedTensor> = pass.tensors.iter().collect();
        let read = pollster::block_on(UnifiedTensor::read_many(&ctx, &refs)).expect("read");
        let proposals = pass.choose(&model, &last, &read);
        assert_eq!(proposals.len(), 2);
        for p in &proposals {
            assert_eq!(p.len(), 4);
            for item in p {
                assert!(item.id < config.vocab as u32);
                assert!(item.sure.is_finite() && (0.0..=1.0).contains(&item.sure));
            }
        }
        cache.finish(s0);
        cache.finish(s1);
    }

    // Verify paged MTP draft proposals match Qwen4Model::mtp_chain exact token guesses
    // on the same Q4 draft pack rather than only checking vocabulary range.
    {
        let draft_pack = draft.join("model.ft.gguf");
        assert!(
            draft_pack.is_file(),
            "missing draft model.ft.gguf: {}",
            draft_pack.display()
        );
        let pack_src: Arc<dyn Qwen4Source> =
            Arc::new(PackSource::open(&draft_pack).expect("draft pack"));
        let pack_cfg = load_pack_config(&draft_pack);
        let pack_paged = Qwen4PagedModel::load(
            ctx.clone(),
            &engine,
            pack_cfg.clone(),
            pack_src.clone(),
            Qwen4PagedOptions {
                f16_weights: false,
                positions,
                draft: true,
                draft_depth: 4,
                ..Qwen4PagedOptions::default()
            },
        )
        .expect("load draft pack paged");
        let mut cache = Conversations::new(&pack_paged, &engine, limits).expect("pack cache");
        let mut s0 = cache.begin(&engine, &[5, 6], 32).expect("p0").sequence;
        let mut s1 = cache.begin(&engine, &[9, 10, 11], 32).expect("p1").sequence;
        let mut parts = [
            Part {
                sequence: &mut s0,
                ids: &[5, 6],
                logits: Wanted::Last,
            },
            Part {
                sequence: &mut s1,
                ids: &[9, 10, 11],
                logits: Wanted::Last,
            },
        ];
        let _ = cache
            .run(&pack_paged, &engine, &mut parts)
            .expect("prefill");
        cache
            .advance_model(&pack_paged, &engine, &mut s0, &[5, 6])
            .expect("adv0");
        cache
            .advance_model(&pack_paged, &engine, &mut s1, &[9, 10, 11])
            .expect("adv1");
        let last = [7u32, 12u32];
        let mut blocks = [(&mut s0, last[0]), (&mut s1, last[1])];
        let pass = cache
            .draft(&pack_paged, &engine, &mut blocks)
            .expect("pack draft");
        let refs: Vec<&UnifiedTensor> = pass.tensors.iter().collect();
        let read = pollster::block_on(UnifiedTensor::read_many(&ctx, &refs)).expect("read");
        let proposals = pass.choose(&pack_paged, &last, &read);
        for (i, (prompt, tail)) in [(&[5u32, 6][..], last[0]), (&[9u32, 10, 11][..], last[1])]
            .into_iter()
            .enumerate()
        {
            let mut ref_m = Qwen4Model::build(
                &ctx,
                pack_cfg.clone(),
                pack_src.clone(),
                Qwen4Options {
                    f16_weights: false,
                    positions,
                    expert_slots: 0,
                    q4_experts: true,
                    ..Qwen4Options::default()
                },
            )
            .expect("build mtp ref");
            ref_m.enable_mtp(&ctx, 0, false).expect("enable mtp");
            ref_m
                .enable_mtp_chain(
                    &ctx,
                    0..0,
                    MtpChainOptions {
                        exact: true,
                        least_chance: 0.0,
                        ..MtpChainOptions::default()
                    },
                )
                .expect("enable mtp chain");
            for pair in prompt.windows(2) {
                ref_m.step(&ctx, &engine, pair[0]).expect("ref step");
                ref_m
                    .mtp_next(&ctx, &engine, pair[1], false)
                    .expect("ref fill");
            }
            ref_m
                .step(&ctx, &engine, *prompt.last().unwrap())
                .expect("ref last");
            let want_chain = ref_m
                .mtp_chain(&ctx, &engine, &[tail], 4)
                .expect("ref mtp_chain");
            let got_ids: Vec<u32> = proposals[i].iter().map(|item| item.id).collect();
            assert_eq!(
                got_ids, want_chain,
                "seq {i}: paged MTP draft IDs must match Qwen4Model::mtp_chain"
            );
        }
        cache.finish(s0);
        cache.finish(s1);
    }

    // All partial acceptance counts 1..=block from both start_pos == 0 and start_pos > 0,
    // plus retry safety (calling run twice before advance_model).
    let prefix: Vec<u32> = vec![1, 4, 9, 16];
    let verify_block: Vec<u32> = vec![20, 21, 22, 23, 24];
    let follow: Vec<u32> = vec![31, 32, 33];

    for accepted in 1..=block {
        let seq_tokens = [&prefix[..], &verify_block[..accepted], &follow[..]].concat();
        let ref_seq = ref_logits(
            &ctx,
            &engine,
            &config,
            source.clone(),
            positions,
            &seq_tokens,
        );
        let f64_seq = qwen4_cpu_f64_logits(&config, source.clone(), positions, &seq_tokens);
        let mut cache = Conversations::new(&model, &engine, limits).expect("cache");
        let mut seq = cache.begin(&engine, &[0], 64).expect("begin").sequence;
        step_and_advance(&engine, &model, &mut cache, &mut seq, &prefix);
        // Run drafter so MTP KV and krows match real serving flow.
        let mut blocks = [(&mut seq, verify_block[0])];
        let _ = cache.draft(&model, &engine, &mut blocks).expect("draft");
        // Retry safety (T6): run Wanted::All twice before advance_model.
        for _ in 0..2 {
            let _ = run_one(
                &engine,
                &model,
                &mut cache,
                &mut seq,
                &verify_block,
                Wanted::All,
            );
        }
        cache
            .advance_model(&model, &engine, &mut seq, &verify_block[..accepted])
            .expect("partial advance");
        model.clear_verification_scratch();
        check_follow(
            &engine,
            &model,
            &mut cache,
            &mut seq,
            &follow,
            (
                &ref_seq[prefix.len() + accepted..],
                &f64_seq[prefix.len() + accepted..],
            ),
            &format!("start={} accepted={accepted}", prefix.len()),
        );
        cache.finish(seq);
    }

    // Verify start_pos == 0 partial acceptance against develop and CPU f64 reference too.
    for accepted in 1..=block {
        let solo_tokens = [&verify_block[..accepted], &follow[..]].concat();
        let dev_solo = ref_logits(
            &ctx,
            &engine,
            &config,
            source.clone(),
            positions,
            &solo_tokens,
        );
        let f64_solo = qwen4_cpu_f64_logits(&config, source.clone(), positions, &solo_tokens);
        let mut cache = Conversations::new(&model, &engine, limits).expect("cache");
        let mut seq = cache.begin(&engine, &[0], 64).expect("begin").sequence;
        let _ = run_one(
            &engine,
            &model,
            &mut cache,
            &mut seq,
            &verify_block,
            Wanted::All,
        );
        cache
            .advance_model(&model, &engine, &mut seq, &verify_block[..accepted])
            .expect("partial adv0");
        model.clear_verification_scratch();
        check_follow(
            &engine,
            &model,
            &mut cache,
            &mut seq,
            &follow,
            (&dev_solo[accepted..], &f64_solo[accepted..]),
            &format!("fresh accepted={accepted}"),
        );
        cache.finish(seq);
    }
    eprintln!("drafter partial acceptance 1..={block} (fresh + prefix + retry + len==0) passed");
}

#[test]
#[ignore = "needs GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn qsa_sparse_indexer_and_partial_rollback_match_qwen4_model() {
    let Some(draft) = fixture_dir("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
        return;
    };
    let mut config = load_config(&draft);
    // Shrink QSA budget so dense_tokens = 11 and group boundaries (4, 8, 12, 16) trigger quickly.
    config.indexer.budget = 8;
    assert_eq!(config.dense_tokens(), 11);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&draft).expect("draft dir"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 64;
    let tokens: Vec<u32> = (0..22).map(|i| (i * 17 + 3) % 256).collect();
    let develop = ref_logits(&ctx, &engine, &config, source.clone(), positions, &tokens);
    let exact_ref = qwen4_cpu_f64_logits(&config, source.clone(), positions, &tokens);
    let model = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config,
        source,
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: true,
            draft_depth: 2,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load qsa paged");
    let limits = CacheLimits {
        bytes: 128 << 20,
        context: positions,
        chunk: 64,
        dtype: DType::FP16,
        max_states: Some(16),
    };
    let mut cache = Conversations::new(&model, &engine, limits).expect("cache");
    let (got, _) = paged_logits_seq(&engine, &model, &mut cache, &tokens, 5, None);
    check_fp16_kv_against_exact_ref("QSA FP16-KV", &develop, &got, &exact_ref);

    // Verify partial acceptance crossing a 4-token QSA group boundary past dense_tokens.
    let (prefix, verify, accepted) = (&tokens[..10], &tokens[10..15], 3usize);
    let mut seq = cache.begin(&engine, &[0], 48).expect("begin").sequence;
    step_and_advance(&engine, &model, &mut cache, &mut seq, prefix);
    let _ = run_one(&engine, &model, &mut cache, &mut seq, verify, Wanted::All);
    cache
        .advance_model(&model, &engine, &mut seq, &verify[..accepted])
        .expect("qsa partial adv");
    model.clear_verification_scratch();
    let mut follow_got = Vec::new();
    for &tok in &tokens[13..18] {
        follow_got.push(step_and_advance(
            &engine,
            &model,
            &mut cache,
            &mut seq,
            std::slice::from_ref(&tok),
        ));
    }
    check_fp16_kv_against_exact_ref(
        "QSA rollback",
        &develop[13..18],
        &follow_got,
        &exact_ref[13..18],
    );
    cache.finish(seq);
    eprintln!("QSA sparse indexer + partial group-boundary rollback passed");
}

#[test]
#[ignore = "needs GPU and FERROTENSOR_QWEN4_TINY_PACK"]
fn zero_host_readbacks_in_moe_and_nan_logit_rejection() {
    let Some(pack) = fixture_file("FERROTENSOR_QWEN4_TINY_PACK") else {
        return;
    };
    let config = load_pack_config(&pack);
    let source: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);

    // 1. f32 weights: 0 host readbacks on multi-row Wanted::None step.
    let model = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source.clone(),
        Qwen4PagedOptions {
            f16_weights: false,
            positions: 64,
            draft: false,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load paged pack");
    let limits = CacheLimits {
        bytes: 64 << 20,
        context: 64,
        chunk: 32,
        dtype: DType::FP32,
        max_states: Some(8),
    };
    let mut cache = Conversations::new(&model, &engine, limits).expect("cache");
    let mut seq = cache
        .begin(&engine, &[1, 2, 3, 4], 32)
        .expect("begin")
        .sequence;
    let reads_before = ctx.gpu_counters().readbacks;
    let mut parts = [Part {
        sequence: &mut seq,
        ids: &[1, 2, 3, 4],
        logits: Wanted::None,
    }];
    let out = cache.run(&model, &engine, &mut parts).expect("run");
    assert!(out.is_none());
    let f32_reads = ctx.gpu_counters().readbacks - reads_before;
    assert_eq!(
        f32_reads, 0,
        "f32 forward_step with Wanted::None triggered {f32_reads} host readback(s)"
    );
    cache.finish(seq);

    // 2. Default f16 weights: 0 readbacks on 1-row step, and at most 1 readback (never 2+)
    // on multi-row steps when cooperative kernels dispatch (0 when scalar kernels run).
    let model_f16 = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config,
        source,
        Qwen4PagedOptions {
            f16_weights: true,
            positions: 64,
            draft: false,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load paged pack f16");
    let mut cache_f16 = Conversations::new(&model_f16, &engine, limits).expect("cache f16");
    let mut seq1 = cache_f16
        .begin(&engine, &[1, 2, 3, 4, 5], 32)
        .expect("begin f16")
        .sequence;
    // Warm up one step so lazy overflow-counter init (if any) is settled.
    let mut warm = [Part {
        sequence: &mut seq1,
        ids: &[1],
        logits: Wanted::None,
    }];
    let _ = cache_f16.run(&model_f16, &engine, &mut warm).expect("warm");
    cache_f16.advance(&mut seq1, &[1]).expect("advance warm");

    // 1-row f16 step: matvec does not dispatch coop -> 0 readbacks.
    let d0 = engine.coop_dispatches();
    let r0 = ctx.gpu_counters().readbacks;
    let mut one = [Part {
        sequence: &mut seq1,
        ids: &[2],
        logits: Wanted::None,
    }];
    let _ = cache_f16.run(&model_f16, &engine, &mut one).expect("1-row");
    cache_f16.advance(&mut seq1, &[2]).expect("advance 1-row");
    let f16_1row_reads = ctx.gpu_counters().readbacks - r0;
    let f16_1row_coop = engine.coop_dispatches() - d0;
    assert_eq!(
        f16_1row_reads,
        u64::from(f16_1row_coop > 0),
        "1-row f16 step readbacks={f16_1row_reads} (coop_dispatches={f16_1row_coop})"
    );

    // Multi-row f16 step (4 rows): 0 readbacks if no coop dispatched, 1 readback (never 2+) if coop dispatched.
    let d1 = engine.coop_dispatches();
    let r1 = ctx.gpu_counters().readbacks;
    let mut multi = [Part {
        sequence: &mut seq1,
        ids: &[3, 4, 5, 6],
        logits: Wanted::None,
    }];
    let _ = cache_f16
        .run(&model_f16, &engine, &mut multi)
        .expect("4-row");
    let f16_4row_reads = ctx.gpu_counters().readbacks - r1;
    let f16_4row_coop = engine.coop_dispatches() - d1;
    let max_expected = u64::from(f16_4row_coop > 0);
    assert_eq!(
        f16_4row_reads, max_expected,
        "4-row f16 step triggered {f16_4row_reads} readbacks (expected {max_expected}, coop_dispatches={f16_4row_coop})"
    );
    cache_f16.finish(seq1);

    // NaN logit rejection through both helper and read_logits.
    assert!(reject_nan_logits(&[0.5, -1.0, 2.0]).is_ok());
    assert!(reject_nan_logits(&[0.5, f32::NAN, 2.0]).is_err());
    let nan_tensor = ferrotensor_autograd::Tensor::frozen(
        ctx.clone(),
        UnifiedTensor::new(&ctx, &[0.0, f32::NAN, 1.0], &[1, 1, 3]),
    );
    assert!(model.read_logits(&nan_tensor).is_err());
    eprintln!(
        "readback counts passed: f32_4row={f32_reads} f16_1row={f16_1row_reads} f16_4row={f16_4row_reads} (coop_dispatches={f16_4row_coop})"
    );
}

#[test]
#[ignore = "needs GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn paged_verify_embed_and_bounds_regressions() {
    let Some(draft) = fixture_dir("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
        return;
    };
    let config = load_config(&draft);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&draft).expect("draft dir"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 128;

    // draft_depth == usize::MAX and 0 must be rejected during load.
    for bad_depth in [0usize, usize::MAX] {
        let res = Qwen4PagedModel::load(
            ctx.clone(),
            &engine,
            config.clone(),
            source.clone(),
            Qwen4PagedOptions {
                f16_weights: false,
                positions,
                draft: true,
                draft_depth: bad_depth,
                ..Qwen4PagedOptions::default()
            },
        );
        assert!(res.is_err(), "draft_depth={bad_depth} should fail");
    }

    // Target logits must match bit-for-bit with MTP enabled vs disabled.
    let model_no_mtp = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source.clone(),
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: false,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load without mtp");
    let model_mtp = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source.clone(),
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: true,
            draft_depth: 4,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load with mtp");
    let limits = CacheLimits {
        bytes: 128 << 20,
        context: positions,
        chunk: 64,
        dtype: DType::FP16,
        max_states: Some(16),
    };
    let tokens = [1u32, 4, 9, 16, 20, 21];
    let (logits_no_mtp, _) = {
        let mut cache = Conversations::new(&model_no_mtp, &engine, limits).expect("cache no mtp");
        paged_logits_seq(&engine, &model_no_mtp, &mut cache, &tokens, 64, None)
    };
    let (logits_mtp, _) = {
        let mut cache = Conversations::new(&model_mtp, &engine, limits).expect("cache mtp");
        paged_logits_seq(&engine, &model_mtp, &mut cache, &tokens, 64, None)
    };
    assert_eq!(logits_no_mtp.len(), logits_mtp.len());
    for (row, (a, b)) in logits_no_mtp.iter().zip(&logits_mtp).enumerate() {
        let a_bits: Vec<u32> = a.iter().copied().map(f32::to_bits).collect();
        let b_bits: Vec<u32> = b.iter().copied().map(f32::to_bits).collect();
        assert_eq!(a_bits, b_bits, "target logits differ at row {row}");
    }

    // Conversations::new must reject explicit max_states < 2 on stateful models.
    for bad_states in [0usize, 1] {
        let bad_limits = CacheLimits {
            max_states: Some(bad_states),
            ..limits
        };
        assert!(Conversations::new(&model_mtp, &engine, bad_limits).is_err());
    }

    // Two independent Conversations sharing one Qwen4PagedModel must interleave
    // verify and partial commit without corrupting each other's verification scratch.
    let prefix_a = [2u32, 5, 8];
    let verify_a = [11u32, 12, 13, 14, 15];
    let follow_a = [21u32, 22, 23];
    let prefix_b = [3u32, 7, 10];
    let verify_b = [31u32, 32, 33, 34, 35];
    let follow_b = [41u32, 42, 43];
    let acc_a = 2usize;
    let acc_b = 3usize;
    let seq_a_tokens = [&prefix_a[..], &verify_a[..acc_a], &follow_a[..]].concat();
    let seq_b_tokens = [&prefix_b[..], &verify_b[..acc_b], &follow_b[..]].concat();
    let ref_a = ref_logits(
        &ctx,
        &engine,
        &config,
        source.clone(),
        positions,
        &seq_a_tokens,
    );
    let ref_b = ref_logits(
        &ctx,
        &engine,
        &config,
        source.clone(),
        positions,
        &seq_b_tokens,
    );
    let f64_a = qwen4_cpu_f64_logits(&config, source.clone(), positions, &seq_a_tokens);
    let f64_b = qwen4_cpu_f64_logits(&config, source.clone(), positions, &seq_b_tokens);
    let mut cache_a = Conversations::new(&model_mtp, &engine, limits).expect("cache a");
    let mut cache_b = Conversations::new(&model_mtp, &engine, limits).expect("cache b");
    let mut seq_a = cache_a.begin(&engine, &[0], 64).expect("seq a").sequence;
    let mut seq_b = cache_b.begin(&engine, &[0], 64).expect("seq b").sequence;
    step_and_advance(&engine, &model_mtp, &mut cache_a, &mut seq_a, &prefix_a);
    step_and_advance(&engine, &model_mtp, &mut cache_b, &mut seq_b, &prefix_b);
    // Interleave Wanted::All verify steps before either commits.
    let _ = run_one(
        &engine,
        &model_mtp,
        &mut cache_a,
        &mut seq_a,
        &verify_a,
        Wanted::All,
    );
    let _ = run_one(
        &engine,
        &model_mtp,
        &mut cache_b,
        &mut seq_b,
        &verify_b,
        Wanted::All,
    );
    cache_a
        .advance_model(&model_mtp, &engine, &mut seq_a, &verify_a[..acc_a])
        .expect("partial commit a");
    cache_b
        .advance_model(&model_mtp, &engine, &mut seq_b, &verify_b[..acc_b])
        .expect("partial commit b");
    check_follow(
        &engine,
        &model_mtp,
        &mut cache_a,
        &mut seq_a,
        &follow_a,
        (
            &ref_a[prefix_a.len() + acc_a..],
            &f64_a[prefix_a.len() + acc_a..],
        ),
        "cache a",
    );
    check_follow(
        &engine,
        &model_mtp,
        &mut cache_b,
        &mut seq_b,
        &follow_b,
        (
            &ref_b[prefix_b.len() + acc_b..],
            &f64_b[prefix_b.len() + acc_b..],
        ),
        "cache b",
    );

    // Wanted::Last step followed by partial advance_model must fail cleanly.
    let _ = run_one(
        &engine,
        &model_mtp,
        &mut cache_a,
        &mut seq_a,
        &[51, 52, 53, 54, 55],
        Wanted::Last,
    );
    assert!(cache_a
        .advance_model(&model_mtp, &engine, &mut seq_a, &[51, 52])
        .is_err());

    // Mixed batch with one empty sequence still drafts for the non-empty sequence.
    let mut empty_seq = cache_b.begin(&engine, &[0], 32).expect("empty").sequence;
    assert!(empty_seq.is_empty());
    let last = [1u32, 44u32];
    let pass = cache_b
        .draft(
            &model_mtp,
            &engine,
            &mut [(&mut empty_seq, last[0]), (&mut seq_b, last[1])],
        )
        .expect("mixed draft");
    assert_eq!(pass.included, vec![1]);
    assert_eq!(pass.tensors.len(), 4);
    let refs: Vec<&UnifiedTensor> = pass.tensors.iter().collect();
    let read = pollster::block_on(UnifiedTensor::read_many(&ctx, &refs)).expect("read draft");
    let proposals = pass.choose(&model_mtp, &last, &read);
    assert_eq!(proposals.len(), 2);
    assert!(proposals[0].is_empty());
    assert_eq!(proposals[1].len(), 4);
    cache_b.finish(empty_seq);
    cache_a.finish(seq_a);
    cache_b.finish(seq_b);

    // Default PagedModel::commit_partial_states fails closed.
    struct DefaultPartialStub(Arc<WgpuContext>);
    impl PagedModel for DefaultPartialStub {
        fn device(&self) -> &Arc<WgpuContext> {
            &self.0
        }
        fn layer_shapes(&self) -> Result<Vec<ferrotensor_graph::paged::LayerShape>, String> {
            Ok(Vec::new())
        }
        fn forward_step(
            &self,
            _engine: &ComputeEngine,
            _ids: &[u32],
            _step: ferrotensor_graph::paged::Step<'_>,
            _outputs: &[u32],
        ) -> Result<ferrotensor_autograd::Tensor, String> {
            Err("unused".to_string())
        }
    }
    let stub = DefaultPartialStub(ctx.clone());
    let commit = ferrotensor_graph::paged::PartialStateCommit {
        cache_id: 1,
        verify_gen: 1,
        from_place: None,
        to_place: 1,
        start_pos: 0,
        accepted: 2,
        prev_tokens: [0, 0],
        states: &[],
    };
    assert!(stub.commit_partial_states(&engine, commit).is_err());
}

#[test]
#[ignore = "needs GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn long_prompt_past_dense_limit_refuses_without_indexer_and_selects_with_indexer() {
    let Some(draft) = fixture_dir("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
        return;
    };
    let mut config = load_config(&draft);
    config.indexer.budget = 8;
    assert_eq!(config.dense_tokens(), 11);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&draft).expect("draft dir"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % 256).collect();

    // Load with positions = 11 (== dense_tokens, indexer disabled): requesting a cache
    // with context = 24 (> 11) must be refused upfront when the cache is made.
    let dense_only = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source.clone(),
        Qwen4PagedOptions {
            f16_weights: false,
            positions: 11,
            draft: false,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load positions=11");
    assert_eq!(dense_only.positions(), 11);
    assert_eq!(dense_only.max_positions(), Some(11));
    let cap_err = Conversations::new(
        &dense_only,
        &engine,
        CacheLimits {
            bytes: 64 << 20,
            context: 24,
            chunk: 24,
            dtype: DType::FP32,
            max_states: Some(8),
        },
    )
    .err()
    .expect("cache context > model positions must be refused upfront");
    assert!(cap_err.contains("limit of 11 positions"), "{cap_err}");

    // With context == 11, an overlong conversation is refused on begin() without disturbing
    // a sibling conversation within 11 positions.
    let mut cache_short = Conversations::new(
        &dense_only,
        &engine,
        CacheLimits {
            bytes: 64 << 20,
            context: 11,
            chunk: 11,
            dtype: DType::FP32,
            max_states: Some(8),
        },
    )
    .expect("cache 11");
    let mut sibling = cache_short
        .begin(&engine, &prompt[..6], 11)
        .expect("sibling fits")
        .sequence;
    assert!(matches!(
        cache_short.begin(&engine, &prompt, 16),
        Err(Refused::TooLong(_))
    ));
    let sibling_logits = step_and_advance(
        &engine,
        &dense_only,
        &mut cache_short,
        &mut sibling,
        &prompt[..6],
    );
    assert!(sibling_logits.iter().all(|v| v.is_finite()));
    cache_short.finish(sibling);

    // Load with positions = 24 (> dense_tokens): sparse selection activates past token 11
    // and matches independent CPU f64 reference within 2 * ordinary_vs_f64.
    let develop = ref_logits(&ctx, &engine, &config, source.clone(), 24, &prompt);
    let exact_ref = qwen4_cpu_f64_logits(&config, source.clone(), 24, &prompt);
    let sparse_model = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config,
        source,
        Qwen4PagedOptions {
            f16_weights: false,
            positions: 24,
            draft: false,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load positions=24");
    let mut cache_long = Conversations::new(
        &sparse_model,
        &engine,
        CacheLimits {
            bytes: 64 << 20,
            context: 24,
            chunk: 24,
            dtype: DType::FP16,
            max_states: Some(8),
        },
    )
    .expect("cache long");
    let (got, _) = paged_logits_seq(&engine, &sparse_model, &mut cache_long, &prompt, 5, None);
    check_fp16_kv_against_exact_ref("sparse past dense_tokens=11", &develop, &got, &exact_ref);
}

#[test]
#[ignore = "needs GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn concurrent_prefill_nll_isolation_and_verify_scratch_cleanup() {
    let Some(draft) = fixture_dir("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
        return;
    };
    let config = load_config(&draft);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&draft).expect("draft dir"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 64;
    let model = Arc::new(
        Qwen4PagedModel::load(
            ctx.clone(),
            &engine,
            config,
            source,
            Qwen4PagedOptions {
                f16_weights: false,
                positions,
                draft: true,
                draft_depth: 2,
                ..Qwen4PagedOptions::default()
            },
        )
        .expect("load"),
    );
    let limits = CacheLimits {
        bytes: 64 << 20,
        context: positions,
        chunk: 32,
        dtype: DType::FP32,
        max_states: Some(8),
    };

    // Baseline solo prefill_nll.
    let prompt_a: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % 256).collect();
    let solo = {
        let mut cache = Conversations::new(model.as_ref(), &engine, limits).expect("solo cache");
        model
            .prefill_nll(&engine, &mut cache, &prompt_a, 3)
            .expect("solo nll")
    };

    // Run another Conversations concurrently against the same model while prefill_nll runs.
    let mut cache_a = Conversations::new(model.as_ref(), &engine, limits).expect("cache a");
    let mut cache_b = Conversations::new(model.as_ref(), &engine, limits).expect("cache b");
    let engine_b = ComputeEngine::new(&ctx);
    let model_b = Arc::clone(&model);
    let handle = std::thread::spawn(move || {
        for round in 0..4u32 {
            let other: Vec<u32> = (0..6).map(|i| (round * 13 + i * 5 + 1) % 256).collect();
            let mut seq = cache_b
                .begin(&engine_b, &other, 16)
                .expect("b begin")
                .sequence;
            let _ = step_and_advance(&engine_b, model_b.as_ref(), &mut cache_b, &mut seq, &other);
            cache_b.finish(seq);
        }
    });
    let concurrent = model
        .prefill_nll(&engine, &mut cache_a, &prompt_a, 3)
        .expect("concurrent nll");
    handle.join().expect("thread b");
    assert_eq!(concurrent.len(), solo.len());
    for (i, ((cn, ct), (sn, st))) in concurrent.iter().zip(&solo).enumerate() {
        assert_eq!(ct, st, "concurrent prefill_nll top1 differed at {i}");
        assert!(
            (cn - sn).abs() < 1e-6,
            "concurrent prefill_nll nll differed at {i}: {cn} vs {sn}"
        );
    }

    // Verify scratch cleanup on Conversations drop and finish without touching sibling caches.
    assert_eq!(model.verification_scratch_count(), 0);
    let mut ca = Conversations::new(model.as_ref(), &engine, limits).expect("ca");
    let mut cb = Conversations::new(model.as_ref(), &engine, limits).expect("cb");
    let mut sa = ca.begin(&engine, &[1], 32).expect("sa").sequence;
    let mut sb = cb.begin(&engine, &[2], 32).expect("sb").sequence;
    let _ = run_one(
        &engine,
        model.as_ref(),
        &mut ca,
        &mut sa,
        &[1, 2, 3],
        Wanted::All,
    );
    let _ = run_one(
        &engine,
        model.as_ref(),
        &mut cb,
        &mut sb,
        &[4, 5, 6],
        Wanted::All,
    );
    assert_eq!(model.verification_scratch_count(), 2);

    // Dropping ca while its sequence is still unadvanced must free ca's scratch and preserve cb's.
    drop(sa);
    drop(ca);
    assert_eq!(model.verification_scratch_count(), 1);
    cb.advance_model(model.as_ref(), &engine, &mut sb, &[4, 5])
        .expect("sibling partial commit must survive drop of ca");
    assert_eq!(model.verification_scratch_count(), 0);

    // Finishing an abandoned verified sequence also frees its scratch immediately.
    let _ = run_one(
        &engine,
        model.as_ref(),
        &mut cb,
        &mut sb,
        &[7, 8, 9],
        Wanted::All,
    );
    assert_eq!(model.verification_scratch_count(), 1);
    cb.finish(sb);
    assert_eq!(model.verification_scratch_count(), 0);
}

struct MiniFixtureOpts {
    attn1_hc_norm: f32,
    mixer_hc_norm: f32,
    mtp_mixer_hc_norm: f32,
    q8_tensor: Option<&'static str>,
    with_mtp: bool,
}

fn build_mini_qwen4_fixture(opts: MiniFixtureOpts) -> (Qwen4Config, Arc<dyn Qwen4Source>) {
    const H: usize = 128;
    const S: usize = 2;
    const T: usize = H * S;
    const LR: usize = 16;
    const HD: usize = 64;
    const E: usize = 8;
    const MI: usize = 16;
    const V: usize = 64;

    fn det(n: usize, seed: u64, scale: f32) -> Vec<f32> {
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

    struct MiniSource {
        tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
        experts: HashMap<(usize, usize), (Vec<f32>, Vec<f32>)>,
        q8_name: Option<&'static str>,
    }
    impl Qwen4Source for MiniSource {
        fn shape(&self, name: &str) -> Option<Vec<usize>> {
            self.tensors.get(name).map(|(s, _)| s.clone())
        }
        fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
            self.tensors
                .get(name)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| Qwen4Error(format!("missing {name}")))
        }
        fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
            let (shape, data) = self
                .tensors
                .get(name)
                .ok_or_else(|| Qwen4Error(format!("missing {name}")))?;
            let cols = shape[1];
            Ok(data[first * cols..(first + count) * cols].to_vec())
        }
        fn q8_rows(
            &self,
            name: &str,
            first: usize,
            count: usize,
        ) -> Result<Option<Q8Rows>, Qwen4Error> {
            if self.q8_name != Some(name) {
                return Ok(None);
            }
            let (shape, data) = self
                .tensors
                .get(name)
                .ok_or_else(|| Qwen4Error(format!("missing {name}")))?;
            let cols = shape[1];
            let slice = &data[first * cols..(first + count) * cols];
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
        fn expert(&self, l: usize, e: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
            self.experts
                .get(&(l, e))
                .cloned()
                .ok_or_else(|| Qwen4Error(format!("missing expert ({l},{e})")))
        }
    }

    let mtp_layers = usize::from(opts.with_mtp);
    let cfg = Qwen4Config::from_json(&format!(
        r#"{{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "text_config": {{
                "bos_token_id": 1, "eos_token_id": 1, "full_attention_interval": 2,
                "hc_count": {S}, "hc_lowrank": {LR}, "head_dim": {HD}, "heads_per_ngram": 8,
                "hidden_size": {H}, "indexer_budget": 8, "indexer_compress_ratio": 4,
                "indexer_head_dim": 64, "indexer_kv_heads": 1, "indexer_n_heads": 1,
                "layer_types": ["linear_attention", "indexed_attention"],
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16,
                "linear_num_key_heads": 2, "linear_num_value_heads": 2,
                "linear_value_head_dim": 16, "make_ngram_vocab_size_divisible_by": 512,
                "max_position_embeddings": 128, "moe_intermediate_size": {MI},
                "mtp_num_hidden_layers": {mtp_layers}, "ngram_size": 3, "ngram_vocab_size_base": 64,
                "norm_topk_prob": true, "num_attention_heads": 1, "num_experts": {E},
                "num_experts_per_tok": 2, "num_hidden_layers": 2, "num_key_value_heads": 1,
                "partial_rotary_factor": 0.5, "ple_conv_kernel_size": 4, "ple_embed_dim": 32,
                "ple_layer_ids": [], "rms_norm_eps": 1e-5,
                "rope_parameters": {{ "partial_rotary_factor": 0.5, "rope_theta": 10000.0 }},
                "shared_expert_intermediate_size": {MI}, "split_ngram_parts": 1,
                "tie_word_embeddings": false, "vocab_size": {V}
            }}
        }}"#
    ))
    .expect("cfg");

    struct MiniBuilder {
        tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
        seed: u64,
    }
    impl MiniBuilder {
        fn add(&mut self, name: String, shape: Vec<usize>, scale: f32) {
            let n: usize = shape.iter().product();
            self.seed += 1;
            self.tensors.insert(name, (shape, det(n, self.seed, scale)));
        }
        fn add_c(&mut self, name: String, shape: Vec<usize>, val: f32) {
            let n: usize = shape.iter().product();
            self.tensors.insert(name, (shape, vec![val; n]));
        }
    }
    let mut b = MiniBuilder {
        tensors: HashMap::new(),
        seed: 100,
    };
    let mut experts = HashMap::new();
    b.add("model.embed_tokens.weight".into(), vec![V, H], 0.2);
    b.add("lm_head.weight".into(), vec![V, H], 0.05);
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        let an = if l == 1 { opts.attn1_hc_norm } else { 0.5 };
        for (hc, nv) in [("attn_hyper_connection", an), ("mlp_hyper_connection", 0.5)] {
            b.add_c(format!("{p}.{hc}.hc_norm.weight"), vec![T], nv);
            b.add(
                format!("{p}.{hc}.input_mix_weight_down.weight"),
                vec![LR, T],
                0.05,
            );
            b.add(
                format!("{p}.{hc}.input_mix_weight_up.weight"),
                vec![T, LR],
                0.05,
            );
            b.add(
                format!("{p}.{hc}.block_inject_weight.weight"),
                vec![S, T],
                0.05,
            );
        }
        if l == 0 {
            let conv_ch = 2 * 32 + 32;
            b.add(
                format!("{p}.linear_attn.in_proj_qkv.weight"),
                vec![conv_ch, H],
                0.05,
            );
            b.add(
                format!("{p}.linear_attn.in_proj_z.weight"),
                vec![32, H],
                0.05,
            );
            b.add(
                format!("{p}.linear_attn.in_proj_b.weight"),
                vec![2, H],
                0.05,
            );
            b.add(
                format!("{p}.linear_attn.in_proj_a.weight"),
                vec![2, H],
                0.05,
            );
            b.add(
                format!("{p}.linear_attn.out_proj.weight"),
                vec![H, 32],
                0.05,
            );
            b.add(
                format!("{p}.linear_attn.conv1d.weight"),
                vec![conv_ch, 1, 4],
                0.05,
            );
            b.add_c(format!("{p}.linear_attn.A_log"), vec![2], -1.0);
            b.add_c(format!("{p}.linear_attn.dt_bias"), vec![2], 0.1);
            b.add_c(format!("{p}.linear_attn.norm.weight"), vec![16], 1.0);
        } else {
            b.add(
                format!("{p}.self_attn.q_proj.weight"),
                vec![2 * HD, H],
                0.05,
            );
            b.add(format!("{p}.self_attn.k_proj.weight"), vec![HD, H], 0.05);
            b.add(format!("{p}.self_attn.v_proj.weight"), vec![HD, H], 0.05);
            b.add(format!("{p}.self_attn.o_proj.weight"), vec![H, HD], 0.05);
            b.add_c(format!("{p}.self_attn.q_norm.weight"), vec![HD], 0.5);
            b.add_c(format!("{p}.self_attn.k_norm.weight"), vec![HD], 0.5);
            b.add(
                format!("{p}.self_attn.indexer.index_qk_proj.weight"),
                vec![2 * 64, H],
                0.05,
            );
            b.add_c(
                format!("{p}.self_attn.indexer.q_layernorm.weight"),
                vec![64],
                0.5,
            );
            b.add_c(
                format!("{p}.self_attn.indexer.k_layernorm.weight"),
                vec![64],
                0.5,
            );
        }
        b.add(format!("{p}.mlp.gate.weight"), vec![E, H], 0.05);
        b.add(
            format!("{p}.mlp.shared_expert_gate.weight"),
            vec![1, H],
            0.05,
        );
        b.add(
            format!("{p}.mlp.shared_expert.gate_proj.weight"),
            vec![MI, H],
            0.05,
        );
        b.add(
            format!("{p}.mlp.shared_expert.up_proj.weight"),
            vec![MI, H],
            0.05,
        );
        b.add(
            format!("{p}.mlp.shared_expert.down_proj.weight"),
            vec![H, MI],
            0.05,
        );
        for e in 0..E {
            b.seed += 3;
            experts.insert(
                (l, e),
                (det(2 * MI * H, b.seed, 0.05), det(H * MI, b.seed + 1, 0.05)),
            );
        }
    }
    b.add_c(
        "model.hyper_connection_mixer.hc_norm.weight".into(),
        vec![T],
        opts.mixer_hc_norm,
    );
    b.add(
        "model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
        vec![LR, T],
        0.05,
    );
    b.add(
        "model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
        vec![T, LR],
        0.05,
    );
    if opts.with_mtp {
        b.add_c("mtp.pre_fc_norm_embedding.weight".into(), vec![H], 0.5);
        b.add_c("mtp.pre_fc_norm_hidden.weight".into(), vec![T], 0.5);
        b.add("mtp.fc_embedding.weight".into(), vec![H, H], 0.05);
        b.add("mtp.fc_hidden.weight".into(), vec![H, H], 0.05);
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            b.add_c(format!("mtp.layers.0.{hc}.hc_norm.weight"), vec![T], 0.5);
            b.add(
                format!("mtp.layers.0.{hc}.input_mix_weight_down.weight"),
                vec![LR, T],
                0.05,
            );
            b.add(
                format!("mtp.layers.0.{hc}.input_mix_weight_up.weight"),
                vec![T, LR],
                0.05,
            );
            b.add(
                format!("mtp.layers.0.{hc}.block_inject_weight.weight"),
                vec![S, T],
                0.05,
            );
        }
        b.add_c(
            "mtp.hyper_connection_mixer.hc_norm.weight".into(),
            vec![T],
            opts.mtp_mixer_hc_norm,
        );
        b.add(
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight".into(),
            vec![LR, T],
            0.05,
        );
        b.add(
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight".into(),
            vec![T, LR],
            0.05,
        );
        b.add(
            "mtp.layers.0.self_attn.q_proj.weight".into(),
            vec![2 * HD, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.self_attn.k_proj.weight".into(),
            vec![HD, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.self_attn.v_proj.weight".into(),
            vec![HD, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.self_attn.o_proj.weight".into(),
            vec![H, HD],
            0.05,
        );
        b.add_c("mtp.layers.0.self_attn.q_norm.weight".into(), vec![HD], 0.5);
        b.add_c("mtp.layers.0.self_attn.k_norm.weight".into(), vec![HD], 0.5);
        b.add("mtp.layers.0.mlp.gate.weight".into(), vec![E, H], 0.05);
        b.add(
            "mtp.layers.0.mlp.shared_expert_gate.weight".into(),
            vec![1, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.mlp.shared_expert.gate_proj.weight".into(),
            vec![MI, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.mlp.shared_expert.up_proj.weight".into(),
            vec![MI, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.mlp.shared_expert.down_proj.weight".into(),
            vec![H, MI],
            0.05,
        );
        b.add(
            "mtp.layers.0.mlp.experts.gate_up_proj".into(),
            vec![E, 2 * MI, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.mlp.experts.down_proj".into(),
            vec![E, H, MI],
            0.05,
        );
    }

    (
        cfg,
        Arc::new(MiniSource {
            tensors: b.tensors,
            experts,
            q8_name: opts.q8_tensor,
        }),
    )
}

#[test]
#[ignore = "needs a GPU"]
fn paged_model_two_conversation_overflow_retries_cleanly() {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let Some(coop_eng) = ComputeEngine::new_coop_sixteen_or_emulated(&ctx) else {
        eprintln!("paged_model_two_conversation_overflow_retries_cleanly: skipped (adapter lacks f16 shaders)");
        return;
    };
    coop_eng.enable_inference_coop_quant();
    assert!(coop_eng.coop_quant_active());

    let (cfg, source) = build_mini_qwen4_fixture(MiniFixtureOpts {
        attn1_hc_norm: 2.0e5,
        mixer_hc_norm: 0.5,
        mtp_mixer_hc_norm: 0.5,
        q8_tensor: Some("model.layers.1.self_attn.q_proj.weight"),
        with_mtp: false,
    });
    let f32_eng = ComputeEngine::new(&ctx);
    f32_eng.disable_coop();

    let opts = Qwen4PagedOptions {
        f16_weights: false,
        positions: 11,
        draft: false,
        ..Qwen4PagedOptions::default()
    };
    let model = Qwen4PagedModel::load(ctx.clone(), &coop_eng, cfg, source, opts).expect("load");
    let limits = CacheLimits {
        bytes: 32 << 20,
        context: 11,
        chunk: 11,
        dtype: DType::FP32,
        max_states: Some(8),
    };

    // Conversation A (Wanted::None) and Conversation B (Wanted::Last) share one batch where
    // f16 cooperative staging overflows: Conversations::run must detect coop_f16_overflows
    // and retry cleanly in f32 so B's logits AND A's follow-up logits match the f32 engine.
    let ids_a = [2u32, 4, 6, 8];
    let ids_b = [3u32, 5, 7, 9];
    let follow_a = [10u32];

    let mut cache_ref = Conversations::new(&model, &f32_eng, limits).expect("ref cache");
    let mut sa_ref = cache_ref.begin(&f32_eng, &ids_a, 10).unwrap().sequence;
    let mut sb_ref = cache_ref.begin(&f32_eng, &ids_b, 10).unwrap().sequence;
    let want_b = {
        let mut parts = [
            Part {
                sequence: &mut sa_ref,
                ids: &ids_a,
                logits: Wanted::None,
            },
            Part {
                sequence: &mut sb_ref,
                ids: &ids_b,
                logits: Wanted::Last,
            },
        ];
        let t = cache_ref
            .run(&model, &f32_eng, &mut parts)
            .unwrap()
            .unwrap();
        cache_ref.advance(&mut sa_ref, &ids_a).unwrap();
        cache_ref.advance(&mut sb_ref, &ids_b).unwrap();
        model.read_logits(&t).unwrap()
    };
    let want_a_next = step_and_advance(&f32_eng, &model, &mut cache_ref, &mut sa_ref, &follow_a);

    let ov0 = pollster::block_on(coop_eng.coop_f16_overflows(&ctx)).unwrap();
    let mut cache_coop = Conversations::new(&model, &coop_eng, limits).expect("coop cache");
    let mut sa = cache_coop.begin(&coop_eng, &ids_a, 10).unwrap().sequence;
    let mut sb = cache_coop.begin(&coop_eng, &ids_b, 10).unwrap().sequence;
    let got_b = {
        let mut parts = [
            Part {
                sequence: &mut sa,
                ids: &ids_a,
                logits: Wanted::None,
            },
            Part {
                sequence: &mut sb,
                ids: &ids_b,
                logits: Wanted::Last,
            },
        ];
        let t = cache_coop
            .run(&model, &coop_eng, &mut parts)
            .expect("coop overflow must retry cleanly")
            .unwrap();
        cache_coop.advance(&mut sa, &ids_a).unwrap();
        cache_coop.advance(&mut sb, &ids_b).unwrap();
        model
            .read_logits(&t)
            .expect("retried logits must be finite")
    };
    let ov1 = pollster::block_on(coop_eng.coop_f16_overflows(&ctx)).unwrap();
    assert!(ov1 > ov0, "expected f16 overflow counter to increment");
    assert!(
        !coop_eng.coop_matmul_active(),
        "overflow must disable coop before retry"
    );
    let rel_b = max_rel_diff(&got_b, &want_b);
    assert!(rel_b.is_finite() && rel_b <= 1e-6, "conv B rel={rel_b:e}");
    let got_a_next = step_and_advance(&coop_eng, &model, &mut cache_coop, &mut sa, &follow_a);
    let rel_a = max_rel_diff(&got_a_next, &want_a_next);
    assert!(
        rel_a.is_finite() && rel_a <= 1e-6,
        "conv A next rel={rel_a:e}"
    );
    cache_coop.finish(sa);
    cache_coop.finish(sb);
    cache_ref.finish(sa_ref);
    cache_ref.finish(sb_ref);
}

#[test]
#[ignore = "needs a GPU"]
fn paged_model_head_only_overflow_retries_cleanly() {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let Some(coop_eng) = ComputeEngine::new_coop_sixteen_or_emulated(&ctx) else {
        eprintln!(
            "paged_model_head_only_overflow_retries_cleanly: skipped (adapter lacks f16 shaders)"
        );
        return;
    };
    coop_eng.enable_inference_coop_quant();
    assert!(coop_eng.coop_quant_active());

    // Only lm_head is quantized and only model.hyper_connection_mixer scales activations
    // above f16 max: decoder layers never dispatch a cooperative kernel, so overflow
    // occurs strictly inside the output head projection.
    let (cfg, source) = build_mini_qwen4_fixture(MiniFixtureOpts {
        attn1_hc_norm: 0.5,
        mixer_hc_norm: 2.0e5,
        mtp_mixer_hc_norm: 0.5,
        q8_tensor: Some("lm_head.weight"),
        with_mtp: false,
    });
    let f32_eng = ComputeEngine::new(&ctx);
    f32_eng.disable_coop();

    let opts = Qwen4PagedOptions {
        f16_weights: false,
        positions: 11,
        draft: false,
        ..Qwen4PagedOptions::default()
    };
    let model = Qwen4PagedModel::load(ctx.clone(), &coop_eng, cfg, source, opts).expect("load");
    let limits = CacheLimits {
        bytes: 32 << 20,
        context: 11,
        chunk: 11,
        dtype: DType::FP32,
        max_states: Some(8),
    };
    let ids_a = [2u32, 4, 6];
    let ids_b = [3u32, 5, 7];

    // Exact f32 reference for both conversations' final logits.
    let mut cache_ref = Conversations::new(&model, &f32_eng, limits).expect("ref cache");
    let mut sa_ref = cache_ref.begin(&f32_eng, &ids_a, 10).unwrap().sequence;
    let mut sb_ref = cache_ref.begin(&f32_eng, &ids_b, 10).unwrap().sequence;
    let want = {
        let mut parts = [
            Part {
                sequence: &mut sa_ref,
                ids: &ids_a,
                logits: Wanted::Last,
            },
            Part {
                sequence: &mut sb_ref,
                ids: &ids_b,
                logits: Wanted::Last,
            },
        ];
        let t = cache_ref
            .run(&model, &f32_eng, &mut parts)
            .unwrap()
            .unwrap();
        cache_ref.advance(&mut sa_ref, &ids_a).unwrap();
        cache_ref.advance(&mut sb_ref, &ids_b).unwrap();
        model.read_logits(&t).unwrap()
    };

    let ov0 = pollster::block_on(coop_eng.coop_f16_overflows(&ctx)).unwrap();
    let mut cache_coop = Conversations::new(&model, &coop_eng, limits).expect("coop cache");
    let mut sa = cache_coop.begin(&coop_eng, &ids_a, 10).unwrap().sequence;
    let mut sb = cache_coop.begin(&coop_eng, &ids_b, 10).unwrap().sequence;
    // Step with Wanted::None skips lm_head -> zero cooperative dispatches, zero overflows.
    {
        let mut parts = [
            Part {
                sequence: &mut sa,
                ids: &ids_a[..2],
                logits: Wanted::None,
            },
            Part {
                sequence: &mut sb,
                ids: &ids_b[..2],
                logits: Wanted::None,
            },
        ];
        assert!(cache_coop
            .run(&model, &coop_eng, &mut parts)
            .unwrap()
            .is_none());
        cache_coop.advance(&mut sa, &ids_a[..2]).unwrap();
        cache_coop.advance(&mut sb, &ids_b[..2]).unwrap();
    }
    assert_eq!(
        pollster::block_on(coop_eng.coop_f16_overflows(&ctx)).unwrap(),
        ov0,
        "decoder layers alone must not overflow"
    );
    assert!(coop_eng.coop_matmul_active());

    // Now request 2 output rows from lm_head: head-only overflow must be detected after
    // project_head runs, disable coop, and retry cleanly on f32.
    let got = {
        let mut parts = [
            Part {
                sequence: &mut sa,
                ids: &ids_a[2..],
                logits: Wanted::Last,
            },
            Part {
                sequence: &mut sb,
                ids: &ids_b[2..],
                logits: Wanted::Last,
            },
        ];
        let t = cache_coop
            .run(&model, &coop_eng, &mut parts)
            .expect("head-only overflow must retry cleanly")
            .unwrap();
        cache_coop.advance(&mut sa, &ids_a[2..]).unwrap();
        cache_coop.advance(&mut sb, &ids_b[2..]).unwrap();
        model.read_logits(&t).expect("retried head logits finite")
    };
    let ov1 = pollster::block_on(coop_eng.coop_f16_overflows(&ctx)).unwrap();
    assert!(
        ov1 > ov0,
        "head-only overflow must increment overflow counter"
    );
    assert!(
        !coop_eng.coop_matmul_active(),
        "head-only overflow must disable cooperative kernels"
    );
    let rel = max_rel_diff(&got, &want);
    assert!(rel.is_finite() && rel <= 1e-6, "head retry rel={rel:e}");

    cache_coop.finish(sa);
    cache_coop.finish(sb);
    cache_ref.finish(sa_ref);
    cache_ref.finish(sb_ref);
}

#[test]
#[ignore = "needs a GPU"]
fn draft_near_context_limit_returns_empty_without_failing_siblings() {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let (cfg, source) = build_mini_qwen4_fixture(MiniFixtureOpts {
        attn1_hc_norm: 0.5,
        mixer_hc_norm: 0.5,
        mtp_mixer_hc_norm: 0.5,
        q8_tensor: None,
        with_mtp: true,
    });
    let model = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        cfg,
        source,
        Qwen4PagedOptions {
            f16_weights: false,
            positions: 11,
            draft: true,
            draft_depth: 3,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load mtp model");

    // Cache context > model positions (11) must be refused upfront.
    let err = Conversations::new(
        &model,
        &engine,
        CacheLimits {
            bytes: 32 << 20,
            context: 16,
            chunk: 16,
            dtype: DType::FP32,
            max_states: Some(8),
        },
    )
    .err()
    .expect("context > positions must fail upfront");
    assert!(err.contains("limit of 11 positions"), "{err}");

    let limits = CacheLimits {
        bytes: 32 << 20,
        context: 11,
        chunk: 11,
        dtype: DType::FP32,
        max_states: Some(8),
    };
    let mut cache = Conversations::new(&model, &engine, limits).expect("cache 11");
    let near_ids = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10]; // 10 tokens: 3-depth draft touches pos 11 >= 11
    let short_ids = [11u32, 12, 13];

    // Overlong begin (> 11) is refused alone without blocking a sibling.
    assert!(matches!(
        cache.begin(&engine, &near_ids, 12),
        Err(Refused::TooLong(_))
    ));
    let mut seq_near = cache.begin(&engine, &near_ids, 11).expect("near").sequence;
    let mut seq_short = cache
        .begin(&engine, &short_ids, 11)
        .expect("short")
        .sequence;
    step_and_advance(&engine, &model, &mut cache, &mut seq_near, &near_ids);
    step_and_advance(&engine, &model, &mut cache, &mut seq_short, &short_ids);

    // Solo baseline draft for the short sibling.
    let solo_props = {
        let mut solo_cache = Conversations::new(&model, &engine, limits).expect("solo cache");
        let mut solo_seq = solo_cache
            .begin(&engine, &short_ids, 11)
            .expect("solo")
            .sequence;
        step_and_advance(&engine, &model, &mut solo_cache, &mut solo_seq, &short_ids);
        let pass = solo_cache
            .draft(&model, &engine, &mut [(&mut solo_seq, 14)])
            .expect("solo draft");
        assert_eq!(pass.included, vec![0]);
        let refs: Vec<&UnifiedTensor> = pass.tensors.iter().collect();
        let read = pollster::block_on(UnifiedTensor::read_many(&ctx, &refs)).unwrap();
        let props = pass.choose(&model, &[14], &read);
        solo_cache.finish(solo_seq);
        props
    };

    // Alone near the end of context: empty draft, NOT an error.
    let alone = cache
        .draft(&model, &engine, &mut [(&mut seq_near, 15)])
        .expect("near-limit solo draft must return empty Ok");
    assert!(alone.included.is_empty());
    assert!(alone.tensors.is_empty());

    // Mixed batch: seq_near gets an empty draft while seq_short drafts normally.
    let mixed = cache
        .draft(
            &model,
            &engine,
            &mut [(&mut seq_near, 15), (&mut seq_short, 14)],
        )
        .expect("near-limit batch must not fail sibling");
    assert_eq!(mixed.included, vec![1]);
    assert_eq!(mixed.tensors.len(), 3);
    let refs: Vec<&UnifiedTensor> = mixed.tensors.iter().collect();
    let read = pollster::block_on(UnifiedTensor::read_many(&ctx, &refs)).unwrap();
    let props = mixed.choose(&model, &[15, 14], &read);
    assert_eq!(props.len(), 2);
    assert!(props[0].is_empty());
    assert_eq!(props[1], solo_props[0]);

    cache.finish(seq_near);
    cache.finish(seq_short);
}

#[test]
#[ignore = "needs a GPU"]
fn paged_model_draft_overflow_returns_empty_and_recovers() {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let Some(coop_eng) = ComputeEngine::new_coop_sixteen_or_emulated(&ctx) else {
        eprintln!("paged_model_draft_overflow_returns_empty_and_recovers: skipped (adapter lacks f16 shaders)");
        return;
    };
    coop_eng.enable_inference_coop_quant();
    assert!(coop_eng.coop_quant_active());

    // Only mtp.hyper_connection_mixer scales activations past f16 max and only lm_head
    // is quantized: prefill uses model.hyper_connection_mixer (0.5) so it runs cleanly,
    // while draft_step's head projection overflows f16 cooperative staging.
    let (cfg, source) = build_mini_qwen4_fixture(MiniFixtureOpts {
        attn1_hc_norm: 0.5,
        mixer_hc_norm: 0.5,
        mtp_mixer_hc_norm: 2.0e5,
        q8_tensor: Some("lm_head.weight"),
        with_mtp: true,
    });
    let f32_eng = ComputeEngine::new(&ctx);
    f32_eng.disable_coop();

    let model = Qwen4PagedModel::load(
        ctx.clone(),
        &coop_eng,
        cfg,
        source,
        Qwen4PagedOptions {
            f16_weights: false,
            positions: 11,
            draft: true,
            draft_depth: 3,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load draft overflow model");
    let limits = CacheLimits {
        bytes: 32 << 20,
        context: 11,
        chunk: 11,
        dtype: DType::FP32,
        max_states: Some(8),
    };
    let ids_a = [2u32, 4, 6];
    let ids_b = [3u32, 5, 7];
    let last = [8u32, 9];

    // Exact f32 draft proposals for comparison after recovery.
    let want_props = {
        let mut cache_ref = Conversations::new(&model, &f32_eng, limits).expect("ref cache");
        let mut sa = cache_ref.begin(&f32_eng, &ids_a, 11).unwrap().sequence;
        let mut sb = cache_ref.begin(&f32_eng, &ids_b, 11).unwrap().sequence;
        let mut parts = [
            Part {
                sequence: &mut sa,
                ids: &ids_a,
                logits: Wanted::Last,
            },
            Part {
                sequence: &mut sb,
                ids: &ids_b,
                logits: Wanted::Last,
            },
        ];
        let _ = cache_ref.run(&model, &f32_eng, &mut parts).unwrap();
        cache_ref.advance(&mut sa, &ids_a).unwrap();
        cache_ref.advance(&mut sb, &ids_b).unwrap();
        let pass = cache_ref
            .draft(
                &model,
                &f32_eng,
                &mut [(&mut sa, last[0]), (&mut sb, last[1])],
            )
            .unwrap();
        assert_eq!(pass.included, vec![0, 1]);
        let refs: Vec<&UnifiedTensor> = pass.tensors.iter().collect();
        let read = pollster::block_on(UnifiedTensor::read_many(&ctx, &refs)).unwrap();
        let props = pass.choose(&model, &last, &read);
        cache_ref.finish(sa);
        cache_ref.finish(sb);
        props
    };

    let ov0 = pollster::block_on(coop_eng.coop_f16_overflows(&ctx)).unwrap();
    let mut cache_coop = Conversations::new(&model, &coop_eng, limits).expect("coop cache");
    let mut sa = cache_coop.begin(&coop_eng, &ids_a, 11).unwrap().sequence;
    let mut sb = cache_coop.begin(&coop_eng, &ids_b, 11).unwrap().sequence;
    {
        let mut parts = [
            Part {
                sequence: &mut sa,
                ids: &ids_a,
                logits: Wanted::Last,
            },
            Part {
                sequence: &mut sb,
                ids: &ids_b,
                logits: Wanted::Last,
            },
        ];
        let _ = cache_coop.run(&model, &coop_eng, &mut parts).unwrap();
        cache_coop.advance(&mut sa, &ids_a).unwrap();
        cache_coop.advance(&mut sb, &ids_b).unwrap();
    }
    assert_eq!(
        pollster::block_on(coop_eng.coop_f16_overflows(&ctx)).unwrap(),
        ov0,
        "prefill must not overflow before drafting"
    );
    assert!(coop_eng.coop_matmul_active());

    // First draft pass overflows inside MTP: must return empty DraftPass and disable coop.
    let first_pass = cache_coop
        .draft(
            &model,
            &coop_eng,
            &mut [(&mut sa, last[0]), (&mut sb, last[1])],
        )
        .expect("draft overflow must return empty Ok, not error");
    assert!(first_pass.included.is_empty());
    assert!(first_pass.tensors.is_empty());
    let ov1 = pollster::block_on(coop_eng.coop_f16_overflows(&ctx)).unwrap();
    assert!(ov1 > ov0, "draft overflow must increment overflow counter");
    assert!(
        !coop_eng.coop_matmul_active(),
        "draft overflow must disable cooperative kernels"
    );

    // Subsequent draft pass runs cleanly on f32 and matches the f32 engine proposals.
    let recovered = cache_coop
        .draft(
            &model,
            &coop_eng,
            &mut [(&mut sa, last[0]), (&mut sb, last[1])],
        )
        .expect("recovered draft must succeed");
    assert_eq!(recovered.included, vec![0, 1]);
    assert_eq!(recovered.tensors.len(), 3);
    let refs: Vec<&UnifiedTensor> = recovered.tensors.iter().collect();
    let read = pollster::block_on(UnifiedTensor::read_many(&ctx, &refs)).unwrap();
    let got_props = recovered.choose(&model, &last, &read);
    assert_eq!(got_props, want_props);

    cache_coop.finish(sa);
    cache_coop.finish(sb);
}

#[test]
#[ignore = "needs a GPU"]
fn cpu_f64_reference_matches_ordinary_and_paged_on_synthetic_checkpoint() {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let (config, raw_source) = build_mini_qwen4_fixture(MiniFixtureOpts {
        attn1_hc_norm: 0.5,
        mixer_hc_norm: 0.5,
        mtp_mixer_hc_norm: 0.5,
        q8_tensor: None,
        with_mtp: false,
    });
    // Round synthetic weights to bf16 (matching real Qwen4 checkpoints and
    // gen_qwen4_fixture.py) so f16 router and expert slots hold exact weight bits.
    struct Bf16Source(Arc<dyn Qwen4Source>);
    fn to_bf16(v: &mut [f32]) {
        for x in v {
            let b = x.to_bits();
            let round = b.wrapping_add(0x7fff + ((b >> 16) & 1));
            *x = f32::from_bits(round & 0xffff_0000);
        }
    }
    impl Qwen4Source for Bf16Source {
        fn shape(&self, name: &str) -> Option<Vec<usize>> {
            self.0.shape(name)
        }
        fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
            let mut v = self.0.tensor(name)?;
            to_bf16(&mut v);
            Ok(v)
        }
        fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
            let mut v = self.0.rows(name, first, count)?;
            to_bf16(&mut v);
            Ok(v)
        }
        fn expert(&self, l: usize, e: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
            let (mut gu, mut down) = self.0.expert(l, e)?;
            to_bf16(&mut gu);
            to_bf16(&mut down);
            Ok((gu, down))
        }
    }
    let source: Arc<dyn Qwen4Source> = Arc::new(Bf16Source(raw_source));
    // Crosses dense_tokens = 11 so both dense and QSA sparse selection execute.
    let positions = 32;
    let tokens: Vec<u32> = (0..18).map(|i| (i * 5 + 3) % 64).collect();
    let f64_ref = qwen4_cpu_f64_logits(&config, source.clone(), positions, &tokens);

    for f16_weights in [false, true] {
        let mut dev_model = Qwen4Model::build(
            &ctx,
            config.clone(),
            source.clone(),
            Qwen4Options {
                f16_weights,
                positions,
                expert_slots: 0,
                q4_experts: true,
                ..Qwen4Options::default()
            },
        )
        .expect("build develop model");
        let mut dev_logits = Vec::with_capacity(tokens.len());
        for &tok in &tokens {
            dev_logits.push(dev_model.step(&ctx, &engine, tok).expect("dev step"));
        }

        let paged = Qwen4PagedModel::load(
            ctx.clone(),
            &engine,
            config.clone(),
            source.clone(),
            Qwen4PagedOptions {
                f16_weights,
                positions,
                draft: false,
                ..Qwen4PagedOptions::default()
            },
        )
        .expect("load paged model");

        if !f16_weights {
            let mut cache_f32 = Conversations::new(
                &paged,
                &engine,
                CacheLimits {
                    bytes: 64 << 20,
                    context: positions,
                    chunk: 64,
                    dtype: DType::FP32,
                    max_states: Some(8),
                },
            )
            .expect("cache f32");
            let (got_f32, _) = paged_logits_seq(&engine, &paged, &mut cache_f32, &tokens, 5, None);
            let rel_f32 = max_rel_seq_f64(&got_f32, &f64_ref);
            eprintln!("synthetic FP32-weights FP32-KV vs CPU f64 ref: rel={rel_f32:.3e}");
            assert!(
                rel_f32.is_finite() && rel_f32 <= 5e-6,
                "CPU f64 ref diverged from FP32 paged model: {rel_f32:e}"
            );
        }

        let mut cache_f16 = Conversations::new(
            &paged,
            &engine,
            CacheLimits {
                bytes: 64 << 20,
                context: positions,
                chunk: 64,
                dtype: DType::FP16,
                max_states: Some(8),
            },
        )
        .expect("cache f16");
        let (got_f16, _) = paged_logits_seq(&engine, &paged, &mut cache_f16, &tokens, 5, None);
        check_fp16_kv_against_exact_ref(
            &format!("synthetic f16_weights={f16_weights} FP16-KV"),
            &dev_logits,
            &got_f16,
            &f64_ref,
        );
    }
}
