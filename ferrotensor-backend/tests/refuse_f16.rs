//! Every entry without a 16-bit form refuses an f16 activation instead of
//! reading its bytes as f32, and every entry with one refuses an f16 operand
//! that is not an activation.
//!
//! An entry that returns a `Result` returns the refusal. An entry that returns
//! nothing has no way to report one, so it panics with the same text. Each case
//! hands over one operand in f16 and all others as the entry takes them, so a
//! missing check on any single operand fails here.

#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::{
    AdamParams, AttentionOptions, ComputeEngine, CopyRange, DeltaCore, DeltaDims, DeltaList,
    Epilogue, ExpertSlots, ExpertStore, FusedA, FusedOut, FusedSpec, GateAct, HyperPending,
    HyperWeights, LateExpert, LateInputs, LoraGrad, LoraMirror, LoraProj, MatmulPath, MoeBlock,
    PlacedExperts, Q4FastConfig, Q4LaneConfig, QkvSplit, Qwen4AttnArgs, Qwen4AttnPath,
    Qwen4AttnShape, Qwen4IndexArgs, Qwen4IndexShape, ResidentArgs, ResidentPicks, ResidentTable,
    RouteLog, RoutedBlock, RowBatch, RowBuffers, RowEntry, UnifiedTensor, WgpuContext,
};
use std::fmt::Display;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::OnceLock;

struct Gpu {
    ctx: WgpuContext,
    engine: ComputeEngine,
}

fn gpu() -> (gpu_lock::GpuLock, &'static Gpu) {
    let lock = gpu_lock::lock();
    static GPU: OnceLock<Gpu> = OnceLock::new();
    let gpu = GPU.get_or_init(|| {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        Gpu { ctx, engine }
    });
    (lock, gpu)
}

/// Zeros of `shape`, in f16 when `half`.
fn zeros(ctx: &WgpuContext, shape: &[usize], half: bool) -> UnifiedTensor {
    if half {
        UnifiedTensor::zeros_f16(ctx, shape)
    } else {
        UnifiedTensor::zeros(ctx, shape)
    }
}

fn f32s(ctx: &WgpuContext, shape: &[usize]) -> UnifiedTensor {
    zeros(ctx, shape, false)
}

fn f16s(ctx: &WgpuContext, shape: &[usize]) -> UnifiedTensor {
    zeros(ctx, shape, true)
}

/// What a call says when it refuses: the error of its `Result`, or the text of
/// the panic of an entry that returns nothing.
fn refusal<E: Display>(call: impl FnOnce() -> Result<(), E>) -> String {
    match catch_unwind(AssertUnwindSafe(call)) {
        Ok(Ok(())) => panic!("the call ran instead of refusing"),
        Ok(Err(error)) => error.to_string(),
        Err(payload) => payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| {
                payload
                    .downcast_ref::<&str>()
                    .map(|text| (*text).to_string())
            })
            .unwrap_or_else(|| panic!("a panic without a message")),
    }
}

/// [`refusal`] for an entry that returns nothing.
fn panic_of(call: impl FnOnce()) -> String {
    refusal(move || {
        call();
        Ok::<(), String>(())
    })
}

#[track_caller]
fn assert_says(message: &str, expected: &str) {
    assert!(
        message.contains(expected),
        "expected \"{expected}\", got: {message}"
    );
}

/// Calls `call` once per operand with that operand alone in f16, and asserts
/// that each call says `says(name)`.
#[track_caller]
fn each_operand<E: Display>(
    ctx: &WgpuContext,
    operands: &[(&str, &[usize])],
    says: impl Fn(&str) -> String,
    call: impl Fn(&[UnifiedTensor]) -> Result<(), E>,
) {
    for (half, (name, _)) in operands.iter().enumerate() {
        let tensors: Vec<UnifiedTensor> = operands
            .iter()
            .enumerate()
            .map(|(i, (_, shape))| zeros(ctx, shape, i == half))
            .collect();
        assert_says(&refusal(|| call(&tensors)), &says(name));
    }
}

/// [`each_operand`] for an entry that returns nothing.
#[track_caller]
fn each_operand_of_unit(
    ctx: &WgpuContext,
    operands: &[(&str, &[usize])],
    says: impl Fn(&str) -> String,
    call: impl Fn(&[UnifiedTensor]),
) {
    each_operand(ctx, operands, says, |tensors| {
        call(tensors);
        Ok::<(), String>(())
    });
}

/// The text of the guard that names `kernel` and the operand.
fn guard(kernel: &'static str) -> impl Fn(&str) -> String {
    move |name| format!("{kernel}: {name} is f16")
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_entries_refuse() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let operands: &[(&str, &[usize])] = &[("a", &[4, 8]), ("out", &[4, 4])];
    let b = f32s(ctx, &[8, 4]);

    // A 4-bit or 8-bit weight has no 16-bit form, for `a` and for `out`.
    let wide: &[(&str, &[usize])] = &[("a", &[4, 64]), ("out", &[4, 4])];
    let weight: Vec<f32> = vec![0.5; 64 * 4];
    let group = ferrotensor_backend::q4::Q4Group::DEFAULT;
    let words = ferrotensor_backend::q4::quantize(&weight, 64, 4, group).unwrap();
    let q4 = UnifiedTensor::from_q4_words(ctx, &words, [64, 4], group).unwrap();
    let words = ferrotensor_backend::q8::quantize(&weight, 64, 4).unwrap();
    let q8 = UnifiedTensor::from_q8_words(ctx, &words, [64, 4]).unwrap();
    let quantised = |bits: &'static str| {
        move |name: &str| format!("matmul: {name} is f16, and a {bits} b has no 16-bit form")
    };
    each_operand_of_unit(ctx, wide, quantised("Q4"), |t| {
        engine.matmul_q4b(ctx, &t[0], &q4, &t[1]);
    });
    each_operand_of_unit(ctx, wide, quantised("Q8"), |t| {
        engine.matmul_q8b(ctx, &t[0], &q8, &t[1]);
    });
    each_operand_of_unit(ctx, wide, quantised("Q4"), |t| {
        engine.matmul_bt_q4b(ctx, &t[0], &q4, &t[1]);
    });
    each_operand_of_unit(ctx, wide, quantised("Q8"), |t| {
        engine.matmul_bt_q8b(ctx, &t[0], &q8, &t[1]);
    });

    // A forced path whose kernel has no 16-bit form.
    let paths = [
        MatmulPath::DecodeMatvec { subgroup: false },
        MatmulPath::DecodeMatvecSplit {
            subgroup: false,
            splits: 2,
        },
        MatmulPath::DecodeMatvecWide { cols: 32, rows: 4 },
        MatmulPath::DecodeMatvecNk,
    ];
    for path in paths {
        each_operand(ctx, operands, guard("matmul_with_path"), |t| {
            engine
                .matmul_with_path(ctx, false, &t[0], &b, &t[1], path)
                .map(|_| ())
        });
    }

    each_operand(ctx, operands, guard("matmul_coop_into"), |t| {
        engine.matmul_coop_into(ctx, false, [&t[0], &b, &t[1]], Epilogue::STORE)
    });
    each_operand(ctx, operands, guard("matmul_coop_into"), |t| {
        engine
            .matmul_coop_config_into(ctx, false, [&t[0], &b, &t[1]], None, Epilogue::STORE)
            .map(|_| ())
    });

    // On a device without SHADER_F16 the converted kernels refuse too.
    let narrow = ComputeEngine::new(ctx).without_shader_f16();
    let says = |kernel: &'static str| {
        move |name: &str| {
            format!("{kernel}: {name} is f16, and f16 activations need a device with SHADER_F16")
        }
    };
    each_operand_of_unit(ctx, operands, says("matmul"), |t| {
        narrow.matmul(ctx, &t[0], &b, &t[1]);
    });
    each_operand(ctx, operands, says("matmul_with_path"), |t| {
        narrow
            .matmul_with_path(ctx, false, &t[0], &b, &t[1], MatmulPath::Auto)
            .map(|_| ())
    });
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn fused_entries_refuse() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let b = f16s(ctx, &[8, 4]);
    for (half, says) in [
        (0, "matmul_fused: a is f16"),
        (1, "matmul_fused: an output is f16"),
        (2, "matmul_fused: an epilogue operand is f16"),
    ] {
        let a = zeros(ctx, &[4, 8], half == 0);
        let out = zeros(ctx, &[4, 4], half == 1);
        let residual = zeros(ctx, &[4, 4], half == 2);
        let spec = FusedSpec {
            a: FusedA::Plain(&a),
            b: &b,
            transposed_b: false,
            out: FusedOut::Residual {
                out: &out,
                residual: &residual,
                alpha: 1.0,
            },
        };
        assert_says(&refusal(|| engine.matmul_fused_into(ctx, &spec)), says);
        assert_says(&refusal(|| engine.matmul_fused_coop_into(ctx, &spec)), says);
        assert_says(
            &refusal(|| {
                engine
                    .matmul_fused_coop_config_into(ctx, &spec, None)
                    .map(|_| ())
            }),
            says,
        );
        assert_says(
            &refusal(|| engine.matmul_fused_reference_into(ctx, &spec)),
            says,
        );
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn narrow_and_quantised_matmuls_and_dequantise_refuse() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let operands: &[(&str, &[usize])] = &[("a", &[4, 8]), ("out", &[4, 4])];
    let b = f32s(ctx, &[8, 4]);
    each_operand(ctx, operands, guard("matmul_skinny_into"), |t| {
        engine
            .matmul_skinny_into(ctx, false, [&t[0], &b, &t[1]], None, Epilogue::STORE)
            .map(|_| ())
    });
    let lanes = Q4LaneConfig {
        columns: 4,
        team: 4,
        split: 1,
        simdgroups: 1,
    };
    each_operand_of_unit(ctx, operands, guard("matmul_q4_lanes"), |t| {
        engine.matmul_q4_lanes(ctx, lanes, (4, 8, 4), [&t[0], &b, &t[1]]);
    });
    let fast = Q4FastConfig {
        rows: 4,
        simdgroups: 1,
        blocks: 1,
        subgroup: false,
    };
    each_operand_of_unit(ctx, operands, guard("matvec_q4_fast"), |t| {
        engine.matvec_q4_fast_with(ctx, fast, (8, 4), [&t[0], &b, &t[1]]);
    });

    let pair: &[(&str, &[usize])] = &[("input", &[8]), ("out", &[8])];
    each_operand_of_unit(ctx, pair, guard("dequantize"), |t| {
        engine.dequantize(ctx, &t[0], &t[1]);
    });
    let (weight, scales, biases) = (f32s(ctx, &[8]), f32s(ctx, &[1]), f32s(ctx, &[1]));
    let out = f16s(ctx, &[8]);
    assert_says(
        &panic_of(|| {
            engine.affine_dequantize(ctx, weight.buffer(), scales.buffer(), biases.buffer(), &out);
        }),
        "affine_dequantize: out is f16",
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn training_entries_refuse() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let two: &[(&str, &[usize])] = &[("weight", &[8]), ("grad", &[8])];
    let four: &[(&str, &[usize])] = &[("weight", &[8]), ("grad", &[8]), ("m", &[8]), ("v", &[8])];
    let adam = AdamParams {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        t: 1.0,
        _pad: [0.0; 2],
    };
    each_operand_of_unit(ctx, two, guard("sgd_update"), |t| {
        engine.sgd_update(ctx, &t[0], &t[1], 0.1);
    });
    each_operand_of_unit(ctx, four, guard("adamw_update"), |t| {
        engine.adamw_update(ctx, &t[0], &t[1], &t[2], &t[3], &adam);
    });
    each_operand(ctx, four, guard("adamw_update_range"), |t| {
        engine.adamw_update_range(ctx, &t[0], &t[1], &t[2], &t[3], &adam, 0..8)
    });
    let into: &[(&str, &[usize])] = &[("src", &[8]), ("flat", &[8])];
    each_operand_of_unit(ctx, into, guard("copy_into_flat"), |t| {
        engine.copy_into_flat(ctx, &t[0], &t[1], 0);
    });
    let from: &[(&str, &[usize])] = &[("flat", &[8]), ("dst", &[8])];
    each_operand_of_unit(ctx, from, guard("copy_from_flat"), |t| {
        engine.copy_from_flat(ctx, &t[0], 0, &t[1]);
    });
    let ranges: &[(&str, &[usize])] = &[("from", &[8]), ("to", &[8])];
    each_operand_of_unit(ctx, ranges, guard("copy_ranges"), |t| {
        let range = CopyRange {
            from: &t[0],
            from_at: 0,
            to: &t[1],
            to_at: 0,
            values: 8,
        };
        engine.copy_ranges(ctx, &[range]);
    });
    let norm: &[(&str, &[usize])] = &[("input", &[8]), ("out", &[1])];
    each_operand_of_unit(ctx, norm, guard("gradient_norm_squared"), |t| {
        engine.gradient_norm_squared(ctx, &t[0], &t[1]);
    });
    each_operand_of_unit(ctx, norm, guard("sum_squares_partial"), |t| {
        engine.sum_squares_partial(ctx, &t[0], &t[1], 0);
    });
    let accumulate: &[(&str, &[usize])] = &[("accum_grad", &[8]), ("new_grad", &[8])];
    each_operand_of_unit(ctx, accumulate, guard("gradient_accumulate"), |t| {
        engine.gradient_accumulate(ctx, &t[0], &t[1]);
    });
    // A copy moves stored bytes, so f16 to f16 is fine and a mix is not.
    let copy: &[(&str, &[usize])] = &[("src", &[8]), ("dst", &[8])];
    each_operand_of_unit(
        ctx,
        copy,
        |_| "src and dst must both be f16 or neither".to_string(),
        |t| engine.copy_tensor(ctx, &t[0], &t[1], 0),
    );
}

/// What an entry with a 16-bit form says when a parameter, statistic or loss is
/// f16 and every activation is f32: its 32-bit kernel would read the halves as
/// floats.
fn not_an_activation(_: &str) -> String {
    "only the activation operands of a kernel may be f16".to_string()
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn rms_norms_refuse_an_f16_weight() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let (x, out) = (f32s(ctx, &[2, 4]), f32s(ctx, &[2, 4]));
    let (b, sum) = (f32s(ctx, &[2, 4]), f32s(ctx, &[2, 4]));
    let weight: &[(&str, &[usize])] = &[("weight", &[4])];
    each_operand_of_unit(ctx, weight, not_an_activation, |t| {
        engine.rms_norm(ctx, &x, &t[0], &out);
    });
    each_operand_of_unit(ctx, weight, not_an_activation, |t| {
        engine.rms_norm_eps(ctx, &x, &t[0], &out, 1e-6);
    });
    each_operand_of_unit(ctx, weight, not_an_activation, |t| {
        engine.add_rms_norm(ctx, &x, &b, &t[0], &sum, &out, 1e-6);
    });
    // This one takes the whole of `x` as one row.
    let row = f32s(ctx, &[4]);
    each_operand_of_unit(ctx, weight, not_an_activation, |t| {
        engine.rms_norm_residual(ctx, &row, &row, &t[0], &f32s(ctx, &[4]));
    });
    let pair: &[(&str, &[usize])] = &[("weight", &[4]), ("grad_weight", &[4])];
    let (grad_out, grad_input) = (f32s(ctx, &[2, 4]), f32s(ctx, &[2, 4]));
    each_operand_of_unit(ctx, pair, not_an_activation, |t| {
        engine.rms_norm_backward(ctx, &x, &t[0], &grad_out, &grad_input, Some(&t[1]), 1e-6);
    });
    each_operand_of_unit(ctx, pair, not_an_activation, |t| {
        let into = (&grad_input, 1.0);
        engine.rms_norm_backward_beta(ctx, &x, &t[0], &grad_out, into, Some(&t[1]), 1e-6);
    });
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn layer_norms_refuse_f16_parameters_and_statistics() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let (x, out) = (f32s(ctx, &[2, 4]), f32s(ctx, &[2, 4]));
    let forward: &[(&str, &[usize])] = &[("weight", &[4]), ("bias", &[4]), ("stats", &[2, 2])];
    each_operand(ctx, forward, not_an_activation, |t| {
        engine.layer_norm(ctx, &x, &t[0], &t[1], &out, &t[2], 1e-5)
    });
    let (grad_out, grad_input) = (f32s(ctx, &[2, 4]), f32s(ctx, &[2, 4]));
    let backward: &[(&str, &[usize])] = &[
        ("weight", &[4]),
        ("stats", &[2, 2]),
        ("grad_weight", &[4]),
        ("grad_bias", &[4]),
    ];
    each_operand_of_unit(ctx, backward, not_an_activation, |t| {
        let (gw, gb) = (Some(&t[2]), Some(&t[3]));
        engine.layer_norm_backward(ctx, &x, &t[0], &grad_out, &t[1], &grad_input, gw, gb);
    });
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn convolutions_refuse_f16_parameters() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let (x, out) = (f32s(ctx, &[4, 8]), f32s(ctx, &[4, 8]));
    let forward: &[(&str, &[usize])] = &[("weight", &[4, 3]), ("bias", &[4])];
    each_operand_of_unit(ctx, forward, not_an_activation, |t| {
        engine.conv1d(ctx, &x, &t[0], &t[1], &out);
    });
    let (grad_out, grad_input) = (f32s(ctx, &[4, 8]), f32s(ctx, &[4, 8]));
    let backward: &[(&str, &[usize])] = &[
        ("weight", &[4, 3]),
        ("grad_weight", &[4, 3]),
        ("grad_bias", &[4]),
    ];
    each_operand_of_unit(ctx, backward, not_an_activation, |t| {
        engine.conv1d_backward(ctx, &x, &t[0], &grad_out, &grad_input, &t[1], &t[2]);
    });
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn exp_gate_refuses_f16_parameters() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let (a, out) = (f32s(ctx, &[2, 4]), f32s(ctx, &[2, 4]));
    let parameters: &[(&str, &[usize])] = &[("a_log", &[4]), ("dt_bias", &[4])];
    each_operand(ctx, parameters, not_an_activation, |t| {
        engine.exp_gate(ctx, &a, &t[0], &t[1], &out)
    });
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn losses_refuse_f16_losses_and_weights() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let (pred, target) = (f32s(ctx, &[8]), f32s(ctx, &[8]));
    let loss: &[(&str, &[usize])] = &[("loss_out", &[1])];
    each_operand_of_unit(ctx, loss, not_an_activation, |t| {
        engine.mse_loss(ctx, &pred, &target, &t[0]);
    });
    each_operand_of_unit(ctx, loss, not_an_activation, |t| {
        engine.cross_entropy_loss(ctx, &pred, 1, &t[0]);
    });
    // Two rows of eight logits, each against the id 0.
    let (logits, grad) = (f32s(ctx, &[2, 8]), f32s(ctx, &[2, 8]));
    let targets = f32s(ctx, &[2]);
    let row_loss: &[(&str, &[usize])] = &[("row_loss", &[2])];
    each_operand_of_unit(ctx, row_loss, not_an_activation, |t| {
        engine.masked_cross_entropy(ctx, &logits, &targets, 0.5, &grad, &t[0]);
    });
    let weighted: &[(&str, &[usize])] = &[("weights", &[2]), ("row_loss", &[2])];
    each_operand_of_unit(ctx, weighted, not_an_activation, |t| {
        engine.masked_cross_entropy_weighted(ctx, &logits, &targets, &t[0], &grad, &t[1]);
    });
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn attention_entries_refuse() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let shape: &[usize] = &[1, 1, 2, 4];
    // RoPE rotates f32 or f16 tensors, one form into the same form.
    let mixed = |_: &str| "must be all f16 or all f32".to_string();
    let pair: &[(&str, &[usize])] = &[("tensor", shape), ("out", shape)];
    each_operand_of_unit(ctx, pair, mixed, |t| {
        engine.rope_theta_to(ctx, (&t[0], &t[1]), 4, 0, 1e4);
    });
    each_operand_of_unit(ctx, pair, mixed, |t| {
        engine.rope_freqs_to(ctx, (&t[0], &t[1]), 4, 0, (1e4, None));
    });
    each_operand_of_unit(ctx, pair, mixed, |t| {
        engine.rope_theta_inverse_to(ctx, (&t[0], &t[1]), 4, 0, 1e4);
    });
    each_operand_of_unit(ctx, pair, mixed, |t| {
        engine.rope_freqs_inverse_to(ctx, (&t[0], &t[1]), 4, 0, (1e4, None));
    });

    // Attention reads q, k and v all f16 or all f32 and writes either, so q
    // alone in f16 is refused.
    let mixes =
        |_: &str| "the activation operands of a kernel must be all f16 or all f32".to_string();
    let forward: &[(&str, &[usize])] = &[("q", shape), ("out", shape)];
    let (k, v) = (f32s(ctx, shape), f32s(ctx, shape));
    let opts = AttentionOptions::default();
    let stats = f32s(ctx, &[16]);
    let (q, out) = (f16s(ctx, shape), f32s(ctx, shape));
    // The two-dimensional entry takes [seq_len, head_dim] tensors.
    let flat: &[usize] = &[2, 4];
    let (k2, v2) = (f32s(ctx, flat), f32s(ctx, flat));
    let (q2, out2) = (f16s(ctx, flat), f32s(ctx, flat));
    for message in [
        panic_of(|| engine.flash_attention(ctx, &q2, &k2, &v2, &out2, true)),
        panic_of(|| engine.flash_attention_v2(ctx, &q, &k, &v, &out, true, 0.0, 0, None)),
        panic_of(|| engine.flash_attention_v2_with(ctx, &q, &k, &v, &out, &opts, None)),
        panic_of(|| {
            engine.flash_attention_v2_with_stats(ctx, &q, &k, &v, &out, &stats, &opts, None);
        }),
        panic_of(|| {
            let rope = (1e4, 0, None);
            engine.flash_attention_v2_rope_with_stats(ctx, &q, &k, &v, &out, None, &opts, rope);
        }),
    ] {
        assert_says(&message, &mixes(""));
    }
    // k and v in f16 beside an f32 q are the f16 KV cache, so they come one by
    // one.
    let (q, q2) = (f32s(ctx, shape), f32s(ctx, flat));
    let half = f16s(ctx, &[16]);
    assert_says(
        &panic_of(|| {
            engine.flash_attention_v2_with_stats(ctx, &q, &k, &v, &out, &half, &opts, None);
        }),
        "flash_attention: stats is f16",
    );
    assert_says(
        &panic_of(|| {
            engine.flash_attention_v2_with(ctx, &q, &k, &v, &out, &opts, Some(&half));
        }),
        "flash_attention: mask is f16",
    );
    let half_side = f16s(ctx, flat);
    for (k, v) in [(&half_side, &v2), (&k2, &half_side)] {
        assert_says(
            &panic_of(|| engine.flash_attention(ctx, &q2, k, v, &out2, true)),
            "an f16 cache needs k and v both f16",
        );
    }

    // The backward pass reads five tensors and writes three gradients, each set
    // of one dtype, so any one of them alone in f16 is refused.
    let backward: &[(&str, &[usize])] = &[
        ("q", shape),
        ("k", shape),
        ("v", shape),
        ("out", shape),
        ("grad_out", shape),
        ("grad_q", shape),
        ("grad_k", shape),
        ("grad_v", shape),
    ];
    let flat_backward: Vec<(&str, &[usize])> =
        backward.iter().map(|&(name, _)| (name, flat)).collect();
    each_operand_of_unit(ctx, &flat_backward, mixes, |t| {
        engine.flash_attention_backward(
            ctx, &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6], &t[7], true,
        );
    });
    each_operand_of_unit(ctx, backward, mixes, |t| {
        engine.flash_attention_v2_backward(
            ctx, &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6], &t[7], true,
        );
    });
    each_operand_of_unit(ctx, backward, mixes, |t| {
        engine.flash_attention_v2_backward_with(
            ctx, &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6], &t[7], &opts, None,
        );
    });
    each_operand_of_unit(ctx, backward, mixes, |t| {
        engine.flash_attention_v2_backward_with_stats(
            ctx, &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6], &t[7], &stats, &opts, None,
        );
    });
    each_operand_of_unit(ctx, backward, mixes, |t| {
        engine.flash_attention_v2_rope_backward_with_stats(
            ctx,
            &t[0],
            &t[1],
            &t[2],
            &t[3],
            &t[4],
            [&t[5], &t[6], &t[7]],
            &stats,
            &opts,
            (1e4, 0, None),
        );
    });
    let g: Vec<UnifiedTensor> = (0..8).map(|_| f32s(ctx, shape)).collect();
    assert_says(
        &panic_of(|| {
            engine.flash_attention_v2_backward_with_stats(
                ctx, &g[0], &g[1], &g[2], &g[3], &g[4], &g[5], &g[6], &g[7], &half, &opts, None,
            );
        }),
        "flash_attention_backward: stats is f16",
    );
    assert_says(
        &panic_of(|| {
            engine.flash_attention_v2_backward_with(
                ctx,
                &g[0],
                &g[1],
                &g[2],
                &g[3],
                &g[4],
                &g[5],
                &g[6],
                &g[7],
                &opts,
                Some(&half),
            );
        }),
        "flash_attention_backward: mask is f16",
    );

    // On a device without SHADER_F16 attention on f16 refuses too.
    let narrow = ComputeEngine::new(ctx).without_shader_f16();
    let h: Vec<UnifiedTensor> = (0..4).map(|_| f16s(ctx, shape)).collect();
    assert_says(
        &panic_of(|| {
            narrow.flash_attention_v2_with(ctx, &h[0], &h[1], &h[2], &h[3], &opts, None);
        }),
        "f16 activations need a device with SHADER_F16",
    );

    each_operand(ctx, forward, guard("flash_attention_decode_split"), |t| {
        engine
            .flash_attention_decode_split(ctx, [&t[0], &k, &v, &t[1]], &opts, 0)
            .map(|_| ())
    });
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn linear_attention_entries_refuse() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let linear = || guard("linear_attn");

    let conv: &[(&str, &[usize])] = &[
        ("x", &[4]),
        ("state", &[4]),
        ("weight", &[4, 2]),
        ("out", &[4]),
    ];
    each_operand(ctx, conv, linear(), |t| {
        engine.conv_step(ctx, &t[0], &t[1], &t[2], &t[3], (2, 1))
    });
    let split: &[(&str, &[usize])] = &[
        ("x", &[4]),
        ("state", &[4]),
        ("weight", &[4, 2]),
        ("lo", &[2]),
        ("hi", &[2]),
    ];
    each_operand(ctx, split, linear(), |t| {
        engine.conv_step_split(ctx, &t[0], &t[1], &t[2], (&t[3], &t[4]), (2, 1))
    });
    let dims = DeltaDims {
        key_heads: 1,
        value_heads: 2,
        key_dim: 4,
        value_dim: 4,
    };
    let delta: &[(&str, &[usize])] = &[
        ("qk", &[8]),
        ("v", &[8]),
        ("decay", &[2]),
        ("beta", &[2]),
        ("state", &[32]),
        ("out", &[8]),
    ];
    each_operand(ctx, delta, linear(), |t| {
        engine.delta_step(ctx, dims, &t[0], &t[1], (&t[2], &t[3]), &t[4], &t[5], 1.0)
    });
    let gated: &[(&str, &[usize])] = &[("x", &[4]), ("z", &[4]), ("weight", &[4]), ("out", &[4])];
    each_operand(ctx, gated, linear(), |t| {
        engine.gated_rms_norm(ctx, (&t[0], &t[1]), &t[2], &t[3], (4, 1e-6), GateAct::Silu)
    });
    let group: &[(&str, &[usize])] = &[("x", &[4]), ("weight", &[4]), ("out", &[4])];
    each_operand(ctx, group, linear(), |t| {
        engine.group_rms_norm(ctx, &t[0], &t[1], &t[2], (4, 1), 1e-6)
    });
    let mix: &[(&str, &[usize])] = &[("up", &[8]), ("normed", &[8]), ("out", &[4])];
    each_operand(ctx, mix, linear(), |t| {
        engine.hc_mix(ctx, &t[0], &t[1], &t[2], (4, 2))
    });
    let combine: &[(&str, &[usize])] = &[
        ("res", &[8]),
        ("block", &[4]),
        ("coef", &[2]),
        ("out", &[8]),
    ];
    each_operand(ctx, combine, linear(), |t| {
        engine.hc_combine(ctx, (&t[0], &t[1], &t[2]), &t[3], (4, 2), 1.0)
    });
    let scaled: &[(&str, &[usize])] = &[("block", &[4]), ("coef", &[2]), ("out", &[8])];
    each_operand(ctx, scaled, linear(), |t| {
        engine.group_scale(ctx, (&t[0], &t[1]), &t[2], (4, 2), 1.0)
    });
    let gate: &[(&str, &[usize])] = &[("key", &[8]), ("query", &[8]), ("out", &[2])];
    each_operand(ctx, gate, linear(), |t| {
        engine.ple_gate(ctx, (&t[0], &t[1]), &t[2], (4, 2), 1.0)
    });
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn lora_group_entries_refuse() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let square: &[usize] = &[2, 2];
    let wide: &[usize] = &[2, 4];

    // The adapter weights and their gradients are f32 alone.
    let (u, y) = (f32s(ctx, square), f32s(ctx, wide));
    let half = f16s(ctx, wide);
    let proj = LoraProj {
        b: &half,
        act: &y,
        scale: 1.0,
    };
    assert_says(
        &refusal(|| engine.lora_ub_grouped(ctx, &u, &[proj])),
        "lora_ub_grouped: B must be a non-empty 2-D f32 tensor",
    );
    assert_says(
        &refusal(|| engine.lora_du_grouped(ctx, &u, &[proj])),
        "lora_du_grouped: B must be a non-empty 2-D f32 tensor",
    );
    let grads: &[(&str, &[usize])] = &[("grad_A", &[4, 2]), ("B", wide)];
    let must = |name: &str| format!("lora_grads_grouped: {name} must be");
    each_operand(ctx, grads, must, |t| {
        let proj = LoraGrad {
            dy: &y,
            grad_a: &t[0],
            grad_b: &t[1],
            scale: 1.0,
        };
        engine.lora_grads_grouped(ctx, [&y, &u, &u], &[proj], 0.0)
    });

    // The activations of one set are all f16 or all f32: the outputs of the
    // forward kernel, the inputs of the dU kernel and everything the gradient
    // kernel reads.
    let mixed = |_: &str| "the activation operands of a kernel must be all f16 or all f32".into();
    let mixes: fn(&str) -> String = mixed;
    let b = f32s(ctx, wide);
    let pair: &[(&str, &[usize])] = &[("y0", wide), ("y1", wide)];
    let u4 = f32s(ctx, &[2, 4]);
    for du in [false, true] {
        each_operand(ctx, pair, mixes, |t| {
            let projs = [0, 1].map(|g| LoraProj {
                b: &b,
                act: &t[g],
                scale: 1.0,
            });
            if du {
                engine.lora_du_grouped(ctx, &u4, &projs)
            } else {
                engine.lora_ub_grouped(ctx, &u4, &projs)
            }
        });
    }
    let read: &[(&str, &[usize])] = &[("x", wide), ("u", square), ("du", square), ("dy", wide)];
    let (ga, gb) = (f32s(ctx, &[4, 2]), f32s(ctx, wide));
    each_operand(ctx, read, mixes, |t| {
        let proj = LoraGrad {
            dy: &t[3],
            grad_a: &ga,
            grad_b: &gb,
            scale: 1.0,
        };
        engine.lora_grads_grouped(ctx, [&t[0], &t[1], &t[2]], &[proj], 0.0)
    });

    // On a device without SHADER_F16 the f16 activations are refused.
    let narrow = ComputeEngine::new(ctx).without_shader_f16();
    let (u, y) = (f16s(ctx, square), f16s(ctx, wide));
    let proj = LoraProj {
        b: &b,
        act: &y,
        scale: 1.0,
    };
    assert_says(
        &refusal(|| narrow.lora_ub_grouped(ctx, &u, &[proj])),
        "lora_ub_grouped: f16 activations need a device with SHADER_F16",
    );

    let dst = f16s(ctx, square);
    let a = f16s(ctx, square);
    assert_says(
        &refusal(|| engine.lora_mirror_f16(ctx, &dst, &[LoraMirror { a: &a, col0: 0 }])),
        "lora_mirror_f16: A must be a non-empty 2-D f32 tensor",
    );
}

/// A store for blocks that must refuse before they ask it for anything.
struct NoStore;

impl ExpertStore for NoStore {
    fn place(&mut self, experts: &[u32]) -> Result<PlacedExperts, String> {
        Err(format!("the block asked to place {experts:?}"))
    }

    fn load(&mut self, _ctx: &WgpuContext) -> Result<(), String> {
        Err("the block asked to load".to_string())
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn moe_entries_refuse() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let slots = ExpertSlots::new(ctx, 2, 4, 4).unwrap();
    let shared = ExpertSlots::new(ctx, 1, 4, 4).unwrap();
    let row: &[usize] = &[1, 4];
    let pair: &[(&str, &[usize])] = &[("x", row), ("out", row)];
    let named = |text: &'static str| move |name: &str| format!("{name} {text}");

    let weights = f32s(ctx, &[1]);
    each_operand(ctx, pair, named("must be f32 rows of 4 values"), |t| {
        engine.moe_experts(ctx, &slots, &t[0], 0, &[0], &weights, &t[1], false)
    });
    let (x, out) = (f32s(ctx, row), f32s(ctx, row));
    assert_says(
        &refusal(|| engine.moe_experts(ctx, &slots, &x, 0, &[0], &f16s(ctx, &[1]), &out, false)),
        "1 f32 weights are needed",
    );
    let entry = RowEntry {
        row: 0,
        pick: 0,
        slot: 0,
    };
    let batch = RowBatch::from_entries(4, &[vec![1.0]], &[vec![entry]]).unwrap();
    let buffers = RowBuffers::with_capacity(ctx, &slots, 1, 1).unwrap();
    let half = f16s(ctx, row);
    assert_says(
        &refusal(|| engine.moe_experts_rows(ctx, &slots, &half, &batch, &buffers, 0)),
        "x must be f32 rows of 4 values",
    );
    assert_says(
        &refusal(|| engine.moe_combine_rows(ctx, &slots, &batch, &buffers, &half, false)),
        "out must be f32 rows of 4 values",
    );

    let gate = f32s(ctx, &[4]);
    each_operand(ctx, pair, guard("moe_shared_expert"), |t| {
        engine.moe_shared_expert(ctx, &shared, &gate, &t[0], 0, &t[1])
    });
    assert_says(
        &refusal(|| engine.moe_shared_expert(ctx, &shared, &f16s(ctx, &[4]), &x, 0, &out)),
        "the shared gate must be 4 f32 values",
    );

    let router = f32s(ctx, &[2, 4]);
    assert_says(
        &refusal(|| engine.moe_router_logits(ctx, &router, &half).map(|_| ())),
        "x must be f32 [n, 4]",
    );
    let block = MoeBlock {
        router: &router,
        experts: &slots,
        shared: &shared,
        shared_gate: &gate,
        top_k: 1,
        norm_topk_prob: true,
        skip_beta: 0.0,
    };
    let says = |name: &str| match name {
        "x" => "x must be f32 [n, 4]".to_string(),
        _ => "moe_block_forward: out is f16".to_string(),
    };
    each_operand(ctx, pair, says, |t| {
        let mut resolve = |experts: &[u32]| Err(format!("the block asked for {experts:?}"));
        engine
            .moe_block_forward(ctx, &block, &t[0], &t[1], &mut resolve)
            .map(|_| ())
    });
    each_operand(ctx, pair, says, |t| {
        engine
            .moe_block_forward_streamed(ctx, &block, &t[0], &t[1], &mut NoStore)
            .map(|_| ())
    });

    let late: &[(&str, &[usize])] = &[("x", row), ("coef", row), ("streams", &[1, 16])];
    let late_says = |name: &str| format!("{name} must be f32 rows of");
    each_operand(ctx, late, late_says, |t| {
        let inputs = LateInputs {
            places: &slots,
            x: &t[0],
            coef: &t[1],
            scale: 1.0,
        };
        let expert = LateExpert {
            x_row: 0,
            place: Some(0),
            weight: 1.0,
            coef_row: 0,
            target: 0,
        };
        engine.moe_late_experts(ctx, &inputs, &[expert], &t[2])
    });

    let table = ResidentTable::new(ctx, 1, 2, 2).unwrap();
    let log = RouteLog::new(ctx, 1, 1).unwrap();
    let args = ResidentArgs {
        table: &table,
        log: &log,
        layer: 0,
        entry: 0,
    };
    let logits = f16s(ctx, &[1, 2]);
    assert_says(
        &refusal(|| {
            engine
                .moe_route_resident(ctx, &logits, 0, &args)
                .map(|_| ())
        }),
        "router logits FP16",
    );
    assert_says(
        &refusal(|| {
            engine
                .moe_block_route_resident(ctx, &block, &half, &args)
                .map(|_| ())
        }),
        "x must be 4 f32 values",
    );
    let resident = |name: &str| match name {
        "x" => "x must be 4 f32 values".to_string(),
        _ => "moe_block_forward_resident: out is f16".to_string(),
    };
    each_operand(ctx, pair, resident, |t| {
        engine
            .moe_block_forward_resident(ctx, &block, &t[0], &t[1], &args)
            .map(|_| ())
    });
    let routed = RoutedBlock {
        logits: f32s(ctx, &[1, 2]),
        picks: ResidentPicks {
            ids: f32s(ctx, &[2]),
            weights: f32s(ctx, &[1]),
        },
    };
    let checked = |name: &str| format!("{name} must be 4 f32 values");
    each_operand(ctx, pair, checked, |t| {
        engine.moe_block_run_routed(ctx, &block, &t[0], &t[1], &args, &routed)
    });
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn qwen4_attention_and_index_refuse() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let attention: &[(&str, &[usize])] = &[
        ("qg", &[1, 8]),
        ("k", &[4]),
        ("v", &[4]),
        ("q_norm", &[4]),
        ("k_norm", &[4]),
        ("rope", &[2]),
        ("out", &[4]),
    ];
    let shape = Qwen4AttnShape {
        heads: 1,
        kv_heads: 1,
        head_dim: 4,
        rot_dim: 2,
    };
    let (k_cache, v_cache) = (f16s(ctx, &[4, 1, 4]), f16s(ctx, &[4, 1, 4]));
    let selected = UnifiedTensor::from_u32(ctx, &[0], &[1]);
    let wants = |name: &str| format!("{name} must be FP32 with");
    fn args<'a>(
        t: &'a [UnifiedTensor],
        k_cache: &'a UnifiedTensor,
        v_cache: &'a UnifiedTensor,
    ) -> Qwen4AttnArgs<'a> {
        Qwen4AttnArgs {
            qg: &t[0],
            k: &t[1],
            v: &t[2],
            q_norm: &t[3],
            k_norm: &t[4],
            rope: &t[5],
            k_cache,
            v_cache,
            pos0: 0,
            out: &t[6],
            eps: 1e-6,
        }
    }
    each_operand(ctx, attention, wants, |t| {
        engine.qwen4_attention(ctx, shape, &args(t, &k_cache, &v_cache))
    });
    each_operand(ctx, attention, wants, |t| {
        let args = args(t, &k_cache, &v_cache);
        engine.qwen4_attention_with(ctx, shape, &args, Qwen4AttnPath::Split)
    });
    each_operand(ctx, attention, wants, |t| {
        let args = args(t, &k_cache, &v_cache);
        engine.qwen4_attention_selected(ctx, shape, &args, &selected, 1)
    });
    let t: Vec<UnifiedTensor> = attention.iter().map(|(_, s)| f32s(ctx, s)).collect();
    assert_says(
        &refusal(|| {
            let args = args(&t, &k_cache, &v_cache);
            engine.qwen4_attention_selected(ctx, shape, &args, &f16s(ctx, &[1]), 1)
        }),
        "selected must be a 4-byte list",
    );

    let index: &[(&str, &[usize])] = &[
        ("qk", &[8]),
        ("q_norm", &[4]),
        ("k_norm", &[4]),
        ("rope", &[4]),
        ("q", &[4]),
        ("krows", &[8]),
        ("keys", &[8]),
        ("scores", &[2]),
        ("selected", &[3]),
    ];
    let shape = Qwen4IndexShape {
        heads: 1,
        head_dim: 4,
        rot_dim: 2,
        group: 2,
        budget_groups: 1,
    };
    each_operand(ctx, index, wants, |t| {
        let args = Qwen4IndexArgs {
            qk: &t[0],
            q_norm: &t[1],
            k_norm: &t[2],
            rope: &t[3],
            q: &t[4],
            krows: &t[5],
            keys: &t[6],
            scores: &t[7],
            selected: &t[8],
            pos: 0,
            eps: 1e-6,
        };
        engine.qwen4_index(ctx, shape, &args).map(|_| ())
    });
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn hyper_mix_and_delta_core_refuse() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let weight = f32s(ctx, &[4]);
    let weights = HyperWeights {
        norm: &weight,
        down: &weight,
        up: &weight,
        inject: None,
        eps: 1e-6,
    };
    let mixed: &[(&str, &[usize])] = &[("streams", &[8192]), ("block", &[2048]), ("coef", &[4])];
    each_operand(ctx, mixed, guard("hyper_mix"), |t| {
        let pending = HyperPending {
            block: &t[1],
            coef: &t[2],
            scale: 1.0,
        };
        engine
            .hyper_mix(ctx, &weights, &t[0], Some(&pending))
            .map(|_| ())
    });
    each_operand(ctx, mixed, guard("hyper_mix"), |t| {
        let pending = HyperPending {
            block: &t[1],
            coef: &t[2],
            scale: 1.0,
        };
        engine
            .hyper_mix_keeping(ctx, &weights, &t[0], Some(&pending), None)
            .map(|_| ())
    });

    // The delta kernels exist on Apple GPUs only, so their list does too.
    let proj = (f16s(ctx, &[32, 2048]), f16s(ctx, &[32, 2048]));
    let dims = DeltaDims {
        key_heads: 16,
        value_heads: 32,
        key_dim: 128,
        value_dim: 128,
    };
    let Some(list) = DeltaList::for_layer(ctx, dims, (&proj.0, &proj.1)) else {
        eprintln!("no delta kernels on this GPU: delta_core and delta_fold not called");
        return;
    };
    let core: &[(&str, &[usize])] = &[
        ("qk", &[4096]),
        ("v", &[4096]),
        ("z", &[4096]),
        ("x", &[2048]),
        ("A_log", &[32]),
        ("dt_bias", &[32]),
        ("norm", &[128]),
        ("state", &[32, 128, 128]),
        ("out", &[4096]),
    ];
    let run = |t: &[UnifiedTensor]| {
        let input = DeltaCore {
            qk: &t[0],
            v: &t[1],
            z: &t[2],
            x: &t[3],
            proj_ab: (&proj.0, &proj.1),
            decay: (&t[4], &t[5]),
            norm: &t[6],
            eps: (1e-6, 1e-6),
        };
        engine.delta_core(ctx, &input, (&t[7], &list), &t[8], 1.0, 0..1)
    };
    each_operand(ctx, core, |name| format!("{name} is FP16"), run);
    // A fold of an empty list does nothing, so one token goes in first.
    let t: Vec<UnifiedTensor> = core.iter().map(|(_, s)| f32s(ctx, s)).collect();
    run(&t).unwrap();
    let state = f16s(ctx, &[32, 128, 128]);
    assert_says(
        &refusal(|| engine.delta_fold(ctx, &state, &list)),
        "state is FP16",
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn fused_decode_and_cache_entries_refuse() {
    let (_lock, gpu) = gpu();
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    let split = QkvSplit {
        head_dim: 4,
        q_width: 4,
        kv_width: 4,
        rows: 1,
        pos: 0,
        theta: 1e4,
        inv_freq: None,
        bias: None,
    };
    let must = |name: &str| format!("{name} must be f32, not FP16");
    let four: &[(&str, &[usize])] = &[("qkv", &[12]), ("q", &[4]), ("k", &[4]), ("v", &[4])];
    each_operand(ctx, four, must, |t| {
        engine.rope_qkv_split(ctx, &t[0], &split, (&t[1], &t[2], &t[3]))
    });
    let (qkv, q, k, v) = (
        f32s(ctx, &[12]),
        f32s(ctx, &[4]),
        f32s(ctx, &[4]),
        f32s(ctx, &[4]),
    );
    let bias = f16s(ctx, &[12]);
    let biased = QkvSplit {
        bias: Some(&bias),
        ..split
    };
    assert_says(
        &refusal(|| engine.rope_qkv_split(ctx, &qkv, &biased, (&q, &k, &v))),
        "the bias must be 12 f32 values",
    );
    let (key, value) = (f16s(ctx, &[8]), f16s(ctx, &[8]));
    let two: &[(&str, &[usize])] = &[("qkv", &[12]), ("q", &[4])];
    each_operand(ctx, two, must, |t| {
        engine.rope_qkv_split_cached(ctx, &t[0], &split, &t[1], (&key, &value))
    });
    // The split names its first operand "gate and up".
    let gated: &[(&str, &[usize])] = &[("gate and up", &[8]), ("out", &[4])];
    each_operand(ctx, gated, must, |t| {
        engine.silu_gate_split(ctx, &t[0], &t[1], (1, 4))
    });

    let (src, dst) = (f16s(ctx, &[4]), f16s(ctx, &[4]));
    assert_says(
        &refusal(|| engine.kv_store_f16(ctx, &src, &dst, 0)),
        "kv_store_f16 copies f32 into f16, not FP16",
    );
    let table = f16s(ctx, &[4, 4]);
    let ids = UnifiedTensor::from_u32(ctx, &[0, 1], &[2]);
    let out = f16s(ctx, &[2, 4]);
    assert_says(
        &refusal(|| engine.embedding_gather_table(ctx, &table, &ids, &out)),
        "the lookup writes f32, not FP16",
    );
}
