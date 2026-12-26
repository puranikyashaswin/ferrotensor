// One AdamW step of one parameter tensor in one dispatch, in place. The
// gradient is multiplied by `grad_scale` (loss unscaling and clipping) as it
// is read; from there the operations and their order are those of
// `adamw_update`. Bias correction arrives as the reciprocals 1 / (1 - beta^t)
// of step t, computed on the host in f64.

struct AdamwFusedParams {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    inv_bc1: f32,
    inv_bc2: f32,
    grad_scale: f32,
    // The elements the dispatch updates: start <= i < end. The host keeps
    // `end` within the weight.
    start: u32,
    end: u32,
    // 1 - beta1 and 1 - beta2, subtracted on the host. With the subtraction
    // here, Metal's fast math can rewrite the second moment as
    // g * g + beta2 * (v - g * g), which loses about three digits of it.
    one_minus_beta1: f32,
    one_minus_beta2: f32,
};

@group(0) @binding(0) var<storage, read_write> adamw_fused_weight: array<f32>;
@group(0) @binding(1) var<storage, read> adamw_fused_grad: array<f32>;
@group(0) @binding(3) var<storage, read_write> adamw_fused_m: array<f32>;
@group(0) @binding(4) var<storage, read_write> adamw_fused_v: array<f32>;
@group(0) @binding(5) var<uniform> adamw_fused_params: AdamwFusedParams;

@compute @workgroup_size(64)
fn adamw_fused_step(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    // A tensor past 65535 workgroups spills into the y dimension.
    let i = adamw_fused_params.start + gid.x + gid.y * nwg.x * 64u;
    if (i >= adamw_fused_params.end) { return; }

    let g = adamw_fused_grad[i] * adamw_fused_params.grad_scale;
    let m = adamw_fused_m[i] * adamw_fused_params.beta1 + adamw_fused_params.one_minus_beta1 * g;
    let v = adamw_fused_v[i] * adamw_fused_params.beta2 + adamw_fused_params.one_minus_beta2 * g * g;

    adamw_fused_m[i] = m;
    adamw_fused_v[i] = v;

    let m_hat = m * adamw_fused_params.inv_bc1;
    let v_hat = v * adamw_fused_params.inv_bc2;

    // Decoupled weight decay: applied to the weight, not to the gradient.
    var w = adamw_fused_weight[i];
    w = w - adamw_fused_params.lr * (m_hat / (sqrt(v_hat) + adamw_fused_params.eps) + adamw_fused_params.weight_decay * w);
    adamw_fused_weight[i] = w;
}
