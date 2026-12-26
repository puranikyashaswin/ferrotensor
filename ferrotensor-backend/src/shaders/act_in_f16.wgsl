// The storage of an activation operand a kernel only reads, f16. A load is
// exact. A module that holds this file starts with `enable f16;`.
alias ACT_IN = f16;

fn act_in_load(x: ACT_IN) -> f32 { return f32(x); }

fn act_in_load4(v: vec4<ACT_IN>) -> vec4<f32> { return vec4<f32>(v); }
