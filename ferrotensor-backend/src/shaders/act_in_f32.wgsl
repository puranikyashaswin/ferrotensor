// The storage of an activation operand a kernel only reads, f32. act_f32.wgsl
// holds the storage of what the kernel writes; the two are chosen apart.
alias ACT_IN = f32;

fn act_in_load(x: ACT_IN) -> f32 { return x; }

fn act_in_load4(v: vec4<ACT_IN>) -> vec4<f32> { return v; }
