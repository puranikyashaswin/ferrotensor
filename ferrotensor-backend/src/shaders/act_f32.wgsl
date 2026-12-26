// --- Activation storage, 32-bit ---
// A kernel reads and writes every binding that holds an activation or the
// gradient of one through the names below, and nothing else knows how those
// values are stored. Here the storage is f32 and the functions are identities;
// act_f16.wgsl has the same names for 16-bit storage. act_in_f32.wgsl and
// act_in_f16.wgsl do the same for an operand a kernel only reads, whose storage
// the matmul and attention kernels pick apart from that of their output.
alias ACT = f32;

fn act_load(x: ACT) -> f32 { return x; }

fn act_store(v: f32) -> ACT { return v; }
