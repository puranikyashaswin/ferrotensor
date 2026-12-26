// --- Activation storage, 32-bit module ---
// kernels.wgsl reads and writes every binding that holds an activation or the
// gradient of one through the names below, and nothing else knows how those
// values are stored. Here the storage is f32 and the functions are identities;
// act_f16.wgsl has the same names for 16-bit storage.
alias ACT = f32;

fn act_load(x: ACT) -> f32 { return x; }

fn act_store(v: f32) -> ACT { return v; }

// The element count of a kernel with no parameters of its own, from the
// length of the binding that gives it.
fn act_len(buffer_len: u32) -> u32 { return buffer_len; }

// The element count of a kernel that also has it in its parameters.
fn act_len_or(buffer_len: u32, count: u32) -> u32 { return buffer_len; }

// The key of element i of argmax_rows, whose unsigned order is total_cmp's.
fn act_argmax_key(i: u32) -> u32 { return am_order_key(am_bits[i]); }
