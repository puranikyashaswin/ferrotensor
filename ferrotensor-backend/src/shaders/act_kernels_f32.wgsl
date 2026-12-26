// What kernels.wgsl needs beside the storage of act_f32.wgsl.

// The element count of a kernel with no parameters of its own, from the
// length of the binding that gives it.
fn act_len(buffer_len: u32) -> u32 { return buffer_len; }

// The element count of a kernel that also has it in its parameters.
fn act_len_or(buffer_len: u32, count: u32) -> u32 { return buffer_len; }

// The key of element i of argmax_rows, whose unsigned order is total_cmp's.
fn act_argmax_key(i: u32) -> u32 { return am_order_key(am_bits[i]); }
