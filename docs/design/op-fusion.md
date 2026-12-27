# Design: fusing chains of element-wise ops (issue #19)

Status: implemented and on by default. `FERROTENSOR_FUSION=0` (or `false`,
`off`, `no`, in any case), read when a GPU device is made, turns it off. A value
that is neither one of these nor `1`, `true`, `on`, `yes` or empty is reported
once on stderr and ignored. This is the `ferrotensor` tensor API; the
`ferrotensor-graph` training path has its own fused block kernels and does not
go through it.

## Problem

A chain of 100 element-wise ops on a `[64]` tensor takes about 17x as long
on the GPU as on the CPU (`benchmarks/RESULTS.md`, "What is still slow").
Batched dispatch already removed the per-op submission cost; what is left is
per-dispatch GPU time (about 9-13 µs each on an Apple M2) and the host work
to build one bind group per op. For small tensors the arithmetic is
negligible: the cost is the number of dispatches.

## How element-wise ops run

- `Tensor::unary_raw` and `Tensor::binary_raw` (`ferrotensor/src/tensor/raw.rs`)
  allocate an output buffer. With fusion on they call
  `GpuContext::elementwise` (a binary op only when both sides have the same
  shape); otherwise `GpuContext::dispatch("unary" | "binary", …)`.
- `GpuContext` (`ferrotensor/src/device.rs`) appends each dispatch to a
  pending list; `ComputeEngine::encode` records all pending dispatches into one
  compute pass at each sync point (`to_vec`, `item`, `synchronize`, or every
  `MAX_PENDING_OPS`).
- The `unary` kernel switches on an op code with two scalars `a`, `b`; the
  `binary` kernel handles broadcasting through a stride table.
- Autograd keeps intermediates alive: `unary_with_grad` captures `x.detach()`
  and `y.detach()` for the backward pass, so in training most intermediate
  outputs are still referenced after the next op runs.

## Constraints

1. **Every tensor that exists must hold its value.** An intermediate that
   autograd, or user code, still references has to be written to its buffer.
2. **Bit-identical results by default.** The benchmark checksums and the
   GPU-vs-CPU tests compare exact bits for element-wise ops. A fused kernel
   computes `x * a` and then `+ b` in one shader, which a GPU compiler may
   contract into one FMA instruction, changing the last bit. Fusion must keep
   each step's result rounded to f32 the way the separate kernels do, or be
   off by default where it cannot.
3. **Binding limits.** A dispatch can bind only
   `max_storage_buffers_per_shader_stage` storage buffers (8 in wgpu's
   defaults; much higher on Metal and on NVIDIA Vulkan drivers, and
   Ferrotensor requests the adapter's full limits). A fused group needs one
   binding per external input and per written output.
4. **No change to the public API** and no lazy evaluation visible to users:
   ops still return ordinary tensors.

## Peephole fusion in the dispatch queue

Ops are fused where dispatches are queued, not in the tensor graph.

1. A step is `{ kind: unary | binary, op, a, b, inputs, output, n }`.
2. `GpuContext` keeps an open fusion group: a program over the same element
   count `n`. A new step joins it when it has the same `n` and the group stays
   within seven buffer slots and seven registers; otherwise the group is closed
   and a new group starts. Any other dispatch, sync point, copy or host write
   closes the group first, so the order against other kernels is unchanged. A
   group is also closed every `MAX_PENDING_OPS` ops. A closed group is one
   dispatch, or one per step for a chain that gets no kernel (see below). A
   step that fast math could write a constant for is never one value in a group
   (see "A kernel per chain shape").
3. The `fused` kernel interprets the program from a storage buffer: for each
   element it runs the instructions in order on registers. No shader is
   generated for it, so one pipeline serves every chain.
4. A chain over 65,536 elements or more, or one that runs a second time, gets a
   kernel of its shape (see "A kernel per chain shape").
5. Both bind the seven slots and the program: eight storage buffers, wgpu's
   default limit, and a uniform. On a device that allows fewer, fusion stays
   off and every op is dispatched on its own.
6. A group of one op has nothing to share, so it is dispatched to `unary` or
   `binary` as with fusion off.

This saves the dispatches and bind groups of all but one op of a group, and
the reads of intermediates (each value stays in a register for the next step).
It does not save the writes of intermediates, which constraint 1 requires
while they are referenced.

### Skipping dead intermediates

An intermediate that no tensor holds any more, as in code without autograd,
is neither written nor bound:

- The `fused` kernel keeps each element's values in seven registers. An
  instruction loads a group input into a register or applies a step to
  registers, and a step's result goes to a bound buffer only when the host
  marks it for a store.
- At each new step and when the group closes, `GpuContext` checks the
  reference count of each value's storage. A value that only the group
  holds can never be read again: its register is freed, a result is never
  stored, and its buffer goes back to the pool at once, so a later step of
  the same group can reuse it.
- Slots go to the inputs, which keep theirs after their tensors are dropped
  because an earlier instruction loads them, and to the results a tensor
  still holds. A dead result takes no slot, so the `tensor-api` 100-op chain
  is one group that loads `x` and stores only its result.
- A group whose results are all dropped records no dispatch.

### A kernel per chain shape

Interpreting costs work for every element and instruction. On a software GPU
(llvmpipe) the `fused` kernel ran chains of 2 to 6 ops on a million elements
or more 1.3 to 2.4 times as long as one dispatch per op. There the `switch` on
an op code read at run time is the larger part of every element-wise kernel.

A chain kernel (`ferrotensor/src/backend/chain.rs`) is the program written out
as straight-line WGSL over the same bindings, calling the same `unary_apply`
and `binary_apply` with literal op codes, so that the compiler keeps only the
cases in use. The scalars stay in the program buffer: chains that differ only
in their scalars share a kernel.

Fast math could write a constant for `x - x`, `x / x`, `x == x`, `x >= x` or
`x <= x` although `x` is infinite or NaN: written into a chain kernel, such a
step is `op(v, v)`, and llvmpipe's compiler gave 0 for `x - x` over
infinities, where one dispatch per op gives NaN. So such a step on one tensor
takes no group: it is the plain dispatch of its op, and the ops around it
still fuse. In `x.relu() - x.relu()` two steps compute the same thing, so the
subtraction starts a new group, which reads the two results from their
buffers. The other ops on one value fuse: `x + x` and `x * x` have no constant
to fold to, `max` and `min` give `x`, and `x > x` and `x < x` are false for
every `x`.

A compile costs more than a small chain saves once. So a chain over fewer than
65,536 elements runs on `fused` the first time and is compiled when its shape
comes back.

A chain that cannot get a kernel runs one dispatch per op, because `fused` can
take longer than the dispatches it saves. That is one whose kernel does not
compile, and a new shape once the device keeps 256 kernels.

## Bit-exactness

WGSL has no way to forbid FMA contraction. Values pass from step to step in
registers, but the steps are picked at run time by op codes read from a
storage buffer, so a compiler cannot contract two steps into one FMA. Each
step calls the same `unary_apply` / `binary_apply` as the `unary` and `binary`
kernels. A compiler could still treat one of those formulas (`gelu`, say)
differently in the two kernels; the tests assert fused and unfused bits for
every op, so such a backend fails them.

A chain kernel does have the steps as straight-line code. Each result there
has a uniform that is always 0 added to its bits, as an integer: the bits do
not change, and a compiler that cannot know the uniform's value has to keep
each step's rounded result. An XOR with the uniform is not enough, because a
negation is itself an XOR of the sign bit: in `a * b`, negate, add `c` the two
XORs around the negation cancel, and LLVM 18 compiles the chain to one fused
multiply-subtract. A test reads the SPIR-V, MSL and HLSL of a chain kernel for
the guard after every step, and others assert the bits of chain kernels against
unfused ones. They pass on software Vulkan (llvmpipe) and on an NVIDIA L4.

## Plan as steps

| # | Step | Outcome |
|---|---|---|
| 1 | The `fused` kernel and `GpuContext::elementwise`, behind `FERROTENSOR_FUSION` | Done. The GPU tests of the tensor API passed with fusion on and off on lavapipe Vulkan, Metal and DX12 (WARP) in CI |
| 2 | Measure `tensor-api` with fusion on | Done on an A10G and a T4 (Vulkan): the 100-op `[64]` chain went from 0.676 to 0.322 ms and from 0.668 to 0.305 ms, with the same checksums (`benchmarks/RESULTS.md`) |
| 3 | Measure the MLP step and `char_transformer` | The MLP step went from 0.855 to 0.673 ms (A10G) and from 0.929 to 0.752 ms (T4). `char_transformer` is not timed |
| 4 | Hardware report on an NVIDIA GPU through Vulkan | Done in the same runs: 229 GPU tests passed with fusion on and off |
| 5 | Turn fusion on by default | Done |
| 6 | A kernel per chain shape | Done. Timed on llvmpipe and on an NVIDIA L4 |

The runs in steps 2 to 4 are from before the chain kernels. Not in
`benchmarks/RESULTS.md` yet: Metal and DX12 on real hardware,
`char_transformer`, and chain kernels on a real GPU. The `fusion-chain`
benchmark measures chains of 2, 4 and 6 ops with fusion off and on:

```sh
cargo run --release -p ferrotensor-benchmarks --bin fusion-chain
```

## Tests

- `ferrotensor/src/tensor/fusion_tests.rs`: every unary and binary op at every
  position of chains of 2 to 6, fused bits against unfused and against plain
  Rust `f32` arithmetic; every op through a chain kernel; a multiply and an add
  that must round one at a time; special values; sizes from one element to more
  than one row of workgroups, and empty shapes; broadcasts, views, in-place
  writes, reads and drops inside a chain; random chains; gradients against the
  unfused path and against finite differences; `no_grad`; several threads. The
  special values and the random chains also run large enough for chain
  kernels. Steps fast math could fold are checked to stay out of a group or
  to start a new one, and the other chains that read a value twice to get
  kernels with the bits of the unfused path.
- `ferrotensor/src/tensor/tests.rs`: interrupted groups, held intermediates
  that fill the binding budget, dead intermediates and pool reuse.
- `ferrotensor/src/device.rs`: the switch and its warning, when a chain is
  compiled, one compile for 1,000 runs of it, a chain kernel that does not
  compile, the cap on chain shapes, and a GPU with too few storage buffers.
- `ferrotensor/src/backend/compute.rs`: every kernel entry point, and a chain
  kernel of every op, translates to SPIR-V, MSL and HLSL, and the guard of a
  chain kernel is checked in all three.
- The existing GPU tests run with the default, fusion on. Run them with
  `FERROTENSOR_FUSION=0` as well to cover the `unary` and `binary` kernels.
