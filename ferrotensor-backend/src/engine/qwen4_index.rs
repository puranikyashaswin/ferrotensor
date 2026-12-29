//! The sparse indexer of Qwen4 (QSA): which keys a query of a full-attention
//! layer keeps once the sequence is longer than the budget. See
//! qwen4_index.wgsl for the rule and the kernels.
//!
//! One call handles one token. It always folds the token into the key of its
//! group of `group` tokens (the key cache of the indexer). While the sequence
//! has no more complete groups than the budget keeps, every key is kept, the
//! attention is dense and the call returns `None`. Past that it scores every
//! group, keeps the best `budget_groups` and writes their token positions, then
//! those of the unfinished group, to `selected` for
//! [`qwen4_attention_selected`](ComputeEngine::qwen4_attention_selected).

use super::paged::PAGE;
use super::qwen4_attention::qwen4_rope_table;
use super::{immediate_params, uniform, ComputeEngine, Kernel};
use crate::{DType, UnifiedTensor, WgpuContext};
use std::sync::OnceLock;

/// Threads of the query and key kernels, fixed by the shader.
const THREADS: u32 = 128;

/// Threads of the selection kernel, fixed by the shader.
const SELECT_THREADS: u32 = 256;

/// Bytes of workgroup memory of the selection kernel.
const SELECT_BYTES: u32 = 4096 + 1024;

/// The largest head size, fixed by the shader's workgroup arrays.
const MAX_HEAD_DIM: usize = 256;

/// The most query values of all heads together, fixed by the selection
/// kernel's copy of the queries.
const MAX_QUERY_VALUES: usize = 1024;

/// The shader of this module.
pub(super) fn source() -> String {
    include_str!("../shaders/qwen4_index.wgsl").replace("\r\n", "\n")
}

/// The kernels of one engine.
pub(super) struct Qwen4IndexKernels {
    query: Kernel,
    keys: Kernel,
    select: Kernel,
}

impl Qwen4IndexKernels {
    /// Compiles every entry point, or returns why the device refused them.
    fn compile(ctx: &WgpuContext, immediates: bool) -> Result<Self, String> {
        let mut src = source();
        if immediates {
            src = immediate_params(&src);
        }
        let module =
            ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "qwen4_index", src))?;
        ctx.catch_errors(|| Self {
            query: Kernel::new(ctx, &module, "qwen4_index_q"),
            keys: Kernel::new(ctx, &module, "qwen4_index_keys"),
            select: Kernel::new(ctx, &module, "qwen4_index_select"),
        })
    }
}

/// The sizes of the indexer of one full-attention layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4IndexShape {
    /// Query heads of the indexer (4 in Qwen4); the key has one head.
    pub heads: usize,
    /// Values per head: a multiple of 4, at most 256 (128 in Qwen4), with
    /// `heads * head_dim` at most 1024.
    pub head_dim: usize,
    /// Leading values of a head that RoPE turns: even, at most `head_dim`.
    pub rot_dim: usize,
    /// Tokens per group (4 in Qwen4).
    pub group: usize,
    /// Groups a query keeps (`budget / group`, 512 in Qwen4).
    pub budget_groups: usize,
}

impl Qwen4IndexShape {
    /// Tokens up to which the attention is dense: the sequence has at most
    /// `budget_groups` complete groups.
    #[must_use]
    pub fn dense_tokens(&self) -> usize {
        (self.budget_groups + 1) * self.group - 1
    }

    /// Positions the attention reads at most once the sequence is past
    /// [`dense_tokens`](Self::dense_tokens): the kept groups and the tokens of
    /// the unfinished group.
    #[must_use]
    pub fn selected_tokens(&self) -> usize {
        (self.budget_groups + 1) * self.group - 1
    }
}

/// Host and device page table for a single sequence span, uploaded once so both
/// [`ComputeEngine::qwen4_index`] and [`ComputeEngine::paged_attention_selected`]
/// read the exact same GPU buffer without per-row re-uploads or host/device drift.
pub struct Qwen4PageTable {
    host: Vec<u32>,
    device: UnifiedTensor,
}

impl Qwen4PageTable {
    /// Uploads `pages` once to `ctx` and keeps a matching host copy for bounds validation.
    #[must_use]
    pub fn new(ctx: &WgpuContext, pages: &[u32]) -> Self {
        let device = if pages.is_empty() {
            UnifiedTensor::from_u32(ctx, &[0u32], &[1])
        } else {
            UnifiedTensor::from_u32(ctx, pages, &[pages.len()])
        };
        Self {
            host: pages.to_vec(),
            device,
        }
    }

    /// Physical page IDs on the host.
    #[must_use]
    pub fn host(&self) -> &[u32] {
        &self.host
    }

    /// Matching `u32` page table buffer on the device.
    #[must_use]
    pub fn device(&self) -> &UnifiedTensor {
        &self.device
    }

    /// Number of physical pages in this table.
    #[must_use]
    pub fn len(&self) -> usize {
        self.host.len()
    }

    /// Whether the page table is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.host.is_empty()
    }
}

/// The tensors of one [`ComputeEngine::qwen4_index`] call for the token at
/// position `pos`.
#[derive(Clone, Copy)]
pub struct Qwen4IndexArgs<'a> {
    /// Output of the index projection of the token, f32
    /// `[(heads + 1) * head_dim]`: the query heads, then the key.
    pub qk: &'a UnifiedTensor,
    /// The stored weight of the query norm, f32 `[head_dim]`; the kernel
    /// applies `1 + w` as the model does.
    pub q_norm: &'a UnifiedTensor,
    /// The stored weight of the key norm, like `q_norm`.
    pub k_norm: &'a UnifiedTensor,
    /// Cosines then sines, f32 `[2, rot_dim]`: row 0 at `pos`, row 1 at the
    /// first position of the token's group. [`qwen4_index_rope`] builds it.
    pub rope: &'a UnifiedTensor,
    /// The normed and rotated queries, f32 `[heads * head_dim]`; written only
    /// when the call selects.
    pub q: &'a UnifiedTensor,
    /// The raw keys of the tokens of the unfinished group, f32
    /// `[group, head_dim]`: the state of the indexer between calls. A token
    /// writes only its own row, so a token that runs twice changes nothing.
    pub krows: &'a UnifiedTensor,
    /// The keys of the complete groups: f32 `[capacity_groups, head_dim]` when
    /// `pages` is `None`, or page-indexed `[pool_pages, PAGE / group, head_dim]`
    /// when `pages` is `Some`.
    pub keys: &'a UnifiedTensor,
    /// Validated host + device physical page table of this sequence when `keys` is
    /// page-indexed, or `None` for contiguous `keys`.
    pub pages: Option<&'a Qwen4PageTable>,
    /// The score of every group, f32 `[capacity_groups]`; written only when
    /// the call selects.
    pub scores: &'a UnifiedTensor,
    /// The kept positions, a 4-byte list of at least
    /// [`Qwen4IndexShape::selected_tokens`] values; written only when the call
    /// selects.
    pub selected: &'a UnifiedTensor,
    /// Position of the token: the number of tokens already seen.
    pub pos: usize,
    /// The epsilon of the norms (`rms_norm_eps`).
    pub eps: f32,
}

/// Cosines then sines for [`Qwen4IndexArgs::rope`] of the token at `pos`: row
/// 0 at `pos`, row 1 at the first position of its group of `group` tokens.
#[must_use]
pub fn qwen4_index_rope(theta: f64, rot_dim: usize, pos: usize, group: usize) -> Vec<f32> {
    let mut table = qwen4_rope_table(theta, rot_dim, pos, 1);
    table.extend(qwen4_rope_table(
        theta,
        rot_dim,
        pos - pos % group.max(1),
        1,
    ));
    table
}

impl ComputeEngine {
    /// The kernels, compiled on the first call, or `None` when this device
    /// cannot build them.
    fn qwen4_index_kernels(&self, ctx: &WgpuContext) -> Option<&Qwen4IndexKernels> {
        self.qwen4_idx
            .get_or_init(|| match Qwen4IndexKernels::compile(ctx, self.immediates) {
                Ok(kernels) => Some(kernels),
                Err(e) => {
                    log::warn!("The Qwen4 indexer is off, this device refused its kernels: {e}");
                    None
                }
            })
            .as_ref()
    }

    /// Folds the token at `args.pos` into the indexer's key cache and, when
    /// the sequence has more complete groups than the budget keeps, selects
    /// the keys the token attends to.
    ///
    /// The token sees `n = pos + 1` tokens. Of those, `n / group` groups are
    /// complete and each has one score (the sum over the indexer heads of
    /// `relu(q . key) / sqrt(head_dim)`, shared by all attention heads); the
    /// `budget_groups` best groups are kept, ties to the lower group, then the
    /// `n % group` tokens of the unfinished group. Returns the number of
    /// positions written to `args.selected` (ascending), or `None` when every
    /// key is kept and nothing was written.
    ///
    /// # Errors
    ///
    /// Returns an error when the shape is outside what the kernels run (see
    /// [`Qwen4IndexShape`]), when a tensor has the wrong dtype or size, when
    /// the key cache cannot hold the token's group, and when this device
    /// cannot build the kernels or lacks the workgroup memory they declare.
    pub fn qwen4_index(
        &self,
        ctx: &WgpuContext,
        shape: Qwen4IndexShape,
        args: &Qwen4IndexArgs<'_>,
    ) -> Result<Option<usize>, String> {
        let page_groups = check_args(ctx, shape, args)?;
        if THREADS.max(SELECT_THREADS) > self.small_m_max_threads
            || SELECT_BYTES > self.small_m_max_bytes
        {
            return Err(
                "this device lacks the workgroup memory of the indexer kernels".to_string(),
            );
        }
        let kernels = self
            .qwen4_index_kernels(ctx)
            .ok_or_else(|| "this device cannot build the Qwen4 indexer kernels".to_string())?;
        let to_u32 = |v: usize| u32::try_from(v).map_err(|_| format!("{v} does not fit in a u32"));
        let seen = args
            .pos
            .checked_add(1)
            .ok_or_else(|| "token position overflows".to_string())?;
        let groups = seen / shape.group;
        let tail = seen % shape.group;
        let selects = groups > shape.budget_groups;
        let scale = (shape.head_dim as f32).sqrt().recip();
        let group_idx = args.pos / shape.group;
        let (group_at, pages_buf) = match args.pages {
            Some(table) => {
                let page_id = table.host()[group_idx / page_groups] as usize;
                (
                    page_id * page_groups + (group_idx % page_groups),
                    table.device().buffer(),
                )
            }
            None => (group_idx, self.stub_read(ctx)),
        };
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32(shape.heads)?,
                to_u32(shape.head_dim)?,
                to_u32(shape.rot_dim)?,
                to_u32(shape.group)?,
                to_u32(args.pos % shape.group)?,
                to_u32(group_at)?,
                to_u32(groups)?,
                to_u32(shape.budget_groups)?,
                to_u32(tail)?,
                args.eps.to_bits(),
                scale.to_bits(),
                to_u32(page_groups)?,
                0,
                0,
                0,
                0,
            ]),
        );
        self.run(
            ctx,
            &kernels.keys,
            &[
                (0, &params),
                (1, args.qk.buffer()),
                (3, args.k_norm.buffer()),
                (4, args.rope.buffer()),
                (6, args.krows.buffer()),
                (7, args.keys.buffer()),
            ],
            (1, 1, 1),
        );
        if !selects {
            return Ok(None);
        }
        self.run(
            ctx,
            &kernels.query,
            &[
                (0, &params),
                (1, args.qk.buffer()),
                (2, args.q_norm.buffer()),
                (4, args.rope.buffer()),
                (5, args.q.buffer()),
            ],
            (to_u32(shape.heads)?, 1, 1),
        );
        self.run(
            ctx,
            &kernels.select,
            &[
                (0, &params),
                (5, args.q.buffer()),
                (7, args.keys.buffer()),
                (8, args.scores.buffer()),
                (9, args.selected.buffer()),
                (10, pages_buf),
            ],
            (1, 1, 1),
        );
        args.selected.mark_u32();
        Ok(Some(shape.budget_groups * shape.group + tail))
    }
}

/// Checks the shape and every tensor of a call, returning groups per page (`0` when contiguous).
fn check_args(
    ctx: &WgpuContext,
    shape: Qwen4IndexShape,
    a: &Qwen4IndexArgs<'_>,
) -> Result<usize, String> {
    let Qwen4IndexShape {
        heads,
        head_dim: d,
        rot_dim,
        group,
        budget_groups,
    } = shape;
    if heads == 0 || d == 0 || d > MAX_HEAD_DIM || !d.is_multiple_of(4) {
        return Err(format!(
            "{heads} indexer heads of {d} values: head_dim must be a multiple of 4 up to {MAX_HEAD_DIM}"
        ));
    }
    if heads * d > MAX_QUERY_VALUES {
        return Err(format!(
            "{heads} indexer heads of {d} values exceed the {MAX_QUERY_VALUES} the selection holds"
        ));
    }
    if rot_dim == 0 || rot_dim > d || !rot_dim.is_multiple_of(2) {
        return Err(format!(
            "rot_dim {rot_dim} must be even and at most head_dim {d}"
        ));
    }
    if group == 0 || budget_groups == 0 {
        return Err(format!(
            "the group size {group} and the budget of {budget_groups} groups must be at least 1"
        ));
    }
    let len = |t: &UnifiedTensor| t.shape.iter().product::<usize>();
    for (name, tensor, count) in [
        ("qk", a.qk, (heads + 1) * d),
        ("q_norm", a.q_norm, d),
        ("k_norm", a.k_norm, d),
        ("rope", a.rope, 2 * rot_dim),
        ("q", a.q, heads * d),
        ("krows", a.krows, group * d),
    ] {
        if tensor.dtype != DType::FP32 || len(tensor) != count {
            return Err(format!(
                "{name} must be {:?} with {count} values, not {:?} {:?}",
                DType::FP32,
                tensor.dtype,
                tensor.shape
            ));
        }
        ctx.check_storage_buffer(tensor.buffer(), name)?;
    }
    if a.selected.dtype != DType::FP32 || len(a.selected) < shape.selected_tokens() {
        return Err(format!(
            "selected must be {:?} with at least {} values, not {:?} {:?}",
            DType::FP32,
            shape.selected_tokens(),
            a.selected.dtype,
            a.selected.shape
        ));
    }
    ctx.check_storage_buffer(a.selected.buffer(), "selected")?;
    let seen = a
        .pos
        .checked_add(1)
        .ok_or_else(|| "token position overflows".to_string())?;
    let Some(table) = a.pages else {
        let capacity_groups = len(a.keys) / d;
        for (name, tensor, count) in [
            ("keys", a.keys, capacity_groups * d),
            ("scores", a.scores, capacity_groups),
        ] {
            if tensor.dtype != DType::FP32 || len(tensor) != count {
                return Err(format!(
                    "{name} must be {:?} with {count} values, not {:?} {:?}",
                    DType::FP32,
                    tensor.dtype,
                    tensor.shape
                ));
            }
            ctx.check_storage_buffer(tensor.buffer(), name)?;
        }
        if a.pos / group >= capacity_groups {
            return Err(format!(
                "the key cache holds {capacity_groups} groups, token {} starts group {}",
                a.pos,
                a.pos / group
            ));
        }
        return Ok(0);
    };
    let pages_host = table.host();
    if !PAGE.is_multiple_of(group) {
        return Err(format!("group size {group} must divide page size {PAGE}"));
    }
    let page_groups = PAGE / group;
    let per_page = page_groups * d;
    let aux_elems = len(a.keys);
    if a.keys.dtype != DType::FP32 || aux_elems == 0 || !aux_elems.is_multiple_of(per_page) {
        return Err(format!(
            "keys must hold whole pages of {per_page} f32 values, got {:?} {:?}",
            a.keys.dtype, a.keys.shape
        ));
    }
    let pool_pages = aux_elems / per_page;
    let need_pages = a.pos / PAGE + 1;
    if pages_host.len() < need_pages {
        return Err(format!(
            "token {} needs {need_pages} sequence pages, got {}",
            a.pos,
            pages_host.len()
        ));
    }
    if let Some(&bad) = pages_host[..need_pages]
        .iter()
        .find(|&&p| p as usize >= pool_pages)
    {
        return Err(format!(
            "page id {bad} lies outside keys of {pool_pages} pages"
        ));
    }
    let need_groups = seen / group;
    if a.scores.dtype != DType::FP32 || len(a.scores) < need_groups {
        return Err(format!(
            "scores must hold at least {need_groups} f32 values, got {:?} {:?}",
            a.scores.dtype, a.scores.shape
        ));
    }
    ctx.check_storage_buffer(a.keys.buffer(), "keys")?;
    ctx.check_storage_buffer(a.scores.buffer(), "scores")?;
    ctx.check_storage_buffer(table.device().buffer(), "pages")?;
    Ok(page_groups)
}

/// The engine's cell for the kernels.
pub(super) type Qwen4IndexCell = OnceLock<Option<Qwen4IndexKernels>>;

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{qwen4_index_rope, source, Qwen4IndexShape};

    fn validate(src: &str, capabilities: naga::valid::Capabilities) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("qwen4 index: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!(
                "qwen4 index: WGSL validation error:\n{}",
                e.emit_to_string(src)
            );
        }
    }

    #[test]
    fn the_index_shader_validates() {
        validate(&source(), naga::valid::Capabilities::empty());
    }

    #[test]
    fn the_index_shader_validates_with_immediates() {
        let src = super::immediate_params(&source());
        assert!(!src.contains("var<uniform>"));
        validate(&src, naga::valid::Capabilities::IMMEDIATES);
    }

    #[test]
    fn the_dense_limit_of_the_real_checkpoint_is_2051_tokens() {
        let shape = Qwen4IndexShape {
            heads: 4,
            head_dim: 128,
            rot_dim: 64,
            group: 4,
            budget_groups: 512,
        };
        assert_eq!(shape.dense_tokens(), 2051);
        assert_eq!(shape.selected_tokens(), 2051);
    }

    #[test]
    fn the_index_rope_holds_the_token_row_then_the_group_start_row() {
        // Token 6 of groups of 4 starts its group at position 4.
        let table = qwen4_index_rope(10_000.0, 4, 6, 4);
        assert_eq!(table.len(), 8);
        let want = |p: f64, i: usize| p * 10_000f64.powf(-(2.0 * i as f64) / 4.0);
        for (row, p) in [6.0f64, 4.0].into_iter().enumerate() {
            for i in 0..2 {
                assert_eq!(table[row * 4 + i], want(p, i).cos() as f32);
                assert_eq!(table[row * 4 + 2 + i], want(p, i).sin() as f32);
            }
        }
    }

    #[test]
    fn storage_binding_limit_rejects_oversized_indexer_buffers() {
        assert!(crate::WgpuContext::check_storage_binding_limit(
            (128 << 20) + 4,
            128 << 20,
            "keys"
        )
        .is_err());
        assert!(
            crate::WgpuContext::check_storage_binding_limit(128 << 20, 128 << 20, "keys").is_ok()
        );
    }
}
