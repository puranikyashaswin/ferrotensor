//! Attention for the rows of many sequences at once, against a key-value cache in
//! pages.
//!
//! A page holds [`PAGE`] positions of a layer's keys and values, laid out
//! `[page][kv_head][position][head_dim]`, so that an attention workgroup reads one
//! run of memory. A sequence owns pages in any order, and two sequences that start
//! alike can own the same ones. [`PagedRows`] says for every row of a step where
//! its sequence stands and where its pages are. One such table serves every layer
//! with the same attention window.

mod coop;
mod shaders;

pub use shaders::PAGE;

use super::{
    check_storage_binding_bytes, check_tensor_binding, grid, groups64, immediate_params, uniform,
    Arg, ComputeEngine, Kernel, RopeFreqs,
};
use crate::{DType, UnifiedTensor, WgpuContext};
use shaders::{rows_source, selected_source, Variant};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Most bytes of partial outputs of one pass over the rows of a step.
const PASS_BYTES: usize = 64 << 20;

/// Chosen keys that one workgroup of attention over a list of them takes.
const SELECTED_CHUNK: usize = 128;

/// The largest dimension of a dispatch grid.
const MAX_GROUPS: usize = 65_535;

/// The rows of one sequence in a step, and its pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedSpan<'a> {
    /// The position of the first row in its sequence.
    pub position: usize,
    /// The rows: one of a sequence that decodes, more of a prompt.
    pub rows: usize,
    /// The number, within the sequence, of the first page of `pages`.
    pub first_page: usize,
    /// The places in the cache of the sequence's pages from `first_page` to the
    /// one that holds the last row.
    pub pages: &'a [u32],
    /// Whether every row sees all of these rows, the later ones too and whatever the
    /// window, as the rows of a block that a draft head fills do. Otherwise a row sees
    /// those up to its own.
    pub block: bool,
}

/// Where [`ComputeEngine::paged_split_heads`] finds the heads in the rows of a joined
/// projection, and what it does to them.
#[derive(Clone, Copy)]
pub struct PagedHeads<'a> {
    /// Values of a joined row.
    pub width: usize,
    /// The first value of the heads in it: the query heads, then the key heads, then
    /// the value heads. A multiple of 4, as `width` is.
    pub first: usize,
    /// Query heads, or 0 for rows that only leave keys and values.
    pub q_heads: usize,
    /// Key heads, and value heads.
    pub kv_heads: usize,
    /// The RoPE base frequency, or `None` for a layer without positions.
    pub theta: Option<f32>,
    /// `[2, head_dim]`: the weights of the RMSNorm of the query heads, then of that of
    /// the key heads.
    pub norms: &'a UnifiedTensor,
    /// The epsilon of both norms.
    pub eps: f32,
}

/// Rows of the step that run in one dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pass {
    /// The first row and how many there are.
    rows: (u32, u32),
    /// The first page entry of the table and how many there are.
    items: (u32, u32),
    /// Pages that the rows see, over all rows.
    slots: u32,
    /// Whether these rows are of spans that the cooperative kernel takes.
    long: bool,
}

/// Host metadata for one sequence span inside [`PagedRows`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedRowSpan {
    /// The position of the first row in its sequence.
    pub position: usize,
    /// Number of rows of this sequence in the step.
    pub rows: usize,
    /// Logical page index of `pages[0]`.
    pub first_page: usize,
    /// Physical page IDs from `first_page` to the last page of this span.
    pub pages: Vec<u32>,
}

/// What every row of a step sees of a cache in pages, on the device.
pub struct PagedRows {
    rows: usize,
    heads: usize,
    head_dim: usize,
    /// One more than the last place a row reads or writes, in pages.
    pages: usize,
    /// `[rows, 2]`: the position of each row and its place in the cache.
    places: UnifiedTensor,
    /// The rows and then the pages they see (see paged_attention.wgsl).
    table: UnifiedTensor,
    passes: Vec<Pass>,
    /// The pages of the long spans, on a card with 16x16 cooperative matrices.
    long_pages: Option<UnifiedTensor>,
    /// Per-sequence spans as passed to [`Self::new`].
    spans: Vec<PagedRowSpan>,
}

/// The table of a step before it goes to the device.
#[derive(Debug, Default, PartialEq, Eq)]
struct Table {
    places: Vec<u32>,
    rows: Vec<[u32; 4]>,
    items: Vec<[u32; 4]>,
    passes: Vec<Pass>,
}

fn to_u32(n: usize) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| format!("{n} does not fit in a u32"))
}

/// The table for `spans`, whose rows see the `window` positions up to their own,
/// or all when it is 0, in passes of at most `slots` pages over all rows, and
/// at most `max_entries` total `[u32; 4]` rows+items entries. Spans of `long` rows and more get
/// passes of their own.
fn table(
    spans: &[PagedSpan<'_>],
    window: usize,
    slots: usize,
    max_entries: usize,
    long: usize,
) -> Result<Table, String> {
    let mut out = Table::default();
    let mut pass = Pass {
        rows: (0, 0),
        items: (0, 0),
        slots: 0,
        long: false,
    };
    let check_entries = |rows_len: usize, items_len: usize| -> Result<(), String> {
        let total = rows_len
            .checked_add(items_len)
            .ok_or_else(|| "paged row table entry count overflows".to_string())?;
        if total > max_entries {
            return Err(format!(
                "paged row table needs {total} entries ({} bytes), exceeding the device storage buffer limit of {} entries ({} bytes)",
                (total as u128) * 16,
                max_entries,
                (max_entries as u128) * 16
            ));
        }
        to_u32(total)?;
        Ok(())
    };
    for (s, span) in spans.iter().enumerate() {
        let span_end = span
            .position
            .checked_add(span.rows)
            .ok_or_else(|| format!("sequence {s} position + rows overflows"))?;
        let seen = |r: usize| -> Result<(usize, usize), String> {
            let own = span
                .position
                .checked_add(r)
                .ok_or_else(|| format!("sequence {s} position overflows"))?;
            let next = own
                .checked_add(1)
                .ok_or_else(|| format!("sequence {s} next position overflows"))?;
            let begin = if window == 0 {
                0
            } else {
                next.saturating_sub(window)
            };
            if span.block {
                Ok((begin.min(span.position), span_end))
            } else {
                Ok((begin, next))
            }
        };
        let page_of = |p: usize| {
            p.checked_sub(span.first_page)
                .and_then(|i| span.pages.get(i))
                .copied()
        };
        // The first row of the span that the current pass has.
        let mut first = 0;
        // Rows side by side read the same pages, so these go page by page.
        let list = |out: &mut Table, (from, to): (usize, usize)| -> Result<(), String> {
            if from == to {
                return Ok(());
            }
            let first_page = seen(from)?.0 / PAGE;
            let last_page = (seen(to - 1)?.1 - 1) / PAGE;
            for page in first_page..=last_page {
                let place = page_of(page).ok_or_else(|| {
                    format!("sequence {s} has no page {page}, which its rows need")
                })?;
                let page_pos = page
                    .checked_mul(PAGE)
                    .ok_or_else(|| format!("page {page} position overflows"))?;
                let page_pos_u32 = to_u32(page_pos)?;
                for r in from..to {
                    let (begin, end) = seen(r)?;
                    let begin_page = begin / PAGE;
                    if page >= begin_page && page_pos < end {
                        let number = page - begin_page;
                        let row = out.rows.len() - (to - r);
                        check_entries(out.rows.len(), out.items.len().saturating_add(1))?;
                        out.items
                            .push([to_u32(row)?, to_u32(number)?, page_pos_u32, place]);
                    }
                }
            }
            Ok(())
        };
        for r in 0..span.rows {
            let (begin, end) = seen(r)?;
            let pages = (end - 1) / PAGE - begin / PAGE + 1;
            let full = (pass.slots as usize).saturating_add(pages) > slots.min(MAX_GROUPS)
                || pass.long != (span.rows >= long);
            if pass.rows.1 > 0 && full {
                list(&mut out, (first, r))?;
                pass.items.1 = to_u32(out.items.len())? - pass.items.0;
                out.passes.push(pass);
                pass = Pass {
                    rows: (to_u32(out.rows.len())?, 0),
                    items: (to_u32(out.items.len())?, 0),
                    slots: 0,
                    long: false,
                };
                first = r;
            }
            pass.long = span.rows >= long;
            if pages > MAX_GROUPS {
                return Err(format!("a row sees {pages} pages, more than a grid has"));
            }
            let own = span
                .position
                .checked_add(r)
                .ok_or_else(|| format!("sequence {s} position overflows"))?;
            let page = page_of(own / PAGE)
                .ok_or_else(|| format!("sequence {s} has no page for its position {own}"))?;
            let place = (page as usize)
                .checked_mul(PAGE)
                .and_then(|base| base.checked_add(own % PAGE))
                .ok_or_else(|| format!("sequence {s} cache slot index overflows"))?;
            check_entries(out.rows.len().saturating_add(1), out.items.len())?;
            out.places.extend([to_u32(own)?, to_u32(place)?]);
            out.rows
                .push([to_u32(begin)?, to_u32(end)?, pass.slots, to_u32(pages)?]);
            pass.slots += to_u32(pages)?;
            pass.rows.1 += 1;
        }
        list(&mut out, (first, span.rows))?;
    }
    if pass.rows.1 > 0 {
        pass.items.1 = to_u32(out.items.len())? - pass.items.0;
        out.passes.push(pass);
    }
    Ok(out)
}

impl PagedRows {
    /// The rows of `spans`, one sequence after the other, for attention of `heads`
    /// query heads of `head_dim` values. A row sees the `window` positions up to its
    /// own, or all of them when `window` is `None`.
    ///
    /// # Errors
    /// When a sequence lacks a page that its rows need, when there are no rows, and
    /// when a size does not fit in a `u32`.
    pub fn new(
        ctx: &WgpuContext,
        spans: &[PagedSpan<'_>],
        window: Option<u32>,
        (heads, head_dim): (usize, usize),
    ) -> Result<Self, String> {
        let slot = (heads * head_dim * 4).max(1);
        Self::in_passes(ctx, spans, window, (heads, head_dim), PASS_BYTES / slot)
    }

    /// [`new`](Self::new) with at most `slots` pages, over all rows, in a pass, for
    /// tests and benchmarks.
    ///
    /// # Errors
    /// As [`new`](Self::new).
    #[doc(hidden)]
    pub fn in_passes(
        ctx: &WgpuContext,
        spans: &[PagedSpan<'_>],
        window: Option<u32>,
        (heads, head_dim): (usize, usize),
        slots: usize,
    ) -> Result<Self, String> {
        let max_bind = ComputeEngine::storage_binding_limit(ctx);
        let max_entries = usize::try_from(max_bind / 16).unwrap_or(usize::MAX);
        let coop = ctx.profile().attends_long_spans_on_matrices() && matches!(head_dim, 64 | 128);
        let long = if coop { coop::MIN_ROWS } else { usize::MAX };
        let table = table(
            spans,
            window.unwrap_or(0) as usize,
            slots,
            max_entries,
            long,
        )?;
        let long: Vec<u32> = spans
            .iter()
            .filter(|s| s.rows >= long)
            .flat_map(|s| s.pages)
            .copied()
            .collect();
        let rows = table.rows.len();
        if rows == 0 {
            return Err("a step has no rows".into());
        }
        let places_bytes = (rows as u64)
            .checked_mul(8)
            .ok_or_else(|| "paged places buffer size overflows".to_string())?;
        check_storage_binding_bytes(ctx, "paged row places", places_bytes)?;
        let last = |i: usize| table.items.iter().map(|item| item[i] as usize).max();
        let pages = last(3).map_or(0, |place| place + 1);
        let entries = rows + table.items.len();
        let table_bytes = (entries as u64)
            .checked_mul(16)
            .ok_or_else(|| "paged attention table size overflows".to_string())?;
        check_storage_binding_bytes(ctx, "paged attention table", table_bytes)?;
        let rows_u32 = to_u32(rows)?;
        let words: Vec<u32> = table
            .rows
            .iter()
            .chain(&table.items)
            .flatten()
            .copied()
            .collect();
        // The page entries follow the rows.
        let passes = table
            .passes
            .iter()
            .map(|pass| Pass {
                items: (pass.items.0 + rows_u32, pass.items.1),
                ..*pass
            })
            .collect();
        let host_spans = spans
            .iter()
            .map(|s| PagedRowSpan {
                position: s.position,
                rows: s.rows,
                first_page: s.first_page,
                pages: s.pages.to_vec(),
            })
            .collect();
        Ok(Self {
            rows,
            heads,
            head_dim,
            pages,
            places: UnifiedTensor::from_u32(ctx, &table.places, &[rows, 2]),
            table: UnifiedTensor::from_u32(ctx, &words, &[entries, 4]),
            passes,
            long_pages: (!long.is_empty())
                .then(|| UnifiedTensor::from_u32(ctx, &long, &[long.len()])),
            spans: host_spans,
        })
    }

    /// The rows of the step.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// Host metadata for each sequence span in row order.
    #[must_use]
    pub fn spans(&self) -> &[PagedRowSpan] {
        &self.spans
    }

    /// Whether the cache tensors `k` and `v` have shape
    /// `[pages, kv_heads, PAGE, head_dim]` with enough pages for these rows, and
    /// whether they are f16.
    fn check(&self, k: &UnifiedTensor, v: &UnifiedTensor, kv_heads: usize) -> Result<bool, String> {
        let half = match (k.dtype, v.dtype) {
            (DType::FP32, DType::FP32) => false,
            (DType::FP16, DType::FP16) => true,
            other => return Err(format!("the cache is {other:?}, not f32 or f16")),
        };
        validate_paged_kv_shapes(&k.shape, &v.shape, kv_heads, self.head_dim, self.pages)?;
        Ok(half)
    }

    /// Whether `t` is f32 with `per_row` values for every row.
    fn holds(&self, name: &str, t: &UnifiedTensor, per_row: usize) -> Result<(), String> {
        let (want, got) = (self.rows * per_row, t.shape.iter().product::<usize>());
        if t.dtype != DType::FP32 || got != want {
            return Err(format!(
                "{name} must be {want} f32 values, got {got} {:?}",
                t.dtype
            ));
        }
        Ok(())
    }
}

/// The kernels of `paged_attention.wgsl` for one variant.
struct AttentionKernels {
    split: Kernel,
    reduce: Kernel,
}

/// The kernels of `paged_rows.wgsl` for one type of cache.
struct RowKernels {
    store: Kernel,
    rope: Kernel,
    heads: Kernel,
}

/// The kernels of `paged_selected.wgsl` for one type of cache.
struct SelectedKernels {
    decode: Kernel,
    reduce: Kernel,
}

type Built<T> = Option<Arc<T>>;

/// The compiled kernels of an engine; `None` is one that the device refused.
#[derive(Default)]
pub(super) struct PagedKernels {
    attention: Mutex<HashMap<Variant, Built<AttentionKernels>>>,
    /// For a cache in f32 and in f16.
    rows: [OnceLock<Built<RowKernels>>; 2],
    /// For selected-key attention over an f32 or f16 paged cache.
    selected: [OnceLock<Built<SelectedKernels>>; 2],
    /// The cooperative attention for long spans, by the values of a head.
    coop: Mutex<HashMap<usize, Built<Kernel>>>,
}

impl ComputeEngine {
    fn paged_attention_kernels(&self, ctx: &WgpuContext, v: Variant) -> Built<AttentionKernels> {
        let mut cache = self
            .paged
            .attention
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        cache
            .entry(v)
            .or_insert_with(|| {
                let mut src = v.source();
                if self.immediates {
                    src = immediate_params(&src);
                }
                let built = ctx
                    .catch_errors(|| {
                        ctx.shader_checks()
                            .module(&ctx.device, "paged_attention", src)
                    })
                    .and_then(|module| {
                        ctx.catch_errors(|| AttentionKernels {
                            split: Kernel::new(ctx, &module, "paged_attention_split"),
                            reduce: Kernel::new(ctx, &module, "paged_attention_reduce"),
                        })
                    });
                built
                    .map_err(|e| log::warn!("this device has no attention over pages: {e}"))
                    .ok()
                    .map(Arc::new)
            })
            .clone()
    }

    fn paged_row_kernels(&self, ctx: &WgpuContext, half: bool) -> Result<&RowKernels, String> {
        let built = self.paged.rows[usize::from(half)].get_or_init(|| {
            let mut src = rows_source(half);
            if self.immediates {
                src = immediate_params(&src);
            }
            ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "paged_rows", src))
                .and_then(|module| {
                    ctx.catch_errors(|| RowKernels {
                        store: Kernel::new(ctx, &module, "paged_store"),
                        rope: Kernel::new(ctx, &module, "paged_rope"),
                        heads: Kernel::new(ctx, &module, "paged_split_heads"),
                    })
                })
                .map_err(|e| log::warn!("this device cannot write a cache in pages: {e}"))
                .ok()
                .map(Arc::new)
        });
        built
            .as_deref()
            .ok_or_else(|| "this device cannot write a cache in pages".to_string())
    }

    fn paged_selected_kernels(
        &self,
        ctx: &WgpuContext,
        half: bool,
    ) -> Result<&SelectedKernels, String> {
        const WORKGROUP_BYTES: u32 = 8192 + 4096 + 64 + 512;
        if SELECTED_CHUNK as u32 > self.small_m_max_threads
            || WORKGROUP_BYTES > self.small_m_max_bytes
        {
            return Err(
                "this device lacks the workgroup resources for selected paged attention"
                    .to_string(),
            );
        }
        let built = self.paged.selected[usize::from(half)].get_or_init(|| {
            let mut src = selected_source(half);
            if self.immediates {
                src = immediate_params(&src);
            }
            ctx.catch_errors(|| {
                ctx.shader_checks()
                    .module(&ctx.device, "paged_selected", src)
            })
            .and_then(|module| {
                ctx.catch_errors(|| SelectedKernels {
                    decode: Kernel::new(ctx, &module, "paged_selected_decode"),
                    reduce: Kernel::new(ctx, &module, "paged_selected_reduce"),
                })
            })
            .map_err(|e| log::warn!("this device cannot attend to selected pages: {e}"))
            .ok()
            .map(Arc::new)
        });
        built
            .as_deref()
            .ok_or_else(|| "this device cannot attend to selected pages".to_string())
    }

    /// The attention kernels for `heads` query heads on `kv_heads` KV heads and the
    /// parts the query heads of a KV head are taken in.
    fn paged_variant(
        &self,
        (heads, kv_heads, head_dim): (usize, usize, usize),
        half: bool,
        most: Option<u32>,
    ) -> Option<(Variant, u32)> {
        if PAGE as u32 > self.small_m_max_threads
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
        {
            return None;
        }
        let group = u32::try_from(heads / kv_heads).ok()?;
        let head_dim = u32::try_from(head_dim).ok()?;
        Variant::of((group, head_dim), half, self.small_m_max_bytes, most)
    }

    /// Whether this device runs attention over pages for a layer of `(heads,
    /// kv_heads, head_dim)` with an f16 or f32 cache. Compiles the kernels on the
    /// first call.
    pub fn paged_attention_ready(
        &self,
        ctx: &WgpuContext,
        shape: (usize, usize, usize),
        half: bool,
    ) -> bool {
        self.paged_variant(shape, half, None)
            .is_some_and(|(v, _)| self.paged_attention_kernels(ctx, v).is_some())
            && self.paged_row_kernels(ctx, half).is_ok()
    }

    /// Attention of the rows of `q` (`[rows, heads, head_dim]`) against the pages
    /// `rows` gives each of them in the cache tensors `(k, v)` of `kv_heads` heads,
    /// with the softmax of `q k / sqrt(head_dim)`; `out` is shaped like `q`.
    ///
    /// # Errors
    /// When a tensor has the wrong type or size, when the pages lie outside the
    /// cache, when storage bindings or dispatch grids exceed device limits, or when
    /// this device cannot run the kernels for the shape. Nothing is recorded then.
    pub fn paged_attention(
        &self,
        ctx: &WgpuContext,
        rows: &PagedRows,
        q: &UnifiedTensor,
        (k, v, kv_heads): (&UnifiedTensor, &UnifiedTensor, usize),
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        self.paged_attention_in_parts(ctx, rows, q, (k, v, kv_heads), out, None)
    }

    /// [`paged_attention`](Self::paged_attention) with at most `most` query heads in
    /// a workgroup, for tests and benchmarks.
    ///
    /// # Errors
    /// As [`paged_attention`](Self::paged_attention).
    #[doc(hidden)]
    pub fn paged_attention_in_parts(
        &self,
        ctx: &WgpuContext,
        rows: &PagedRows,
        q: &UnifiedTensor,
        (k, v, kv_heads): (&UnifiedTensor, &UnifiedTensor, usize),
        out: &UnifiedTensor,
        most: Option<u32>,
    ) -> Result<(), String> {
        let (heads, head_dim) = (rows.heads, rows.head_dim);
        rows.holds("the queries", q, heads * head_dim)?;
        rows.holds("the attention's output", out, heads * head_dim)?;
        let half = rows.check(k, v, kv_heads)?;
        check_tensor_binding(ctx, "paged attention queries", q)?;
        check_tensor_binding(ctx, "paged attention output", out)?;
        check_tensor_binding(ctx, "paged attention keys", k)?;
        check_tensor_binding(ctx, "paged attention values", v)?;
        check_tensor_binding(ctx, "paged attention table", &rows.table)?;
        let shape = (heads, kv_heads, head_dim);
        let refused = || format!("this device has no attention over pages for {shape:?}");
        let (variant, parts) = self.paged_variant(shape, half, most).ok_or_else(refused)?;
        let heads_u32 = to_u32(heads)?;
        let kv_heads_u32 = to_u32(kv_heads)?;
        let split_x = u32::try_from(kv_heads)
            .ok()
            .and_then(|h| h.checked_mul(parts))
            .ok_or_else(|| format!("kv_heads {kv_heads} * parts {parts} overflows u32"))?;
        let max_wg = ctx.device.limits().max_compute_workgroups_per_dimension;
        // Validate every pass before recording any pass so a failure records nothing.
        let coop = (half && most.is_none() && rows.long_pages.is_some())
            .then(|| self.paged_coop_kernel(ctx, head_dim))
            .flatten();
        let mut planned = Vec::with_capacity(rows.passes.len());
        for pass in rows.passes.iter().filter(|p| coop.is_none() || !p.long) {
            let slots = (pass.slots as usize).checked_mul(heads).ok_or_else(|| {
                format!("paged attention slots overflow ({} * {heads})", pass.slots)
            })?;
            let part_bytes = (slots as u64)
                .checked_mul(head_dim as u64)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| "paged attention scratch byte size overflows".to_owned())?;
            let ml_bytes = (slots as u64)
                .checked_mul(8)
                .ok_or_else(|| "paged attention ml scratch byte size overflows".to_owned())?;
            check_storage_binding_bytes(ctx, "paged attention partial output", part_bytes)?;
            check_storage_binding_bytes(ctx, "paged attention partial stats", ml_bytes)?;
            if pass.items.1 > 0 {
                check_workgroups(split_x, pass.items.1, 1, max_wg)?;
            }
            let groups = check_workgroups(heads_u32, pass.rows.1, 1, max_wg)?;
            planned.push((pass, slots, groups));
        }
        let kernels = self
            .paged_attention_kernels(ctx, variant)
            .ok_or_else(refused)?;
        let scale = 1.0 / (head_dim as f32).sqrt();
        for (pass, slots, groups) in planned {
            let params = uniform(
                ctx,
                bytemuck::cast_slice(&[
                    heads_u32,
                    kv_heads_u32,
                    parts,
                    scale.to_bits(),
                    pass.rows.0,
                    pass.items.0,
                    0,
                    0,
                ]),
            );
            let part = UnifiedTensor::empty(ctx, &[slots, head_dim]);
            let ml = UnifiedTensor::empty(ctx, &[slots, 2]);
            if pass.items.1 > 0 {
                let entries: [(u32, &dyn Arg); 7] = [
                    (0, q.buffer()),
                    (1, k.buffer()),
                    (2, v.buffer()),
                    (3, rows.table.buffer()),
                    (4, part.buffer()),
                    (5, ml.buffer()),
                    (6, &params),
                ];
                self.run(ctx, &kernels.split, &entries, (split_x, pass.items.1, 1));
            }
            let reduce: [(u32, &dyn Arg); 5] = [
                (3, rows.table.buffer()),
                (4, part.buffer()),
                (5, ml.buffer()),
                (6, &params),
                (7, out.buffer()),
            ];
            self.run(ctx, &kernels.reduce, &reduce, groups);
        }
        coop.map_or(Ok(()), |kernel| {
            self.paged_coop_attention(ctx, &kernel, rows, [q, k, v, out], kv_heads_u32)
        })
    }

    /// Whether this device runs [`paged_attention_selected`](Self::paged_attention_selected)
    /// over a cache in f32, and in f16 where it has f16, for the shapes that
    /// [`paged_attention_ready`](Self::paged_attention_ready) takes.
    ///
    /// # Errors
    /// Why it does not.
    pub fn paged_attention_selected_ready(&self, ctx: &WgpuContext) -> Result<(), String> {
        self.paged_selected_kernels(ctx, false)?;
        if ctx.device.features().contains(wgpu::Features::SHADER_F16) {
            self.paged_selected_kernels(ctx, true)?;
        }
        Ok(())
    }

    /// Attends a single query row `q` (`[1, heads * head_dim]`, f32) over `count`
    /// logical positions in `selected` (`u32` buffer) mapped through `pages`
    /// (`num_pages` physical page IDs) in `(k, v)` (`[pool_pages, kv_heads, PAGE, head_dim]`),
    /// writing `out` (`[1, heads * head_dim]`, f32).
    ///
    /// # Errors
    /// When a tensor has the wrong dtype or size, when `(heads, kv_heads, head_dim)`
    /// is unsupported, or when this device cannot build the kernels.
    pub fn paged_attention_selected(
        &self,
        ctx: &WgpuContext,
        (heads, kv_heads, head_dim): (usize, usize, usize),
        (q, out): (&UnifiedTensor, &UnifiedTensor),
        (k, v): (&UnifiedTensor, &UnifiedTensor),
        (selected, count): (&UnifiedTensor, usize),
        (pages, num_pages): (&UnifiedTensor, usize),
    ) -> Result<(), String> {
        if heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || head_dim == 0
            || head_dim > 256
            || !head_dim.is_multiple_of(4)
        {
            return Err(format!(
                "selected paged attention does not support ({heads}, {kv_heads}, {head_dim})"
            ));
        }
        if count == 0 || num_pages == 0 {
            return Err("selected paged attention needs at least one key and one page".to_string());
        }
        let half = match (k.dtype, v.dtype) {
            (DType::FP32, DType::FP32) => false,
            (DType::FP16, DType::FP16) => true,
            other => return Err(format!("the cache is {other:?}, not f32 or f16")),
        };
        let pool_pages = validate_selected_kv_shapes(&k.shape, &v.shape, kv_heads, head_dim)?;
        let checked_len = |name: &str, t: &UnifiedTensor| {
            t.shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| format!("{name} size overflows"))
        };
        let width = heads
            .checked_mul(head_dim)
            .ok_or_else(|| "selected paged attention width overflows".to_string())?;
        for (name, t) in [("the query", q), ("the output", out)] {
            let has = checked_len(name, t)?;
            if t.dtype != DType::FP32 || has != width {
                return Err(format!(
                    "{name} must be {width} f32 values, got {has} {:?}",
                    t.dtype
                ));
            }
        }
        if selected.dtype != DType::FP32 || !selected.is_u32() {
            return Err(format!(
                "selected must be a u32 index tensor (from_u32 or qwen4_index), got {:?} (is_u32={})",
                selected.dtype,
                selected.is_u32()
            ));
        }
        if pages.dtype != DType::FP32 || !pages.is_u32() {
            return Err(format!(
                "pages must be a u32 page-id tensor (from_u32), got {:?} (is_u32={})",
                pages.dtype,
                pages.is_u32()
            ));
        }
        if checked_len("selected", selected)? < count {
            return Err(format!("selected holds fewer than {count} positions"));
        }
        if checked_len("pages", pages)? < num_pages {
            return Err(format!("pages holds fewer than {num_pages} page ids"));
        }
        let group = heads / kv_heads;
        let parts = (1..=group)
            .find(|&p| group.is_multiple_of(p) && group / p <= 8)
            .unwrap_or(group);
        let g_n = group / parts;
        let chunks = count.div_ceil(SELECTED_CHUNK);
        let d4 = head_dim / 4;
        let scale = (head_dim as f32).sqrt().recip();
        let limits = ctx.device.limits();
        let max_wg = limits.max_compute_workgroups_per_dimension;
        let max_bind = ComputeEngine::storage_binding_limit(ctx);
        check_tensor_binding(ctx, "selected paged attention keys", k)?;
        check_tensor_binding(ctx, "selected paged attention values", v)?;
        check_tensor_binding(ctx, "selected paged attention query", q)?;
        check_tensor_binding(ctx, "selected paged attention output", out)?;
        check_tensor_binding(ctx, "selected paged attention indices", selected)?;
        check_tensor_binding(ctx, "selected paged attention pages", pages)?;
        let y_groups = kv_heads
            .checked_mul(parts)
            .ok_or_else(|| "selected paged attention dispatch height overflows".to_string())?;
        let y_groups_u32 = to_u32(y_groups)?;
        let chunks_u32 = to_u32(chunks)?;
        let heads_u32 = to_u32(heads)?;
        let decode_groups = check_workgroups(chunks_u32, y_groups_u32, 1, max_wg)?;
        if chunks > 1 {
            check_selected_scratch_bytes(heads, chunks, head_dim, max_bind)?;
            check_workgroups(heads_u32, 1, 1, max_wg)?;
        }
        let kernels = self.paged_selected_kernels(ctx, half)?;
        let words = [
            [heads_u32, to_u32(kv_heads)?, to_u32(d4)?, to_u32(g_n)?],
            [
                to_u32(parts)?,
                to_u32(count)?,
                to_u32(SELECTED_CHUNK)?,
                chunks_u32,
            ],
            [scale.to_bits(), to_u32(num_pages)?, to_u32(pool_pages)?, 0],
        ];
        let params = uniform(ctx, bytemuck::cast_slice(&words));
        let scratch = (chunks > 1).then(|| {
            (
                UnifiedTensor::empty(ctx, &[heads, chunks, head_dim]),
                UnifiedTensor::empty(ctx, &[heads, chunks, 2]),
            )
        });
        let (buf_a, buf_b) = match &scratch {
            Some((opart, ml)) => (opart.buffer(), ml.buffer()),
            None => (self.stub_rw_a(ctx), self.stub_rw_b(ctx)),
        };
        let entries: [(u32, &dyn Arg); 9] = [
            (0, &params),
            (1, k.buffer()),
            (2, v.buffer()),
            (3, q.buffer()),
            (4, selected.buffer()),
            (5, pages.buffer()),
            (6, out.buffer()),
            (7, buf_a),
            (8, buf_b),
        ];
        self.run(ctx, &kernels.decode, &entries, decode_groups);
        if let Some((opart, ml)) = &scratch {
            let reduce: [(u32, &dyn Arg); 4] = [
                (0, &params),
                (6, out.buffer()),
                (7, opart.buffer()),
                (8, ml.buffer()),
            ];
            self.run(ctx, &kernels.reduce, &reduce, (heads_u32, 1, 1));
        }
        Ok(())
    }

    /// Writes the keys and values of a step's rows (`[rows, kv_heads * head_dim]`
    /// each) to their places in the cache tensors `(k, v)`.
    ///
    /// # Errors
    /// As [`paged_attention`](Self::paged_attention).
    pub fn paged_store(
        &self,
        ctx: &WgpuContext,
        rows: &PagedRows,
        (keys, values): (&UnifiedTensor, &UnifiedTensor),
        (k, v, kv_heads): (&UnifiedTensor, &UnifiedTensor, usize),
    ) -> Result<(), String> {
        if rows.head_dim == 0 || !rows.head_dim.is_multiple_of(4) {
            return Err(format!(
                "paged_store needs a nonzero head_dim divisible by 4, got {}",
                rows.head_dim
            ));
        }
        let width = kv_heads * rows.head_dim;
        rows.holds("the keys", keys, width)?;
        rows.holds("the values", values, width)?;
        let half = rows.check(k, v, kv_heads)?;
        check_tensor_binding(ctx, "paged_store cache keys", k)?;
        check_tensor_binding(ctx, "paged_store cache values", v)?;
        check_tensor_binding(ctx, "paged_store places", &rows.places)?;
        check_tensor_binding(ctx, "paged_store keys", keys)?;
        check_tensor_binding(ctx, "paged_store values", values)?;
        let kernels = self.paged_row_kernels(ctx, half)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32(rows.rows)?,
                to_u32(kv_heads)?,
                to_u32(rows.head_dim / 4)?,
                0,
            ]),
        );
        let entries: [(u32, &dyn Arg); 6] = [
            (0, k.buffer()),
            (1, v.buffer()),
            (2, rows.places.buffer()),
            (3, keys.buffer()),
            (4, values.buffer()),
            (5, &params),
        ];
        self.run(
            ctx,
            &kernels.store,
            &entries,
            groups64(rows.rows * width / 4),
        );
        Ok(())
    }

    /// RoPE of the heads of `x` (`[rows, heads * head_dim]`) by the position of each
    /// row, into `out`, with the base frequency or the table of
    /// [`rope_freqs`](Self::rope_freqs).
    ///
    /// # Errors
    /// As [`paged_attention`](Self::paged_attention).
    pub fn paged_rope(
        &self,
        ctx: &WgpuContext,
        rows: &PagedRows,
        (x, out): (&UnifiedTensor, &UnifiedTensor),
        (theta, inv_freq): (f32, Option<&RopeFreqs>),
    ) -> Result<(), String> {
        let head_dim = rows.head_dim;
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(format!(
                "paged_rope needs a nonzero even head_dim, got {head_dim}"
            ));
        }
        if let Some(freqs) = inv_freq {
            freqs
                .check(head_dim)
                .map_err(|e| format!("paged_rope: {e}"))?;
        }
        let heads = x.shape.iter().product::<usize>() / (rows.rows * head_dim).max(1);
        rows.holds("the rows to rotate", x, heads * head_dim)?;
        rows.holds("the rotated rows", out, heads * head_dim)?;
        check_tensor_binding(ctx, "paged_rope places", &rows.places)?;
        check_tensor_binding(ctx, "paged_rope input", x)?;
        check_tensor_binding(ctx, "paged_rope output", out)?;
        let kernels = self.paged_row_kernels(ctx, false)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32(rows.rows)?,
                to_u32(heads)?,
                to_u32(head_dim)?,
                0,
                theta.to_bits(),
                u32::from(inv_freq.is_some()),
                0,
                0,
            ]),
        );
        let table: &dyn Arg = match inv_freq {
            Some(freqs) => freqs.device.buffer(),
            None => self.stub_read(ctx),
        };
        let entries: [(u32, &dyn Arg); 5] = [
            (2, rows.places.buffer()),
            (3, x.buffer()),
            (4, out.buffer()),
            (5, table),
            (6, &params),
        ];
        let pairs = rows.rows * heads * head_dim / 2;
        self.run(ctx, &kernels.rope, &entries, groups64(pairs));
        Ok(())
    }

    /// Splits the `joined` rows of a projection (`[rows, heads.width]`) into heads:
    /// each query and key head goes through its RMSNorm and is rotated by the row's
    /// position, the queries go to `q` (`[rows, q_heads * head_dim]`, `None` without
    /// query heads), and the keys and values to the row's place in the cache tensors
    /// `(k, v)`.
    ///
    /// # Errors
    /// As [`paged_attention`](Self::paged_attention), and for heads whose size is not
    /// a multiple of 8.
    pub fn paged_split_heads(
        &self,
        ctx: &WgpuContext,
        rows: &PagedRows,
        joined: &UnifiedTensor,
        heads: &PagedHeads<'_>,
        q: Option<&UnifiedTensor>,
        (k, v): (&UnifiedTensor, &UnifiedTensor),
    ) -> Result<(), String> {
        let head_dim = rows.head_dim;
        let end = heads.first + (heads.q_heads + 2 * heads.kv_heads) * head_dim;
        let sized = heads.first.is_multiple_of(4) && heads.width.is_multiple_of(4);
        if head_dim == 0
            || !head_dim.is_multiple_of(8)
            || !sized
            || end > heads.width
            || heads.kv_heads == 0
        {
            return Err(format!(
                "heads of {head_dim} values from {} on do not fit rows of {}",
                heads.first, heads.width
            ));
        }
        rows.holds("the joined rows", joined, heads.width)?;
        let norms: usize = heads.norms.shape.iter().product();
        if heads.norms.dtype != DType::FP32 || norms != 2 * head_dim {
            return Err(format!(
                "the norms' weights must be {} f32 values",
                2 * head_dim
            ));
        }
        match q {
            Some(q) => rows.holds("the queries", q, heads.q_heads * head_dim)?,
            None if heads.q_heads == 0 => {}
            None => return Err("the queries have nowhere to go".into()),
        }
        let half = rows.check(k, v, heads.kv_heads)?;
        check_tensor_binding(ctx, "paged_split_heads cache keys", k)?;
        check_tensor_binding(ctx, "paged_split_heads cache values", v)?;
        check_tensor_binding(ctx, "paged_split_heads places", &rows.places)?;
        check_tensor_binding(ctx, "paged_split_heads joined", joined)?;
        check_tensor_binding(ctx, "paged_split_heads norms", heads.norms)?;
        if let Some(q) = q {
            check_tensor_binding(ctx, "paged_split_heads queries", q)?;
        }
        let kernels = self.paged_row_kernels(ctx, half)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32(head_dim / 8)?,
                to_u32(heads.q_heads)?,
                to_u32(heads.kv_heads)?,
                to_u32(rows.rows)?,
                to_u32(heads.width / 4)?,
                heads.theta.unwrap_or(1.0).to_bits(),
                u32::from(heads.theta.is_some()),
                heads.eps.to_bits(),
                to_u32(heads.first / 4)?,
                0,
                0,
                0,
            ]),
        );
        let queries: &dyn Arg = match q {
            Some(q) => q.buffer(),
            None => self.stub_rw_a(ctx),
        };
        let entries: [(u32, &dyn Arg); 7] = [
            (0, k.buffer()),
            (1, v.buffer()),
            (2, rows.places.buffer()),
            (3, joined.buffer()),
            (4, queries),
            (5, heads.norms.buffer()),
            (6, &params),
        ];
        let vectors = to_u32(rows.rows * (heads.q_heads + heads.kv_heads))?;
        self.run(ctx, &kernels.heads, &entries, grid(vectors));
        Ok(())
    }
}

fn validate_paged_kv_shapes(
    k_shape: &[usize],
    v_shape: &[usize],
    kv_heads: usize,
    head_dim: usize,
    min_pages: usize,
) -> Result<usize, String> {
    if kv_heads == 0 {
        return Err("paged cache expects a nonzero kv_heads".to_string());
    }
    let pool_pages = k_shape.first().copied().unwrap_or(0);
    let expected = [pool_pages, kv_heads, PAGE, head_dim];
    if pool_pages == 0 || k_shape != expected || v_shape != expected {
        return Err(format!(
            "paged cache expects matching non-empty KV shapes [pages, {kv_heads}, {PAGE}, {head_dim}], got {k_shape:?} and {v_shape:?}"
        ));
    }
    if pool_pages < min_pages {
        return Err(format!(
            "the cache has {pool_pages} page(s) and the rows need {min_pages}"
        ));
    }
    Ok(pool_pages)
}

fn validate_selected_kv_shapes(
    k_shape: &[usize],
    v_shape: &[usize],
    kv_heads: usize,
    head_dim: usize,
) -> Result<usize, String> {
    validate_paged_kv_shapes(k_shape, v_shape, kv_heads, head_dim, 1)
}

fn check_workgroups(x: u32, y: u32, z: u32, max_wg: u32) -> Result<(u32, u32, u32), String> {
    if x.max(y).max(z) > max_wg {
        return Err(format!(
            "paged attention dispatch ({x}, {y}, {z}) exceeds device limit {max_wg} workgroups per dimension"
        ));
    }
    Ok((x, y, z))
}

fn check_selected_scratch_bytes(
    heads: usize,
    chunks: usize,
    head_dim: usize,
    max_bind: u64,
) -> Result<(u64, u64), String> {
    let bytes = |cols: usize| {
        heads
            .checked_mul(chunks)
            .and_then(|n| n.checked_mul(cols))
            .and_then(|n| (n as u64).checked_mul(4))
            .ok_or_else(|| "selected paged attention temporary size overflows".to_string())
    };
    let (opart_bytes, ml_bytes) = (bytes(head_dim)?, bytes(2)?);
    if opart_bytes > max_bind || ml_bytes > max_bind {
        return Err(format!(
            "selected paged attention temporary buffers ({opart_bytes} / {ml_bytes} bytes) exceed device binding limit ({max_bind} bytes)"
        ));
    }
    Ok((opart_bytes, ml_bytes))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::{
        check_selected_scratch_bytes, check_workgroups, validate_paged_kv_shapes,
        validate_selected_kv_shapes, PagedSpan, Pass, Table, PAGE,
    };
    use crate::{ComputeEngine, WgpuContext};

    #[test]
    #[ignore = "needs a GPU"]
    fn the_question_for_chosen_keys_builds_the_kernels_of_every_cache() {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        engine
            .paged_attention_selected_ready(&ctx)
            .expect("the kernels");
        let half = ctx.device.features().contains(wgpu::Features::SHADER_F16);
        let built = engine.paged.selected.each_ref().map(|k| k.get().is_some());
        assert_eq!(built, [true, half]);
    }

    fn table(
        s: &[PagedSpan<'_>],
        window: usize,
        slots: usize,
        most: usize,
    ) -> Result<Table, String> {
        super::table(s, window, slots, most, 32)
    }

    fn span(position: usize, rows: usize, first_page: usize, pages: &[u32]) -> PagedSpan<'_> {
        PagedSpan {
            position,
            rows,
            first_page,
            pages,
            block: false,
        }
    }

    #[test]
    fn a_table_lists_every_page_a_row_sees() {
        // A sequence that decodes at position 300 with a window of 200, and two rows
        // of a prompt across the end of a page.
        let spans = [span(300, 1, 0, &[7, 3, 9]), span(127, 2, 0, &[4, 5])];
        let got = table(&spans, 200, 1000, usize::MAX).expect("a table");
        assert_eq!(
            got.places,
            [300, 9 * 128 + 44, 127, 4 * 128 + 127, 128, 5 * 128]
        );
        assert_eq!(got.rows, [[101, 301, 0, 3], [0, 128, 3, 1], [0, 129, 4, 2]]);
        let items = [
            [0, 0, 0, 7],
            [0, 1, 128, 3],
            [0, 2, 256, 9],
            // Page by page: both rows see the first page, the second row the next.
            [1, 0, 0, 4],
            [2, 0, 0, 4],
            [2, 1, 128, 5],
        ];
        assert_eq!(got.items, items);
        assert_eq!(
            got.passes,
            [Pass {
                rows: (0, 3),
                items: (0, 6),
                slots: 6,
                long: false,
            }]
        );
    }

    #[test]
    fn passes_hold_whole_rows_and_no_more_pages_than_asked() {
        let pages: Vec<u32> = (0..10).rev().collect();
        for (window, slots) in [(0, 8), (0, 3), (300, 8), (300, 1), (1, 5)] {
            let spans = [
                span(2 * PAGE - 3, 40, 0, &pages),
                span(900, 1, 0, &pages),
                span(5, 3, 0, &pages),
            ];
            let got = table(&spans, window, slots, usize::MAX).expect("a table");
            assert_eq!(got.rows.len(), 44);
            let mut row = 0;
            let mut item = 0;
            for pass in &got.passes {
                assert_eq!((pass.rows.0, pass.items.0), (row, item));
                assert_eq!(pass.long, row < 40, "the first span has 40 rows");
                (row, item) = (row + pass.rows.1, item + pass.items.1);
                assert!(pass.slots as usize <= slots || pass.rows.1 == 1, "{pass:?}");
                // Every page of every row stands once, with the slots side by side.
                let rows = &got.rows[pass.rows.0 as usize..row as usize];
                let mut base = 0;
                for (r, see) in rows.iter().enumerate() {
                    assert_eq!(see[2], base);
                    base += see[3];
                    let of_row = |i: &&[u32; 4]| i[0] == pass.rows.0 + r as u32;
                    let items = &got.items[pass.items.0 as usize..item as usize];
                    let mut numbers: Vec<u32> = items.iter().filter(of_row).map(|i| i[1]).collect();
                    numbers.sort_unstable();
                    assert_eq!(numbers, (0..see[3]).collect::<Vec<_>>());
                    for i in items.iter().filter(of_row) {
                        assert_eq!(i[2] / 128, see[0] / 128 + i[1]);
                        assert!(i[2] < see[1] && i[2] + 128 > see[0]);
                    }
                }
                assert_eq!(base, pass.slots);
            }
            assert_eq!((row as usize, item as usize), (44, got.items.len()));
        }
    }

    #[test]
    fn the_rows_of_a_block_see_each_other_whole() {
        let block = PagedSpan {
            block: true,
            ..span(127, 3, 0, &[4, 5])
        };
        let got = table(&[block], 10, 1000, usize::MAX).expect("a table");
        let own = [127, 4 * 128 + 127, 128, 5 * 128, 129, 5 * 128 + 1];
        assert_eq!(got.places, own);
        assert_eq!(
            got.rows,
            [[118, 130, 0, 2], [119, 130, 2, 2], [120, 130, 4, 2]]
        );
        let items = [
            [0, 0, 0, 4],
            [1, 0, 0, 4],
            [2, 0, 0, 4],
            [0, 1, 128, 5],
            [1, 1, 128, 5],
            [2, 1, 128, 5],
        ];
        assert_eq!(got.items, items);
        // A window shorter than the block takes none of it away.
        let got = table(&[block], 2, 1000, usize::MAX).expect("a table");
        let seen: Vec<[u32; 2]> = got.rows.iter().map(|r| [r[0], r[1]]).collect();
        assert_eq!(seen, [[126, 130], [127, 130], [127, 130]]);
    }

    #[test]
    fn a_missing_page_is_an_error() {
        // With a window the pages before it need not be there.
        assert!(table(&[span(400, 1, 2, &[1, 2])], 100, 10, usize::MAX).is_ok());
        for (spans, window) in [
            (span(400, 1, 2, &[1, 2]), 0),
            (span(400, 1, 2, &[1, 2]), 200),
            (span(400, 1, 0, &[1, 2, 3]), 0),
            (span(383, 2, 0, &[1, 2, 3]), 0),
        ] {
            assert!(
                table(&[spans], window, 10, usize::MAX).is_err(),
                "{spans:?} {window}"
            );
        }
    }

    #[test]
    fn table_rejects_position_overflow_and_storage_binding_limit() {
        // Position near usize::MAX must return Err instead of wrapping or panicking.
        assert!(table(&[span(usize::MAX, 1, 0, &[0])], 0, 10, usize::MAX).is_err());
        assert!(table(&[span(usize::MAX - 1, 2, 0, &[0])], 0, 10, usize::MAX).is_err());
        // Oversized row+item entry count must fail cleanly before GPU upload.
        let pages: Vec<u32> = (0..512).collect();
        let big = span(0, 1024, 0, &pages);
        // 1024 rows across 8 pages produce 1024 + ~4608 entries > 500 entries.
        assert!(table(&[big], 0, 10_000, 500).is_err());
        // 65,536 causal rows need ~16.8M entries (~257 MiB), exceeding 128 MiB (8,388,608 entries).
        let huge = span(0, 65_536, 0, &pages);
        assert!(table(&[huge], 0, 65_535, (128 << 20) / 16).is_err());
    }

    #[test]
    fn selected_attention_host_guards_reject_bad_kv_scratch_and_dispatch() {
        assert_eq!(
            validate_selected_kv_shapes(&[2, 1, PAGE, 4], &[2, 1, PAGE, 4], 1, 4),
            Ok(2)
        );
        assert!(validate_selected_kv_shapes(&[2, 1, PAGE, 4], &[1, 1, PAGE, 4], 1, 4).is_err());
        assert!(validate_selected_kv_shapes(&[0, 1, PAGE, 4], &[0, 1, PAGE, 4], 1, 4).is_err());
        assert!(validate_selected_kv_shapes(&[2, 2, PAGE, 4], &[2, 2, PAGE, 4], 1, 4).is_err());
        assert!(validate_selected_kv_shapes(&[2, 1, PAGE, 8], &[2, 1, PAGE, 8], 1, 4).is_err());
        assert!(validate_selected_kv_shapes(&[2, 1, PAGE], &[2, 1, PAGE], 1, 4).is_err());

        // 256 * 513 * 256 * 4 = 128.25 MiB exceeds a 128 MiB storage binding limit.
        assert!(check_selected_scratch_bytes(256, 513, 256, 128 << 20).is_err());
        assert!(check_selected_scratch_bytes(usize::MAX, 2, 4, u64::MAX).is_err());
        assert!(check_selected_scratch_bytes(16, 4, 256, 128 << 20).is_ok());

        // 65536 workgroups exceeds a 65535 per-dimension limit.
        assert!(check_workgroups(65_536, 1, 1, 65_535).is_err());
        assert!(check_workgroups(2, 8_192, 1, 65_535).is_ok());
    }

    #[test]
    fn paged_kv_shape_check_rejects_wrong_kv_heads_and_flat_tensors() {
        assert_eq!(
            validate_paged_kv_shapes(&[4, 2, PAGE, 32], &[4, 2, PAGE, 32], 2, 32, 3),
            Ok(4)
        );
        // Same or larger element count with wrong kv_heads must fail.
        assert!(validate_paged_kv_shapes(&[4, 2, PAGE, 32], &[4, 2, PAGE, 32], 1, 32, 1).is_err());
        assert!(validate_paged_kv_shapes(&[4, 2, PAGE, 32], &[4, 2, PAGE, 32], 4, 32, 1).is_err());
        assert!(validate_paged_kv_shapes(&[4, 2, PAGE, 32], &[4, 2, PAGE, 32], 0, 32, 1).is_err());
        // Flat tensor with identical element count must fail.
        assert!(
            validate_paged_kv_shapes(&[4 * 2 * PAGE * 32], &[4 * 2 * PAGE * 32], 2, 32, 1).is_err()
        );
        // Fewer pages than rows require must fail.
        assert!(validate_paged_kv_shapes(&[2, 2, PAGE, 32], &[2, 2, PAGE, 32], 2, 32, 3).is_err());
    }
}
