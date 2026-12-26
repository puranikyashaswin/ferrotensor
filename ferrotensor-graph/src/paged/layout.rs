//! Which layers of a model share their pages, and how the memory of a cache is
//! divided.
//!
//! A page is [`PAGE`] positions of as many layers as its pool has columns. Layers
//! that see the same positions form groups of that many, and all groups whose
//! layers have keys and values of one size take their pages from one pool. Muse
//! Glimmer has 39 layers with a window and 13 without: four groups of 13 layers on
//! one pool, so that no memory is set aside for one kind of layer. Layers on different
//! devices never share a page.

use super::{CacheLimits, Group, LayerShape};
use ferrotensor_backend::PAGE;

/// The length of the conversations that the memory is divided for when the layers of a
/// model need several pools.
const USUAL: usize = 16 << 10;

/// Where the layers of a model stand in a cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Layout {
    /// The groups, and the attention of the layers of each.
    pub(super) groups: Vec<Group>,
    pub(super) shapes: Vec<LayerShape>,
    /// The attention of the first layer of each pool, whose keys and values have the
    /// size of all of them, and the layers that a page holds.
    pub(super) pools: Vec<(LayerShape, usize)>,
    /// The group of each layer, and its column in the pool.
    pub(super) layers: Vec<(usize, usize)>,
}

/// How many layers a page holds for kinds of layers that share a pool, by how many
/// there are of each: a kind that is no multiple of it leaves a part of its last page
/// unused, which is an eighth of the memory at most.
fn columns(kinds: &[usize]) -> usize {
    let all: usize = kinds.iter().sum();
    let used = |columns: usize| {
        kinds
            .iter()
            .map(|n| n.div_ceil(columns) * columns)
            .sum::<usize>()
    };
    let most = kinds.iter().copied().min().unwrap_or(1);
    let few_unused = |&c: &usize| (used(c) - all) * 8 <= all;
    (1..=most).rev().find(few_unused).unwrap_or(1)
}

impl Layout {
    pub(super) fn new(layers: &[LayerShape]) -> Self {
        // Layers of one kind, in their order.
        let mut kinds: Vec<(LayerShape, Vec<usize>)> = Vec::new();
        for (i, shape) in layers.iter().enumerate() {
            match kinds.iter_mut().find(|(kind, _)| kind == shape) {
                Some((_, of)) => of.push(i),
                None => kinds.push((*shape, vec![i])),
            }
        }
        let size = |shape: &LayerShape| {
            (
                shape.kv_heads,
                shape.head_dim,
                shape.device,
                shape.draft,
                shape.page_aux_f32,
            )
        };
        let mut layout = Self {
            groups: Vec::new(),
            shapes: Vec::new(),
            pools: Vec::new(),
            layers: vec![(0, 0); layers.len()],
        };
        for (shape, of) in &kinds {
            let known = layout
                .pools
                .iter()
                .position(|(p, _)| size(p) == size(shape));
            let pool = known.unwrap_or_else(|| {
                let same = kinds.iter().filter(|(kind, _)| size(kind) == size(shape));
                let counts: Vec<usize> = same.map(|(_, of)| of.len()).collect();
                layout.pools.push((*shape, columns(&counts)));
                layout.pools.len() - 1
            });
            for of in of.chunks(layout.pools[pool].1) {
                for (column, &layer) in of.iter().enumerate() {
                    layout.layers[layer] = (layout.groups.len(), column);
                }
                layout.groups.push(Group {
                    window: shape.window.map(|w| w as usize),
                    pool,
                    draft: shape.draft,
                });
                layout.shapes.push(*shape);
            }
        }
        layout
    }

    /// The most pages of each pool within the limits, and the longest sequence that has
    /// room in them, given the bytes of a page of each pool and the pages that a sequence
    /// needs; `None` when there is no room for any. Several pools divide the memory as a
    /// conversation of a usual length does, which keeps `kept` pages of each beside those
    /// of its running sequence, and each is held to its part, so that none takes what the
    /// others need. `most` is the most pages that a pool can have on the device.
    pub(super) fn divide(
        limits: &CacheLimits,
        (bytes, most): (&[u64], &[usize]),
        kept: &[usize],
        has_states: bool,
        need: impl Fn(usize) -> Vec<usize>,
    ) -> Option<(Vec<usize>, usize)> {
        if has_states && bytes.len() > 1 {
            if let Some(max_states) = limits.max_states {
                if max_states < 2 {
                    return None;
                }
                let last = bytes.len() - 1;
                let state_cap = max_states.min(most[last]);
                let state_taken = (state_cap as u64).saturating_mul(bytes[last]);
                if state_cap >= 2 && state_taken < limits.bytes {
                    let kv_limits = CacheLimits {
                        bytes: limits.bytes - state_taken,
                        max_states: None,
                        ..*limits
                    };
                    let kv_need = |c| {
                        let mut n = need(c);
                        n.pop();
                        n
                    };
                    let kv_divided = Self::divide_proportional(
                        &kv_limits,
                        (&bytes[..last], &most[..last]),
                        &kept[..last],
                        &kv_need,
                    );
                    if let Some((mut caps, context)) = kv_divided {
                        caps.push(state_cap);
                        return Some((caps, context));
                    }
                }
            }
        }
        if has_states && matches!(limits.max_states, Some(max_states) if max_states < 2) {
            return None;
        }
        let (mut caps, _) = Self::divide_proportional(limits, (bytes, most), kept, &need)?;
        if has_states {
            if let (Some(max_states), Some(last_cap)) = (limits.max_states, caps.last_mut()) {
                *last_cap = (*last_cap).min(max_states);
            }
        }
        let context = longest(limits.context, |context| {
            need(context).iter().zip(&caps).all(|(n, cap)| n <= cap)
        });
        (context > 0).then_some((caps, context))
    }

    fn divide_proportional(
        limits: &CacheLimits,
        (bytes, most): (&[u64], &[usize]),
        kept: &[usize],
        need: &dyn Fn(usize) -> Vec<usize>,
    ) -> Option<(Vec<usize>, usize)> {
        let with_kept = |context: usize| -> Vec<usize> {
            let need = need(context);
            need.iter().zip(kept).map(|(n, kept)| n + kept).collect()
        };
        let taken = |need: &[usize]| -> u64 {
            let each = need.iter().zip(bytes).map(|(&n, b)| n as u64 * b);
            each.sum()
        };
        let usual = longest(limits.context.min(USUAL), |context| {
            let need = with_kept(context);
            taken(&need) <= limits.bytes && need.iter().zip(most).all(|(n, most)| n <= most)
        });
        let one = with_kept(usual);
        let all = u128::from(taken(&one).max(1));
        let caps: Vec<usize> = one
            .iter()
            .zip(most)
            .map(|(&n, &most)| {
                let cap = u128::from(limits.bytes) * n as u128 / all;
                usize::try_from(cap).unwrap_or(usize::MAX).min(most)
            })
            .collect();
        let context = longest(limits.context, |context| {
            need(context).iter().zip(&caps).all(|(n, cap)| n <= cap)
        });
        (usual > 0 && context > 0).then_some((caps, context))
    }
}

/// The longest context up to `most` that `fits`, in whole pages when it is not all of
/// it.
fn longest(most: usize, fits: impl Fn(usize) -> bool) -> usize {
    if fits(most) {
        return most;
    }
    let (mut low, mut high) = (0, most / PAGE + 1);
    while low + 1 < high {
        let middle = (low + high) / 2;
        if fits(middle * PAGE) {
            low = middle;
        } else {
            high = middle;
        }
    }
    low * PAGE
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::super::PageBook;
    use super::*;
    use ferrotensor_backend::DType;

    fn shape(kv_heads: usize, window: Option<u32>) -> LayerShape {
        LayerShape {
            heads: 32,
            kv_heads,
            head_dim: 128,
            window,
            device: 0,
            draft: false,
            page_aux_f32: 0,
        }
    }

    /// Muse Glimmer 1.5 with its draft head.
    fn muse() -> Vec<LayerShape> {
        let (local, global) = (shape(2, Some(2048)), shape(2, None));
        let mut layers = [local, local, local, global].repeat(13);
        layers.extend([shape(8, Some(2048)); 5]);
        layers
    }

    #[test]
    fn layers_on_different_devices_share_no_pool() {
        let mut layers = muse();
        layers.truncate(52);
        layers[28..].iter_mut().for_each(|layer| layer.device = 1);
        let layout = Layout::new(&layers);
        // 21 layers with a window and 7 without, then 18 and 6.
        let pools: Vec<_> = layout.pools.iter().map(|(s, n)| (s.device, *n)).collect();
        assert_eq!(pools, [(0, 7), (1, 6)]);
        for (layer, (group, _)) in layers.iter().zip(&layout.layers) {
            assert_eq!(layout.groups[*group].pool, layer.device);
            assert_eq!(layout.shapes[*group], *layer);
        }
    }

    #[test]
    fn layers_with_and_without_a_window_share_a_pool() {
        let layout = Layout::new(&muse());
        let group = |window, pool| Group {
            window,
            pool,
            draft: false,
        };
        let local = group(Some(2048), 0);
        assert_eq!(
            layout.groups,
            [local, local, local, group(None, 0), group(Some(2048), 1)]
        );
        let columns: Vec<usize> = layout.pools.iter().map(|(_, c)| *c).collect();
        assert_eq!(columns, [13, 5]);
        // The 14th layer with a window is the first of the second group.
        assert_eq!(layout.layers[..4], [(0, 0), (0, 1), (0, 2), (3, 0)]);
        assert_eq!(layout.layers[17], (1, 0));
        assert_eq!(layout.layers[51], (3, 12));
        assert_eq!(layout.layers[56], (4, 4));
        // No two layers of a group stand in one column.
        let mut seen = layout.layers.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 57);

        let plain = Layout::new(&[shape(2, None); 30]);
        assert_eq!((plain.groups.len(), plain.pools[0].1), (1, 30));
    }

    #[test]
    fn a_page_holds_as_many_layers_as_leave_little_unused() {
        assert_eq!(columns(&[39, 13]), 13);
        assert_eq!(columns(&[35, 13]), 13);
        assert_eq!(columns(&[22, 4]), 4);
        assert_eq!(columns(&[20, 12]), 12);
        assert_eq!(columns(&[31, 1]), 1);
        assert_eq!(columns(&[7]), 7);
    }

    /// Two agents with 40 calls each, whose prompts grow to 33,000 tokens, in a cache of 9
    /// gigabytes for Muse Glimmer: every call finds the whole prompt before it.
    #[test]
    fn agents_side_by_side_find_all_that_repeats() {
        let layout = Layout::new(&muse());
        let page = |(shape, columns): &(LayerShape, usize)| {
            shape.page_bytes(DType::FP16) * *columns as u64
        };
        let bytes: Vec<u64> = layout.pools.iter().map(page).collect();
        let limits = CacheLimits {
            bytes: 9_000_000_000,
            context: 1 << 20,
            chunk: 2048,
            dtype: DType::FP16,
            max_states: None,
        };
        let sized = PageBook::new(&layout.groups, &[0; 2], limits.chunk);
        let (caps, context) =
            Layout::divide(&limits, (&bytes, &[usize::MAX; 2]), &[0; 2], false, |c| {
                sized.need(c)
            })
            .expect("room");
        assert!(context > 400_000, "{context}");
        let taken: u64 = caps.iter().zip(&bytes).map(|(&n, b)| n as u64 * b).sum();
        assert!(
            taken <= limits.bytes && taken * 100 > limits.bytes * 99,
            "{taken}"
        );

        let mut book = PageBook::new(&layout.groups, &caps, limits.chunk);
        let mut prompts: Vec<Vec<u32>> = vec![(0..1800).collect(); 2];
        let (mut asked, mut found, mut repeats) = (0, 0, 0);
        for call in 0..40 {
            let mut running = Vec::new();
            for (who, prompt) in prompts.iter_mut().enumerate() {
                let before = if call == 0 { 0 } else { prompt.len() };
                let new = if call == 0 { 750 } else { 780 };
                let word = |i: usize| (who * 100_000 + call * 1000 + i) as u32;
                prompt.extend((0..new).map(word));
                let begin = book.begin(prompt, prompt.len() + 300).expect("room");
                asked += prompt.len();
                repeats += before;
                found += begin.sequence.len().min(before);
                assert!(begin.sequence.len() >= before, "call {call}");
                running.push(begin.sequence);
            }
            for (who, (mut sequence, prompt)) in running.into_iter().zip(&prompts).enumerate() {
                while sequence.len() < prompt.len() {
                    let at = sequence.len();
                    let part = &prompt[at..prompt.len().min(at + limits.chunk)];
                    book.extend(&mut sequence, part.len());
                    book.advance(&mut sequence, part);
                }
                book.keep(&sequence);
                // A reply that does not come back as it was.
                for i in 0..100 {
                    book.extend(&mut sequence, 1);
                    book.advance(&mut sequence, &[(900_000 + who * 1000 + i) as u32]);
                }
                book.keep(&sequence);
                book.finish(sequence);
            }
        }
        assert_eq!(found, repeats);
        assert!(found * 100 >= asked * 95, "{found} of {asked}");
    }

    #[test]
    fn a_small_cache_holds_a_short_conversation() {
        let layout = Layout::new(&muse());
        let sized = PageBook::new(&layout.groups, &[0; 2], 256);
        let limits = |bytes| CacheLimits {
            bytes,
            context: 100_000,
            chunk: 256,
            dtype: DType::FP16,
            max_states: None,
        };
        let page: Vec<u64> = vec![1_703_936, 2_621_440];
        let most = [usize::MAX; 2];
        let need = |c| sized.need(c);
        let divide = |bytes| Layout::divide(&limits(bytes), (&page, &most), &[0; 2], false, need);
        // A page of every group is 4 of the first pool and one of the second.
        assert_eq!(divide(9_000_000), None);
        let (caps, context) = divide(10_000_000).expect("a page");
        assert_eq!((caps, context), (vec![4, 1], PAGE));
        // A model whose limit is lower keeps its limit.
        let short = CacheLimits {
            context: 300,
            ..limits(1 << 40)
        };
        let divided = Layout::divide(&short, (&page, &most), &[0; 2], false, need);
        assert_eq!(divided.expect("room").1, 300);
    }

    #[test]
    fn max_states_assigns_remaining_budget_to_qwen4_kv_and_draft_pools() {
        let main = LayerShape {
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            window: None,
            device: 0,
            draft: false,
            page_aux_f32: 32 * 128,
        };
        let mtp = LayerShape {
            draft: true,
            ..main
        };
        let mut layers = vec![main; 10];
        layers.push(mtp);
        let layout = Layout::new(&layers);
        assert_eq!(layout.groups.len(), 2);
        assert!(!layout.groups[0].draft && layout.groups[1].draft);
        assert_eq!(layout.pools[0].1, 10);
        assert_eq!(layout.pools[1].1, 1);

        let state_bytes = 66_213_888u64;
        let bytes = vec![
            main.page_bytes(DType::FP16) * 10,
            mtp.page_bytes(DType::FP16),
            state_bytes,
        ];
        assert_eq!(bytes[0] + bytes[1], 3_063_808);
        let book = PageBook::new(&layout.groups, &[0; 3], 1024).with_states();
        for (max_states, want_pages) in [(5, 3656), (16, 3418), (80, 2035)] {
            let limits = CacheLimits {
                bytes: 11_000 * (1 << 20),
                context: 1_048_576,
                chunk: 1024,
                dtype: DType::FP16,
                max_states: Some(max_states),
            };
            let (caps, _) =
                Layout::divide(&limits, (&bytes, &[usize::MAX; 3]), &[0, 0, 3], true, |c| {
                    book.need(c)
                })
                .expect("room");
            assert_eq!(caps, vec![want_pages, want_pages, max_states]);
        }
    }

    #[test]
    fn max_states_below_two_is_rejected_for_stateful_layouts() {
        let main = LayerShape {
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            window: None,
            device: 0,
            draft: false,
            page_aux_f32: 0,
        };
        let layout = Layout::new(&[main]);
        let bytes = vec![main.page_bytes(DType::FP16), 64 << 20];
        let book = PageBook::new(&layout.groups, &[0; 2], 256).with_states();
        for bad in [0, 1] {
            let limits = CacheLimits {
                bytes: 16 << 30,
                context: 4096,
                chunk: 256,
                dtype: DType::FP16,
                max_states: Some(bad),
            };
            assert_eq!(
                Layout::divide(&limits, (&bytes, &[usize::MAX; 2]), &[0, 3], true, |c| {
                    book.need(c)
                }),
                None,
                "max_states={bad} must be rejected"
            );
        }
        // Single-pool stateful layout path as well.
        let single_bytes = vec![64 << 20];
        assert_eq!(
            Layout::divide(
                &CacheLimits {
                    bytes: 16 << 30,
                    context: 4096,
                    chunk: 256,
                    dtype: DType::FP16,
                    max_states: Some(1),
                },
                (&single_bytes, &[usize::MAX]),
                &[3],
                true,
                |_| vec![2],
            ),
            None
        );
    }
}
