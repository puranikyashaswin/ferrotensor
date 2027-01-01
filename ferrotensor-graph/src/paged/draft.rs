//! A pass of a draft head over blocks of rows in the cache of its model.

use super::{Conversations, Sequence, Step};
use ferrotensor_autograd::no_grad;
use ferrotensor_backend::{ComputeEngine, UnifiedTensor};
use std::ops::Range;

/// A draft head that proposes the next tokens of a batch of sequences in one pass over
/// their blocks (see [`Conversations::draft`]).
pub trait Drafter {
    /// The rows of a block: the last token of a sequence and one for each token to
    /// propose.
    fn block(&self) -> usize;

    /// The layers of the head among those of
    /// [`layer_shapes`](super::PagedModel::layer_shapes).
    fn layers(&self) -> Range<usize>;

    /// The pass over a block for each of the tokens `last`, whose sequences hold every
    /// token before them: what [`choose`](Self::choose) needs, to be read back.
    ///
    /// # Errors
    /// What the device refuses.
    fn draft_step(
        &self,
        engine: &ComputeEngine,
        last: &[u32],
        step: Step<'_>,
    ) -> Result<Vec<UnifiedTensor>, String>;

    /// The tokens proposed after each of `last`, at most `block() - 1`, from the values
    /// read back.
    fn choose(&self, last: &[u32], read: &[Vec<f32>]) -> Vec<Vec<u32>>;
}

/// The result of [`Conversations::draft`].
pub struct DraftPass {
    /// What [`Drafter::draft_step`] gave for the sequences that took part, to be read
    /// back; empty when none did.
    pub tensors: Vec<UnifiedTensor>,
    /// The last token of each of the blocks, `None` for a sequence that took no part.
    last: Vec<Option<u32>>,
}

impl DraftPass {
    /// The tokens proposed for each of the blocks, from the values of
    /// [`tensors`](Self::tensors): none for a sequence that took no part.
    #[must_use]
    pub fn choose(&self, drafter: &dyn Drafter, read: &[Vec<f32>]) -> Vec<Vec<u32>> {
        let taking_part: Vec<u32> = self.last.iter().copied().flatten().collect();
        let mut proposed = drafter.choose(&taking_part, read).into_iter();
        self.last
            .iter()
            .map(|last| last.and_then(|_| proposed.next()).unwrap_or_default())
            .collect()
    }
}

impl Conversations {
    /// Runs `drafter` over one block for each `(sequence, last token)` of `blocks`, whose
    /// token has not gone through [`run`](Self::run) yet. The block takes the pages that
    /// [`begin`](Self::begin) reserved and gives them back. A sequence with less room
    /// than a block before the `total` it was begun for takes no part, and the others
    /// still draft; one that shall draft up to its end is begun for a block more.
    ///
    /// # Errors
    /// A sentence when a sequence was not begun here, when the layers of `drafter` are not
    /// in this cache, when its block is longer than a step, or when the device refuses a
    /// kernel.
    pub fn draft(
        &mut self,
        drafter: &dyn Drafter,
        engine: &ComputeEngine,
        blocks: &mut [(&mut Sequence, u32)],
    ) -> Result<DraftPass, String> {
        let layers = drafter.layers();
        let groups: Vec<usize> = match self.cache.layout.layers.get(layers.clone()) {
            Some(of) => of.iter().map(|&(group, _)| group).collect(),
            None => {
                return Err(format!(
                    "the draft head has the layers {layers:?} and the cache {}",
                    self.cache.layout.layers.len()
                ))
            }
        };
        if blocks.iter().any(|(s, _)| !self.book.owns(s)) {
            return Err("a sequence was not begun in this cache".to_string());
        }
        let rows = drafter.block();
        let included: Vec<usize> = (0..blocks.len())
            .filter(|&i| blocks[i].0.room() >= rows)
            .collect();
        let mut last = vec![None; blocks.len()];
        for &i in &included {
            last[i] = Some(blocks[i].1);
        }
        if included.is_empty() {
            return Ok(DraftPass {
                tensors: Vec::new(),
                last,
            });
        }
        let tensors = included
            .iter()
            .try_for_each(|&i| self.book.extend(blocks[i].0, rows))
            .and_then(|()| self.draft_extended(drafter, engine, (blocks, &included), &groups));
        // The tokens of a block are proposals, so nothing of it stays, also after an error.
        for &i in &included {
            self.book.discard_uncommitted(blocks[i].0);
        }
        Ok(DraftPass {
            tensors: tensors?,
            last,
        })
    }

    /// The pass of [`draft`](Self::draft) for the blocks `included`, whose sequences have
    /// their pages, in the layers of `groups`.
    fn draft_extended(
        &self,
        drafter: &dyn Drafter,
        engine: &ComputeEngine,
        (blocks, included): (&[(&mut Sequence, u32)], &[usize]),
        groups: &[usize],
    ) -> Result<Vec<UnifiedTensor>, String> {
        let rows = drafter.block();
        let parts: Vec<(&Sequence, usize)> =
            included.iter().map(|&i| (&*blocks[i].0, rows)).collect();
        let last: Vec<u32> = included.iter().map(|&i| blocks[i].1).collect();
        let positions: Vec<u32> = parts
            .iter()
            .flat_map(|(s, _)| (s.len()..s.len() + rows).map(|p| p as u32))
            .collect();
        let step = Step {
            cache: &self.cache,
            groups: &self.rows(&parts, true, |group| groups.contains(&group))?,
            states: None,
            positions: &positions,
        };
        no_grad(|| drafter.draft_step(engine, &last, step))
    }
}
