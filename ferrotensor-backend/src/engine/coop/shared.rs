//! Prepared rows that several products of one input share.
//!
//! The kernels that multiply 4-bit codes read their input as a pass of its own leaves
//! it (see `codes.rs`). The projections of a layer read the same input: queries, keys
//! and values one, gate and up another. While a [`SharedInput`] of that input lives,
//! the first product prepares it and the others read what it left.
//!
//! A tensor starts at the start of its buffer, there are no tensors of a part of one, so
//! the buffer and the [`Form`] say which values were prepared. The pass counts no
//! overflows and has none: it divides large finite values. A decoding tile counts them in every
//! product, shared or not.

use super::codes::Rows;
use super::{Coop, CoopTile};
use crate::{ComputeEngine, UnifiedTensor};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Everything besides the input that the pass that prepares rows depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Form {
    dims: (u32, u32),
    /// The rows and the K step of the tile, which set the order of the values.
    tile: (u32, u32),
    group: u32,
    rows: Rows,
}

impl Form {
    pub(super) fn new(dims: (u32, u32), tile: CoopTile, group: u32, rows: Rows) -> Self {
        Self {
            dims,
            tile: (tile.bm, tile.bk),
            group,
            rows,
        }
    }
}

/// The rounded rows, and the factors and sums of their groups.
type PreparedRows = (UnifiedTensor, UnifiedTensor);

/// An input whose prepared rows are kept, in every form a product has asked for.
struct Input {
    id: u64,
    /// Holds the buffer, so that no other tensor gets it from the pool meanwhile.
    a: UnifiedTensor,
    prepared: Vec<(Form, PreparedRows)>,
}

/// The inputs that are shared now.
#[derive(Default)]
pub(super) struct Inputs {
    next: u64,
    open: Vec<Input>,
}

/// While this lives, products of its input prepare it once; see
/// [`ComputeEngine::share_input`].
pub struct SharedInput<'a> {
    inputs: &'a Mutex<Inputs>,
    id: u64,
}

impl std::fmt::Debug for SharedInput<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedInput").finish_non_exhaustive()
    }
}

impl Drop for SharedInput<'_> {
    fn drop(&mut self) {
        lock(self.inputs).open.retain(|input| input.id != self.id);
    }
}

fn lock(inputs: &Mutex<Inputs>) -> MutexGuard<'_, Inputs> {
    inputs.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Coop {
    /// The rows of `a` in `form`: those kept for a shared input, else what `prepare`
    /// records.
    pub(super) fn prepared_rows(
        &self,
        a: &UnifiedTensor,
        form: Form,
        prepare: impl FnOnce() -> PreparedRows,
    ) -> PreparedRows {
        let mut inputs = lock(&self.shared);
        let of_a = |input: &&mut Input| input.a.buffer() == a.buffer();
        let Some(input) = inputs.open.iter_mut().find(of_a) else {
            drop(inputs);
            return prepare();
        };
        if let Some((_, kept)) = input.prepared.iter().find(|(f, _)| *f == form) {
            return kept.clone();
        }
        let made = prepare();
        input.prepared.push((form, made.clone()));
        made
    }
}

impl ComputeEngine {
    /// Lets the products that read `a` until the result is dropped share the pass that
    /// prepares it for a 4-bit weight on cooperative matrices. They give the same bits
    /// as without. `None` on a device without such matrices.
    ///
    /// Nothing may write to the buffer of `a` meanwhile.
    pub fn share_input(&self, a: &UnifiedTensor) -> Option<SharedInput<'_>> {
        let coop = self.coop.as_ref()?;
        let mut inputs = lock(&coop.shared);
        let id = inputs.next;
        inputs.next += 1;
        inputs.open.push(Input {
            id,
            a: a.clone(),
            prepared: Vec::new(),
        });
        Some(SharedInput {
            inputs: &coop.shared,
            id,
        })
    }
}
