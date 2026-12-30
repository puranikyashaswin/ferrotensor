//! The host side of the batched routed experts: which rows of a chunk each
//! expert of a layer serves, laid out for the rows kernels of
//! moe_experts.wgsl.
//!
//! During prompt reading the experts of a layer come into slots wave by wave
//! and every row of the chunk picked up to `top_k` of them. A [`RowBatch`]
//! turns the picks and weights of the rows and the slot map of each wave into
//! the table the kernels read: for every wave, the entries `(row, pick)` that
//! its experts serve, grouped by slot and cut into tiles of at most 4
//! entries; and for every row, its entries in the order of the waves. The
//! batch is plain host data. `ComputeEngine::moe_experts_rows` and
//! `ComputeEngine::moe_combine_rows` run it.

use super::to_u32;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

/// Rows of a chunk that one workgroup reads an expert's weights for, fixed by
/// the shader (`MO_R`).
pub(super) const ROW_TILE: usize = 4;

/// One pick of one row, served by the expert in `slot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowEntry {
    /// Row of the chunk.
    pub row: u32,
    /// Which of the row's picks this is, in the order of its picks.
    pub pick: u32,
    /// The slot that holds the picked expert while the wave runs.
    pub slot: u32,
}

/// The experts of one layer for a chunk of rows, as the rows kernels read
/// them. Built once per chunk and layer; see the module documentation.
///
/// Entries are numbered in table order: by wave, then by slot, then by row,
/// then by pick. The activations, the products and the weights of the kernels
/// are indexed by that number.
#[derive(Debug, Clone)]
pub struct RowBatch {
    id: u64,
    rows: usize,
    entries: usize,
    /// Tiles of each wave, as a range of tile numbers.
    waves: Vec<Range<usize>>,
    tiles: usize,
    max_slot: u32,
    /// Word of `table` where each section starts.
    entry_row_at: usize,
    row_off_at: usize,
    /// Tiles (slot, first entry, entries), entry rows, row offsets and row
    /// entries, back to back; see moe_experts.wgsl.
    table: Vec<u32>,
    /// The router weight of each entry.
    weights: Vec<f32>,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

impl RowBatch {
    /// The batch of `weights.len()` rows (`weights[row][pick]` is the router
    /// weight of a pick), where `waves[w]` lists the entries wave `w` runs.
    /// Every pick of every row must be in exactly one wave.
    ///
    /// # Errors
    ///
    /// Returns an error for a tile the kernels are not built for (they take 4
    /// rows), for no rows or no picks, for an entry that names a row or pick
    /// that does not exist, for a pick in two waves or in none, and for a batch
    /// too large for 32-bit indexes.
    pub fn from_entries(
        tile: usize,
        weights: &[Vec<f32>],
        waves: &[Vec<RowEntry>],
    ) -> Result<Self, String> {
        if tile != ROW_TILE {
            return Err(format!(
                "a tile of {tile} rows, the kernels take {ROW_TILE}"
            ));
        }
        let rows = weights.len();
        let total: usize = weights.iter().map(Vec::len).sum();
        if rows == 0 || total == 0 {
            return Err("a batch needs rows with picks".to_string());
        }
        let mut seen: Vec<Vec<bool>> = weights.iter().map(|w| vec![false; w.len()]).collect();
        let mut entry_row = Vec::with_capacity(total);
        let mut entry_weight = Vec::with_capacity(total);
        let mut tiles: Vec<[u32; 3]> = Vec::new();
        let mut wave_tiles = Vec::with_capacity(waves.len());
        // (wave, pick, entry) of every row.
        let mut per_row: Vec<Vec<(usize, u32, u32)>> = vec![Vec::new(); rows];
        let mut max_slot = 0;
        let mut count = 0usize;
        for (w, wave) in waves.iter().enumerate() {
            let mut sorted = wave.clone();
            sorted.sort_unstable_by_key(|e| (e.slot, e.row, e.pick));
            let first_tile = tiles.len();
            let mut at = 0;
            while at < sorted.len() {
                let slot = sorted[at].slot;
                let mut end = at;
                while end < sorted.len() && sorted[end].slot == slot {
                    end += 1;
                }
                for (k, chunk) in sorted[at..end].chunks(tile).enumerate() {
                    let first = count + at + k * tile;
                    tiles.push([slot, to_u32(first)?, to_u32(chunk.len())?]);
                }
                at = end;
            }
            // The entry numbers follow the sorted order, wave after wave.
            for e in &sorted {
                let (row, pick) = (e.row as usize, e.pick as usize);
                let Some(flag) = seen.get_mut(row).and_then(|r| r.get_mut(pick)) else {
                    return Err(format!(
                        "pick {pick} of row {row}: the batch has {rows} rows with {:?} picks",
                        weights.iter().map(Vec::len).collect::<Vec<_>>()
                    ));
                };
                if *flag {
                    return Err(format!("pick {pick} of row {row} is in two entries"));
                }
                *flag = true;
                per_row[row].push((w, e.pick, to_u32(entry_row.len())?));
                entry_row.push(e.row);
                entry_weight.push(weights[row][pick]);
                max_slot = max_slot.max(e.slot);
            }
            count += sorted.len();
            wave_tiles.push(first_tile..tiles.len());
        }
        if count != total {
            return Err(format!(
                "{} of {total} picks are in no wave",
                total - count.min(total)
            ));
        }
        let entries = total;
        let entry_row_at = 3 * tiles.len();
        let row_off_at = entry_row_at + entries;
        let row_entries_at = row_off_at + rows + 1;
        let mut table = Vec::with_capacity(row_entries_at + entries);
        table.extend(tiles.iter().flatten());
        table.extend_from_slice(&entry_row);
        let mut offset = row_entries_at;
        for list in &per_row {
            table.push(to_u32(offset)?);
            offset += list.len();
        }
        table.push(to_u32(offset)?);
        for list in &mut per_row {
            // The picks of a row in the order of its waves, and inside a wave
            // in the order of the picks, as the one-row calls add them.
            list.sort_unstable_by_key(|&(w, pick, _)| (w, pick));
            table.extend(list.iter().map(|&(_, _, e)| e));
        }
        Ok(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            rows,
            entries,
            tiles: tiles.len(),
            waves: wave_tiles,
            max_slot,
            entry_row_at,
            row_off_at,
            table,
            weights: entry_weight,
        })
    }

    /// Words of the table of a batch of at most `rows` rows and `entries`
    /// entries, whatever their waves: the room [`RowBuffers`](super::RowBuffers)
    /// needs to take any such batch. Returns `None` on `usize` overflow.
    pub(super) fn max_table_words(rows: usize, entries: usize) -> Option<usize> {
        entries.checked_mul(5)?.checked_add(rows)?.checked_add(1)
    }

    /// A number that is different for every batch built in this process.
    pub(super) fn id(&self) -> u64 {
        self.id
    }

    /// Rows of the chunk.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Entries: the picks of all rows.
    pub fn entries(&self) -> usize {
        self.entries
    }

    /// Tiles of all waves.
    pub fn tiles(&self) -> usize {
        self.tiles
    }

    /// Waves.
    pub fn waves(&self) -> usize {
        self.waves.len()
    }

    /// The tiles of wave `wave`, as a range of tile numbers.
    pub(super) fn wave_tiles(&self, wave: usize) -> Range<usize> {
        self.waves.get(wave).cloned().unwrap_or(0..0)
    }

    /// The largest slot any entry names.
    pub(super) fn max_slot(&self) -> u32 {
        self.max_slot
    }

    /// The slot, first entry and entry count of tile `tile`.
    pub(super) fn tile_info(&self, tile: usize) -> Option<(u32, u32, u32)> {
        let t = self.table.get(3 * tile..3 * tile + 3)?;
        (tile < self.tiles).then(|| (t[0], t[1], t[2]))
    }

    /// The row of entry `entry`.
    pub fn entry_row(&self, entry: usize) -> Option<u32> {
        (entry < self.entries).then(|| self.table[self.entry_row_at + entry])
    }

    /// The entry numbers of `row` in the order the combine adds them.
    pub fn row_entries(&self, row: usize) -> &[u32] {
        if row >= self.rows {
            return &[];
        }
        let at = |r: usize| self.table[self.row_off_at + r] as usize;
        &self.table[at(row)..at(row + 1)]
    }

    /// The router weight of each entry, in entry order.
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// The table the kernels read, as words.
    pub(super) fn table(&self) -> &[u32] {
        &self.table
    }

    /// The word of the table where the entry rows start.
    pub(super) fn entry_row_at(&self) -> usize {
        self.entry_row_at
    }

    /// The word of the table where the row offsets start.
    pub(super) fn row_off_at(&self) -> usize {
        self.row_off_at
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{RowBatch, RowEntry};

    fn entry(row: u32, pick: u32, slot: u32) -> RowEntry {
        RowEntry { row, pick, slot }
    }

    #[test]
    fn entries_are_grouped_by_slot_and_cut_into_tiles() {
        // Three rows of two picks. Wave 0 runs slot 5 for rows 0, 1, 2 (their
        // first picks) and slot 3 for row 1 (its second pick); wave 1 runs
        // slot 3 for rows 0 and 2.
        let weights = vec![vec![0.5, 0.25], vec![0.75, 0.125], vec![0.5, 0.5]];
        let waves = vec![
            vec![
                entry(2, 0, 5),
                entry(1, 1, 3),
                entry(0, 0, 5),
                entry(1, 0, 5),
            ],
            vec![entry(2, 1, 3), entry(0, 1, 3)],
        ];
        let b = RowBatch::from_entries(4, &weights, &waves).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((b.rows(), b.entries(), b.waves(), b.tiles()), (3, 6, 2, 3));
        // Wave 0: slot 3 (one entry) then slot 5 (three); wave 1: slot 3.
        assert_eq!(b.wave_tiles(0), 0..2);
        assert_eq!(b.wave_tiles(1), 2..3);
        assert_eq!(b.tile_info(0), Some((3, 0, 1)));
        assert_eq!(b.tile_info(1), Some((5, 1, 3)));
        assert_eq!(b.tile_info(2), Some((3, 4, 2)));
        assert_eq!(b.tile_info(3), None);
        let rows: Vec<u32> = (0..6).map(|e| b.entry_row(e).unwrap_or(99)).collect();
        assert_eq!(rows, vec![1, 0, 1, 2, 0, 2]);
        assert_eq!(
            b.weights(),
            &[0.125, 0.5, 0.75, 0.5, 0.25, 0.5],
            "the weight of each entry"
        );
        // Row 0: pick 0 is entry 1 (wave 0), pick 1 is entry 4 (wave 1). Row 1:
        // pick 1 is entry 0 and pick 0 entry 2, both in wave 0, so pick order.
        assert_eq!(b.row_entries(0), &[1, 4]);
        assert_eq!(b.row_entries(1), &[2, 0]);
        assert_eq!(b.row_entries(2), &[3, 5]);
        assert_eq!(b.max_slot(), 5);
    }

    #[test]
    fn a_slot_with_more_rows_than_a_tile_takes_several_tiles() {
        let weights = vec![vec![1.0]; 10];
        let wave: Vec<RowEntry> = (0..10).map(|r| entry(r, 0, 2)).collect();
        let b = RowBatch::from_entries(4, &weights, &[wave]).unwrap_or_else(|e| panic!("{e}"));
        let tiles: Vec<_> = (0..b.tiles()).filter_map(|t| b.tile_info(t)).collect();
        assert_eq!(tiles, vec![(2, 0, 4), (2, 4, 4), (2, 8, 2)]);
    }

    #[test]
    fn a_batch_refuses_what_the_kernels_cannot_read() {
        let w = vec![vec![1.0, 1.0]];
        let both = vec![vec![entry(0, 0, 0), entry(0, 1, 1)]];
        assert!(RowBatch::from_entries(4, &w, &both).is_ok());
        // A tile that no kernel is built for, no rows, no picks.
        assert!(RowBatch::from_entries(8, &w, &both).is_err());
        assert!(RowBatch::from_entries(4, &[], &both).is_err());
        assert!(RowBatch::from_entries(4, &[vec![]], &[vec![]]).is_err());
        // A pick in no wave, in two entries, or one that does not exist.
        assert!(RowBatch::from_entries(4, &w, &[vec![entry(0, 0, 0)]]).is_err());
        let twice = vec![vec![entry(0, 0, 0), entry(0, 0, 1)]];
        assert!(RowBatch::from_entries(4, &w, &twice).is_err());
        let past = vec![vec![entry(0, 0, 0), entry(0, 2, 1)]];
        assert!(RowBatch::from_entries(4, &w, &past).is_err());
        let row = vec![vec![entry(1, 0, 0), entry(0, 1, 1)]];
        assert!(RowBatch::from_entries(4, &w, &row).is_err());
    }

    #[test]
    fn every_batch_has_its_own_number_and_the_table_bound_holds() {
        let w = vec![vec![1.0; 3]; 4];
        let waves = vec![(0..4)
            .flat_map(|r| (0..3).map(move |j| entry(r, j, (r + j) % 5)))
            .collect::<Vec<_>>()];
        let a = RowBatch::from_entries(4, &w, &waves).unwrap_or_else(|e| panic!("{e}"));
        let b = RowBatch::from_entries(4, &w, &waves).unwrap_or_else(|e| panic!("{e}"));
        assert_ne!(a.id(), b.id());
        assert!(a.table().len() <= RowBatch::max_table_words(4, 12).unwrap_or(0));
    }

    #[test]
    fn max_table_words_checks_overflow() {
        assert_eq!(RowBatch::max_table_words(4, 12), Some(65));
        assert_eq!(RowBatch::max_table_words(0, (usize::MAX / 5) + 1), None);
        assert_eq!(RowBatch::max_table_words(usize::MAX, 1), None);
    }
}
