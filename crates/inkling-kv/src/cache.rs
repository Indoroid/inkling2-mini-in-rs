use crate::{CacheType, Row};

pub const WINDOW: usize = 1024;
pub const GLOBAL_SLOTS: usize = 8;
pub const SWA_SLOTS: usize = 40;
pub const PAGE_ROWS: usize = 64;

/// A single visit's chronological KV history, backed by a paged ring or a
/// growing page list. Pages are allocated on first use and rows are packed K,V.
pub struct SlotCache {
    k: CacheType,
    v: CacheType,
    sliding: bool,
    next: usize,
    pages: Vec<Box<[u8]>>,
}

impl SlotCache {
    pub fn new(k: CacheType, v: CacheType, sliding: bool) -> Self {
        Self {
            k,
            v,
            sliding,
            next: 0,
            pages: Vec::new(),
        }
    }

    pub fn is_sliding(&self) -> bool {
        self.sliding
    }

    pub fn key_type(&self) -> CacheType {
        self.k
    }

    pub fn value_type(&self) -> CacheType {
        self.v
    }

    pub fn len(&self) -> usize {
        if self.sliding {
            self.next.min(WINDOW)
        } else {
            self.next
        }
    }

    pub fn is_empty(&self) -> bool {
        self.next == 0
    }

    pub fn first_position(&self) -> usize {
        self.next - self.len()
    }

    pub fn next_position(&self) -> usize {
        self.next
    }

    pub fn clear(&mut self) {
        self.next = 0;
        self.pages = Vec::new();
    }

    pub fn payload_bytes(&self) -> usize {
        self.len() * self.row_bytes()
    }

    /// Allocated row storage including page tails, plus page-list capacity.
    pub fn allocated_bytes(&self) -> usize {
        self.pages.len() * PAGE_ROWS * self.row_bytes()
            + self.pages.capacity() * size_of::<Box<[u8]>>()
    }

    pub fn push(&mut self, k: &Row, v: &Row) {
        let (k_type, v_type) = (self.k, self.v);
        let (key, value) = self.append_row().split_at_mut(k_type.row_bytes());
        k_type.store_cpu_fast(k, key);
        v_type.store_cpu_fast(v, value);
    }

    pub fn push_packed(&mut self, bytes: &[u8]) {
        self.append_row().copy_from_slice(bytes);
    }

    fn append_row(&mut self) -> &mut [u8] {
        let (page, offset) = self.address(self.next);
        let width = self.row_bytes();
        while page >= self.pages.len() {
            self.pages
                .push(vec![0; PAGE_ROWS * width].into_boxed_slice());
        }
        self.next += 1;
        &mut self.pages[page][offset..][..width]
    }

    /// Consecutive packed spans with their logical starting positions.
    pub fn spans(&self, range: std::ops::Range<usize>) -> impl Iterator<Item = (usize, &[u8])> {
        let mut pos = self.first_position().max(range.start);
        let end = range.end.min(self.next);
        std::iter::from_fn(move || {
            if pos >= end {
                return None;
            }
            let (page, offset) = self.address(pos);
            let width = self.row_bytes();
            let count = (end - pos).min(PAGE_ROWS - offset / width);
            let start = pos;
            pos += count;
            Some((start, &self.pages[page][offset..][..count * width]))
        })
    }

    /// Replaces the contents with `rows` (packed K,V rows as `rows()` yields them) for positions
    /// `first..first + rows.len() / row_bytes()`.
    pub fn restore(&mut self, first: usize, rows: &[u8]) {
        let width = self.row_bytes();
        assert!(rows.len().is_multiple_of(width));
        self.clear();
        self.next = first;
        for row in rows.chunks_exact(width) {
            self.push_packed(row);
        }
        assert_eq!(
            self.len(),
            rows.len() / width,
            "restored rows must cover the live window"
        );
    }

    /// Forgets global positions from `len` on. Use `restore` to replace a sliding window.
    pub fn truncate(&mut self, len: usize) {
        assert!(
            !self.sliding,
            "sliding windows must be restored before rewinding"
        );
        assert!(len <= self.next);
        self.next = len;
        self.pages.truncate(len.div_ceil(PAGE_ROWS));
    }

    pub fn get(&self, position: usize) -> Option<(&[u8], &[u8])> {
        (self.first_position()..self.next)
            .contains(&position)
            .then(|| self.row(position))
    }

    /// Live rows, oldest first, with no allocation.
    pub fn rows(&self) -> impl DoubleEndedIterator<Item = (&[u8], &[u8])> + ExactSizeIterator {
        (self.first_position()..self.next).map(|position| self.row(position))
    }

    fn row(&self, position: usize) -> (&[u8], &[u8]) {
        let (page, offset) = self.address(position);
        self.pages[page][offset..][..self.row_bytes()].split_at(self.k.row_bytes())
    }

    pub fn row_bytes(&self) -> usize {
        self.k.row_bytes() + self.v.row_bytes()
    }

    fn address(&self, position: usize) -> (usize, usize) {
        let i = if self.sliding {
            position % WINDOW
        } else {
            position
        };
        (i / PAGE_ROWS, (i % PAGE_ROWS) * self.row_bytes())
    }
}

/// Exact packed payload for 40 sliding and 8 global slots. Returns None on
/// arithmetic overflow.
pub fn payload_bytes(context: usize, k: CacheType, v: CacheType) -> Option<usize> {
    total_bytes(context, context.min(WINDOW), k, v)
}

/// Packed page allocations, including unused rows in the last page of each
/// slot. Page-list metadata and the client's attention scratch are separate.
pub fn page_bytes(context: usize, k: CacheType, v: CacheType) -> Option<usize> {
    let round = |size: usize| size.div_ceil(PAGE_ROWS).checked_mul(PAGE_ROWS);
    total_bytes(round(context)?, round(context.min(WINDOW))?, k, v)
}

fn total_bytes(global: usize, sliding: usize, k: CacheType, v: CacheType) -> Option<usize> {
    global
        .checked_mul(GLOBAL_SLOTS)?
        .checked_add(sliding * SWA_SLOTS)?
        .checked_mul(k.row_bytes() + v.row_bytes())
}

/// Largest context whose packed payload fits the KV budget. Page tails,
/// metadata and scratch can be charged separately by an allocator or caller.
pub fn max_context(budget_bytes: usize, k: CacheType, v: CacheType) -> usize {
    let rows = budget_bytes / (k.row_bytes() + v.row_bytes());
    let at_window = (SWA_SLOTS + GLOBAL_SLOTS) * WINDOW;
    if rows < at_window {
        rows / (SWA_SLOTS + GLOBAL_SLOTS)
    } else {
        WINDOW + (rows - at_window) / GLOBAL_SLOTS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapped_window_cannot_relabel_overwritten_rows() {
        let mut cache = SlotCache::new(CacheType::Int4, CacheType::Int4, true);
        let row = vec![0; cache.row_bytes()];
        for _ in 0..=WINDOW {
            cache.push_packed(&row);
        }
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cache.truncate(WINDOW)))
                .is_err()
        );
        assert_eq!(cache.first_position(), 1);
        assert!(cache.get(0).is_none());
    }
}
