use crate::weights::{HEAD_DIM, HEADS, KV_HEADS, WINDOW};
use inkling_kv::{
    Bounds, BoundsBuilder, CacheType, KeyQuery, PAGE_ROWS, QUERIES_PER_HEAD, QueryGroup,
};

const RECENT_ROWS: usize = 2048;

pub(super) fn recent_group(end: usize) -> usize {
    end.saturating_sub(RECENT_ROWS.max(WINDOW)) / PAGE_ROWS
}

#[derive(Clone, Debug)]
pub struct SparseConfig {
    /// Optional old-group read bytes per global visit.
    pub bytes_per_visit: usize,
    /// Shared aligned buffer cache for recently read groups.
    pub reuse_bytes: usize,
    /// Read all old groups for exact top-group recall, in addition to sparse attention.
    pub audit_recall: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SparseStats {
    pub selected_groups: u64,
    pub full_groups: u64,
    pub reuse_hits: u64,
    pub missed_groups: u64,
    pub recall_hits: u64,
    pub recall_total: u64,
}

pub(super) struct Sparse {
    ty: CacheType,
    pub config: SparseConfig,
    groups: Vec<Box<Bounds>>,
    builder: BoundsBuilder,
    pub stats: SparseStats,
}

impl Sparse {
    pub fn new(ty: CacheType, config: SparseConfig) -> Self {
        Self {
            ty,
            config,
            groups: Vec::new(),
            builder: BoundsBuilder::default(),
            stats: SparseStats::default(),
        }
    }

    pub fn append(&mut self, key: &[u8]) {
        if let Some(bounds) = self.builder.push(self.ty, key) {
            self.groups.push(bounds);
        }
    }

    pub fn rewind(&mut self, rows: usize) {
        self.groups.truncate(rows / PAGE_ROWS);
        self.builder = BoundsBuilder::default();
    }

    #[cfg(test)]
    pub(super) fn groups(&self) -> &[Box<Bounds>] {
        &self.groups
    }

    pub fn select(
        &mut self,
        end: usize,
        q: &[f32; HEADS * HEAD_DIM],
        bytes_per_group: usize,
    ) -> Vec<usize> {
        let groups = end.div_ceil(PAGE_ROWS);
        let recent = recent_group(end);
        let mut selected = vec![false; groups];
        selected[0] = true;
        selected[recent..].fill(true);
        let old = 1..recent.max(1);
        let count = old.len().min(self.config.bytes_per_visit / bytes_per_group);
        if count == old.len() {
            selected[old].fill(true);
        } else if count > 0 {
            debug_assert!(old.end <= self.groups.len());
            let queries: [QueryGroup; KV_HEADS] =
                std::array::from_fn(|h| query(self.ty, h, q).effective_query());
            let scores: Vec<_> = self.groups[old.clone()]
                .iter()
                .map(|bounds| {
                    let mut score = [0.; HEADS];
                    for (h, (target, q)) in score
                        .as_chunks_mut::<QUERIES_PER_HEAD>()
                        .0
                        .iter_mut()
                        .zip(&queries)
                        .enumerate()
                    {
                        *target = bounds.score(h, q);
                    }
                    score
                })
                .collect();
            let ranks = ranks(&scores, count);
            let mut budget = count;
            'rank: for rank in 0..count {
                for h in 0..HEADS {
                    let group = old.start + ranks[(end + h) % HEADS][rank];
                    if !selected[group] {
                        selected[group] = true;
                        budget -= 1;
                        if budget == 0 {
                            break 'rank;
                        }
                    }
                }
            }
        }
        let selected: Vec<_> = selected
            .iter()
            .enumerate()
            .filter_map(|(i, yes)| yes.then_some(i))
            .collect();
        self.stats.selected_groups += selected.len() as u64;
        self.stats.full_groups += groups as u64;
        selected
    }

    pub fn recall(&mut self, exact: &[[f32; HEADS]], selected: &[usize], top: usize) {
        let top = top.min(exact.len());
        let ranked = ranks(exact, top);
        for head in ranked {
            self.stats.recall_total += head.len() as u64;
            self.stats.recall_hits += head
                .into_iter()
                .filter(|i| selected.binary_search(i).is_ok())
                .count() as u64;
        }
    }
}

fn ranks(scores: &[[f32; HEADS]], count: usize) -> [Vec<usize>; HEADS] {
    std::array::from_fn(|head| {
        let compare = |a: &usize, b: &usize| {
            scores[*b][head]
                .total_cmp(&scores[*a][head])
                .then_with(|| a.cmp(b))
        };
        let mut order: Vec<_> = (0..scores.len()).collect();
        if count < order.len() {
            order.select_nth_unstable_by(count, compare);
            order.truncate(count);
        }
        order.sort_unstable_by(compare);
        order
    })
}

pub(super) fn query(ty: CacheType, head: usize, q: &[f32; HEADS * HEAD_DIM]) -> KeyQuery<'_> {
    let group = &q.as_chunks::<HEAD_DIM>().0[head * QUERIES_PER_HEAD..][..QUERIES_PER_HEAD];
    KeyQuery::new(ty, head, group.try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkling_kv::ROW_DIM;

    #[test]
    fn selects_needle_group_within_budget_and_keeps_sink_and_recent() {
        let ty = CacheType::Q8_0;
        let n = 65 * PAGE_ROWS + 1;
        let needle = 9;
        let mut sparse = Sparse::new(
            ty,
            SparseConfig {
                bytes_per_visit: 4096,
                reuse_bytes: 0,
                audit_recall: true,
            },
        );
        let mut positive = vec![0; ty.row_bytes()];
        let mut zero = positive.clone();
        ty.store_cpu(&[1.; ROW_DIM], &mut positive);
        ty.store_cpu(&[0.; ROW_DIM], &mut zero);
        for pos in 0..n {
            sparse.append(if pos / PAGE_ROWS == needle {
                &positive
            } else {
                &zero
            });
        }
        let selected = sparse.select(n, &[1.; HEADS * HEAD_DIM], 4096);
        assert_eq!(selected[..2], [0, needle]);
        assert_eq!(selected[2..], (33..66).collect::<Vec<_>>());
        let mut exact = vec![[0.; HEADS]; n.div_ceil(PAGE_ROWS)];
        exact[needle].fill(1.);
        sparse.recall(&exact, &selected, 1);
        assert_eq!(sparse.stats.recall_hits, HEADS as u64);
        assert_eq!(sparse.stats.recall_total, HEADS as u64);
        sparse.config.bytes_per_visit = 0;
        assert!(
            !sparse
                .select(n, &[1.; HEADS * HEAD_DIM], 4096)
                .contains(&needle)
        );
    }
}
