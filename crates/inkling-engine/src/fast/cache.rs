use super::{
    moe::Scratch,
    sparse::{self, Sparse, SparseConfig, SparseStats},
    stream::{Extents, Stream},
};
use crate::pool::Pool;
use crate::weights::{HEAD_DIM, HEADS, KV_HEADS, REL, TAPS, WINDOW};
use anyhow::{Result, ensure};
use inkling_kernels::fast as simd;
use inkling_kv::{KeyQuery, QUERIES_PER_HEAD, QueryGroup, SlotCache, Update, ValueHead};
use std::{
    io::{self, Read, Write},
    ops::Range,
    sync::Mutex,
};

pub(super) struct Slot {
    kv: SlotCache,
    pub disk: Option<Extents>,
    sparse: Option<Sparse>,
    pub k: Conv<{ crate::weights::KV_DIM }>,
    pub v: Conv<{ crate::weights::KV_DIM }>,
    pub attention: Conv<{ crate::weights::HIDDEN }>,
    pub ffn: Conv<{ crate::weights::HIDDEN }>,
    staged: Option<usize>,
    staged_rows: Vec<u8>,
}

impl Slot {
    pub fn new(kv: SlotCache, disk: Option<Extents>) -> Self {
        Self {
            kv,
            disk,
            sparse: None,
            k: Conv::new(),
            v: Conv::new(),
            attention: Conv::new(),
            ffn: Conv::new(),
            staged: None,
            staged_rows: Vec::new(),
        }
    }

    pub fn enable_sparse(&mut self, cfg: SparseConfig) {
        self.sparse = Some(Sparse::new(self.kv.key_type(), cfg));
    }

    pub fn sparse_stats(&self) -> Option<SparseStats> {
        self.sparse.as_ref().map(|s| s.stats)
    }

    /// Writes the KV rows (global slots only when `global_rows`) and the convolution histories.
    pub fn save(
        &self,
        w: &mut dyn Write,
        global_rows: bool,
        stream: &mut Option<Stream>,
    ) -> io::Result<()> {
        let rows = global_rows || self.kv.is_sliding();
        for n in [
            self.next_position(),
            self.kv.first_position(),
            rows as usize,
        ] {
            w.write_all(&(n as u64).to_le_bytes())?;
        }
        if rows {
            self.write_rows(0..self.next_position(), w, stream)?;
        }
        self.k.save(w)?;
        self.v.save(w)?;
        self.attention.save(w)?;
        self.ffn.save(w)
    }

    /// Writes a `save` record header and KV rows for the first `len` positions of a global slot.
    pub fn save_rows(
        &self,
        len: usize,
        w: &mut dyn Write,
        stream: &mut Option<Stream>,
    ) -> io::Result<()> {
        assert!(!self.is_sliding() && len <= self.next_position());
        for n in [len, 0, 1] {
            w.write_all(&(n as u64).to_le_bytes())?;
        }
        self.write_rows(0..len, w, stream)
    }

    pub fn write_rows(
        &self,
        range: Range<usize>,
        w: &mut dyn Write,
        stream: &mut Option<Stream>,
    ) -> io::Result<()> {
        let mut result = Ok(());
        self.spans(range, stream, |_, page| {
            if result.is_ok() {
                result = w.write_all(page);
            }
        })?;
        result
    }

    pub fn predict(&self, stream: &mut Option<Stream>) -> io::Result<()> {
        if let Some(disk) = &self.disk {
            disk.predict(stream.as_mut().unwrap())?;
        }
        Ok(())
    }

    fn spans(
        &self,
        mut range: Range<usize>,
        stream: &mut Option<Stream>,
        mut apply: impl FnMut(usize, &[u8]),
    ) -> io::Result<()> {
        let end = range.end;
        if let Some(base) = self.staged {
            if self.is_sliding() {
                range.start = range.start.max(self.next_position().saturating_sub(WINDOW));
            }
            range.end = end.min(base);
        }
        let start = range.start;
        if start < range.end {
            if let Some(disk) = &self.disk {
                disk.visit(&self.kv, range, stream.as_mut().unwrap(), &mut apply)?;
            } else {
                for (start, page) in self.kv.spans(range) {
                    apply(start, page);
                }
            }
        }
        if let Some(base) = self.staged
            && end > base.max(start)
        {
            let first = base.max(start);
            let width = self.row_bytes();
            apply(
                first,
                &self.staged_rows[(first - base) * width..(end - base) * width],
            );
        }
        Ok(())
    }

    pub fn is_sliding(&self) -> bool {
        self.kv.is_sliding()
    }

    pub fn row_bytes(&self) -> usize {
        self.kv.row_bytes()
    }

    /// Reads what `save` wrote. Without rows, a global slot keeps its own first `next` rows.
    pub fn load(
        &mut self,
        r: &mut dyn Read,
        position: usize,
        target: usize,
        stream: &mut Option<Stream>,
    ) -> Result<()> {
        self.clear_stage();
        let mut word = || -> Result<usize> {
            let mut b = [0; 8];
            r.read_exact(&mut b)?;
            Ok(usize::try_from(u64::from_le_bytes(b))?)
        };
        let (next, first, rows) = (word()?, word()?, word()?);
        let expected = if self.kv.is_sliding() {
            next.saturating_sub(WINDOW)
        } else {
            0
        };
        ensure!(
            next == position && first == expected && rows <= 1,
            "corrupt slot state"
        );
        if rows == 1 {
            let width = self.kv.row_bytes();
            if self.is_sliding() {
                let mut bytes = vec![0; (next - first) * width];
                r.read_exact(&mut bytes)?;
                self.kv.restore(target - (next - first), &bytes);
            } else {
                ensure!(target == next, "replay needs a hybrid checkpoint");
                self.kv.clear();
                if let Some(disk) = &mut self.disk {
                    disk.clear(stream.as_mut().unwrap());
                }
                if let Some(sparse) = &mut self.sparse {
                    sparse.rewind(0);
                }
                self.read_rows(next, r, stream)?;
            }
        } else {
            ensure!(
                !self.kv.is_sliding() && target <= self.next_position(),
                "slot state needs its rows"
            );
            if let Some(disk) = &mut self.disk {
                disk.truncate(&mut self.kv, target, stream.as_mut().unwrap())?;
            } else {
                self.kv.truncate(target);
            }
            self.rewind_bounds(target, stream)?;
        }
        self.k.load(r)?;
        self.v.load(r)?;
        self.attention.load(r)?;
        self.ffn.load(r)?;
        let shift = (target % (TAPS - 1) + (TAPS - 1) - position % (TAPS - 1)) % (TAPS - 1);
        if shift > 0 {
            self.k.history.rotate_right(shift);
            self.v.history.rotate_right(shift);
            self.attention.history.rotate_right(shift);
            self.ffn.history.rotate_right(shift);
        }
        Ok(())
    }

    fn rewind_bounds(&mut self, end: usize, stream: &mut Option<Stream>) -> io::Result<()> {
        let Some(mut sparse) = self.sparse.take() else {
            return Ok(());
        };
        sparse.rewind(end);
        let start = end / inkling_kv::PAGE_ROWS * inkling_kv::PAGE_ROWS;
        let key_bytes = self.kv.key_type().row_bytes();
        let stride = self.row_bytes();
        let result = self.spans(start..end, stream, |_, page| {
            for row in page.chunks_exact(stride) {
                sparse.append(&row[..key_bytes]);
            }
        });
        self.sparse = Some(sparse);
        result
    }

    pub fn read_rows(
        &mut self,
        rows: usize,
        r: &mut dyn Read,
        stream: &mut Option<Stream>,
    ) -> io::Result<()> {
        let width = self.row_bytes();
        let mut buf = vec![0; inkling_kv::PAGE_ROWS * width];
        let mut remaining = rows;
        while remaining > 0 {
            let n = remaining.min(inkling_kv::PAGE_ROWS);
            let bytes = &mut buf[..n * width];
            r.read_exact(bytes)?;
            for row in bytes.chunks_exact(width) {
                if let Some(disk) = &mut self.disk {
                    disk.append_packed(&mut self.kv, stream.as_mut().unwrap(), row)?;
                } else {
                    self.kv.push_packed(row);
                }
                if let Some(sparse) = &mut self.sparse {
                    sparse.append(&row[..self.kv.key_type().row_bytes()]);
                }
            }
            remaining -= n;
        }
        Ok(())
    }

    pub fn next_position(&self) -> usize {
        if let Some(base) = self.staged {
            return base + self.staged_rows.len() / self.row_bytes();
        }
        self.disk
            .as_ref()
            .map_or(self.kv.next_position(), |disk| disk.end(&self.kv))
    }

    /// Overlay new rows on the committed history. Sliding rows are masked by
    /// the staged position, but no ring cells or extents are overwritten.
    pub fn stage(&mut self, position: usize) {
        debug_assert!(self.staged.is_none());
        debug_assert_eq!(self.next_position(), position);
        self.staged = Some(position);
        self.k.staged = Some(position);
        self.v.staged = Some(position);
        self.attention.staged = Some(position);
        self.ffn.staged = Some(position);
    }

    pub fn finish_stage(&mut self, accepted: usize, stream: &mut Option<Stream>) -> io::Result<()> {
        debug_assert!(self.staged.is_some());
        let width = self.row_bytes();
        let result = self.staged_rows[..accepted * width]
            .chunks_exact(width)
            .try_for_each(|row| {
                if let Some(disk) = &mut self.disk {
                    disk.append_packed(&mut self.kv, stream.as_mut().unwrap(), row)?;
                } else {
                    self.kv.push_packed(row);
                }
                if let Some(sparse) = &mut self.sparse {
                    sparse.append(&row[..self.kv.key_type().row_bytes()]);
                }
                Ok(())
            });
        let committed = if result.is_ok() { accepted } else { 0 };
        self.staged = None;
        self.staged_rows.clear();
        self.k.finish_stage(committed);
        self.v.finish_stage(committed);
        self.attention.finish_stage(committed);
        self.ffn.finish_stage(committed);
        result
    }

    pub fn clear_stage(&mut self) {
        self.staged = None;
        self.staged_rows.clear();
        self.k.finish_stage(0);
        self.v.finish_stage(0);
        self.attention.finish_stage(0);
        self.ffn.finish_stage(0);
    }

    pub fn clear(&mut self, stream: &mut Option<Stream>) {
        self.clear_stage();
        self.k.clear();
        self.v.clear();
        self.attention.clear();
        self.ffn.clear();
        self.kv.clear();
        if let Some(sparse) = &mut self.sparse {
            sparse.rewind(0);
        }
        if let Some(disk) = &mut self.disk {
            disk.clear(stream.as_mut().unwrap());
        }
    }

    pub fn append(
        &mut self,
        position: usize,
        k: &inkling_kv::Row,
        v: &inkling_kv::Row,
        stream: &mut Option<Stream>,
    ) -> io::Result<()> {
        debug_assert_eq!(position, self.next_position());
        if self.staged.is_some() {
            let start = self.staged_rows.len();
            self.staged_rows.resize(start + self.kv.row_bytes(), 0);
            let (kt, vt) = (self.kv.key_type(), self.kv.value_type());
            let (dst_k, dst_v) = self.staged_rows[start..].split_at_mut(kt.row_bytes());
            kt.store_cpu_fast(k, dst_k);
            vt.store_cpu_fast(v, dst_v);
            return Ok(());
        }
        if let Some(disk) = &mut self.disk {
            let [kt, vt] = [self.kv.key_type(), self.kv.value_type()];
            disk.append(&mut self.kv, stream.as_mut().unwrap(), kt, vt, k, v)?;
        } else {
            self.kv.push(k, v);
        }
        if let Some(sparse) = &mut self.sparse {
            let key = self.kv.get(position).map(|(k, _)| k).unwrap_or_else(|| {
                self.disk
                    .as_ref()
                    .unwrap()
                    .last_key(self.kv.key_type().row_bytes())
            });
            sparse.append(key);
        }
        Ok(())
    }

    pub fn attend(
        &mut self,
        start: usize,
        q: &[[f32; HEADS * HEAD_DIM]],
        relative: &[[f32; HEADS * REL]],
        sinks: &[[f32; HEADS]],
        relative_bias: &[f32],
        out: &mut [[f32; HEADS * HEAD_DIM]],
        pool: &Pool<Scratch>,
        stream: &mut Option<Stream>,
        sparse_decode: bool,
    ) -> io::Result<()> {
        let end = start + q.len();
        debug_assert_eq!(end, self.next_position());
        let key_bytes = self.kv.key_type().row_bytes();
        let row_bytes = self.kv.row_bytes();
        let sparse_verify = sparse_decode && self.staged.is_some() && self.sparse.is_some();
        let chosen = if sparse_decode
            && !sparse_verify
            && end > 256
            && let Some(sparse) = &mut self.sparse
        {
            debug_assert_eq!(q.len(), 1);
            let disk = self.disk.as_ref().unwrap();
            Some((
                sparse.select(end, &q[0], disk.group_charge()),
                sparse.config.audit_recall,
            ))
        } else {
            None
        };
        if let Some((chosen, true)) = &chosen {
            let exact = self.exact_group_scores(
                end,
                &q[0],
                &relative[0],
                &sinks[0],
                relative_bias,
                stream,
            )?;
            let top = chosen.len().min(32);
            self.sparse.as_mut().unwrap().recall(&exact, chosen, top);
        }
        let build = |i: usize, head: usize| {
            let q_start = head * QUERIES_PER_HEAD;
            let r = &relative[i][q_start * REL..][..QUERIES_PER_HEAD * REL];
            let q = &q[i][q_start * HEAD_DIM..][..QUERIES_PER_HEAD * HEAD_DIM];
            let q: &QueryGroup = q.as_chunks::<HEAD_DIM>().0.try_into().unwrap();
            Attention {
                keys: KeyQuery::new(self.kv.key_type(), head, q),
                values: ValueHead::new(self.kv.value_type(), head),
                position: start + i,
                relative: r.as_chunks::<REL>().0.try_into().unwrap(),
                sinks: sinks[i][q_start..][..QUERIES_PER_HEAD].try_into().unwrap(),
                maximum: [f32::NEG_INFINITY; QUERIES_PER_HEAD],
                sum: [0.; QUERIES_PER_HEAD],
                out: [[0.; HEAD_DIM]; QUERIES_PER_HEAD],
            }
        };
        if self.is_sliding() || (q.len() == 1 && end <= 256) {
            debug_assert_eq!(q.len(), 1, "use the parallel path for a global tile");
            for (head, output) in out[0]
                .chunks_exact_mut(QUERIES_PER_HEAD * HEAD_DIM)
                .enumerate()
            {
                let mut attn = build(0, head);
                self.spans(0..end, stream, |p, page| {
                    attn.page(p, page, row_bytes, key_bytes, relative_bias);
                })?;
                attn.finish(output);
            }
            return Ok(());
        }

        let mut states: Vec<_> = (0..q.len())
            .flat_map(|i| (0..KV_HEADS).map(move |head| Mutex::new(build(i, head))))
            .collect();
        let apply = |states: &[Mutex<Attention<'_>>], p, page: &[u8]| {
            pool.run(|worker, workers, _| {
                for state in states.iter().skip(worker).step_by(workers) {
                    state
                        .lock()
                        .unwrap()
                        .page(p, page, row_bytes, key_bytes, relative_bias);
                }
            });
        };
        if let Some((chosen, _)) = chosen {
            let (hits, misses) = self.disk.as_ref().unwrap().selected(
                &self.kv,
                &chosen,
                end,
                stream.as_mut().unwrap(),
                |p, page| apply(&states, p, page),
            )?;
            let stats = &mut self.sparse.as_mut().unwrap().stats;
            stats.reuse_hits += hits;
            stats.missed_groups += misses;
        } else if sparse_verify {
            let base = self.staged.unwrap();
            let disk = self.disk.as_ref().unwrap();
            let charge = disk.group_charge();
            for (i, states) in states.as_chunks::<KV_HEADS>().0.iter().enumerate() {
                let end = start + i + 1;
                let apply = |p, page: &[u8]| apply(states, p, page);
                let recent_start = if end > 256 {
                    let sparse = self.sparse.as_mut().unwrap();
                    let chosen = sparse.select(end, &q[i], charge);
                    if sparse.config.audit_recall {
                        let exact = self.exact_group_scores(
                            end,
                            &q[i],
                            &relative[i],
                            &sinks[i],
                            relative_bias,
                            stream,
                        )?;
                        let top = chosen.len().min(32);
                        self.sparse.as_mut().unwrap().recall(&exact, &chosen, top);
                    }
                    let recent = sparse::recent_group(end);
                    let old = &chosen[..chosen.partition_point(|&group| group < recent)];
                    let (hits, misses) =
                        disk.selected(&self.kv, old, base, stream.as_mut().unwrap(), apply)?;
                    let stats = &mut self.sparse.as_mut().unwrap().stats;
                    stats.reuse_hits += hits;
                    stats.missed_groups += misses;
                    recent * inkling_kv::PAGE_ROWS
                } else {
                    0
                };
                // The recent range can include staged rows, which are only visible via spans.
                debug_assert!(recent_start <= base);
                self.spans(recent_start..end, stream, apply)?;
            }
        } else {
            self.spans(0..end, stream, |p, page| apply(&states, p, page))?;
        }
        for (output, state) in out
            .iter_mut()
            .flat_map(|row| row.chunks_exact_mut(QUERIES_PER_HEAD * HEAD_DIM))
            .zip(&mut states)
        {
            state.get_mut().unwrap().finish(output);
        }
        Ok(())
    }
    fn exact_group_scores(
        &self,
        end: usize,
        q: &[f32; HEADS * HEAD_DIM],
        relative: &[f32; HEADS * REL],
        sinks: &[f32; HEADS],
        rel_bias: &[f32],
        stream: &mut Option<Stream>,
    ) -> io::Result<Vec<[f32; HEADS]>> {
        const PAGE: usize = inkling_kv::PAGE_ROWS;
        let mut best = vec![[f32::NEG_INFINITY; HEADS]; end.div_ceil(PAGE)];
        let stride = self.row_bytes();
        let keys: [_; KV_HEADS] =
            std::array::from_fn(|head| sparse::query(self.kv.key_type(), head, q));
        self.spans(0..end, stream, |start, rows| {
            for (i, page) in rows.chunks(PAGE * stride).enumerate() {
                let position = start + i * PAGE;
                let count = page.len() / stride;
                for (head, key) in keys.iter().enumerate() {
                    let mut products = [[0.; QUERIES_PER_HEAD]; PAGE];
                    key.dot_page(page, stride, &mut products[..count]);
                    for (i, products) in products[..count].iter().enumerate() {
                        let high = &mut best[(position + i) / PAGE];
                        let distance = end - 1 - position - i;
                        let bias = (distance < WINDOW).then(|| &rel_bias[distance * REL..][..REL]);
                        for (j, &product) in products.iter().enumerate() {
                            let h = head * QUERIES_PER_HEAD + j;
                            high[h] = high[h].max(score(
                                product,
                                &relative[h * REL..][..REL],
                                sinks[h],
                                bias,
                            ));
                        }
                    }
                }
            }
        })?;
        Ok(best)
    }
}

/// Keep the same online softmax state across resident pages and streamed extents.
/// Applying every row in causal order preserves the rounding and inserts the sink once.
struct Attention<'a> {
    keys: KeyQuery<'a>,
    values: ValueHead,
    position: usize,
    relative: &'a [[f32; REL]; QUERIES_PER_HEAD],
    sinks: &'a [f32; QUERIES_PER_HEAD],
    maximum: [f32; QUERIES_PER_HEAD],
    sum: [f32; QUERIES_PER_HEAD],
    out: QueryGroup,
}

impl Attention<'_> {
    fn page(
        &mut self,
        start: usize,
        page: &[u8],
        row_bytes: usize,
        key_bytes: usize,
        relative_bias: &[f32],
    ) {
        const PAGE: usize = inkling_kv::PAGE_ROWS;
        let rows = (self.position + 1)
            .saturating_sub(start)
            .min(page.len() / row_bytes);
        for (chunk, page) in page[..rows * row_bytes]
            .chunks(PAGE * row_bytes)
            .enumerate()
        {
            let count = page.len() / row_bytes;
            let distance = self.position - start - chunk * PAGE;
            let mut products = [[0.; QUERIES_PER_HEAD]; PAGE];
            let mut updates = [Update::default(); PAGE];
            let products = &mut products[..count];
            let updates = &mut updates[..count];
            self.keys.dot_page(page, row_bytes, products);

            // Both paths store the two exp arguments per head and advance the online maximum.
            let scored = count >= 4 && {
                let high = (distance + 1).min(WINDOW);
                let low = (distance + 1 - count).min(WINDOW);
                let bias = if low == high {
                    &[]
                } else {
                    &relative_bias.as_chunks::<REL>().0[low..high]
                };
                self.keys.f16_deltas(
                    products,
                    self.relative,
                    self.sinks,
                    bias,
                    &mut self.maximum,
                    updates,
                )
            };
            if !scored {
                for (i, (product, update)) in products.iter().zip(&mut *updates).enumerate() {
                    let distance = distance - i;
                    let bias = (distance < WINDOW).then(|| &relative_bias[distance * REL..][..REL]);
                    for (h, &product) in product.iter().enumerate() {
                        let score = score(product, &self.relative[h], self.sinks[h], bias);
                        let max = self.maximum[h].max(score);
                        update.rescale[h] = self.maximum[h] - max;
                        update.weight[h] = score - max;
                        self.maximum[h] = max;
                    }
                }
            }
            // One vector exp for the page, then the sums in the original row order.
            // SAFETY: Update is #[repr(C)] with six f32 fields and no padding.
            simd::exp(unsafe {
                std::slice::from_raw_parts_mut(updates.as_mut_ptr().cast::<f32>(), count * 6)
            });
            for update in &*updates {
                for h in 0..QUERIES_PER_HEAD {
                    self.sum[h] = self.sum[h].mul_add(update.rescale[h], update.weight[h]);
                }
            }
            self.values
                .accumulate_page(page, row_bytes, key_bytes, updates, &mut self.out);
        }
    }

    fn finish(&self, output: &mut [f32]) {
        for (i, (output, acc)) in output.chunks_exact_mut(HEAD_DIM).zip(&self.out).enumerate() {
            let sink_max = self.maximum[i].max(0.0);
            let rescale = (self.maximum[i] - sink_max).exp();
            let inverse = 1. / (self.sum[i] * rescale + (-sink_max).exp());
            for (o, v) in output.iter_mut().zip(acc) {
                *o = (*v * rescale) * inverse;
            }
        }
    }
}

// At least one delta is zero for finite logits. Scalar libm returns 1 exactly
// for either sign of zero, and handles every other input as before.
fn score(product: f32, relative: &[f32], sink: f32, bias: Option<&[f32]>) -> f32 {
    let bias = bias.map_or(0., |b| relative.iter().zip(b).map(|(a, b)| a * b).sum());
    product * (1. / (HEAD_DIM as f32).sqrt()) + (bias - sink)
}

pub(super) struct ConvWeights([Vec<f32>; TAPS]);

impl ConvWeights {
    pub fn bind(weights: &[f32]) -> Self {
        Self(std::array::from_fn(|tap| {
            weights.chunks_exact(TAPS).map(|row| row[tap]).collect()
        }))
    }
}

pub(super) struct Conv<const N: usize> {
    history: Box<[[f32; N]]>,
    staged: Option<usize>,
    inputs: Vec<[f32; N]>,
}

impl<const N: usize> Conv<N> {
    fn new() -> Self {
        Self {
            history: vec![[0.; N]; TAPS - 1].into_boxed_slice(),
            staged: None,
            inputs: Vec::new(),
        }
    }

    fn save(&self, w: &mut dyn Write) -> io::Result<()> {
        for &x in self.history.as_flattened() {
            w.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    }

    fn load(&mut self, r: &mut dyn Read) -> Result<()> {
        let mut bytes = vec![0; size_of_val(&*self.history)];
        r.read_exact(&mut bytes)?;
        for (x, b) in self
            .history
            .as_flattened_mut()
            .iter_mut()
            .zip(bytes.as_chunks::<4>().0)
        {
            *x = f32::from_le_bytes(*b);
        }
        Ok(())
    }

    pub fn apply(
        &mut self,
        pos: usize,
        raw: &[f32; N],
        weights: &ConvWeights,
        dynamic: Option<&[f32]>,
        out: &mut [f32; N],
    ) {
        let index = pos % (TAPS - 1);
        let past = std::array::from_fn(|i| {
            if let Some(base) = self.staged {
                if let Some(offset) = pos.checked_sub(base + i + 1) {
                    return self.inputs[offset].as_slice();
                }
            }
            self.history[(index + TAPS - 2 - i) % (TAPS - 1)].as_slice()
        });
        simd::convolution(
            raw,
            past,
            weights.0.each_ref().map(Vec::as_slice),
            dynamic,
            HEAD_DIM,
            out,
        );
        if let Some(base) = self.staged {
            debug_assert_eq!(pos, base + self.inputs.len());
            self.inputs.push(*raw);
        } else {
            self.history[index].copy_from_slice(raw);
        }
    }

    fn clear(&mut self) {
        self.finish_stage(0);
        self.history.fill([0.; N]);
    }

    fn finish_stage(&mut self, accepted: usize) {
        if let Some(base) = self.staged.take() {
            for i in accepted.saturating_sub(TAPS - 1)..accepted {
                self.history[(base + i) % (TAPS - 1)].copy_from_slice(&self.inputs[i]);
            }
        }
        self.inputs.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fast::stream::EXTENT_ROWS;
    use crate::fast::{ScratchDir, StreamConfig};
    use inkling_kv::{CacheType, ROW_DIM};
    use inkling_les::IoScheduler;

    fn f16_fixture(count: usize, edges: bool) -> (Vec<u8>, QueryGroup, [[f32; REL]; 3]) {
        let mut state = 0x5e17_231f_u32;
        let mut sample = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as i32 as f32 / 2147483648.
        };
        let query = std::array::from_fn(|_| std::array::from_fn(|_| sample()));
        let relative = std::array::from_fn(|_| std::array::from_fn(|_| sample()));
        let width = CacheType::F16.row_bytes();
        let mut storage = vec![0; count * width * 2 + 1];
        for (i, row) in storage[1..].chunks_exact_mut(2 * width).enumerate() {
            let field = |j: usize, sample: &mut dyn FnMut() -> f32| {
                if edges {
                    match (i + j) % 37 {
                        0 => return -0.,
                        1 => return 2_f32.powi(-24),
                        2 => return 65504.,
                        3 => return -65504.,
                        _ => (),
                    }
                }
                sample()
            };
            let a = std::array::from_fn(|j| field(j, &mut sample));
            let b = std::array::from_fn(|j| field(j + 9, &mut sample));
            let (k, v) = row.split_at_mut(width);
            CacheType::F16.store_cpu_fast(&a, k);
            CacheType::F16.store_cpu_fast(&b, v);
        }
        (storage, query, relative)
    }

    fn f16_attention<'a>(
        position: usize,
        head: usize,
        query: &'a QueryGroup,
        relative: &'a [[f32; REL]; 3],
        sinks: &'a [f32; 3],
    ) -> Attention<'a> {
        Attention {
            keys: KeyQuery::new(CacheType::F16, head, query),
            values: ValueHead::new(CacheType::F16, head),
            position,
            relative,
            sinks,
            maximum: [f32::NEG_INFINITY; 3],
            sum: [0.; 3],
            out: [[0.; HEAD_DIM]; 3],
        }
    }

    #[test]
    fn f16_attention_pages_match_chronological_rust_oracle() {
        const PAGE: usize = inkling_kv::PAGE_ROWS;
        let sinks = [-0., 2., -5.];
        let biases: Vec<_> = (0..WINDOW * REL)
            .map(|i| ((i * 1531 % 4031) as f32 - 1000.) / 2301.)
            .collect();
        let width = CacheType::F16.row_bytes();
        let stride = 2 * width;
        for edges in [false, true] {
            let (storage, query, relative) = f16_fixture(2 * PAGE + 1, edges);
            let page = &storage[1..];
            for head in [0, KV_HEADS - 1] {
                for position in [PAGE - 1, WINDOW + 19, WINDOW + 2 * PAGE + 1] {
                    for count in (0..=PAGE).chain([PAGE + 1, 2 * PAGE + 1]) {
                        let rows = &page[..count * stride];
                        let mut actual = f16_attention(position, head, &query, &relative, &sinks);
                        // Split every nonempty input in two independent spans. Extra rows
                        // may be supplied in either span and must be masked causally.
                        let split = count / 3;
                        actual.page(0, &rows[..split * stride], stride, width, &biases);
                        actual.page(split, &rows[split * stride..], stride, width, &biases);

                        let mut expected = f16_attention(position, head, &query, &relative, &sinks);
                        for (i, row) in rows.chunks_exact(stride).take(position + 1).enumerate() {
                            let distance = position - i;
                            let bias =
                                (distance < WINDOW).then(|| &biases[distance * REL..][..REL]);
                            let mut update = Update::default();
                            let dots = expected.keys.dot(&row[..width]);
                            for (h, dot) in dots.into_iter().enumerate() {
                                let score = score(dot, &relative[h], sinks[h], bias);
                                let max = expected.maximum[h].max(score);
                                update.rescale[h] = (expected.maximum[h] - max).exp();
                                update.weight[h] = (score - max).exp();
                                expected.sum[h] =
                                    expected.sum[h].mul_add(update.rescale[h], update.weight[h]);
                                expected.maximum[h] = max;
                            }
                            expected.values.accumulate(
                                &row[width..],
                                update.rescale,
                                update.weight,
                                &mut expected.out,
                            );
                        }
                        let mut a = [0.; 3 * HEAD_DIM];
                        let mut b = [0.; 3 * HEAD_DIM];
                        actual.finish(&mut a);
                        expected.finish(&mut b);
                        assert_eq!(
                            a.map(f32::to_bits),
                            b.map(f32::to_bits),
                            "{edges}, {head}, {position}, {count}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "run pinned to one core in release mode"]
    fn microbench_f16_attention() {
        use std::{hint::black_box, time::Instant};

        let count = inkling_kv::PAGE_ROWS;
        let (page, query, relative) = f16_fixture(count, false);
        let width = CacheType::F16.row_bytes();
        let biases: Vec<_> = (0..WINDOW * REL)
            .map(|i| ((i * 1531 % 4031) as f32 - 1000.) / 2301.)
            .collect();
        for count in [1, 4, 16, count] {
            for (label, position) in [
                ("near", count - 1),
                ("split", WINDOW + count / 2 - 1),
                ("far", 2 * WINDOW),
            ] {
                let mut samples = [0.; 7];
                for sample in &mut samples {
                    let start = Instant::now();
                    let mut output = [0.; 3 * HEAD_DIM];
                    for _ in 0..2500 {
                        let mut attn = f16_attention(
                            position,
                            3,
                            black_box(&query),
                            &relative,
                            &[0.25, 0., -0.25],
                        );
                        attn.page(
                            0,
                            black_box(&page[1..1 + 2 * width * count]),
                            width * 2,
                            width,
                            &biases,
                        );
                        attn.finish(&mut output);
                        black_box(&output);
                    }
                    *sample = start.elapsed().as_secs_f64() * 1e9 / (2500 * count) as f64;
                }
                samples.sort_by(f64::total_cmp);
                println!(
                    "F16 attention {label} {count:>2} rows: {:.2} ns/row",
                    samples[3]
                );
            }
        }
    }

    #[test]
    fn staged_attention_and_rejected_extent_rows_match_serial() -> Result<()> {
        let parent = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/kv-tests");
        let dir = ScratchDir::new(&parent)?;
        let mut stream = Some(Stream::new(IoScheduler::standalone(&dir.path("."))?));
        let cfg = StreamConfig {
            directory: parent,
            resident_rows: 0,
        };
        let pool = Pool::new(2, Scratch::new)?;
        let query = [[0.125; HEADS * HEAD_DIM]];
        let relative = [[0.25; HEADS * REL]];
        let sinks = [[-0.5; HEADS]];
        let bias = vec![0.1; WINDOW * REL];
        let attend = |slot: &mut Slot, pos, stream: &mut Option<Stream>| -> Result<_> {
            let mut output = [[0.; HEADS * HEAD_DIM]];
            slot.attend(
                pos,
                &query,
                &relative,
                &sinks,
                &bias,
                &mut output,
                &pool,
                stream,
                false,
            )?;
            Ok(output[0].map(f32::to_bits))
        };
        for (sliding, prefix) in [(true, WINDOW - 1), (false, 2 * EXTENT_ROWS - 2)] {
            let make = |name| -> Result<_> {
                let kv = SlotCache::new(CacheType::Int4, CacheType::F16, sliding);
                let disk = if sliding {
                    None
                } else {
                    Some(Extents::new(&dir.path(name), &cfg, kv.row_bytes())?)
                };
                Ok(Slot::new(kv, disk))
            };
            let mut staged = make("staged")?;
            let mut serial = make("serial")?;
            let mut oracle = make("oracle")?;
            let append = |slot: &mut Slot, pos: usize, salt: usize, stream: &mut Option<Stream>| {
                let k = std::array::from_fn(|i| ((pos + i + salt) % 113) as f32 * 0.01);
                slot.append(pos, &k, &[(pos + salt) as f32; ROW_DIM], stream)
            };
            for pos in 0..prefix {
                append(&mut staged, pos, 0, &mut stream)?;
                append(&mut serial, pos, 0, &mut stream)?;
                append(&mut oracle, pos, 0, &mut stream)?;
            }
            let writes = stream.as_ref().unwrap().stats.write_bytes;
            staged.stage(prefix);
            let mut observed = Vec::new();
            for pos in prefix..prefix + 5 {
                append(&mut staged, pos, 0, &mut stream)?;
                if sliding {
                    observed.push(attend(&mut staged, pos, &mut stream)?);
                }
                staged.k.inputs.push([0.; ROW_DIM]);
                staged.v.inputs.push([0.; ROW_DIM]);
                staged.attention.inputs.push([0.; crate::weights::HIDDEN]);
                staged.ffn.inputs.push([0.; crate::weights::HIDDEN]);
            }
            if !sliding {
                let mut output = vec![[0.; HEADS * HEAD_DIM]; 5];
                staged.attend(
                    prefix,
                    &query.repeat(5),
                    &relative.repeat(5),
                    &sinks.repeat(5),
                    &bias,
                    &mut output,
                    &pool,
                    &mut stream,
                    false,
                )?;
                observed.extend(output.into_iter().map(|row| row.map(f32::to_bits)));
            }
            assert_eq!(stream.as_ref().unwrap().stats.write_bytes, writes);
            // Keep a single row. The first rejected global row would seal an extent.
            staged.finish_stage(1, &mut stream)?;
            assert_eq!(stream.as_ref().unwrap().stats.write_bytes, writes);
            for (i, actual) in observed.into_iter().enumerate() {
                let pos = prefix + i;
                append(&mut oracle, pos, 0, &mut stream)?;
                assert_eq!(actual, attend(&mut oracle, pos, &mut stream)?);
            }
            append(&mut serial, prefix, 0, &mut stream)?;
            for pos in prefix + 1..prefix + 4 {
                append(&mut serial, pos, 17, &mut stream)?;
                append(&mut staged, pos, 17, &mut stream)?;
                assert_eq!(
                    attend(&mut staged, pos, &mut stream)?,
                    attend(&mut serial, pos, &mut stream)?
                );
            }
            let end = prefix + 4;
            let mut expected = Vec::new();
            let mut actual = Vec::new();
            serial.save(&mut expected, true, &mut stream)?;
            staged.save(&mut actual, true, &mut stream)?;
            assert!(
                actual == expected,
                "committed state differs for sliding={sliding}"
            );
            // Load clears all overlay state even if the caller abandoned it.
            staged.stage(end);
            append(&mut staged, end, 42, &mut stream)?;
            staged.load(&mut expected.as_slice(), end, end, &mut stream)?;
            actual.clear();
            staged.save(&mut actual, true, &mut stream)?;
            assert!(
                actual == expected,
                "restored state differs for sliding={sliding}"
            );
        }
        Ok(())
    }

    #[test]
    fn convolution_partial_commit_matches_serial_history() {
        let weights = ConvWeights([0.3, 0.4, -0.5, 0.2].map(|x| vec![x; 16]));
        let apply = |conv: &mut Conv<16>, position, seed| {
            let mut result = [0.; 16];
            conv.apply(position, &[seed as f32; 16], &weights, None, &mut result);
            result
        };
        for start in 1..8 {
            for accepted in 0..=5 {
                let mut serial = Conv::new();
                let mut staged = Conv::new();
                for pos in 0..start {
                    assert_eq!(
                        apply(&mut serial, pos, pos + 1),
                        apply(&mut staged, pos, pos + 1)
                    );
                }
                staged.staged = Some(start);
                for i in 0..5 {
                    let actual = apply(&mut staged, start + i, 100 + i);
                    if i < accepted {
                        assert_eq!(actual, apply(&mut serial, start + i, 100 + i));
                    }
                }
                staged.finish_stage(accepted);
                assert_eq!(staged.history, serial.history);
            }
        }
    }

    #[test]
    fn replay_relocates_sliding_rows_and_rotates_convolution() {
        let k = CacheType::Int4;
        let v = CacheType::Q4_0;
        let mut seed = Slot::new(SlotCache::new(k, v, true), None);
        let width = seed.row_bytes();
        let source = WINDOW + 37;
        let target = source + 4097;
        for pos in 0..source {
            seed.kv.push_packed(&vec![(pos % 241) as u8; width]);
        }
        for (i, row) in seed.k.history.iter_mut().enumerate() {
            row.fill(i as f32);
        }
        let mut bytes = Vec::new();
        seed.save(&mut bytes, false, &mut None).unwrap();
        let mut moved = Slot::new(SlotCache::new(k, v, true), None);
        moved
            .load(&mut bytes.as_slice(), source, target, &mut None)
            .unwrap();
        assert_eq!(moved.next_position(), target);
        assert_eq!(moved.kv.first_position(), target - WINDOW);
        assert!(seed.kv.rows().eq(moved.kv.rows()));
        for distance in 1..TAPS {
            assert_eq!(
                seed.k.history[(source - distance) % (TAPS - 1)],
                moved.k.history[(target - distance) % (TAPS - 1)],
            );
        }
    }

    #[test]
    fn full_sparse_budget_preserves_order_and_reuses_aligned_mixed_groups() {
        let parent = std::env::var_os("INKLING_KV_DATA")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/kv-tests")
            });
        let dir = ScratchDir::new(&parent).unwrap();
        let cfg = StreamConfig {
            directory: parent,
            resident_rows: 256,
        };
        let pool = Pool::new(4, Scratch::new).unwrap();
        let (k, v) = (CacheType::Int4, CacheType::Q4_0);
        let kv = SlotCache::new(k, v, false);
        let width = kv.row_bytes();
        let mut slot = Slot::new(
            kv,
            Some(Extents::new(&dir.path("sparse"), &cfg, width).unwrap()),
        );
        slot.enable_sparse(SparseConfig {
            bytes_per_visit: 16 << 20,
            reuse_bytes: 16 << 20,
            audit_recall: true,
        });
        let mut stream = Some(Stream::new(
            IoScheduler::standalone(&dir.path(".")).unwrap(),
        ));
        stream.as_mut().unwrap().set_reuse_budget(16 << 20);
        let mut row = vec![0; width];
        let (key, value) = row.split_at_mut(k.row_bytes());
        k.store_cpu(&std::array::from_fn(|i| (i % 21) as f32 * 0.1 - 1.), key);
        v.store_cpu(&std::array::from_fn(|i| (i % 13) as f32 * 0.2 - 1.), value);
        let n = 4096 + 7;
        slot.read_rows(n, &mut row.repeat(n).as_slice(), &mut stream)
            .unwrap();

        let q = [[1.; HEADS * HEAD_DIM]; 1];
        let relative = [[0.125; HEADS * REL]; 1];
        let bias = vec![0.5; REL * WINDOW];
        let mut exact = [[0.; HEADS * HEAD_DIM]; 1];
        let mut sparse = exact;
        slot.attend(
            n - 1,
            &q,
            &relative,
            &[[1.; HEADS]],
            &bias,
            &mut exact,
            &pool,
            &mut stream,
            false,
        )
        .unwrap();
        for _ in 0..2 {
            slot.attend(
                n - 1,
                &q,
                &relative,
                &[[1.; HEADS]],
                &bias,
                &mut sparse,
                &pool,
                &mut stream,
                true,
            )
            .unwrap();
            assert_eq!(exact[0].map(f32::to_bits), sparse[0].map(f32::to_bits));
        }
        let stats = slot.sparse_stats().unwrap();
        assert!(stats.reuse_hits > 0 && stats.missed_groups > 0 && stats.recall_total > 0);
        assert_eq!(stats.recall_hits, stats.recall_total);
        assert_eq!(stats.selected_groups, stats.full_groups);
    }

    #[test]
    fn staged_sparse_attention_matches_serial() -> Result<()> {
        const PAGE: usize = inkling_kv::PAGE_ROWS;
        const N: usize = 5;
        const ACCEPTED: usize = 2;
        let parent = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/kv-tests");
        let dir = ScratchDir::new(&parent)?;
        let mut stream = Some(Stream::new(IoScheduler::standalone(&dir.path("."))?));
        let cfg = StreamConfig {
            directory: parent,
            resident_rows: 0,
        };
        let pool = Pool::new(2, Scratch::new)?;
        let make = |name| -> Result<_> {
            let kv = SlotCache::new(CacheType::F16, CacheType::F16, false);
            let disk = Extents::new(&dir.path(name), &cfg, kv.row_bytes())?;
            let bytes_per_visit = 2 * disk.group_charge();
            let mut slot = Slot::new(kv, Some(disk));
            slot.enable_sparse(SparseConfig {
                bytes_per_visit,
                reuse_bytes: 8 * bytes_per_visit,
                audit_recall: true,
            });
            Ok(slot)
        };
        let append = |slot: &mut Slot, pos, salt, stream: &mut Option<Stream>| {
            let key = [(pos + salt + PAGE) as f32 / (256 * PAGE) as f32; ROW_DIM];
            let value = std::array::from_fn(|j| ((pos + salt + 3 * j) % 113) as f32 / 57. - 1.);
            slot.append(pos, &key, &value, stream)
        };
        let q: [_; N] = std::array::from_fn(|i| {
            let magnitude = (i + 1) as f32 / 32.;
            [if i.is_multiple_of(2) {
                magnitude
            } else {
                -magnitude
            }; HEADS * HEAD_DIM]
        });
        let relative = [[0.125; HEADS * REL]; N];
        let sinks = [[-0.5; HEADS]; N];
        let bias: Vec<_> = (0..WINDOW * REL).map(|i| (i % 31) as f32 / 29.).collect();
        let attend = |slot: &mut Slot, pos, i: usize, stream: &mut Option<Stream>| -> Result<_> {
            let mut output = [[0.; HEADS * HEAD_DIM]];
            slot.attend(
                pos,
                &q[i..=i],
                &relative[i..=i],
                &sinks[i..=i],
                &bias,
                &mut output,
                &pool,
                stream,
                true,
            )?;
            Ok(output[0].map(f32::to_bits))
        };
        for (case, start) in [
            ("straddle 256", 254),
            ("straddle recent boundary", 2048 + 8 * PAGE - 2),
            ("above both boundaries", 2048 + 9 * PAGE + 5),
        ] {
            let mut staged = make("staged-sparse")?;
            let mut oracle = make("oracle-sparse")?;
            let mut serial = make("serial-sparse")?;
            let charge = staged.disk.as_ref().unwrap().group_charge();
            stream
                .as_mut()
                .unwrap()
                .set_reuse_budget(staged.sparse.as_ref().unwrap().config.reuse_bytes);
            for pos in 0..start {
                append(&mut staged, pos, 0, &mut stream)?;
                append(&mut oracle, pos, 0, &mut stream)?;
                append(&mut serial, pos, 0, &mut stream)?;
            }
            staged.stage(start);
            for i in 0..N {
                append(&mut staged, start + i, 0, &mut stream)?;
                staged.k.inputs.push([0.; ROW_DIM]);
                staged.v.inputs.push([0.; ROW_DIM]);
                staged.attention.inputs.push([0.; crate::weights::HIDDEN]);
                staged.ffn.inputs.push([0.; crate::weights::HIDDEN]);
            }
            let mut output = [[0.; HEADS * HEAD_DIM]; N];
            staged.attend(
                start,
                &q,
                &relative,
                &sinks,
                &bias,
                &mut output,
                &pool,
                &mut stream,
                true,
            )?;
            for (i, row) in output.iter().enumerate() {
                let pos = start + i;
                append(&mut oracle, pos, 0, &mut stream)?;
                assert_eq!(
                    row.map(f32::to_bits),
                    attend(&mut oracle, pos, i, &mut stream)?,
                    "{case}, tile row {i}, end {}",
                    pos + 1
                );
            }
            let actual = staged.sparse_stats().unwrap();
            let expected = oracle.sparse_stats().unwrap();
            assert_eq!(actual.selected_groups, expected.selected_groups, "{case}");
            assert_eq!(actual.full_groups, expected.full_groups, "{case}");
            assert_eq!(actual.recall_hits, expected.recall_hits, "{case}");
            assert_eq!(actual.recall_total, expected.recall_total, "{case}");
            if start > 2048 {
                assert!(expected.selected_groups < expected.full_groups, "{case}");
                let sparse = oracle.sparse.as_mut().unwrap();
                let first = sparse.select(start + 1, &q[0], charge);
                let second = sparse.select(start + 2, &q[1], charge);
                assert_ne!(first[1..3], second[1..3], "{case}, selected old groups");
            }

            staged.finish_stage(ACCEPTED, &mut stream)?;
            for pos in start..start + ACCEPTED {
                append(&mut serial, pos, 0, &mut stream)?;
            }
            let actual = staged.sparse.as_ref().unwrap().groups();
            let expected = serial.sparse.as_ref().unwrap().groups();
            assert_eq!(actual.len(), expected.len(), "{case}, committed groups");
            for (actual, expected) in actual[start / PAGE..].iter().zip(&expected[start / PAGE..]) {
                for query in &q[ACCEPTED..ACCEPTED + 2] {
                    for head in 0..KV_HEADS {
                        let query = sparse::query(CacheType::F16, head, query).effective_query();
                        assert_eq!(
                            actual.score(head, &query).map(f32::to_bits),
                            expected.score(head, &query).map(f32::to_bits),
                            "{case}, committed bounds for head {head}"
                        );
                    }
                }
            }
            for (i, query) in q.iter().enumerate().skip(ACCEPTED) {
                let pos = start + i;
                append(&mut staged, pos, 73, &mut stream)?;
                append(&mut serial, pos, 73, &mut stream)?;
                assert_eq!(
                    attend(&mut staged, pos, i, &mut stream)?,
                    attend(&mut serial, pos, i, &mut stream)?,
                    "{case}, decode after commit, end {}",
                    pos + 1
                );
                if i == ACCEPTED {
                    let actual = staged.sparse.as_mut().unwrap();
                    let expected = serial.sparse.as_mut().unwrap();
                    assert_eq!(
                        actual.select(pos + 1, query, charge),
                        expected.select(pos + 1, query, charge),
                        "{case}, selection after commit"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn forced_streaming_matches_16k_attention_for_every_codec() {
        let parent = std::env::var_os("INKLING_KV_DATA")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/kv-tests")
            });
        let dir = ScratchDir::new(&parent).unwrap();
        let cfg = StreamConfig {
            directory: parent,
            resident_rows: 0,
        };
        let pool = Pool::new(4, Scratch::new).unwrap();
        let codec_pairs = CacheType::ALL
            .map(|k| (k, k))
            .into_iter()
            .chain([(CacheType::Q8_0, CacheType::Q4_0)]);
        let n = 16384 + 5;
        let x = |i| ((i * 31 + 4007) % 5227) as f32 / 1049. - 2.5;
        let q = std::array::from_fn::<_, 2, _>(|i| std::array::from_fn(|j| x(i * 311 + j) * 1.03));
        let rel = std::array::from_fn::<_, 2, _>(|i| std::array::from_fn(|j| x(i * 81 + j) * 1.03));
        let sink = std::array::from_fn::<_, 2, _>(|i| std::array::from_fn(|j| x(i + j)));
        let bias: Vec<_> = (0..WINDOW * REL).map(|i| x(i * 9)).collect();
        for (k, v) in codec_pairs {
            let mut stream = Some(Stream::new(
                IoScheduler::standalone(&dir.path(".")).unwrap(),
            ));
            let mut resident = Slot::new(SlotCache::new(k, v, false), None);
            let width = resident.row_bytes();
            let mut streamed = Slot::new(
                SlotCache::new(k, v, false),
                Some(Extents::new(&dir.path("gate"), &cfg, width).unwrap()),
            );
            let mut packed = vec![0; 41 * width];
            for (i, row) in packed.chunks_exact_mut(width).enumerate() {
                let (key, value) = row.split_at_mut(k.row_bytes());
                let values = std::array::from_fn::<_, ROW_DIM, _>(|j| x(i * 355 + j));
                k.store_cpu(&values, key);
                v.store_cpu(&values, value);
            }
            for pos in 0..n {
                let row = &packed[(pos % 41) * width..][..width];
                resident.kv.push_packed(row);
                streamed
                    .disk
                    .as_mut()
                    .unwrap()
                    .append_packed(&mut streamed.kv, stream.as_mut().unwrap(), row)
                    .unwrap();
            }
            let mut a = [[0.; HEADS * HEAD_DIM]; 2];
            let mut b = a;
            resident
                .attend(
                    n - 2,
                    &q,
                    &rel,
                    &sink,
                    &bias,
                    &mut a,
                    &pool,
                    &mut None,
                    false,
                )
                .unwrap();
            streamed.predict(&mut stream).unwrap();
            streamed
                .attend(
                    n - 2,
                    &q,
                    &rel,
                    &sink,
                    &bias,
                    &mut b,
                    &pool,
                    &mut stream,
                    false,
                )
                .unwrap();
            assert!(
                a.iter()
                    .flatten()
                    .zip(b.iter().flatten())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                "{k}/{v}"
            );
            assert!(stream.unwrap().stats.read_bytes >= (n - 5) as u64 * width as u64);
        }
    }
}
