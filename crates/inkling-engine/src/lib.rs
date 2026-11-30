pub mod fast;
mod pool;
pub mod reference;
mod weights;

use weights::HIDDEN;

/// One prompt segment: token IDs, or `HIDDEN`-wide rows such as projected
/// image embeddings that bypass the token lookup and its RMS normalization.
#[derive(Clone, Copy)]
pub enum Input<'a> {
    Tokens(&'a [u32]),
    Embeddings(&'a [f32]),
}

impl<'a> Input<'a> {
    pub fn len(&self) -> usize {
        match self {
            Self::Tokens(ids) => ids.len(),
            Self::Embeddings(rows) => rows.len() / HIDDEN,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn tiles(self, size: usize) -> impl Iterator<Item = Self> {
        let (ids, rows): (&[u32], &[f32]) = match self {
            Self::Tokens(ids) => (ids, &[]),
            Self::Embeddings(rows) => (&[], rows),
        };
        ids.chunks(size)
            .map(Self::Tokens)
            .chain(rows.chunks(size * HIDDEN).map(Self::Embeddings))
    }

    /// The rows in order: a token ID or one embedding row.
    pub(crate) fn rows(self) -> impl Iterator<Item = Row<'a>> {
        let (ids, rows): (&[u32], &[f32]) = match self {
            Self::Tokens(ids) => (ids, &[]),
            Self::Embeddings(rows) => (&[], rows),
        };
        ids.iter().map(|&id| Row::Token(id)).chain(
            rows.as_chunks::<HIDDEN>()
                .0
                .iter()
                .map(|row| Row::Embedding(row)),
        )
    }
}

pub(crate) enum Row<'a> {
    Token(u32),
    Embedding(&'a [f32]),
}
