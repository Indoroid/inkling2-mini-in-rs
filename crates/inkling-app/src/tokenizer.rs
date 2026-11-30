use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use anyhow::{Context, Result, bail, ensure};
use fancy_regex::Regex;
use inkling_gguf::{Array, Gguf, Value};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

// llama.cpp uses the GPT4O splitter with case distinctions for ASCII only.
const PRE: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}--[a-z]]*[\p{L}\p{M}--[A-Z]]+",
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}--[a-z]]+[\p{L}\p{M}--[A-Z]]*",
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?",
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

type Id = u32;

pub struct Tokenizer {
    ids: HashMap<Vec<u8>, Id>,
    pieces: Vec<Vec<u8>>,
    merges: HashMap<(Id, Id), (usize, Id)>,
    byte_ids: [Id; 256],
    pre: Regex,
    special: AhoCorasick,
    special_ids: Vec<Id>,
    eos: Id,
    end_of_text: Option<Id>,
}

impl Tokenizer {
    #[cfg(test)]
    pub(crate) fn for_test() -> Self {
        let markers = [
            "<|message_user|>",
            "<|message_system|>",
            "<|message_model|>",
            "<|message_tool|>",
            "<|content_text|>",
            "<|content_image|>",
            "<|content_model_end_sampling|>",
            "<|end_message|>",
            "<|content_invoke_tool_json|>",
            crate::template::IMAGE_PLACEHOLDER,
        ];
        let mut pieces: Vec<_> = (0..=255).map(|i| vec![i]).collect();
        let ids = pieces
            .iter()
            .enumerate()
            .map(|(i, b)| (b.clone(), i as Id))
            .collect();
        pieces.extend(markers.iter().map(|s| s.as_bytes().to_vec()));
        Self {
            ids,
            pieces,
            merges: HashMap::new(),
            byte_ids: std::array::from_fn(|i| i as Id),
            pre: Regex::new(PRE).unwrap(),
            special: AhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .build(markers)
                .unwrap(),
            special_ids: (256..256 + markers.len() as Id).collect(),
            eos: 0,
            end_of_text: None,
        }
    }

    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        for (key, expected) in [("model", "gpt2"), ("pre", "inkling2")] {
            let key = format!("tokenizer.ggml.{key}");
            ensure!(
                gguf.get(&key).and_then(Value::as_str) == Some(expected),
                "expected {key} = {expected}"
            );
        }
        let Some(Value::Array(Array::String(tokens))) = gguf.get("tokenizer.ggml.tokens") else {
            bail!("missing tokenizer tokens");
        };
        let Some(Value::Array(Array::I32(types))) = gguf.get("tokenizer.ggml.token_type") else {
            bail!("missing tokenizer token types");
        };
        let Some(Value::Array(Array::String(pairs))) = gguf.get("tokenizer.ggml.merges") else {
            bail!("missing tokenizer merges");
        };
        ensure!(
            tokens.len() == 200_058 && types.len() == tokens.len(),
            "expected 200058 Inkling token strings and types"
        );
        for key in [
            "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.add_eos_token",
        ] {
            ensure!(
                matches!(gguf.get(key), None | Some(Value::Bool(false))),
                "unexpected Inkling tokenizer setting {key}"
            );
        }
        let eos = gguf
            .get("tokenizer.ggml.eos_token_id")
            .and_then(Value::as_usize)
            .filter(|&id| id < tokens.len())
            .context("invalid EOS token")? as Id;
        let vocabulary: HashMap<_, _> = tokens
            .iter()
            .enumerate()
            .map(|(i, token)| (token.as_str(), i as Id))
            .collect();
        ensure!(
            vocabulary.len() == tokens.len(),
            "duplicate vocabulary entries"
        );

        let alphabet = byte_alphabet();
        let inverse: HashMap<_, _> = alphabet
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        let mut byte_ids = [0; 256];
        for (i, c) in alphabet.into_iter().enumerate() {
            let mut buf = [0; 4];
            byte_ids[i] = *vocabulary
                .get(c.encode_utf8(&mut buf) as &str)
                .with_context(|| format!("missing byte token {i}"))?;
            ensure!(
                types[byte_ids[i] as usize] == 1,
                "byte token {i} must be normal"
            );
        }

        let mut ids = HashMap::new();
        let mut pieces = Vec::with_capacity(tokens.len());
        let mut special_ids = Vec::new();
        for (i, (token, &ty)) in tokens.iter().zip(types).enumerate() {
            let id = i as Id;
            let piece = match ty {
                2..=4 => {
                    ensure!(!token.is_empty(), "empty special token {i}");
                    special_ids.push(id);
                    token.as_bytes().to_vec()
                }
                1 => token
                    .chars()
                    .map(|c| {
                        inverse
                            .get(&c)
                            .copied()
                            .with_context(|| format!("invalid GPT-2 byte character in token {i}"))
                    })
                    .collect::<Result<Vec<_>>>()?,
                5 => Vec::new(),
                _ => bail!("unsupported Inkling token type {ty} for token {i}"),
            };
            if ty == 1 {
                ids.insert(piece.clone(), id);
            }
            pieces.push(piece);
        }
        special_ids.sort_by_key(|&id| Reverse(tokens[id as usize].len()));
        let special = AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .build(special_ids.iter().map(|&id| &tokens[id as usize]))?;
        let mut merges = HashMap::with_capacity(pairs.len());
        for (rank, pair) in pairs.iter().enumerate() {
            let (left, right) = pair.split_once(' ').context("invalid BPE merge")?;
            let left_id = *vocabulary.get(left).context("missing left BPE token")?;
            let right_id = *vocabulary.get(right).context("missing right BPE token")?;
            let merged = [left, right].concat();
            let merged_id = *vocabulary
                .get(merged.as_str())
                .context("missing merged BPE token")?;
            if types[left_id as usize] == 1 && types[right_id as usize] == 1 {
                ensure!(
                    types[merged_id as usize] == 1,
                    "normal BPE merge must produce a normal token"
                );
            }
            merges
                .entry((left_id, right_id))
                .or_insert((rank, merged_id));
        }
        Ok(Self {
            ids,
            pieces,
            merges,
            byte_ids,
            pre: Regex::new(PRE)?,
            special,
            special_ids,
            eos,
            end_of_text: vocabulary.get("<|endoftext|>").copied(),
        })
    }

    pub fn is_end(&self, id: Id) -> bool {
        id == self.eos || Some(id) == self.end_of_text
    }

    pub fn max_piece_len(&self) -> usize {
        self.pieces.iter().map(Vec::len).max().unwrap_or(0)
    }

    pub fn piece(&self, id: Id) -> Option<&[u8]> {
        self.pieces.get(id as usize).map(Vec::as_slice)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<Id>> {
        self.encode_with(text, true)
    }

    /// With `allow_special` off, control-token spellings encode as plain text.
    pub fn encode_with(&self, text: &str, allow_special: bool) -> Result<Vec<Id>> {
        self.encode_segments([(text, allow_special)])
    }

    /// Encodes `(text, allow_special)` segments. Adjacent plain text is joined
    /// before BPE, so benign input encodes exactly like the concatenated string.
    pub fn encode_segments<'s>(
        &self,
        segments: impl IntoIterator<Item = (&'s str, bool)>,
    ) -> Result<Vec<Id>> {
        let mut ids = Vec::new();
        let mut plain = String::new();
        for (text, allow_special) in segments {
            let mut start = 0;
            if allow_special {
                for token in self.special.find_iter(text) {
                    plain.push_str(&text[start..token.start()]);
                    self.encode_normal(&plain, &mut ids)?;
                    plain.clear();
                    ids.push(self.special_ids[token.pattern().as_usize()]);
                    start = token.end();
                }
            }
            plain.push_str(&text[start..]);
        }
        self.encode_normal(&plain, &mut ids)?;
        Ok(ids)
    }

    /// The ID of a control token spelled exactly by `text`.
    pub fn special_id(&self, text: &str) -> Option<Id> {
        let found = self.special.find(text)?;
        (found.range() == (0..text.len())).then(|| self.special_ids[found.pattern().as_usize()])
    }

    /// Removes the image placeholder tokens from `ids` and returns, for each
    /// image in order, the ID offset where its embedding rows belong. With
    /// `encode_segments`, only template markup can spell the placeholder.
    pub fn take_image_slots(&self, ids: &mut Vec<Id>) -> Vec<usize> {
        let Some(placeholder) = self.special_id(crate::template::IMAGE_PLACEHOLDER) else {
            return Vec::new();
        };
        let mut offsets = Vec::new();
        let mut kept = 0;
        ids.retain(|&id| {
            if id == placeholder {
                offsets.push(kept);
            } else {
                kept += 1;
            }
            id != placeholder
        });
        offsets
    }

    fn encode_normal(&self, text: &str, ids: &mut Vec<Id>) -> Result<()> {
        let mut start = 0;
        for part in self.pre.find_iter(text) {
            let part = part?;
            if part.start() != start {
                self.bpe(text[start..part.start()].as_bytes(), ids)?;
            }
            self.bpe(part.as_str().as_bytes(), ids)?;
            start = part.end();
        }
        self.bpe(text[start..].as_bytes(), ids)
    }

    fn bpe(&self, bytes: &[u8], ids: &mut Vec<Id>) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        // ignore_merges: a vocabulary hit for the whole pre-token wins over BPE.
        if let Some(&id) = self.ids.get(bytes) {
            ids.push(id);
            return Ok(());
        }
        ensure!(bytes.len() <= 128 << 10, "pre-token exceeds 128 KiB");
        let mut nodes: Vec<_> = bytes
            .iter()
            .enumerate()
            .map(|(i, &b)| Node {
                id: self.byte_ids[b as usize],
                prev: i.checked_sub(1),
                next: (i + 1 < bytes.len()).then_some(i + 1),
                live: true,
            })
            .collect();
        let mut queue = BinaryHeap::new();
        let enqueue = |queue: &mut BinaryHeap<_>, nodes: &[Node], left: usize| {
            if let Some(right) = nodes[left].next {
                let (l, r) = (nodes[left].id, nodes[right].id);
                if let Some(&(rank, merged)) = self.merges.get(&(l, r)) {
                    queue.push(Reverse((rank, left, right, l, r, merged)));
                }
            }
        };
        for i in 0..nodes.len() - 1 {
            enqueue(&mut queue, &nodes, i);
        }
        while let Some(Reverse((_, left, right, l, r, merged))) = queue.pop() {
            if !nodes[left].live
                || nodes[left].next != Some(right)
                || (nodes[left].id, nodes[right].id) != (l, r)
            {
                continue;
            }
            nodes[right].live = false;
            nodes[left].id = merged;
            nodes[left].next = nodes[right].next;
            if let Some(next) = nodes[left].next {
                nodes[next].prev = Some(left);
            }
            if let Some(prev) = nodes[left].prev {
                enqueue(&mut queue, &nodes, prev);
            }
            enqueue(&mut queue, &nodes, left);
        }
        ids.extend(
            nodes
                .into_iter()
                .filter(|node| node.live)
                .map(|node| node.id),
        );
        Ok(())
    }
}

struct Node {
    id: Id,
    prev: Option<usize>,
    next: Option<usize>,
    live: bool,
}

fn byte_alphabet() -> [char; 256] {
    let mut extra = 256;
    std::array::from_fn(|b| {
        if matches!(b, 33..=126 | 161..=172 | 174..=255) {
            char::from(b as u8)
        } else {
            let c = char::from_u32(extra).unwrap();
            extra += 1;
            c
        }
    })
}

/// Retains an incomplete UTF-8 suffix across token boundaries.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn with_token_capacity(max_piece: usize) -> Self {
        Self {
            pending: Vec::with_capacity(max_piece + 3),
        }
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        let mut output = String::new();
        self.push_into(bytes, &mut output);
        output
    }

    pub fn push_into(&mut self, bytes: &[u8], output: &mut String) {
        self.pending.extend_from_slice(bytes);
        output.clear();
        let mut consumed = 0;
        while consumed < self.pending.len() {
            let suffix = &self.pending[consumed..];
            match std::str::from_utf8(suffix) {
                Ok(text) => {
                    output.push_str(text);
                    consumed = self.pending.len();
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    output.push_str(std::str::from_utf8(&suffix[..valid]).unwrap());
                    consumed += valid;
                    if let Some(invalid) = err.error_len() {
                        consumed += invalid;
                        output.push('\u{fffd}');
                    } else {
                        break;
                    }
                }
            }
        }
        self.pending.drain(..consumed);
    }

    pub fn finish(self) -> String {
        String::from_utf8_lossy(&self.pending).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_pretoken_is_rejected_before_building_bpe_nodes() {
        let tokenizer = Tokenizer::for_test();
        assert!(
            tokenizer
                .bpe(&vec![b'a'; (128 << 10) + 1], &mut Vec::new())
                .is_err()
        );
    }

    #[test]
    fn streams_split_utf8() {
        let mut stream = Utf8Stream::default();
        assert_eq!(stream.push(b"a\xf0\x9f"), "a");
        assert_eq!(stream.push(b"\xa7"), "");
        assert_eq!(stream.push(b"\xaa!\xff\xe2"), "🧪!�");
        assert_eq!(stream.finish(), "�");
    }
}
