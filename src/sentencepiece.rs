//! SentencePiece BPE over the vocabulary and scores embedded in GGUF.
//! Mistral uses identity normalization, escaped spaces and UTF-8 byte fallback.
use crate::gguf::Gguf;
use anyhow::{Context, Result, ensure};
use std::{
    cmp::Ordering,
    collections::{BinaryHeap, HashMap},
};

pub struct SentencePiece {
    vocab: HashMap<String, u32>,
    scores: Vec<f32>,
    bytes: [u32; 256],
    pub add_prefix: bool,
    pub prefix_first: bool,
}

#[derive(Clone, Copy)]
struct Symbol {
    start: usize,
    end: usize,
    previous: Option<usize>,
    next: Option<usize>,
}

#[derive(PartialEq)]
struct Merge {
    score: f32,
    left: usize,
    right: usize,
    end: usize,
}
impl Eq for Merge {}
impl PartialOrd for Merge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Merge {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
            .then(self.right.cmp(&other.right))
            .then(self.end.cmp(&other.end))
    }
}

impl SentencePiece {
    pub fn from_gguf(g: &Gguf, tokens: &[String]) -> Result<Self> {
        let scores = g
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_array())
            .context("SentencePiece requires tokenizer.ggml.scores")?
            .iter()
            .map(|v| v.as_f64().map(|s| s as f32).context("invalid token score"))
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            scores.len() == tokens.len() && scores.iter().all(|s| s.is_finite()),
            "invalid SentencePiece scores"
        );
        let vocab: HashMap<_, _> = tokens
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        let mut bytes = [0; 256];
        for (b, id) in bytes.iter_mut().enumerate() {
            *id = *vocab
                .get(&format!("<0x{b:02X}>"))
                .context("SentencePiece byte fallback token is missing")?;
        }
        ensure!(
            g.get("tokenizer.ggml.precompiled_charsmap").is_none(),
            "custom SentencePiece normalization is not supported"
        );
        let prefix_first = g.get_str("tokenizer.ggml.metaspace_prepend_scheme") == Some("first");
        Ok(Self {
            vocab,
            scores,
            bytes,
            add_prefix: g
                .get_bool("tokenizer.ggml.add_space_prefix")
                .unwrap_or(true),
            prefix_first,
        })
    }

    pub fn encode(&self, text: &str, prefix: bool, output: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut text = text.replace(' ', "▁");
        if self.add_prefix && prefix && (!self.prefix_first || !text.starts_with('▁')) {
            text.insert(0, '▁');
        }
        let mut symbols: Vec<_> = text
            .char_indices()
            .enumerate()
            .map(|(i, (start, c))| Symbol {
                start,
                end: start + c.len_utf8(),
                previous: i.checked_sub(1),
                next: Some(i + 1),
            })
            .collect();
        symbols.last_mut().unwrap().next = None;
        let mut queue = BinaryHeap::new();
        let enqueue =
            |left: usize, right: usize, symbols: &[Symbol], queue: &mut BinaryHeap<Merge>| {
                if let Some(&id) = self
                    .vocab
                    .get(&text[symbols[left].start..symbols[right].end])
                {
                    queue.push(Merge {
                        score: self.scores[id as usize],
                        left,
                        right,
                        end: symbols[right].end,
                    });
                }
            };
        for i in 1..symbols.len() {
            enqueue(i - 1, i, &symbols, &mut queue);
        }
        while let Some(merge) = queue.pop() {
            let (left, right) = (symbols[merge.left], symbols[merge.right]);
            if left.start == left.end
                || left.next != Some(merge.right)
                || left.end != right.start
                || right.end != merge.end
                || right.start == right.end
            {
                continue;
            }
            symbols[merge.left].end = right.end;
            symbols[merge.left].next = right.next;
            symbols[merge.right].start = right.end;
            if let Some(next) = right.next {
                symbols[next].previous = Some(merge.left);
            }
            if let Some(previous) = left.previous {
                enqueue(previous, merge.left, &symbols, &mut queue);
            }
            if let Some(next) = right.next {
                enqueue(merge.left, next, &symbols, &mut queue);
            }
        }
        let mut index = Some(0);
        while let Some(i) = index {
            let symbol = symbols[i];
            let piece = &text[symbol.start..symbol.end];
            if let Some(&id) = self.vocab.get(piece) {
                output.push(id);
            } else {
                output.extend(piece.bytes().map(|b| self.bytes[b as usize]));
            }
            index = symbol.next;
        }
    }
}
