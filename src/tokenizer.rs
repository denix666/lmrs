use crate::gguf::Gguf;
use anyhow::{Context, Result, ensure};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::LazyLock;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

/// GGUF tokenization for Qwen/MiniCPM5 byte BPE, Mistral SentencePiece BPE and Tekken.
pub struct Tokenizer {
    qwen35: bool,
    tekken: bool,
    sentencepiece: Option<crate::sentencepiece::SentencePiece>,
    protocol: crate::protocol::Protocol,
    direct_tokens: HashMap<Vec<u8>, u32>,
    token_bytes: Vec<Vec<u8>>,
    token_type: Vec<i32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    specials: Vec<(String, u32)>,
    byte_token_ids: [u32; 256],
    bos_id: Option<u32>,
    eos_ids: Vec<u32>,
    add_bos: bool,
    cache: crate::token_cache::TokenCache,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let minicpm5 = crate::minicpm5::is_model(g);
        let model = g.get_str("tokenizer.ggml.model").unwrap_or("");
        ensure!(
            matches!(model, "gpt2" | "llama"),
            "unsupported tokenizer model {model:?}; supported: GPT-2/Tekken BPE and SentencePiece BPE"
        );
        let tekken = g.get_str("tokenizer.ggml.pre") == Some("tekken");
        let tokens = g
            .get_strings("tokenizer.ggml.tokens")
            .context("missing tokenizer.ggml.tokens")?;
        let token_type = g
            .get_i64s("tokenizer.ggml.token_type")
            .map(|v| v.into_iter().map(|x| x as i32).collect::<Vec<_>>())
            .unwrap_or_else(|| vec![1; tokens.len()]);
        ensure!(
            token_type.len() == tokens.len(),
            "token_type/tokens length mismatch in GGUF"
        );
        let sentencepiece = (model == "llama")
            .then(|| crate::sentencepiece::SentencePiece::from_gguf(g, &tokens))
            .transpose()?;
        let raw_merges = if sentencepiece.is_some() {
            Vec::new()
        } else {
            g.get_strings("tokenizer.ggml.merges")
                .context("missing tokenizer.ggml.merges")?
        };

        let (byte_to_unicode, unicode_to_byte) = build_byte_unicode_tables();
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (id, tok) in tokens.iter().enumerate() {
            token_to_id.insert(tok.clone(), id as u32);
        }
        // Byte-level decoding table for each token id.
        let mut token_bytes = Vec::with_capacity(tokens.len());
        for (i, tok) in tokens.iter().enumerate() {
            let ty = token_type[i];
            let bytes = if minicpm5 && crate::minicpm5::output_token(tok) {
                tok.as_bytes().to_vec()
            } else if matches!(g.arch(), "llama" | "mistral3")
                && matches!(tok.as_str(), "[TOOL_CALLS]" | "[ARGS]" | "[CALL_ID]")
            {
                tok.as_bytes().to_vec()
            } else if ty == 3 || ty == 5 {
                // CONTROL and UNUSED tokens are not part of decoded text.
                Vec::new()
            } else if sentencepiece.is_some() && ty == 6 {
                let byte = tok
                    .strip_prefix("<0x")
                    .and_then(|s| s.strip_suffix('>'))
                    .and_then(|s| u8::from_str_radix(s, 16).ok())
                    .context("invalid SentencePiece byte token")?;
                vec![byte]
            } else if sentencepiece.is_some() {
                tok.replace('▁', " ").into_bytes()
            } else if ty == 1 {
                // Normal BPE token: stored in GPT-2 unicode byte encoding.
                let mut out = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = unicode_to_byte.get(&ch) {
                        out.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                out
            } else {
                // USER_DEFINED specials (e.g. <tool_call>) are stored literally.
                tok.as_bytes().to_vec()
            };
            token_bytes.push(bytes);
        }

        // Merge table keyed by the ids of the two tokens being merged.
        // Value: (rank, resulting token id).
        let mut merges = HashMap::with_capacity(raw_merges.len());
        for (rank, merge) in raw_merges.iter().enumerate() {
            let Some((a, b)) = merge.split_once(' ') else {
                continue;
            };
            let Some(&ida) = token_to_id.get(a) else {
                continue;
            };
            let Some(&idb) = token_to_id.get(b) else {
                continue;
            };
            let merged = format!("{a}{b}");
            let Some(&idm) = token_to_id.get(&merged) else {
                continue;
            };
            merges.entry((ida, idb)).or_insert((rank as u32, idm));
        }

        // Special tokens: CONTROL (3) and USER_DEFINED (4). Exclude UNUSED (5).
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, _)| matches!(token_type[*i], 3 | 4))
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        // Longest match first.
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut byte_token_ids = [0u32; 256];
        let mut missing_bytes = Vec::new();
        for b in 0..if sentencepiece.is_none() { 256 } else { 0 } {
            let s = byte_to_unicode[b].to_string();
            match token_to_id.get(&s) {
                Some(&id) => byte_token_ids[b] = id,
                None => missing_bytes.push(b),
            }
        }
        ensure!(
            missing_bytes.is_empty(),
            "tokenizer vocabulary is missing single-byte tokens ({} missing)",
            missing_bytes.len()
        );

        let bos_id = g.get_u32("tokenizer.ggml.bos_token_id");
        let add_bos = g
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(model == "llama" || tekken);
        ensure!(
            !add_bos || bos_id.is_some_and(|id| (id as usize) < tokens.len()),
            "invalid or missing BOS token"
        );

        let mut eos_ids = Vec::new();
        if let Some(v) = g.get("tokenizer.ggml.eos_token_id") {
            if let Some(id) = v.as_u64() {
                eos_ids.push(id as u32);
            } else if let Some(arr) = v.as_u64s() {
                eos_ids.extend(arr.into_iter().map(|x| x as u32));
            }
        }
        // Qwen3 stops on <|im_end|> and <|endoftext|>.
        for name in if minicpm5 {
            &["</s>", "<|im_end|>"][..]
        } else if matches!(g.arch(), "llama" | "mistral3") {
            &[][..]
        } else {
            &["<|im_end|>", "<|endoftext|>"][..]
        } {
            if let Some(&id) = token_to_id.get(*name) {
                if !eos_ids.contains(&id) {
                    eos_ids.push(id);
                }
            }
        }

        let protocol = if minicpm5 {
            ensure!(
                model == "gpt2" && !add_bos,
                "MiniCPM5 requires byte BPE and explicit template BOS"
            );
            ensure!(
                bos_id == token_to_id.get("<s>").copied(),
                "MiniCPM5 BOS metadata does not match its template"
            );
            for token in [
                "<s>",
                "</s>",
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
                "<function",
                "</function>",
                "<param",
                "</param>",
            ] {
                ensure!(
                    token_to_id.contains_key(token),
                    "missing MiniCPM5 token {token}"
                );
            }
            crate::protocol::Protocol::MiniCpm5
        } else {
            let format = crate::mistral::Format::from_gguf(g, &token_to_id)?;
            crate::protocol::Protocol::from_architecture(g.arch(), format)?
        };
        let direct_tokens = if tekken {
            token_bytes
                .iter()
                .enumerate()
                .filter(|(i, _)| token_type[*i] == 1)
                .map(|(i, bytes)| (bytes.clone(), i as u32))
                .collect()
        } else {
            HashMap::new()
        };
        Ok(Self {
            qwen35: g.get_str("tokenizer.ggml.pre") == Some("qwen35"),
            tekken,
            sentencepiece,
            protocol,
            direct_tokens,
            token_bytes,
            token_type,
            merges,
            specials,
            byte_token_ids,
            bos_id,
            eos_ids,
            add_bos,
            cache: crate::token_cache::TokenCache::default(),
        })
    }

    pub fn eos_ids(&self) -> &[u32] {
        &self.eos_ids
    }
    #[cfg(test)]
    pub fn mistral_format(&self) -> Option<crate::mistral::Format> {
        self.protocol.mistral_format()
    }
    pub fn protocol(&self) -> crate::protocol::Protocol {
        self.protocol
    }
    pub fn cache_stats(&self) -> crate::token_cache::CacheStats {
        self.cache.stats()
    }
    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }
    pub fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }
    pub fn token_type(&self, id: u32) -> i32 {
        self.token_type.get(id as usize).copied().unwrap_or(1)
    }
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.token_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Encode text, recognizing special tokens (e.g. `<|im_start|>`, `<tool_call>`, ` thinking`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let normalized_storage;
        let text = if text.is_ascii()
            || self.tekken
            || self.sentencepiece.is_some()
            || self.protocol == crate::protocol::Protocol::MiniCpm5
        {
            text
        } else {
            normalized_storage = text.nfc().collect::<String>();
            normalized_storage.as_str()
        };
        let mut ids = Vec::new();
        if self.add_bos {
            if let Some(bos) = self.bos_id {
                ids.push(bos);
            }
        }
        let mut normal_start = 0usize;
        let mut pos = 0usize;
        let mut prefix = true;
        while pos < text.len() {
            let Some(relative) = text.as_bytes()[pos..]
                .iter()
                .position(|&byte| byte == b'<' || byte == b'[')
            else {
                break;
            };
            pos += relative;
            if let Some((sp, id)) = self.match_special(&text[pos..]) {
                if normal_start < pos {
                    self.encode_fragment(&text[normal_start..pos], prefix, &mut ids);
                }
                ids.push(id);
                prefix = self.sentencepiece.as_ref().is_some_and(|s| !s.prefix_first);
                pos += sp.len();
                normal_start = pos;
            } else {
                pos += 1;
            }
        }
        if normal_start < text.len() {
            self.encode_fragment(&text[normal_start..], prefix, &mut ids);
        }
        ids
    }

    fn match_special<'a>(&'a self, rest: &str) -> Option<(&'a str, u32)> {
        let first = rest.chars().next()?;
        // Most specials start with '<' or '['; this check avoids scanning for prose.
        if first != '<' && first != '[' {
            return None;
        }
        for (sp, id) in &self.specials {
            if rest.starts_with(sp.as_str()) {
                return Some((sp.as_str(), *id));
            }
        }
        None
    }

    fn encode_fragment(&self, text: &str, prefix: bool, out: &mut Vec<u32>) {
        if let Some(spm) = &self.sentencepiece {
            spm.encode(text, prefix, out);
            return;
        }
        let pieces = if self.protocol == crate::protocol::Protocol::MiniCpm5 {
            pretokenize_minicpm5(text)
        } else if self.tekken {
            pretokenize_tekken(text)
        } else {
            pretokenize(text, self.qwen35)
        };
        for piece in pieces {
            if let Some(ids) = self.cache.get(piece) {
                out.extend_from_slice(&ids);
                continue;
            }
            let ids = self.bpe(piece);
            out.extend_from_slice(&ids);
            self.cache.insert(piece, ids);
        }
    }

    #[inline]
    fn bpe(&self, piece: &str) -> Vec<u32> {
        if let Some(&id) = self.direct_tokens.get(piece.as_bytes()) {
            return vec![id];
        }
        if piece.len() >= 64 && piece.len() < u32::MAX as usize {
            return self.bpe_heap(piece);
        }
        self.bpe_small(piece)
    }

    fn bpe_small(&self, piece: &str) -> Vec<u32> {
        let mut parts: Vec<u32> = piece
            .bytes()
            .map(|b| self.byte_token_ids[b as usize])
            .collect();
        while parts.len() > 1 {
            let mut best: Option<(u32, usize)> = None; // (rank, index)
            for i in 0..parts.len() - 1 {
                if let Some(&(rank, _)) = self.merges.get(&(parts[i], parts[i + 1])) {
                    if best.map_or(true, |(br, _)| rank < br) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, idx)) = best else { break };
            let pair = (parts[idx], parts[idx + 1]);
            let (_, merged_id) = self.merges[&pair];
            let mut next = Vec::with_capacity(parts.len());
            let mut i = 0usize;
            while i < parts.len() {
                if i + 1 < parts.len() && parts[i] == pair.0 && parts[i + 1] == pair.1 {
                    next.push(merged_id);
                    i += 2;
                } else {
                    next.push(parts[i]);
                    i += 1;
                }
            }
            parts = next;
        }
        parts
    }

    #[inline(never)]
    fn bpe_heap(&self, piece: &str) -> Vec<u32> {
        const NONE: u32 = u32::MAX;
        struct Symbol {
            token: u32,
            previous: u32,
            next: u32,
        }
        #[derive(PartialEq, Eq, PartialOrd, Ord)]
        struct Merge {
            rank: u32,
            left: u32,
            right: u32,
            left_token: u32,
            right_token: u32,
            merged: u32,
        }
        let mut symbols = piece
            .bytes()
            .enumerate()
            .map(|(i, byte)| Symbol {
                token: self.byte_token_ids[byte as usize],
                previous: if i == 0 { NONE } else { i as u32 - 1 },
                next: if i + 1 == piece.len() {
                    NONE
                } else {
                    i as u32 + 1
                },
            })
            .collect::<Vec<_>>();
        let candidate = |left: u32, right: u32, symbols: &[Symbol]| {
            let pair = (symbols[left as usize].token, symbols[right as usize].token);
            self.merges.get(&pair).map(|&(rank, merged)| Merge {
                rank,
                left,
                right,
                left_token: pair.0,
                right_token: pair.1,
                merged,
            })
        };
        let valid = |merge: &Merge, symbols: &[Symbol]| {
            let left = &symbols[merge.left as usize];
            let right = &symbols[merge.right as usize];
            left.token == merge.left_token
                && right.token == merge.right_token
                && left.next == merge.right
        };
        let mut queue = BinaryHeap::new();
        for i in 1..symbols.len() {
            if let Some(merge) = candidate(i as u32 - 1, i as u32, &symbols) {
                queue.push(Reverse(merge));
            }
        }
        let mut pending = Vec::new();
        let mut remaining = symbols.len();
        while let Some(Reverse(first)) = queue.pop() {
            if !valid(&first, &symbols) {
                continue;
            }
            let rank = first.rank;
            let mut current = Some(first);
            // Merge every occurrence of the selected pair, left to right, before
            // exposing new neighbors. This also preserves non-topological tables.
            while let Some(merge) = current.take() {
                if valid(&merge, &symbols) {
                    let previous = symbols[merge.left as usize].previous;
                    let next = symbols[merge.right as usize].next;
                    symbols[merge.left as usize].token = merge.merged;
                    symbols[merge.left as usize].next = next;
                    symbols[merge.right as usize].token = NONE;
                    if next != NONE {
                        symbols[next as usize].previous = merge.left;
                    }
                    remaining -= 1;
                    if previous != NONE {
                        if let Some(new) = candidate(previous, merge.left, &symbols) {
                            pending.push(new);
                        }
                    }
                    if next != NONE {
                        if let Some(new) = candidate(merge.left, next, &symbols) {
                            pending.push(new);
                        }
                    }
                }
                if queue.peek().is_some_and(|Reverse(next)| next.rank == rank) {
                    current = queue.pop().map(|Reverse(merge)| merge);
                }
            }
            queue.extend(pending.drain(..).map(Reverse));
        }
        drop(queue);
        drop(pending);
        let mut result = Vec::with_capacity(remaining);
        let mut next = 0u32;
        while next != NONE {
            let symbol = &symbols[next as usize];
            result.push(symbol.token);
            next = symbol.next;
        }
        result
    }

    /// Decode ids to a lossy UTF-8 string.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id));
        }
        if self.sentencepiece.as_ref().is_some_and(|s| s.add_prefix) && bytes.first() == Some(&b' ')
        {
            bytes.remove(0);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode a token given previous undecoded bytes (for streaming), returning bytes.
    pub fn token_to_bytes(&self, id: u32) -> &[u8] {
        self.token_bytes(id)
    }
}

fn pretokenize_minicpm5(text: &str) -> Vec<&str> {
    // The official tokenizer isolates Unicode number groups of 1..3 first,
    // then applies its word/punctuation expression to the remaining segments.
    let mut pieces = Vec::new();
    let mut start = 0;
    let mut digits = 0;
    let mut digit_start = 0;
    for (index, ch) in text.char_indices() {
        if is_n(ch) {
            if digits == 0 {
                pieces.extend(pretokenize(&text[start..index], false));
                digit_start = index;
            }
            digits += 1;
            if digits == 3 {
                start = index + ch.len_utf8();
                pieces.push(&text[digit_start..start]);
                digits = 0;
            }
        } else if digits > 0 {
            pieces.push(&text[digit_start..index]);
            start = index;
            digits = 0;
        }
    }
    if digits > 0 {
        pieces.push(&text[digit_start..]);
    } else {
        pieces.extend(pretokenize(&text[start..], false));
    }
    pieces
}

fn pretokenize_tekken(text: &str) -> Vec<&str> {
    // The official Tekken pattern, with its trailing-whitespace lookahead
    // handled below so the linear-time regex engine can be used.
    static PATTERN: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(concat!(
            r"\A(?:[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|",
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|",
            r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+)"
        ))
        .expect("valid Tekken pattern")
    });
    let mut pieces = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let rest = &text[pos..];
        let end = PATTERN.find(rest).map_or_else(
            || {
                let end = rest
                    .char_indices()
                    .take_while(|(_, c)| c.is_whitespace())
                    .map(|(i, c)| i + c.len_utf8())
                    .last()
                    .unwrap_or(0);
                if end == 0 {
                    return rest.chars().next().unwrap().len_utf8();
                }
                if end < rest.len() {
                    let last = rest[..end].char_indices().next_back().unwrap().0;
                    if last > 0 {
                        return last;
                    }
                }
                end
            },
            |m| m.end(),
        );
        pieces.push(&rest[..end]);
        pos += end;
    }
    pieces
}

#[cfg(test)]
mod mistral_tests {
    use super::*;
    use crate::{gguf::MetaValue as V, mistral::Format, test_fixture};

    #[test]
    fn sentencepiece_merge_scores_spaces_and_utf8_fallback() {
        let mut meta = test_fixture::mistral_tokenizer(Format::ToolsJson);
        meta.push(("tokenizer.ggml.add_space_prefix".into(), V::Bool(false)));
        let path = test_fixture::write_gguf(meta.clone(), vec![]);
        let tok = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
        assert_eq!(&tok.encode("abc")[1..], &[260, 259]);
        assert_eq!(tok.decode(&tok.encode("a\u{301}\t\n😀")), "a\u{301}\t\n😀");
        let scores = &mut meta
            .iter_mut()
            .find(|(k, _)| k == "tokenizer.ggml.scores")
            .unwrap()
            .1;
        let V::Array(scores) = scores else {
            unreachable!()
        };
        scores[261] = V::F32(1.0);
        let path = test_fixture::write_gguf(meta, vec![]);
        let tok = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
        assert_eq!(&tok.encode("abc")[1..], &[257, 261]);
        let path =
            test_fixture::write_gguf(test_fixture::mistral_tokenizer(Format::ToolsJson), vec![]);
        let tok = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
        for text in ["abc", " abc", "  abc", "\nabc", "αβ", "e\u{301}"] {
            assert_eq!(tok.decode(&tok.encode(text)), text);
        }
    }

    #[test]
    fn tekken_preserves_unicode_and_uses_its_own_word_boundaries() {
        assert_eq!(
            pretokenize_tekken("camelCase e\u{301} Z\u{308} 123!\n/"),
            vec![
                "camel",
                "Case",
                " e\u{301}",
                " Z\u{308}",
                " ",
                "1",
                "2",
                "3",
                "!\n/"
            ]
        );
        let path =
            test_fixture::write_gguf(test_fixture::mistral_tokenizer(Format::Tekken), vec![]);
        let tok = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
        let text = "e\u{301} é Привет 中文 😀\t\n";
        assert_eq!(tok.decode(&tok.encode(text)), text);
        assert_ne!(tok.encode("e\u{301}"), tok.encode("é"));
        let text = "[TOOL_CALLS]weather[ARGS]{}";
        assert_eq!(tok.decode(&tok.encode(text)), text);
    }

    #[test]
    #[ignore = "requires external GGUF tokenizer metadata and reference vectors"]
    fn mistral_tokenizers_match_external_references() {
        let file = std::env::var("LMRS_MISTRAL_TOKEN_VECTORS").unwrap();
        let models: serde_json::Value =
            serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
        for model in models.as_array().unwrap() {
            let g = Gguf::open(std::path::Path::new(model["gguf"].as_str().unwrap())).unwrap();
            let tok = Tokenizer::from_gguf(&g).unwrap();
            for case in model["cases"].as_array().unwrap() {
                let text = case["text"].as_str().unwrap();
                let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
                assert_eq!(tok.encode(text), expected, "{}: {text:?}", model["name"]);
            }
        }
    }
}

/// Streaming byte-to-UTF-8 decoder that keeps incomplete UTF-8 sequences pending.
pub struct ByteDecoder {
    pending: Vec<u8>,
}

impl ByteDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        // SAFETY: from_utf8 reported the prefix as valid UTF-8.
                        out.push_str(unsafe {
                            std::str::from_utf8_unchecked(&self.pending[..valid])
                        });
                        self.pending.drain(..valid);
                    }
                    if err.error_len().is_none() {
                        // Incomplete sequence at the end; wait for more bytes.
                        break;
                    } else {
                        // Invalid byte in the middle: emit replacement and continue.
                        out.push('\u{FFFD}');
                        self.pending.remove(0);
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

fn build_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_unicode = ['\0'; 256];
    let mut unicode_to_byte = HashMap::with_capacity(256);
    let mut is_direct = [false; 256];
    let ranges = [(33u8..=126u8), (161u8..=172u8), (174u8..=255u8)];
    for range in ranges {
        for b in range {
            is_direct[b as usize] = true;
        }
    }
    let mut next_cp = 256u32;
    for b in 0..=255usize {
        let cp = if is_direct[b] {
            b as u32
        } else {
            let cp = next_cp;
            next_cp += 1;
            cp
        };
        let ch = char::from_u32(cp).unwrap();
        byte_to_unicode[b] = ch;
        unicode_to_byte.insert(ch, b as u8);
    }
    (byte_to_unicode, unicode_to_byte)
}

#[cfg(test)]
pub(crate) fn fixture_byte_tokens() -> Vec<String> {
    build_byte_unicode_tables()
        .0
        .iter()
        .map(char::to_string)
        .collect()
}

/// Qwen3 pre-tokenization matching the official tokenizer regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// implemented manually to preserve leftmost-first, greedy semantics without
/// external regex dependencies.
fn pretokenize(text: &str, qwen35: bool) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let len = text.len();
    while pos < len {
        let rest = &text[pos..];
        let m = match_piece(rest, qwen35);
        debug_assert!(m > 0);
        if m == 0 {
            // Should be unreachable; advance by one scalar to guarantee progress.
            let ch_len = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            out.push(&rest[..ch_len]);
            pos += ch_len;
        } else {
            out.push(&rest[..m]);
            pos += m;
        }
    }
    out
}

#[inline]
fn is_l(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

#[inline]
fn is_n(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

fn is_m(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

#[inline]
fn is_ws(c: char) -> bool {
    c.is_whitespace()
}

#[inline]
fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Length in bytes of the regex match anchored at the start of `s`.
fn match_piece(s: &str, qwen35: bool) -> usize {
    let bytes = s.as_bytes();

    // 1) (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if bytes[0] == b'\'' {
        let mut chars = s[1..].chars();
        if let Some(c1) = chars.next() {
            let l1 = c1.to_ascii_lowercase();
            if matches!(l1, 's' | 't' | 'm' | 'd') {
                return 1 + c1.len_utf8();
            }
            if matches!(l1, 'r' | 'v' | 'l') {
                if let Some(c2) = chars.next() {
                    let l2 = c2.to_ascii_lowercase();
                    if (l1 == 'l' && l2 == 'l') || (l1 != 'l' && l2 == 'e') {
                        return 1 + c1.len_utf8() + c2.len_utf8();
                    }
                }
            }
        }
    }

    let first = s.chars().next().unwrap();

    // 2) [^\r\n\p{L}\p{N}]?\p{L}+
    {
        let mut idx = 0usize;
        let mut ok = true;
        if !is_l(first) {
            if is_crlf(first) || is_n(first) {
                ok = false;
            } else {
                idx = first.len_utf8();
            }
        }
        if ok {
            let mut consumed_letters = 0usize;
            let mut end = idx;
            for ch in s[idx..].chars() {
                if is_l(ch) || (qwen35 && is_m(ch)) {
                    end += ch.len_utf8();
                    consumed_letters += 1;
                } else {
                    break;
                }
            }
            if consumed_letters > 0 {
                return end;
            }
            // Qwen3.5 adds marks to the word class. Backtrack the optional
            // prefix when the first mark is the only word character.
            if qwen35 && is_m(first) {
                return first.len_utf8();
            }
        }
    }

    // 3) \p{N}
    if is_n(first) {
        return first.len_utf8();
    }

    // 4) ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    {
        let mut idx = 0usize;
        if first == ' ' {
            idx = 1;
        }
        let mut end = idx;
        let mut count = 0usize;
        for ch in s[idx..].chars() {
            if is_ws(ch) || is_l(ch) || is_n(ch) || (qwen35 && is_m(ch)) {
                break;
            }
            end += ch.len_utf8();
            count += 1;
        }
        if count > 0 {
            for ch in s[end..].chars() {
                if is_crlf(ch) {
                    end += ch.len_utf8();
                } else {
                    break;
                }
            }
            return end;
        }
        // If the optional space was consumed but no punctuation followed, the
        // alternative fails as a whole; fall through.
    }

    // 5) \s*[\r\n]+
    if is_ws(first) {
        let mut run_end = 0usize;
        let mut rightmost_newline: Option<(usize, usize)> = None;
        for (off, ch) in s.char_indices() {
            if is_ws(ch) {
                run_end = off + ch.len_utf8();
                if is_crlf(ch) {
                    rightmost_newline = Some((off, ch.len_utf8()));
                }
            } else {
                break;
            }
        }
        if let Some((off, ch_len)) = rightmost_newline {
            let _ = run_end;
            return off + ch_len;
        }

        // 6) \s+(?!\S)
        let run = &s[..run_end];
        if run_end == len_bytes(s) {
            return run_end;
        }
        let last_char_start = run.char_indices().next_back().map(|(i, _)| i).unwrap_or(0);
        if last_char_start > 0 {
            return last_char_start;
        }

        // 7) \s+
        return run_end;
    }

    0
}

#[inline]
fn len_bytes(s: &str) -> usize {
    s.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_bpe(tokenizer: &Tokenizer, piece: &str) -> Vec<u32> {
        if let Some(&id) = tokenizer.direct_tokens.get(piece.as_bytes()) {
            return vec![id];
        }
        let mut parts = piece
            .bytes()
            .map(|byte| tokenizer.byte_token_ids[byte as usize])
            .collect::<Vec<_>>();
        while parts.len() > 1 {
            let mut best = None;
            for i in 0..parts.len() - 1 {
                if let Some(&(rank, _)) = tokenizer.merges.get(&(parts[i], parts[i + 1])) {
                    if best.is_none_or(|(previous, _)| rank < previous) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, index)) = best else {
                break;
            };
            let pair = (parts[index], parts[index + 1]);
            let merged = tokenizer.merges[&pair].1;
            let mut next = Vec::with_capacity(parts.len());
            let mut i = 0;
            while i < parts.len() {
                if i + 1 < parts.len() && (parts[i], parts[i + 1]) == pair {
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(parts[i]);
                    i += 1;
                }
            }
            parts = next;
        }
        parts
    }

    #[test]
    fn heap_and_short_bpe_preserve_rank_rounds_and_overlapping_pairs() {
        let path = crate::test_fixture::hybrid_dense_model(false);
        let mut tokenizer = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
        let mut words = std::collections::BTreeMap::new();
        for byte in b"abc" {
            words.insert(vec![*byte], tokenizer.byte_token_ids[*byte as usize]);
        }
        let mut id = tokenizer.vocab_size() as u32;
        for len in 2..=5 {
            for n in 0..3usize.pow(len) {
                let mut value = n;
                let word = (0..len)
                    .map(|_| {
                        let byte = b"abc"[value % 3];
                        value /= 3;
                        byte
                    })
                    .collect::<Vec<_>>();
                words.insert(word, id);
                id += 1;
            }
        }
        let mut pairs = Vec::new();
        for (word, &id) in &words {
            for split in 1..word.len() {
                pairs.push(((words[&word[..split]], words[&word[split..]]), id));
            }
        }
        for scrambled in [false, true] {
            tokenizer.merges.clear();
            for (i, (pair, id)) in pairs.iter().enumerate() {
                let rank = if scrambled {
                    (i * 7919 % 104729) as u32
                } else {
                    i as u32
                };
                tokenizer.merges.insert(*pair, (rank, *id));
            }
            for length in [1, 7, 63, 64, 257, 1024] {
                for piece in [
                    "a".repeat(length),
                    (0..length)
                        .map(|i| b"abc"[(i * 53 + i / 7) % 3] as char)
                        .collect::<String>(),
                ] {
                    assert_eq!(
                        tokenizer.bpe(&piece),
                        reference_bpe(&tokenizer, &piece),
                        "length={length}, scrambled={scrambled}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "release tokenizer microbenchmark; requires LMRS_TOKENIZER_MODEL"]
    fn benchmark_bpe_paths() {
        use std::{hint::black_box, time::Instant};
        let path = std::env::var("LMRS_TOKENIZER_MODEL").unwrap();
        let tokenizer =
            Tokenizer::from_gguf(&Gguf::open(std::path::Path::new(&path)).unwrap()).unwrap();
        let pieces = [
            "small_identifier".to_string(),
            "这是一个用于验证分词性能和完整性的中文示例".repeat(200),
            (0..16384)
                .map(|i| (b'a' + ((i * 7919 + i / 17) % 26) as u8) as char)
                .collect::<String>(),
        ];
        for piece in pieces {
            assert_eq!(reference_bpe(&tokenizer, &piece), tokenizer.bpe(&piece));
            let rounds = if piece.len() < 64 { 10000 } else { 8 };
            let start = Instant::now();
            for _ in 0..rounds {
                black_box(reference_bpe(&tokenizer, black_box(&piece)));
            }
            let baseline = start.elapsed().as_secs_f64();
            let start = Instant::now();
            for _ in 0..rounds {
                black_box(tokenizer.bpe(black_box(&piece)));
            }
            let optimized = start.elapsed().as_secs_f64();
            println!(
                "BPE bytes={} baseline_us={:.2} optimized_us={:.2} speedup={:.3}",
                piece.len(),
                baseline * 1e6 / rounds as f64,
                optimized * 1e6 / rounds as f64,
                baseline / optimized
            );
        }
    }
    #[test]
    #[ignore = "requires LMRS_QWEN35_REFERENCE with official tokenizer/template vectors"]
    fn official_qwen35_tokenizer_and_template_vectors() {
        let root = std::path::PathBuf::from(std::env::var("LMRS_QWEN35_REFERENCE").unwrap());
        let gguf = Gguf::open(&root.join("tokenizer-only.gguf")).unwrap();
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        let vectors: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("vectors.json")).unwrap()).unwrap();
        for case in vectors["texts"].as_array().unwrap() {
            let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(
                tokenizer.encode(case["text"].as_str().unwrap()),
                expected,
                "text={:?}",
                case["text"]
            );
        }
        for case in vectors["chats"].as_array().unwrap() {
            let messages: Vec<crate::chat::Message> =
                serde_json::from_value(case["messages"].clone()).unwrap();
            let tools = case["tools"].as_array().map(Vec::as_slice);
            let prompt = crate::chat::render_qwen35(
                &messages,
                tools,
                case["thinking"].as_bool().unwrap(),
                case["preserve"].as_bool().unwrap(),
            )
            .unwrap()
            .text;
            assert_eq!(prompt, case["prompt"].as_str().unwrap());
            let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(tokenizer.encode(&prompt), expected);
        }
    }
    #[test]
    fn qwen35_marks_and_unicode_categories_follow_the_model_regex() {
        assert_eq!(pretokenize("a\u{034f}ب", false), ["a", "\u{034f}ب"]);
        assert_eq!(pretokenize("a\u{034f}ب", true), ["a\u{034f}ب"]);
        assert_eq!(pretokenize(" \u{034f}7", true), [" \u{034f}", "7"]);
        assert_eq!(pretokenize("\u{034f}7", true), ["\u{034f}", "7"]);
        assert_eq!(pretokenize("ⅧⅨ", true), ["Ⅷ", "Ⅸ"]);
        assert_eq!(pretokenize("ⒶⒷx", true), ["ⒶⒷ", "x"]);
        assert_eq!(
            pretokenize("we're 123\r\n", true),
            ["we", "'re", " ", "1", "2", "3", "\r\n"]
        );
    }
}
