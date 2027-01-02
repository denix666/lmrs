//! Bounded, sharded cache for exact BPE pieces. Eviction never changes encoding.
use serde::Serialize;
use std::{
    collections::{HashMap, VecDeque, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    sync::{Arc, Mutex},
};

const SHARDS: usize = 16;
pub(crate) const BUDGET: usize = 16 * 1024 * 1024;
const MAX_PIECE_BYTES: usize = 4096;

struct Entry {
    tokens: Arc<[u32]>,
    bytes: usize,
}
#[derive(Default)]
struct Shard {
    entries: HashMap<String, Entry>,
    order: VecDeque<String>,
    bytes: usize,
    hits: u64,
    misses: u64,
}

pub struct TokenCache {
    shards: [Mutex<Shard>; SHARDS],
    per_shard: usize,
}

#[derive(Default, Serialize)]
pub struct CacheStats {
    pub entries: usize,
    pub estimated_bytes: usize,
    pub budget_bytes: usize,
    pub hits: u64,
    pub misses: u64,
}

impl Default for TokenCache {
    fn default() -> Self {
        Self::new(BUDGET)
    }
}

impl TokenCache {
    fn new(budget: usize) -> Self {
        Self {
            shards: std::array::from_fn(|_| Mutex::new(Shard::default())),
            per_shard: budget / SHARDS,
        }
    }
    fn shard(&self, text: &str) -> &Mutex<Shard> {
        let mut hash = DefaultHasher::new();
        text.hash(&mut hash);
        &self.shards[hash.finish() as usize % SHARDS]
    }
    pub fn get(&self, text: &str) -> Option<Arc<[u32]>> {
        if text.len() > MAX_PIECE_BYTES {
            return None;
        }
        let mut shard = self.shard(text).lock().unwrap_or_else(|e| e.into_inner());
        let tokens = shard.entries.get(text).map(|entry| entry.tokens.clone());
        if tokens.is_some() {
            shard.hits += 1;
        } else {
            shard.misses += 1;
        }
        tokens
    }
    pub fn insert(&self, text: &str, tokens: Vec<u32>) {
        if text.len() > MAX_PIECE_BYTES {
            return;
        }
        // Account for two owned keys, the token array and conservative map/queue
        // overhead. Large pieces do not evict the useful short-piece working set.
        let bytes = text
            .len()
            .saturating_mul(2)
            .saturating_add(tokens.len().saturating_mul(4))
            .saturating_add(192);
        if bytes > self.per_shard {
            return;
        }
        let mut shard = self.shard(text).lock().unwrap_or_else(|e| e.into_inner());
        if shard.entries.contains_key(text) {
            return;
        }
        while shard.bytes + bytes > self.per_shard {
            let Some(key) = shard.order.pop_front() else {
                break;
            };
            if let Some(entry) = shard.entries.remove(&key) {
                shard.bytes -= entry.bytes;
            }
        }
        shard.bytes += bytes;
        shard.order.push_back(text.to_owned());
        shard.entries.insert(
            text.to_owned(),
            Entry {
                tokens: tokens.into(),
                bytes,
            },
        );
    }
    pub fn stats(&self) -> CacheStats {
        let mut result = CacheStats {
            budget_bytes: self.per_shard * SHARDS,
            ..Default::default()
        };
        for shard in &self.shards {
            let shard = shard.lock().unwrap_or_else(|e| e.into_inner());
            result.entries += shard.entries.len();
            result.estimated_bytes += shard.bytes;
            result.hits += shard.hits;
            result.misses += shard.misses;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn churn_stays_bounded_and_borrowed_tokens_survive_eviction() {
        let cache = TokenCache::new(8192);
        cache.insert("retained", vec![1, 2, 3]);
        let retained = cache.get("retained").unwrap();
        for i in 0..5000 {
            cache.insert(&format!("piece-{i}"), vec![i]);
        }
        assert!(cache.stats().estimated_bytes <= 8192);
        assert_eq!(&*retained, &[1, 2, 3]);
        let before = cache.stats().estimated_bytes;
        cache.insert(&"x".repeat(MAX_PIECE_BYTES + 1), vec![0; 10000]);
        assert_eq!(cache.stats().estimated_bytes, before);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for i in 0..1000 {
                        cache.insert("shared", vec![7, 8]);
                        if let Some(ids) = cache.get("shared") {
                            assert_eq!(&*ids, &[7, 8]);
                        }
                        cache.insert(&format!("other-{i}"), vec![i]);
                    }
                });
            }
        });
        assert!(cache.stats().estimated_bytes <= 8192);
    }
}
