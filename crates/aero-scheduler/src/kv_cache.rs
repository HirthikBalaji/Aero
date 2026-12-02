use std::collections::{HashMap, VecDeque};

/// Prefix-aware paged KV-cache tracker with LRU eviction under a memory budget.
pub struct PrefixKvCache {
    budget_mb: f64,
    used_mb: f64,
    entries: HashMap<String, (usize, f64)>, // key -> (tokens, size_mb)
    lru_order: VecDeque<String>,
    pub evictions: usize,
}

impl PrefixKvCache {
    pub fn new(budget_mb: f64) -> Self {
        Self {
            budget_mb: budget_mb.max(32.0),
            used_mb: 0.0,
            entries: HashMap::new(),
            lru_order: VecDeque::new(),
            evictions: 0,
        }
    }

    pub fn used_mb(&self) -> f64 {
        self.used_mb
    }

    pub fn pressure_ratio(&self) -> f64 {
        (self.used_mb / self.budget_mb).clamp(0.0, 1.5)
    }

    /// Look up and insert a prefix key. Returns number of prompt tokens reused from cache.
    pub fn access_or_insert(
        &mut self,
        prefix_key: Option<&str>,
        shared_prefix_tokens: usize,
        kv_bytes_per_token: f64,
        enabled: bool,
    ) -> usize {
        if !enabled {
            return 0;
        }
        let Some(key) = prefix_key else {
            return 0;
        };
        if shared_prefix_tokens == 0 {
            return 0;
        }

        if let Some(&(cached_tokens, _)) = self.entries.get(key) {
            // Touch LRU
            self.lru_order.retain(|k| k != key);
            self.lru_order.push_back(key.to_string());
            return cached_tokens.min(shared_prefix_tokens);
        }

        let entry_mb = ((shared_prefix_tokens as f64) * kv_bytes_per_token) / (1024.0 * 1024.0);
        if entry_mb > self.budget_mb * 0.6 {
            return 0;
        }

        while self.used_mb + entry_mb > self.budget_mb {
            if let Some(oldest) = self.lru_order.pop_front() {
                if let Some((_, sz)) = self.entries.remove(&oldest) {
                    self.used_mb = (self.used_mb - sz).max(0.0);
                    self.evictions += 1;
                }
            } else {
                break;
            }
        }

        self.entries
            .insert(key.to_string(), (shared_prefix_tokens, entry_mb));
        self.lru_order.push_back(key.to_string());
        self.used_mb += entry_mb;
        0 // First miss populates cache for subsequent hits
    }
}
