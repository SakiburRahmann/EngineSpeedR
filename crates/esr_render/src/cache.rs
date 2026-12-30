use std::collections::{HashMap, HashSet, VecDeque};

pub const DEFAULT_INTEGRATED_BUDGET_BYTES: usize = 64 * 1024 * 1024; // 64 MB for iGPUs
pub const DEFAULT_DISCRETE_BUDGET_BYTES: usize = 256 * 1024 * 1024; // 256 MB for discrete GPUs
pub const MAX_FAILED_PATHS: usize = 256;

/// Trait abstraction so LRU eviction logic can be unit-tested without a GPU device.
pub trait ByteSized {
    fn byte_size(&self) -> usize;
}

struct CacheEntry<T> {
    value: T,
    bytes: usize,
    last_used_frame: u64,
}

/// Byte-budgeted LRU cache that never evicts entries touched in the current frame.
pub struct LruByteCache<T: ByteSized> {
    entries: HashMap<String, CacheEntry<T>>,
    used_bytes: usize,
    budget_bytes: usize,
    failed_set: HashSet<String>,
    failed_order: VecDeque<String>,
}

impl<T: ByteSized> LruByteCache<T> {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            used_bytes: 0,
            budget_bytes: budget_bytes.max(1),
            failed_set: HashSet::new(),
            failed_order: VecDeque::new(),
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    pub fn is_failed(&self, key: &str) -> bool {
        self.failed_set.contains(key)
    }

    pub fn failed_len(&self) -> usize {
        self.failed_set.len()
    }

    pub fn mark_failed(&mut self, key: String) {
        if self.failed_set.contains(&key) {
            return;
        }
        while self.failed_order.len() >= MAX_FAILED_PATHS {
            if let Some(old) = self.failed_order.pop_front() {
                self.failed_set.remove(&old);
            }
        }
        self.failed_set.insert(key.clone());
        self.failed_order.push_back(key);
    }

    pub fn get_touch(&mut self, key: &str, frame: u64) -> Option<&T> {
        let entry = self.entries.get_mut(key)?;
        entry.last_used_frame = frame;
        Some(&entry.value)
    }

    pub fn get(&self, key: &str) -> Option<&T> {
        self.entries.get(key).map(|e| &e.value)
    }

    pub fn insert(&mut self, key: String, value: T, frame: u64) {
        let bytes = value.byte_size();
        if let Some(prev) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(prev.bytes);
        }
        self.entries.insert(
            key,
            CacheEntry {
                value,
                bytes,
                last_used_frame: frame,
            },
        );
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.evict_over_budget(frame);
    }

    /// Evict oldest entries not used in `current_frame` until under budget.
    pub fn evict_over_budget(&mut self, current_frame: u64) -> usize {
        let mut evicted = 0usize;
        while self.used_bytes > self.budget_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.last_used_frame < current_frame)
                .min_by_key(|(_, e)| e.last_used_frame)
                .map(|(k, _)| k.clone());
            let Some(key) = victim else {
                break;
            };
            if let Some(old) = self.entries.remove(&key) {
                self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
                evicted += 1;
            }
        }
        evicted
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
        self.failed_set.clear();
        self.failed_order.clear();
    }
}

pub fn recommended_mesh_budget(device_type: wgpu::DeviceType) -> usize {
    match device_type {
        wgpu::DeviceType::DiscreteGpu => DEFAULT_DISCRETE_BUDGET_BYTES,
        _ => DEFAULT_INTEGRATED_BUDGET_BYTES,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyMesh(usize);
    impl ByteSized for DummyMesh {
        fn byte_size(&self) -> usize {
            self.0
        }
    }

    #[test]
    fn lru_evicts_oldest_and_respects_current_frame() {
        let mut c = LruByteCache::new(100);
        c.insert("a".into(), DummyMesh(40), 1);
        c.insert("b".into(), DummyMesh(40), 2);
        // Touch "a" on frame 3 so "b" becomes least recently used.
        assert!(c.get_touch("a", 3).is_some());
        c.insert("c".into(), DummyMesh(40), 3);
        assert!(c.contains("a"));
        assert!(c.contains("c"));
        assert!(!c.contains("b"));
        assert_eq!(c.used_bytes(), 80);

        // Two items inserted in the same frame are never evicted mid-frame.
        c.insert("d".into(), DummyMesh(50), 3);
        assert!(c.contains("a"));
        assert!(c.contains("c"));
        assert!(c.contains("d"));
        // Next frame allows eviction back under budget.
        let evicted = c.evict_over_budget(4);
        assert!(evicted >= 1);
        assert!(c.used_bytes() <= 100);
    }

    #[test]
    fn failed_cache_is_bounded() {
        let mut c: LruByteCache<DummyMesh> = LruByteCache::new(100);
        for i in 0..400 {
            c.mark_failed(format!("missing_{i}.glb"));
        }
        assert_eq!(c.failed_len(), MAX_FAILED_PATHS);
        assert!(!c.is_failed("missing_0.glb"));
        assert!(c.is_failed("missing_399.glb"));
    }
}
