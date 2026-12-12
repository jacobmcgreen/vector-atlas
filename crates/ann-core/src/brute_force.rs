use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::dataset::VectorDataset;
use crate::index::{AnnIndex, IndexStats, SearchResult};
use crate::metric::{distance, Metric};
use crate::trace::{SearchTrace, TraceStep, TraceStepKind};

const MAX_SAMPLED_EVAL_STEPS: usize = 64;

/// Wrapper for max-heap ordering on `(distance, id)` to track top-k smallest distances.
#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    distance: f32,
    id: u32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.distance.to_bits() == other.distance.to_bits()
    }
}

impl Eq for HeapEntry {}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Exact linear-scan nearest-neighbor index using SIMD distance kernels.
#[derive(Debug, Clone)]
pub struct BruteForceIndex {
    data: Vec<f32>,
    dim: usize,
    metric: Metric,
    build_time_ms: f64,
}

impl BruteForceIndex {
    /// Builds an exact brute-force index by cloning vectors from `dataset`.
    pub fn build(dataset: &VectorDataset, metric: Metric) -> Self {
        let start = Timer::now();
        let data = dataset.data.clone();
        let build_time_ms = start.elapsed_us() / 1000.0;
        Self {
            data,
            dim: dataset.dim,
            metric,
            build_time_ms,
        }
    }

    /// Builds an exact brute-force index directly from owned row-major `data`.
    pub fn from_raw(data: Vec<f32>, dim: usize, metric: Metric) -> Self {
        assert!(dim > 0, "dim must be positive");
        assert_eq!(data.len() % dim, 0, "data length must be divisible by dim");
        Self {
            data,
            dim,
            metric,
            build_time_ms: 0.0,
        }
    }

    /// Returns the measured build time in milliseconds.
    pub fn build_time_ms(&self) -> f64 {
        self.build_time_ms
    }

    /// Returns summary statistics for this index.
    pub fn stats(&self) -> IndexStats {
        IndexStats {
            name: self.name().to_string(),
            num_vectors: self.len(),
            dim: self.dim,
            memory_bytes: self.memory_bytes(),
            build_time_ms: self.build_time_ms,
        }
    }

    #[inline]
    fn vector(&self, id: usize) -> &[f32] {
        let start = id * self.dim;
        &self.data[start..start + self.dim]
    }
}

impl AnnIndex for BruteForceIndex {
    fn name(&self) -> &str {
        "brute_force"
    }

    fn metric(&self) -> Metric {
        self.metric
    }

    fn len(&self) -> usize {
        self.data.len().checked_div(self.dim).unwrap_or(0)
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.data.len() * std::mem::size_of::<f32>()
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<SearchResult> {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        let n = self.len();
        if n == 0 || k == 0 {
            return Vec::new();
        }

        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(k + 1);
        for id in 0..n {
            let d = distance(self.metric, query, self.vector(id));
            let entry = HeapEntry {
                distance: d,
                id: id as u32,
            };
            if heap.len() < k {
                heap.push(entry);
            } else if let Some(&worst) = heap.peek() {
                if entry < worst {
                    heap.pop();
                    heap.push(entry);
                }
            }
        }

        let mut results: Vec<SearchResult> = heap
            .into_iter()
            .map(|e| SearchResult {
                id: e.id,
                distance: e.distance,
            })
            .collect();
        results.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.id.cmp(&b.id))
        });
        results
    }

    fn search_with_trace(&self, query: &[f32], k: usize) -> (Vec<SearchResult>, SearchTrace) {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        let timer = Timer::now();
        let n = self.len();
        if n == 0 || k == 0 {
            return (
                Vec::new(),
                SearchTrace {
                    algorithm: "brute_force".to_string(),
                    param_label: "exact".to_string(),
                    distance_evals: 0,
                    elapsed_us: timer.elapsed_us(),
                    max_layer: 0,
                    entry_node: 0,
                    steps: Vec::new(),
                    results: Vec::new(),
                },
            );
        }

        let sample_stride = (n / MAX_SAMPLED_EVAL_STEPS).max(1);
        let mut steps = Vec::new();
        let mut step_idx = 0u32;
        let mut best_dist = f32::INFINITY;
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(k + 1);
        let mut eval_steps_emitted = 0usize;

        for id in 0..n {
            let d = distance(self.metric, query, self.vector(id));
            let improved = d < best_dist;
            if improved {
                best_dist = d;
            }

            if id == 0 {
                steps.push(TraceStep {
                    step: step_idx,
                    kind: TraceStepKind::Enter,
                    layer: 0,
                    from_node: None,
                    to_node: 0,
                    distance: d,
                    best_distance: best_dist,
                    visited_count: 1,
                });
                step_idx += 1;
            } else if (improved || id % sample_stride == 0)
                && eval_steps_emitted < MAX_SAMPLED_EVAL_STEPS
            {
                steps.push(TraceStep {
                    step: step_idx,
                    kind: TraceStepKind::Evaluate,
                    layer: 0,
                    from_node: Some((id - 1) as u32),
                    to_node: id as u32,
                    distance: d,
                    best_distance: best_dist,
                    visited_count: (id + 1) as u32,
                });
                step_idx += 1;
                eval_steps_emitted += 1;
            }

            let entry = HeapEntry {
                distance: d,
                id: id as u32,
            };
            if heap.len() < k {
                heap.push(entry);
            } else if let Some(&worst) = heap.peek() {
                if entry < worst {
                    heap.pop();
                    heap.push(entry);
                }
            }
        }

        let mut results: Vec<SearchResult> = heap
            .into_iter()
            .map(|e| SearchResult {
                id: e.id,
                distance: e.distance,
            })
            .collect();
        results.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.id.cmp(&b.id))
        });

        for res in &results {
            steps.push(TraceStep {
                step: step_idx,
                kind: TraceStepKind::Result,
                layer: 0,
                from_node: None,
                to_node: res.id,
                distance: res.distance,
                best_distance: best_dist,
                visited_count: n as u32,
            });
            step_idx += 1;
        }

        let elapsed_us = timer.elapsed_us();
        let trace = SearchTrace {
            algorithm: "brute_force".to_string(),
            param_label: "exact".to_string(),
            distance_evals: n as u32,
            elapsed_us,
            max_layer: 0,
            entry_node: 0,
            steps,
            results: results.clone(),
        };
        (results, trace)
    }
}

/// Platform-safe elapsed timer (no-op on `wasm32-unknown-unknown` where `std::time::Instant` panics).
#[derive(Debug, Clone, Copy)]
pub struct Timer {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
}

impl Timer {
    #[inline]
    pub fn now() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
        }
    }

    #[inline]
    pub fn elapsed_us(&self) -> f64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed().as_secs_f64() * 1_000_000.0
        }
        #[cfg(target_arch = "wasm32")]
        {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brute_force_returns_exact_sorted_results_and_compact_trace() {
        let ds = VectorDataset::generate_clustered(300, 16, 5, 123);
        let idx = BruteForceIndex::build(&ds, Metric::L2);
        let query = ds.get(42);

        let res = idx.search(query, 10);
        assert_eq!(res.len(), 10);
        assert_eq!(res[0].id, 42);
        assert!(res[0].distance < 1e-6);
        for w in res.windows(2) {
            assert!(w[0].distance <= w[1].distance);
        }

        let (traced_res, trace) = idx.search_with_trace(query, 10);
        assert_eq!(res, traced_res);
        assert_eq!(trace.algorithm, "brute_force");
        assert_eq!(trace.distance_evals, 300);
        assert!(trace.steps.len() <= MAX_SAMPLED_EVAL_STEPS + 1 + 10);
        assert_eq!(trace.results.len(), 10);
    }
}
