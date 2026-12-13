use std::collections::BinaryHeap;

use ann_core::{
    distance, AnnIndex, IndexStats, Metric, SearchResult, SearchTrace, Timer, TraceStepKind,
    VectorDataset,
};
use serde::{Deserialize, Serialize};

use crate::common::{
    heap_into_sorted_results, normalize_into, push_top_k, sort_results, HeapEntry, TraceRecorder,
    MAX_TRACE_EVAL_STEPS,
};

/// Configuration for building and querying a [`BinaryQuantIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BinaryQuantConfig {
    /// Candidate budget to rescore with exact distances (`0` = pure 1-bit Hamming).
    pub rescore_k: usize,
    /// Whether to retain raw `f32` vectors inside the index for internal rescoring.
    pub store_raw: bool,
}

impl Default for BinaryQuantConfig {
    fn default() -> Self {
        Self {
            rescore_k: 64,
            store_raw: false,
        }
    }
}

/// 1-bit Binary Quantization ANN index using dataset-mean centering, packed `u64`
/// sign-bit codes, `popcnt` Hamming scan, and optional asymmetric exact rescoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinaryQuantIndex {
    config: BinaryQuantConfig,
    metric: Metric,
    dim: usize,
    words_per_vec: usize,
    num_vectors: usize,
    build_time_ms: f64,
    mean: Vec<f32>,
    codes: Vec<u64>,
    raw_vectors: Option<Vec<f32>>,
}

impl BinaryQuantIndex {
    /// Builds a 1-bit binary quantization index from a [`VectorDataset`].
    pub fn build(dataset: &VectorDataset, metric: Metric, config: BinaryQuantConfig) -> Self {
        Self::build_from_raw(&dataset.data, dataset.dim, metric, config)
    }

    /// Builds a 1-bit binary quantization index from a contiguous row-major `f32` slice.
    pub fn build_from_raw(
        data: &[f32],
        dim: usize,
        metric: Metric,
        config: BinaryQuantConfig,
    ) -> Self {
        assert!(dim > 0, "dim must be positive");
        assert_eq!(data.len() % dim, 0, "data length must be divisible by dim");

        let timer = Timer::now();
        let n = data.len() / dim;
        let words_per_vec = dim.div_ceil(64);

        if n == 0 {
            return Self {
                config,
                metric,
                dim,
                words_per_vec,
                num_vectors: 0,
                build_time_ms: timer.elapsed_us() / 1000.0,
                mean: Vec::new(),
                codes: Vec::new(),
                raw_vectors: if config.store_raw {
                    Some(Vec::new())
                } else {
                    None
                },
            };
        }

        let normalized: Vec<f32>;
        let work: &[f32] = if metric == Metric::Cosine {
            let mut buf = vec![0.0f32; data.len()];
            for i in 0..n {
                let src = &data[i * dim..(i + 1) * dim];
                let dst = &mut buf[i * dim..(i + 1) * dim];
                normalize_into(src, dst);
            }
            normalized = buf;
            &normalized
        } else {
            data
        };

        let mut sums = vec![0.0f64; dim];
        for vec in work.chunks_exact(dim) {
            for d in 0..dim {
                sums[d] += f64::from(vec[d]);
            }
        }
        let inv_n = 1.0 / (n as f64);
        let mean: Vec<f32> = sums.into_iter().map(|s| (s * inv_n) as f32).collect();

        let mut codes = vec![0u64; n * words_per_vec];
        for (i, vec) in work.chunks_exact(dim).enumerate() {
            let dst = &mut codes[i * words_per_vec..(i + 1) * words_per_vec];
            pack_centered_sign_bits(vec, &mean, dst);
        }

        let raw_vectors = if config.store_raw {
            Some(data.to_vec())
        } else {
            None
        };

        Self {
            config,
            metric,
            dim,
            words_per_vec,
            num_vectors: n,
            build_time_ms: timer.elapsed_us() / 1000.0,
            mean,
            codes,
            raw_vectors,
        }
    }

    /// Returns the index configuration.
    pub fn config(&self) -> &BinaryQuantConfig {
        &self.config
    }

    /// Returns the build time in milliseconds.
    pub fn build_time_ms(&self) -> f64 {
        self.build_time_ms
    }

    /// Returns summary statistics for this index.
    pub fn stats(&self) -> IndexStats {
        IndexStats {
            name: self.name().to_string(),
            num_vectors: self.num_vectors,
            dim: self.dim,
            memory_bytes: self.memory_bytes(),
            build_time_ms: self.build_time_ms,
        }
    }

    /// Returns the memory footprint in bytes of the compressed 1-bit codes plus centering mean
    /// (excluding optional raw vectors).
    pub fn compressed_memory_bytes(&self) -> usize {
        self.codes.len() * std::mem::size_of::<u64>() + self.mean.len() * std::mem::size_of::<f32>()
    }

    /// Searches using 1-bit `popcnt` Hamming distance and optional asymmetric exact rescoring
    /// of the top `rescore_k` candidates.
    pub fn search_with_rescore(
        &self,
        query: &[f32],
        k: usize,
        rescore_k: usize,
        raw_vectors: Option<&[f32]>,
    ) -> Vec<SearchResult> {
        self.search_impl(query, k, rescore_k, raw_vectors, None)
    }

    /// Searches with optional exact rescoring while recording a full [`SearchTrace`].
    pub fn search_with_rescore_trace(
        &self,
        query: &[f32],
        k: usize,
        rescore_k: usize,
        raw_vectors: Option<&[f32]>,
    ) -> (Vec<SearchResult>, SearchTrace) {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        let timer = Timer::now();
        let mut recorder = TraceRecorder::new();
        let results = self.search_impl(query, k, rescore_k, raw_vectors, Some(&mut recorder));
        recorder.push_results(&results);

        let entry_node = recorder.steps.first().map_or(0, |s| s.to_node);
        let trace = SearchTrace {
            algorithm: self.name().to_string(),
            param_label: format!("rescore_k={rescore_k}"),
            distance_evals: recorder.distance_evals,
            elapsed_us: timer.elapsed_us(),
            max_layer: 0,
            entry_node,
            steps: recorder.steps,
            results: results.clone(),
        };
        (results, trace)
    }

    fn search_impl(
        &self,
        query: &[f32],
        k: usize,
        rescore_k: usize,
        raw_vectors: Option<&[f32]>,
        mut trace: Option<&mut TraceRecorder>,
    ) -> Vec<SearchResult> {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        let raw_opt = raw_vectors.or(self.raw_vectors.as_deref());
        if let Some(raw) = raw_opt {
            assert_eq!(
                raw.len(),
                self.num_vectors * self.dim,
                "raw_vectors length mismatch"
            );
        }

        if self.num_vectors == 0 || k == 0 {
            return Vec::new();
        }

        let do_rescore = rescore_k > 0 && raw_opt.is_some();

        let mut q_norm = Vec::new();
        let q_work: &[f32] = if self.metric == Metric::Cosine {
            q_norm.resize(self.dim, 0.0);
            if !normalize_into(query, &mut q_norm) && do_rescore {
                let count = k.min(self.num_vectors);
                return (0..count)
                    .map(|id| SearchResult {
                        id: id as u32,
                        distance: 1.0,
                    })
                    .collect();
            }
            &q_norm
        } else {
            query
        };

        let mut q_bits = vec![0u64; self.words_per_vec];
        pack_centered_sign_bits(q_work, &self.mean, &mut q_bits);

        let cand_k = if do_rescore {
            rescore_k.max(k).min(self.num_vectors)
        } else {
            k.min(self.num_vectors)
        };

        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(cand_k + 1);
        for (id, code) in self.codes.chunks_exact(self.words_per_vec).enumerate() {
            let h = hamming_distance(&q_bits, code) as f32;
            let entered = push_top_k(
                &mut heap,
                cand_k,
                HeapEntry {
                    distance: h,
                    id: id as u32,
                },
            );
            if let Some(ref mut rec) = trace {
                rec.record_scan_candidate(id as u32, h, entered);
            }
        }

        let mut results = heap_into_sorted_results(heap);

        if let (true, Some(raw)) = (do_rescore, raw_opt) {
            if let Some(ref mut rec) = trace {
                rec.distance_evals += results.len() as u32;
                rec.best_dist = f32::INFINITY;
                rec.eval_steps_emitted = 0;
            }
            for res in &mut results {
                let id = res.id as usize;
                let raw_vec = &raw[id * self.dim..(id + 1) * self.dim];
                let exact_d = distance(self.metric, query, raw_vec);
                res.distance = exact_d;

                if let Some(ref mut rec) = trace {
                    if exact_d < rec.best_dist {
                        let from = rec.best_node;
                        rec.best_dist = exact_d;
                        rec.best_node = Some(res.id);
                        rec.push_step(TraceStepKind::Hop, from, res.id, exact_d);
                    } else if rec.eval_steps_emitted < MAX_TRACE_EVAL_STEPS {
                        rec.eval_steps_emitted += 1;
                        rec.push_step(TraceStepKind::Evaluate, rec.best_node, res.id, exact_d);
                    }
                }
            }
            sort_results(&mut results);
        }

        results.truncate(k);
        results
    }
}

impl AnnIndex for BinaryQuantIndex {
    fn name(&self) -> &str {
        "binary_quant"
    }

    fn metric(&self) -> Metric {
        self.metric
    }

    fn len(&self) -> usize {
        self.num_vectors
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.compressed_memory_bytes()
            + self
                .raw_vectors
                .as_ref()
                .map_or(0, |v| v.len() * std::mem::size_of::<f32>())
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<SearchResult> {
        self.search_with_rescore(query, k, self.config.rescore_k, None)
    }

    fn search_with_trace(&self, query: &[f32], k: usize) -> (Vec<SearchResult>, SearchTrace) {
        self.search_with_rescore_trace(query, k, self.config.rescore_k, None)
    }
}

#[inline]
fn pack_centered_sign_bits(vec: &[f32], mean: &[f32], out_words: &mut [u64]) {
    out_words.fill(0);
    for (d, (&v, &m)) in vec.iter().zip(mean.iter()).enumerate() {
        if v - m >= 0.0 {
            out_words[d / 64] |= 1u64 << (d % 64);
        }
    }
}

#[inline]
fn hamming_distance(a: &[u64], b: &[u64]) -> u32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x ^ y).count_ones())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ann_core::{compute_ground_truth, recall_at_k, BruteForceIndex};

    #[test]
    fn binary_edge_cases_empty_single_and_k_gt_len() {
        let empty = VectorDataset::new(100, Vec::new(), Vec::new()).unwrap();
        let empty_idx = BinaryQuantIndex::build(&empty, Metric::L2, BinaryQuantConfig::default());
        assert!(empty_idx.is_empty());
        assert_eq!(empty_idx.len(), 0);
        assert_eq!(empty_idx.dim(), 100);
        assert!(empty_idx.search(&[0.0; 100], 10).is_empty());
        let (res, trace) = empty_idx.search_with_trace(&[0.0; 100], 10);
        assert!(res.is_empty());
        assert!(trace.steps.is_empty());
        assert_eq!(trace.algorithm, "binary_quant");

        let single = VectorDataset::new(3, vec![0.5, -1.2, 2.3], Vec::new()).unwrap();
        let single_idx = BinaryQuantIndex::build(&single, Metric::L2, BinaryQuantConfig::default());
        assert_eq!(single_idx.len(), 1);
        let hits = single_idx.search(single.get(0), 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, 0);
        assert!((hits[0].distance - 0.0).abs() < 1e-6);

        assert!(single_idx.search(single.get(0), 0).is_empty());

        let small = VectorDataset::generate_clustered(7, 70, 3, 17);
        let small_idx = BinaryQuantIndex::build(
            &small,
            Metric::Cosine,
            BinaryQuantConfig {
                rescore_k: 16,
                store_raw: true,
            },
        );
        let small_hits = small_idx.search(small.get(3), 20);
        assert_eq!(small_hits.len(), 7);
        assert_eq!(small_hits[0].id, 3);
    }

    #[test]
    fn binary_compression_ratio_at_least_16x_and_25x_for_dim100() {
        // dim=100 -> 2 u64 words = 16 bytes/vector vs 400 bytes f32 (~25x).
        let n_100 = 2500;
        let ds_100 = VectorDataset::generate_clustered(n_100, 100, 16, 42);
        let idx_100 = BinaryQuantIndex::build(
            &ds_100,
            Metric::Cosine,
            BinaryQuantConfig {
                rescore_k: 0,
                store_raw: false,
            },
        );
        let raw_100 = n_100 * 100 * std::mem::size_of::<f32>();
        let comp_100 = idx_100.compressed_memory_bytes();
        let ratio_100 = raw_100 as f64 / comp_100 as f64;
        eprintln!(
            "[ann-quant::binary] dim=100 (n={n_100}): raw={raw_100}B, compressed={comp_100}B ({ratio_100:.2}x)"
        );
        assert!(
            ratio_100 >= 24.5,
            "expected ~25x compression, got {ratio_100:.2}x"
        );

        // dim=64 -> 1 u64 word = 8 bytes/vector vs 256 bytes f32 (~32x).
        let n_64 = 1500;
        let ds_64 = VectorDataset::generate_clustered(n_64, 64, 16, 42);
        let idx_64 = BinaryQuantIndex::build(&ds_64, Metric::L2, BinaryQuantConfig::default());
        let raw_64 = n_64 * 64 * std::mem::size_of::<f32>();
        let comp_64 = idx_64.compressed_memory_bytes();
        let ratio_64 = raw_64 as f64 / comp_64 as f64;
        eprintln!(
            "[ann-quant::binary] dim=64 (n={n_64}): raw={raw_64}B, compressed={comp_64}B ({ratio_64:.2}x)"
        );
        assert!(
            ratio_64 >= 16.0,
            "expected >= 16x compression, got {ratio_64:.2}x"
        );
    }

    #[test]
    fn binary_oracle_recall_improves_monotonically_across_rescore_k() {
        let ds = VectorDataset::generate_clustered(1500, 64, 16, 42);
        let queries: Vec<&[f32]> = (0..50).map(|i| ds.get(i * 29)).collect();
        let rescore_ks = [0usize, 20, 64, 128];

        for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
            let bf = BruteForceIndex::build(&ds, metric);
            let gt = compute_ground_truth(&bf, &queries, 10);

            let idx = BinaryQuantIndex::build(
                &ds,
                metric,
                BinaryQuantConfig {
                    rescore_k: 64,
                    store_raw: false,
                },
            );

            let mut recalls = Vec::with_capacity(rescore_ks.len());
            for &rk in &rescore_ks {
                let avg_recall: f64 = queries
                    .iter()
                    .zip(gt.iter())
                    .map(|(q, truth)| {
                        let pred = idx.search_with_rescore(q, 10, rk, Some(&ds.data));
                        recall_at_k(&pred, truth, 10)
                    })
                    .sum::<f64>()
                    / queries.len() as f64;
                recalls.push(avg_recall);
            }

            eprintln!(
                "[ann-quant::binary] {metric:?} Recall@10 across rescore_k={rescore_ks:?}: {recalls:?}"
            );
            for w in recalls.windows(2) {
                assert!(
                    w[1] + 1e-9 >= w[0],
                    "Recall@10 not monotonic for {metric:?}: rescore_k={rescore_ks:?}, recalls={recalls:?}"
                );
            }
            assert!(
                *recalls.last().unwrap() >= 0.90,
                "expected Recall@10 >= 0.90 at rescore_k=128 for {metric:?}, got {:?}",
                recalls
            );
        }
    }

    #[test]
    fn binary_internal_store_raw_and_trace_work() {
        let ds = VectorDataset::generate_clustered(400, 64, 8, 21);
        let idx = BinaryQuantIndex::build(
            &ds,
            Metric::Cosine,
            BinaryQuantConfig {
                rescore_k: 64,
                store_raw: true,
            },
        );
        let q = ds.get(19);
        let direct = idx.search(q, 10);
        let (traced, trace) = idx.search_with_trace(q, 10);
        assert_eq!(direct, traced);
        assert_eq!(trace.algorithm, "binary_quant");
        assert_eq!(trace.param_label, "rescore_k=64");
        assert_eq!(trace.results.len(), 10);
        assert!(trace.steps.iter().any(|s| s.kind == TraceStepKind::Hop));
        assert!(trace
            .steps
            .iter()
            .any(|s| s.kind == TraceStepKind::Evaluate));
        assert_eq!(
            trace
                .steps
                .iter()
                .filter(|s| s.kind == TraceStepKind::Result)
                .count(),
            10
        );
    }
}
