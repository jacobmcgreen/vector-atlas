use std::collections::BinaryHeap;

use ann_core::{
    distance, dot_simd, AnnIndex, IndexStats, Metric, SearchResult, SearchTrace, Timer,
    TraceStepKind, VectorDataset,
};
use serde::{Deserialize, Serialize};

use crate::common::{
    heap_into_sorted_results, normalize_into, push_top_k, sort_results, HeapEntry, TraceRecorder,
    MAX_TRACE_EVAL_STEPS,
};

/// Configuration for building and querying an [`Sq8Index`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sq8Config {
    /// Oversampling multiplier applied when exact rescoring raw vectors are available.
    pub oversample_factor: usize,
    /// Whether to retain raw `f32` vectors inside the index (`false` gives ~4x memory savings).
    pub store_raw: bool,
}

impl Default for Sq8Config {
    fn default() -> Self {
        Self {
            oversample_factor: 4,
            store_raw: false,
        }
    }
}

/// 8-bit Scalar Quantization (SQ8) ANN index with per-dimension `[min, scale]`
/// uniform quantization and optional oversampled exact rescoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sq8Index {
    config: Sq8Config,
    metric: Metric,
    dim: usize,
    num_vectors: usize,
    build_time_ms: f64,
    mins: Vec<f32>,
    scales: Vec<f32>,
    codes: Vec<u8>,
    raw_vectors: Option<Vec<f32>>,
}

impl Sq8Index {
    /// Builds an SQ8 index from a [`VectorDataset`].
    pub fn build(dataset: &VectorDataset, metric: Metric, config: Sq8Config) -> Self {
        Self::build_from_raw(&dataset.data, dataset.dim, metric, config)
    }

    /// Builds an SQ8 index from a contiguous row-major `f32` slice.
    pub fn build_from_raw(data: &[f32], dim: usize, metric: Metric, config: Sq8Config) -> Self {
        assert!(dim > 0, "dim must be positive");
        assert_eq!(data.len() % dim, 0, "data length must be divisible by dim");

        let timer = Timer::now();
        let n = data.len() / dim;

        if n == 0 {
            return Self {
                config,
                metric,
                dim,
                num_vectors: 0,
                build_time_ms: timer.elapsed_us() / 1000.0,
                mins: Vec::new(),
                scales: Vec::new(),
                codes: Vec::new(),
                raw_vectors: if config.store_raw {
                    Some(Vec::new())
                } else {
                    None
                },
            };
        }

        // For Cosine distance, normalize vectors to unit length before computing
        // per-dimension bounds so quantized L2 distance tracks 2 * (1 - cosine).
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

        let mut mins = vec![f32::INFINITY; dim];
        let mut maxs = vec![f32::NEG_INFINITY; dim];
        for vec in work.chunks_exact(dim) {
            for d in 0..dim {
                let v = vec[d];
                if v < mins[d] {
                    mins[d] = v;
                }
                if v > maxs[d] {
                    maxs[d] = v;
                }
            }
        }

        let mut scales = vec![0.0f32; dim];
        let mut inv_scales = vec![0.0f32; dim];
        for d in 0..dim {
            let range = maxs[d] - mins[d];
            if range > f32::EPSILON {
                scales[d] = range / 255.0;
                inv_scales[d] = 255.0 / range;
            }
        }

        let mut codes = vec![0u8; n * dim];
        for (i, vec) in work.chunks_exact(dim).enumerate() {
            let dst = &mut codes[i * dim..(i + 1) * dim];
            for d in 0..dim {
                let inv = inv_scales[d];
                if inv > 0.0 {
                    let q = ((vec[d] - mins[d]) * inv).round().clamp(0.0, 255.0);
                    dst[d] = q as u8;
                }
            }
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
            num_vectors: n,
            build_time_ms: timer.elapsed_us() / 1000.0,
            mins,
            scales,
            codes,
            raw_vectors,
        }
    }

    /// Returns the index configuration.
    pub fn config(&self) -> &Sq8Config {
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

    /// Returns the memory footprint in bytes of the compressed SQ8 representation
    /// (quantized `u8` codes plus per-dimension `[min, scale]` codebooks, excluding raw vectors).
    pub fn compressed_memory_bytes(&self) -> usize {
        self.codes.len() * std::mem::size_of::<u8>()
            + self.mins.len() * std::mem::size_of::<f32>()
            + self.scales.len() * std::mem::size_of::<f32>()
    }

    /// Searches with an explicit oversampling factor and optional external raw `f32` vectors
    /// for exact rescoring.
    pub fn search_with_oversample(
        &self,
        query: &[f32],
        k: usize,
        oversample: usize,
        raw_vectors: Option<&[f32]>,
    ) -> Vec<SearchResult> {
        let rescore_k = k.saturating_mul(oversample.max(1));
        self.search_impl(query, k, rescore_k, raw_vectors, None)
    }

    /// Searches with an explicit `rescore_k` candidate budget and optional external raw vectors
    /// while recording a full [`SearchTrace`].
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
        let param_label = if raw_vectors.or(self.raw_vectors.as_deref()).is_some() && rescore_k > 0
        {
            format!("rescore_k={rescore_k}")
        } else {
            "quantized".to_string()
        };

        let trace = SearchTrace {
            algorithm: self.name().to_string(),
            param_label,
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

        if self.metric == Metric::Cosine {
            let mut q_norm = vec![0.0f32; self.dim];
            if !normalize_into(query, &mut q_norm) {
                let count = k.min(self.num_vectors);
                return (0..count)
                    .map(|id| SearchResult {
                        id: id as u32,
                        distance: 1.0,
                    })
                    .collect();
            }
            return self.scan_and_rescore(
                &q_norm,
                query,
                k,
                rescore_k,
                raw_opt,
                trace.as_deref_mut(),
            );
        }

        self.scan_and_rescore(query, query, k, rescore_k, raw_opt, trace)
    }

    fn scan_and_rescore(
        &self,
        q_work: &[f32],
        q_orig: &[f32],
        k: usize,
        rescore_k: usize,
        raw_opt: Option<&[f32]>,
        mut trace: Option<&mut TraceRecorder>,
    ) -> Vec<SearchResult> {
        let do_rescore = raw_opt.is_some() && rescore_k > 0;
        let cand_k = if do_rescore {
            rescore_k.max(k).min(self.num_vectors)
        } else {
            k.min(self.num_vectors)
        };

        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(cand_k + 1);

        if self.metric == Metric::Dot {
            let base = -dot_simd(q_work, &self.mins);
            let weights: Vec<f32> = q_work
                .iter()
                .zip(self.scales.iter())
                .map(|(&qv, &s)| -qv * s)
                .collect();

            for (id, code) in self.codes.chunks_exact(self.dim).enumerate() {
                let dist = base + sq8_dot_delta(code, &weights);
                let entered = push_top_k(
                    &mut heap,
                    cand_k,
                    HeapEntry {
                        distance: dist,
                        id: id as u32,
                    },
                );
                if let Some(ref mut rec) = trace {
                    rec.record_scan_candidate(id as u32, dist, entered);
                }
            }
        } else {
            let q_shifted: Vec<f32> = q_work
                .iter()
                .zip(self.mins.iter())
                .map(|(&qv, &m)| qv - m)
                .collect();

            for (id, code) in self.codes.chunks_exact(self.dim).enumerate() {
                let l2_sq = sq8_l2_squared(code, &q_shifted, &self.scales);
                let dist = if self.metric == Metric::Cosine {
                    (0.5 * l2_sq).clamp(0.0, 2.0)
                } else {
                    l2_sq
                };
                let entered = push_top_k(
                    &mut heap,
                    cand_k,
                    HeapEntry {
                        distance: dist,
                        id: id as u32,
                    },
                );
                if let Some(ref mut rec) = trace {
                    rec.record_scan_candidate(id as u32, dist, entered);
                }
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
                let exact_d = distance(self.metric, q_orig, raw_vec);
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

impl AnnIndex for Sq8Index {
    fn name(&self) -> &str {
        "sq8"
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
        self.search_with_oversample(query, k, self.config.oversample_factor, None)
    }

    fn search_with_trace(&self, query: &[f32], k: usize) -> (Vec<SearchResult>, SearchTrace) {
        let rescore_k = if self.raw_vectors.is_some() {
            k.saturating_mul(self.config.oversample_factor.max(1))
        } else {
            0
        };
        self.search_with_rescore_trace(query, k, rescore_k, None)
    }
}

#[inline]
fn sq8_l2_squared(code: &[u8], q_shifted: &[f32], scales: &[f32]) -> f32 {
    let dim = code.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;

    while i + 4 <= dim {
        let d0 = q_shifted[i] - scales[i] * f32::from(code[i]);
        let d1 = q_shifted[i + 1] - scales[i + 1] * f32::from(code[i + 1]);
        let d2 = q_shifted[i + 2] - scales[i + 2] * f32::from(code[i + 2]);
        let d3 = q_shifted[i + 3] - scales[i + 3] * f32::from(code[i + 3]);
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        i += 4;
    }

    let mut total = (s0 + s1) + (s2 + s3);
    while i < dim {
        let d = q_shifted[i] - scales[i] * f32::from(code[i]);
        total += d * d;
        i += 1;
    }
    total
}

#[inline]
fn sq8_dot_delta(code: &[u8], weights: &[f32]) -> f32 {
    let dim = code.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;

    while i + 4 <= dim {
        s0 += weights[i] * f32::from(code[i]);
        s1 += weights[i + 1] * f32::from(code[i + 1]);
        s2 += weights[i + 2] * f32::from(code[i + 2]);
        s3 += weights[i + 3] * f32::from(code[i + 3]);
        i += 4;
    }

    let mut total = (s0 + s1) + (s2 + s3);
    while i < dim {
        total += weights[i] * f32::from(code[i]);
        i += 1;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use ann_core::{compute_ground_truth, recall_at_k, BruteForceIndex};

    #[test]
    fn sq8_edge_cases_empty_single_and_k_gt_len() {
        let empty = VectorDataset::new(16, Vec::new(), Vec::new()).unwrap();
        let empty_idx = Sq8Index::build(&empty, Metric::L2, Sq8Config::default());
        assert!(empty_idx.is_empty());
        assert_eq!(empty_idx.len(), 0);
        assert_eq!(empty_idx.dim(), 16);
        assert!(empty_idx.search(&[0.0; 16], 10).is_empty());
        let (res, trace) = empty_idx.search_with_trace(&[0.0; 16], 10);
        assert!(res.is_empty());
        assert!(trace.steps.is_empty());
        assert_eq!(trace.algorithm, "sq8");

        // Single vector + k > len + zero-range constant dimensions.
        let single = VectorDataset::new(5, vec![1.0, -2.0, 0.5, 3.0, -1.0], Vec::new()).unwrap();
        let single_idx = Sq8Index::build(&single, Metric::L2, Sq8Config::default());
        assert_eq!(single_idx.len(), 1);
        let hits = single_idx.search(single.get(0), 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, 0);
        assert!(hits[0].distance < 1e-6);

        // k == 0 returns empty.
        assert!(single_idx.search(single.get(0), 0).is_empty());

        // Dataset with k > len.
        let small = VectorDataset::generate_clustered(7, 13, 3, 5);
        let small_idx = Sq8Index::build(
            &small,
            Metric::Cosine,
            Sq8Config {
                oversample_factor: 4,
                store_raw: true,
            },
        );
        let small_hits = small_idx.search(small.get(2), 20);
        assert_eq!(small_hits.len(), 7);
        assert_eq!(small_hits[0].id, 2);
    }

    #[test]
    fn sq8_compression_ratio_is_approx_4x() {
        let n = 1500;
        let dim = 64;
        let ds = VectorDataset::generate_clustered(n, dim, 16, 42);
        let idx = Sq8Index::build(&ds, Metric::L2, Sq8Config::default());

        let raw_f32_bytes = n * dim * std::mem::size_of::<f32>();
        let comp_bytes = idx.compressed_memory_bytes();
        let ratio = raw_f32_bytes as f64 / comp_bytes as f64;
        eprintln!(
            "[ann-quant::sq8] memory (n={n}, dim={dim}): raw={raw_f32_bytes}B, compressed={comp_bytes}B ({ratio:.2}x), total={}B",
            idx.memory_bytes()
        );
        assert!(
            (3.8..=4.1).contains(&ratio),
            "expected ~4x compression, got {ratio:.2}x"
        );
        // With store_raw=false (default), full index memory_bytes() is also ~4x smaller.
        assert!(raw_f32_bytes as f64 / idx.memory_bytes() as f64 >= 3.8);
    }

    #[test]
    fn sq8_oracle_recall_at_10_across_metrics() {
        let ds = VectorDataset::generate_clustered(1500, 64, 16, 42);
        let queries: Vec<&[f32]> = (0..50).map(|i| ds.get(i * 29)).collect();

        for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
            let bf = BruteForceIndex::build(&ds, metric);
            let gt = compute_ground_truth(&bf, &queries, 10);

            // Pure SQ8 without raw storage.
            let idx_pure = Sq8Index::build(&ds, metric, Sq8Config::default());
            let pure_recall: f64 = queries
                .iter()
                .zip(gt.iter())
                .map(|(q, truth)| recall_at_k(&idx_pure.search(q, 10), truth, 10))
                .sum::<f64>()
                / queries.len() as f64;

            // Oversampled rescore via external raw vectors.
            let rescore_recall: f64 = queries
                .iter()
                .zip(gt.iter())
                .map(|(q, truth)| {
                    let pred = idx_pure.search_with_oversample(q, 10, 4, Some(&ds.data));
                    recall_at_k(&pred, truth, 10)
                })
                .sum::<f64>()
                / queries.len() as f64;

            // Internal store_raw: true matches external rescore.
            let idx_raw = Sq8Index::build(
                &ds,
                metric,
                Sq8Config {
                    oversample_factor: 4,
                    store_raw: true,
                },
            );
            assert_eq!(
                idx_pure.search_with_oversample(queries[0], 10, 4, Some(&ds.data)),
                idx_raw.search(queries[0], 10)
            );

            eprintln!(
                "[ann-quant::sq8] {metric:?} Recall@10: pure={pure_recall:.4}, oversample_4x={rescore_recall:.4}"
            );
            assert!(
                pure_recall >= 0.90,
                "SQ8 pure Recall@10 < 0.90 for {metric:?}: {pure_recall:.4}"
            );
            assert!(
                rescore_recall >= pure_recall - 1e-9,
                "SQ8 rescore should not degrade recall for {metric:?}"
            );
        }
    }

    #[test]
    fn sq8_trace_emits_evaluate_hop_and_result_steps() {
        let ds = VectorDataset::generate_clustered(300, 32, 8, 9);
        let idx = Sq8Index::build(
            &ds,
            Metric::L2,
            Sq8Config {
                oversample_factor: 4,
                store_raw: true,
            },
        );
        let q = ds.get(11);
        let direct = idx.search(q, 10);
        let (traced, trace) = idx.search_with_trace(q, 10);
        assert_eq!(direct, traced);
        assert_eq!(trace.algorithm, "sq8");
        assert_eq!(trace.results.len(), 10);

        let hops = trace
            .steps
            .iter()
            .filter(|s| s.kind == TraceStepKind::Hop)
            .count();
        let evals = trace
            .steps
            .iter()
            .filter(|s| s.kind == TraceStepKind::Evaluate)
            .count();
        let results = trace
            .steps
            .iter()
            .filter(|s| s.kind == TraceStepKind::Result)
            .count();
        assert!(hops > 0);
        assert!(evals > 0);
        assert_eq!(results, 10);
    }
}
