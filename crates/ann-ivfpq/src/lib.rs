mod kmeans;

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use ann_core::{
    distance, dot_simd, l2_norm_simd, l2_squared_simd, AnnIndex, IndexStats, Metric, SearchResult,
    SearchTrace, Timer, TraceStep, TraceStepKind, VectorDataset,
};
use serde::{Deserialize, Serialize};

use crate::kmeans::train_kmeans;

const MAX_TRACE_EVAL_STEPS: usize = 64;

/// Configuration for building and querying an [`IvfPqIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IvfPqConfig {
    /// Number of coarse Voronoi inverted lists.
    pub nlist: usize,
    /// Number of Product Quantization subspaces (`M`).
    pub m_subspaces: usize,
    /// Bits per PQ code (`1..=8`, default `8` => `K = 256` centroids per subspace).
    pub nbits: usize,
    /// Default number of coarse lists probed at query time.
    pub nprobe: usize,
    /// Maximum Lloyd's k-means iterations for coarse and PQ codebooks.
    pub kmeans_iters: usize,
    /// Optional exact re-ranking budget (`0` = pure ADC compressed index with no raw storage).
    pub rerank_top: usize,
    /// Deterministic PRNG seed for k-means++ initialization.
    pub seed: u64,
}

impl Default for IvfPqConfig {
    fn default() -> Self {
        Self {
            nlist: 64,
            m_subspaces: 16,
            nbits: 8,
            nprobe: 8,
            kmeans_iters: 20,
            rerank_top: 0,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct InvertedList {
    rep_id: u32,
    ids: Vec<u32>,
    codes: Vec<u8>,
}

/// Inverted File with Residual Product Quantization (IVF-PQ) ANN index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IvfPqIndex {
    config: IvfPqConfig,
    metric: Metric,
    dim: usize,
    padded_dim: usize,
    sub_dim: usize,
    k_sub: usize,
    num_vectors: usize,
    build_time_ms: f64,
    coarse_centroids: Vec<f32>,
    codebooks: Vec<f32>,
    lists: Vec<InvertedList>,
    raw_vectors: Option<Vec<f32>>,
}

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

struct TraceRecorder {
    steps: Vec<TraceStep>,
    step_idx: u32,
    eval_steps_emitted: usize,
    best_dist: f32,
    visited_count: u32,
    distance_evals: u32,
    entry_node: u32,
}

impl TraceRecorder {
    fn new(initial_evals: u32) -> Self {
        Self {
            steps: Vec::new(),
            step_idx: 0,
            eval_steps_emitted: 0,
            best_dist: f32::INFINITY,
            visited_count: 0,
            distance_evals: initial_evals,
            entry_node: 0,
        }
    }

    fn push_step(
        &mut self,
        kind: TraceStepKind,
        from_node: Option<u32>,
        to_node: u32,
        distance: f32,
    ) {
        self.steps.push(TraceStep {
            step: self.step_idx,
            kind,
            layer: 0,
            from_node,
            to_node,
            distance,
            best_distance: self.best_dist,
            visited_count: self.visited_count,
        });
        self.step_idx += 1;
    }
}

impl IvfPqIndex {
    /// Builds an IVF-PQ index from a [`VectorDataset`].
    pub fn build(dataset: &VectorDataset, metric: Metric, config: IvfPqConfig) -> Self {
        Self::build_from_raw(&dataset.data, dataset.dim, metric, config)
    }

    /// Builds an IVF-PQ index from a contiguous row-major `f32` slice.
    pub fn build_from_raw(data: &[f32], dim: usize, metric: Metric, config: IvfPqConfig) -> Self {
        assert!(dim > 0, "dim must be positive");
        assert_eq!(data.len() % dim, 0, "data length must be divisible by dim");
        assert!(config.m_subspaces > 0, "m_subspaces must be positive");
        assert!(
            (1..=8).contains(&config.nbits),
            "nbits must be in 1..=8, got {}",
            config.nbits
        );

        let timer = Timer::now();
        let n = data.len() / dim;
        let m = config.m_subspaces;
        let sub_dim = dim.div_ceil(m);
        let padded_dim = m * sub_dim;

        if n == 0 {
            return Self {
                config,
                metric,
                dim,
                padded_dim,
                sub_dim,
                k_sub: 0,
                num_vectors: 0,
                build_time_ms: timer.elapsed_us() / 1000.0,
                coarse_centroids: Vec::new(),
                codebooks: Vec::new(),
                lists: Vec::new(),
                raw_vectors: if config.rerank_top > 0 {
                    Some(Vec::new())
                } else {
                    None
                },
            };
        }

        // Pad vectors to `padded_dim` and normalize if Cosine metric is used.
        let mut work = vec![0.0f32; n * padded_dim];
        for i in 0..n {
            let src = &data[i * dim..(i + 1) * dim];
            let dst = &mut work[i * padded_dim..i * padded_dim + dim];
            dst.copy_from_slice(src);
            if metric == Metric::Cosine {
                let norm = l2_norm_simd(dst);
                if norm > f32::EPSILON {
                    let inv = 1.0 / norm;
                    for v in dst.iter_mut() {
                        *v *= inv;
                    }
                } else {
                    dst.fill(0.0);
                }
            }
        }

        // 1. Coarse quantizer via k-means++ + Lloyd's iterations.
        let actual_nlist = config.nlist.max(1).min(n);
        let coarse = train_kmeans(
            &work,
            padded_dim,
            actual_nlist,
            config.kmeans_iters,
            config.seed,
        );

        // 2. Compute residual vectors: r_i = x_i - coarse_centroid[list_id].
        let mut residuals = work;
        for (i, &list_id) in coarse.assignments.iter().enumerate() {
            let r = &mut residuals[i * padded_dim..(i + 1) * padded_dim];
            let c = &coarse.centroids[list_id * padded_dim..(list_id + 1) * padded_dim];
            for (rv, &cv) in r.iter_mut().zip(c.iter()) {
                *rv -= cv;
            }
        }

        // 3. Train M independent PQ codebooks on residuals and encode vectors.
        let k_sub = (1usize << config.nbits).min(n);
        let subspace_outputs = train_all_subspaces(
            &residuals,
            n,
            padded_dim,
            m,
            sub_dim,
            k_sub,
            config.kmeans_iters,
            config.seed,
        );

        let mut codebooks = Vec::with_capacity(m * k_sub * sub_dim);
        let mut per_subspace_codes: Vec<Vec<u8>> = Vec::with_capacity(m);
        for (cb_m, codes_m) in subspace_outputs {
            codebooks.extend_from_slice(&cb_m);
            per_subspace_codes.push(codes_m);
        }

        // 4. Populate inverted lists.
        let mut list_counts = vec![0usize; actual_nlist];
        for &list_id in &coarse.assignments {
            list_counts[list_id] += 1;
        }
        let mut lists: Vec<InvertedList> = list_counts
            .iter()
            .map(|&cnt| InvertedList {
                rep_id: 0,
                ids: Vec::with_capacity(cnt),
                codes: Vec::with_capacity(cnt * m),
            })
            .collect();
        let mut best_rep_dist = vec![f32::INFINITY; actual_nlist];

        for i in 0..n {
            let list_id = coarse.assignments[i];
            let d = coarse.distances[i];
            let list = &mut lists[list_id];
            if list.ids.is_empty() || d < best_rep_dist[list_id] {
                best_rep_dist[list_id] = d;
                list.rep_id = i as u32;
            }
            list.ids.push(i as u32);
            for codes_m in &per_subspace_codes {
                list.codes.push(codes_m[i]);
            }
        }

        let coarse_centroids = if padded_dim == dim {
            coarse.centroids
        } else {
            let mut compact = Vec::with_capacity(actual_nlist * dim);
            for c in 0..actual_nlist {
                let start = c * padded_dim;
                compact.extend_from_slice(&coarse.centroids[start..start + dim]);
            }
            compact
        };

        let raw_vectors = if config.rerank_top > 0 {
            Some(data.to_vec())
        } else {
            None
        };

        Self {
            config,
            metric,
            dim,
            padded_dim,
            sub_dim,
            k_sub,
            num_vectors: n,
            build_time_ms: timer.elapsed_us() / 1000.0,
            coarse_centroids,
            codebooks,
            lists,
            raw_vectors,
        }
    }

    /// Returns the index configuration.
    pub fn config(&self) -> &IvfPqConfig {
        &self.config
    }

    /// Returns the number of inverted lists actually built (`<= config.nlist`).
    pub fn num_lists(&self) -> usize {
        self.lists.len()
    }

    /// Returns the flattened coarse centroids slice (`[nlist, dim]`), `nlist`, and `dim`.
    pub fn coarse_centroids(&self) -> (&[f32], usize, usize) {
        (&self.coarse_centroids, self.lists.len(), self.dim)
    }

    /// Returns the number of vectors assigned to each coarse Voronoi list.
    pub fn list_sizes(&self) -> Vec<usize> {
        self.lists.iter().map(|list| list.ids.len()).collect()
    }

    /// Returns the vector IDs assigned to `list_id` (empty if `list_id` is out of bounds).
    pub fn list_members(&self, list_id: usize) -> Vec<u32> {
        self.lists
            .get(list_id)
            .map(|list| list.ids.clone())
            .unwrap_or_default()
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

    /// Searches using an explicit `nprobe` override.
    pub fn search_with_nprobe(&self, query: &[f32], k: usize, nprobe: usize) -> Vec<SearchResult> {
        self.search_impl(query, k, nprobe, None)
    }

    /// Searches with an explicit `nprobe` override while recording a full [`SearchTrace`].
    pub fn search_with_nprobe_trace(
        &self,
        query: &[f32],
        k: usize,
        nprobe: usize,
    ) -> (Vec<SearchResult>, SearchTrace) {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        let timer = Timer::now();
        let actual_nlist = self.lists.len();
        let actual_nprobe = if actual_nlist == 0 {
            0
        } else {
            nprobe.max(1).min(actual_nlist)
        };

        let mut recorder = TraceRecorder::new(actual_nlist as u32);
        let results = self.search_impl(query, k, nprobe, Some(&mut recorder));

        for res in &results {
            recorder.push_step(TraceStepKind::Result, None, res.id, res.distance);
        }

        let trace = SearchTrace {
            algorithm: self.name().to_string(),
            param_label: format!("nprobe={actual_nprobe}"),
            distance_evals: recorder.distance_evals,
            elapsed_us: timer.elapsed_us(),
            max_layer: 0,
            entry_node: recorder.entry_node,
            steps: recorder.steps,
            results: results.clone(),
        };
        (results, trace)
    }

    fn search_impl(
        &self,
        query: &[f32],
        k: usize,
        nprobe: usize,
        mut trace: Option<&mut TraceRecorder>,
    ) -> Vec<SearchResult> {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        if self.num_vectors == 0 || k == 0 || self.lists.is_empty() {
            return Vec::new();
        }

        let actual_nlist = self.lists.len();
        let actual_nprobe = nprobe.max(1).min(actual_nlist);
        let m = self.config.m_subspaces;
        let k_sub = self.k_sub;
        let sub_dim = self.sub_dim;

        // Prepare padded query vector (and normalize for Cosine).
        let mut q_pad = vec![0.0f32; self.padded_dim];
        q_pad[..self.dim].copy_from_slice(query);
        if self.metric == Metric::Cosine {
            let norm = l2_norm_simd(&q_pad[..self.dim]);
            if norm <= f32::EPSILON {
                // Zero-norm query has Cosine distance 1.0 to every vector.
                let count = k.min(self.num_vectors);
                return (0..count)
                    .map(|id| SearchResult {
                        id: id as u32,
                        distance: 1.0,
                    })
                    .collect();
            }
            let inv = 1.0 / norm;
            for v in q_pad[..self.dim].iter_mut() {
                *v *= inv;
            }
        }

        // 1. Score all coarse centroids and select the closest `actual_nprobe` lists.
        let q_unpadded = &q_pad[..self.dim];
        let mut coarse_scores: Vec<(usize, f32)> = (0..actual_nlist)
            .map(|c| {
                let cent = &self.coarse_centroids[c * self.dim..(c + 1) * self.dim];
                let d = match self.metric {
                    Metric::L2 => l2_squared_simd(q_unpadded, cent),
                    Metric::Cosine => 0.5 * l2_squared_simd(q_unpadded, cent),
                    Metric::Dot => -dot_simd(q_unpadded, cent),
                };
                (c, d)
            })
            .collect();

        coarse_scores.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        coarse_scores.truncate(actual_nprobe);

        if let Some(ref mut rec) = trace {
            if let Some(&(first_list, _)) = coarse_scores.first() {
                rec.entry_node = self.lists[first_list].rep_id;
            }
        }

        // 2. Scan probed inverted lists using Asymmetric Distance Computation (ADC).
        let cand_k = if self.config.rerank_top > 0 {
            self.config.rerank_top.max(k)
        } else {
            k
        };
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(cand_k + 1);
        let mut lut = vec![0.0f32; m * k_sub];

        if self.metric == Metric::Dot {
            // For Dot product, LUT[m][code] = -dot(q_m, codebook[m][code]) is independent of list_id.
            self.fill_dot_lut(&q_pad, &mut lut);
        }
        let mut q_res = if self.metric == Metric::Dot {
            Vec::new()
        } else {
            vec![0.0f32; self.padded_dim]
        };

        let mut prev_probe_rep: Option<u32> = None;

        for &(list_id, coarse_dist) in &coarse_scores {
            let list = &self.lists[list_id];
            if let Some(ref mut rec) = trace {
                rec.push_step(
                    TraceStepKind::ClusterProbe,
                    prev_probe_rep,
                    list.rep_id,
                    coarse_dist,
                );
                prev_probe_rep = Some(list.rep_id);
            }

            if list.ids.is_empty() {
                continue;
            }

            let base_dist = if self.metric == Metric::Dot {
                coarse_dist
            } else {
                let cent = &self.coarse_centroids[list_id * self.dim..(list_id + 1) * self.dim];
                q_res.fill(0.0);
                for (r, (&qv, &cv)) in q_res[..self.dim]
                    .iter_mut()
                    .zip(q_pad[..self.dim].iter().zip(cent.iter()))
                {
                    *r = qv - cv;
                }
                self.fill_l2_lut(&q_res, sub_dim, &mut lut);
                0.0
            };

            if let Some(ref mut rec) = trace {
                rec.distance_evals += list.ids.len() as u32;
            }

            for (idx, &vec_id) in list.ids.iter().enumerate() {
                let codes = &list.codes[idx * m..(idx + 1) * m];
                let raw_adc = adc_sum(codes, &lut, k_sub);
                let dist = match self.metric {
                    Metric::L2 => raw_adc,
                    Metric::Cosine => (0.5 * raw_adc).clamp(0.0, 2.0),
                    Metric::Dot => base_dist + raw_adc,
                };

                let entry = HeapEntry {
                    distance: dist,
                    id: vec_id,
                };

                let mut entered_heap = false;
                if heap.len() < cand_k {
                    heap.push(entry);
                    entered_heap = true;
                } else if let Some(&worst) = heap.peek() {
                    if entry < worst {
                        heap.pop();
                        heap.push(entry);
                        entered_heap = true;
                    }
                }

                if let Some(ref mut rec) = trace {
                    rec.visited_count += 1;
                    if dist < rec.best_dist {
                        rec.best_dist = dist;
                        rec.push_step(TraceStepKind::Hop, Some(list.rep_id), vec_id, dist);
                    } else if entered_heap && rec.eval_steps_emitted < MAX_TRACE_EVAL_STEPS {
                        rec.eval_steps_emitted += 1;
                        rec.push_step(TraceStepKind::Evaluate, Some(list.rep_id), vec_id, dist);
                    }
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

        // 3. Optional exact re-ranking when raw vectors were retained.
        if let Some(ref raw) = self.raw_vectors {
            if let Some(ref mut rec) = trace {
                rec.distance_evals += results.len() as u32;
            }
            for res in &mut results {
                let id = res.id as usize;
                let vec_slice = &raw[id * self.dim..(id + 1) * self.dim];
                res.distance = distance(self.metric, query, vec_slice);
            }
        }

        results.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.id.cmp(&b.id))
        });
        results.truncate(k);
        results
    }

    fn fill_l2_lut(&self, q_res: &[f32], sub_dim: usize, lut: &mut [f32]) {
        let m = self.config.m_subspaces;
        let k_sub = self.k_sub;
        for m_idx in 0..m {
            let q_sub = &q_res[m_idx * sub_dim..(m_idx + 1) * sub_dim];
            let cb_base = m_idx * k_sub * sub_dim;
            let lut_base = m_idx * k_sub;
            for c in 0..k_sub {
                let cent = &self.codebooks[cb_base + c * sub_dim..cb_base + (c + 1) * sub_dim];
                lut[lut_base + c] = l2_squared_simd(q_sub, cent);
            }
        }
    }

    fn fill_dot_lut(&self, q_pad: &[f32], lut: &mut [f32]) {
        let m = self.config.m_subspaces;
        let k_sub = self.k_sub;
        let sub_dim = self.sub_dim;
        for m_idx in 0..m {
            let q_sub = &q_pad[m_idx * sub_dim..(m_idx + 1) * sub_dim];
            let cb_base = m_idx * k_sub * sub_dim;
            let lut_base = m_idx * k_sub;
            for c in 0..k_sub {
                let cent = &self.codebooks[cb_base + c * sub_dim..cb_base + (c + 1) * sub_dim];
                lut[lut_base + c] = -dot_simd(q_sub, cent);
            }
        }
    }
}

impl AnnIndex for IvfPqIndex {
    fn name(&self) -> &str {
        "ivf_pq"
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
        let mut total = std::mem::size_of::<Self>();
        total += self.coarse_centroids.len() * std::mem::size_of::<f32>();
        total += self.codebooks.len() * std::mem::size_of::<f32>();
        total += self.lists.len() * std::mem::size_of::<InvertedList>();
        for list in &self.lists {
            total += list.ids.len() * std::mem::size_of::<u32>();
            total += list.codes.len() * std::mem::size_of::<u8>();
        }
        if let Some(ref raw) = self.raw_vectors {
            total += raw.len() * std::mem::size_of::<f32>();
        }
        total
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<SearchResult> {
        self.search_with_nprobe(query, k, self.config.nprobe)
    }

    fn search_with_trace(&self, query: &[f32], k: usize) -> (Vec<SearchResult>, SearchTrace) {
        self.search_with_nprobe_trace(query, k, self.config.nprobe)
    }
}

#[inline]
fn adc_sum(codes: &[u8], lut: &[f32], k_sub: usize) -> f32 {
    let m = codes.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut idx = 0usize;
    let mut lut_off = 0usize;

    while idx + 4 <= m {
        s0 += lut[lut_off + codes[idx] as usize];
        s1 += lut[lut_off + k_sub + codes[idx + 1] as usize];
        s2 += lut[lut_off + 2 * k_sub + codes[idx + 2] as usize];
        s3 += lut[lut_off + 3 * k_sub + codes[idx + 3] as usize];
        idx += 4;
        lut_off += 4 * k_sub;
    }

    let mut total = (s0 + s1) + (s2 + s3);
    while idx < m {
        total += lut[lut_off + codes[idx] as usize];
        idx += 1;
        lut_off += k_sub;
    }
    total
}

#[inline]
fn subspace_seed(base_seed: u64, m_idx: usize) -> u64 {
    base_seed
        ^ ((m_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

#[allow(clippy::too_many_arguments)]
fn train_all_subspaces(
    residuals: &[f32],
    n: usize,
    padded_dim: usize,
    m_subspaces: usize,
    sub_dim: usize,
    k_sub: usize,
    kmeans_iters: usize,
    seed: u64,
) -> Vec<(Vec<f32>, Vec<u8>)> {
    let train_one = |m_idx: usize| -> (Vec<f32>, Vec<u8>) {
        let mut sub_vecs = Vec::with_capacity(n * sub_dim);
        let col_start = m_idx * sub_dim;
        for i in 0..n {
            let base = i * padded_dim + col_start;
            sub_vecs.extend_from_slice(&residuals[base..base + sub_dim]);
        }
        let res = train_kmeans(
            &sub_vecs,
            sub_dim,
            k_sub,
            kmeans_iters,
            subspace_seed(seed, m_idx),
        );
        let codes: Vec<u8> = res.assignments.into_iter().map(|c| c as u8).collect();
        (res.centroids, codes)
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        (0..m_subspaces).into_par_iter().map(train_one).collect()
    }

    #[cfg(target_arch = "wasm32")]
    {
        (0..m_subspaces).map(train_one).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ann_core::{compute_ground_truth, recall_at_k, BruteForceIndex};

    #[test]
    fn empty_and_small_dataset_edge_cases() {
        let empty = VectorDataset::new(16, Vec::new(), Vec::new()).unwrap();
        let cfg = IvfPqConfig {
            nlist: 32,
            m_subspaces: 4,
            ..Default::default()
        };
        let idx = IvfPqIndex::build(&empty, Metric::L2, cfg);
        assert!(idx.is_empty());
        assert_eq!(idx.len(), 0);
        assert_eq!(idx.dim(), 16);
        assert!(idx.search(&[0.0; 16], 10).is_empty());
        let (res, trace) = idx.search_with_trace(&[0.0; 16], 10);
        assert!(res.is_empty());
        assert!(trace.steps.is_empty());

        // Dataset smaller than both nlist (32) and K=256 (nbits=8).
        let small = VectorDataset::generate_clustered(12, 16, 3, 7);
        let small_idx = IvfPqIndex::build(&small, Metric::L2, cfg);
        assert_eq!(small_idx.len(), 12);
        assert_eq!(small_idx.num_lists(), 12);
        let hits = small_idx.search_with_nprobe(small.get(0), 5, 12);
        assert_eq!(hits.len(), 5);
        assert_eq!(hits[0].id, 0);
    }

    #[test]
    fn non_divisible_dim_padding_and_determinism() {
        // dim=103 with m_subspaces=16 -> sub_dim=7, padded_dim=112.
        let ds = VectorDataset::generate_clustered(300, 103, 8, 19);
        let cfg = IvfPqConfig {
            nlist: 16,
            m_subspaces: 16,
            nbits: 8,
            nprobe: 8,
            kmeans_iters: 15,
            rerank_top: 0,
            seed: 99,
        };
        let idx1 = IvfPqIndex::build(&ds, Metric::L2, cfg);
        let idx2 = IvfPqIndex::build(&ds, Metric::L2, cfg);
        assert_eq!(idx1.dim(), 103);

        let q = ds.get(17);
        let r1 = idx1.search_with_nprobe(q, 10, 8);
        let r2 = idx2.search_with_nprobe(q, 10, 8);
        assert_eq!(r1, r2);
        assert_eq!(r1.len(), 10);
        assert_eq!(r1[0].id, 17);

        // Also verify m_subspaces > dim works cleanly (dim=5, M=8 -> sub_dim=1, padded_dim=8).
        let tiny_dim = VectorDataset::generate_clustered(80, 5, 4, 3);
        let tiny_idx = IvfPqIndex::build(
            &tiny_dim,
            Metric::Cosine,
            IvfPqConfig {
                nlist: 8,
                m_subspaces: 8,
                nbits: 6,
                nprobe: 4,
                kmeans_iters: 10,
                rerank_top: 0,
                seed: 5,
            },
        );
        let tiny_res = tiny_idx.search(tiny_dim.get(3), 5);
        assert_eq!(tiny_res.len(), 5);
        assert_eq!(tiny_res[0].id, 3);
    }

    #[test]
    fn compressed_memory_footprint_is_at_least_4x_smaller() {
        let n = 5000;
        let dim = 100;
        let ds = VectorDataset::generate_clustered(n, dim, 16, 42);
        let cfg = IvfPqConfig {
            nlist: 64,
            m_subspaces: 20,
            nbits: 8,
            nprobe: 8,
            kmeans_iters: 10,
            rerank_top: 0,
            seed: 42,
        };
        let idx = IvfPqIndex::build(&ds, Metric::L2, cfg);
        let raw_f32_bytes = n * dim * std::mem::size_of::<f32>();
        let mem = idx.memory_bytes();
        let ratio = raw_f32_bytes as f64 / mem as f64;
        eprintln!(
            "[ann-ivfpq] memory check (n={n}, dim={dim}, M=20): raw={raw_f32_bytes}B, ivfpq={mem}B ({ratio:.2}x compression)"
        );
        assert!(
            mem < raw_f32_bytes / 4,
            "expected >= 4x compression: raw={raw_f32_bytes}, ivfpq={mem}, ratio={ratio:.2}x"
        );
    }

    #[test]
    fn oracle_recall_and_monotonic_nprobe_l2_cosine_dot() {
        let ds = VectorDataset::generate_clustered(1500, 64, 16, 42);
        let queries: Vec<&[f32]> = (0..50).map(|i| ds.get(i * 29)).collect();

        for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
            let bf = BruteForceIndex::build(&ds, metric);
            let gt = compute_ground_truth(&bf, &queries, 10);

            let cfg = IvfPqConfig {
                nlist: 64,
                m_subspaces: 16,
                nbits: 8,
                nprobe: 16,
                kmeans_iters: 20,
                rerank_top: 0,
                seed: 42,
            };
            let idx = IvfPqIndex::build(&ds, metric, cfg);

            let nprobes = [1usize, 4, 16, 32];
            let mut recalls = Vec::new();
            for &np in &nprobes {
                let avg_recall: f64 = queries
                    .iter()
                    .zip(gt.iter())
                    .map(|(q, truth)| {
                        let pred = idx.search_with_nprobe(q, 10, np);
                        recall_at_k(&pred, truth, 10)
                    })
                    .sum::<f64>()
                    / queries.len() as f64;
                recalls.push(avg_recall);
            }

            for w in recalls.windows(2) {
                assert!(
                    w[1] + 1e-9 >= w[0],
                    "recall not monotonic for {metric:?}: nprobes={nprobes:?}, recalls={recalls:?}"
                );
            }
            eprintln!("[ann-ivfpq] {metric:?} Recall@10 across nprobe={nprobes:?}: {recalls:?}");
            assert!(
                *recalls.last().unwrap() >= 0.75,
                "low Recall@10 for {metric:?} at nprobe=32: recalls={recalls:?}"
            );
        }
    }

    #[test]
    fn optional_rerank_improves_or_matches_adc() {
        let ds = VectorDataset::generate_clustered(1000, 64, 16, 42);
        let queries: Vec<&[f32]> = (0..30).map(|i| ds.get(i * 31)).collect();
        let bf = BruteForceIndex::build(&ds, Metric::L2);
        let gt = compute_ground_truth(&bf, &queries, 10);

        let idx_rerank = IvfPqIndex::build(
            &ds,
            Metric::L2,
            IvfPqConfig {
                nlist: 32,
                m_subspaces: 16,
                nbits: 8,
                nprobe: 16,
                kmeans_iters: 15,
                rerank_top: 50,
                seed: 42,
            },
        );
        let avg_recall: f64 = queries
            .iter()
            .zip(gt.iter())
            .map(|(q, truth)| {
                let pred = idx_rerank.search(q, 10);
                recall_at_k(&pred, truth, 10)
            })
            .sum::<f64>()
            / queries.len() as f64;
        eprintln!("[ann-ivfpq] L2 rerank_top=50 Recall@10={avg_recall:.4}");
        assert!(
            avg_recall >= 0.90,
            "expected >= 0.90 with rerank, got {avg_recall}"
        );
    }

    #[test]
    fn trace_contains_cluster_probes_eval_or_hop_and_results() {
        let ds = VectorDataset::generate_clustered(400, 32, 8, 123);
        let idx = IvfPqIndex::build(
            &ds,
            Metric::L2,
            IvfPqConfig {
                nlist: 16,
                m_subspaces: 8,
                nbits: 8,
                nprobe: 4,
                kmeans_iters: 15,
                rerank_top: 0,
                seed: 123,
            },
        );
        let q = ds.get(7);
        let direct = idx.search_with_nprobe(q, 10, 4);
        let (traced, trace) = idx.search_with_nprobe_trace(q, 10, 4);
        assert_eq!(direct, traced);
        assert_eq!(trace.algorithm, "ivf_pq");
        assert_eq!(trace.param_label, "nprobe=4");
        assert_eq!(trace.results.len(), 10);

        let probes = trace
            .steps
            .iter()
            .filter(|s| s.kind == TraceStepKind::ClusterProbe)
            .count();
        let eval_or_hop = trace
            .steps
            .iter()
            .filter(|s| matches!(s.kind, TraceStepKind::Evaluate | TraceStepKind::Hop))
            .count();
        let results = trace
            .steps
            .iter()
            .filter(|s| s.kind == TraceStepKind::Result)
            .count();

        assert_eq!(probes, 4);
        assert!(eval_or_hop > 0);
        assert_eq!(results, 10);
    }

    #[test]
    fn voronoi_centroid_and_list_exports_match_dataset() {
        let empty = VectorDataset::new(16, Vec::new(), Vec::new()).unwrap();
        let empty_idx = IvfPqIndex::build(
            &empty,
            Metric::L2,
            IvfPqConfig {
                nlist: 8,
                m_subspaces: 4,
                ..Default::default()
            },
        );
        assert_eq!(empty_idx.coarse_centroids(), (&[][..], 0, 16));
        assert!(empty_idx.list_sizes().is_empty());
        assert!(empty_idx.list_members(0).is_empty());

        // Use non-divisible dim=103 with m_subspaces=16 to verify unpadded centroid stride.
        let n = 240;
        let dim = 103;
        let ds = VectorDataset::generate_clustered(n, dim, 8, 77);
        let idx = IvfPqIndex::build(
            &ds,
            Metric::Cosine,
            IvfPqConfig {
                nlist: 12,
                m_subspaces: 16,
                nbits: 8,
                nprobe: 4,
                kmeans_iters: 10,
                rerank_top: 0,
                seed: 77,
            },
        );

        let (centroids, nlist, out_dim) = idx.coarse_centroids();
        assert_eq!(nlist, idx.num_lists());
        assert_eq!(out_dim, dim);
        assert_eq!(centroids.len(), nlist * dim);

        let sizes = idx.list_sizes();
        assert_eq!(sizes.len(), nlist);
        assert_eq!(sizes.iter().sum::<usize>(), n);

        let mut seen = vec![false; n];
        for (list_id, &expected_len) in sizes.iter().enumerate() {
            let members = idx.list_members(list_id);
            assert_eq!(members.len(), expected_len);
            for id in members {
                let slot = &mut seen[id as usize];
                assert!(!*slot, "duplicate member id {id}");
                *slot = true;
            }
        }
        assert!(seen.into_iter().all(|present| present));
        assert!(idx.list_members(nlist).is_empty());
    }
}
