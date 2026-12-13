use std::cmp::Ordering;

use ann_core::{
    distance, AnnIndex, GraphTopology, IndexStats, Metric, SearchResult, SearchTrace, Timer,
    TraceStep, TraceStepKind, VectorDataset,
};
use rand::seq::index::sample;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Configuration parameters for [`VamanaIndex`] construction and search.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VamanaConfig {
    /// Maximum out-degree `R` per node in the single-layer directed graph.
    pub r_max_degree: usize,
    /// Beam width `L` used during two-pass index construction.
    pub l_build: usize,
    /// Default beam width `L` used by [`AnnIndex::search`].
    pub l_search: usize,
    /// Pruning diversity factor `alpha` (typically >= 1.0, e.g. 1.2) for Pass 2.
    pub alpha: f32,
    /// Deterministic RNG seed for initial random graph and permutation passes.
    pub seed: u64,
}

impl Default for VamanaConfig {
    fn default() -> Self {
        Self {
            r_max_degree: 32,
            l_build: 64,
            l_search: 64,
            alpha: 1.2,
            seed: 42,
        }
    }
}

/// Candidate entry maintained inside the `GreedySearch` beam `L`.
#[derive(Debug, Clone, Copy)]
struct BeamEntry {
    distance: f32,
    id: u32,
    parent: Option<u32>,
    expanded: bool,
}

/// Reusable scratch buffers for zero-allocation `GreedySearch` during index construction.
struct BuildScratch {
    visited_stamp: Vec<u32>,
    stamp: u32,
    beam: Vec<BeamEntry>,
    visited_nodes: Vec<u32>,
    candidates: Vec<(f32, u32)>,
    pruned: Vec<bool>,
}

impl BuildScratch {
    fn new(n: usize, l_build: usize) -> Self {
        Self {
            visited_stamp: vec![0; n],
            stamp: 0,
            beam: Vec::with_capacity(l_build + 1),
            visited_nodes: Vec::with_capacity(l_build * 2),
            candidates: Vec::new(),
            pruned: Vec::new(),
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        if self.stamp == u32::MAX {
            self.visited_stamp.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
        self.stamp
    }
}

/// Compact bitset for tracking visited nodes during immutable query execution.
struct VisitedBitset {
    words: Vec<u64>,
}

impl VisitedBitset {
    #[inline]
    fn new(n: usize) -> Self {
        Self {
            words: vec![0u64; n.div_ceil(64)],
        }
    }

    /// Marks `id` as visited; returns `true` if it was not previously visited.
    #[inline]
    fn insert(&mut self, id: usize) -> bool {
        let word = id >> 6;
        let bit = 1u64 << (id & 63);
        let entry = &mut self.words[word];
        let fresh = (*entry & bit) == 0;
        *entry |= bit;
        fresh
    }
}

/// Snapshot diff between Pass 1 (`alpha = 1.0`) and Pass 2 (`alpha = config.alpha`) Vamana pruning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VamanaPruneDiff {
    pub pass1_alpha: f32,
    pub pass2_alpha: f32,
    pub pass1_edges: Vec<[u32; 2]>,
    pub pass2_edges: Vec<[u32; 2]>,
    pub pruned_edges: Vec<[u32; 2]>,
    pub added_edges: Vec<[u32; 2]>,
    pub pass1_avg_degree: f32,
    pub pass2_avg_degree: f32,
}

/// Single-layer Vamana / DiskANN approximate nearest-neighbor graph index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VamanaIndex {
    data: Vec<f32>,
    dim: usize,
    metric: Metric,
    config: VamanaConfig,
    medoid: u32,
    neighbors: Vec<Vec<u32>>,
    build_time_ms: f64,
}

impl VamanaIndex {
    /// Builds a Vamana graph index from `dataset` using the two-pass DiskANN algorithm.
    pub fn build(dataset: &VectorDataset, metric: Metric, config: VamanaConfig) -> Self {
        Self::build_internal(dataset, metric, config, 0, false).0
    }

    /// Builds a Vamana graph index while capturing Pass 1 (`alpha = 1.0`) vs. Pass 2 (`config.alpha`)
    /// edge diffs, cleanly sampled up to `max_visual_edges`.
    pub fn build_with_prune_diff(
        dataset: &VectorDataset,
        metric: Metric,
        config: VamanaConfig,
        max_visual_edges: usize,
    ) -> (Self, VamanaPruneDiff) {
        let (index, diff) = Self::build_internal(dataset, metric, config, max_visual_edges, true);
        (
            index,
            diff.expect("prune diff must be produced when capture_diff=true"),
        )
    }

    fn build_internal(
        dataset: &VectorDataset,
        metric: Metric,
        config: VamanaConfig,
        max_visual_edges: usize,
        capture_diff: bool,
    ) -> (Self, Option<VamanaPruneDiff>) {
        let timer = Timer::now();
        let n = dataset.len();
        let dim = dataset.dim;
        assert!(dim > 0, "dataset dimension must be positive");

        let data = dataset.data.clone();
        if n == 0 {
            let index = Self {
                data,
                dim,
                metric,
                config,
                medoid: 0,
                neighbors: Vec::new(),
                build_time_ms: timer.elapsed_us() / 1000.0,
            };
            let diff = capture_diff.then_some(VamanaPruneDiff {
                pass1_alpha: 1.0,
                pass2_alpha: config.alpha,
                pass1_edges: Vec::new(),
                pass2_edges: Vec::new(),
                pruned_edges: Vec::new(),
                added_edges: Vec::new(),
                pass1_avg_degree: 0.0,
                pass2_avg_degree: 0.0,
            });
            return (index, diff);
        }

        let medoid = compute_medoid(&data, n, dim, metric);
        let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
        let mut neighbors = init_random_graph(n, config.r_max_degree, &mut rng);
        let mut pass1_adj: Option<Vec<Vec<u32>>> = None;

        if n > 1 && config.r_max_degree > 0 {
            let l_build = config.l_build.max(1);
            let mut order: Vec<u32> = (0..n as u32).collect();
            let mut scratch = BuildScratch::new(n, l_build);

            // Pass 1 (alpha = 1.0) establishes connectivity; Pass 2 (config.alpha) adds shortcuts.
            for (pass_idx, &pass_alpha) in [1.0_f32, config.alpha].iter().enumerate() {
                order.shuffle(&mut rng);
                for &p in &order {
                    let p_idx = p as usize;
                    let p_vec = slice_vec(&data, dim, p_idx);

                    greedy_search_build(
                        &data,
                        dim,
                        metric,
                        &neighbors,
                        medoid,
                        p_vec,
                        l_build,
                        &mut scratch,
                    );

                    robust_prune(
                        &data,
                        dim,
                        metric,
                        &mut neighbors,
                        p,
                        &scratch.visited_nodes,
                        pass_alpha,
                        config.r_max_degree,
                        &mut scratch.candidates,
                        &mut scratch.pruned,
                    );

                    // Add reverse edges (q -> p) and prune q's out-neighborhood if |N_out(q)| > R.
                    let out_p: Vec<u32> = neighbors[p_idx].clone();
                    for q in out_p {
                        let q_idx = q as usize;
                        if q == p || neighbors[q_idx].contains(&p) {
                            continue;
                        }
                        neighbors[q_idx].push(p);
                        if neighbors[q_idx].len() > config.r_max_degree {
                            robust_prune(
                                &data,
                                dim,
                                metric,
                                &mut neighbors,
                                q,
                                &[],
                                pass_alpha,
                                config.r_max_degree,
                                &mut scratch.candidates,
                                &mut scratch.pruned,
                            );
                        }
                    }
                }

                if capture_diff && pass_idx == 0 {
                    pass1_adj = Some(neighbors.clone());
                }
            }
        }

        let diff = capture_diff.then(|| {
            let p1_adj = pass1_adj.as_deref().unwrap_or(&neighbors);
            let all_pass1 = collect_sorted_edges(p1_adj);
            let all_pass2 = collect_sorted_edges(&neighbors);
            let pass1_avg_degree = all_pass1.len() as f32 / n as f32;
            let pass2_avg_degree = all_pass2.len() as f32 / n as f32;
            let (all_pruned, all_added) = diff_sorted_edges(&all_pass1, &all_pass2);

            VamanaPruneDiff {
                pass1_alpha: 1.0,
                pass2_alpha: config.alpha,
                pass1_edges: downsample_edges(all_pass1, max_visual_edges),
                pass2_edges: downsample_edges(all_pass2, max_visual_edges),
                pruned_edges: downsample_edges(all_pruned, max_visual_edges),
                added_edges: downsample_edges(all_added, max_visual_edges),
                pass1_avg_degree,
                pass2_avg_degree,
            }
        });

        let index = Self {
            data,
            dim,
            metric,
            config,
            medoid,
            neighbors,
            build_time_ms: timer.elapsed_us() / 1000.0,
        };
        (index, diff)
    }

    /// Returns the entry medoid node ID.
    pub fn medoid(&self) -> u32 {
        self.medoid
    }

    /// Returns the configuration used to build this index.
    pub fn config(&self) -> VamanaConfig {
        self.config
    }

    /// Returns the measured build time in milliseconds.
    pub fn build_time_ms(&self) -> f64 {
        self.build_time_ms
    }

    /// Returns the out-neighbor slice for node `id`.
    pub fn neighbors(&self, id: usize) -> &[u32] {
        &self.neighbors[id]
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

    /// Searches for the `k` nearest neighbors using explicit beam width `l_search`.
    pub fn search_with_l(&self, query: &[f32], k: usize, l_search: usize) -> Vec<SearchResult> {
        self.search_impl(query, k, l_search, false).0
    }

    /// Searches for the `k` nearest neighbors with explicit beam width `l_search`, returning a step-by-step trace.
    pub fn search_with_l_trace(
        &self,
        query: &[f32],
        k: usize,
        l_search: usize,
    ) -> (Vec<SearchResult>, SearchTrace) {
        let (results, trace) = self.search_impl(query, k, l_search, true);
        (
            results,
            trace.expect("search_impl must return trace when record_trace is true"),
        )
    }

    /// Exports the single-layer Vamana graph topology with `entry_node = medoid`.
    pub fn export_topology(&self) -> GraphTopology {
        let n = self.len();
        let mut edges = Vec::new();
        for (u, nbrs) in self.neighbors.iter().enumerate() {
            let u32_id = u as u32;
            for &v in nbrs {
                edges.push([u32_id, v]);
            }
        }
        GraphTopology {
            max_layer: 0,
            entry_node: self.medoid,
            node_max_layer: vec![0u8; n],
            layer_edges: vec![edges],
        }
    }

    fn search_impl(
        &self,
        query: &[f32],
        k: usize,
        l_search: usize,
        record_trace: bool,
    ) -> (Vec<SearchResult>, Option<SearchTrace>) {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        let timer = Timer::now();
        let n = self.len();
        let param_label = format!("L={l_search}");

        if n == 0 || k == 0 {
            let trace = record_trace.then(|| SearchTrace {
                algorithm: "vamana".to_string(),
                param_label,
                distance_evals: 0,
                elapsed_us: timer.elapsed_us(),
                max_layer: 0,
                entry_node: self.medoid,
                steps: Vec::new(),
                results: Vec::new(),
            });
            return (Vec::new(), trace);
        }

        let l_eff = l_search.max(k).max(1);
        let mut visited = VisitedBitset::new(n);
        let mut beam: Vec<BeamEntry> = Vec::with_capacity(l_eff + 1);
        let mut steps = Vec::new();
        let mut step_idx = 0u32;

        let entry = self.medoid;
        visited.insert(entry as usize);
        let entry_dist = distance(
            self.metric,
            query,
            slice_vec(&self.data, self.dim, entry as usize),
        );
        let mut dist_evals = 1u32;
        let mut best_dist = entry_dist;

        beam.push(BeamEntry {
            distance: entry_dist,
            id: entry,
            parent: None,
            expanded: false,
        });

        if record_trace {
            steps.push(TraceStep {
                step: step_idx,
                kind: TraceStepKind::Enter,
                layer: 0,
                from_node: None,
                to_node: entry,
                distance: entry_dist,
                best_distance: best_dist,
                visited_count: dist_evals,
            });
            step_idx += 1;
        }

        while let Some(pos) = beam.iter().position(|e| !e.expanded) {
            beam[pos].expanded = true;
            let current = beam[pos];

            if record_trace && current.id != entry {
                steps.push(TraceStep {
                    step: step_idx,
                    kind: TraceStepKind::Hop,
                    layer: 0,
                    from_node: current.parent,
                    to_node: current.id,
                    distance: current.distance,
                    best_distance: best_dist,
                    visited_count: dist_evals,
                });
                step_idx += 1;
            }

            for &nb in &self.neighbors[current.id as usize] {
                let nb_idx = nb as usize;
                if !visited.insert(nb_idx) {
                    continue;
                }
                let d = distance(self.metric, query, slice_vec(&self.data, self.dim, nb_idx));
                dist_evals += 1;
                if d < best_dist {
                    best_dist = d;
                }

                if record_trace {
                    steps.push(TraceStep {
                        step: step_idx,
                        kind: TraceStepKind::Evaluate,
                        layer: 0,
                        from_node: Some(current.id),
                        to_node: nb,
                        distance: d,
                        best_distance: best_dist,
                        visited_count: dist_evals,
                    });
                    step_idx += 1;
                }

                insert_beam(&mut beam, l_eff, d, nb, Some(current.id));
            }
        }

        let results: Vec<SearchResult> = beam
            .iter()
            .take(k)
            .map(|e| SearchResult {
                id: e.id,
                distance: e.distance,
            })
            .collect();

        if !record_trace {
            return (results, None);
        }

        for res in &results {
            steps.push(TraceStep {
                step: step_idx,
                kind: TraceStepKind::Result,
                layer: 0,
                from_node: None,
                to_node: res.id,
                distance: res.distance,
                best_distance: best_dist,
                visited_count: dist_evals,
            });
            step_idx += 1;
        }

        let trace = SearchTrace {
            algorithm: "vamana".to_string(),
            param_label,
            distance_evals: dist_evals,
            elapsed_us: timer.elapsed_us(),
            max_layer: 0,
            entry_node: entry,
            steps,
            results: results.clone(),
        };
        (results, Some(trace))
    }
}

impl AnnIndex for VamanaIndex {
    fn name(&self) -> &str {
        "vamana"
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
        let neighbor_bytes: usize = self
            .neighbors
            .iter()
            .map(|nbrs| nbrs.capacity() * std::mem::size_of::<u32>())
            .sum();
        std::mem::size_of::<Self>()
            + self.data.len() * std::mem::size_of::<f32>()
            + self.neighbors.capacity() * std::mem::size_of::<Vec<u32>>()
            + neighbor_bytes
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<SearchResult> {
        self.search_with_l(query, k, self.config.l_search)
    }

    fn search_with_trace(&self, query: &[f32], k: usize) -> (Vec<SearchResult>, SearchTrace) {
        self.search_with_l_trace(query, k, self.config.l_search)
    }
}

#[inline]
fn slice_vec(data: &[f32], dim: usize, id: usize) -> &[f32] {
    let start = id * dim;
    &data[start..start + dim]
}

#[inline]
fn cmp_dist_id(d_a: f32, id_a: u32, d_b: f32, id_b: u32) -> Ordering {
    d_a.total_cmp(&d_b).then_with(|| id_a.cmp(&id_b))
}

#[inline]
fn insert_beam(beam: &mut Vec<BeamEntry>, max_len: usize, d: f32, id: u32, parent: Option<u32>) {
    if beam.len() == max_len {
        let worst = beam[max_len - 1];
        if cmp_dist_id(d, id, worst.distance, worst.id) != Ordering::Less {
            return;
        }
    }

    let pos = beam
        .binary_search_by(|e| cmp_dist_id(e.distance, e.id, d, id))
        .unwrap_or_else(|i| i);

    beam.insert(
        pos,
        BeamEntry {
            distance: d,
            id,
            parent,
            expanded: false,
        },
    );
    if beam.len() > max_len {
        beam.pop();
    }
}

/// Computes the dataset medoid: the vector closest to the arithmetic centroid under `metric`.
fn compute_medoid(data: &[f32], n: usize, dim: usize, metric: Metric) -> u32 {
    if n <= 1 {
        return 0;
    }

    let mut acc = vec![0.0_f64; dim];
    for chunk in data.chunks_exact(dim) {
        for (sum, &val) in acc.iter_mut().zip(chunk.iter()) {
            *sum += val as f64;
        }
    }
    let inv_n = 1.0 / (n as f64);
    let centroid: Vec<f32> = acc.into_iter().map(|s| (s * inv_n) as f32).collect();

    let mut best_id = 0u32;
    let mut best_dist = f32::INFINITY;
    for id in 0..n {
        let d = distance(metric, &centroid, slice_vec(data, dim, id));
        if d < best_dist {
            best_dist = d;
            best_id = id as u32;
        }
    }
    best_id
}

/// Initializes a random `min(R, n - 1)`-regular directed out-graph without self-loops.
fn init_random_graph(n: usize, r_max_degree: usize, rng: &mut ChaCha8Rng) -> Vec<Vec<u32>> {
    let r_eff = r_max_degree.min(n.saturating_sub(1));
    if r_eff == 0 {
        return vec![Vec::new(); n];
    }

    (0..n)
        .map(|p| {
            let mut nbrs: Vec<u32> = sample(rng, n - 1, r_eff)
                .into_iter()
                .map(|idx| {
                    if idx >= p {
                        (idx + 1) as u32
                    } else {
                        idx as u32
                    }
                })
                .collect();
            nbrs.shrink_to_fit();
            nbrs
        })
        .collect()
}

/// Runs `GreedySearch(start, query, 1, L)` during build, recording all expanded nodes in `scratch.visited_nodes`.
#[allow(clippy::too_many_arguments)]
fn greedy_search_build(
    data: &[f32],
    dim: usize,
    metric: Metric,
    neighbors: &[Vec<u32>],
    start: u32,
    query: &[f32],
    l_build: usize,
    scratch: &mut BuildScratch,
) {
    let stamp = scratch.next_stamp();
    scratch.beam.clear();
    scratch.visited_nodes.clear();

    scratch.visited_stamp[start as usize] = stamp;
    let d0 = distance(metric, query, slice_vec(data, dim, start as usize));
    scratch.beam.push(BeamEntry {
        distance: d0,
        id: start,
        parent: None,
        expanded: false,
    });

    while let Some(pos) = scratch.beam.iter().position(|e| !e.expanded) {
        scratch.beam[pos].expanded = true;
        let current_id = scratch.beam[pos].id;
        scratch.visited_nodes.push(current_id);

        for &nb in &neighbors[current_id as usize] {
            let nb_idx = nb as usize;
            if scratch.visited_stamp[nb_idx] == stamp {
                continue;
            }
            scratch.visited_stamp[nb_idx] = stamp;
            let d = distance(metric, query, slice_vec(data, dim, nb_idx));
            insert_beam(&mut scratch.beam, l_build, d, nb, None);
        }
    }
}

/// Algorithm 2 (`RobustPrune`) from Subramanya et al. (DiskANN / Vamana).
///
/// Updates `neighbors[p]` in place from `(candidate_set ∪ N_out(p)) \ {p}` while enforcing
/// `|N_out(p)| <= r_max_degree`.
#[allow(clippy::too_many_arguments)]
fn robust_prune(
    data: &[f32],
    dim: usize,
    metric: Metric,
    neighbors: &mut [Vec<u32>],
    p: u32,
    candidate_set: &[u32],
    alpha: f32,
    r_max_degree: usize,
    candidates_buf: &mut Vec<(f32, u32)>,
    pruned_buf: &mut Vec<bool>,
) {
    let p_idx = p as usize;
    if r_max_degree == 0 {
        neighbors[p_idx].clear();
        return;
    }

    let p_vec = slice_vec(data, dim, p_idx);

    candidates_buf.clear();
    for &v in candidate_set {
        if v != p {
            candidates_buf.push((0.0, v));
        }
    }
    for &v in &neighbors[p_idx] {
        if v != p {
            candidates_buf.push((0.0, v));
        }
    }

    // Deduplicate candidate IDs before computing pairwise distances to `p`.
    candidates_buf.sort_unstable_by_key(|&(_, id)| id);
    candidates_buf.dedup_by_key(|entry| entry.1);

    for (d, id) in candidates_buf.iter_mut() {
        *d = distance(metric, p_vec, slice_vec(data, dim, *id as usize));
    }
    candidates_buf.sort_unstable_by(|&(d_a, id_a), &(d_b, id_b)| cmp_dist_id(d_a, id_a, d_b, id_b));

    pruned_buf.clear();
    pruned_buf.resize(candidates_buf.len(), false);

    let mut new_out = Vec::with_capacity(r_max_degree.min(candidates_buf.len()));

    for i in 0..candidates_buf.len() {
        if pruned_buf[i] {
            continue;
        }
        let (_, p_star) = candidates_buf[i];
        new_out.push(p_star);
        if new_out.len() == r_max_degree {
            break;
        }

        let p_star_vec = slice_vec(data, dim, p_star as usize);
        for j in (i + 1)..candidates_buf.len() {
            if pruned_buf[j] {
                continue;
            }
            let (d_p_prime, p_prime) = candidates_buf[j];
            let d_star_prime = distance(metric, p_star_vec, slice_vec(data, dim, p_prime as usize));
            let should_prune = if d_star_prime >= 0.0 && d_p_prime >= 0.0 {
                alpha * d_star_prime <= d_p_prime
            } else {
                // Negative distances (Metric::Dot) invert scaling under alpha > 1.
                d_star_prime <= d_p_prime
            };
            if should_prune {
                pruned_buf[j] = true;
            }
        }
    }

    neighbors[p_idx] = new_out;
}

fn collect_sorted_edges(adj: &[Vec<u32>]) -> Vec<[u32; 2]> {
    let total: usize = adj.iter().map(Vec::len).sum();
    let mut edges = Vec::with_capacity(total);
    for (u, nbrs) in adj.iter().enumerate() {
        let u32_id = u as u32;
        for &v in nbrs {
            edges.push([u32_id, v]);
        }
    }
    edges.sort_unstable();
    edges.dedup();
    edges
}

fn diff_sorted_edges(pass1: &[[u32; 2]], pass2: &[[u32; 2]]) -> (Vec<[u32; 2]>, Vec<[u32; 2]>) {
    let mut pruned = Vec::new();
    let mut added = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < pass1.len() && j < pass2.len() {
        match pass1[i].cmp(&pass2[j]) {
            Ordering::Less => {
                pruned.push(pass1[i]);
                i += 1;
            }
            Ordering::Greater => {
                added.push(pass2[j]);
                j += 1;
            }
            Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    pruned.extend_from_slice(&pass1[i..]);
    added.extend_from_slice(&pass2[j..]);
    (pruned, added)
}

fn downsample_edges(edges: Vec<[u32; 2]>, max_edges: usize) -> Vec<[u32; 2]> {
    if max_edges == 0 {
        return Vec::new();
    }
    if edges.len() <= max_edges {
        return edges;
    }
    let len = edges.len() as u64;
    let cap = max_edges as u64;
    (0..max_edges)
        .map(|i| edges[((i as u64 * len) / cap) as usize])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ann_core::{compute_ground_truth, recall_at_k, BruteForceIndex};

    #[test]
    fn empty_and_tiny_dataset_edge_cases() {
        let empty = VectorDataset::new(8, Vec::new(), Vec::new()).unwrap();
        let idx_empty = VamanaIndex::build(&empty, Metric::L2, VamanaConfig::default());
        assert_eq!(idx_empty.len(), 0);
        assert!(idx_empty.is_empty());
        assert_eq!(idx_empty.dim(), 8);
        let q = vec![0.0_f32; 8];
        assert!(idx_empty.search(&q, 5).is_empty());
        let (res, trace) = idx_empty.search_with_trace(&q, 5);
        assert!(res.is_empty());
        assert!(trace.steps.is_empty());
        let topo_empty = idx_empty.export_topology();
        assert_eq!(topo_empty.max_layer, 0);
        assert!(topo_empty.node_max_layer.is_empty());
        assert_eq!(topo_empty.layer_edges.len(), 1);
        assert!(topo_empty.layer_edges[0].is_empty());

        // Single-vector dataset
        let single = VectorDataset::new(4, vec![1.0, 2.0, 3.0, 4.0], Vec::new()).unwrap();
        let idx_single = VamanaIndex::build(&single, Metric::L2, VamanaConfig::default());
        assert_eq!(idx_single.len(), 1);
        assert_eq!(idx_single.medoid(), 0);
        assert!(idx_single.neighbors(0).is_empty());
        let res_single = idx_single.search(&[1.0, 2.0, 3.0, 4.0], 5);
        assert_eq!(res_single.len(), 1);
        assert_eq!(res_single[0].id, 0);
        assert!(res_single[0].distance < 1e-6);

        // Small dataset with n < R (n = 10, R = 32)
        let small = VectorDataset::generate_clustered(10, 16, 3, 7);
        let cfg = VamanaConfig {
            r_max_degree: 32,
            ..VamanaConfig::default()
        };
        let idx_small = VamanaIndex::build(&small, Metric::L2, cfg);
        let bf_small = BruteForceIndex::build(&small, Metric::L2);
        for id in 0..small.len() {
            assert!(idx_small.neighbors(id).len() <= cfg.r_max_degree);
            assert!(!idx_small.neighbors(id).contains(&(id as u32)));
        }
        let q_small = small.get(3);
        let got = idx_small.search(q_small, 10);
        let truth = bf_small.search(q_small, 10);
        assert_eq!(got.len(), 10);
        assert_eq!(got[0].id, 3);
        let truth_ids: Vec<u32> = truth.iter().map(|r| r.id).collect();
        assert!((recall_at_k(&got, &truth_ids, 10) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn degree_invariant_and_topology_valid() {
        let ds = VectorDataset::generate_clustered(400, 32, 8, 99);
        let cfg = VamanaConfig {
            r_max_degree: 24,
            l_build: 48,
            l_search: 48,
            alpha: 1.2,
            seed: 42,
        };
        let idx = VamanaIndex::build(&ds, Metric::L2, cfg);
        assert_eq!(idx.name(), "vamana");
        assert_eq!(idx.len(), 400);
        assert_eq!(idx.dim(), 32);
        assert!(idx.memory_bytes() > 0);

        for u in 0..idx.len() {
            let nbrs = idx.neighbors(u);
            assert!(
                nbrs.len() <= cfg.r_max_degree,
                "node {u} degree {} exceeds R={}",
                nbrs.len(),
                cfg.r_max_degree
            );
            assert!(!nbrs.contains(&(u as u32)), "self-loop on node {u}");
            let mut dedup = nbrs.to_vec();
            dedup.sort_unstable();
            dedup.dedup();
            assert_eq!(dedup.len(), nbrs.len(), "duplicate neighbor on node {u}");
        }

        let topo = idx.export_topology();
        assert_eq!(topo.max_layer, 0);
        assert_eq!(topo.entry_node, idx.medoid());
        assert_eq!(topo.node_max_layer.len(), 400);
        assert!(topo.node_max_layer.iter().all(|&l| l == 0));
        assert_eq!(topo.layer_edges.len(), 1);
        assert!(!topo.layer_edges[0].is_empty());
    }

    #[test]
    fn trace_emits_enter_evaluate_hop_and_result() {
        let ds = VectorDataset::generate_clustered(300, 32, 8, 17);
        let idx = VamanaIndex::build(&ds, Metric::L2, VamanaConfig::default());
        let query = ds.get(123);

        let direct = idx.search_with_l(query, 10, 48);
        let (traced, trace) = idx.search_with_l_trace(query, 10, 48);
        assert_eq!(direct, traced);
        assert_eq!(trace.algorithm, "vamana");
        assert_eq!(trace.max_layer, 0);
        assert_eq!(trace.entry_node, idx.medoid());
        assert_eq!(trace.results, traced);
        assert!(trace.distance_evals > 0);

        let first = trace.steps.first().expect("must have Enter step");
        assert_eq!(first.kind, TraceStepKind::Enter);
        assert_eq!(first.layer, 0);
        assert_eq!(first.to_node, idx.medoid());

        let has_eval = trace
            .steps
            .iter()
            .any(|s| s.kind == TraceStepKind::Evaluate);
        let has_hop = trace.steps.iter().any(|s| s.kind == TraceStepKind::Hop);
        assert!(has_eval, "expected Evaluate steps in trace");
        assert!(has_hop, "expected Hop steps in trace");

        let result_steps: Vec<_> = trace
            .steps
            .iter()
            .filter(|s| s.kind == TraceStepKind::Result)
            .collect();
        assert_eq!(result_steps.len(), 10);
    }

    fn verify_oracle_for_metric(metric: Metric) {
        let ds = VectorDataset::generate_clustered(1000, 64, 16, 42);
        let bf = BruteForceIndex::build(&ds, metric);
        let cfg = VamanaConfig::default();
        let idx = VamanaIndex::build(&ds, metric, cfg);

        // Degree invariant
        for u in 0..idx.len() {
            assert!(idx.neighbors(u).len() <= cfg.r_max_degree);
        }

        // Held-out queries with wider perturbation so recall progression across L is observable.
        let mut rng = ChaCha8Rng::seed_from_u64(1337);
        use rand::Rng;
        let queries: Vec<Vec<f32>> = (0..100)
            .map(|i| {
                ds.get((i * 10) % ds.len())
                    .iter()
                    .map(|&v| v + rng.gen_range(-0.45_f32..0.45_f32))
                    .collect()
            })
            .collect();

        let gt = compute_ground_truth(&bf, &queries, 10);
        let l_values = [16usize, 32, 64, 128];
        let mut recalls = Vec::with_capacity(l_values.len());

        for &l_search in &l_values {
            let sum_recall: f64 = queries
                .iter()
                .zip(gt.iter())
                .map(|(q, truth)| {
                    let pred = idx.search_with_l(q, 10, l_search);
                    recall_at_k(&pred, truth, 10)
                })
                .sum();
            let avg_recall = sum_recall / (queries.len() as f64);
            recalls.push(avg_recall);
        }

        eprintln!("Oracle {metric:?} Recall@10 across L={l_values:?}: {recalls:?}");

        // Recall improves across l_search = 16, 32, 64, 128
        for w in recalls.windows(2) {
            assert!(
                w[1] + 1e-6 >= w[0],
                "metric {metric:?}: recall did not remain non-decreasing across L={l_values:?}: {recalls:?}"
            );
        }
        assert!(
            recalls.last().unwrap() > recalls.first().unwrap() || *recalls.first().unwrap() >= 0.99,
            "metric {metric:?}: recall at L=128 should improve over L=16: {recalls:?}"
        );
        // Recall@10 >= 0.92 at default l_search = 64 (and 128)
        assert!(
            recalls[2] >= 0.92,
            "metric {metric:?}: Recall@10 at L=64 was {:.4} (< 0.92); all={recalls:?}",
            recalls[2]
        );
        assert!(
            recalls[3] >= 0.92,
            "metric {metric:?}: Recall@10 at L=128 was {:.4} (< 0.92); all={recalls:?}",
            recalls[3]
        );
    }

    #[test]
    fn oracle_recall_l2_and_cosine() {
        verify_oracle_for_metric(Metric::L2);
        verify_oracle_for_metric(Metric::Cosine);
    }

    #[test]
    fn dot_metric_and_small_l_search_work() {
        let ds = VectorDataset::generate_clustered(120, 16, 4, 77);
        let idx = VamanaIndex::build(&ds, Metric::Dot, VamanaConfig::default());
        let res = idx.search_with_l(ds.get(5), 10, 4);
        assert_eq!(res.len(), 10);
        for w in res.windows(2) {
            assert!(w[0].distance <= w[1].distance);
        }
    }

    #[test]
    fn build_with_prune_diff_captures_pruned_and_added_edges() {
        let ds = VectorDataset::generate_clustered(300, 32, 8, 42);
        let cfg = VamanaConfig {
            r_max_degree: 24,
            l_build: 48,
            l_search: 48,
            alpha: 1.2,
            seed: 42,
        };
        let baseline = VamanaIndex::build(&ds, Metric::L2, cfg);
        let (idx, diff) = VamanaIndex::build_with_prune_diff(&ds, Metric::L2, cfg, 2500);

        assert_eq!(idx.export_topology(), baseline.export_topology());
        assert!((diff.pass1_alpha - 1.0).abs() < 1e-6);
        assert!((diff.pass2_alpha - cfg.alpha).abs() < 1e-6);
        assert!(diff.pass1_avg_degree > 0.0);
        assert!(diff.pass2_avg_degree > 0.0);
        assert!(!diff.pass1_edges.is_empty());
        assert!(!diff.pass2_edges.is_empty());
        assert!(
            !diff.pruned_edges.is_empty(),
            "expected pruned_edges to be non-empty"
        );
        assert!(
            !diff.added_edges.is_empty(),
            "expected added_edges to be non-empty"
        );
        assert!(diff.pass1_edges.len() <= 2500);
        assert!(diff.pass2_edges.len() <= 2500);
        assert!(diff.pruned_edges.len() <= 2500);
        assert!(diff.added_edges.len() <= 2500);
        println!(
            "VamanaPruneDiff (n=300, R={}): pass1_avg_deg={:.2}, pass2_avg_deg={:.2}, pass1_edges={}, pass2_edges={}, pruned={}, added={}",
            cfg.r_max_degree,
            diff.pass1_avg_degree,
            diff.pass2_avg_degree,
            diff.pass1_edges.len(),
            diff.pass2_edges.len(),
            diff.pruned_edges.len(),
            diff.added_edges.len()
        );

        let n = ds.len() as u32;
        for edge in diff
            .pass1_edges
            .iter()
            .chain(diff.pass2_edges.iter())
            .chain(diff.pruned_edges.iter())
            .chain(diff.added_edges.iter())
        {
            assert!(edge[0] < n && edge[1] < n, "invalid node id in {edge:?}");
            assert_ne!(edge[0], edge[1], "unexpected self-loop {edge:?}");
        }

        // Empty dataset edge case
        let empty = VectorDataset::new(8, Vec::new(), Vec::new()).unwrap();
        let (empty_idx, empty_diff) =
            VamanaIndex::build_with_prune_diff(&empty, Metric::L2, cfg, 2500);
        assert!(empty_idx.is_empty());
        assert!(empty_diff.pass1_edges.is_empty());
        assert!(empty_diff.pass2_edges.is_empty());
        assert!(empty_diff.pruned_edges.is_empty());
        assert!(empty_diff.added_edges.is_empty());
        assert_eq!(empty_diff.pass1_avg_degree, 0.0);
        assert_eq!(empty_diff.pass2_avg_degree, 0.0);
    }
}
