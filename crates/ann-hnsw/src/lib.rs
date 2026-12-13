use std::cmp::Ordering;
use std::collections::BinaryHeap;

use ann_core::{
    distance, AnnIndex, GraphTopology, IndexStats, Metric, SearchResult, SearchTrace, Timer,
    TraceStep, TraceStepKind, VectorDataset,
};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

const MAX_LAYER_CAP: u8 = 16;

/// Configuration parameters for building and querying an [`HnswIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HnswConfig {
    /// Target number of bi-directional links per node on layers > 0 (and initial links on layer 0).
    pub m: usize,
    /// Maximum number of links per node on layer 0.
    pub m_max0: usize,
    /// Beam width during index construction.
    pub ef_construction: usize,
    /// Default beam width during search.
    pub ef_search: usize,
    /// Deterministic PRNG seed for layer assignment.
    pub seed: u64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 16,
            m_max0: 32,
            ef_construction: 128,
            ef_search: 64,
            seed: 42,
        }
    }
}

/// Min-heap candidate ordered by `(distance, id)` (smallest distance pops first).
#[derive(Debug, Clone, Copy)]
struct MinCandidate {
    distance: f32,
    id: u32,
    parent: Option<u32>,
}

impl PartialEq for MinCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.distance.to_bits() == other.distance.to_bits()
    }
}

impl Eq for MinCandidate {}

impl Ord for MinCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| other.id.cmp(&self.id))
    }
}

impl PartialOrd for MinCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Max-heap entry ordered by `(distance, id)` (largest distance pops first).
#[derive(Debug, Clone, Copy)]
struct MaxCandidate {
    distance: f32,
    id: u32,
}

impl PartialEq for MaxCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.distance.to_bits() == other.distance.to_bits()
    }
}

impl Eq for MaxCandidate {}

impl Ord for MaxCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for MaxCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Reusable O(1)-reset stamp array for visited tracking during index build.
struct VisitedMarks {
    marks: Vec<u32>,
    stamp: u32,
}

impl VisitedMarks {
    fn new(capacity: usize) -> Self {
        Self {
            marks: vec![0; capacity],
            stamp: 1,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.marks.fill(0);
            self.stamp = 1;
        }
    }

    #[inline]
    fn visit(&mut self, id: usize) -> bool {
        if self.marks[id] == self.stamp {
            false
        } else {
            self.marks[id] = self.stamp;
            true
        }
    }
}

/// Compact bitset for visited tracking during read-only search.
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn new(num_bits: usize) -> Self {
        let words = num_bits.div_ceil(64);
        Self {
            words: vec![0; words],
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    fn visit(&mut self, id: usize) -> bool {
        let word = id >> 6;
        let mask = 1u64 << (id & 63);
        let entry = &mut self.words[word];
        if (*entry & mask) != 0 {
            false
        } else {
            *entry |= mask;
            true
        }
    }
}

/// Hierarchical Navigable Small World (Malkov & Yashunin, 2018) approximate nearest-neighbor index.
#[derive(Debug, Clone)]
pub struct HnswIndex {
    data: Vec<f32>,
    dim: usize,
    metric: Metric,
    config: HnswConfig,
    /// Per-node adjacency lists: `neighbors[node_id][layer]`.
    neighbors: Vec<Vec<Vec<u32>>>,
    node_levels: Vec<u8>,
    entry_node: Option<u32>,
    max_layer: u8,
    build_time_ms: f64,
}

impl HnswIndex {
    /// Builds an HNSW index by cloning vectors from `dataset`.
    pub fn build(dataset: &VectorDataset, metric: Metric, config: HnswConfig) -> Self {
        Self::build_from_raw(dataset.data.clone(), dataset.dim, metric, config)
    }

    /// Builds an HNSW index directly from owned row-major `data`.
    ///
    /// Panics if `dim == 0` or `data.len()` is not divisible by `dim`.
    pub fn build_from_raw(data: Vec<f32>, dim: usize, metric: Metric, config: HnswConfig) -> Self {
        assert!(dim > 0, "dim must be positive");
        assert_eq!(data.len() % dim, 0, "data length must be divisible by dim");

        let timer = Timer::now();
        let n = data.len() / dim;
        let m = config.m.max(1);
        let m_max0 = config.m_max0.max(1);
        let ef_construction = config.ef_construction.max(1);
        let m_l = if m <= 1 { 0.0 } else { 1.0 / (m as f64).ln() };

        let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
        let mut node_levels = Vec::with_capacity(n);
        let mut neighbors = Vec::with_capacity(n);
        for _ in 0..n {
            let lvl = sample_level(&mut rng, m_l);
            node_levels.push(lvl);
            neighbors.push(vec![Vec::new(); lvl as usize + 1]);
        }

        let mut index = Self {
            data,
            dim,
            metric,
            config,
            neighbors,
            node_levels,
            entry_node: None,
            max_layer: 0,
            build_time_ms: 0.0,
        };

        if n > 0 {
            let mut visited = VisitedMarks::new(n);
            index.entry_node = Some(0);
            index.max_layer = index.node_levels[0];

            for id in 1..n {
                index.insert_node(id, m, m_max0, ef_construction, &mut visited);
            }
        }

        index.build_time_ms = timer.elapsed_us() / 1000.0;
        index
    }

    /// Returns the configuration used to build this index.
    pub fn config(&self) -> &HnswConfig {
        &self.config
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

    /// Returns the maximum layer assigned to each node.
    pub fn node_levels(&self) -> &[u8] {
        &self.node_levels
    }

    /// Returns the neighbor IDs of `node_id` at `layer` (empty if `layer` exceeds node's max layer).
    pub fn neighbors(&self, node_id: usize, layer: u8) -> &[u32] {
        self.neighbors
            .get(node_id)
            .and_then(|layers| layers.get(layer as usize))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Searches for the `k` nearest neighbors using explicit beam width `ef`.
    pub fn search_with_ef(&self, query: &[f32], k: usize, ef: usize) -> Vec<SearchResult> {
        let (results, _) = self.search_internal::<false>(query, k, ef);
        results
    }

    /// Searches for the `k` nearest neighbors using explicit beam width `ef` and records a full trace.
    pub fn search_with_ef_trace(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
    ) -> (Vec<SearchResult>, SearchTrace) {
        let (results, trace) = self.search_internal::<true>(query, k, ef);
        (
            results,
            trace.expect("trace must be recorded when TRACE=true"),
        )
    }

    /// Exports the multi-layer HNSW graph topology for visualization and inspection.
    pub fn export_topology(&self) -> GraphTopology {
        let Some(entry_node) = self.entry_node else {
            return GraphTopology {
                max_layer: 0,
                entry_node: 0,
                node_max_layer: Vec::new(),
                layer_edges: Vec::new(),
            };
        };

        let num_layers = self.max_layer as usize + 1;
        let mut layer_edges = vec![Vec::new(); num_layers];
        for (u, node_layers) in self.neighbors.iter().enumerate() {
            let u32_id = u as u32;
            for (layer, adj) in node_layers.iter().enumerate() {
                for &v in adj {
                    layer_edges[layer].push([u32_id, v]);
                }
            }
        }

        GraphTopology {
            max_layer: self.max_layer,
            entry_node,
            node_max_layer: self.node_levels.clone(),
            layer_edges,
        }
    }

    #[inline]
    fn vector(&self, id: usize) -> &[f32] {
        let start = id * self.dim;
        &self.data[start..start + self.dim]
    }

    fn insert_node(
        &mut self,
        id: usize,
        m: usize,
        m_max0: usize,
        ef_construction: usize,
        visited: &mut VisitedMarks,
    ) {
        let level = self.node_levels[id];
        let q_id = id as u32;
        let mut curr_obj = self.entry_node.expect("entry_node must exist");
        let mut curr_dist = distance(self.metric, self.vector(id), self.vector(curr_obj as usize));

        // Phase 1: greedy descent (ef=1) from top layer down to level + 1.
        for lc in ((level as usize + 1)..=(self.max_layer as usize)).rev() {
            (curr_obj, curr_dist) = self.greedy_search_layer(id, curr_obj, curr_dist, lc, visited);
        }

        // Phase 2: beam search + heuristic pruning on min(level, max_layer) ..= 0.
        let top_insert_layer = (level.min(self.max_layer)) as usize;
        for lc in (0..=top_insert_layer).rev() {
            let m_max = if lc == 0 { m_max0 } else { m };
            let m_select = m.min(m_max);

            let candidates =
                self.search_layer_build(id, curr_obj, curr_dist, ef_construction, lc, visited);
            if let Some(&(best_dist, best_id)) = candidates.first() {
                curr_obj = best_id;
                curr_dist = best_dist;
            }

            let selected = self.select_neighbors_heuristic(q_id, &candidates, m_select);
            self.neighbors[id][lc] = selected.clone();

            for &nb_id in &selected {
                let nb_idx = nb_id as usize;
                let adj = &mut self.neighbors[nb_idx][lc];
                if !adj.contains(&q_id) {
                    adj.push(q_id);
                }
                if adj.len() > m_max {
                    let nb_vec = &self.data[nb_idx * self.dim..(nb_idx + 1) * self.dim];
                    let mut nb_candidates: Vec<(f32, u32)> = adj
                        .iter()
                        .copied()
                        .map(|other_id| {
                            let other_idx = other_id as usize;
                            let other_vec =
                                &self.data[other_idx * self.dim..(other_idx + 1) * self.dim];
                            (distance(self.metric, nb_vec, other_vec), other_id)
                        })
                        .collect();
                    nb_candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    let pruned = self.select_neighbors_heuristic(nb_id, &nb_candidates, m_max);
                    self.neighbors[nb_idx][lc] = pruned;
                }
            }
        }

        if level > self.max_layer {
            self.max_layer = level;
            self.entry_node = Some(q_id);
        }
    }

    fn greedy_search_layer(
        &self,
        query_id: usize,
        mut curr_obj: u32,
        mut curr_dist: f32,
        layer: usize,
        visited: &mut VisitedMarks,
    ) -> (u32, f32) {
        visited.clear();
        visited.visit(curr_obj as usize);
        let q_vec = self.vector(query_id);

        loop {
            let mut changed = false;
            for &nb in &self.neighbors[curr_obj as usize][layer] {
                if !visited.visit(nb as usize) {
                    continue;
                }
                let d = distance(self.metric, q_vec, self.vector(nb as usize));
                if d < curr_dist {
                    curr_dist = d;
                    curr_obj = nb;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        (curr_obj, curr_dist)
    }

    fn search_layer_build(
        &self,
        query_id: usize,
        entry_id: u32,
        entry_dist: f32,
        ef: usize,
        layer: usize,
        visited: &mut VisitedMarks,
    ) -> Vec<(f32, u32)> {
        visited.clear();
        visited.visit(entry_id as usize);
        visited.visit(query_id);

        let q_vec = self.vector(query_id);
        let mut candidates = BinaryHeap::new();
        let mut results = BinaryHeap::new();

        candidates.push(MinCandidate {
            distance: entry_dist,
            id: entry_id,
            parent: None,
        });
        results.push(MaxCandidate {
            distance: entry_dist,
            id: entry_id,
        });

        while let Some(c) = candidates.pop() {
            let f_dist = results.peek().map_or(f32::INFINITY, |x| x.distance);
            if results.len() >= ef && c.distance > f_dist {
                break;
            }

            for &nb in &self.neighbors[c.id as usize][layer] {
                if !visited.visit(nb as usize) {
                    continue;
                }
                let d = distance(self.metric, q_vec, self.vector(nb as usize));
                let worst_dist = results.peek().map_or(f32::INFINITY, |x| x.distance);
                if results.len() < ef || d < worst_dist {
                    candidates.push(MinCandidate {
                        distance: d,
                        id: nb,
                        parent: None,
                    });
                    results.push(MaxCandidate {
                        distance: d,
                        id: nb,
                    });
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut sorted: Vec<(f32, u32)> = results.into_iter().map(|e| (e.distance, e.id)).collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        sorted
    }

    /// `SELECT-NEIGHBORS-HEURISTIC` (Algorithm 4, Malkov & Yashunin 2018) with
    /// `keepPrunedConnections = true`. Expects `candidates` sorted ascending by `(distance, id)`.
    fn select_neighbors_heuristic(
        &self,
        base_id: u32,
        candidates: &[(f32, u32)],
        max_conn: usize,
    ) -> Vec<u32> {
        if max_conn == 0 || candidates.is_empty() {
            return Vec::new();
        }

        let mut selected: Vec<(f32, u32)> = Vec::with_capacity(max_conn);
        let mut discarded: Vec<(f32, u32)> = Vec::new();

        for &(dist_to_base, cand_id) in candidates {
            if cand_id == base_id {
                continue;
            }
            if selected.iter().any(|&(_, sid)| sid == cand_id) {
                continue;
            }
            if selected.len() >= max_conn {
                break;
            }

            let cand_vec = self.vector(cand_id as usize);
            let mut diverse = true;
            for &(_, sel_id) in &selected {
                let d_cand_sel = distance(self.metric, cand_vec, self.vector(sel_id as usize));
                if d_cand_sel < dist_to_base {
                    diverse = false;
                    break;
                }
            }

            if diverse {
                selected.push((dist_to_base, cand_id));
            } else {
                discarded.push((dist_to_base, cand_id));
            }
        }

        for &(_, cand_id) in &discarded {
            if selected.len() >= max_conn {
                break;
            }
            if !selected.iter().any(|&(_, sid)| sid == cand_id) {
                selected.push((0.0, cand_id));
            }
        }

        selected.into_iter().map(|(_, id)| id).collect()
    }

    fn search_internal<const TRACE: bool>(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
    ) -> (Vec<SearchResult>, Option<SearchTrace>) {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        let timer = Timer::now();
        let n = self.len();

        let Some(entry_node) = self.entry_node else {
            let trace = TRACE.then(|| SearchTrace {
                algorithm: "hnsw".to_string(),
                param_label: format!("ef={ef}"),
                distance_evals: 0,
                elapsed_us: timer.elapsed_us(),
                max_layer: 0,
                entry_node: 0,
                steps: Vec::new(),
                results: Vec::new(),
            });
            return (Vec::new(), trace);
        };

        if n == 0 || k == 0 {
            let trace = TRACE.then(|| SearchTrace {
                algorithm: "hnsw".to_string(),
                param_label: format!("ef={ef}"),
                distance_evals: 0,
                elapsed_us: timer.elapsed_us(),
                max_layer: self.max_layer,
                entry_node,
                steps: Vec::new(),
                results: Vec::new(),
            });
            return (Vec::new(), trace);
        }

        let ef_eff = ef.max(k);
        let mut layer_visited = BitSet::new(n);
        let mut unique_visited = if TRACE { Some(BitSet::new(n)) } else { None };
        let mut unique_visited_count = 0u32;
        let mut distance_evals = 0u32;
        let mut steps = Vec::new();
        let mut step_idx = 0u32;

        let mut curr_obj = entry_node;
        let mut curr_dist = distance(self.metric, query, self.vector(curr_obj as usize));
        let mut best_distance = curr_dist;
        distance_evals += 1;
        if let Some(uv) = unique_visited.as_mut() {
            if uv.visit(curr_obj as usize) {
                unique_visited_count += 1;
            }
        }

        if TRACE {
            steps.push(TraceStep {
                step: step_idx,
                kind: TraceStepKind::Enter,
                layer: self.max_layer,
                from_node: None,
                to_node: curr_obj,
                distance: curr_dist,
                best_distance,
                visited_count: unique_visited_count,
            });
            step_idx += 1;
        }

        // Upper layers 1..=max_layer: greedy ef=1 descent.
        for lc in (1..=(self.max_layer as usize)).rev() {
            layer_visited.clear();
            layer_visited.visit(curr_obj as usize);

            loop {
                let prev_obj = curr_obj;
                for &nb in &self.neighbors[prev_obj as usize][lc] {
                    if !layer_visited.visit(nb as usize) {
                        continue;
                    }
                    let d = distance(self.metric, query, self.vector(nb as usize));
                    distance_evals += 1;
                    if d < best_distance {
                        best_distance = d;
                    }
                    if let Some(uv) = unique_visited.as_mut() {
                        if uv.visit(nb as usize) {
                            unique_visited_count += 1;
                        }
                    }

                    if TRACE {
                        steps.push(TraceStep {
                            step: step_idx,
                            kind: TraceStepKind::Evaluate,
                            layer: lc as u8,
                            from_node: Some(prev_obj),
                            to_node: nb,
                            distance: d,
                            best_distance,
                            visited_count: unique_visited_count,
                        });
                        step_idx += 1;
                    }

                    if d < curr_dist {
                        curr_dist = d;
                        curr_obj = nb;
                    }
                }

                if curr_obj != prev_obj {
                    if TRACE {
                        steps.push(TraceStep {
                            step: step_idx,
                            kind: TraceStepKind::Hop,
                            layer: lc as u8,
                            from_node: Some(prev_obj),
                            to_node: curr_obj,
                            distance: curr_dist,
                            best_distance,
                            visited_count: unique_visited_count,
                        });
                        step_idx += 1;
                    }
                } else {
                    break;
                }
            }

            if TRACE {
                steps.push(TraceStep {
                    step: step_idx,
                    kind: TraceStepKind::LayerDescend,
                    layer: (lc - 1) as u8,
                    from_node: Some(curr_obj),
                    to_node: curr_obj,
                    distance: curr_dist,
                    best_distance,
                    visited_count: unique_visited_count,
                });
                step_idx += 1;
            }
        }

        // Layer 0: beam search with width ef_eff.
        layer_visited.clear();
        layer_visited.visit(curr_obj as usize);

        let mut candidates = BinaryHeap::new();
        let mut results_heap = BinaryHeap::new();
        candidates.push(MinCandidate {
            distance: curr_dist,
            id: curr_obj,
            parent: None,
        });
        results_heap.push(MaxCandidate {
            distance: curr_dist,
            id: curr_obj,
        });

        while let Some(c) = candidates.pop() {
            let f_dist = results_heap.peek().map_or(f32::INFINITY, |x| x.distance);
            if results_heap.len() >= ef_eff && c.distance > f_dist {
                break;
            }

            if TRACE && c.parent.is_some() {
                steps.push(TraceStep {
                    step: step_idx,
                    kind: TraceStepKind::Hop,
                    layer: 0,
                    from_node: c.parent,
                    to_node: c.id,
                    distance: c.distance,
                    best_distance,
                    visited_count: unique_visited_count,
                });
                step_idx += 1;
            }

            for &nb in &self.neighbors[c.id as usize][0] {
                if !layer_visited.visit(nb as usize) {
                    continue;
                }
                let d = distance(self.metric, query, self.vector(nb as usize));
                distance_evals += 1;
                if d < best_distance {
                    best_distance = d;
                }
                if let Some(uv) = unique_visited.as_mut() {
                    if uv.visit(nb as usize) {
                        unique_visited_count += 1;
                    }
                }

                if TRACE {
                    steps.push(TraceStep {
                        step: step_idx,
                        kind: TraceStepKind::Evaluate,
                        layer: 0,
                        from_node: Some(c.id),
                        to_node: nb,
                        distance: d,
                        best_distance,
                        visited_count: unique_visited_count,
                    });
                    step_idx += 1;
                }

                let worst_dist = results_heap.peek().map_or(f32::INFINITY, |x| x.distance);
                if results_heap.len() < ef_eff || d < worst_dist {
                    candidates.push(MinCandidate {
                        distance: d,
                        id: nb,
                        parent: Some(c.id),
                    });
                    results_heap.push(MaxCandidate {
                        distance: d,
                        id: nb,
                    });
                    if results_heap.len() > ef_eff {
                        results_heap.pop();
                    }
                }
            }
        }

        let mut results: Vec<SearchResult> = results_heap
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
        results.truncate(k);

        let trace = TRACE.then(|| {
            for res in &results {
                steps.push(TraceStep {
                    step: step_idx,
                    kind: TraceStepKind::Result,
                    layer: 0,
                    from_node: None,
                    to_node: res.id,
                    distance: res.distance,
                    best_distance,
                    visited_count: unique_visited_count,
                });
                step_idx += 1;
            }

            SearchTrace {
                algorithm: "hnsw".to_string(),
                param_label: format!("ef={ef}"),
                distance_evals,
                elapsed_us: timer.elapsed_us(),
                max_layer: self.max_layer,
                entry_node,
                steps,
                results: results.clone(),
            }
        });

        (results, trace)
    }
}

impl AnnIndex for HnswIndex {
    fn name(&self) -> &str {
        "hnsw"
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
        let vec_bytes = self.data.len() * std::mem::size_of::<f32>();
        let levels_bytes = self.node_levels.len() * std::mem::size_of::<u8>();
        let mut adj_bytes = self.neighbors.len() * std::mem::size_of::<Vec<Vec<u32>>>();
        for node_layers in &self.neighbors {
            adj_bytes += node_layers.len() * std::mem::size_of::<Vec<u32>>();
            for adj in node_layers {
                adj_bytes += adj.len() * std::mem::size_of::<u32>();
            }
        }
        std::mem::size_of::<Self>() + vec_bytes + levels_bytes + adj_bytes
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<SearchResult> {
        self.search_with_ef(query, k, self.config.ef_search)
    }

    fn search_with_trace(&self, query: &[f32], k: usize) -> (Vec<SearchResult>, SearchTrace) {
        self.search_with_ef_trace(query, k, self.config.ef_search)
    }
}

#[inline]
fn sample_level(rng: &mut ChaCha8Rng, m_l: f64) -> u8 {
    if m_l <= 0.0 {
        return 0;
    }
    let u = rng.gen::<f64>().clamp(1e-12, 1.0);
    let raw = (-u.ln() * m_l).floor();
    if raw <= 0.0 {
        0
    } else if raw >= MAX_LAYER_CAP as f64 {
        MAX_LAYER_CAP
    } else {
        raw as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ann_core::{compute_ground_truth, recall_at_k, BruteForceIndex};
    use std::collections::VecDeque;

    #[test]
    fn empty_single_and_k_greater_than_len() {
        let empty = VectorDataset::new(8, Vec::new(), Vec::new()).unwrap();
        let idx_empty = HnswIndex::build(&empty, Metric::L2, HnswConfig::default());
        assert_eq!(idx_empty.len(), 0);
        assert!(idx_empty.is_empty());
        assert!(idx_empty.search(&[0.0; 8], 5).is_empty());
        let (res_empty, trace_empty) = idx_empty.search_with_trace(&[0.0; 8], 5);
        assert!(res_empty.is_empty());
        assert_eq!(trace_empty.distance_evals, 0);
        assert!(trace_empty.steps.is_empty());
        let topo_empty = idx_empty.export_topology();
        assert!(topo_empty.node_max_layer.is_empty());
        assert!(topo_empty.layer_edges.is_empty());

        let single = VectorDataset::new(4, vec![1.0, 2.0, 3.0, 4.0], Vec::new()).unwrap();
        let idx_single = HnswIndex::build(&single, Metric::L2, HnswConfig::default());
        assert_eq!(idx_single.len(), 1);
        let res = idx_single.search(&[1.0, 2.0, 3.0, 4.0], 10);
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].id, 0);
        assert!(res[0].distance < 1e-6);
        assert!(idx_single.search(&[1.0, 2.0, 3.0, 4.0], 0).is_empty());

        let small = VectorDataset::generate_clustered(5, 8, 2, 7);
        let idx_small = HnswIndex::build(&small, Metric::L2, HnswConfig::default());
        let res_small = idx_small.search(small.get(2), 20);
        assert_eq!(res_small.len(), 5);
        assert_eq!(res_small[0].id, 2);
        for w in res_small.windows(2) {
            assert!(w[0].distance <= w[1].distance);
        }
    }

    #[test]
    fn graph_connectivity_and_max_degree_invariants() {
        let ds = VectorDataset::generate_clustered(400, 32, 8, 99);
        let cfg = HnswConfig {
            m: 8,
            m_max0: 16,
            ef_construction: 64,
            ef_search: 32,
            seed: 99,
        };
        let idx = HnswIndex::build(&ds, Metric::L2, cfg);
        let topo = idx.export_topology();

        assert_eq!(topo.node_max_layer.len(), 400);
        assert_eq!(topo.layer_edges.len(), topo.max_layer as usize + 1);

        for (id, (&max_l, &topo_max_l)) in idx
            .node_levels()
            .iter()
            .zip(topo.node_max_layer.iter())
            .enumerate()
        {
            assert_eq!(max_l, topo_max_l);
            assert!(max_l <= MAX_LAYER_CAP);

            for layer in 0..=max_l {
                let adj = idx.neighbors(id, layer);
                let cap = if layer == 0 { cfg.m_max0 } else { cfg.m };
                assert!(
                    adj.len() <= cap,
                    "node {id} layer {layer} degree {} exceeds cap {cap}",
                    adj.len()
                );
                assert!(!adj.contains(&(id as u32)), "self-loop on node {id}");
                for &nb in adj {
                    assert!(
                        idx.node_levels()[nb as usize] >= layer,
                        "edge {id}->{nb} on layer {layer} points to node with level {}",
                        idx.node_levels()[nb as usize]
                    );
                }
            }
        }

        // Verify layer 0 is fully reachable from entry_node.
        let mut seen = vec![false; ds.len()];
        let mut queue = VecDeque::new();
        seen[topo.entry_node as usize] = true;
        queue.push_back(topo.entry_node as usize);
        while let Some(u) = queue.pop_front() {
            for &v in idx.neighbors(u, 0) {
                let vi = v as usize;
                if !seen[vi] {
                    seen[vi] = true;
                    queue.push_back(vi);
                }
            }
        }
        assert!(
            seen.iter().all(|&s| s),
            "layer 0 graph should be connected from entry_node"
        );
    }

    #[test]
    fn deterministic_build_under_fixed_seed() {
        let ds = VectorDataset::generate_clustered(300, 32, 6, 123);
        let cfg = HnswConfig::default();
        let a = HnswIndex::build(&ds, Metric::L2, cfg);
        let b = HnswIndex::build(&ds, Metric::L2, cfg);

        assert_eq!(a.export_topology(), b.export_topology());
        let q = ds.get(17);
        assert_eq!(a.search(q, 10), b.search(q, 10));
    }

    #[test]
    fn trace_emits_rich_accurate_events() {
        let ds = VectorDataset::generate_clustered(400, 32, 8, 55);
        let idx = HnswIndex::build(&ds, Metric::L2, HnswConfig::default());
        let query = ds.get(123);

        let (res, trace) = idx.search_with_ef_trace(query, 10, 32);
        let untraced = idx.search_with_ef(query, 10, 32);
        assert_eq!(res, untraced);
        assert_eq!(trace.algorithm, "hnsw");
        assert_eq!(trace.param_label, "ef=32");
        assert_eq!(trace.results, res);
        assert!(trace.distance_evals > 0);
        assert!(!trace.steps.is_empty());

        assert_eq!(trace.steps[0].kind, TraceStepKind::Enter);
        assert_eq!(trace.steps[0].layer, trace.max_layer);
        assert_eq!(trace.steps[0].to_node, trace.entry_node);

        let eval_steps = trace
            .steps
            .iter()
            .filter(|s| s.kind == TraceStepKind::Evaluate)
            .count();
        // Enter evaluates entry_node (1) + each Evaluate step evaluates 1 neighbor.
        assert_eq!(eval_steps + 1, trace.distance_evals as usize);

        if trace.max_layer > 0 {
            let descends = trace
                .steps
                .iter()
                .filter(|s| s.kind == TraceStepKind::LayerDescend)
                .count();
            assert_eq!(descends, trace.max_layer as usize);
        }

        let result_steps: Vec<&TraceStep> = trace
            .steps
            .iter()
            .filter(|s| s.kind == TraceStepKind::Result)
            .collect();
        assert_eq!(result_steps.len(), res.len());
        for (i, step) in trace.steps.iter().enumerate() {
            assert_eq!(step.step, i as u32);
        }
    }

    fn run_oracle_and_ef_sweep(metric: Metric) {
        let ds = VectorDataset::generate_clustered(1000, 64, 16, 42);
        let bf = BruteForceIndex::build(&ds, metric);
        let hnsw = HnswIndex::build(&ds, metric, HnswConfig::default());

        // Generate 50 realistic queries: perturbed and cross-cluster boundary queries
        // from the dataset's manifold (not exact dataset vectors).
        let mut rng = ChaCha8Rng::seed_from_u64(777);
        let queries: Vec<Vec<f32>> = (0..50)
            .map(|qi| {
                let a = ds.get((qi * 19) % ds.len());
                let b = ds.get((qi * 37 + 7) % ds.len());
                a.iter()
                    .zip(b.iter())
                    .map(|(&va, &vb)| 0.75 * va + 0.25 * vb + rng.gen_range(-0.25f32..0.25f32))
                    .collect()
            })
            .collect();
        let gt = compute_ground_truth(&bf, &queries, 10);

        let efs = [16usize, 32, 64, 128];
        let mut recalls = Vec::with_capacity(efs.len());

        for &ef in &efs {
            let mut sum = 0.0;
            for (qi, q) in queries.iter().enumerate() {
                let pred = hnsw.search_with_ef(q, 10, ef);
                sum += recall_at_k(&pred, &gt[qi], 10);
            }
            let mean_recall = sum / queries.len() as f64;
            recalls.push(mean_recall);
        }

        println!("{metric:?} recalls={recalls:?}");

        for w in recalls.windows(2) {
            assert!(
                w[1] + 1e-12 >= w[0],
                "recall should be monotonically non-decreasing across ef={efs:?}, got {recalls:?}"
            );
        }

        // Default ef_search=64 is index 2; verify >= 0.95 recall@10.
        assert!(
            recalls[2] >= 0.95,
            "{metric:?} Recall@10 at ef=64 was {:.4} (< 0.95); all recalls={recalls:?}",
            recalls[2]
        );
    }

    #[test]
    fn oracle_l2_and_cosine_recall_and_monotonic_sweep() {
        run_oracle_and_ef_sweep(Metric::L2);
        run_oracle_and_ef_sweep(Metric::Cosine);
    }

    #[test]
    fn build_from_raw_and_ann_index_trait_work() {
        let mut ds = VectorDataset::generate_clustered(200, 16, 4, 314);
        ds.normalize_all();
        let idx =
            HnswIndex::build_from_raw(ds.data.clone(), ds.dim, Metric::Dot, HnswConfig::default());
        assert_eq!(idx.name(), "hnsw");
        assert_eq!(idx.metric(), Metric::Dot);
        assert_eq!(idx.len(), 200);
        assert_eq!(idx.dim(), 16);
        assert!(idx.memory_bytes() > 200 * 16 * 4);
        let stats = idx.stats();
        assert_eq!(stats.num_vectors, 200);
        assert_eq!(stats.dim, 16);

        let q = ds.get(11);
        let res = idx.search(q, 5);
        assert_eq!(res.len(), 5);
        assert_eq!(res[0].id, 11);
        let (traced_res, trace) = idx.search_with_trace(q, 5);
        assert_eq!(res, traced_res);
        assert_eq!(trace.param_label, format!("ef={}", idx.config().ef_search));
    }
}
