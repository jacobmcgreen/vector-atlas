use std::cmp::Ordering;
use std::collections::BinaryHeap;

use ann_core::{l2_norm_simd, SearchResult, TraceStep, TraceStepKind};

pub(crate) const MAX_TRACE_EVAL_STEPS: usize = 64;

#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapEntry {
    pub distance: f32,
    pub id: u32,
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

pub(crate) struct TraceRecorder {
    pub steps: Vec<TraceStep>,
    pub step_idx: u32,
    pub eval_steps_emitted: usize,
    pub best_dist: f32,
    pub best_node: Option<u32>,
    pub visited_count: u32,
    pub distance_evals: u32,
}

impl TraceRecorder {
    pub fn new() -> Self {
        Self {
            steps: Vec::new(),
            step_idx: 0,
            eval_steps_emitted: 0,
            best_dist: f32::INFINITY,
            best_node: None,
            visited_count: 0,
            distance_evals: 0,
        }
    }

    pub fn record_scan_candidate(&mut self, id: u32, dist: f32, entered_heap: bool) {
        self.visited_count += 1;
        self.distance_evals += 1;
        if dist < self.best_dist {
            let from = self.best_node;
            self.best_dist = dist;
            self.best_node = Some(id);
            self.push_step(TraceStepKind::Hop, from, id, dist);
        } else if entered_heap && self.eval_steps_emitted < MAX_TRACE_EVAL_STEPS {
            self.eval_steps_emitted += 1;
            self.push_step(TraceStepKind::Evaluate, self.best_node, id, dist);
        }
    }

    pub fn push_step(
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

    pub fn push_results(&mut self, results: &[SearchResult]) {
        for res in results {
            self.push_step(TraceStepKind::Result, None, res.id, res.distance);
        }
    }
}

#[inline]
pub(crate) fn push_top_k(heap: &mut BinaryHeap<HeapEntry>, cap: usize, entry: HeapEntry) -> bool {
    if cap == 0 {
        return false;
    }
    if heap.len() < cap {
        heap.push(entry);
        true
    } else if let Some(&worst) = heap.peek() {
        if entry < worst {
            heap.pop();
            heap.push(entry);
            true
        } else {
            false
        }
    } else {
        false
    }
}

pub(crate) fn heap_into_sorted_results(heap: BinaryHeap<HeapEntry>) -> Vec<SearchResult> {
    let mut results: Vec<SearchResult> = heap
        .into_iter()
        .map(|e| SearchResult {
            id: e.id,
            distance: e.distance,
        })
        .collect();
    sort_results(&mut results);
    results
}

pub(crate) fn sort_results(results: &mut [SearchResult]) {
    results.sort_by(|a, b| {
        a.distance
            .total_cmp(&b.distance)
            .then_with(|| a.id.cmp(&b.id))
    });
}

#[inline]
pub(crate) fn normalize_into(src: &[f32], dst: &mut [f32]) -> bool {
    let norm = l2_norm_simd(src);
    if norm <= f32::EPSILON {
        dst.fill(0.0);
        false
    } else {
        let inv = 1.0 / norm;
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s * inv;
        }
        true
    }
}
