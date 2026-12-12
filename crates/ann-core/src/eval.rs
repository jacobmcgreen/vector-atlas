use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::brute_force::BruteForceIndex;
use crate::index::{AnnIndex, SearchResult};

/// Single parameter configuration point in an algorithm recall-vs-speed sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepPoint {
    pub algorithm: String,
    pub param_name: String,
    pub param_value: f64,
    pub recall_at_10: f64,
    pub qps: f64,
    pub avg_latency_ms: f64,
    pub avg_distance_evals: f64,
    pub memory_bytes: usize,
    pub build_time_ms: f64,
}

/// Complete benchmark output consumed by the web visualization suite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkSuite {
    pub dataset_name: String,
    pub num_vectors: usize,
    pub num_queries: usize,
    pub dim: usize,
    pub metric: String,
    pub hardware: String,
    pub generated_at: String,
    pub points: Vec<SweepPoint>,
}

/// Computes exact top-`k` ground-truth IDs for every query using `BruteForceIndex`.
pub fn compute_ground_truth<Q: AsRef<[f32]>>(
    index: &BruteForceIndex,
    queries: &[Q],
    k: usize,
) -> Vec<Vec<u32>> {
    queries
        .iter()
        .map(|q| {
            index
                .search(q.as_ref(), k)
                .into_iter()
                .map(|r| r.id)
                .collect()
        })
        .collect()
}

/// Computes Recall@k as `|predicted[..k] ∩ truth[..k]| / min(k, truth.len())`.
pub fn recall_at_k(predicted: &[SearchResult], truth: &[u32], k: usize) -> f64 {
    let denom = k.min(truth.len());
    if denom == 0 {
        return 1.0;
    }

    let truth_set: HashSet<u32> = truth.iter().take(denom).copied().collect();
    let pred_set: HashSet<u32> = predicted.iter().take(k).map(|r| r.id).collect();
    let hits = pred_set.intersection(&truth_set).count();
    hits as f64 / denom as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::VectorDataset;
    use crate::metric::Metric;

    #[test]
    fn ground_truth_and_recall_work() {
        let ds = VectorDataset::generate_clustered(100, 16, 4, 11);
        let bf = BruteForceIndex::build(&ds, Metric::L2);
        let queries = vec![ds.get(0), ds.get(15), ds.get(77)];

        let gt = compute_ground_truth(&bf, &queries, 10);
        assert_eq!(gt.len(), 3);
        assert_eq!(gt[0][0], 0);
        assert_eq!(gt[1][0], 15);
        assert_eq!(gt[2][0], 77);

        let pred = bf.search(queries[0], 10);
        assert!((recall_at_k(&pred, &gt[0], 10) - 1.0).abs() < 1e-12);
        assert!((recall_at_k(&pred[..5], &gt[0], 10) - 0.5).abs() < 1e-12);
    }
}
