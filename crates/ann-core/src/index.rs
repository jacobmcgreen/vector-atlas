use serde::{Deserialize, Serialize};

use crate::metric::Metric;
use crate::trace::SearchTrace;

/// Single nearest-neighbor hit returned by an ANN index.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SearchResult {
    pub id: u32,
    pub distance: f32,
}

/// Summary statistics for a constructed index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexStats {
    pub name: String,
    pub num_vectors: usize,
    pub dim: usize,
    pub memory_bytes: usize,
    pub build_time_ms: f64,
}

/// Unified interface implemented by every approximate or exact nearest-neighbor index.
pub trait AnnIndex: Send + Sync {
    fn name(&self) -> &str;
    fn metric(&self) -> Metric;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn dim(&self) -> usize;
    fn memory_bytes(&self) -> usize;
    fn search(&self, query: &[f32], k: usize) -> Vec<SearchResult>;
    fn search_with_trace(&self, query: &[f32], k: usize) -> (Vec<SearchResult>, SearchTrace);
}
