use serde::{Deserialize, Serialize};

use crate::index::SearchResult;

/// Semantic kind for a single step in an index search traversal trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceStepKind {
    Enter,
    Evaluate,
    Hop,
    LayerDescend,
    ClusterProbe,
    Prune,
    Result,
}

/// Single step recorded during `AnnIndex::search_with_trace`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceStep {
    pub step: u32,
    pub kind: TraceStepKind,
    pub layer: u8,
    pub from_node: Option<u32>,
    pub to_node: u32,
    pub distance: f32,
    pub best_distance: f32,
    pub visited_count: u32,
}

/// Complete search execution trace for visualization and telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchTrace {
    pub algorithm: String,
    pub param_label: String,
    pub distance_evals: u32,
    pub elapsed_us: f64,
    pub max_layer: u8,
    pub entry_node: u32,
    pub steps: Vec<TraceStep>,
    pub results: Vec<SearchResult>,
}

/// Serializable graph topology (for HNSW layers or single-layer Vamana graphs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphTopology {
    pub max_layer: u8,
    pub entry_node: u32,
    pub node_max_layer: Vec<u8>,
    pub layer_edges: Vec<Vec<[u32; 2]>>,
}
