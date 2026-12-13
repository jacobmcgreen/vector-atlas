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

/// Linear 3D PCA projection basis (`((v - mean) · components[axis]) * scale`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PcaProjection {
    pub mean: Vec<f32>,
    pub components: Vec<Vec<f32>>,
    pub scale: f32,
}

impl PcaProjection {
    /// Projects `vec` into 3D scene coordinates using this PCA basis.
    pub fn project(&self, vec: &[f32]) -> [f32; 3] {
        let mut out = [0.0f32; 3];
        let dim = self.mean.len().min(vec.len());
        for (axis, slot) in out.iter_mut().enumerate() {
            if let Some(comp) = self.components.get(axis) {
                let comp_len = dim.min(comp.len());
                let mut acc = 0.0f32;
                for j in 0..comp_len {
                    acc += (vec[j] - self.mean[j]) * comp[j];
                }
                *slot = acc * self.scale;
            }
        }
        out
    }

    /// L2-normalizes `vec` before projecting into 3D coordinates.
    pub fn project_normalized(&self, vec: &[f32]) -> [f32; 3] {
        let norm = crate::metric::l2_norm_simd(vec);
        if norm > f32::EPSILON {
            let inv = 1.0 / norm;
            let normed: Vec<f32> = vec.iter().map(|&x| x * inv).collect();
            self.project(&normed)
        } else {
            self.project(vec)
        }
    }
}

/// Edge-diff snapshot between Vamana Pass 1 (`alpha = 1.0`) and Pass 2 (`alpha > 1.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PruneDiff {
    pub pass1_edges: Vec<[u32; 2]>,
    pub pass2_edges: Vec<[u32; 2]>,
    pub pruned_edges: Vec<[u32; 2]>,
    pub added_edges: Vec<[u32; 2]>,
    pub pass1_alpha: f32,
    pub pass2_alpha: f32,
}

/// Incremental HNSW graph snapshot captured during index construction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HnswBuildStage {
    pub node_count: usize,
    pub max_layer: u8,
    pub edges_l0: Vec<[u32; 2]>,
    pub edges_upper: Vec<Vec<[u32; 2]>>,
}

/// Projected 3D Voronoi coarse-cluster descriptor for IVF-PQ probing visualization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoronoiCentroid {
    pub id: u32,
    pub coord3d: [f32; 3],
    pub radius: f32,
    pub member_count: u32,
}
