pub mod brute_force;
pub mod dataset;
pub mod eval;
pub mod index;
pub mod metric;
pub mod trace;
pub mod vocab;

pub use brute_force::{BruteForceIndex, Timer};
pub use dataset::{DatasetError, VectorDataset};
pub use eval::{compute_ground_truth, recall_at_k, BenchmarkSuite, SweepPoint};
pub use index::{AnnIndex, IndexStats, SearchResult};
pub use metric::{distance, dot_simd, l2_norm_simd, l2_squared_simd, Metric};
pub use trace::{
    GraphTopology, HnswBuildStage, PcaProjection, PruneDiff, SearchTrace, TraceStep, TraceStepKind,
    VoronoiCentroid,
};
pub use vocab::{SemanticQueryResult, VocabError, VocabSq8};
