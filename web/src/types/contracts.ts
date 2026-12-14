export type AlgorithmId =
  | 'hnsw'
  | 'vamana'
  | 'ivf_pq'
  | 'sq8'
  | 'binary_quant'
  | 'brute_force';

export type RetrievalMode = 'hybrid' | 'dense' | 'bm25';

export type FilterStrategy = 'inline' | 'post';

export type EngineMode = 'wasm' | 'fallback';

export type SearchResult = {
  id: number;
  distance: number;
};

export type TraceStepKind =
  | 'enter'
  | 'evaluate'
  | 'hop'
  | 'layer_descend'
  | 'cluster_probe'
  | 'prune'
  | 'result';

export type TraceStep = {
  step: number;
  kind: TraceStepKind;
  layer: number;
  from_node: number | null;
  to_node: number;
  distance: number;
  best_distance: number;
  visited_count: number;
};

export type SearchTrace = {
  algorithm: string;
  param_label: string;
  distance_evals: number;
  elapsed_us: number;
  max_layer: number;
  entry_node: number;
  steps: TraceStep[];
  results: SearchResult[];
};

export type PcaProjection = {
  mean: number[];
  components: number[][];
  scale: number;
};

export interface ArxivPaper {
  arxiv_id: string;
  title: string;
  authors: string[];
  year: number;
  category: string;
  category_name: string;
  abstract_text: string;
  url: string;
}

export interface HybridSearchHit {
  id: number;
  rrf_score: number;
  dense_rank: number | null;
  bm25_rank: number | null;
  dense_distance: number | null;
  bm25_score: number | null;
  snippet: string;
  matched_terms: string[];
}

export interface HybridSearchResult {
  query_coord3d: [number, number, number];
  matched_tokens: string[];
  unknown_tokens: string[];
  retrieval_mode: RetrievalMode;
  trace: SearchTrace;
  exact_recall_at_10: number;
  returned_count: number;
  ground_truth_count: number;
  hits: HybridSearchHit[];
}

export interface Bm25TermBreakdown {
  term: string;
  tf: number;
  idf: number;
  score: number;
}

export interface SimilarPaperHit {
  id: number;
  distance: number;
  rank: number;
}

export interface SimilarPapersResult {
  source_id: number;
  trace: SearchTrace;
  exact_recall_at_10: number;
  hits: SimilarPaperHit[];
}

export interface CorpusDocumentInput {
  title: string;
  abstract_text: string;
  category?: string;
}

export interface LiveWasmBenchRow {
  algorithm: AlgorithmId;
  paramLabel: string;
  recallAt10: number;
  qps: number;
  avgLatencyMs: number;
  avgEvals: number;
  memoryBytes: number;
}

export type Dataset3D = {
  name: string;
  dim: number;
  metric: string;
  count: number;
  labels: string[];
  clusters: number[];
  cluster_names?: string[];
  papers?: ArxivPaper[];
  pca?: PcaProjection;
};

export type SweepPoint = {
  algorithm: AlgorithmId;
  param_name: string;
  param_value: number;
  recall_at_10: number;
  qps: number;
  avg_latency_ms: number;
  avg_distance_evals: number;
  memory_bytes: number;
  build_time_ms: number;
};

export type BenchmarkSuite = {
  dataset_name: string;
  num_vectors: number;
  num_queries: number;
  dim: number;
  metric: string;
  hardware: string;
  generated_at: string;
  points: SweepPoint[];
};

export interface AlgorithmConfig {
  id: AlgorithmId;
  label: string;
  shortLabel: string;
  color: string;
  paramName: string;
  paramLabel: string;
  minParam: number;
  maxParam: number;
  stepParam: number;
  defaultParam: number;
  summary: string;
}

export const ALGORITHM_ORDER: AlgorithmId[] = [
  'hnsw',
  'vamana',
  'ivf_pq',
  'sq8',
  'binary_quant',
  'brute_force',
];

export const ALGORITHM_CONFIGS: Record<AlgorithmId, AlgorithmConfig> = {
  hnsw: {
    id: 'hnsw',
    label: 'HNSW Graph',
    shortLabel: 'HNSW',
    color: '#38BDF8',
    paramName: 'ef_search',
    paramLabel: 'ef_search',
    minParam: 8,
    maxParam: 192,
    stepParam: 8,
    defaultParam: 48,
    summary: 'Multi-layer navigable small-world graph with heuristic neighbor selection.',
  },
  vamana: {
    id: 'vamana',
    label: 'Vamana / DiskANN',
    shortLabel: 'Vamana',
    color: '#34D399',
    paramName: 'L',
    paramLabel: 'beam L',
    minParam: 12,
    maxParam: 192,
    stepParam: 8,
    defaultParam: 48,
    summary: 'Single-layer medoid graph built with two-pass alpha-pruning.',
  },
  ivf_pq: {
    id: 'ivf_pq',
    label: 'IVF-PQ',
    shortLabel: 'IVF-PQ',
    color: '#FBBF24',
    paramName: 'nprobe',
    paramLabel: 'nprobe',
    minParam: 1,
    maxParam: 16,
    stepParam: 1,
    defaultParam: 4,
    summary: 'Coarse k-means partitions with 8-bit residual product quantization.',
  },
  sq8: {
    id: 'sq8',
    label: 'SQ8 Int8',
    shortLabel: 'SQ8',
    color: '#A78BFA',
    paramName: 'rescore_k',
    paramLabel: 'rescore',
    minParam: 0,
    maxParam: 120,
    stepParam: 10,
    defaultParam: 40,
    summary: 'Per-dimension Int8 scalar quantization (~4x RAM savings) with exact rescore.',
  },
  binary_quant: {
    id: 'binary_quant',
    label: 'Binary 1-Bit',
    shortLabel: 'Binary',
    color: '#FB7185',
    paramName: 'rescore_k',
    paramLabel: 'rescore',
    minParam: 0,
    maxParam: 200,
    stepParam: 20,
    defaultParam: 80,
    summary: '1-bit sign packing (~25x compression) using popcnt Hamming + rescore.',
  },
  brute_force: {
    id: 'brute_force',
    label: 'Brute-Force SIMD',
    shortLabel: 'Exact',
    color: '#94A3B8',
    paramName: 'exact',
    paramLabel: 'exact',
    minParam: 1,
    maxParam: 1,
    stepParam: 1,
    defaultParam: 1,
    summary: 'Exhaustive SIMD scan (NEON / AVX2 / WASM simd128) used as the exact oracle.',
  },
};
