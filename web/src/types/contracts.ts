// Exact TypeScript contracts matching Rust crates/ann-core v2 verbatim.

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

export type GraphTopology = {
  max_layer: number;
  entry_node: number;
  node_max_layer: number[];
  layer_edges: [number, number][][];
};

export type PcaProjection = {
  mean: number[];
  components: number[][];
  scale: number;
};

export type VoronoiCentroid = {
  id: number;
  coord3d: [number, number, number];
  radius: number;
  member_count: number;
};

export type VamanaPruneDiff = {
  pass1_alpha: number;
  pass2_alpha: number;
  pass1_edges: [number, number][];
  pass2_edges: [number, number][];
  pruned_edges: [number, number][];
  added_edges: [number, number][];
  pass1_avg_degree: number;
  pass2_avg_degree: number;
};

export type HnswBuildStage = {
  node_count: number;
  max_layer: number;
  edges_l0: [number, number][];
  edges_upper: [number, number][][];
};

export type RetrievalMode = 'hybrid' | 'dense' | 'bm25';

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

export type Dataset3D = {
  name: string;
  dim: number;
  metric: string;
  count: number;
  labels: string[];
  coords3d: [number, number, number][];
  clusters: number[];
  topology: GraphTopology;
  cluster_names?: string[];
  papers?: ArxivPaper[];
  pca?: PcaProjection;
  voronoi?: VoronoiCentroid[];
  vamana_prune_diff?: VamanaPruneDiff;
  hnsw_build_stages?: HnswBuildStage[];
};

export type AlgorithmId =
  | 'hnsw'
  | 'vamana'
  | 'ivf_pq'
  | 'sq8'
  | 'binary_quant'
  | 'brute_force';

export type ExplorerMode = 'explore' | 'race' | 'filter_lab' | 'build_lab' | 'byo';

export type SemanticQueryResult = {
  query_coord3d: [number, number, number];
  matched_tokens: string[];
  expression: string;
  trace: SearchTrace;
  exact_recall_at_10: number;
};

export type RaceResult = {
  hnsw: SearchTrace & { recall: number };
  vamana: SearchTrace & { recall: number };
  ivf_pq: SearchTrace & { recall: number };
  sq8?: SearchTrace & { recall: number };
  binary_quant?: SearchTrace & { recall: number };
};

export type FilterStrategy = 'naive_post_filter' | 'inline_acorn';

export type FilterTraceResult = {
  strategy: FilterStrategy;
  clusterId: number;
  clusterName: string;
  selectivityPct: number;
  matchingTotal: number;
  trace: SearchTrace;
  recallAt10: number;
  returnedCount: number;
  bridgeNodes: number[];
};

export type FilterComparisonResult = {
  naive: FilterTraceResult;
  inline: FilterTraceResult;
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

export type EngineMode = 'wasm' | 'ts-fallback';

export type AlgorithmConfig = {
  id: AlgorithmId;
  label: string;
  shortLabel: string;
  color: string;
  accentHex: number;
  paramName: string;
  paramMin: number;
  paramMax: number;
  paramStep: number;
  defaultParam: number;
  memoryFactorLabel: string;
  description: string;
  mechanics: string;
  complexity: string;
};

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
    label: 'HNSW',
    shortLabel: 'HNSW',
    color: '#22D3EE',
    accentHex: 0x22d3ee,
    paramName: 'ef_search',
    paramMin: 8,
    paramMax: 128,
    paramStep: 4,
    defaultParam: 32,
    memoryFactorLabel: '~1.4× f32',
    description: 'Hierarchical Navigable Small World multi-layer proximity graph.',
    mechanics:
      'Greedy descent from a sparse top-layer entry node down skip-connection layers (Lmax → L0), followed by a bounded priority-queue beam search on Layer 0.',
    complexity: 'O(log N) query hops · ~1.4× raw vector memory',
  },
  vamana: {
    id: 'vamana',
    label: 'Vamana (DiskANN)',
    shortLabel: 'Vamana',
    color: '#34D399',
    accentHex: 0x34d399,
    paramName: 'L',
    paramMin: 10,
    paramMax: 128,
    paramStep: 4,
    defaultParam: 40,
    memoryFactorLabel: '~1.25× f32',
    description: 'Single-layer flat graph with α-RNG pruning & medoid entry.',
    mechanics:
      'Starts at the dataset medoid on a single dense graph pruned with RobustPrune (α-RNG diversity), creating long-range highway edges without multi-layer pointer overhead.',
    complexity: 'O(log N) flat hops · ~1.25× raw vector memory',
  },
  ivf_pq: {
    id: 'ivf_pq',
    label: 'IVF-PQ',
    shortLabel: 'IVF-PQ',
    color: '#F59E0B',
    accentHex: 0xf59e0b,
    paramName: 'nprobe',
    paramMin: 1,
    paramMax: 32,
    paramStep: 1,
    defaultParam: 4,
    memoryFactorLabel: '~13× smaller',
    description: 'Inverted File coarse quantizer + Asymmetric Product Quantization.',
    mechanics:
      'Probes the closest nprobe k-means Voronoi cells, then scores compressed M-subspace PQ byte codes via precomputed ADC lookup tables in cache.',
    complexity: 'Sub-linear cell scan · ~13× memory compression',
  },
  sq8: {
    id: 'sq8',
    label: 'SQ8 (Int8)',
    shortLabel: 'SQ8',
    color: '#A78BFA',
    accentHex: 0xa78bfa,
    paramName: 'rescore_k',
    paramMin: 10,
    paramMax: 120,
    paramStep: 5,
    defaultParam: 40,
    memoryFactorLabel: '~4× smaller',
    description: '8-bit affine scalar quantization with exact top-k rescoring.',
    mechanics:
      'Quantizes each f32 dimension into a 1-byte u8 code (4× smaller), scans quantized codes at high cache bandwidth, then rescores the top rescore_k candidates in f32.',
    complexity: '4× memory compression · High recall with f32 rescore',
  },
  binary_quant: {
    id: 'binary_quant',
    label: 'Binary 1-Bit',
    shortLabel: 'Binary',
    color: '#FB7185',
    accentHex: 0xfb7185,
    paramName: 'rescore_k',
    paramMin: 10,
    paramMax: 160,
    paramStep: 10,
    defaultParam: 60,
    memoryFactorLabel: '~25× smaller',
    description: '1-bit sign quantization with POPCNT Hamming scan + oversampled rescore.',
    mechanics:
      'Packs vector signs into 64-bit words (up to ~25×–32× smaller), computes ultra-fast XOR+POPCNT Hamming distance for candidate shortlist, and rescores top rescore_k.',
    complexity: '~25×–32× compression · Bitwise POPCNT shortlist',
  },
  brute_force: {
    id: 'brute_force',
    label: 'Brute-Force SIMD',
    shortLabel: 'Exact',
    color: '#94A3B8',
    accentHex: 0x94a3b8,
    paramName: 'exact',
    paramMin: 1,
    paramMax: 1,
    paramStep: 1,
    defaultParam: 1,
    memoryFactorLabel: '1.0× f32',
    description: 'Exhaustive exact scan with SIMD distance kernels (100% Recall).',
    mechanics:
      'Evaluates every vector in contiguous f32 memory using WASM SIMD128 / NEON / AVX2 unrolled dot/L2 kernels and maintains a max-heap of top-k exact neighbors.',
    complexity: 'O(N·d) exact scan · 1.0× raw vector memory',
  },
};

export const ARXIV_CATEGORY_META: Record<
  string,
  { name: string; color: string }
> = {
  'cs.AI': { name: 'Artificial Intelligence', color: '#22D3EE' },
  'cs.LG': { name: 'Machine Learning', color: '#38BDF8' },
  'cs.CL': { name: 'Language & LLMs', color: '#34D399' },
  'cs.CV': { name: 'Computer Vision', color: '#818CF8' },
  'cs.RO': { name: 'Robotics', color: '#F59E0B' },
  'cs.DB': { name: 'Databases & Systems', color: '#A78BFA' },
  'cs.CR': { name: 'Security & Privacy', color: '#FB7185' },
  'cs.DC': { name: 'Distributed Computing', color: '#2DD4BF' },
};

export const STEP_KIND_META: Record<
  TraceStepKind,
  { label: string; color: string; hex: number }
> = {
  enter: { label: 'ENTER', color: '#22D3EE', hex: 0x22d3ee },
  evaluate: { label: 'EVAL', color: '#94A3B8', hex: 0x94a3b8 },
  hop: { label: 'HOP', color: '#38BDF8', hex: 0x38bdf8 },
  layer_descend: { label: 'DESCEND', color: '#F59E0B', hex: 0xf59e0b },
  cluster_probe: { label: 'PROBE', color: '#F59E0B', hex: 0xf59e0b },
  prune: { label: 'PRUNE', color: '#FB7185', hex: 0xfb7185 },
  result: { label: 'RESULT', color: '#34D399', hex: 0x34d399 },
};
