// Exact TypeScript contracts matching Rust crates/ann-core verbatim.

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

export type Dataset3D = {
  name: string;
  dim: number;
  metric: string;
  count: number;
  labels: string[];
  coords3d: [number, number, number][];
  clusters: number[];
  topology: GraphTopology;
};

export type AlgorithmId = 'brute_force' | 'hnsw' | 'ivf_pq' | 'vamana';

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
  description: string;
  mechanics: string;
  complexity: string;
};

export const ALGORITHM_CONFIGS: Record<AlgorithmId, AlgorithmConfig> = {
  hnsw: {
    id: 'hnsw',
    label: 'HNSW',
    shortLabel: 'HNSW',
    color: '#38BDF8',
    accentHex: 0x38bdf8,
    paramName: 'ef_search',
    paramMin: 8,
    paramMax: 128,
    paramStep: 4,
    defaultParam: 32,
    description: 'Hierarchical Navigable Small World multi-layer proximity graph.',
    mechanics:
      'Greedy descent from a sparse top-layer entry node down skip-connection layers (Lmax → L0), followed by a bounded priority-queue beam search on Layer 0.',
    complexity: 'O(log N) query hops · ~1.4× raw vector memory',
  },
  vamana: {
    id: 'vamana',
    label: 'Vamana (DiskANN)',
    shortLabel: 'Vamana',
    color: '#F59E0B',
    accentHex: 0xf59e0b,
    paramName: 'L',
    paramMin: 10,
    paramMax: 128,
    paramStep: 4,
    defaultParam: 40,
    description: 'Single-layer flat graph with α-RNG pruning & medoid entry.',
    mechanics:
      'Starts at the dataset medoid on a single dense graph pruned with RobustPrune (α-RNG diversity), creating long-range highway edges without multi-layer pointer overhead.',
    complexity: 'O(log N) flat hops · ~1.25× raw vector memory',
  },
  ivf_pq: {
    id: 'ivf_pq',
    label: 'IVF-PQ',
    shortLabel: 'IVF-PQ',
    color: '#A78BFA',
    accentHex: 0xa78bfa,
    paramName: 'nprobe',
    paramMin: 1,
    paramMax: 32,
    paramStep: 1,
    defaultParam: 4,
    description: 'Inverted File coarse quantizer + Asymmetric Product Quantization.',
    mechanics:
      'Probes the closest nprobe k-means Voronoi cells, then scores compressed M-subspace PQ byte codes via precomputed ADC lookup tables in cache.',
    complexity: 'Sub-linear scan · 8×–16× memory compression',
  },
  brute_force: {
    id: 'brute_force',
    label: 'Brute-Force SIMD',
    shortLabel: 'Exact',
    color: '#FB7185',
    accentHex: 0xfb7185,
    paramName: 'exact',
    paramMin: 1,
    paramMax: 1,
    paramStep: 1,
    defaultParam: 1,
    description: 'Exhaustive exact scan with SIMD distance kernels (100% Recall).',
    mechanics:
      'Evaluates every vector in contiguous f32 memory using NEON/AVX2 unrolled dot/L2 kernels and maintains a max-heap of top-k exact neighbors.',
    complexity: 'O(N·d) exact scan · 1.0× raw vector memory',
  },
};

export const STEP_KIND_META: Record<
  TraceStepKind,
  { label: string; color: string; hex: number }
> = {
  enter: { label: 'ENTER', color: '#38BDF8', hex: 0x38bdf8 },
  evaluate: { label: 'EVAL', color: '#94A3B8', hex: 0x94a3b8 },
  hop: { label: 'HOP', color: '#22D3EE', hex: 0x22d3ee },
  layer_descend: { label: 'DESCEND', color: '#F59E0B', hex: 0xf59e0b },
  cluster_probe: { label: 'PROBE', color: '#A78BFA', hex: 0xa78bfa },
  prune: { label: 'PRUNE', color: '#FB7185', hex: 0xfb7185 },
  result: { label: 'RESULT', color: '#34D399', hex: 0x34d399 },
};
