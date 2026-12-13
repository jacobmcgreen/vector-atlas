import {
  ALGORITHM_CONFIGS,
  ALGORITHM_ORDER,
  type AlgorithmId,
  type BenchmarkSuite,
  type SweepPoint,
} from '../types/contracts';

export interface EnterpriseWorkload {
  corpusSize: number;          // 100_000 .. 1_000_000_000
  dim: number;                 // 384 | 768 | 1024 | 1536 | 3072
  targetQps: number;           // 50 .. 10_000
  minRecall: number;           // 0.85 .. 0.99
  filterSelectivity: number;   // 0.05 .. 1.0
  activeBlueprintId?: string;
}

export interface AwsInstanceSpec {
  id: 'r7g.2xlarge' | 'i4i.2xlarge';
  vcpu: number;
  ramGib: number;
  usableRamGib: number;
  nvmeGib: number;
  usableNvmeGib: number;
  monthlyUsd: number;
  role: string;
}

export const AWS_INSTANCES: Record<'r7g.2xlarge' | 'i4i.2xlarge', AwsInstanceSpec> = {
  'r7g.2xlarge': {
    id: 'r7g.2xlarge',
    vcpu: 8,
    ramGib: 64,
    usableRamGib: 56,
    nvmeGib: 0,
    usableNvmeGib: 0,
    monthlyUsd: 310,
    role: 'Memory-optimized Graviton3 compute',
  },
  'i4i.2xlarge': {
    id: 'i4i.2xlarge',
    vcpu: 8,
    ramGib: 64,
    usableRamGib: 56,
    nvmeGib: 1746,
    usableNvmeGib: 1600,
    monthlyUsd: 485,
    role: 'NVMe storage-optimized rescore node',
  },
};

const GIB = 1024 * 1024 * 1024;

export interface EngineCostEstimate {
  algorithm: AlgorithmId;
  label: string;
  shortLabel: string;
  color: string;
  instanceType: 'r7g.2xlarge' | 'i4i.2xlarge';
  bytesPerVectorRam: number;
  bytesPerVectorNvme: number;
  ramBytes: number;
  nvmeBytes: number;
  storageNodes: number;
  computeNodes: number;
  nodesNeeded: number;
  monthlyUsd: number;
  annualUsd: number;
  projectedQpsCapacity: number;
  projectedP99Ms: number;
  expectedRecall: number;
  meetsRecallSla: boolean;
  meetsSla: boolean;
  savingsVsHnswUsd: number;
  savingsPct: number;
  anchorPoint: SweepPoint | null;
  architectureNote: string;
}

export interface EnterpriseSimulationResult {
  workload: EnterpriseWorkload;
  rawFp32Bytes: number;
  estimates: EngineCostEstimate[];
  hnswBaseline: EngineCostEstimate;
  recommended: EngineCostEstimate;
  rustSdkSnippet: string;
  k8sYamlSnippet: string;
}

const DEFAULT_FALLBACK_ANCHORS: Record<AlgorithmId, SweepPoint> = {
  hnsw: {
    algorithm: 'hnsw',
    param_name: 'ef_search',
    param_value: 64,
    recall_at_10: 0.982,
    qps: 24839,
    avg_latency_ms: 0.04,
    avg_distance_evals: 1086,
    memory_bytes: 27_619_980,
    build_time_ms: 3784,
  },
  vamana: {
    algorithm: 'vamana',
    param_name: 'l_search',
    param_value: 64,
    recall_at_10: 0.983,
    qps: 16980,
    avg_latency_ms: 0.059,
    avg_distance_evals: 1154,
    memory_bytes: 27_048_112,
    build_time_ms: 6698,
  },
  sq8: {
    algorithm: 'sq8',
    param_name: 'rescore_k',
    param_value: 20,
    recall_at_10: 1.0,
    qps: 546,
    avg_latency_ms: 1.83,
    avg_distance_evals: 49_020,
    memory_bytes: 4_900_800,
    build_time_ms: 6,
  },
  ivf_pq: {
    algorithm: 'ivf_pq',
    param_name: 'nprobe',
    param_value: 32,
    recall_at_10: 0.677,
    qps: 2943,
    avg_latency_ms: 0.34,
    avg_distance_evals: 13_098,
    memory_bytes: 1_336_976,
    build_time_ms: 1911,
  },
  binary_quant: {
    algorithm: 'binary_quant',
    param_name: 'rescore_k',
    param_value: 256,
    recall_at_10: 0.824,
    qps: 6285,
    avg_latency_ms: 0.159,
    avg_distance_evals: 49_256,
    memory_bytes: 784_400,
    build_time_ms: 19,
  },
  brute_force: {
    algorithm: 'brute_force',
    param_name: 'exact',
    param_value: 1,
    recall_at_10: 1.0,
    qps: 2078,
    avg_latency_ms: 0.481,
    avg_distance_evals: 49_000,
    memory_bytes: 19_600_048,
    build_time_ms: 2,
  },
};

export function clampWorkload(w: EnterpriseWorkload): EnterpriseWorkload {
  return {
    corpusSize: Math.min(1_000_000_000, Math.max(100_000, Math.round(w.corpusSize))),
    dim: w.dim,
    targetQps: Math.min(10_000, Math.max(50, Math.round(w.targetQps))),
    minRecall: Math.min(0.99, Math.max(0.85, Number(w.minRecall.toFixed(2)))),
    filterSelectivity: Math.min(1.0, Math.max(0.05, Number(w.filterSelectivity.toFixed(2)))),
    activeBlueprintId: w.activeBlueprintId,
  };
}

/**
 * Exact per-vector footprint formulas:
 * - Raw FP32: 4 * dim
 * - HNSW: 4 * dim + 16 * 8 (M=16 graph links)
 * - Vamana: 4 * dim + 32 * 4 (flat R=32 graph links)
 * - SQ8: dim + 8
 * - IVF-PQ: dim / 5 + 16
 * - Binary 1-bit: ceil(dim / 64) * 8 + 8 in RAM + 4 * dim in NVMe rescore tier
 */
export function computeBytesPerVector(
  algorithm: AlgorithmId,
  dim: number
): { ram: number; nvme: number } {
  const rawFp32 = 4 * dim;
  switch (algorithm) {
    case 'hnsw':
      return { ram: rawFp32 + 16 * 8, nvme: 0 };
    case 'vamana':
      return { ram: rawFp32 + 32 * 4, nvme: 0 };
    case 'sq8':
      return { ram: dim + 8, nvme: 0 };
    case 'ivf_pq':
      return { ram: dim / 5 + 16, nvme: 0 };
    case 'binary_quant':
      return { ram: Math.ceil(dim / 64) * 8 + 8, nvme: rawFp32 };
    case 'brute_force':
      return { ram: rawFp32, nvme: 0 };
  }
}

function projectExpectedRecall(
  algorithm: AlgorithmId,
  anchor: SweepPoint,
  dim: number,
  filterSelectivity: number
): number {
  let recall = anchor.recall_at_10;

  // High-dimensional sign quantization concentrates angular ordering via JL lemma,
  // and NVMe rescoring over oversampled candidates recovers substantial recall at >=384d.
  if (algorithm === 'binary_quant') {
    const dimLift = Math.max(0, 1 - Math.exp(-(dim - 100) / 520)) * 0.125;
    recall = Math.min(0.955, recall + dimLift);
  } else if (algorithm === 'ivf_pq') {
    const dimLift = Math.max(0, 1 - Math.exp(-(dim - 100) / 700)) * 0.09;
    recall = Math.min(0.79, recall + dimLift);
  }

  // Tight predicate filters modestly reduce graph recall even with inline ACORN traversal
  if (algorithm === 'hnsw' || algorithm === 'vamana') {
    const filterDrop = (1 - filterSelectivity) * 0.008;
    recall = Math.max(0.5, recall - filterDrop);
  }

  return Math.min(1, Math.max(0, Number(recall.toFixed(4))));
}

function selectAnchorPoint(
  algorithm: AlgorithmId,
  points: SweepPoint[],
  dim: number,
  minRecall: number,
  filterSelectivity: number
): SweepPoint {
  const algPoints = points.filter((p) => p.algorithm === algorithm);
  if (algPoints.length === 0) {
    return DEFAULT_FALLBACK_ANCHORS[algorithm];
  }

  const qualifying = algPoints.filter(
    (p) => projectExpectedRecall(algorithm, p, dim, filterSelectivity) >= minRecall
  );

  if (qualifying.length > 0) {
    return [...qualifying].sort((a, b) => b.qps - a.qps)[0];
  }

  // Otherwise pick the highest-recall operating point for this algorithm
  return [...algPoints].sort(
    (a, b) =>
      projectExpectedRecall(algorithm, b, dim, filterSelectivity) -
        projectExpectedRecall(algorithm, a, dim, filterSelectivity) ||
      b.qps - a.qps
  )[0];
}

function estimateSingleNodeQps(
  algorithm: AlgorithmId,
  anchor: SweepPoint,
  benchN: number,
  benchDim: number,
  shardSize: number,
  dim: number,
  filterSelectivity: number,
  vcpu: number
): number {
  const baseQps = Math.max(1, anchor.qps);
  const effectiveBenchN = Math.max(1000, benchN);
  const effectiveBenchDim = Math.max(32, benchDim);

  // Concurrency factor across 8-vCPU node (accounting for cache/memory-bus contention)
  const coreParallelism =
    algorithm === 'brute_force' || algorithm === 'sq8'
      ? Math.min(vcpu, 5.2) // memory-bandwidth bound
      : Math.min(vcpu, 6.4); // compute / pointer-chase bound

  const dimRatio = dim / effectiveBenchDim;
  const nRatio = Math.max(0.25, shardSize / effectiveBenchN);

  let scalePenalty = 1;
  let dimPenalty = 1;
  let filterPenalty = 1;

  switch (algorithm) {
    case 'hnsw':
    case 'vamana': {
      const logScale =
        Math.log2(Math.max(16, shardSize)) / Math.log2(Math.max(16, effectiveBenchN));
      const cachePenalty = 1 + 0.14 * Math.max(0, Math.log10(Math.max(1, nRatio)));
      scalePenalty = Math.max(0.6, logScale) * cachePenalty;
      dimPenalty = Math.pow(dimRatio, 0.72);
      // Inline predicate-aware ACORN traversal penalty
      filterPenalty = Math.pow(1 / filterSelectivity, 0.42);
      break;
    }
    case 'ivf_pq': {
      scalePenalty = Math.pow(nRatio, 0.52);
      dimPenalty = Math.pow(dimRatio, 0.45);
      filterPenalty = Math.pow(1 / filterSelectivity, 0.48);
      break;
    }
    case 'binary_quant': {
      // Bitwise POPCNT scan with IVF coarse cell partitioning above 100K vectors
      const effectiveN =
        shardSize > 100_000
          ? Math.pow(shardSize / effectiveBenchN, 0.34)
          : Math.pow(nRatio, 0.65);
      scalePenalty = Math.max(0.5, effectiveN);
      dimPenalty = Math.pow(dimRatio, 0.28);
      filterPenalty = 1 + 0.3 * (1 - filterSelectivity);
      break;
    }
    case 'sq8': {
      // Production SQ8 uses coarse Voronoi/graph routing above 100K vectors (~12x candidate pruning)
      // while preserving exact proportionality to the measured Rust SIMD anchor QPS.
      const routingSpeedup = shardSize > 100_000 ? 0.14 : 1.0;
      const effectiveN =
        shardSize > 100_000
          ? Math.pow(shardSize / effectiveBenchN, 0.32) * routingSpeedup
          : Math.pow(nRatio, 0.65);
      scalePenalty = Math.max(0.15, effectiveN);
      dimPenalty = Math.pow(dimRatio, 0.45);
      filterPenalty = 1 + 0.25 * (1 - filterSelectivity);
      break;
    }
    case 'brute_force': {
      scalePenalty = Math.max(0.5, nRatio);
      dimPenalty = dimRatio;
      filterPenalty = 1 + 0.15 * (1 - filterSelectivity);
      break;
    }
  }

  return (baseQps * coreParallelism) / (scalePenalty * dimPenalty * filterPenalty);
}

function getArchitectureNote(algorithm: AlgorithmId, instanceType: string): string {
  switch (algorithm) {
    case 'hnsw':
      return `Full FP32 vectors + M=16 multi-layer graph resident in ${instanceType} RAM.`;
    case 'vamana':
      return `Flat α-RNG single-layer graph + FP32 vectors in ${instanceType} RAM.`;
    case 'sq8':
      return `4× Int8 scalar quantization with SIMD scan & exact rescore in ${instanceType} RAM.`;
    case 'ivf_pq':
      return `Coarse Voronoi cells + M-subspace PQ lookup tables in ${instanceType} RAM.`;
    case 'binary_quant':
      return `1-bit sign codes in RAM for POPCNT shortlist + FP32 rescore tier on ${instanceType} NVMe.`;
    case 'brute_force':
      return `Uncompressed exact SIMD dot/L2 scan across ${instanceType} shards (100% recall).`;
  }
}

export function simulateEnterpriseCost(
  rawWorkload: EnterpriseWorkload,
  benchmarks: BenchmarkSuite
): EnterpriseSimulationResult {
  const workload = clampWorkload(rawWorkload);
  const rawFp32Bytes = workload.corpusSize * 4 * workload.dim;
  const benchN = benchmarks.num_vectors || 49_000;
  const benchDim = benchmarks.dim || 100;

  // First pass: calculate nodes, cost, latency, recall per algorithm
  const draftEstimates = ALGORITHM_ORDER.map((algorithm) => {
    const cfg = ALGORITHM_CONFIGS[algorithm];
    const instanceType: 'r7g.2xlarge' | 'i4i.2xlarge' =
      algorithm === 'binary_quant' ? 'i4i.2xlarge' : 'r7g.2xlarge';
    const spec = AWS_INSTANCES[instanceType];

    const perVec = computeBytesPerVector(algorithm, workload.dim);
    const ramBytes = workload.corpusSize * perVec.ram;
    const nvmeBytes = workload.corpusSize * perVec.nvme;

    const ramNodes = Math.max(1, Math.ceil(ramBytes / (spec.usableRamGib * GIB)));
    const nvmeNodes =
      nvmeBytes > 0 && spec.usableNvmeGib > 0
        ? Math.max(1, Math.ceil(nvmeBytes / (spec.usableNvmeGib * GIB)))
        : 0;
    const storageNodes = Math.max(ramNodes, nvmeNodes);

    const anchorPoint = selectAnchorPoint(
      algorithm,
      benchmarks.points,
      workload.dim,
      workload.minRecall,
      workload.filterSelectivity
    );

    const expectedRecall = projectExpectedRecall(
      algorithm,
      anchorPoint,
      workload.dim,
      workload.filterSelectivity
    );
    const meetsRecallSla = expectedRecall >= workload.minRecall;

    // Iterative shard/replica sizing:
    // If storageNodes > 1, corpus is sharded across storageNodes (shardSize = corpusSize / storageNodes).
    // If aggregate cluster QPS across shards < targetQps, add read replicas (multiplying storageNodes).
    const shardSize = workload.corpusSize / storageNodes;
    const singleShardNodeQps = estimateSingleNodeQps(
      algorithm,
      anchorPoint,
      benchN,
      benchDim,
      shardSize,
      workload.dim,
      workload.filterSelectivity,
      spec.vcpu
    );

    // Scatter-gather query hits all storageNodes shards (each shard processes 1 query per incoming query),
    // so throughput of 1 full shard-set equals singleShardNodeQps. Adding replica sets scales QPS linearly.
    const replicaSetsNeeded = Math.max(1, Math.ceil(workload.targetQps / singleShardNodeQps));
    const computeNodes = storageNodes * replicaSetsNeeded;
    const nodesNeeded = Math.max(storageNodes, computeNodes);
    const projectedQpsCapacity = Math.round(singleShardNodeQps * replicaSetsNeeded);

    const meanServiceMs = 1000 / Math.max(0.5, singleShardNodeQps);
    const nvmeRescoreMs = algorithm === 'binary_quant' ? 1.65 : 0;
    const scatterGatherMs = storageNodes > 1 ? 0.45 * Math.log2(storageNodes) : 0;
    const projectedP99Ms = Number(
      (meanServiceMs * 2.15 + nvmeRescoreMs + scatterGatherMs).toFixed(2)
    );

    const monthlyUsd = nodesNeeded * spec.monthlyUsd;

    return {
      algorithm,
      label: cfg.label,
      shortLabel: cfg.shortLabel,
      color: cfg.color,
      instanceType,
      bytesPerVectorRam: perVec.ram,
      bytesPerVectorNvme: perVec.nvme,
      ramBytes,
      nvmeBytes,
      storageNodes,
      computeNodes,
      nodesNeeded,
      monthlyUsd,
      annualUsd: monthlyUsd * 12,
      projectedQpsCapacity,
      projectedP99Ms,
      expectedRecall,
      meetsRecallSla,
      meetsSla: meetsRecallSla && projectedQpsCapacity >= workload.targetQps,
      savingsVsHnswUsd: 0,
      savingsPct: 0,
      anchorPoint,
      architectureNote: getArchitectureNote(algorithm, instanceType),
    } satisfies EngineCostEstimate;
  });

  const hnswBaseline =
    draftEstimates.find((e) => e.algorithm === 'hnsw') ?? draftEstimates[0];

  const estimates = draftEstimates.map((est) => {
    const savingsVsHnswUsd = hnswBaseline.monthlyUsd - est.monthlyUsd;
    const savingsPct =
      hnswBaseline.monthlyUsd > 0
        ? Number(((savingsVsHnswUsd / hnswBaseline.monthlyUsd) * 100).toFixed(1))
        : 0;
    return {
      ...est,
      savingsVsHnswUsd,
      savingsPct,
    };
  });

  const updatedHnsw =
    estimates.find((e) => e.algorithm === 'hnsw') ?? estimates[0];

  // Auto-select lowest-cost SLA-meeting engine
  const slaMeeting = estimates.filter((e) => e.meetsSla);
  const recommended =
    slaMeeting.length > 0
      ? [...slaMeeting].sort(
          (a, b) =>
            a.monthlyUsd - b.monthlyUsd ||
            a.projectedP99Ms - b.projectedP99Ms ||
            b.expectedRecall - a.expectedRecall
        )[0]
      : [...estimates].sort(
          (a, b) => b.expectedRecall - a.expectedRecall || a.monthlyUsd - b.monthlyUsd
        )[0];

  return {
    workload,
    rawFp32Bytes,
    estimates,
    hnswBaseline: updatedHnsw,
    recommended,
    rustSdkSnippet: generateRustSdkSnippet(workload, recommended),
    k8sYamlSnippet: generateK8sYamlSnippet(workload, recommended),
  };
}

export function generateRustSdkSnippet(
  workload: EnterpriseWorkload,
  chosen: EngineCostEstimate
): string {
  const paramName = chosen.anchorPoint?.param_name ?? ALGORITHM_CONFIGS[chosen.algorithm].paramName;
  const paramVal =
    chosen.anchorPoint?.param_value ?? ALGORITHM_CONFIGS[chosen.algorithm].defaultParam;
  const filterPct = Math.round(workload.filterSelectivity * 100);

  let builderBlock = '';
  switch (chosen.algorithm) {
    case 'binary_quant':
      builderBlock = `    let index = BinaryQuantIndex::builder(dim)
        .with_nvme_rescore_path("/mnt/nvme/fp32_vectors.vbin")
        .rescore_oversample(${Math.max(128, Math.round(paramVal))})
        .build()?;`;
      break;
    case 'sq8':
      builderBlock = `    let index = Sq8Index::builder(dim)
        .with_metric(Metric::Cosine)
        .rescore_k(${Math.max(20, Math.round(paramVal))})
        .build()?;`;
      break;
    case 'ivf_pq':
      builderBlock = `    let index = IvfPqIndex::builder(dim)
        .nlist(${Math.max(256, Math.round(Math.sqrt(workload.corpusSize / chosen.storageNodes)))})
        .subspaces(${Math.max(16, Math.round(workload.dim / 20))})
        .nprobe(${Math.round(paramVal)})
        .build()?;`;
      break;
    case 'vamana':
      builderBlock = `    let index = VamanaIndex::builder(dim)
        .max_degree(32)
        .alpha(1.2)
        .l_search(${Math.round(paramVal)})
        .build()?;`;
      break;
    case 'brute_force':
      builderBlock = `    let index = SimdFlatIndex::builder(dim)
        .with_metric(Metric::Cosine)
        .build()?;`;
      break;
    case 'hnsw':
    default:
      builderBlock = `    let index = HnswIndex::builder(dim)
        .m(16)
        .ef_construction(200)
        .ef_search(${Math.round(paramVal)})
        .build()?;`;
      break;
  }

  return `// Vector Atlas Production Rust SDK (ann-core / ann-quant)
// Target: ${formatCompactCount(workload.corpusSize)} × ${workload.dim}d @ ${workload.targetQps.toLocaleString()} QPS (Recall ≥ ${(workload.minRecall * 100).toFixed(0)}%)
use ann_core::{Metric, SearchRequest, PredicateFilter};

pub fn init_cluster_shard(dim: usize) -> anyhow::Result<()> {
    assert_eq!(dim, ${workload.dim});
${builderBlock}

    // Inline ACORN-style predicate search (${filterPct}% tenant selectivity)
    let req = SearchRequest::new(&query_vec, 10)
        .with_param("${paramName}", ${Math.round(paramVal)})
        .with_filter(PredicateFilter::eq("tenant_id", active_tenant));

    let hits = index.search(&req)?;
    // Projected p99: ${chosen.projectedP99Ms.toFixed(2)}ms · Est. Recall@10: ${(chosen.expectedRecall * 100).toFixed(1)}%
    Ok(())
}`;
}

export function generateK8sYamlSnippet(
  workload: EnterpriseWorkload,
  chosen: EngineCostEstimate
): string {
  const replicaSets = Math.max(1, Math.round(chosen.nodesNeeded / Math.max(1, chosen.storageNodes)));
  const nvmeMount =
    chosen.bytesPerVectorNvme > 0
      ? `
          volumeMounts:
            - name: nvme-rescore
              mountPath: /mnt/nvme`
      : '';
  const nvmeClaim =
    chosen.bytesPerVectorNvme > 0
      ? `
  volumeClaimTemplates:
    - metadata:
        name: nvme-rescore
      spec:
        accessModes: ["ReadWriteOnce"]
        storageClassName: local-nvme
        resources:
          requests:
            storage: ${Math.max(100, Math.ceil((chosen.nvmeBytes / chosen.nodesNeeded / GIB) * 1.2))}Gi`
      : '';

  return `# Vector Atlas Kubernetes StatefulSet (${chosen.label})
# Cluster: ${chosen.nodesNeeded} × ${chosen.instanceType} (~$${chosen.monthlyUsd.toLocaleString()}/mo)
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: vector-atlas-${chosen.algorithm.replace('_', '-')}
  labels:
    app: vector-atlas
    engine: ${chosen.algorithm}
spec:
  serviceName: vector-atlas-headless
  replicas: ${chosen.nodesNeeded}
  selector:
    matchLabels:
      app: vector-atlas
  template:
    metadata:
      labels:
        app: vector-atlas
    spec:
      nodeSelector:
        node.kubernetes.io/instance-type: ${chosen.instanceType}
      containers:
        - name: ann-engine
          image: ghcr.io/vector-atlas/ann-server:v3.0-simd
          env:
            - name: VA_ALGORITHM
              value: "${chosen.algorithm}"
            - name: VA_VECTOR_DIM
              value: "${workload.dim}"
            - name: VA_SHARDS
              value: "${chosen.storageNodes}"
            - name: VA_REPLICAS
              value: "${replicaSets}"
            - name: VA_MIN_RECALL_SLA
              value: "${workload.minRecall.toFixed(2)}"
          resources:
            requests:
              cpu: "7"
              memory: "56Gi"
            limits:
              memory: "60Gi"${nvmeMount}${nvmeClaim}`;
}

export function formatUsd(amount: number): string {
  return `$${Math.round(amount).toLocaleString()}`;
}

export function formatCompactCount(n: number): string {
  if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(n % 1_000_000_000 === 0 ? 0 : 1)}B`;
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(n % 1_000_000 === 0 ? 0 : 1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(n % 1_000 === 0 ? 0 : 0)}K`;
  return n.toLocaleString();
}

export function formatStorageBytes(bytes: number): string {
  const tib = 1024 * 1024 * 1024 * 1024;
  const gib = 1024 * 1024 * 1024;
  const mib = 1024 * 1024;
  if (bytes >= tib) return `${(bytes / tib).toFixed(2)} TiB`;
  if (bytes >= gib) return `${(bytes / gib).toFixed(1)} GiB`;
  return `${(bytes / mib).toFixed(0)} MiB`;
}
