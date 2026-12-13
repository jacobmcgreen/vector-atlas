import { describe, expect, it } from 'vitest';
import type { BenchmarkSuite } from '../types/contracts';
import {
  AWS_INSTANCES,
  computeBytesPerVector,
  simulateEnterpriseCost,
  type EnterpriseWorkload,
} from './costModel';
import { BLUEPRINTS } from '../data/blueprints';

const SAMPLE_BENCHMARKS: BenchmarkSuite = {
  dataset_name: 'glove100_50k',
  num_vectors: 49000,
  num_queries: 1000,
  dim: 100,
  metric: 'Cosine',
  hardware: 'aarch64-macos',
  generated_at: '2026-12-13T00:00:00Z',
  points: [
    {
      algorithm: 'brute_force',
      param_name: 'exact',
      param_value: 1,
      recall_at_10: 1.0,
      qps: 2078,
      avg_latency_ms: 0.481,
      avg_distance_evals: 49000,
      memory_bytes: 19600048,
      build_time_ms: 2.2,
    },
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 32,
      recall_at_10: 0.9525,
      qps: 46060,
      avg_latency_ms: 0.0217,
      avg_distance_evals: 660,
      memory_bytes: 27619980,
      build_time_ms: 3783,
    },
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 128,
      recall_at_10: 0.9948,
      qps: 14507,
      avg_latency_ms: 0.0689,
      avg_distance_evals: 1858,
      memory_bytes: 27619980,
      build_time_ms: 3783,
    },
    {
      algorithm: 'vamana',
      param_name: 'l_search',
      param_value: 32,
      recall_at_10: 0.9615,
      qps: 30134,
      avg_latency_ms: 0.0332,
      avg_distance_evals: 716,
      memory_bytes: 27048112,
      build_time_ms: 6698,
    },
    {
      algorithm: 'vamana',
      param_name: 'l_search',
      param_value: 128,
      recall_at_10: 0.9953,
      qps: 8890,
      avg_latency_ms: 0.1125,
      avg_distance_evals: 1949,
      memory_bytes: 27048112,
      build_time_ms: 6698,
    },
    {
      algorithm: 'ivf_pq',
      param_name: 'nprobe',
      param_value: 32,
      recall_at_10: 0.6771,
      qps: 2942,
      avg_latency_ms: 0.3398,
      avg_distance_evals: 13097,
      memory_bytes: 1336976,
      build_time_ms: 1911,
    },
    {
      algorithm: 'sq8',
      param_name: 'rescore_k',
      param_value: 20,
      recall_at_10: 1.0,
      qps: 545.8,
      avg_latency_ms: 1.832,
      avg_distance_evals: 49020,
      memory_bytes: 4900800,
      build_time_ms: 5.9,
    },
    {
      algorithm: 'binary_quant',
      param_name: 'rescore_k',
      param_value: 256,
      recall_at_10: 0.8238,
      qps: 6285,
      avg_latency_ms: 0.1591,
      avg_distance_evals: 49256,
      memory_bytes: 784400,
      build_time_ms: 19.2,
    },
  ],
};

describe('enterprise costModel', () => {
  it('computes exact RAM and NVMe byte footprints per vector', () => {
    const dim = 1536;
    expect(computeBytesPerVector('hnsw', dim)).toEqual({
      ram: 4 * 1536 + 16 * 8,
      nvme: 0,
    });
    expect(computeBytesPerVector('vamana', dim)).toEqual({
      ram: 4 * 1536 + 32 * 4,
      nvme: 0,
    });
    expect(computeBytesPerVector('sq8', dim)).toEqual({
      ram: 1536 + 8,
      nvme: 0,
    });
    expect(computeBytesPerVector('ivf_pq', dim)).toEqual({
      ram: 1536 / 5 + 16,
      nvme: 0,
    });
    expect(computeBytesPerVector('binary_quant', dim)).toEqual({
      ram: Math.ceil(1536 / 64) * 8 + 8,
      nvme: 4 * 1536,
    });
    expect(computeBytesPerVector('brute_force', dim)).toEqual({
      ram: 4 * 1536,
      nvme: 0,
    });
  });

  it('selects lowest-cost SLA-meeting engine and computes savings vs HNSW', () => {
    const workload: EnterpriseWorkload = {
      corpusSize: 100_000_000,
      dim: 1536,
      targetQps: 300,
      minRecall: 0.92,
      filterSelectivity: 0.25,
    };

    const result = simulateEnterpriseCost(workload, SAMPLE_BENCHMARKS);

    expect(result.estimates).toHaveLength(6);
    expect(result.hnswBaseline.instanceType).toBe('r7g.2xlarge');
    expect(result.hnswBaseline.nodesNeeded).toBeGreaterThanOrEqual(10);
    expect(result.hnswBaseline.monthlyUsd).toBe(
      result.hnswBaseline.nodesNeeded * AWS_INSTANCES['r7g.2xlarge'].monthlyUsd
    );

    // Recommended engine must meet SLA and be <= HNSW monthly cost
    expect(result.recommended.meetsSla).toBe(true);
    expect(result.recommended.monthlyUsd).toBeLessThan(result.hnswBaseline.monthlyUsd);
    expect(result.recommended.savingsVsHnswUsd).toBe(
      result.hnswBaseline.monthlyUsd - result.recommended.monthlyUsd
    );
    expect(result.recommended.savingsPct).toBeGreaterThan(50);

    // IVF-PQ fails strict 0.92 recall SLA
    const ivf = result.estimates.find((e) => e.algorithm === 'ivf_pq')!;
    expect(ivf.meetsRecallSla).toBe(false);
    expect(ivf.meetsSla).toBe(false);
  });

  it('rejects binary_quant at ultra-high recall SLA (0.98) and picks high-recall alternative', () => {
    const workload: EnterpriseWorkload = {
      corpusSize: 80_000_000,
      dim: 1536,
      targetQps: 200,
      minRecall: 0.98,
      filterSelectivity: 0.2,
    };

    const result = simulateEnterpriseCost(workload, SAMPLE_BENCHMARKS);
    const bin = result.estimates.find((e) => e.algorithm === 'binary_quant')!;
    expect(bin.meetsRecallSla).toBe(false);
    expect(result.recommended.meetsSla).toBe(true);
    expect(result.recommended.expectedRecall).toBeGreaterThanOrEqual(0.98);
  });

  it('anchors QPS projections to measured BenchmarkSuite points', () => {
    const workload: EnterpriseWorkload = {
      corpusSize: 10_000_000,
      dim: 768,
      targetQps: 500,
      minRecall: 0.9,
      filterSelectivity: 0.5,
    };

    const slowerBench: BenchmarkSuite = {
      ...SAMPLE_BENCHMARKS,
      points: SAMPLE_BENCHMARKS.points.map((p) =>
        p.algorithm === 'hnsw' ? { ...p, qps: p.qps * 0.2 } : p
      ),
    };

    const fastRes = simulateEnterpriseCost(workload, SAMPLE_BENCHMARKS);
    const slowRes = simulateEnterpriseCost(workload, slowerBench);

    const fastHnsw = fastRes.estimates.find((e) => e.algorithm === 'hnsw')!;
    const slowHnsw = slowRes.estimates.find((e) => e.algorithm === 'hnsw')!;
    expect(slowHnsw.projectedP99Ms).toBeGreaterThan(fastHnsw.projectedP99Ms);
  });

  it('generates pre-filled Rust SDK and Kubernetes StatefulSet YAML snippets', () => {
    const workload: EnterpriseWorkload = {
      corpusSize: 50_000_000,
      dim: 1024,
      targetQps: 600,
      minRecall: 0.93,
      filterSelectivity: 0.15,
    };
    const result = simulateEnterpriseCost(workload, SAMPLE_BENCHMARKS);

    expect(result.rustSdkSnippet).toContain('assert_eq!(dim, 1024)');
    expect(result.rustSdkSnippet).toContain('15% tenant selectivity');
    expect(result.k8sYamlSnippet).toContain('kind: StatefulSet');
    expect(result.k8sYamlSnippet).toContain(`replicas: ${result.recommended.nodesNeeded}`);
    expect(result.k8sYamlSnippet).toContain(`value: "${result.recommended.algorithm}"`);
  });

  it('defines 6 valid enterprise blueprints with clamped workloads', () => {
    expect(BLUEPRINTS).toHaveLength(6);
    for (const bp of BLUEPRINTS) {
      const sim = simulateEnterpriseCost(bp.workload, SAMPLE_BENCHMARKS);
      expect(sim.recommended.meetsSla).toBe(true);
      expect(bp.sampleQuery.length).toBeGreaterThan(5);
    }
  });
});
