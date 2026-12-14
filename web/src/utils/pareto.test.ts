import { describe, expect, it } from 'vitest';
import { computeParetoFrontier, formatBytes } from './pareto';
import type { SweepPoint } from '../types/contracts';

describe('pareto utilities', () => {
  it('computes non-dominated Pareto frontier sorted by ascending recall', () => {
    const pts: SweepPoint[] = [
      {
        algorithm: 'ivf_pq',
        param_name: 'nprobe',
        param_value: 1,
        recall_at_10: 0.6,
        qps: 20000,
        avg_latency_ms: 0.05,
        avg_distance_evals: 200,
        memory_bytes: 400000,
        build_time_ms: 400,
      },
      {
        algorithm: 'ivf_pq',
        param_name: 'nprobe',
        param_value: 2,
        recall_at_10: 0.7,
        qps: 9000,
        avg_latency_ms: 0.11,
        avg_distance_evals: 300,
        memory_bytes: 400000,
        build_time_ms: 400,
      },
      {
        algorithm: 'hnsw',
        param_name: 'ef_search',
        param_value: 20,
        recall_at_10: 0.88,
        qps: 11000,
        avg_latency_ms: 0.09,
        avg_distance_evals: 170,
        memory_bytes: 7000000,
        build_time_ms: 650,
      },
      {
        algorithm: 'hnsw',
        param_name: 'ef_search',
        param_value: 64,
        recall_at_10: 0.98,
        qps: 4500,
        avg_latency_ms: 0.22,
        avg_distance_evals: 410,
        memory_bytes: 7000000,
        build_time_ms: 650,
      },
    ];

    const frontier = computeParetoFrontier(pts);
    expect(frontier.map((p) => p.recall_at_10)).toEqual([0.6, 0.88, 0.98]);
  });

  it('formats byte sizes cleanly', () => {
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(394_240)).toBe('385 KB');
    expect(formatBytes(7_290_000)).toBe('6.95 MB');
  });
});
