import { describe, expect, it } from 'vitest';
import { computeParetoFrontier, formatBytes } from './pareto';
import { createSpring1D, stepSpring1D } from './physics';
import type { SweepPoint } from '../types/contracts';

describe('pareto & physics utilities', () => {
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
        qps: 9000, // dominated by HNSW below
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

  it('converges damped spring physics cleanly toward target', () => {
    const spring = createSpring1D(0);
    spring.target = 10;
    for (let i = 0; i < 180; i++) {
      stepSpring1D(spring, 1 / 60, 180, 22);
    }
    expect(Math.abs(spring.value - 10)).toBeLessThan(0.01);
  });

  it('formats byte sizes cleanly', () => {
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(394_240)).toBe('385 KB');
    expect(formatBytes(7_290_000)).toBe('6.95 MB');
  });
});
