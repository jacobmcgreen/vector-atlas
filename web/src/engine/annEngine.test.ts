import { describe, expect, it } from 'vitest';
import { AnnEngineAdapter } from './annEngine';
import { getFallbackDataset } from './fallbackData';
import type { AlgorithmId } from '../types/contracts';

describe('AnnEngineAdapter v2', () => {
  it('provides a valid deterministic 3D dataset with v2 metadata (clusters, voronoi, prune diff, stages)', () => {
    const ds = getFallbackDataset();
    expect(ds.count).toBeGreaterThanOrEqual(500);
    expect(ds.labels.length).toBe(ds.count);
    expect(ds.coords3d.length).toBe(ds.count);
    expect(ds.clusters.length).toBe(ds.count);
    expect(ds.cluster_names?.length).toBe(12);
    expect(ds.voronoi?.length).toBe(12);
    expect(ds.vamana_prune_diff?.pruned_edges.length).toBeGreaterThan(0);
    expect(ds.vamana_prune_diff?.added_edges.length).toBeGreaterThan(0);
    expect(ds.hnsw_build_stages?.length).toBe(6);
    expect(ds.topology.max_layer).toBe(3);
  });

  it('produces valid SearchTrace contracts for all 6 v2 algorithms', () => {
    const engine = new AnnEngineAdapter();
    const queryId = 15;
    const truth = engine.computeExactTopK(queryId, 10);
    expect(truth.length).toBe(10);
    expect(truth[0].id).toBe(queryId);
    expect(truth[0].distance).toBe(0);

    const configs: [AlgorithmId, number][] = [
      ['hnsw', 48],
      ['vamana', 48],
      ['ivf_pq', 4],
      ['sq8', 40],
      ['binary_quant', 60],
      ['brute_force', 1],
    ];

    for (const [algo, param] of configs) {
      const trace = engine.searchWithTrace(algo, queryId, param, 10);
      expect(trace.algorithm).toBe(algo);
      expect(trace.results.length).toBe(10);
      expect(trace.steps.length).toBeGreaterThan(0);
      expect(trace.steps.some((s) => s.kind === 'result')).toBe(true);
    }

    const bf = engine.searchWithTrace('brute_force', queryId, 1, 10);
    expect(engine.computeRecall(bf.results, truth, 10)).toBe(1);

    const ivf = engine.searchWithTrace('ivf_pq', queryId, 4, 10);
    expect(ivf.steps.some((s) => s.kind === 'cluster_probe')).toBe(true);
  });

  it('resolves free-text and vector arithmetic queries ("king - man + woman", "paris - france + japan")', () => {
    const engine = new AnnEngineAdapter();
    const kingQueen = engine.searchExpression('king - man + woman', 'hnsw', 48, 10);
    expect(kingQueen.matched_tokens).toContain('king');
    expect(kingQueen.matched_tokens).toContain('-man');
    expect(kingQueen.matched_tokens).toContain('woman');
    const topLabels = kingQueen.trace.results.map((r) => engine.getDataset().labels[r.id]);
    expect(topLabels).toContain('queen');

    const parisTokyo = engine.searchExpression('paris - france + japan', 'vamana', 48, 10);
    const topParis = parisTokyo.trace.results.map((r) => engine.getDataset().labels[r.id]);
    expect(topParis).toContain('tokyo');
  });

  it('runs simultaneous Race Mode and Filtered ANN comparison', () => {
    const engine = new AnnEngineAdapter();
    const { race } = engine.runRace('quantum physics black hole', undefined, 10);
    expect(race.hnsw.results.length).toBe(10);
    expect(race.vamana.results.length).toBe(10);
    expect(race.ivf_pq.results.length).toBe(10);
    expect(race.sq8?.results.length).toBe(10);
    expect(race.binary_quant?.results.length).toBe(10);

    const { comparison } = engine.runFilterComparison('king - man + woman', 3, 32, 10);
    expect(comparison.naive.returnedCount).toBeLessThanOrEqual(comparison.inline.returnedCount);
    expect(comparison.inline.returnedCount).toBe(10);
    expect(comparison.inline.recallAt10).toBeGreaterThan(comparison.naive.recallAt10);
  });
});
