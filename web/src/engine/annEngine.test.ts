import { describe, expect, it } from 'vitest';
import { AnnEngineAdapter } from './annEngine';
import { getFallbackDataset } from './fallbackData';

describe('AnnEngineAdapter', () => {
  it('provides a valid deterministic 3D dataset with hierarchical layer topology', () => {
    const ds = getFallbackDataset();
    expect(ds.count).toBeGreaterThanOrEqual(400);
    expect(ds.labels.length).toBe(ds.count);
    expect(ds.coords3d.length).toBe(ds.count);
    expect(ds.clusters.length).toBe(ds.count);
    expect(ds.topology.max_layer).toBe(3);
    expect(ds.topology.layer_edges.length).toBe(ds.topology.max_layer + 1);
    expect(ds.topology.node_max_layer[ds.topology.entry_node]).toBe(
      ds.topology.max_layer
    );
  });

  it('produces valid SearchTrace contracts for HNSW, Vamana, IVF-PQ, and Brute-Force', () => {
    const engine = new AnnEngineAdapter();
    const queryId = 15;
    const truth = engine.computeExactTopK(queryId, 10);
    expect(truth.length).toBe(10);
    expect(truth[0].id).toBe(queryId);
    expect(truth[0].distance).toBe(0);

    // HNSW
    const hnsw = engine.searchWithTrace('hnsw', queryId, 48, 10);
    expect(hnsw.algorithm).toBe('hnsw');
    expect(hnsw.results.length).toBe(10);
    expect(hnsw.steps[0].kind).toBe('enter');
    expect(hnsw.steps.some((s) => s.kind === 'layer_descend')).toBe(true);
    expect(hnsw.steps.some((s) => s.kind === 'result')).toBe(true);
    expect(engine.computeRecall(hnsw.results, truth, 10)).toBeGreaterThanOrEqual(0.7);

    // Vamana
    const vamana = engine.searchWithTrace('vamana', queryId, 48, 10);
    expect(vamana.algorithm).toBe('vamana');
    expect(vamana.results.length).toBe(10);
    expect(vamana.steps[0].kind).toBe('enter');
    expect(vamana.steps.some((s) => s.kind === 'result')).toBe(true);

    // IVF-PQ
    const ivf = engine.searchWithTrace('ivf_pq', queryId, 4, 10);
    expect(ivf.algorithm).toBe('ivf_pq');
    expect(ivf.results.length).toBe(10);
    expect(ivf.steps.some((s) => s.kind === 'cluster_probe')).toBe(true);

    // Brute-force exact
    const bf = engine.searchWithTrace('brute_force', queryId, 1, 10);
    expect(bf.algorithm).toBe('brute_force');
    expect(bf.results.length).toBe(10);
    expect(engine.computeRecall(bf.results, truth, 10)).toBe(1);
  });
});
