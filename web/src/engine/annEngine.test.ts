import { describe, expect, it } from 'vitest';
import { AnnEngineAdapter } from './annEngine';
import { getFallbackDataset } from './fallbackData';
import type { AlgorithmId } from '../types/contracts';

describe('AnnEngineAdapter v3 (ArXiv Hybrid + 6 ANN Indexes)', () => {
  it('provides a deterministic ArXiv 3D dataset with papers, 8 categories, voronoi, prune diff, and build stages', () => {
    const ds = getFallbackDataset();
    expect(ds.count).toBeGreaterThanOrEqual(200);
    expect(ds.labels.length).toBe(ds.count);
    expect(ds.papers?.length).toBe(ds.count);
    expect(ds.coords3d.length).toBe(ds.count);
    expect(ds.clusters.length).toBe(ds.count);
    expect(ds.cluster_names?.length).toBe(8);
    expect(ds.voronoi?.length).toBe(8);
    expect(ds.vamana_prune_diff?.pruned_edges.length).toBeGreaterThan(0);
    expect(ds.vamana_prune_diff?.added_edges.length).toBeGreaterThan(0);
    expect(ds.hnsw_build_stages?.length).toBe(6);
    expect(ds.topology.max_layer).toBe(3);
  });

  it('produces valid SearchTrace contracts for all 6 ANN algorithms', () => {
    const engine = new AnnEngineAdapter();
    const queryId = 0;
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

  it('runs Hybrid RRF, Vector Dense, and Keyword BM25 search over ArXiv AI/ML papers', () => {
    const engine = new AnnEngineAdapter();
    const ds = engine.getDataset();

    const hybrid = engine.searchHybrid('FlashAttention GPU memory bandwidth', 'hnsw', 48, 'hybrid');
    expect(hybrid.retrieval_mode).toBe('hybrid');
    expect(hybrid.hits.length).toBe(10);
    expect(hybrid.hits[0].rrf_score).toBeGreaterThan(0);
    expect(hybrid.hits[0].snippet.length).toBeGreaterThan(20);
    expect(hybrid.hits[0].matched_terms.length).toBeGreaterThan(0);
    const topTitle = ds.papers?.[hybrid.hits[0].id]?.title.toLowerCase() ?? '';
    expect(topTitle).toContain('flashattention');

    const denseOnly = engine.searchHybrid('Sparse Mixture of Experts routing', 'vamana', 40, 'dense');
    expect(denseOnly.retrieval_mode).toBe('dense');
    expect(denseOnly.hits.length).toBe(10);
    expect(denseOnly.hits[0].dense_rank).toBe(1);

    const bm25Only = engine.searchHybrid('Adversarial prompt security attacks', 'hnsw', 32, 'bm25');
    expect(bm25Only.retrieval_mode).toBe('bm25');
    expect(bm25Only.hits.length).toBeGreaterThan(0);
    expect(bm25Only.hits[0].bm25_rank).toBe(1);
    expect(bm25Only.hits[0].bm25_score).toBeGreaterThan(0);

    // Filtered hybrid search (inline ACORN vs naive post-filter on cs.RO Robotics = 4)
    const filteredInline = engine.searchHybrid(
      'Diffusion robotic manipulation',
      'hnsw',
      48,
      'hybrid',
      4,
      'inline_acorn'
    );
    expect(filteredInline.hits.length).toBe(10);
    for (const hit of filteredInline.hits) {
      expect(ds.clusters[hit.id]).toBe(4);
    }
  });

  it('runs simultaneous Race Mode and Filtered ANN comparison', () => {
    const engine = new AnnEngineAdapter();
    const { race } = engine.runRace('Distributed database consensus', undefined, 10);
    expect(race.hnsw.results.length).toBe(10);
    expect(race.vamana.results.length).toBe(10);
    expect(race.ivf_pq.results.length).toBe(10);
    expect(race.sq8?.results.length).toBe(10);
    expect(race.binary_quant?.results.length).toBe(10);

    const { comparison } = engine.runFilterComparison('FlashAttention GPU memory bandwidth', 6, 32, 10);
    expect(comparison.naive.returnedCount).toBeLessThanOrEqual(comparison.inline.returnedCount);
    expect(comparison.inline.returnedCount).toBe(10);
    expect(comparison.inline.recallAt10).toBeGreaterThanOrEqual(comparison.naive.recallAt10);
  });
});
