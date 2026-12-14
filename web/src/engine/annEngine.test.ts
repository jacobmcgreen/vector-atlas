import { describe, expect, it } from 'vitest';
import { AnnEngineAdapter } from './annEngine';
import { getFallbackDataset } from './fallbackData';

describe('AnnEngineAdapter', () => {
  it('loads the deterministic ArXiv fallback corpus and benchmarks', () => {
    const ds = getFallbackDataset();
    expect(ds.count).toBeGreaterThanOrEqual(12);
    expect(ds.papers?.length).toBe(ds.count);
    expect(ds.cluster_names?.length).toBe(8);
  });

  it('runs hybrid, dense, and bm25 queries and supports category filtering', () => {
    const engine = new AnnEngineAdapter();
    const ds = engine.getDataset();

    const hybrid = engine.searchHybrid('FlashAttention GPU memory bandwidth', 'hnsw', 48, 'hybrid');
    expect(hybrid.retrieval_mode).toBe('hybrid');
    expect(hybrid.hits.length).toBeGreaterThan(0);
    expect(ds.papers?.[hybrid.hits[0].id]?.title.toLowerCase()).toContain('flashattention');
    expect(hybrid.hits[0].matched_terms.length).toBeGreaterThan(0);

    const bm25 = engine.searchHybrid('Raft distributed consensus', 'hnsw', 48, 'bm25');
    expect(bm25.retrieval_mode).toBe('bm25');
    expect(bm25.hits[0].bm25_rank).toBe(1);

    const dense = engine.searchHybrid('Mixture of Experts routing', 'vamana', 48, 'dense');
    expect(dense.retrieval_mode).toBe('dense');
    expect(dense.hits[0].dense_rank).toBe(1);

    const filtered = engine.searchHybrid('Diffusion robotic manipulation', 'hnsw', 48, 'hybrid', 4, 'inline');
    expect(filtered.hits.length).toBeGreaterThan(0);
    for (const hit of filtered.hits) {
      expect(ds.clusters[hit.id]).toBe(4);
    }
  });
});
