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

  it('explains BM25 term contributions sorted descending by score', () => {
    const engine = new AnnEngineAdapter();
    const res = engine.searchHybrid('FlashAttention GPU memory bandwidth', 'hnsw', 48, 'bm25');
    expect(res.hits.length).toBeGreaterThan(0);

    const topId = res.hits[0].id;
    const breakdown = engine.explainBm25('FlashAttention GPU memory bandwidth', topId);
    expect(breakdown.length).toBeGreaterThan(0);
    for (let i = 0; i < breakdown.length; i++) {
      expect(breakdown[i].tf).toBeGreaterThan(0);
      expect(breakdown[i].idf).toBeGreaterThan(0);
      expect(breakdown[i].score).toBeGreaterThan(0);
      if (i > 0) {
        expect(breakdown[i - 1].score).toBeGreaterThanOrEqual(breakdown[i].score);
      }
    }
    expect(breakdown.some((b) => b.term === 'flashattention')).toBe(true);
    expect(engine.explainBm25('FlashAttention', 999999)).toEqual([]);
  });

  it('finds similar papers excluding the source document', () => {
    const engine = new AnnEngineAdapter();
    const ds = engine.getDataset();
    const flashIdx = ds.papers?.findIndex((p) => p.title.includes('FlashAttention:')) ?? 0;
    const similar = engine.findSimilar(flashIdx, 'hnsw', 48, 6);

    expect(similar.source_id).toBe(flashIdx);
    expect(similar.hits.length).toBe(6);
    expect(similar.hits.every((h) => h.id !== flashIdx)).toBe(true);
    expect(similar.hits[0].rank).toBe(1);
    const neighborTitles = similar.hits.map((h) => ds.papers?.[h.id]?.title ?? '');
    expect(neighborTitles.some((t) => t.toLowerCase().includes('flashattention'))).toBe(true);
  });

  it('indexes a custom corpus and resets cleanly back to ArXiv', async () => {
    const engine = new AnnEngineAdapter();
    const originalCount = engine.getDataset().count;

    const stats = await engine.indexCustomCorpus('Engineering Notes', [
      {
        title: 'Raft Leader Election Timeout Tuning',
        abstract_text: 'Randomized election timeouts prevent split votes in distributed consensus clusters.',
        category: 'Consensus',
      },
      {
        title: 'INT8 Weight Quantization for KV Cache',
        abstract_text: 'Per-channel scalar quantization shrinks GPU memory bandwidth pressure during decoding.',
        category: 'Inference',
      },
      {
        title: 'Write-Ahead Log Group Commit',
        abstract_text: 'Batching fsync calls amortizes NVMe latency across concurrent storage transactions.',
        category: 'Storage',
      },
    ]);

    expect(stats.docCount).toBe(3);
    expect(stats.buildTimeMs).toBeGreaterThan(0);
    expect(stats.memorySummary.length).toBe(6);
    expect(engine.getIsCustomCorpus()).toBe(true);
    expect(engine.getDataset().count).toBe(3);

    const searchRes = engine.searchHybrid('KV cache quantization GPU', 'hnsw', 48, 'hybrid');
    expect(searchRes.hits.length).toBeGreaterThan(0);
    expect(engine.getDataset().papers?.[searchRes.hits[0].id]?.title).toContain('INT8 Weight Quantization');

    await engine.resetToArxiv();
    expect(engine.getIsCustomCorpus()).toBe(false);
    expect(engine.getDataset().count).toBe(originalCount);
  });

  it('runs a live browser benchmark across all 6 algorithms', async () => {
    const engine = new AnnEngineAdapter();
    const rows = await engine.runLiveBrowserBenchmark(10);

    expect(rows.length).toBe(6);
    expect(rows.map((r) => r.algorithm)).toEqual([
      'hnsw',
      'vamana',
      'ivf_pq',
      'sq8',
      'binary_quant',
      'brute_force',
    ]);
    for (const row of rows) {
      expect(row.paramLabel.length).toBeGreaterThan(0);
      expect(row.qps).toBeGreaterThan(0);
      expect(row.avgLatencyMs).toBeGreaterThan(0);
      expect(row.avgEvals).toBeGreaterThan(0);
      expect(row.memoryBytes).toBeGreaterThan(0);
      expect(row.recallAt10).toBeGreaterThanOrEqual(0);
      expect(row.recallAt10).toBeLessThanOrEqual(1);
    }
  });

  it('returns ordered per-index memory summary entries', () => {
    const engine = new AnnEngineAdapter();
    const summary = engine.getMemorySummary();
    expect(summary.map((s) => s.algorithm)).toEqual([
      'hnsw',
      'vamana',
      'ivf_pq',
      'sq8',
      'binary_quant',
      'brute_force',
    ]);
    for (const entry of summary) {
      expect(entry.memoryBytes).toBeGreaterThan(0);
    }
  });
});
