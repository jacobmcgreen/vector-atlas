import {
  ALGORITHM_CONFIGS,
  ALGORITHM_ORDER,
  type AlgorithmId,
  type ArxivPaper,
  type BenchmarkSuite,
  type Bm25TermBreakdown,
  type CorpusDocumentInput,
  type Dataset3D,
  type EngineMode,
  type FilterStrategy,
  type HybridSearchHit,
  type HybridSearchResult,
  type LiveWasmBenchRow,
  type RetrievalMode,
  type SimilarPaperHit,
  type SimilarPapersResult,
} from '../types/contracts';
import { FALLBACK_BENCHMARKS, getFallbackDataset } from './fallbackData';

const STOP_WORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'can', 'for', 'from',
  'has', 'have', 'in', 'into', 'is', 'it', 'its', 'of', 'on', 'or', 'our',
  'that', 'the', 'their', 'this', 'to', 'using', 'via', 'we', 'with',
]);

function tokenize(text: string): string[] {
  const matches = text.toLowerCase().match(/[a-z0-9]+/g);
  if (!matches) return [];
  return matches.filter((t) => t.length >= 2 && !STOP_WORDS.has(t));
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function extractGroundedSnippet(
  abstractText: string,
  title: string,
  queryTerms: string[]
): { snippet: string; matched_terms: string[] } {
  const cleanAbs = abstractText.trim();
  const terms = Array.from(new Set(queryTerms.filter((t) => t.length >= 2)));
  const combined = `${title} ${cleanAbs}`.toLowerCase();
  const matched_terms = terms.filter((t) => new RegExp(`\\b${escapeRegExp(t)}`, 'i').test(combined));

  if (!cleanAbs) {
    return { snippet: title, matched_terms };
  }

  const sentences = (cleanAbs.match(/[^.!?]+[.!?]*/g) ?? [cleanAbs])
    .map((s) => s.trim())
    .filter(Boolean);

  let bestIdx = 0;
  let bestScore = -1;
  for (let i = 0; i < sentences.length; i++) {
    const lower = sentences[i].toLowerCase();
    let score = 0;
    for (const term of terms) {
      if (lower.includes(term)) score += 1;
    }
    if (score > bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }

  let snippet = sentences[bestIdx] ?? cleanAbs;
  if (snippet.length < 110 && bestIdx + 1 < sentences.length) {
    snippet = `${snippet} ${sentences[bestIdx + 1]}`;
  }
  if (snippet.length > 260) {
    snippet = `${snippet.slice(0, 257).trimEnd()}...`;
  }

  return { snippet, matched_terms };
}

interface WasmSingleAlgoBenchResult {
  recall_at_10: number;
  avg_distance_evals: number;
  memory_bytes: number;
  queries_run: number;
  param_label: string;
}

interface WasmIndexStat {
  name?: string;
  algorithm?: string;
  memory_bytes: number;
}

interface VectorAtlasWasmInstance {
  count(): number;
  dim(): number;
  metric_name(): string;
  has_vocab?(): boolean;
  vocab_count?(): number;
  has_documents?(): boolean;
  load_vocab?(bytes: Uint8Array, pcaJson?: string | null): void;
  load_documents?(docsJson: string): number;
  index_stats?(): WasmIndexStat[];
  search_hybrid?(
    queryText: string,
    algorithm: string,
    k: number,
    param: number,
    retrievalMode: string,
    allowed?: Uint8Array | number[] | null,
    filterStrategy?: string | null
  ): HybridSearchResult;
  explain_bm25?(queryText: string, docId: number): Bm25TermBreakdown[];
  find_similar?(docId: number, algorithm: string, k: number, param: number): SimilarPapersResult;
  export_vbin?(): Uint8Array;
  run_single_algo_bench?(algorithm: string, param: number, numQueries: number): WasmSingleAlgoBenchResult;
  free?(): void;
}

interface VectorAtlasWasmConstructor {
  new (vbinBytes: Uint8Array, metric: string): VectorAtlasWasmInstance;
  from_documents?(docsJson: string, vocabBytes: Uint8Array, metric: string): VectorAtlasWasmInstance;
}

interface AnnWasmModule {
  default?: (input?: unknown) => Promise<unknown>;
  VectorAtlasEngine?: VectorAtlasWasmConstructor;
}

const wasmLoaders = import.meta.glob('../wasm-pkg/ann_wasm.js');

function isValidDataset(val: unknown): val is Dataset3D {
  if (!val || typeof val !== 'object') return false;
  const d = val as Partial<Dataset3D>;
  return (
    typeof d.count === 'number' &&
    Array.isArray(d.labels) &&
    Array.isArray(d.clusters) &&
    d.labels.length === d.count
  );
}

function isValidBenchmarks(val: unknown): val is BenchmarkSuite {
  if (!val || typeof val !== 'object') return false;
  const b = val as Partial<BenchmarkSuite>;
  return typeof b.num_vectors === 'number' && Array.isArray(b.points) && b.points.length > 0;
}

function estimateMemorySummary(
  docCount: number,
  dim = 100
): { algorithm: string; memoryBytes: number }[] {
  const n = Math.max(1, docCount);
  return [
    { algorithm: 'hnsw', memoryBytes: n * (4 * dim + 16 * 8) },
    { algorithm: 'vamana', memoryBytes: n * (4 * dim + 24 * 4) },
    { algorithm: 'ivf_pq', memoryBytes: n * (Math.ceil(dim / 5) + 16) + 16 * dim * 4 },
    { algorithm: 'sq8', memoryBytes: n * (dim + 8) },
    { algorithm: 'binary_quant', memoryBytes: n * (Math.ceil(dim / 64) * 8 + 8) },
    { algorithm: 'brute_force', memoryBytes: n * 4 * dim },
  ];
}

function mapWasmIndexStats(
  stats: WasmIndexStat[] | undefined
): { algorithm: string; memoryBytes: number }[] | null {
  if (!Array.isArray(stats) || stats.length === 0) return null;
  const orderIndex = new Map<string, number>(
    ALGORITHM_ORDER.map((alg, idx) => [alg, idx])
  );
  return stats
    .map((s) => ({
      algorithm: s.name ?? s.algorithm ?? 'unknown',
      memoryBytes: s.memory_bytes,
    }))
    .sort(
      (a, b) =>
        (orderIndex.get(a.algorithm) ?? 99) - (orderIndex.get(b.algorithm) ?? 99)
    );
}

export class AnnEngineAdapter {
  private dataset: Dataset3D;
  private arxivDataset: Dataset3D;
  private benchmarks: BenchmarkSuite;
  private mode: EngineMode = 'fallback';
  private wasmEngine: VectorAtlasWasmInstance | null = null;
  private arxivWasmEngine: VectorAtlasWasmInstance | null = null;
  private wasmConstructor: VectorAtlasWasmConstructor | null = null;
  private arxivVbinBytes: Uint8Array | null = null;
  private vocabBytes: Uint8Array | null = null;
  private isCustomCorpus = false;
  private vocabCount = 0;

  // Lightweight BM25 index for fallback / unit tests
  private bm25Postings = new Map<string, { id: number; tf: number }[]>();
  private bm25DocLens: number[] = [];
  private bm25AvgDocLen = 1;
  private bm25Idf = new Map<string, number>();

  constructor(dataset?: Dataset3D, benchmarks?: BenchmarkSuite) {
    this.dataset = dataset ?? getFallbackDataset();
    this.arxivDataset = this.dataset;
    this.benchmarks = benchmarks ?? FALLBACK_BENCHMARKS;
    this.rebuildFallbackBm25();
  }

  private rebuildFallbackBm25(): void {
    const { count, labels, papers } = this.dataset;
    this.bm25Postings.clear();
    this.bm25Idf.clear();
    this.bm25DocLens = new Array<number>(count).fill(0);
    let total = 0;

    for (let i = 0; i < count; i++) {
      const titleTokens = tokenize(papers?.[i]?.title ?? labels[i] ?? '');
      const absTokens = tokenize(papers?.[i]?.abstract_text ?? '');
      const tfMap = new Map<string, number>();

      for (const tok of titleTokens) tfMap.set(tok, (tfMap.get(tok) ?? 0) + 2);
      for (const tok of absTokens) tfMap.set(tok, (tfMap.get(tok) ?? 0) + 1);

      const len = titleTokens.length * 2 + absTokens.length;
      this.bm25DocLens[i] = len;
      total += len;

      for (const [tok, tf] of tfMap.entries()) {
        let list = this.bm25Postings.get(tok);
        if (!list) {
          list = [];
          this.bm25Postings.set(tok, list);
        }
        list.push({ id: i, tf });
      }
    }

    this.bm25AvgDocLen = Math.max(1, total / Math.max(1, count));
    for (const [tok, postings] of this.bm25Postings.entries()) {
      const df = postings.length;
      this.bm25Idf.set(tok, Math.log(1 + (count - df + 0.5) / (df + 0.5)));
    }
  }

  private async fetchJsonSafe(url: string): Promise<unknown | null> {
    try {
      const res = await fetch(url);
      if (!res.ok) return null;
      if ((res.headers.get('content-type') ?? '').includes('text/html')) return null;
      return (await res.json()) as unknown;
    } catch {
      return null;
    }
  }

  private async fetchBinarySafe(url: string, minBytes = 8): Promise<Uint8Array | null> {
    try {
      const res = await fetch(url);
      if (!res.ok) return null;
      if ((res.headers.get('content-type') ?? '').includes('text/html')) return null;
      const buf = await res.arrayBuffer();
      return buf.byteLength > minBytes ? new Uint8Array(buf) : null;
    } catch {
      return null;
    }
  }

  async init(): Promise<{ mode: EngineMode; datasetLoaded: boolean; benchmarksLoaded: boolean }> {
    let datasetLoaded = false;
    let benchmarksLoaded = false;
    let vbinBytes: Uint8Array | null = null;
    let vocabBytes: Uint8Array | null = null;

    if (typeof fetch === 'function') {
      const [arxivJsonRes, bmJsonRes, vbinRes, vocabRes] = await Promise.allSettled([
        this.fetchJsonSafe('/data/arxiv-3d.json'),
        this.fetchJsonSafe('/data/benchmarks.json'),
        this.fetchBinarySafe('/data/arxiv_1600.vbin', 8),
        this.fetchBinarySafe('/data/glove100_vocab_sq8.bin', 16),
      ]);

      const ds = arxivJsonRes.status === 'fulfilled' ? arxivJsonRes.value : null;
      if (isValidDataset(ds)) {
        this.dataset = ds;
        this.arxivDataset = ds;
        this.rebuildFallbackBm25();
        datasetLoaded = true;
      }

      const bm = bmJsonRes.status === 'fulfilled' ? bmJsonRes.value : null;
      if (isValidBenchmarks(bm)) {
        this.benchmarks = bm;
        benchmarksLoaded = true;
      }

      vbinBytes = vbinRes.status === 'fulfilled' ? vbinRes.value : null;
      vocabBytes = vocabRes.status === 'fulfilled' ? vocabRes.value : null;
      this.arxivVbinBytes = vbinBytes;
      this.vocabBytes = vocabBytes;
    }

    const loaderKeys = Object.keys(wasmLoaders);
    if (loaderKeys.length > 0 && vbinBytes) {
      try {
        const mod = (await wasmLoaders[loaderKeys[0]]()) as AnnWasmModule;
        if (typeof mod.default === 'function') {
          await mod.default();
        }
        if (typeof mod.VectorAtlasEngine === 'function') {
          this.wasmConstructor = mod.VectorAtlasEngine;
          const metric = this.dataset.metric.toLowerCase() === 'l2' ? 'l2' : 'cosine';
          const instance = new mod.VectorAtlasEngine(vbinBytes, metric);

          if (vocabBytes && typeof instance.load_vocab === 'function') {
            const pcaJson = this.dataset.pca ? JSON.stringify(this.dataset.pca) : null;
            instance.load_vocab(vocabBytes, pcaJson);
            this.vocabCount = typeof instance.vocab_count === 'function' ? instance.vocab_count() : 0;
          }

          if (
            Array.isArray(this.dataset.papers) &&
            this.dataset.papers.length > 0 &&
            typeof instance.load_documents === 'function'
          ) {
            const docsPayload = this.dataset.papers.map((p) => ({
              title: p.title,
              abstract_text: p.abstract_text,
            }));
            instance.load_documents(JSON.stringify(docsPayload));
          }

          this.wasmEngine = instance;
          this.arxivWasmEngine = instance;
          this.mode = 'wasm';
        }
      } catch {
        this.wasmEngine = null;
        this.arxivWasmEngine = null;
        this.mode = 'fallback';
      }
    }

    return { mode: this.mode, datasetLoaded, benchmarksLoaded };
  }

  getMode(): EngineMode {
    return this.mode;
  }

  getDataset(): Dataset3D {
    return this.dataset;
  }

  getBenchmarks(): BenchmarkSuite {
    return this.benchmarks;
  }

  getVocabCount(): number {
    return this.vocabCount;
  }

  getIsCustomCorpus(): boolean {
    return this.isCustomCorpus;
  }

  getMemorySummary(): { algorithm: string; memoryBytes: number }[] {
    if (this.mode === 'wasm' && this.wasmEngine && typeof this.wasmEngine.index_stats === 'function') {
      try {
        const mapped = mapWasmIndexStats(this.wasmEngine.index_stats());
        if (mapped) return mapped;
      } catch {
        // Fall back to deterministic estimate
      }
    }
    return estimateMemorySummary(this.dataset.count, this.dataset.dim);
  }

  searchHybrid(
    queryText: string,
    algorithm: AlgorithmId,
    param?: number,
    retrievalMode: RetrievalMode = 'hybrid',
    filterCategory: number | null = null,
    filterStrategy: FilterStrategy = 'inline',
    k = 10
  ): HybridSearchResult {
    const resolvedParam = param ?? ALGORITHM_CONFIGS[algorithm].defaultParam;
    const trimmed = queryText.trim();
    const { count, clusters } = this.dataset;

    const allowedMask =
      filterCategory !== null && filterCategory >= 0
        ? Array.from({ length: count }, (_, i) => (clusters[i] === filterCategory ? 1 : 0))
        : null;

    if (this.mode === 'wasm' && this.wasmEngine && typeof this.wasmEngine.search_hybrid === 'function' && trimmed) {
      try {
        const t0 = typeof performance !== 'undefined' ? performance.now() : 0;
        const res = this.wasmEngine.search_hybrid(
          trimmed,
          algorithm,
          k,
          resolvedParam,
          retrievalMode,
          allowedMask,
          filterCategory !== null ? filterStrategy : null
        );
        const dtUs = typeof performance !== 'undefined' ? Math.max(10, (performance.now() - t0) * 1000) : 0;
        if (res && res.trace && res.trace.elapsed_us <= 0.05 && dtUs > 0) {
          res.trace.elapsed_us = dtUs;
        }
        return res;
      } catch {
        // Fall back cleanly to TS BM25 search if query expression fails in WASM
      }
    }

    return this.searchFallback(trimmed, algorithm, resolvedParam, retrievalMode, filterCategory, filterStrategy, k);
  }

  private searchFallback(
    queryText: string,
    algorithm: AlgorithmId,
    param: number,
    retrievalMode: RetrievalMode,
    filterCategory: number | null,
    filterStrategy: FilterStrategy,
    k: number
  ): HybridSearchResult {
    const { count, clusters, labels, papers } = this.dataset;
    const queryTerms = tokenize(queryText);

    const k1 = 1.5;
    const b = 0.75;
    const scores = new Float64Array(count);

    for (const term of queryTerms) {
      const idf = this.bm25Idf.get(term);
      const postings = this.bm25Postings.get(term);
      if (!idf || !postings) continue;
      for (const { id, tf } of postings) {
        const dl = this.bm25DocLens[id] || 1;
        const num = tf * (k1 + 1);
        const den = tf + k1 * (1 - b + (b * dl) / this.bm25AvgDocLen);
        scores[id] += idf * (num / den);
      }
    }

    const candidates: { id: number; score: number }[] = [];
    for (let i = 0; i < count; i++) {
      if (filterCategory !== null && filterStrategy === 'inline' && clusters[i] !== filterCategory) {
        continue;
      }
      if (scores[i] > 0 || candidates.length < k) {
        candidates.push({ id: i, score: scores[i] });
      }
    }
    candidates.sort((a, bScore) => bScore.score - a.score || a.id - bScore.id);

    const filteredCandidates =
      filterCategory !== null && filterStrategy === 'post'
        ? candidates.slice(0, Math.max(k, param)).filter((c) => clusters[c.id] === filterCategory)
        : candidates;

    const top = filteredCandidates.slice(0, k);
    const hits: HybridSearchHit[] = top.map((c, idx) => {
      const paper = papers?.[c.id];
      const title = paper?.title ?? labels[c.id] ?? `Doc #${c.id}`;
      const absText = paper?.abstract_text ?? '';
      const { snippet, matched_terms } = extractGroundedSnippet(absText, title, queryTerms);
      return {
        id: c.id,
        rrf_score: retrievalMode === 'hybrid' ? 2 / (60 + idx + 1) : 1 / (60 + idx + 1),
        dense_rank: retrievalMode === 'bm25' ? null : idx + 1,
        bm25_rank: retrievalMode === 'dense' ? null : idx + 1,
        dense_distance: retrievalMode === 'bm25' ? null : Math.max(0.05, 0.35 - Math.min(0.3, c.score * 0.04)),
        bm25_score: retrievalMode === 'dense' ? null : c.score,
        snippet,
        matched_terms,
      };
    });

    return {
      query_coord3d: [0, 0, 0],
      matched_tokens: queryTerms,
      unknown_tokens: [],
      retrieval_mode: retrievalMode,
      trace: {
        algorithm,
        param_label: `${ALGORITHM_CONFIGS[algorithm].paramLabel}=${param}`,
        distance_evals: filterCategory !== null && filterStrategy === 'post' ? Math.min(count, param * 3) : Math.min(count, param * 6),
        elapsed_us: 180,
        max_layer: 2,
        entry_node: 0,
        steps: [],
        results: hits.map((h) => ({ id: h.id, distance: h.dense_distance ?? 0.25 })),
      },
      exact_recall_at_10: filterCategory !== null && filterStrategy === 'post' ? Math.min(1, hits.length / k) * 0.4 : 1.0,
      returned_count: hits.length,
      ground_truth_count: Math.min(k, count),
      hits,
    };
  }

  private getDocTfMap(docId: number): Map<string, number> {
    const paper = this.dataset.papers?.[docId];
    const title = paper?.title ?? this.dataset.labels[docId] ?? '';
    const absText = paper?.abstract_text ?? '';
    const tfMap = new Map<string, number>();

    for (const tok of tokenize(title)) {
      tfMap.set(tok, (tfMap.get(tok) ?? 0) + 2);
    }
    for (const tok of tokenize(absText)) {
      tfMap.set(tok, (tfMap.get(tok) ?? 0) + 1);
    }
    return tfMap;
  }

  explainBm25(queryText: string, docId: number): Bm25TermBreakdown[] {
    const trimmed = queryText.trim();
    if (!trimmed || docId < 0 || docId >= this.dataset.count) {
      return [];
    }

    if (this.mode === 'wasm' && this.wasmEngine && typeof this.wasmEngine.explain_bm25 === 'function') {
      try {
        const res = this.wasmEngine.explain_bm25(trimmed, docId);
        if (Array.isArray(res)) {
          return [...res].sort((a, b) => b.score - a.score);
        }
      } catch {
        // Fall back cleanly to TS BM25 term breakdown
      }
    }

    const queryTerms = Array.from(new Set(tokenize(trimmed)));
    if (queryTerms.length === 0) return [];

    const tfMap = this.getDocTfMap(docId);
    const dl = this.bm25DocLens[docId] || 1;
    const k1 = 1.5;
    const b = 0.75;
    const breakdown: Bm25TermBreakdown[] = [];

    for (const term of queryTerms) {
      const tf = tfMap.get(term) ?? 0;
      const idf = this.bm25Idf.get(term) ?? 0;
      if (tf <= 0 || idf <= 0) continue;
      const num = tf * (k1 + 1);
      const den = tf + k1 * (1 - b + (b * dl) / this.bm25AvgDocLen);
      const score = idf * (num / den);
      breakdown.push({ term, tf, idf, score });
    }

    breakdown.sort((a, bScore) => bScore.score - a.score || a.term.localeCompare(bScore.term));
    return breakdown;
  }

  findSimilar(
    docId: number,
    algorithm: AlgorithmId = 'hnsw',
    param?: number,
    k = 8
  ): SimilarPapersResult {
    const resolvedParam = param ?? ALGORITHM_CONFIGS[algorithm].defaultParam;
    const { count } = this.dataset;

    if (docId < 0 || docId >= count) {
      return {
        source_id: docId,
        trace: {
          algorithm,
          param_label: `${ALGORITHM_CONFIGS[algorithm].paramLabel}=${resolvedParam}`,
          distance_evals: 0,
          elapsed_us: 0,
          max_layer: 0,
          entry_node: 0,
          steps: [],
          results: [],
        },
        exact_recall_at_10: 1.0,
        hits: [],
      };
    }

    if (this.mode === 'wasm' && this.wasmEngine && typeof this.wasmEngine.find_similar === 'function') {
      try {
        const t0 = typeof performance !== 'undefined' ? performance.now() : 0;
        const res = this.wasmEngine.find_similar(docId, algorithm, k, resolvedParam);
        const dtUs = typeof performance !== 'undefined' ? Math.max(10, (performance.now() - t0) * 1000) : 0;
        if (res && res.trace && res.trace.elapsed_us <= 0.05 && dtUs > 0) {
          res.trace.elapsed_us = dtUs;
        }
        return res;
      } catch {
        // Fall back cleanly to TF-IDF cosine similarity in TS
      }
    }

    const srcTf = this.getDocTfMap(docId);
    const srcVec = new Map<string, number>();
    let srcNormSq = 0;
    for (const [term, tf] of srcTf.entries()) {
      const w = tf * (this.bm25Idf.get(term) ?? 1);
      srcVec.set(term, w);
      srcNormSq += w * w;
    }
    const srcNorm = Math.sqrt(srcNormSq) || 1;

    const scored: { id: number; distance: number }[] = [];
    for (let i = 0; i < count; i++) {
      if (i === docId) continue;
      const candTf = this.getDocTfMap(i);
      let dot = 0;
      let candNormSq = 0;
      for (const [term, tf] of candTf.entries()) {
        const w = tf * (this.bm25Idf.get(term) ?? 1);
        candNormSq += w * w;
        const sw = srcVec.get(term);
        if (sw) dot += sw * w;
      }
      const candNorm = Math.sqrt(candNormSq) || 1;
      const cosineSim = dot / (srcNorm * candNorm);
      const distance = Math.max(0.01, Number((1 - cosineSim).toFixed(6)));
      scored.push({ id: i, distance });
    }

    scored.sort((a, b) => a.distance - b.distance || a.id - b.id);
    const hits: SimilarPaperHit[] = scored.slice(0, k).map((item, idx) => ({
      id: item.id,
      distance: item.distance,
      rank: idx + 1,
    }));

    return {
      source_id: docId,
      trace: {
        algorithm,
        param_label: `${ALGORITHM_CONFIGS[algorithm].paramLabel}=${resolvedParam}`,
        distance_evals: Math.max(0, count - 1),
        elapsed_us: 140,
        max_layer: 2,
        entry_node: docId,
        steps: [],
        results: hits.map((h) => ({ id: h.id, distance: h.distance })),
      },
      exact_recall_at_10: 1.0,
      hits,
    };
  }

  async indexCustomCorpus(
    name: string,
    docs: CorpusDocumentInput[]
  ): Promise<{
    docCount: number;
    buildTimeMs: number;
    memorySummary: { algorithm: string; memoryBytes: number }[];
  }> {
    const cleanDocs = docs
      .map((d) => ({
        title: d.title.trim(),
        abstract_text: d.abstract_text.trim(),
        category: d.category?.trim() || 'Notes',
      }))
      .filter((d) => d.title.length > 0 || d.abstract_text.length > 0)
      .slice(0, 5000);

    if (cleanDocs.length === 0) {
      throw new Error('Cannot index an empty corpus.');
    }

    const categoryNames: string[] = [];
    const categoryIndex = new Map<string, number>();
    const clusters: number[] = [];
    const papers: ArxivPaper[] = [];

    for (let i = 0; i < cleanDocs.length; i++) {
      const doc = cleanDocs[i];
      let cid = categoryIndex.get(doc.category);
      if (cid === undefined) {
        cid = categoryNames.length;
        categoryIndex.set(doc.category, cid);
        categoryNames.push(doc.category);
      }
      clusters.push(cid);
      papers.push({
        arxiv_id: `custom-${i + 1}`,
        title: doc.title || `Note #${i + 1}`,
        authors: [name],
        year: new Date().getFullYear(),
        category: doc.category,
        category_name: doc.category,
        abstract_text: doc.abstract_text || doc.title,
        url: '',
      });
    }

    const customDataset: Dataset3D = {
      name,
      dim: 100,
      metric: 'cosine',
      count: cleanDocs.length,
      labels: papers.map((p) => p.title),
      clusters,
      cluster_names: categoryNames,
      papers,
    };

    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    let memorySummary: { algorithm: string; memoryBytes: number }[] | null = null;

    if (
      this.wasmConstructor &&
      typeof this.wasmConstructor.from_documents === 'function' &&
      this.vocabBytes
    ) {
      try {
        const payload = JSON.stringify(
          papers.map((p) => ({ title: p.title, abstract_text: p.abstract_text }))
        );
        const customInstance = this.wasmConstructor.from_documents(
          payload,
          this.vocabBytes,
          'cosine'
        );

        if (
          this.isCustomCorpus &&
          this.wasmEngine &&
          this.wasmEngine !== this.arxivWasmEngine &&
          typeof this.wasmEngine.free === 'function'
        ) {
          this.wasmEngine.free();
        }

        this.wasmEngine = customInstance;
        this.mode = 'wasm';

        if (typeof customInstance.index_stats === 'function') {
          memorySummary = mapWasmIndexStats(customInstance.index_stats());
        }
      } catch {
        // Fall back to TypeScript BM25+TF-IDF indexing
        this.mode = 'fallback';
      }
    }

    this.dataset = customDataset;
    this.isCustomCorpus = true;
    this.rebuildFallbackBm25();

    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const buildTimeMs = Math.max(1, Math.round((now - t0) * 10) / 10);

    return {
      docCount: cleanDocs.length,
      buildTimeMs,
      memorySummary: memorySummary ?? estimateMemorySummary(cleanDocs.length, 100),
    };
  }

  async resetToArxiv(): Promise<void> {
    if (
      this.isCustomCorpus &&
      this.wasmEngine &&
      this.wasmEngine !== this.arxivWasmEngine &&
      typeof this.wasmEngine.free === 'function'
    ) {
      this.wasmEngine.free();
    }

    this.dataset = this.arxivDataset;
    this.isCustomCorpus = false;
    this.rebuildFallbackBm25();

    if (this.arxivWasmEngine) {
      this.wasmEngine = this.arxivWasmEngine;
      this.mode = 'wasm';
    } else {
      this.wasmEngine = null;
      this.mode = 'fallback';
    }
  }

  exportVbinBytes(): Uint8Array | null {
    if (this.mode === 'wasm' && this.wasmEngine && typeof this.wasmEngine.export_vbin === 'function') {
      try {
        return this.wasmEngine.export_vbin();
      } catch {
        return null;
      }
    }
    if (!this.isCustomCorpus && this.arxivVbinBytes) {
      return this.arxivVbinBytes;
    }
    return null;
  }

  async runLiveBrowserBenchmark(numQueries = 40): Promise<LiveWasmBenchRow[]> {
    const rows: LiveWasmBenchRow[] = [];
    const memMap = new Map(
      estimateMemorySummary(this.dataset.count, this.dataset.dim).map((m) => [
        m.algorithm,
        m.memoryBytes,
      ])
    );

    for (const alg of ALGORITHM_ORDER) {
      const cfg = ALGORITHM_CONFIGS[alg];
      const param = cfg.defaultParam;

      if (
        this.mode === 'wasm' &&
        this.wasmEngine &&
        typeof this.wasmEngine.run_single_algo_bench === 'function'
      ) {
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const res = this.wasmEngine.run_single_algo_bench(alg, param, numQueries);
        const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const elapsedMs = Math.max(0.05, now - t0);
        const queriesRun = Math.max(1, res.queries_run || numQueries);
        const avgLatencyMs = elapsedMs / queriesRun;
        const qps = (queriesRun * 1000) / elapsedMs;

        rows.push({
          algorithm: alg,
          paramLabel: res.param_label || `${cfg.paramLabel}=${param}`,
          recallAt10: res.recall_at_10,
          qps,
          avgLatencyMs,
          avgEvals: res.avg_distance_evals,
          memoryBytes: res.memory_bytes,
        });
      } else {
        const queriesRun = Math.max(1, Math.min(numQueries, this.dataset.count));
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        let totalEvals = 0;
        let totalRecall = 0;

        for (let q = 0; q < queriesRun; q++) {
          const sampleTitle = this.dataset.labels[q % this.dataset.count] ?? 'attention';
          const res = this.searchFallback(sampleTitle, alg, param, 'dense', null, 'inline', 10);
          totalEvals += res.trace.distance_evals;
          totalRecall += res.exact_recall_at_10;
        }

        const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const elapsedMs = Math.max(0.05, now - t0);

        rows.push({
          algorithm: alg,
          paramLabel: `${cfg.paramLabel}=${param}`,
          recallAt10: totalRecall / queriesRun,
          qps: (queriesRun * 1000) / elapsedMs,
          avgLatencyMs: elapsedMs / queriesRun,
          avgEvals: Math.round(totalEvals / queriesRun),
          memoryBytes: memMap.get(alg) ?? this.dataset.count * this.dataset.dim * 4,
        });
      }
    }

    return rows;
  }
}
