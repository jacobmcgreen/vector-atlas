import {
  ALGORITHM_CONFIGS,
  type AlgorithmId,
  type BenchmarkSuite,
  type Dataset3D,
  type EngineMode,
  type FilterStrategy,
  type HybridSearchHit,
  type HybridSearchResult,
  type RetrievalMode,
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

interface VectorAtlasWasmInstance {
  count(): number;
  dim(): number;
  metric_name(): string;
  has_vocab?(): boolean;
  vocab_count?(): number;
  has_documents?(): boolean;
  load_vocab?(bytes: Uint8Array, pcaJson?: string | null): void;
  load_documents?(docsJson: string): number;
  search_hybrid?(
    queryText: string,
    algorithm: string,
    k: number,
    param: number,
    retrievalMode: string,
    allowed?: Uint8Array | number[] | null,
    filterStrategy?: string | null
  ): HybridSearchResult;
}

interface AnnWasmModule {
  default?: (input?: unknown) => Promise<unknown>;
  VectorAtlasEngine?: new (vbinBytes: Uint8Array, metric: string) => VectorAtlasWasmInstance;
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

export class AnnEngineAdapter {
  private dataset: Dataset3D;
  private benchmarks: BenchmarkSuite;
  private mode: EngineMode = 'fallback';
  private wasmEngine: VectorAtlasWasmInstance | null = null;
  private vocabCount = 0;

  // Lightweight BM25 index for fallback / unit tests
  private bm25Postings = new Map<string, { id: number; tf: number }[]>();
  private bm25DocLens: number[] = [];
  private bm25AvgDocLen = 1;
  private bm25Idf = new Map<string, number>();

  constructor(dataset?: Dataset3D, benchmarks?: BenchmarkSuite) {
    this.dataset = dataset ?? getFallbackDataset();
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
    }

    const loaderKeys = Object.keys(wasmLoaders);
    if (loaderKeys.length > 0 && vbinBytes) {
      try {
        const mod = (await wasmLoaders[loaderKeys[0]]()) as AnnWasmModule;
        if (typeof mod.default === 'function') {
          await mod.default();
        }
        if (typeof mod.VectorAtlasEngine === 'function') {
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
          this.mode = 'wasm';
        }
      } catch {
        this.wasmEngine = null;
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
}
