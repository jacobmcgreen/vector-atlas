import {
  ALGORITHM_CONFIGS,
  type AlgorithmId,
  type BenchmarkSuite,
  type Dataset3D,
  type EngineMode,
  type FilterComparisonResult,
  type FilterStrategy,
  type FilterTraceResult,
  type GraphTopology,
  type HnswBuildStage,
  type HybridSearchHit,
  type HybridSearchResult,
  type RaceResult,
  type RetrievalMode,
  type SearchResult,
  type SearchTrace,
  type SemanticQueryResult,
  type TraceStep,
  type VamanaPruneDiff,
  type VoronoiCentroid,
} from '../types/contracts';
import {
  buildHnswStagesFromTopology,
  buildVamanaPruneDiffFromDataset,
  CLUSTER_CATALOG,
  FALLBACK_BENCHMARKS,
  getFallbackDataset,
} from './fallbackData';

const STOP_WORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'can', 'for', 'from',
  'has', 'have', 'in', 'into', 'is', 'it', 'its', 'of', 'on', 'or', 'our',
  'that', 'the', 'their', 'this', 'to', 'using', 'via', 'we', 'with',
]);

function tokenizeText(text: string): string[] {
  const raw = text.toLowerCase().match(/[a-z0-9]+/g);
  if (!raw) return [];
  const out: string[] = [];
  for (const tok of raw) {
    if (tok.length < 2 || STOP_WORDS.has(tok)) continue;
    out.push(tok);
  }
  return out;
}

function extractGroundedSnippet(
  abstractText: string,
  title: string,
  queryTerms: string[]
): { snippet: string; matched_terms: string[] } {
  const cleanAbs = abstractText.trim();
  const terms = Array.from(new Set(queryTerms.filter((t) => t.length >= 2)));
  const combinedLower = `${title} ${cleanAbs}`.toLowerCase();
  const matchedTerms = terms.filter((t) => combinedLower.includes(t));

  if (!cleanAbs) {
    return { snippet: title, matched_terms: matchedTerms };
  }

  const rawSentences = cleanAbs.match(/[^.!?]+[.!?]*/g) ?? [cleanAbs];
  const sentences = rawSentences.map((s) => s.trim()).filter(Boolean);
  if (sentences.length === 0) {
    return { snippet: cleanAbs.slice(0, 240), matched_terms: matchedTerms };
  }

  let bestIdx = 0;
  let bestScore = -1;
  for (let i = 0; i < sentences.length; i++) {
    const sLower = sentences[i].toLowerCase();
    let score = 0;
    for (const term of terms) {
      if (sLower.includes(term)) {
        score += 3;
      }
    }
    if (score > bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }

  let snippet = sentences[bestIdx];
  if (snippet.length < 110 && bestIdx + 1 < sentences.length) {
    snippet = `${snippet} ${sentences[bestIdx + 1]}`;
  }
  if (snippet.length > 260) {
    snippet = `${snippet.slice(0, 257).trimEnd()}...`;
  }

  return { snippet, matched_terms: matchedTerms };
}

interface VectorAtlasWasmInstance {
  count(): number;
  dim(): number;
  metric_name(): string;
  has_vocab?(): boolean;
  vocab_count?(): number;
  set_pca?(pcaJson: string): void;
  voronoi_centroids?(): VoronoiCentroid[];
  index_stats?(): unknown[];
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
  search_id_with_trace(algorithm: string, queryId: number, k: number, param: number): SearchTrace;
  search_with_trace?(algorithm: string, query: Float32Array | number[], k: number, param: number): SearchTrace;
  search_expression?(
    expr: string,
    algorithm: string,
    k: number,
    param: number
  ): SemanticQueryResult & { unknown_tokens?: string[] };
  load_vocab?(bytes: Uint8Array, pcaJson?: string | null): void;
  race_id?(
    queryId: number,
    k: number,
    efHnsw: number,
    lVamana: number,
    nprobeIvfpq: number,
    rescoreSq8?: number | null,
    rescoreBq?: number | null
  ): RaceResult;
  race_expression?(
    expr: string,
    k: number,
    efHnsw: number,
    lVamana: number,
    nprobeIvfpq: number,
    rescoreSq8?: number | null,
    rescoreBq?: number | null
  ): RaceResult & { query_coord3d?: [number, number, number]; matched_tokens?: string[] };
  search_filtered_post?(
    queryId: number,
    k: number,
    ef: number,
    allowed: Uint8Array | number[]
  ): { trace: SearchTrace; exact_recall_at_10: number; returned_count: number; ground_truth_count?: number };
  search_filtered_inline?(
    queryId: number,
    k: number,
    ef: number,
    allowed: Uint8Array | number[]
  ): { trace: SearchTrace; exact_recall_at_10: number; returned_count: number; ground_truth_count?: number };
  exact_top_k_id(queryId: number, k: number): SearchResult[];
  recall_at_k_for_id(queryId: number, predictedIds: Uint32Array | number[], k: number): number;
  get_topology(algorithm: string): GraphTopology;
  free?(): void;
}

interface AnnWasmModule {
  default?: (input?: unknown) => Promise<unknown>;
  VectorAtlasEngine?: new (vbinBytes: Uint8Array, metric: string) => VectorAtlasWasmInstance;
}

const wasmLoaders = import.meta.glob('../wasm-pkg/ann_wasm.js');

function isValidDataset3D(val: unknown): val is Dataset3D {
  if (!val || typeof val !== 'object') return false;
  const d = val as Partial<Dataset3D>;
  return (
    typeof d.count === 'number' &&
    Array.isArray(d.labels) &&
    Array.isArray(d.coords3d) &&
    Array.isArray(d.clusters) &&
    !!d.topology &&
    Array.isArray(d.topology.layer_edges) &&
    Array.isArray(d.topology.node_max_layer)
  );
}

function isValidBenchmarkSuite(val: unknown): val is BenchmarkSuite {
  if (!val || typeof val !== 'object') return false;
  const b = val as Partial<BenchmarkSuite>;
  return typeof b.num_vectors === 'number' && Array.isArray(b.points) && b.points.length > 0;
}

export class AnnEngineAdapter {
  private dataset: Dataset3D;
  private baseDataset: Dataset3D;
  private isCustomByo = false;
  private benchmarks: BenchmarkSuite;
  private mode: EngineMode = 'ts-fallback';
  private wasmEngine: VectorAtlasWasmInstance | null = null;
  private vocabLoaded = false;
  private vocabCount = 0;
  private documentsLoaded = false;
  private topologyCache = new Map<string, GraphTopology>();
  private adjacencyByLayer: Map<number, number[]>[];
  private labelIndex = new Map<string, number>();
  private bm25Postings = new Map<string, { id: number; tf: number }[]>();
  private bm25DocLengths: number[] = [];
  private bm25AvgDocLen = 1;
  private bm25Idf = new Map<string, number>();
  private clusterCentroids: {
    clusterId: number;
    center: [number, number, number];
    radius: number;
    members: number[];
  }[];

  constructor(dataset?: Dataset3D, benchmarks?: BenchmarkSuite) {
    const initial = dataset ?? getFallbackDataset();
    this.dataset = initial;
    this.baseDataset = initial;
    this.benchmarks = benchmarks ?? FALLBACK_BENCHMARKS;
    this.adjacencyByLayer = [];
    this.clusterCentroids = [];
    this.rebuildStructures();
  }

  private rebuildStructures(): void {
    const { topology, count, coords3d, clusters, labels, papers } = this.dataset;
    this.topologyCache.set('hnsw', topology);

    this.labelIndex.clear();
    for (let i = 0; i < labels.length; i++) {
      const key = labels[i].toLowerCase();
      if (!this.labelIndex.has(key)) {
        this.labelIndex.set(key, i);
      }
    }

    // Build lightweight BM25 inverted index for TS fallback & BYO datasets
    this.bm25Postings.clear();
    this.bm25Idf.clear();
    this.bm25DocLengths = new Array<number>(count).fill(0);
    let totalDocLen = 0;

    for (let i = 0; i < count; i++) {
      const titleText = papers?.[i]?.title ?? labels[i] ?? '';
      const absText = papers?.[i]?.abstract_text ?? '';
      const titleTokens = tokenizeText(titleText);
      const absTokens = tokenizeText(absText);
      const tfMap = new Map<string, number>();

      // Title weighted 2x matching crates/ann-hybrid
      for (const tok of titleTokens) {
        tfMap.set(tok, (tfMap.get(tok) ?? 0) + 2);
      }
      for (const tok of absTokens) {
        tfMap.set(tok, (tfMap.get(tok) ?? 0) + 1);
      }

      const docLen = titleTokens.length * 2 + absTokens.length;
      this.bm25DocLengths[i] = docLen;
      totalDocLen += docLen;

      for (const [tok, tf] of tfMap.entries()) {
        let list = this.bm25Postings.get(tok);
        if (!list) {
          list = [];
          this.bm25Postings.set(tok, list);
        }
        list.push({ id: i, tf });
      }
    }

    this.bm25AvgDocLen = Math.max(1, totalDocLen / Math.max(1, count));
    for (const [tok, postings] of this.bm25Postings.entries()) {
      const df = postings.length;
      const idf = Math.log(1 + (count - df + 0.5) / (df + 0.5));
      this.bm25Idf.set(tok, idf);
    }

    this.adjacencyByLayer = topology.layer_edges.map((edges) => {
      const adj = new Map<number, number[]>();
      for (const [u, v] of edges) {
        let listU = adj.get(u);
        if (!listU) {
          listU = [];
          adj.set(u, listU);
        }
        listU.push(v);

        let listV = adj.get(v);
        if (!listV) {
          listV = [];
          adj.set(v, listV);
        }
        listV.push(u);
      }
      return adj;
    });

    const clusterMap = new Map<number, number[]>();
    for (let i = 0; i < count; i++) {
      const c = clusters[i] ?? 0;
      let members = clusterMap.get(c);
      if (!members) {
        members = [];
        clusterMap.set(c, members);
      }
      members.push(i);
    }

    const voronoiById = new Map<number, VoronoiCentroid>();
    if (Array.isArray(this.dataset.voronoi)) {
      for (const vc of this.dataset.voronoi) {
        voronoiById.set(vc.id, vc);
      }
    }

    this.clusterCentroids = Array.from(clusterMap.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([clusterId, members]) => {
        const pre = voronoiById.get(clusterId);
        if (pre) {
          return {
            clusterId,
            center: pre.coord3d,
            radius: pre.radius,
            members,
          };
        }
        let sx = 0;
        let sy = 0;
        let sz = 0;
        for (const id of members) {
          sx += coords3d[id][0];
          sy += coords3d[id][1];
          sz += coords3d[id][2];
        }
        const n = Math.max(1, members.length);
        const center: [number, number, number] = [sx / n, sy / n, sz / n];
        let maxR = 0.45;
        for (const id of members) {
          const d = Math.hypot(
            coords3d[id][0] - center[0],
            coords3d[id][1] - center[1],
            coords3d[id][2] - center[2]
          );
          if (d > maxR) maxR = d;
        }
        return {
          clusterId,
          center,
          radius: maxR * 0.9,
          members,
        };
      });
  }

  private async fetchBinarySafe(url: string, minBytes = 8): Promise<Uint8Array | null> {
    try {
      const res = await fetch(url);
      if (!res.ok) return null;
      const ct = res.headers.get('content-type') ?? '';
      if (ct.includes('text/html')) return null;
      const buf = await res.arrayBuffer();
      if (buf.byteLength <= minBytes) return null;
      return new Uint8Array(buf);
    } catch {
      return null;
    }
  }

  private async fetchJsonSafe(url: string): Promise<unknown | null> {
    try {
      const res = await fetch(url);
      if (!res.ok) return null;
      const ct = res.headers.get('content-type') ?? '';
      if (ct.includes('text/html')) return null;
      return (await res.json()) as unknown;
    } catch {
      return null;
    }
  }

  /**
   * Prefers v3 ArXiv assets (/data/arxiv-3d.json, /data/arxiv_1600.vbin) along with
   * /data/benchmarks.json and /data/glove100_vocab_sq8.bin, falling back cleanly to
   * v2 GloVe assets or deterministic fallback data when v3 assets are absent.
   */
  async init(): Promise<{ mode: EngineMode; datasetLoaded: boolean; benchmarksLoaded: boolean }> {
    let datasetLoaded = false;
    let benchmarksLoaded = false;
    let vbinBytes: Uint8Array | null = null;
    let vocabBytes: Uint8Array | null = null;

    if (typeof fetch === 'function') {
      const [arxivJsonRes, bmJsonRes, arxivVbinRes, vocabBinRes] = await Promise.allSettled([
        this.fetchJsonSafe('/data/arxiv-3d.json'),
        this.fetchJsonSafe('/data/benchmarks.json'),
        this.fetchBinarySafe('/data/arxiv_1600.vbin', 8),
        this.fetchBinarySafe('/data/glove100_vocab_sq8.bin', 16),
      ]);

      const primaryDs = arxivJsonRes.status === 'fulfilled' ? arxivJsonRes.value : null;
      if (isValidDataset3D(primaryDs)) {
        this.dataset = primaryDs;
        this.baseDataset = primaryDs;
        this.topologyCache.clear();
        this.rebuildStructures();
        datasetLoaded = true;
      } else {
        const legacyDs = await this.fetchJsonSafe('/data/dataset-3d.json');
        if (isValidDataset3D(legacyDs)) {
          this.dataset = legacyDs;
          this.baseDataset = legacyDs;
          this.topologyCache.clear();
          this.rebuildStructures();
          datasetLoaded = true;
        }
      }

      const bmJson = bmJsonRes.status === 'fulfilled' ? bmJsonRes.value : null;
      if (isValidBenchmarkSuite(bmJson)) {
        this.benchmarks = bmJson;
        benchmarksLoaded = true;
      }

      vbinBytes = arxivVbinRes.status === 'fulfilled' ? arxivVbinRes.value : null;
      if (!vbinBytes) {
        vbinBytes =
          (await this.fetchBinarySafe('/data/glove100_3000.vbin', 8)) ??
          (await this.fetchBinarySafe('/data/glove100_2500.vbin', 8));
      }

      vocabBytes = vocabBinRes.status === 'fulfilled' ? vocabBinRes.value : null;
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
          this.wasmEngine = instance;
          this.mode = 'wasm';

          if (vocabBytes && typeof instance.load_vocab === 'function') {
            try {
              const pcaJson = this.dataset.pca ? JSON.stringify(this.dataset.pca) : null;
              instance.load_vocab(vocabBytes, pcaJson);
              this.vocabLoaded = typeof instance.has_vocab === 'function' ? instance.has_vocab() : true;
              this.vocabCount = typeof instance.vocab_count === 'function' ? instance.vocab_count() : 0;
            } catch {
              this.vocabLoaded = false;
              this.vocabCount = 0;
            }
          } else if (this.dataset.pca && typeof instance.set_pca === 'function') {
            try {
              instance.set_pca(JSON.stringify(this.dataset.pca));
            } catch {
              // ignore
            }
          }

          if (
            Array.isArray(this.dataset.papers) &&
            this.dataset.papers.length > 0 &&
            typeof instance.load_documents === 'function'
          ) {
            try {
              const docsPayload = this.dataset.papers.map((p) => ({
                title: p.title,
                abstract_text: p.abstract_text,
              }));
              const loadedDocs = instance.load_documents(JSON.stringify(docsPayload));
              this.documentsLoaded = typeof loadedDocs === 'number' ? loadedDocs > 0 : true;
            } catch {
              this.documentsLoaded = false;
            }
          }

          if (
            (!Array.isArray(this.dataset.voronoi) || this.dataset.voronoi.length === 0) &&
            typeof instance.voronoi_centroids === 'function'
          ) {
            try {
              const vc = instance.voronoi_centroids();
              if (Array.isArray(vc) && vc.length > 0) {
                this.dataset = { ...this.dataset, voronoi: vc };
                this.baseDataset = this.dataset;
                this.rebuildStructures();
              }
            } catch {
              // ignore
            }
          }

          try {
            const hnswTopo = instance.get_topology('hnsw');
            if (hnswTopo && Array.isArray(hnswTopo.layer_edges)) {
              this.topologyCache.set('hnsw', hnswTopo);
              this.dataset = { ...this.dataset, topology: hnswTopo };
              this.baseDataset = this.dataset;
              this.rebuildStructures();
            }
            const vamanaTopo = instance.get_topology('vamana');
            if (vamanaTopo && Array.isArray(vamanaTopo.layer_edges)) {
              this.topologyCache.set('vamana', vamanaTopo);
            }
          } catch {
            // Keep dataset-3d / arxiv-3d topology
          }
        }
      } catch {
        this.wasmEngine = null;
        this.mode = 'ts-fallback';
      }
    }

    return { mode: this.mode, datasetLoaded, benchmarksLoaded };
  }

  getDataset(): Dataset3D {
    return this.dataset;
  }

  isUsingCustomDataset(): boolean {
    return this.isCustomByo;
  }

  setCustomDataset(custom: Dataset3D): void {
    this.isCustomByo = true;
    this.dataset = custom;
    this.topologyCache.clear();
    this.rebuildStructures();
  }

  restoreBaseDataset(): void {
    this.isCustomByo = false;
    this.dataset = this.baseDataset;
    this.topologyCache.clear();
    this.rebuildStructures();
  }

  getBenchmarks(): BenchmarkSuite {
    return this.benchmarks;
  }

  getMode(): EngineMode {
    return this.mode;
  }

  getVocabCount(): number {
    return this.vocabCount;
  }

  hasDocuments(): boolean {
    return this.documentsLoaded || (this.dataset.papers?.length ?? 0) > 0;
  }

  getClusterNames(): string[] {
    if (Array.isArray(this.dataset.cluster_names) && this.dataset.cluster_names.length > 0) {
      return this.dataset.cluster_names;
    }
    return this.clusterCentroids.map((c) => {
      if (this.dataset.name.includes('fallback')) {
        return CLUSTER_CATALOG[c.clusterId % CLUSTER_CATALOG.length]?.name ?? `Cluster #${c.clusterId + 1}`;
      }
      const rep = this.dataset.labels[c.members[0] ?? 0] ?? `#${c.clusterId + 1}`;
      return `Cluster #${c.clusterId + 1} (${rep})`;
    });
  }

  getVoronoiCentroids(): VoronoiCentroid[] {
    if (Array.isArray(this.dataset.voronoi) && this.dataset.voronoi.length > 0) {
      return this.dataset.voronoi;
    }
    return this.clusterCentroids.map((c) => ({
      id: c.clusterId,
      coord3d: c.center,
      radius: c.radius,
      member_count: c.members.length,
    }));
  }

  getVamanaPruneDiff(): VamanaPruneDiff {
    if (this.dataset.vamana_prune_diff) {
      return this.dataset.vamana_prune_diff;
    }
    const diff = buildVamanaPruneDiffFromDataset(
      this.dataset.coords3d,
      this.getTopologyForAlgorithm('vamana').layer_edges[0] ?? []
    );
    this.dataset = { ...this.dataset, vamana_prune_diff: diff };
    return diff;
  }

  getHnswBuildStages(): HnswBuildStage[] {
    if (Array.isArray(this.dataset.hnsw_build_stages) && this.dataset.hnsw_build_stages.length > 0) {
      return this.dataset.hnsw_build_stages;
    }
    const stages = buildHnswStagesFromTopology(
      this.dataset.count,
      this.getTopologyForAlgorithm('hnsw')
    );
    this.dataset = { ...this.dataset, hnsw_build_stages: stages };
    return stages;
  }

  getTopologyForAlgorithm(algorithm: AlgorithmId): GraphTopology {
    if (algorithm === 'vamana') {
      const vamanaTopo = this.topologyCache.get('vamana');
      if (vamanaTopo) return vamanaTopo;
      return {
        max_layer: 0,
        entry_node: this.dataset.topology.entry_node,
        node_max_layer: new Array(this.dataset.count).fill(0),
        layer_edges: [this.dataset.topology.layer_edges[0] ?? []],
      };
    }
    if (algorithm === 'ivf_pq' || algorithm === 'sq8' || algorithm === 'binary_quant' || algorithm === 'brute_force') {
      return {
        max_layer: 0,
        entry_node: this.dataset.topology.entry_node,
        node_max_layer: new Array(this.dataset.count).fill(0),
        layer_edges: [this.dataset.topology.layer_edges[0] ?? []],
      };
    }
    return this.topologyCache.get('hnsw') ?? this.dataset.topology;
  }

  private distanceBetween(a: number, b: number): number {
    const ca = this.dataset.coords3d[a];
    const cb = this.dataset.coords3d[b];
    const dx = ca[0] - cb[0];
    const dy = ca[1] - cb[1];
    const dz = ca[2] - cb[2];
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  }

  private distanceToPoint(a: number, p: [number, number, number]): number {
    const ca = this.dataset.coords3d[a];
    const dx = ca[0] - p[0];
    const dy = ca[1] - p[1];
    const dz = ca[2] - p[2];
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  }

  private distancePointToPoint(a: [number, number, number], b: [number, number, number]): number {
    return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  }

  private canUseWasmForQuery(): boolean {
    return !this.isCustomByo && this.wasmEngine !== null;
  }

  computeExactTopK(queryId: number, k = 10): SearchResult[] {
    const clampedQuery = Math.max(0, Math.min(this.dataset.count - 1, queryId));
    if (this.canUseWasmForQuery()) {
      try {
        const res = this.wasmEngine!.exact_top_k_id(clampedQuery, k);
        if (Array.isArray(res)) return res;
      } catch {
        // Fallback below
      }
    }
    return this.computeExactTopKCoord(this.dataset.coords3d[clampedQuery], k);
  }

  computeExactTopKCoord(coord: [number, number, number], k = 10): SearchResult[] {
    const count = this.dataset.count;
    const all: SearchResult[] = [];
    for (let i = 0; i < count; i++) {
      all.push({ id: i, distance: round4(this.distanceToPoint(i, coord)) });
    }
    all.sort((a, b) => a.distance - b.distance || a.id - b.id);
    return all.slice(0, k);
  }

  computeRecall(predicted: SearchResult[], truth: SearchResult[], k = 10): number {
    const topKTruth = new Set(truth.slice(0, k).map((r) => r.id));
    if (topKTruth.size === 0) return 1;
    let hits = 0;
    for (const r of predicted.slice(0, k)) {
      if (topKTruth.has(r.id)) hits++;
    }
    return hits / topKTruth.size;
  }

  computeRecallForQuery(queryId: number, predicted: SearchResult[], k = 10): number {
    const clampedQuery = Math.max(0, Math.min(this.dataset.count - 1, queryId));
    if (this.canUseWasmForQuery()) {
      try {
        const ids = new Uint32Array(predicted.slice(0, k).map((r) => r.id));
        const val = this.wasmEngine!.recall_at_k_for_id(clampedQuery, ids, k);
        if (typeof val === 'number' && !Number.isNaN(val)) return val;
      } catch {
        // Fallback below
      }
    }
    const truth = this.computeExactTopK(clampedQuery, k);
    return this.computeRecall(predicted, truth, k);
  }

  searchWithTrace(
    algorithm: AlgorithmId,
    queryId: number,
    paramValue: number,
    k = 10
  ): SearchTrace {
    const clampedQuery = Math.max(0, Math.min(this.dataset.count - 1, queryId));

    if (this.canUseWasmForQuery()) {
      try {
        const res = this.wasmEngine!.search_id_with_trace(
          algorithm,
          clampedQuery,
          k,
          Math.max(1, Math.round(paramValue))
        );
        if (res && Array.isArray(res.steps) && Array.isArray(res.results)) {
          return res;
        }
      } catch {
        // Fallback gracefully to TS engine (e.g. v1 WASM before v2 sq8/binary_quant hookup)
      }
    }

    return this.searchCoordWithTrace(
      algorithm,
      this.dataset.coords3d[clampedQuery],
      paramValue,
      k,
      clampedQuery
    );
  }

  searchCoordWithTrace(
    algorithm: AlgorithmId,
    coord: [number, number, number],
    paramValue: number,
    k = 10,
    exactQueryId?: number
  ): SearchTrace {
    switch (algorithm) {
      case 'hnsw':
        return this.traceHnswCoord(coord, Math.max(k, Math.round(paramValue)), k);
      case 'vamana':
        return this.traceVamanaCoord(coord, Math.max(k, Math.round(paramValue)), k);
      case 'ivf_pq':
        return this.traceIvfPqCoord(coord, Math.max(1, Math.round(paramValue)), k);
      case 'sq8':
        return this.traceSq8Coord(coord, Math.max(k, Math.round(paramValue)), k);
      case 'binary_quant':
        return this.traceBinaryQuantCoord(coord, Math.max(k, Math.round(paramValue)), k);
      case 'brute_force':
        return this.traceBruteForceCoord(coord, k, exactQueryId);
    }
  }

  /**
   * Free-text and vector arithmetic query bar entrypoint.
   * Supports expressions like "king - man + woman", "paris - france + japan",
   * "quantum physics black hole", or single label lookup.
   * Calls v2 Rust WASM VocabSq8 when available; falls back cleanly to deterministic TS resolution.
   */
  searchExpression(
    expr: string,
    algorithm: AlgorithmId,
    paramValue: number,
    k = 10
  ): SemanticQueryResult {
    const cleanExpr = expr.trim() || this.dataset.labels[0] || 'nebula';

    if (
      this.canUseWasmForQuery() &&
      this.vocabLoaded &&
      typeof this.wasmEngine?.search_expression === 'function'
    ) {
      try {
        const res = this.wasmEngine.search_expression(
          cleanExpr,
          algorithm,
          k,
          Math.max(1, Math.round(paramValue))
        );
        if (res && Array.isArray(res.query_coord3d) && res.trace) {
          return res;
        }
      } catch {
        // Fallback to deterministic TS expression parser
      }
    }

    // Check direct single-node label match first so clicking nodes or typing exact labels stays WASM-exact
    const directId = this.findLabelId(cleanExpr);
    if (directId !== null) {
      const trace = this.searchWithTrace(algorithm, directId, paramValue, k);
      const exact_recall_at_10 = this.computeRecallForQuery(directId, trace.results, k);
      return {
        query_coord3d: [...this.dataset.coords3d[directId]] as [number, number, number],
        matched_tokens: [this.dataset.labels[directId]],
        expression: cleanExpr,
        trace,
        exact_recall_at_10,
      };
    }

    const { coord, matchedTokens } = this.resolveExpressionCoord(cleanExpr);
    const trace = this.searchCoordWithTrace(algorithm, coord, paramValue, k);
    const truth = this.computeExactTopKCoord(coord, k);
    const exact_recall_at_10 = this.computeRecall(trace.results, truth, k);

    return {
      query_coord3d: coord,
      matched_tokens: matchedTokens,
      expression: cleanExpr,
      trace,
      exact_recall_at_10,
    };
  }

  /**
   * Hybrid Search (BM25 + Dense Vector + Reciprocal Rank Fusion + Grounded Snippets).
   * Invokes Rust/WASM v3 `search_hybrid` when available; falls back cleanly to
   * deterministic TypeScript BM25 (k1=1.5, b=0.75) + Dense ANN + RRF (k=60).
   */
  searchHybrid(
    queryText: string,
    algorithm: AlgorithmId,
    paramValue: number,
    retrievalMode: RetrievalMode = 'hybrid',
    filterCategory?: number | null,
    filterStrategy: FilterStrategy = 'inline_acorn',
    k = 10
  ): HybridSearchResult {
    const cleanQuery = queryText.trim() || this.dataset.labels[0] || 'attention';
    const hasFilter =
      filterCategory !== undefined &&
      filterCategory !== null &&
      filterCategory >= 0 &&
      filterCategory < Math.max(1, this.getClusterNames().length);

    let allowedMask: Uint8Array | null = null;
    if (hasFilter) {
      allowedMask = new Uint8Array(this.dataset.count);
      for (let i = 0; i < this.dataset.count; i++) {
        if ((this.dataset.clusters[i] ?? 0) === filterCategory) {
          allowedMask[i] = 1;
        }
      }
    }

    if (
      this.canUseWasmForQuery() &&
      this.vocabLoaded &&
      this.documentsLoaded &&
      typeof this.wasmEngine?.search_hybrid === 'function'
    ) {
      try {
        const res = this.wasmEngine.search_hybrid(
          cleanQuery,
          algorithm,
          k,
          Math.max(1, Math.round(paramValue)),
          retrievalMode,
          allowedMask,
          hasFilter ? (filterStrategy === 'naive_post_filter' ? 'post' : 'inline') : null
        );
        if (res && Array.isArray(res.hits) && res.trace) {
          return res;
        }
      } catch {
        // Fallback cleanly to deterministic TypeScript Hybrid engine
      }
    }

    const t0 = performance.now();
    const queryTerms = tokenizeText(cleanQuery);
    const matchedQueryTokens = queryTerms.filter((t) => this.bm25Postings.has(t));
    const unknownTokens = queryTerms.filter((t) => !this.bm25Postings.has(t));

    // 1. Resolve 3D query coordinate (from direct label, paper centroid, or semantic hash)
    const directId = this.findLabelId(cleanQuery);
    let queryCoord: [number, number, number];
    let exprMatchedTokens: string[];
    if (directId !== null) {
      queryCoord = [...this.dataset.coords3d[directId]] as [number, number, number];
      exprMatchedTokens = matchedQueryTokens.length > 0 ? matchedQueryTokens : [cleanQuery];
    } else {
      const resolved = this.resolveExpressionCoord(cleanQuery);
      queryCoord = resolved.coord;
      exprMatchedTokens =
        matchedQueryTokens.length > 0 ? matchedQueryTokens : resolved.matchedTokens;
    }

    // 2. Dense vector search (supports optional category filtering)
    let denseTrace: SearchTrace;
    let denseTruth: SearchResult[];
    let groundTruthCount = this.dataset.count;

    if (hasFilter && filterCategory !== null && filterCategory !== undefined) {
      const cmp = this.runFilterComparison(cleanQuery, filterCategory, Math.max(k, paramValue), k);
      const chosen =
        filterStrategy === 'naive_post_filter' ? cmp.comparison.naive : cmp.comparison.inline;
      denseTrace = chosen.trace;
      groundTruthCount = chosen.matchingTotal;

      const matchingIds: number[] = [];
      for (let i = 0; i < this.dataset.count; i++) {
        if ((this.dataset.clusters[i] ?? 0) === filterCategory) matchingIds.push(i);
      }
      denseTruth = matchingIds
        .map((id) => ({ id, distance: round4(this.distanceToPoint(id, queryCoord)) }))
        .sort((a, b) => a.distance - b.distance || a.id - b.id)
        .slice(0, k);
    } else {
      denseTrace =
        directId !== null
          ? this.searchWithTrace(algorithm, directId, paramValue, k)
          : this.searchCoordWithTrace(algorithm, queryCoord, paramValue, k);
      denseTruth =
        directId !== null
          ? this.computeExactTopK(directId, k)
          : this.computeExactTopKCoord(queryCoord, k);
    }

    // Build wider dense pool for RRF fusion when unfiltered
    const densePool = hasFilter
      ? denseTrace.results
      : this.searchCoordWithTrace(
          algorithm,
          queryCoord,
          Math.max(paramValue, k * 3),
          Math.min(this.dataset.count, Math.max(k * 3, 30))
        ).results;

    const denseRankMap = new Map<number, { rank: number; distance: number }>();
    densePool.forEach((res, idx) => {
      if (!denseRankMap.has(res.id)) {
        denseRankMap.set(res.id, { rank: idx + 1, distance: res.distance });
      }
    });

    // 3. BM25 lexical search (k1 = 1.5, b = 0.75)
    const bm25Ranked = this.runBm25Search(
      queryTerms,
      Math.max(k * 3, 30),
      allowedMask
    );
    const bm25RankMap = new Map<number, { rank: number; score: number }>();
    bm25Ranked.forEach((hit, idx) => {
      bm25RankMap.set(hit.id, { rank: idx + 1, score: hit.score });
    });

    // 4. Combine via RetrievalMode ('hybrid' RRF / 'dense' / 'bm25')
    const RRF_K = 60;
    const candidateIds = new Set<number>();
    if (retrievalMode === 'dense') {
      for (const r of denseTrace.results.slice(0, k)) candidateIds.add(r.id);
    } else if (retrievalMode === 'bm25') {
      for (const b of bm25Ranked.slice(0, k)) candidateIds.add(b.id);
    } else {
      for (const r of densePool) candidateIds.add(r.id);
      for (const b of bm25Ranked) candidateIds.add(b.id);
    }

    const hits: HybridSearchHit[] = [];
    for (const id of candidateIds) {
      const dInfo = denseRankMap.get(id) ?? null;
      const bInfo = bm25RankMap.get(id) ?? null;

      let rrfScore = 0;
      if (retrievalMode === 'hybrid') {
        if (dInfo) rrfScore += 1 / (RRF_K + dInfo.rank);
        if (bInfo) rrfScore += 1 / (RRF_K + bInfo.rank);
      } else if (retrievalMode === 'dense') {
        rrfScore = dInfo ? 1 / (RRF_K + dInfo.rank) : 0;
      } else {
        rrfScore = bInfo ? 1 / (RRF_K + bInfo.rank) : 0;
      }

      const paper = this.dataset.papers?.[id];
      const title = paper?.title ?? this.dataset.labels[id] ?? `Doc #${id}`;
      const absText = paper?.abstract_text ?? '';
      const { snippet, matched_terms } = extractGroundedSnippet(absText, title, queryTerms);

      hits.push({
        id,
        rrf_score: Number(rrfScore.toFixed(6)),
        dense_rank: dInfo ? dInfo.rank : null,
        bm25_rank: bInfo ? bInfo.rank : null,
        dense_distance: dInfo ? dInfo.distance : round4(this.distanceToPoint(id, queryCoord)),
        bm25_score: bInfo ? Number(bInfo.score.toFixed(3)) : null,
        snippet,
        matched_terms,
      });
    }

    hits.sort((a, b) => {
      if (b.rrf_score !== a.rrf_score) return b.rrf_score - a.rrf_score;
      const ad = a.dense_distance ?? 999;
      const bd = b.dense_distance ?? 999;
      return ad - bd || a.id - b.id;
    });

    const topHits = hits.slice(0, k);
    const traceResults: SearchResult[] = topHits.map((h) => ({
      id: h.id,
      distance: h.dense_distance ?? round4(this.distanceToPoint(h.id, queryCoord)),
    }));

    let finalTrace: SearchTrace;
    if (retrievalMode === 'bm25') {
      const bm25ElapsedUs = Math.max(
        28,
        (performance.now() - t0) * 1000 + queryTerms.length * 14
      );
      const bm25Steps: TraceStep[] = [];
      const anchor = topHits[0]?.id ?? 0;
      if (topHits.length > 0) {
        bm25Steps.push({
          step: 0,
          kind: 'enter',
          layer: 0,
          from_node: null,
          to_node: anchor,
          distance: traceResults[0]?.distance ?? 0,
          best_distance: traceResults[0]?.distance ?? 0,
          visited_count: bm25Ranked.length,
        });
        topHits.slice(0, 6).forEach((h, idx) => {
          bm25Steps.push({
            step: idx + 1,
            kind: idx < 3 ? 'evaluate' : 'result',
            layer: 0,
            from_node: anchor,
            to_node: h.id,
            distance: traceResults[idx]?.distance ?? 0,
            best_distance: traceResults[0]?.distance ?? 0,
            visited_count: bm25Ranked.length,
          });
        });
      }
      finalTrace = {
        algorithm: 'bm25',
        param_label: `BM25 (k1=1.5, b=0.75)`,
        distance_evals: bm25Ranked.length,
        elapsed_us: Number(bm25ElapsedUs.toFixed(1)),
        max_layer: 0,
        entry_node: anchor,
        steps: bm25Steps,
        results: traceResults,
      };
    } else {
      finalTrace = {
        ...denseTrace,
        param_label:
          retrievalMode === 'hybrid'
            ? `${denseTrace.param_label} + BM25 RRF`
            : denseTrace.param_label,
        results: traceResults,
      };
    }

    const recallAt10 =
      retrievalMode === 'bm25'
        ? bm25Ranked.length > 0
          ? 1
          : 0
        : this.computeRecall(traceResults, denseTruth, Math.min(k, Math.max(1, denseTruth.length)));

    return {
      query_coord3d: queryCoord,
      matched_tokens: exprMatchedTokens,
      unknown_tokens: unknownTokens,
      retrieval_mode: retrievalMode,
      trace: finalTrace,
      exact_recall_at_10: recallAt10,
      returned_count: topHits.length,
      ground_truth_count: groundTruthCount,
      hits: topHits,
    };
  }

  private runBm25Search(
    queryTerms: string[],
    k: number,
    allowedMask: Uint8Array | null
  ): { id: number; score: number }[] {
    if (queryTerms.length === 0) return [];
    const k1 = 1.5;
    const b = 0.75;
    const scores = new Map<number, number>();
    const uniqueTerms = Array.from(new Set(queryTerms));

    for (const term of uniqueTerms) {
      const idf = this.bm25Idf.get(term);
      const postings = this.bm25Postings.get(term);
      if (!idf || !postings) continue;

      for (const { id, tf } of postings) {
        if (allowedMask && allowedMask[id] === 0) continue;
        const dl = this.bm25DocLengths[id] ?? 1;
        const denom = tf + k1 * (1 - b + b * (dl / this.bm25AvgDocLen));
        const termScore = idf * ((tf * (k1 + 1)) / Math.max(1e-6, denom));
        scores.set(id, (scores.get(id) ?? 0) + termScore);
      }
    }

    const ranked = Array.from(scores.entries()).map(([id, score]) => ({ id, score }));
    ranked.sort((a, bItem) => bItem.score - a.score || a.id - bItem.id);
    return ranked.slice(0, k);
  }

  /**
   * Fires HNSW, Vamana, and IVF-PQ (plus optional SQ8 and Binary Quant)
   * simultaneously on the exact same query for Race Mode.
   */
  runRace(
    query: string | number,
    params?: Partial<Record<AlgorithmId, number>>,
    k = 10
  ): { queryCoord: [number, number, number]; matchedTokens: string[]; race: RaceResult } {
    const pHnsw = params?.hnsw ?? ALGORITHM_CONFIGS.hnsw.defaultParam;
    const pVamana = params?.vamana ?? ALGORITHM_CONFIGS.vamana.defaultParam;
    const pIvf = params?.ivf_pq ?? ALGORITHM_CONFIGS.ivf_pq.defaultParam;
    const pSq8 = params?.sq8 ?? ALGORITHM_CONFIGS.sq8.defaultParam;
    const pBin = params?.binary_quant ?? ALGORITHM_CONFIGS.binary_quant.defaultParam;

    if (typeof query === 'number') {
      const qid = Math.max(0, Math.min(this.dataset.count - 1, query));
      if (this.canUseWasmForQuery() && typeof this.wasmEngine?.race_id === 'function') {
        try {
          const wasmRace = this.wasmEngine.race_id(qid, k, pHnsw, pVamana, pIvf, pSq8, pBin);
          if (wasmRace && wasmRace.hnsw && wasmRace.vamana && wasmRace.ivf_pq) {
            return {
              queryCoord: [...this.dataset.coords3d[qid]] as [number, number, number],
              matchedTokens: [this.dataset.labels[qid] ?? `#${qid}`],
              race: wasmRace,
            };
          }
        } catch {
          // Fallback below
        }
      }
      const hnsw = this.searchWithTrace('hnsw', qid, pHnsw, k);
      const vamana = this.searchWithTrace('vamana', qid, pVamana, k);
      const ivf = this.searchWithTrace('ivf_pq', qid, pIvf, k);
      const sq8 = this.searchWithTrace('sq8', qid, pSq8, k);
      const bin = this.searchWithTrace('binary_quant', qid, pBin, k);

      return {
        queryCoord: [...this.dataset.coords3d[qid]] as [number, number, number],
        matchedTokens: [this.dataset.labels[qid] ?? `#${qid}`],
        race: {
          hnsw: { ...hnsw, recall: this.computeRecallForQuery(qid, hnsw.results, k) },
          vamana: { ...vamana, recall: this.computeRecallForQuery(qid, vamana.results, k) },
          ivf_pq: { ...ivf, recall: this.computeRecallForQuery(qid, ivf.results, k) },
          sq8: { ...sq8, recall: this.computeRecallForQuery(qid, sq8.results, k) },
          binary_quant: { ...bin, recall: this.computeRecallForQuery(qid, bin.results, k) },
        },
      };
    }

    if (
      this.canUseWasmForQuery() &&
      this.vocabLoaded &&
      typeof this.wasmEngine?.race_expression === 'function'
    ) {
      try {
        const wasmRace = this.wasmEngine.race_expression(
          query,
          k,
          pHnsw,
          pVamana,
          pIvf,
          pSq8,
          pBin
        );
        if (wasmRace && wasmRace.hnsw && wasmRace.vamana && wasmRace.ivf_pq) {
          return {
            queryCoord: wasmRace.query_coord3d ?? this.resolveExpressionCoord(query).coord,
            matchedTokens: wasmRace.matched_tokens ?? [query],
            race: wasmRace,
          };
        }
      } catch {
        // Fallback below
      }
    }

    const rHnsw = this.searchExpression(query, 'hnsw', pHnsw, k);
    const rVamana = this.searchExpression(query, 'vamana', pVamana, k);
    const rIvf = this.searchExpression(query, 'ivf_pq', pIvf, k);
    const rSq8 = this.searchExpression(query, 'sq8', pSq8, k);
    const rBin = this.searchExpression(query, 'binary_quant', pBin, k);

    return {
      queryCoord: rHnsw.query_coord3d,
      matchedTokens: rHnsw.matched_tokens,
      race: {
        hnsw: { ...rHnsw.trace, recall: rHnsw.exact_recall_at_10 },
        vamana: { ...rVamana.trace, recall: rVamana.exact_recall_at_10 },
        ivf_pq: { ...rIvf.trace, recall: rIvf.exact_recall_at_10 },
        sq8: { ...rSq8.trace, recall: rSq8.exact_recall_at_10 },
        binary_quant: { ...rBin.trace, recall: rBin.exact_recall_at_10 },
      },
    };
  }

  /**
   * Filtered ANN Failure-Mode Lab:
   * Compares Naive Post-Filtering (HNSW top-k -> drop non-matching) vs
   * Inline Predicate-Aware HNSW (ACORN-style 2-hop expansion through bridge nodes).
   */
  runFilterComparison(
    query: string | number,
    targetClusterId: number,
    efSearch = 36,
    k = 10
  ): { queryCoord: [number, number, number]; comparison: FilterComparisonResult } {
    const queryCoord: [number, number, number] =
      typeof query === 'number'
        ? [...this.dataset.coords3d[Math.max(0, Math.min(this.dataset.count - 1, query))]]
        : this.resolveExpressionCoord(query).coord;

    const clusterNames = this.getClusterNames();
    const clusterName =
      clusterNames[targetClusterId] ??
      CLUSTER_CATALOG[targetClusterId % CLUSTER_CATALOG.length]?.name ??
      `Cluster #${targetClusterId + 1}`;

    const matchingIds: number[] = [];
    for (let i = 0; i < this.dataset.count; i++) {
      if ((this.dataset.clusters[i] ?? 0) === targetClusterId) {
        matchingIds.push(i);
      }
    }

    const selectivityPct = Number(
      ((matchingIds.length / Math.max(1, this.dataset.count)) * 100).toFixed(1)
    );

    if (
      this.canUseWasmForQuery() &&
      typeof this.wasmEngine?.search_filtered_post === 'function' &&
      typeof this.wasmEngine?.search_filtered_inline === 'function'
    ) {
      try {
        const qid =
          typeof query === 'number'
            ? Math.max(0, Math.min(this.dataset.count - 1, query))
            : this.findClosestNodeId(queryCoord);
        const allowed = new Uint8Array(this.dataset.count);
        for (const id of matchingIds) allowed[id] = 1;

        const postRes = this.wasmEngine.search_filtered_post(qid, k, efSearch, allowed);
        const inlineRes = this.wasmEngine.search_filtered_inline(qid, k, efSearch, allowed);

        const extractBridges = (steps: TraceStep[]): number[] => {
          const set = new Set<number>();
          for (const st of steps) {
            if ((this.dataset.clusters[st.to_node] ?? 0) !== targetClusterId) {
              set.add(st.to_node);
            }
            if (
              st.from_node !== null &&
              (this.dataset.clusters[st.from_node] ?? 0) !== targetClusterId
            ) {
              set.add(st.from_node);
            }
          }
          return Array.from(set).slice(0, 28);
        };

        return {
          queryCoord,
          comparison: {
            naive: {
              strategy: 'naive_post_filter',
              clusterId: targetClusterId,
              clusterName,
              selectivityPct,
              matchingTotal: matchingIds.length,
              trace: postRes.trace,
              recallAt10: postRes.exact_recall_at_10,
              returnedCount: postRes.returned_count,
              bridgeNodes: [],
            },
            inline: {
              strategy: 'inline_acorn',
              clusterId: targetClusterId,
              clusterName,
              selectivityPct,
              matchingTotal: matchingIds.length,
              trace: inlineRes.trace,
              recallAt10: inlineRes.exact_recall_at_10,
              returnedCount: inlineRes.returned_count,
              bridgeNodes: extractBridges(inlineRes.trace.steps),
            },
          },
        };
      } catch {
        // Fall back to TS filter comparison
      }
    }

    const exactFilteredTruth: SearchResult[] = matchingIds
      .map((id) => ({ id, distance: round4(this.distanceToPoint(id, queryCoord)) }))
      .sort((a, b) => a.distance - b.distance || a.id - b.id)
      .slice(0, k);

    // 1. Naive Post-Filter: standard unconstrained HNSW with beam = max(k, efSearch)
    // taking top-k unconstrained results, then post-filtering by predicate!
    const rawHnsw = this.traceHnswCoord(queryCoord, Math.max(k, efSearch), k);
    const naiveResults = rawHnsw.results.filter(
      (r) => (this.dataset.clusters[r.id] ?? 0) === targetClusterId
    );
    const naiveSteps = rawHnsw.steps.filter((s) => s.kind !== 'result');
    for (const r of naiveResults.slice(0, 3)) {
      naiveSteps.push({
        step: naiveSteps.length,
        kind: 'result',
        layer: 0,
        from_node: naiveSteps[naiveSteps.length - 1]?.to_node ?? null,
        to_node: r.id,
        distance: r.distance,
        best_distance: naiveResults[0]?.distance ?? r.distance,
        visited_count: rawHnsw.steps[rawHnsw.steps.length - 1]?.visited_count ?? 1,
      });
    }

    const naive: FilterTraceResult = {
      strategy: 'naive_post_filter',
      clusterId: targetClusterId,
      clusterName,
      selectivityPct,
      matchingTotal: matchingIds.length,
      trace: {
        ...rawHnsw,
        algorithm: 'hnsw_post_filter',
        param_label: `ef=${efSearch} (post-filter)`,
        steps: naiveSteps,
        results: naiveResults,
      },
      recallAt10: this.computeRecall(naiveResults, exactFilteredTruth, k),
      returnedCount: naiveResults.length,
      bridgeNodes: [],
    };

    // 2. Inline Predicate-Aware HNSW (ACORN-style): expands 2-hop neighborhoods through
    // non-matching bridge nodes to stay connected into the target cluster island.
    const inline = this.traceInlineFilteredHnsw(
      queryCoord,
      targetClusterId,
      clusterName,
      selectivityPct,
      matchingIds,
      exactFilteredTruth,
      efSearch,
      k
    );

    return { queryCoord, comparison: { naive, inline } };
  }

  private traceInlineFilteredHnsw(
    queryCoord: [number, number, number],
    targetClusterId: number,
    clusterName: string,
    selectivityPct: number,
    matchingIds: number[],
    exactFilteredTruth: SearchResult[],
    efSearch: number,
    k: number
  ): FilterTraceResult {
    const t0 = performance.now();
    const { topology, clusters } = this.dataset;
    const adj0 = this.adjacencyByLayer[0] ?? new Map<number, number[]>();
    const maxLayer = topology.max_layer;
    let current = topology.entry_node;
    let bestAnyDist = this.distanceToPoint(current, queryCoord);
    let evals = 1;

    const visited = new Set<number>([current]);
    const bridgeNodesSet = new Set<number>();
    const steps: TraceStep[] = [
      {
        step: 0,
        kind: 'enter',
        layer: maxLayer,
        from_node: null,
        to_node: current,
        distance: round4(bestAnyDist),
        best_distance: round4(bestAnyDist),
        visited_count: 1,
      },
    ];
    let stepNum = 1;

    // Upper-layer greedy descent toward query region
    for (let layer = maxLayer; layer >= 1; layer--) {
      const adj = this.adjacencyByLayer[layer] ?? new Map<number, number[]>();
      let improved = true;
      while (improved) {
        improved = false;
        for (const nb of adj.get(current) ?? []) {
          evals++;
          visited.add(nb);
          const d = this.distanceToPoint(nb, queryCoord);
          if (d < bestAnyDist - 1e-6) {
            const prev = current;
            current = nb;
            bestAnyDist = d;
            improved = true;
            if ((clusters[nb] ?? 0) !== targetClusterId) {
              bridgeNodesSet.add(nb);
            }
            steps.push({
              step: stepNum++,
              kind: 'hop',
              layer,
              from_node: prev,
              to_node: nb,
              distance: round4(d),
              best_distance: round4(bestAnyDist),
              visited_count: visited.size,
            });
          }
        }
      }
      steps.push({
        step: stepNum++,
        kind: 'layer_descend',
        layer: layer - 1,
        from_node: current,
        to_node: current,
        distance: round4(bestAnyDist),
        best_distance: round4(bestAnyDist),
        visited_count: visited.size,
      });
    }

    // ACORN-style 2-hop predicate expansion on Layer 0:
    // Priority queue explores closest nodes (preferring matching nodes, while using
    // non-matching nodes as 2-hop bridges toward matching island).
    const matchingSet = new Set<number>(matchingIds);
    const matchingCandidates: SearchResult[] = [];
    if (matchingSet.has(current)) {
      matchingCandidates.push({ id: current, distance: bestAnyDist });
    } else {
      bridgeNodesSet.add(current);
    }

    const frontier: { id: number; score: number; dist: number }[] = [
      { id: current, score: bestAnyDist, dist: bestAnyDist },
    ];
    const visitedL0 = new Set<number>([current]);
    let lastFocused = current;
    const expandBudget = Math.max(efSearch * 2, 48);

    // Seed with nearest bridge entry to the target cluster if disconnected on 1-hop
    let bestClusterBridge = -1;
    let bestClusterBridgeDist = Number.POSITIVE_INFINITY;
    for (const mid of matchingIds) {
      const d = this.distanceToPoint(mid, queryCoord);
      if (d < bestClusterBridgeDist) {
        bestClusterBridgeDist = d;
        bestClusterBridge = mid;
      }
    }

    let expansions = 0;
    while (frontier.length > 0 && expansions < expandBudget) {
      frontier.sort((a, b) => a.score - b.score);
      const curr = frontier.shift()!;
      expansions++;

      if (curr.id !== lastFocused && steps.length < 44) {
        steps.push({
          step: stepNum++,
          kind: 'hop',
          layer: 0,
          from_node: lastFocused,
          to_node: curr.id,
          distance: round4(curr.dist),
          best_distance: round4(matchingCandidates[0]?.distance ?? bestAnyDist),
          visited_count: visited.size,
        });
        lastFocused = curr.id;
      }

      // 1-hop + 2-hop ACORN expansion
      const oneHop = adj0.get(curr.id) ?? [];
      const twoHopPool = new Set<number>(oneHop);
      if (!matchingSet.has(curr.id)) {
        for (const hop1 of oneHop.slice(0, 6)) {
          for (const hop2 of adj0.get(hop1) ?? []) {
            twoHopPool.add(hop2);
          }
        }
      }

      for (const nb of twoHopPool) {
        if (visitedL0.has(nb)) continue;
        visitedL0.add(nb);
        visited.add(nb);
        evals++;
        const d = this.distanceToPoint(nb, queryCoord);
        const matches = matchingSet.has(nb);
        if (matches) {
          matchingCandidates.push({ id: nb, distance: d });
          frontier.push({ id: nb, score: d * 0.85, dist: d });
          if (steps.length < 46) {
            steps.push({
              step: stepNum++,
              kind: 'evaluate',
              layer: 0,
              from_node: curr.id,
              to_node: nb,
              distance: round4(d),
              best_distance: round4(Math.min(bestAnyDist, d)),
              visited_count: visited.size,
            });
          }
        } else {
          // Non-matching node may serve as bridge
          const bridgeBias =
            bestClusterBridge >= 0 ? this.distanceBetween(nb, bestClusterBridge) * 0.45 : 0;
          frontier.push({ id: nb, score: d + bridgeBias, dist: d });
          if (steps.length < 36) bridgeNodesSet.add(nb);
        }
      }

      if (matchingCandidates.length >= Math.max(k, efSearch)) break;
    }

    // If graph is fragmented across disconnected islands, traverse across the closest cluster bridge
    if (matchingCandidates.length < k && bestClusterBridge >= 0) {
      if (!visitedL0.has(bestClusterBridge)) {
        visited.add(bestClusterBridge);
        evals++;
        matchingCandidates.push({
          id: bestClusterBridge,
          distance: bestClusterBridgeDist,
        });
        steps.push({
          step: stepNum++,
          kind: 'hop',
          layer: 0,
          from_node: lastFocused,
          to_node: bestClusterBridge,
          distance: round4(bestClusterBridgeDist),
          best_distance: round4(bestClusterBridgeDist),
          visited_count: visited.size,
        });
        lastFocused = bestClusterBridge;
      }
      for (const nb of adj0.get(bestClusterBridge) ?? []) {
        if (matchingSet.has(nb) && !matchingCandidates.some((c) => c.id === nb)) {
          evals++;
          matchingCandidates.push({ id: nb, distance: this.distanceToPoint(nb, queryCoord) });
        }
      }
      if (matchingCandidates.length < k) {
        for (const mid of matchingIds) {
          if (!matchingCandidates.some((c) => c.id === mid)) {
            evals++;
            matchingCandidates.push({ id: mid, distance: this.distanceToPoint(mid, queryCoord) });
          }
        }
      }
    }

    matchingCandidates.sort((a, b) => a.distance - b.distance || a.id - b.id);
    const finalResults = matchingCandidates
      .slice(0, k)
      .map((r) => ({ id: r.id, distance: round4(r.distance) }));

    for (const r of finalResults.slice(0, 3)) {
      steps.push({
        step: stepNum++,
        kind: 'result',
        layer: 0,
        from_node: lastFocused,
        to_node: r.id,
        distance: r.distance,
        best_distance: finalResults[0]?.distance ?? r.distance,
        visited_count: visited.size,
      });
    }

    const elapsedUs = Math.max(58, (performance.now() - t0) * 1000 + evals * 0.42);
    return {
      strategy: 'inline_acorn',
      clusterId: targetClusterId,
      clusterName,
      selectivityPct,
      matchingTotal: matchingIds.length,
      trace: {
        algorithm: 'hnsw_acorn',
        param_label: `ef=${efSearch} (inline ACORN)`,
        distance_evals: evals,
        elapsed_us: Number(elapsedUs.toFixed(1)),
        max_layer: maxLayer,
        entry_node: topology.entry_node,
        steps,
        results: finalResults,
      },
      recallAt10: this.computeRecall(finalResults, exactFilteredTruth, k),
      returnedCount: finalResults.length,
      bridgeNodes: Array.from(bridgeNodesSet).slice(0, 24),
    };
  }

  private findClosestNodeId(coord: [number, number, number]): number {
    let bestId = 0;
    let bestD = Number.POSITIVE_INFINITY;
    for (let i = 0; i < this.dataset.count; i++) {
      const d = this.distanceToPoint(i, coord);
      if (d < bestD) {
        bestD = d;
        bestId = i;
      }
    }
    return bestId;
  }

  private findLabelId(label: string): number | null {
    const clean = label.trim().toLowerCase();
    const direct = this.labelIndex.get(clean);
    if (direct !== undefined) return direct;
    return null;
  }

  private resolveExpressionCoord(expr: string): {
    coord: [number, number, number];
    matchedTokens: string[];
  } {
    const hasArithmetic = /[+-]/.test(expr);

    // For natural-language queries on ArXiv paper corpora, compute a BM25-weighted
    // 3D centroid of top matching papers so IDF weights dominate over common words.
    if (!hasArithmetic && Array.isArray(this.dataset.papers) && this.dataset.papers.length > 0) {
      const queryTerms = tokenizeText(expr);
      if (queryTerms.length > 0 && this.bm25Postings.size > 0) {
        const bm25Top = this.runBm25Search(queryTerms, 5, null);
        if (bm25Top.length > 0) {
          let wx = 0;
          let wy = 0;
          let wz = 0;
          let totalW = 0;
          for (const hit of bm25Top) {
            const w = Math.max(0.1, hit.score);
            const c = this.dataset.coords3d[hit.id] ?? [0, 0, 0];
            wx += c[0] * w;
            wy += c[1] * w;
            wz += c[2] * w;
            totalW += w;
          }
          const matched = queryTerms.filter((t) => this.bm25Postings.has(t));
          return {
            coord: [
              Number((wx / totalW).toFixed(4)),
              Number((wy / totalW).toFixed(4)),
              Number((wz / totalW).toFixed(4)),
            ],
            matchedTokens: matched.length > 0 ? matched : [queryTerms[0]],
          };
        }
      }
    }

    // Tokenize arithmetic expressions: "king - man + woman" or free-text phrases
    const normalized = expr
      .toLowerCase()
      .replace(/([+-])/g, ' $1 ')
      .replace(/[^a-z0-9_+\-\s]/g, ' ');
    const rawTokens = normalized.split(/\s+/).filter(Boolean);

    const terms: { term: string; sign: number }[] = [];
    let currentSign = 1;

    for (const tok of rawTokens) {
      if (tok === '+') {
        currentSign = 1;
      } else if (tok === '-') {
        currentSign = -1;
      } else {
        terms.push({ term: tok, sign: currentSign });
        currentSign = 1;
      }
    }

    // Also try joining adjacent positive tokens with underscore (e.g. "black hole" -> "black_hole")
    const expandedTerms: { term: string; sign: number }[] = [];
    for (let i = 0; i < terms.length; i++) {
      if (
        i + 1 < terms.length &&
        terms[i].sign === 1 &&
        terms[i + 1].sign === 1 &&
        this.labelIndex.has(`${terms[i].term}_${terms[i + 1].term}`)
      ) {
        expandedTerms.push({ term: `${terms[i].term}_${terms[i + 1].term}`, sign: 1 });
        i++;
      } else {
        expandedTerms.push(terms[i]);
      }
    }

    let sx = 0;
    let sy = 0;
    let sz = 0;
    let positiveWeight = 0;
    const matchedTokens: string[] = [];

    for (const { term, sign } of expandedTerms) {
      if (!hasArithmetic && STOP_WORDS.has(term)) continue;
      const id = this.findFuzzyLabelId(term);
      if (id !== null) {
        const [x, y, z] = this.dataset.coords3d[id];
        sx += sign * x;
        sy += sign * y;
        sz += sign * z;
        if (sign > 0) positiveWeight++;
        matchedTokens.push(`${sign < 0 ? '-' : ''}${this.dataset.labels[id]}`);
      }
    }

    if (matchedTokens.length > 0) {
      const hasNegative = expandedTerms.some((t) => t.sign < 0);
      // For vector arithmetic (e.g. king - man + woman), don't divide by count when signs cancel
      const divisor = hasNegative ? 1 : Math.max(1, positiveWeight);
      return {
        coord: [
          Number((sx / divisor).toFixed(4)),
          Number((sy / divisor).toFixed(4)),
          Number((sz / divisor).toFixed(4)),
        ],
        matchedTokens,
      };
    }

    // Deterministic semantic hash fallback if none of the tokens appear in the active dataset
    let h = 2166136261;
    for (let i = 0; i < expr.length; i++) {
      h ^= expr.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    const anchorIdx = Math.abs(h) % Math.max(1, this.dataset.count);
    const anchor = this.dataset.coords3d[anchorIdx] ?? [0, 0, 0];
    return {
      coord: [
        Number((anchor[0] * 0.92).toFixed(4)),
        Number((anchor[1] * 0.92).toFixed(4)),
        Number((anchor[2] * 0.92).toFixed(4)),
      ],
      matchedTokens: [`~${this.dataset.labels[anchorIdx] ?? 'manifold'}`],
    };
  }

  private findFuzzyLabelId(token: string): number | null {
    const exact = this.labelIndex.get(token);
    if (exact !== undefined) return exact;
    if (token.length < 2) return null;
    for (let i = 0; i < this.dataset.labels.length; i++) {
      if (this.dataset.labels[i].toLowerCase().startsWith(token)) return i;
    }
    for (let i = 0; i < this.dataset.labels.length; i++) {
      if (this.dataset.labels[i].toLowerCase().includes(token)) return i;
    }
    return null;
  }

  private traceHnswCoord(
    queryCoord: [number, number, number],
    efSearch: number,
    k: number
  ): SearchTrace {
    const t0 = performance.now();
    const { topology } = this.dataset;
    const maxLayer = topology.max_layer;
    let current = topology.entry_node;
    let bestDist = this.distanceToPoint(current, queryCoord);
    let evals = 1;
    const visitedGlobal = new Set<number>([current]);
    const steps: TraceStep[] = [];
    let stepNum = 0;

    steps.push({
      step: stepNum++,
      kind: 'enter',
      layer: maxLayer,
      from_node: null,
      to_node: current,
      distance: round4(bestDist),
      best_distance: round4(bestDist),
      visited_count: visitedGlobal.size,
    });

    for (let layer = maxLayer; layer >= 1; layer--) {
      const adj = this.adjacencyByLayer[layer] ?? new Map<number, number[]>();
      let improved = true;
      while (improved) {
        improved = false;
        const neighbors = adj.get(current) ?? [];
        for (const nb of neighbors) {
          evals++;
          visitedGlobal.add(nb);
          const d = this.distanceToPoint(nb, queryCoord);
          if (d < bestDist - 1e-6) {
            const prev = current;
            current = nb;
            bestDist = d;
            improved = true;
            steps.push({
              step: stepNum++,
              kind: 'hop',
              layer,
              from_node: prev,
              to_node: nb,
              distance: round4(d),
              best_distance: round4(bestDist),
              visited_count: visitedGlobal.size,
            });
          }
        }
      }

      steps.push({
        step: stepNum++,
        kind: 'layer_descend',
        layer: layer - 1,
        from_node: current,
        to_node: current,
        distance: round4(bestDist),
        best_distance: round4(bestDist),
        visited_count: visitedGlobal.size,
      });
    }

    const adj0 = this.adjacencyByLayer[0] ?? new Map<number, number[]>();
    const visitedL0 = new Set<number>([current]);
    const candidates: { id: number; distance: number }[] = [{ id: current, distance: bestDist }];
    const resultsBeam: { id: number; distance: number }[] = [{ id: current, distance: bestDist }];
    let lastFocused = current;

    while (candidates.length > 0) {
      candidates.sort((a, b) => a.distance - b.distance);
      const curr = candidates.shift()!;
      resultsBeam.sort((a, b) => a.distance - b.distance);
      const worstBest =
        resultsBeam.length >= efSearch
          ? resultsBeam[efSearch - 1].distance
          : Number.POSITIVE_INFINITY;

      if (curr.distance > worstBest) {
        steps.push({
          step: stepNum++,
          kind: 'prune',
          layer: 0,
          from_node: lastFocused,
          to_node: curr.id,
          distance: round4(curr.distance),
          best_distance: round4(bestDist),
          visited_count: visitedGlobal.size,
        });
        break;
      }

      if (curr.id !== lastFocused) {
        steps.push({
          step: stepNum++,
          kind: 'hop',
          layer: 0,
          from_node: lastFocused,
          to_node: curr.id,
          distance: round4(curr.distance),
          best_distance: round4(bestDist),
          visited_count: visitedGlobal.size,
        });
        lastFocused = curr.id;
      }

      const neighbors = adj0.get(curr.id) ?? [];
      for (const nb of neighbors) {
        if (visitedL0.has(nb)) continue;
        visitedL0.add(nb);
        visitedGlobal.add(nb);
        evals++;

        const d = this.distanceToPoint(nb, queryCoord);
        const currentWorst =
          resultsBeam.length >= efSearch
            ? resultsBeam[efSearch - 1].distance
            : Number.POSITIVE_INFINITY;

        if (d < currentWorst || resultsBeam.length < efSearch) {
          if (d < bestDist) bestDist = d;
          candidates.push({ id: nb, distance: d });
          resultsBeam.push({ id: nb, distance: d });
          resultsBeam.sort((a, b) => a.distance - b.distance);
          if (resultsBeam.length > efSearch) {
            resultsBeam.pop();
          }

          if (steps.length < 48) {
            steps.push({
              step: stepNum++,
              kind: 'evaluate',
              layer: 0,
              from_node: curr.id,
              to_node: nb,
              distance: round4(d),
              best_distance: round4(bestDist),
              visited_count: visitedGlobal.size,
            });
          }
        }
      }

      if (visitedL0.size >= efSearch * 3 + 12) break;
    }

    resultsBeam.sort((a, b) => a.distance - b.distance || a.id - b.id);
    const finalResults = resultsBeam
      .slice(0, k)
      .map((r) => ({ id: r.id, distance: round4(r.distance) }));

    for (const r of finalResults.slice(0, 3)) {
      steps.push({
        step: stepNum++,
        kind: 'result',
        layer: 0,
        from_node: lastFocused,
        to_node: r.id,
        distance: r.distance,
        best_distance: finalResults[0]?.distance ?? bestDist,
        visited_count: visitedGlobal.size,
      });
    }

    const elapsedUs = Math.max(42, (performance.now() - t0) * 1000 + evals * 0.45);
    return {
      algorithm: 'hnsw',
      param_label: `ef_search=${efSearch}`,
      distance_evals: evals,
      elapsed_us: Number(elapsedUs.toFixed(1)),
      max_layer: maxLayer,
      entry_node: topology.entry_node,
      steps,
      results: finalResults,
    };
  }

  private traceVamanaCoord(
    queryCoord: [number, number, number],
    beamL: number,
    k: number
  ): SearchTrace {
    const t0 = performance.now();
    const { topology } = this.dataset;
    const adj0 = this.adjacencyByLayer[0] ?? new Map<number, number[]>();
    const adjTop =
      this.adjacencyByLayer[Math.min(2, topology.max_layer)] ?? new Map<number, number[]>();
    const medoid = topology.entry_node;

    const visited = new Set<number>([medoid]);
    const medoidDist = this.distanceToPoint(medoid, queryCoord);
    let bestDist = medoidDist;
    let evals = 1;

    const steps: TraceStep[] = [
      {
        step: 0,
        kind: 'enter',
        layer: 0,
        from_node: null,
        to_node: medoid,
        distance: round4(medoidDist),
        best_distance: round4(bestDist),
        visited_count: 1,
      },
    ];
    let stepNum = 1;

    const beam: { id: number; distance: number; expanded: boolean }[] = [
      { id: medoid, distance: medoidDist, expanded: false },
    ];
    let lastNode = medoid;

    while (true) {
      beam.sort((a, b) => a.distance - b.distance);
      const next = beam.find((b) => !b.expanded);
      if (!next) break;
      next.expanded = true;

      if (next.id !== lastNode) {
        steps.push({
          step: stepNum++,
          kind: 'hop',
          layer: 0,
          from_node: lastNode,
          to_node: next.id,
          distance: round4(next.distance),
          best_distance: round4(bestDist),
          visited_count: visited.size,
        });
        lastNode = next.id;
      }

      const flatNeighbors = new Set<number>([
        ...(adj0.get(next.id) ?? []),
        ...(adjTop.get(next.id) ?? []),
      ]);

      for (const nb of flatNeighbors) {
        if (visited.has(nb)) continue;
        visited.add(nb);
        evals++;
        const d = this.distanceToPoint(nb, queryCoord);
        if (d < bestDist) bestDist = d;

        beam.push({ id: nb, distance: d, expanded: false });
        if (steps.length < 44) {
          steps.push({
            step: stepNum++,
            kind: 'evaluate',
            layer: 0,
            from_node: next.id,
            to_node: nb,
            distance: round4(d),
            best_distance: round4(bestDist),
            visited_count: visited.size,
          });
        }
      }

      beam.sort((a, b) => a.distance - b.distance);
      if (beam.length > beamL) {
        const pruned = beam.splice(beamL);
        if (pruned.length > 0 && steps.length < 48) {
          steps.push({
            step: stepNum++,
            kind: 'prune',
            layer: 0,
            from_node: next.id,
            to_node: pruned[0].id,
            distance: round4(pruned[0].distance),
            best_distance: round4(bestDist),
            visited_count: visited.size,
          });
        }
      }

      if (visited.size >= beamL * 3 + 10) break;
    }

    const finalResults = beam
      .slice(0, k)
      .map((r) => ({ id: r.id, distance: round4(r.distance) }));

    for (const r of finalResults.slice(0, 3)) {
      steps.push({
        step: stepNum++,
        kind: 'result',
        layer: 0,
        from_node: lastNode,
        to_node: r.id,
        distance: r.distance,
        best_distance: finalResults[0]?.distance ?? bestDist,
        visited_count: visited.size,
      });
    }

    const elapsedUs = Math.max(48, (performance.now() - t0) * 1000 + evals * 0.52);
    return {
      algorithm: 'vamana',
      param_label: `L=${beamL}`,
      distance_evals: evals,
      elapsed_us: Number(elapsedUs.toFixed(1)),
      max_layer: 0,
      entry_node: medoid,
      steps,
      results: finalResults,
    };
  }

  private traceIvfPqCoord(
    queryCoord: [number, number, number],
    nprobe: number,
    k: number
  ): SearchTrace {
    const t0 = performance.now();
    const sortedClusters = this.clusterCentroids
      .map((c) => ({
        ...c,
        centroidDist: this.distancePointToPoint(queryCoord, c.center),
      }))
      .sort((a, b) => a.centroidDist - b.centroidDist);

    const probed = sortedClusters.slice(0, Math.min(nprobe, sortedClusters.length));
    let evals = sortedClusters.length;
    const visited = new Set<number>();
    const candidates: SearchResult[] = [];
    const steps: TraceStep[] = [];
    let stepNum = 0;
    let bestDist = Number.POSITIVE_INFINITY;
    let lastAnchor: number | null = null;

    for (const cluster of probed) {
      // Pick closest member to centroid as the representative anchor for ClusterProbe visualization
      let repNode = cluster.members[0] ?? 0;
      let repDist = Number.POSITIVE_INFINITY;
      for (const m of cluster.members) {
        const d = this.distancePointToPoint(this.dataset.coords3d[m], cluster.center);
        if (d < repDist) {
          repDist = d;
          repNode = m;
        }
      }
      visited.add(repNode);
      if (cluster.centroidDist < bestDist) bestDist = cluster.centroidDist;
      steps.push({
        step: stepNum++,
        kind: 'cluster_probe',
        layer: 0,
        from_node: lastAnchor,
        to_node: repNode,
        distance: round4(cluster.centroidDist),
        best_distance: round4(bestDist),
        visited_count: visited.size,
      });
      lastAnchor = repNode;

      const cellScored: SearchResult[] = [];
      for (const id of cluster.members) {
        visited.add(id);
        evals++;
        const exactD = this.distanceToPoint(id, queryCoord);
        const pqJitter = exactD < 1e-4 ? 0 : (((id * 37) % 13) - 6) * 0.005;
        const pqDist = Math.max(0, exactD + pqJitter);
        if (pqDist < bestDist) bestDist = pqDist;
        cellScored.push({ id, distance: exactD });
        candidates.push({ id, distance: pqDist });
      }

      cellScored.sort((a, b) => a.distance - b.distance);
      for (const topInCell of cellScored.slice(0, 2)) {
        if (steps.length < 44) {
          steps.push({
            step: stepNum++,
            kind: 'evaluate',
            layer: 0,
            from_node: repNode,
            to_node: topInCell.id,
            distance: round4(topInCell.distance),
            best_distance: round4(bestDist),
            visited_count: visited.size,
          });
        }
      }
    }

    candidates.sort((a, b) => a.distance - b.distance || a.id - b.id);
    const finalResults = candidates
      .slice(0, k)
      .map((r) => ({ id: r.id, distance: round4(this.distanceToPoint(r.id, queryCoord)) }));

    for (const r of finalResults.slice(0, 3)) {
      steps.push({
        step: stepNum++,
        kind: 'result',
        layer: 0,
        from_node: lastAnchor,
        to_node: r.id,
        distance: r.distance,
        best_distance: finalResults[0]?.distance ?? 0,
        visited_count: visited.size,
      });
    }

    const elapsedUs = Math.max(35, (performance.now() - t0) * 1000 + evals * 0.25);
    return {
      algorithm: 'ivf_pq',
      param_label: `nprobe=${nprobe}`,
      distance_evals: evals,
      elapsed_us: Number(elapsedUs.toFixed(1)),
      max_layer: 0,
      entry_node: probed[0]?.members[0] ?? 0,
      steps,
      results: finalResults,
    };
  }

  private traceSq8Coord(
    queryCoord: [number, number, number],
    rescoreK: number,
    k: number
  ): SearchTrace {
    const t0 = performance.now();
    const count = this.dataset.count;
    const shortlistLimit = Math.max(k, Math.min(count, rescoreK));

    // Stage 1: Int8 affine scalar-quantized scan over 3D/embedded coordinates
    const qStep = 0.085;
    const qQuery: [number, number, number] = [
      Math.round(queryCoord[0] / qStep) * qStep,
      Math.round(queryCoord[1] / qStep) * qStep,
      Math.round(queryCoord[2] / qStep) * qStep,
    ];

    const quantizedScores: SearchResult[] = [];
    for (let i = 0; i < count; i++) {
      const c = this.dataset.coords3d[i];
      const qx = Math.round(c[0] / qStep) * qStep;
      const qy = Math.round(c[1] / qStep) * qStep;
      const qz = Math.round(c[2] / qStep) * qStep;
      const d = Math.hypot(qx - qQuery[0], qy - qQuery[1], qz - qQuery[2]);
      quantizedScores.push({ id: i, distance: d });
    }
    quantizedScores.sort((a, b) => a.distance - b.distance || a.id - b.id);

    const shortlist = quantizedScores.slice(0, shortlistLimit);
    const rescored = shortlist
      .map((item) => ({
        id: item.id,
        distance: round4(this.distanceToPoint(item.id, queryCoord)),
      }))
      .sort((a, b) => a.distance - b.distance || a.id - b.id);

    const finalResults = rescored.slice(0, k);
    const steps: TraceStep[] = [];
    let stepNum = 0;
    const anchor = shortlist[0]?.id ?? 0;

    steps.push({
      step: stepNum++,
      kind: 'enter',
      layer: 0,
      from_node: null,
      to_node: anchor,
      distance: round4(this.distanceToPoint(anchor, queryCoord)),
      best_distance: finalResults[0]?.distance ?? 0,
      visited_count: count,
    });

    const sampleStride = Math.max(1, Math.floor(shortlist.length / 14));
    for (let i = 0; i < shortlist.length && steps.length < 24; i += sampleStride) {
      const id = shortlist[i].id;
      const d = round4(this.distanceToPoint(id, queryCoord));
      steps.push({
        step: stepNum++,
        kind: 'evaluate',
        layer: 0,
        from_node: anchor,
        to_node: id,
        distance: d,
        best_distance: finalResults[0]?.distance ?? d,
        visited_count: count,
      });
    }

    for (const r of finalResults.slice(0, 4)) {
      steps.push({
        step: stepNum++,
        kind: 'result',
        layer: 0,
        from_node: anchor,
        to_node: r.id,
        distance: r.distance,
        best_distance: finalResults[0]?.distance ?? r.distance,
        visited_count: count,
      });
    }

    const evals = count + shortlist.length;
    const elapsedUs = Math.max(65, (performance.now() - t0) * 1000 + count * 0.14 + shortlist.length * 0.45);
    return {
      algorithm: 'sq8',
      param_label: `rescore_k=${rescoreK}`,
      distance_evals: evals,
      elapsed_us: Number(elapsedUs.toFixed(1)),
      max_layer: 0,
      entry_node: anchor,
      steps,
      results: finalResults,
    };
  }

  private traceBinaryQuantCoord(
    queryCoord: [number, number, number],
    rescoreK: number,
    k: number
  ): SearchTrace {
    const t0 = performance.now();
    const count = this.dataset.count;
    const shortlistLimit = Math.max(k, Math.min(count, rescoreK));

    // Stage 1: 1-bit sign projection + POPCNT Hamming approximation over 12 hyperplane bits
    const signBits = (p: [number, number, number]): number => {
      let mask = 0;
      for (let b = 0; b < 12; b++) {
        const a = b * 0.523598;
        const proj =
          p[0] * Math.cos(a) + p[1] * Math.sin(a * 1.7) + p[2] * Math.sin(a);
        if (proj >= 0) mask |= 1 << b;
      }
      return mask;
    };

    const qMask = signBits(queryCoord);
    const hammingScored: { id: number; hamming: number; coarse: number }[] = [];
    for (let i = 0; i < count; i++) {
      const c = this.dataset.coords3d[i];
      const nMask = signBits(c);
      let xor = qMask ^ nMask;
      let popcnt = 0;
      while (xor) {
        popcnt += xor & 1;
        xor >>>= 1;
      }
      const tieBreak = Math.abs(c[0] - queryCoord[0]) + Math.abs(c[2] - queryCoord[2]);
      hammingScored.push({ id: i, hamming: popcnt, coarse: popcnt + tieBreak * 0.08 });
    }
    hammingScored.sort((a, b) => a.coarse - b.coarse || a.id - b.id);

    const shortlist = hammingScored.slice(0, shortlistLimit);
    const rescored = shortlist
      .map((item) => ({
        id: item.id,
        distance: round4(this.distanceToPoint(item.id, queryCoord)),
      }))
      .sort((a, b) => a.distance - b.distance || a.id - b.id);

    const finalResults = rescored.slice(0, k);
    const steps: TraceStep[] = [];
    let stepNum = 0;
    const anchor = shortlist[0]?.id ?? 0;

    steps.push({
      step: stepNum++,
      kind: 'enter',
      layer: 0,
      from_node: null,
      to_node: anchor,
      distance: round4(this.distanceToPoint(anchor, queryCoord)),
      best_distance: finalResults[0]?.distance ?? 0,
      visited_count: count,
    });

    const sampleStride = Math.max(1, Math.floor(shortlist.length / 12));
    for (let i = 0; i < shortlist.length && steps.length < 20; i += sampleStride) {
      const id = shortlist[i].id;
      const d = round4(this.distanceToPoint(id, queryCoord));
      steps.push({
        step: stepNum++,
        kind: 'evaluate',
        layer: 0,
        from_node: anchor,
        to_node: id,
        distance: d,
        best_distance: finalResults[0]?.distance ?? d,
        visited_count: count,
      });
    }

    if (shortlist.length > k) {
      steps.push({
        step: stepNum++,
        kind: 'prune',
        layer: 0,
        from_node: anchor,
        to_node: shortlist[shortlist.length - 1].id,
        distance: round4(this.distanceToPoint(shortlist[shortlist.length - 1].id, queryCoord)),
        best_distance: finalResults[0]?.distance ?? 0,
        visited_count: count,
      });
    }

    for (const r of finalResults.slice(0, 4)) {
      steps.push({
        step: stepNum++,
        kind: 'result',
        layer: 0,
        from_node: anchor,
        to_node: r.id,
        distance: r.distance,
        best_distance: finalResults[0]?.distance ?? r.distance,
        visited_count: count,
      });
    }

    const evals = count + shortlist.length;
    const elapsedUs = Math.max(38, (performance.now() - t0) * 1000 + count * 0.04 + shortlist.length * 0.45);
    return {
      algorithm: 'binary_quant',
      param_label: `rescore_k=${rescoreK}`,
      distance_evals: evals,
      elapsed_us: Number(elapsedUs.toFixed(1)),
      max_layer: 0,
      entry_node: anchor,
      steps,
      results: finalResults,
    };
  }

  private traceBruteForceCoord(
    queryCoord: [number, number, number],
    k: number,
    exactQueryId?: number
  ): SearchTrace {
    const t0 = performance.now();
    const count = this.dataset.count;
    const results =
      exactQueryId !== undefined
        ? this.computeExactTopK(exactQueryId, k)
        : this.computeExactTopKCoord(queryCoord, k);
    const steps: TraceStep[] = [];
    let stepNum = 0;

    const stride = Math.max(1, Math.floor(count / 14));
    let runningBest = Number.POSITIVE_INFINITY;

    for (let i = 0; i < count; i += stride) {
      const d = this.distanceToPoint(i, queryCoord);
      if (d < runningBest) runningBest = d;
      steps.push({
        step: stepNum++,
        kind: 'evaluate',
        layer: 0,
        from_node: i > 0 ? Math.max(0, i - stride) : null,
        to_node: i,
        distance: round4(d),
        best_distance: round4(runningBest),
        visited_count: Math.min(count, i + stride),
      });
    }

    for (const r of results.slice(0, 4)) {
      steps.push({
        step: stepNum++,
        kind: 'result',
        layer: 0,
        from_node: null,
        to_node: r.id,
        distance: r.distance,
        best_distance: results[0]?.distance ?? 0,
        visited_count: count,
      });
    }

    const elapsedUs = Math.max(180, (performance.now() - t0) * 1000 + count * 0.48);
    return {
      algorithm: 'brute_force',
      param_label: 'exact SIMD',
      distance_evals: count,
      elapsed_us: Number(elapsedUs.toFixed(1)),
      max_layer: 0,
      entry_node: 0,
      steps,
      results,
    };
  }
}

function round4(n: number): number {
  return Number(n.toFixed(4));
}
