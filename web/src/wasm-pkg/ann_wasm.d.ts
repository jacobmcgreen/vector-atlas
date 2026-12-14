/* tslint:disable */
/* eslint-disable */

/**
 * Browser-side WASM engine wrapping Brute-Force, HNSW, Vamana, IVF-PQ, SQ8,
 * Binary 1-bit quantization, and `VocabSq8` free-text / vector-arithmetic search.
 */
export class VectorAtlasEngine {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Approximate heap memory in bytes used by the BM25 inverted index (`0` if not loaded).
     */
    bm25_memory_bytes(): number;
    /**
     * Number of vectors loaded in the dataset.
     */
    count(): number;
    /**
     * Vector dimensionality.
     */
    dim(): number;
    /**
     * Returns exact brute-force top-k results for a raw query vector.
     */
    exact_top_k(query: Float32Array | number[], k: number): any;
    /**
     * Returns exact brute-force top-k results for a dataset vector ID.
     */
    exact_top_k_id(query_id: number, k: number): any;
    /**
     * Returns per-term BM25 score contributions for `doc_id` given `query_text`.
     */
    explain_bm25(query_text: string, doc_id: number): any;
    /**
     * Serializes the currently loaded vector dataset to `.vbin` binary bytes.
     */
    export_vbin(): Uint8Array;
    /**
     * Finds the `k` nearest vectors to dataset item `doc_id` (excluding `doc_id` itself)
     * using `algorithm` and `param`, returning `{ source_id, trace, exact_recall_at_10, hits }`.
     */
    find_similar(doc_id: number, algorithm: string, k: number, param: number): any;
    /**
     * Constructs a full live engine from custom JSON documents (`[{ title, abstract_text }]`),
     * a `VQB1` vocabulary binary, and a metric (`"l2"`, `"cosine"`, `"dot"`).
     */
    static from_documents(docs_json: string, vocab_bytes: Uint8Array | number[], metric: string): VectorAtlasEngine;
    /**
     * Returns serializable graph topology for `"hnsw"`, `"vamana"`, or `"brute_force"`.
     */
    get_topology(algorithm: string): any;
    /**
     * Returns the raw vector coordinates for `id`.
     */
    get_vector(id: number): Float32Array;
    /**
     * Returns `true` if document texts & BM25 index are loaded.
     */
    has_documents(): boolean;
    /**
     * Returns `true` if a `VocabSq8` table is currently loaded.
     */
    has_vocab(): boolean;
    /**
     * Returns index statistics for all 6 loaded indices.
     */
    index_stats(): any;
    /**
     * Returns all dataset labels as a JS array of strings.
     */
    labels(): any;
    /**
     * Loads JSON-encoded document texts (`[{ title, abstract_text }]`) and builds the BM25 index.
     */
    load_documents(docs_json: string): number;
    /**
     * Loads a `VQB1` Int8 vocabulary binary and optional JSON-encoded `PcaProjection`.
     */
    load_vocab(vocab_bytes: Uint8Array | number[], pca_json?: string | null): void;
    /**
     * Active metric name (`"L2"`, `"Cosine"`, `"Dot"`).
     */
    metric_name(): string;
    /**
     * Constructs an engine from raw `.vbin` dataset bytes and a metric (`"l2"`, `"cosine"`, `"dot"`).
     */
    constructor(vbin_bytes: Uint8Array | number[], metric: string);
    /**
     * Runs HNSW, Vamana, IVF-PQ, SQ8, and Binary 1-bit simultaneously on a semantic query expression.
     */
    race_expression(expr: string, k: number, ef_hnsw: number, l_vamana: number, nprobe_ivfpq: number, rescore_sq8?: number | null, rescore_bq?: number | null): any;
    /**
     * Runs HNSW, Vamana, IVF-PQ, SQ8, and Binary 1-bit simultaneously on dataset `query_id`.
     */
    race_id(query_id: number, k: number, ef_hnsw: number, l_vamana: number, nprobe_ivfpq: number, rescore_sq8?: number | null, rescore_bq?: number | null): any;
    /**
     * Computes exact Recall@k for `predicted_ids` against brute-force ground truth on `query_id`.
     */
    recall_at_k_for_id(query_id: number, predicted_ids: Uint32Array | number[], k: number): number;
    /**
     * Runs `num_queries` deterministic stride-sampled queries from the loaded dataset through
     * `algorithm` with `param`, returning `{ algorithm, param_label, recall_at_10, avg_distance_evals, memory_bytes, queries_run }`.
     */
    run_single_algo_bench(algorithm: string, param: number, num_queries: number): any;
    /**
     * Parses a free-text phrase or vector-arithmetic expression (`"king - man + woman"`)
     * using the loaded `VocabSq8` table, executes `algorithm`, and returns
     * `{ query_coord3d, matched_tokens, unknown_tokens, expression, trace, exact_recall_at_10 }`.
     */
    search_expression(expr: string, algorithm: string, k: number, param: number): any;
    /**
     * Searches using `algorithm`
     * (`"brute_force" | "hnsw" | "vamana" | "ivf_pq" | "sq8" | "binary_quant"`).
     */
    search(algorithm: string, query: Float32Array | number[], k: number, param: number): any;
    /**
     * Inline ACORN-style predicate-aware HNSW search on `query_id` with `allowed` byte mask.
     */
    search_filtered_inline(query_id: number, k: number, ef: number, allowed: Uint8Array | number[]): any;
    /**
     * Inline ACORN-style predicate-aware HNSW search for an arbitrary query vector.
     */
    search_filtered_inline_vec(query: Float32Array | number[], k: number, ef: number, allowed: Uint8Array | number[]): any;
    /**
     * Naive post-filtered HNSW search on `query_id` with `allowed` byte mask (`0` = disallowed).
     */
    search_filtered_post(query_id: number, k: number, ef: number, allowed: Uint8Array | number[]): any;
    /**
     * Naive post-filtered HNSW search for an arbitrary query vector.
     */
    search_filtered_post_vec(query: Float32Array | number[], k: number, ef: number, allowed: Uint8Array | number[]): any;
    /**
     * Hybrid search combining `VocabSq8` dense vector ANN retrieval, `Bm25Index` lexical search,
     * Reciprocal Rank Fusion (`rrf_fuse`), optional predicate filtering (`allowed`, `filter_strategy`),
     * and grounded abstract snippet highlighting.
     */
    search_hybrid(query_text: string, algorithm: string, k: number, param: number, retrieval_mode: string, allowed?: Uint8Array | number[] | null, filter_strategy?: string | null): any;
    /**
     * Searches with full step-by-step trace using a dataset vector ID as the query.
     */
    search_id_with_trace(algorithm: string, query_id: number, k: number, param: number): any;
    /**
     * Searches with full step-by-step trace using a raw query vector.
     */
    search_with_trace(algorithm: string, query: Float32Array | number[], k: number, param: number): any;
    /**
     * Sets the `PcaProjection` JSON basis used to project semantic query embeddings into 3D.
     */
    set_pca(pca_json: string): void;
    /**
     * Number of words in the loaded vocabulary (`0` if not loaded).
     */
    vocab_count(): number;
    /**
     * Returns 3D projected coarse Voronoi centroids from the loaded IVF-PQ index.
     */
    voronoi_centroids(): any;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_vectoratlasengine_free: (a: number, b: number) => void;
    readonly vectoratlasengine_bm25_memory_bytes: (a: number) => number;
    readonly vectoratlasengine_count: (a: number) => number;
    readonly vectoratlasengine_dim: (a: number) => number;
    readonly vectoratlasengine_exact_top_k: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly vectoratlasengine_exact_top_k_id: (a: number, b: number, c: number) => [number, number, number];
    readonly vectoratlasengine_explain_bm25: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly vectoratlasengine_export_vbin: (a: number) => [number, number];
    readonly vectoratlasengine_find_similar: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly vectoratlasengine_from_documents: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly vectoratlasengine_get_topology: (a: number, b: number, c: number) => [number, number, number];
    readonly vectoratlasengine_get_vector: (a: number, b: number) => [number, number, number, number];
    readonly vectoratlasengine_has_documents: (a: number) => number;
    readonly vectoratlasengine_has_vocab: (a: number) => number;
    readonly vectoratlasengine_index_stats: (a: number) => [number, number, number];
    readonly vectoratlasengine_labels: (a: number) => [number, number, number];
    readonly vectoratlasengine_load_documents: (a: number, b: number, c: number) => [number, number, number];
    readonly vectoratlasengine_load_vocab: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly vectoratlasengine_metric_name: (a: number) => [number, number];
    readonly vectoratlasengine_new: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly vectoratlasengine_race_expression: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number, number];
    readonly vectoratlasengine_race_id: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly vectoratlasengine_recall_at_k_for_id: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly vectoratlasengine_run_single_algo_bench: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly vectoratlasengine_search: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly vectoratlasengine_search_expression: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly vectoratlasengine_search_filtered_inline: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly vectoratlasengine_search_filtered_inline_vec: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly vectoratlasengine_search_filtered_post: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly vectoratlasengine_search_filtered_post_vec: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly vectoratlasengine_search_hybrid: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number) => [number, number, number];
    readonly vectoratlasengine_search_id_with_trace: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly vectoratlasengine_search_with_trace: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly vectoratlasengine_set_pca: (a: number, b: number, c: number) => [number, number];
    readonly vectoratlasengine_vocab_count: (a: number) => number;
    readonly vectoratlasengine_voronoi_centroids: (a: number) => [number, number, number];
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
