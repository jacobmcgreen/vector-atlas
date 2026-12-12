/* tslint:disable */
/* eslint-disable */

/**
 * Browser-side WASM engine wrapping Brute-Force, HNSW, IVF-PQ, and Vamana indices.
 */
export class VectorAtlasEngine {
    free(): void;
    [Symbol.dispose](): void;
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
     * Returns serializable graph topology for `"hnsw"`, `"vamana"`, or `"brute_force"`.
     */
    get_topology(algorithm: string): any;
    /**
     * Returns the raw vector coordinates for `id`.
     */
    get_vector(id: number): Float32Array;
    /**
     * Returns index statistics for all 4 loaded indices.
     */
    index_stats(): any;
    /**
     * Returns all dataset labels as a JS array of strings.
     */
    labels(): any;
    /**
     * Active metric name (`"L2"`, `"Cosine"`, `"Dot"`).
     */
    metric_name(): string;
    /**
     * Constructs an engine from raw `.vbin` dataset bytes and a metric (`"l2"`, `"cosine"`, `"dot"`).
     */
    constructor(vbin_bytes: Uint8Array | number[], metric: string);
    /**
     * Computes exact Recall@k for `predicted_ids` against brute-force ground truth on `query_id`.
     */
    recall_at_k_for_id(query_id: number, predicted_ids: Uint32Array | number[], k: number): number;
    /**
     * Searches using `algorithm` (`"brute_force" | "hnsw" | "ivf_pq" | "vamana"`).
     */
    search(algorithm: string, query: Float32Array | number[], k: number, param: number): any;
    /**
     * Searches with full step-by-step trace using a dataset vector ID as the query.
     */
    search_id_with_trace(algorithm: string, query_id: number, k: number, param: number): any;
    /**
     * Searches with full step-by-step trace using a raw query vector.
     */
    search_with_trace(algorithm: string, query: Float32Array | number[], k: number, param: number): any;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_vectoratlasengine_free: (a: number, b: number) => void;
    readonly vectoratlasengine_count: (a: number) => number;
    readonly vectoratlasengine_dim: (a: number) => number;
    readonly vectoratlasengine_exact_top_k: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly vectoratlasengine_exact_top_k_id: (a: number, b: number, c: number) => [number, number, number];
    readonly vectoratlasengine_get_topology: (a: number, b: number, c: number) => [number, number, number];
    readonly vectoratlasengine_get_vector: (a: number, b: number) => [number, number, number, number];
    readonly vectoratlasengine_index_stats: (a: number) => [number, number, number];
    readonly vectoratlasengine_labels: (a: number) => [number, number, number];
    readonly vectoratlasengine_metric_name: (a: number) => [number, number];
    readonly vectoratlasengine_new: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly vectoratlasengine_recall_at_k_for_id: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly vectoratlasengine_search: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly vectoratlasengine_search_id_with_trace: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly vectoratlasengine_search_with_trace: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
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
