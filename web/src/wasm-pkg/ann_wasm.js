/* @ts-self-types="./ann_wasm.d.ts" */

/**
 * Browser-side WASM engine wrapping Brute-Force, HNSW, Vamana, IVF-PQ, SQ8,
 * Binary 1-bit quantization, and `VocabSq8` free-text / vector-arithmetic search.
 */
export class VectorAtlasEngine {
    static __wrap(ptr) {
        const obj = Object.create(VectorAtlasEngine.prototype);
        obj.__wbg_ptr = ptr;
        VectorAtlasEngineFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        VectorAtlasEngineFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_vectoratlasengine_free(ptr, 0);
    }
    /**
     * Approximate heap memory in bytes used by the BM25 inverted index (`0` if not loaded).
     * @returns {number}
     */
    bm25_memory_bytes() {
        const ret = wasm.vectoratlasengine_bm25_memory_bytes(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Number of vectors loaded in the dataset.
     * @returns {number}
     */
    count() {
        const ret = wasm.vectoratlasengine_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Vector dimensionality.
     * @returns {number}
     */
    dim() {
        const ret = wasm.vectoratlasengine_dim(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Returns exact brute-force top-k results for a raw query vector.
     * @param {Float32Array | number[]} query
     * @param {number} k
     * @returns {any}
     */
    exact_top_k(query, k) {
        const val2 = +k;
        const ptr0 = passArrayF32ToWasm0(query, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.vectoratlasengine_exact_top_k(this.__wbg_ptr, ptr0, len0, val2);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Returns exact brute-force top-k results for a dataset vector ID.
     * @param {number} query_id
     * @param {number} k
     * @returns {any}
     */
    exact_top_k_id(query_id, k) {
        const ret = wasm.vectoratlasengine_exact_top_k_id(this.__wbg_ptr, query_id, k);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Returns per-term BM25 score contributions for `doc_id` given `query_text`.
     * @param {string} query_text
     * @param {number} doc_id
     * @returns {any}
     */
    explain_bm25(query_text, doc_id) {
        const val2 = +doc_id;
        const ptr0 = passStringToWasm0(query_text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.vectoratlasengine_explain_bm25(this.__wbg_ptr, ptr0, len0, val2);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Serializes the currently loaded vector dataset to `.vbin` binary bytes.
     * @returns {Uint8Array}
     */
    export_vbin() {
        const ret = wasm.vectoratlasengine_export_vbin(this.__wbg_ptr);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * Finds the `k` nearest vectors to dataset item `doc_id` (excluding `doc_id` itself)
     * using `algorithm` and `param`, returning `{ source_id, trace, exact_recall_at_10, hits }`.
     * @param {number} doc_id
     * @param {string} algorithm
     * @param {number} k
     * @param {number} param
     * @returns {any}
     */
    find_similar(doc_id, algorithm, k, param) {
        const val2 = +doc_id;
        const val3 = +k;
        const val4 = +param;
        const ptr0 = passStringToWasm0(algorithm, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.vectoratlasengine_find_similar(this.__wbg_ptr, val2, ptr0, len0, val3, val4);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Constructs a full live engine from custom JSON documents (`[{ title, abstract_text }]`),
     * a `VQB1` vocabulary binary, and a metric (`"l2"`, `"cosine"`, `"dot"`).
     * @param {string} docs_json
     * @param {Uint8Array | number[]} vocab_bytes
     * @param {string} metric
     * @returns {VectorAtlasEngine}
     */
    static from_documents(docs_json, vocab_bytes, metric) {
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passStringToWasm0(docs_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(vocab_bytes, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passStringToWasm0(metric, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.vectoratlasengine_from_documents(ptr0, len0, ptr1, len1, ptr2, len2);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return VectorAtlasEngine.__wrap(ret[0]);
    }
    /**
     * Returns serializable graph topology for `"hnsw"`, `"vamana"`, or `"brute_force"`.
     * @param {string} algorithm
     * @returns {any}
     */
    get_topology(algorithm) {
        const ptr0 = passStringToWasm0(algorithm, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.vectoratlasengine_get_topology(this.__wbg_ptr, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Returns the raw vector coordinates for `id`.
     * @param {number} id
     * @returns {Float32Array}
     */
    get_vector(id) {
        const ret = wasm.vectoratlasengine_get_vector(this.__wbg_ptr, id);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Returns `true` if document texts & BM25 index are loaded.
     * @returns {boolean}
     */
    has_documents() {
        const ret = wasm.vectoratlasengine_has_documents(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Returns `true` if a `VocabSq8` table is currently loaded.
     * @returns {boolean}
     */
    has_vocab() {
        const ret = wasm.vectoratlasengine_has_vocab(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Returns index statistics for all 6 loaded indices.
     * @returns {any}
     */
    index_stats() {
        const ret = wasm.vectoratlasengine_index_stats(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Returns all dataset labels as a JS array of strings.
     * @returns {any}
     */
    labels() {
        const ret = wasm.vectoratlasengine_labels(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Loads JSON-encoded document texts (`[{ title, abstract_text }]`) and builds the BM25 index.
     * @param {string} docs_json
     * @returns {number}
     */
    load_documents(docs_json) {
        const ptr0 = passStringToWasm0(docs_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.vectoratlasengine_load_documents(this.__wbg_ptr, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * Loads a `VQB1` Int8 vocabulary binary and optional JSON-encoded `PcaProjection`.
     * @param {Uint8Array | number[]} vocab_bytes
     * @param {string | null} [pca_json]
     */
    load_vocab(vocab_bytes, pca_json) {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray8ToWasm0(vocab_bytes, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(pca_json) ? 0 : passStringToWasm0(pca_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.vectoratlasengine_load_vocab(this.__wbg_ptr, ptr0, len0, ptr1, len1);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Active metric name (`"L2"`, `"Cosine"`, `"Dot"`).
     * @returns {string}
     */
    metric_name() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.vectoratlasengine_metric_name(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Constructs an engine from raw `.vbin` dataset bytes and a metric (`"l2"`, `"cosine"`, `"dot"`).
     * @param {Uint8Array | number[]} vbin_bytes
     * @param {string} metric
     */
    constructor(vbin_bytes, metric) {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray8ToWasm0(vbin_bytes, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(metric, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.vectoratlasengine_new(ptr0, len0, ptr1, len1);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        VectorAtlasEngineFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Runs HNSW, Vamana, IVF-PQ, SQ8, and Binary 1-bit simultaneously on a semantic query expression.
     * @param {string} expr
     * @param {number} k
     * @param {number} ef_hnsw
     * @param {number} l_vamana
     * @param {number} nprobe_ivfpq
     * @param {number | null} [rescore_sq8]
     * @param {number | null} [rescore_bq]
     * @returns {any}
     */
    race_expression(expr, k, ef_hnsw, l_vamana, nprobe_ivfpq, rescore_sq8, rescore_bq) {
        const val2 = +k;
        const val3 = +ef_hnsw;
        const val4 = +l_vamana;
        const val5 = +nprobe_ivfpq;
        const val6 = +(isLikeNone(rescore_sq8) ? Number.MAX_SAFE_INTEGER : (rescore_sq8) >>> 0);
        const val7 = +(isLikeNone(rescore_bq) ? Number.MAX_SAFE_INTEGER : (rescore_bq) >>> 0);
        const ptr0 = passStringToWasm0(expr, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.vectoratlasengine_race_expression(this.__wbg_ptr, ptr0, len0, val2, val3, val4, val5, val6, val7);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Runs HNSW, Vamana, IVF-PQ, SQ8, and Binary 1-bit simultaneously on dataset `query_id`.
     * @param {number} query_id
     * @param {number} k
     * @param {number} ef_hnsw
     * @param {number} l_vamana
     * @param {number} nprobe_ivfpq
     * @param {number | null} [rescore_sq8]
     * @param {number | null} [rescore_bq]
     * @returns {any}
     */
    race_id(query_id, k, ef_hnsw, l_vamana, nprobe_ivfpq, rescore_sq8, rescore_bq) {
        const ret = wasm.vectoratlasengine_race_id(this.__wbg_ptr, query_id, k, ef_hnsw, l_vamana, nprobe_ivfpq, isLikeNone(rescore_sq8) ? Number.MAX_SAFE_INTEGER : (rescore_sq8) >>> 0, isLikeNone(rescore_bq) ? Number.MAX_SAFE_INTEGER : (rescore_bq) >>> 0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Computes exact Recall@k for `predicted_ids` against brute-force ground truth on `query_id`.
     * @param {number} query_id
     * @param {Uint32Array | number[]} predicted_ids
     * @param {number} k
     * @returns {number}
     */
    recall_at_k_for_id(query_id, predicted_ids, k) {
        const val2 = +query_id;
        const val3 = +k;
        const ptr0 = passArray32ToWasm0(predicted_ids, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.vectoratlasengine_recall_at_k_for_id(this.__wbg_ptr, val2, ptr0, len0, val3);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0];
    }
    /**
     * Runs `num_queries` deterministic stride-sampled queries from the loaded dataset through
     * `algorithm` with `param`, returning `{ algorithm, param_label, recall_at_10, avg_distance_evals, memory_bytes, queries_run }`.
     * @param {string} algorithm
     * @param {number} param
     * @param {number} num_queries
     * @returns {any}
     */
    run_single_algo_bench(algorithm, param, num_queries) {
        const val2 = +param;
        const val3 = +num_queries;
        const ptr0 = passStringToWasm0(algorithm, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.vectoratlasengine_run_single_algo_bench(this.__wbg_ptr, ptr0, len0, val2, val3);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Parses a free-text phrase or vector-arithmetic expression (`"king - man + woman"`)
     * using the loaded `VocabSq8` table, executes `algorithm`, and returns
     * `{ query_coord3d, matched_tokens, unknown_tokens, expression, trace, exact_recall_at_10 }`.
     * @param {string} expr
     * @param {string} algorithm
     * @param {number} k
     * @param {number} param
     * @returns {any}
     */
    search_expression(expr, algorithm, k, param) {
        const val3 = +k;
        const val4 = +param;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(expr, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(algorithm, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.vectoratlasengine_search_expression(this.__wbg_ptr, ptr0, len0, ptr1, len1, val3, val4);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Searches using `algorithm`
     * (`"brute_force" | "hnsw" | "vamana" | "ivf_pq" | "sq8" | "binary_quant"`).
     * @param {string} algorithm
     * @param {Float32Array | number[]} query
     * @param {number} k
     * @param {number} param
     * @returns {any}
     */
    search(algorithm, query, k, param) {
        const val3 = +k;
        const val4 = +param;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(algorithm, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(query, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.vectoratlasengine_search(this.__wbg_ptr, ptr0, len0, ptr1, len1, val3, val4);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Inline ACORN-style predicate-aware HNSW search on `query_id` with `allowed` byte mask.
     * @param {number} query_id
     * @param {number} k
     * @param {number} ef
     * @param {Uint8Array | number[]} allowed
     * @returns {any}
     */
    search_filtered_inline(query_id, k, ef, allowed) {
        const val2 = +query_id;
        const val3 = +k;
        const val4 = +ef;
        const ptr0 = passArray8ToWasm0(allowed, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.vectoratlasengine_search_filtered_inline(this.__wbg_ptr, val2, val3, val4, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Inline ACORN-style predicate-aware HNSW search for an arbitrary query vector.
     * @param {Float32Array | number[]} query
     * @param {number} k
     * @param {number} ef
     * @param {Uint8Array | number[]} allowed
     * @returns {any}
     */
    search_filtered_inline_vec(query, k, ef, allowed) {
        const val3 = +k;
        const val4 = +ef;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF32ToWasm0(query, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(allowed, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.vectoratlasengine_search_filtered_inline_vec(this.__wbg_ptr, ptr0, len0, val3, val4, ptr1, len1);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Naive post-filtered HNSW search on `query_id` with `allowed` byte mask (`0` = disallowed).
     * @param {number} query_id
     * @param {number} k
     * @param {number} ef
     * @param {Uint8Array | number[]} allowed
     * @returns {any}
     */
    search_filtered_post(query_id, k, ef, allowed) {
        const val2 = +query_id;
        const val3 = +k;
        const val4 = +ef;
        const ptr0 = passArray8ToWasm0(allowed, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.vectoratlasengine_search_filtered_post(this.__wbg_ptr, val2, val3, val4, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Naive post-filtered HNSW search for an arbitrary query vector.
     * @param {Float32Array | number[]} query
     * @param {number} k
     * @param {number} ef
     * @param {Uint8Array | number[]} allowed
     * @returns {any}
     */
    search_filtered_post_vec(query, k, ef, allowed) {
        const val3 = +k;
        const val4 = +ef;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF32ToWasm0(query, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(allowed, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.vectoratlasengine_search_filtered_post_vec(this.__wbg_ptr, ptr0, len0, val3, val4, ptr1, len1);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Hybrid search combining `VocabSq8` dense vector ANN retrieval, `Bm25Index` lexical search,
     * Reciprocal Rank Fusion (`rrf_fuse`), optional predicate filtering (`allowed`, `filter_strategy`),
     * and grounded abstract snippet highlighting.
     * @param {string} query_text
     * @param {string} algorithm
     * @param {number} k
     * @param {number} param
     * @param {string} retrieval_mode
     * @param {Uint8Array | number[] | null} [allowed]
     * @param {string | null} [filter_strategy]
     * @returns {any}
     */
    search_hybrid(query_text, algorithm, k, param, retrieval_mode, allowed, filter_strategy) {
        const val6 = +k;
        const val7 = +param;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4;
        try {
            ptr0 = passStringToWasm0(query_text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(algorithm, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passStringToWasm0(retrieval_mode, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = isLikeNone(allowed) ? 0 : passArray8ToWasm0(allowed, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = isLikeNone(filter_strategy) ? 0 : passStringToWasm0(filter_strategy, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len4 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 1, 1); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.vectoratlasengine_search_hybrid(this.__wbg_ptr, ptr0, len0, ptr1, len1, val6, val7, ptr2, len2, ptr3, len3, ptr4, len4);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Searches with full step-by-step trace using a dataset vector ID as the query.
     * @param {string} algorithm
     * @param {number} query_id
     * @param {number} k
     * @param {number} param
     * @returns {any}
     */
    search_id_with_trace(algorithm, query_id, k, param) {
        const val2 = +query_id;
        const val3 = +k;
        const val4 = +param;
        const ptr0 = passStringToWasm0(algorithm, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.vectoratlasengine_search_id_with_trace(this.__wbg_ptr, ptr0, len0, val2, val3, val4);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Searches with full step-by-step trace using a raw query vector.
     * @param {string} algorithm
     * @param {Float32Array | number[]} query
     * @param {number} k
     * @param {number} param
     * @returns {any}
     */
    search_with_trace(algorithm, query, k, param) {
        const val3 = +k;
        const val4 = +param;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(algorithm, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(query, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.vectoratlasengine_search_with_trace(this.__wbg_ptr, ptr0, len0, ptr1, len1, val3, val4);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Sets the `PcaProjection` JSON basis used to project semantic query embeddings into 3D.
     * @param {string} pca_json
     */
    set_pca(pca_json) {
        const ptr0 = passStringToWasm0(pca_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.vectoratlasengine_set_pca(this.__wbg_ptr, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Number of words in the loaded vocabulary (`0` if not loaded).
     * @returns {number}
     */
    vocab_count() {
        const ret = wasm.vectoratlasengine_vocab_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Returns 3D projected coarse Voronoi centroids from the loaded IVF-PQ index.
     * @returns {any}
     */
    voronoi_centroids() {
        const ret = wasm.vectoratlasengine_voronoi_centroids(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
}
if (Symbol.dispose) VectorAtlasEngine.prototype[Symbol.dispose] = VectorAtlasEngine.prototype.free;
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg_Error_208446807d0d1e30: function(arg0, arg1) {
            const ret = Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_String_8564e559799eccda: function(arg0, arg1) {
            const ret = String(arg1);
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_is_string_fc456fee5d3317de: function(arg0) {
            const ret = typeof(arg0) === 'string';
            return ret;
        },
        __wbg___wbindgen_throw_4c88d8bf264fd984: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg_new_37eb45aaf5eeb820: function() {
            const ret = new Array();
            return ret;
        },
        __wbg_new_7075786089b89c5e: function() {
            const ret = new Map();
            return ret;
        },
        __wbg_new_cd4348290afae586: function() {
            const ret = new Object();
            return ret;
        },
        __wbg_set_8282f7e0d2d01336: function(arg0, arg1, arg2) {
            const ret = arg0.set(arg1, arg2);
            return ret;
        },
        __wbg_set_d2d33b52458e984a: function(arg0, arg1, arg2) {
            arg0[arg1 >>> 0] = arg2;
        },
        __wbg_set_e4b9a833d288759a: function(arg0, arg1, arg2) {
            arg0[arg1] = arg2;
        },
        __wbindgen_generic_0000000000000001: function(arg0) {
            // Cast intrinsic for `F64 -> Externref`.
            const ret = arg0;
            return ret;
        },
        __wbindgen_generic_0000000000000002: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_0000000000000003: function(arg0) {
            // Cast intrinsic for `U64 -> Externref`.
            const ret = BigInt.asUintN(64, arg0);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./ann_wasm_bg.js": import0,
    };
}

const VectorAtlasEngineFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_vectoratlasengine_free(ptr, 1));

function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedDataViewMemory0 = null;
function getDataViewMemory0() {
    if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer.detached === true || (cachedDataViewMemory0.buffer.detached === undefined && cachedDataViewMemory0.buffer !== wasm.memory.buffer)) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
    }
    return cachedDataViewMemory0;
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function passArray32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getUint32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedDataViewMemory0 = null;
    cachedFloat32ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('ann_wasm_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
