use ann_core::{
    distance, l2_norm_simd, recall_at_k, AnnIndex, BruteForceIndex, GraphTopology, IndexStats,
    Metric, PcaProjection, SearchResult, SearchTrace, TraceStep, TraceStepKind, VectorDataset,
    VocabError, VocabSq8, VoronoiCentroid,
};
use ann_hnsw::{HnswConfig, HnswIndex};
use ann_hybrid::{
    extract_grounded_snippet, rrf_fuse, tokenize_terms, Bm25Hit, Bm25Index, Bm25TermBreakdown,
    DocText,
};
use ann_ivfpq::{IvfPqConfig, IvfPqIndex};
use ann_quant::{BinaryQuantConfig, BinaryQuantIndex, Sq8Config, Sq8Index};
use ann_vamana::{VamanaConfig, VamanaIndex};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

fn to_js<T: Serialize>(val: &T) -> Result<JsValue, JsValue> {
    let serializer = serde_wasm_bindgen::Serializer::json_compatible();
    val.serialize(&serializer)
        .map_err(|e| JsValue::from_str(&format!("serialization error: {e}")))
}

fn parse_metric(metric: &str) -> Result<Metric, JsValue> {
    match metric.to_ascii_lowercase().as_str() {
        "l2" => Ok(Metric::L2),
        "cosine" => Ok(Metric::Cosine),
        "dot" => Ok(Metric::Dot),
        other => Err(JsValue::from_str(&format!(
            "unsupported metric '{other}': expected l2, cosine, or dot"
        ))),
    }
}

#[derive(Debug, Clone, Serialize)]
struct RaceTraceEntry {
    #[serde(flatten)]
    trace: SearchTrace,
    recall: f64,
}

#[derive(Debug, Clone, Serialize)]
struct RaceResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    query_coord3d: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    matched_tokens: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    unknown_tokens: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    expression: Option<String>,
    hnsw: RaceTraceEntry,
    vamana: RaceTraceEntry,
    ivf_pq: RaceTraceEntry,
    sq8: RaceTraceEntry,
    binary_quant: RaceTraceEntry,
}

#[derive(Debug, Clone, Serialize)]
struct SemanticSearchResponse {
    query_coord3d: [f32; 3],
    matched_tokens: Vec<String>,
    unknown_tokens: Vec<String>,
    expression: String,
    trace: SearchTrace,
    exact_recall_at_10: f64,
}

#[derive(Debug, Clone, Serialize)]
struct FilteredSearchResponse {
    trace: SearchTrace,
    exact_recall_at_10: f64,
    returned_count: usize,
    ground_truth_count: usize,
}

#[derive(Debug, Clone, Serialize)]
struct HybridSearchHitResponse {
    id: u32,
    rrf_score: f32,
    dense_rank: Option<usize>,
    bm25_rank: Option<usize>,
    dense_distance: Option<f32>,
    bm25_score: Option<f32>,
    snippet: String,
    matched_terms: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct HybridSearchResponse {
    query_coord3d: [f32; 3],
    matched_tokens: Vec<String>,
    unknown_tokens: Vec<String>,
    retrieval_mode: String,
    trace: SearchTrace,
    exact_recall_at_10: f64,
    returned_count: usize,
    ground_truth_count: usize,
    hits: Vec<HybridSearchHitResponse>,
}

struct SemanticMeta {
    coord3d: [f32; 3],
    matched_tokens: Vec<String>,
    unknown_tokens: Vec<String>,
    expression: String,
}

#[derive(Debug, Clone, Serialize)]
struct SimilarHitResponse {
    id: u32,
    distance: f32,
    rank: usize,
}

#[derive(Debug, Clone, Serialize)]
struct FindSimilarResponse {
    source_id: usize,
    trace: SearchTrace,
    exact_recall_at_10: f64,
    hits: Vec<SimilarHitResponse>,
}

#[derive(Debug, Clone, Serialize)]
struct SingleAlgoBenchResponse {
    algorithm: String,
    param_label: String,
    recall_at_10: f64,
    avg_distance_evals: f64,
    memory_bytes: usize,
    queries_run: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct CustomDocInput {
    #[serde(default)]
    title: String,
    #[serde(default)]
    abstract_text: String,
}

/// Browser-side WASM engine wrapping Brute-Force, HNSW, Vamana, IVF-PQ, SQ8,
/// Binary 1-bit quantization, and `VocabSq8` free-text / vector-arithmetic search.
#[wasm_bindgen]
pub struct VectorAtlasEngine {
    dataset: VectorDataset,
    metric: Metric,
    brute_force: BruteForceIndex,
    hnsw: HnswIndex,
    vamana: VamanaIndex,
    ivf_pq: IvfPqIndex,
    sq8: Sq8Index,
    binary_quant: BinaryQuantIndex,
    vocab: Option<VocabSq8>,
    pca: PcaProjection,
    bm25: Option<Bm25Index>,
    docs: Vec<DocText>,
}

#[wasm_bindgen]
impl VectorAtlasEngine {
    /// Constructs an engine from raw `.vbin` dataset bytes and a metric (`"l2"`, `"cosine"`, `"dot"`).
    #[wasm_bindgen(constructor)]
    pub fn new(vbin_bytes: &[u8], metric: &str) -> Result<VectorAtlasEngine, JsValue> {
        let dataset = VectorDataset::from_vbin_bytes(vbin_bytes)
            .map_err(|e| JsValue::from_str(&format!("failed to parse vbin dataset: {e}")))?;
        let parsed_metric = parse_metric(metric)?;
        let n = dataset.len();
        Ok(Self::build_with_dataset(
            dataset,
            parsed_metric,
            (n / 125).clamp(4, 24),
            None,
            None,
            Vec::new(),
        ))
    }

    /// Constructs a full live engine from custom JSON documents (`[{ title, abstract_text }]`),
    /// a `VQB1` vocabulary binary, and a metric (`"l2"`, `"cosine"`, `"dot"`).
    pub fn from_documents(
        docs_json: &str,
        vocab_bytes: &[u8],
        metric: &str,
    ) -> Result<VectorAtlasEngine, JsValue> {
        let parsed_metric = parse_metric(metric)?;
        Self::from_documents_inner(docs_json, vocab_bytes, parsed_metric)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Loads JSON-encoded document texts (`[{ title, abstract_text }]`) and builds the BM25 index.
    pub fn load_documents(&mut self, docs_json: &str) -> Result<usize, JsValue> {
        let docs: Vec<DocText> = serde_json::from_str(docs_json)
            .map_err(|e| JsValue::from_str(&format!("invalid documents JSON: {e}")))?;
        if docs.len() != self.dataset.len() {
            return Err(JsValue::from_str(&format!(
                "document count {} does not match dataset count {}",
                docs.len(),
                self.dataset.len()
            )));
        }
        let bm25 = Bm25Index::build(&docs);
        let count = docs.len();
        self.bm25 = Some(bm25);
        self.docs = docs;
        Ok(count)
    }

    /// Returns `true` if document texts & BM25 index are loaded.
    pub fn has_documents(&self) -> bool {
        self.bm25.is_some()
    }

    /// Approximate heap memory in bytes used by the BM25 inverted index (`0` if not loaded).
    pub fn bm25_memory_bytes(&self) -> usize {
        self.bm25.as_ref().map_or(0, Bm25Index::memory_bytes)
    }

    /// Loads a `VQB1` Int8 vocabulary binary and optional JSON-encoded `PcaProjection`.
    pub fn load_vocab(
        &mut self,
        vocab_bytes: &[u8],
        pca_json: Option<String>,
    ) -> Result<(), JsValue> {
        let vocab = VocabSq8::from_bytes(vocab_bytes)
            .map_err(|e| JsValue::from_str(&format!("failed to parse VQB1 vocab: {e}")))?;
        if vocab.dim() != self.dataset.dim {
            return Err(JsValue::from_str(&format!(
                "vocab dim {} does not match dataset dim {}",
                vocab.dim(),
                self.dataset.dim
            )));
        }
        if let Some(json_str) = pca_json {
            if !json_str.trim().is_empty() {
                self.set_pca(&json_str)?;
            }
        }
        self.vocab = Some(vocab);
        Ok(())
    }

    /// Sets the `PcaProjection` JSON basis used to project semantic query embeddings into 3D.
    pub fn set_pca(&mut self, pca_json: &str) -> Result<(), JsValue> {
        let pca: PcaProjection = serde_json::from_str(pca_json)
            .map_err(|e| JsValue::from_str(&format!("invalid PCA JSON: {e}")))?;
        self.pca = pca;
        Ok(())
    }

    /// Returns `true` if a `VocabSq8` table is currently loaded.
    pub fn has_vocab(&self) -> bool {
        self.vocab.is_some()
    }

    /// Number of words in the loaded vocabulary (`0` if not loaded).
    pub fn vocab_count(&self) -> usize {
        self.vocab.as_ref().map_or(0, VocabSq8::len)
    }

    /// Number of vectors loaded in the dataset.
    pub fn count(&self) -> usize {
        self.dataset.len()
    }

    /// Vector dimensionality.
    pub fn dim(&self) -> usize {
        self.dataset.dim
    }

    /// Active metric name (`"L2"`, `"Cosine"`, `"Dot"`).
    pub fn metric_name(&self) -> String {
        format!("{:?}", self.metric)
    }

    /// Returns all dataset labels as a JS array of strings.
    pub fn labels(&self) -> Result<JsValue, JsValue> {
        to_js(&self.dataset.labels)
    }

    /// Returns the raw vector coordinates for `id`.
    pub fn get_vector(&self, id: usize) -> Result<Vec<f32>, JsValue> {
        if id >= self.dataset.len() {
            return Err(JsValue::from_str(&format!(
                "vector id {id} out of bounds (count={})",
                self.dataset.len()
            )));
        }
        Ok(self.dataset.get(id).to_vec())
    }

    /// Searches using `algorithm`
    /// (`"brute_force" | "hnsw" | "vamana" | "ivf_pq" | "sq8" | "binary_quant"`).
    pub fn search(
        &self,
        algorithm: &str,
        query: &[f32],
        k: usize,
        param: usize,
    ) -> Result<JsValue, JsValue> {
        let results = self.search_inner(algorithm, query, k, param)?;
        to_js(&results)
    }

    /// Searches with full step-by-step trace using a raw query vector.
    pub fn search_with_trace(
        &self,
        algorithm: &str,
        query: &[f32],
        k: usize,
        param: usize,
    ) -> Result<JsValue, JsValue> {
        let trace = self.search_trace_inner(algorithm, query, k, param)?;
        to_js(&trace)
    }

    /// Searches with full step-by-step trace using a dataset vector ID as the query.
    pub fn search_id_with_trace(
        &self,
        algorithm: &str,
        query_id: usize,
        k: usize,
        param: usize,
    ) -> Result<JsValue, JsValue> {
        let query = self.get_dataset_vec(query_id)?;
        let trace = self.search_trace_inner(algorithm, query, k, param)?;
        to_js(&trace)
    }

    /// Parses a free-text phrase or vector-arithmetic expression (`"king - man + woman"`)
    /// using the loaded `VocabSq8` table, executes `algorithm`, and returns
    /// `{ query_coord3d, matched_tokens, unknown_tokens, expression, trace, exact_recall_at_10 }`.
    pub fn search_expression(
        &self,
        expr: &str,
        algorithm: &str,
        k: usize,
        param: usize,
    ) -> Result<JsValue, JsValue> {
        let res = self.search_expression_inner(expr, algorithm, k, param)?;
        to_js(&res)
    }

    /// Runs HNSW, Vamana, IVF-PQ, SQ8, and Binary 1-bit simultaneously on dataset `query_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn race_id(
        &self,
        query_id: usize,
        k: usize,
        ef_hnsw: usize,
        l_vamana: usize,
        nprobe_ivfpq: usize,
        rescore_sq8: Option<usize>,
        rescore_bq: Option<usize>,
    ) -> Result<JsValue, JsValue> {
        let query = self.get_dataset_vec(query_id)?;
        let res = self.race_vector_inner(
            query,
            k,
            ef_hnsw,
            l_vamana,
            nprobe_ivfpq,
            rescore_sq8.unwrap_or(40),
            rescore_bq.unwrap_or(60),
            None,
        )?;
        to_js(&res)
    }

    /// Runs HNSW, Vamana, IVF-PQ, SQ8, and Binary 1-bit simultaneously on a semantic query expression.
    #[allow(clippy::too_many_arguments)]
    pub fn race_expression(
        &self,
        expr: &str,
        k: usize,
        ef_hnsw: usize,
        l_vamana: usize,
        nprobe_ivfpq: usize,
        rescore_sq8: Option<usize>,
        rescore_bq: Option<usize>,
    ) -> Result<JsValue, JsValue> {
        let vocab = self.vocab.as_ref().ok_or_else(|| {
            JsValue::from_str("vocabulary not loaded: call load_vocab(...) first")
        })?;
        let parsed = vocab
            .parse_semantic_query(expr, &self.pca)
            .map_err(|e| JsValue::from_str(&format!("semantic query error: {e}")))?;

        let mut res = self.race_vector_inner(
            &parsed.vector,
            k,
            ef_hnsw,
            l_vamana,
            nprobe_ivfpq,
            rescore_sq8.unwrap_or(40),
            rescore_bq.unwrap_or(60),
            Some(SemanticMeta {
                coord3d: parsed.coord3d,
                matched_tokens: parsed.matched_tokens,
                unknown_tokens: parsed.unknown_tokens,
                expression: expr.to_string(),
            }),
        )?;
        res.expression = Some(expr.to_string());
        to_js(&res)
    }

    /// Hybrid search combining `VocabSq8` dense vector ANN retrieval, `Bm25Index` lexical search,
    /// Reciprocal Rank Fusion (`rrf_fuse`), optional predicate filtering (`allowed`, `filter_strategy`),
    /// and grounded abstract snippet highlighting.
    #[allow(clippy::too_many_arguments)]
    pub fn search_hybrid(
        &self,
        query_text: &str,
        algorithm: &str,
        k: usize,
        param: usize,
        retrieval_mode: &str,
        allowed: Option<Vec<u8>>,
        filter_strategy: Option<String>,
    ) -> Result<JsValue, JsValue> {
        let res = self.search_hybrid_inner(
            query_text,
            algorithm,
            k,
            param,
            retrieval_mode,
            allowed.as_deref(),
            filter_strategy.as_deref(),
        )?;
        to_js(&res)
    }

    /// Naive post-filtered HNSW search on `query_id` with `allowed` byte mask (`0` = disallowed).
    pub fn search_filtered_post(
        &self,
        query_id: usize,
        k: usize,
        ef: usize,
        allowed: Vec<u8>,
    ) -> Result<JsValue, JsValue> {
        let query = self.get_dataset_vec(query_id)?;
        let res = self.filtered_search_inner(query, k, ef, &allowed, false)?;
        to_js(&res)
    }

    /// Inline ACORN-style predicate-aware HNSW search on `query_id` with `allowed` byte mask.
    pub fn search_filtered_inline(
        &self,
        query_id: usize,
        k: usize,
        ef: usize,
        allowed: Vec<u8>,
    ) -> Result<JsValue, JsValue> {
        let query = self.get_dataset_vec(query_id)?;
        let res = self.filtered_search_inner(query, k, ef, &allowed, true)?;
        to_js(&res)
    }

    /// Naive post-filtered HNSW search for an arbitrary query vector.
    pub fn search_filtered_post_vec(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        allowed: Vec<u8>,
    ) -> Result<JsValue, JsValue> {
        self.validate_query(query)?;
        let res = self.filtered_search_inner(query, k, ef, &allowed, false)?;
        to_js(&res)
    }

    /// Inline ACORN-style predicate-aware HNSW search for an arbitrary query vector.
    pub fn search_filtered_inline_vec(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        allowed: Vec<u8>,
    ) -> Result<JsValue, JsValue> {
        self.validate_query(query)?;
        let res = self.filtered_search_inner(query, k, ef, &allowed, true)?;
        to_js(&res)
    }

    /// Returns exact brute-force top-k results for a raw query vector.
    pub fn exact_top_k(&self, query: &[f32], k: usize) -> Result<JsValue, JsValue> {
        self.validate_query(query)?;
        to_js(&self.brute_force.search(query, k))
    }

    /// Returns exact brute-force top-k results for a dataset vector ID.
    pub fn exact_top_k_id(&self, query_id: usize, k: usize) -> Result<JsValue, JsValue> {
        let query = self.get_dataset_vec(query_id)?;
        to_js(&self.brute_force.search(query, k))
    }

    /// Computes exact Recall@k for `predicted_ids` against brute-force ground truth on `query_id`.
    pub fn recall_at_k_for_id(
        &self,
        query_id: usize,
        predicted_ids: &[u32],
        k: usize,
    ) -> Result<f64, JsValue> {
        let query = self.get_dataset_vec(query_id)?;
        let truth: Vec<u32> = self
            .brute_force
            .search(query, k)
            .into_iter()
            .map(|r| r.id)
            .collect();
        let pred: Vec<SearchResult> = predicted_ids
            .iter()
            .map(|&id| SearchResult { id, distance: 0.0 })
            .collect();
        Ok(recall_at_k(&pred, &truth, k))
    }

    /// Returns serializable graph topology for `"hnsw"`, `"vamana"`, or `"brute_force"`.
    pub fn get_topology(&self, algorithm: &str) -> Result<JsValue, JsValue> {
        let topo = self.topology_inner(algorithm)?;
        to_js(&topo)
    }

    /// Returns 3D projected coarse Voronoi centroids from the loaded IVF-PQ index.
    pub fn voronoi_centroids(&self) -> Result<JsValue, JsValue> {
        let (flat, nlist, dim) = self.ivf_pq.coarse_centroids();
        let sizes = self.ivf_pq.list_sizes();
        let mut out = Vec::with_capacity(nlist);
        for id in 0..nlist {
            let centroid = &flat[id * dim..(id + 1) * dim];
            out.push(VoronoiCentroid {
                id: id as u32,
                coord3d: self.pca.project_normalized(centroid),
                radius: 1.0,
                member_count: sizes.get(id).copied().unwrap_or(0) as u32,
            });
        }
        to_js(&out)
    }

    /// Returns index statistics for all 6 loaded indices.
    pub fn index_stats(&self) -> Result<JsValue, JsValue> {
        let stats: Vec<IndexStats> = vec![
            self.brute_force.stats(),
            self.hnsw.stats(),
            self.vamana.stats(),
            self.ivf_pq.stats(),
            self.sq8.stats(),
            self.binary_quant.stats(),
        ];
        to_js(&stats)
    }

    /// Serializes the currently loaded vector dataset to `.vbin` binary bytes.
    pub fn export_vbin(&self) -> Vec<u8> {
        self.dataset.to_vbin_bytes().unwrap_or_default()
    }

    /// Returns per-term BM25 score contributions for `doc_id` given `query_text`.
    pub fn explain_bm25(&self, query_text: &str, doc_id: usize) -> Result<JsValue, JsValue> {
        let breakdown = self
            .explain_bm25_inner(query_text, doc_id)
            .map_err(|e| JsValue::from_str(&e))?;
        to_js(&breakdown)
    }

    /// Finds the `k` nearest vectors to dataset item `doc_id` (excluding `doc_id` itself)
    /// using `algorithm` and `param`, returning `{ source_id, trace, exact_recall_at_10, hits }`.
    pub fn find_similar(
        &self,
        doc_id: usize,
        algorithm: &str,
        k: usize,
        param: usize,
    ) -> Result<JsValue, JsValue> {
        let res = self.find_similar_inner(doc_id, algorithm, k, param)?;
        to_js(&res)
    }

    /// Runs `num_queries` deterministic stride-sampled queries from the loaded dataset through
    /// `algorithm` with `param`, returning `{ algorithm, param_label, recall_at_10, avg_distance_evals, memory_bytes, queries_run }`.
    pub fn run_single_algo_bench(
        &self,
        algorithm: &str,
        param: usize,
        num_queries: usize,
    ) -> Result<JsValue, JsValue> {
        let res = self.run_single_algo_bench_inner(algorithm, param, num_queries)?;
        to_js(&res)
    }
}

impl VectorAtlasEngine {
    fn build_with_dataset(
        dataset: VectorDataset,
        metric: Metric,
        ivf_nlist: usize,
        vocab: Option<VocabSq8>,
        bm25: Option<Bm25Index>,
        docs: Vec<DocText>,
    ) -> Self {
        let brute_force = BruteForceIndex::build(&dataset, metric);
        let hnsw = HnswIndex::build(
            &dataset,
            metric,
            HnswConfig {
                m: 12,
                m_max0: 24,
                ef_construction: 100,
                ef_search: 48,
                seed: 42,
            },
        );
        let vamana = VamanaIndex::build(
            &dataset,
            metric,
            VamanaConfig {
                r_max_degree: 24,
                l_build: 48,
                l_search: 48,
                alpha: 1.2,
                seed: 42,
            },
        );
        let ivf_pq = IvfPqIndex::build(
            &dataset,
            metric,
            IvfPqConfig {
                nlist: ivf_nlist.max(1),
                m_subspaces: dataset.dim.clamp(1, 20),
                nbits: 8,
                nprobe: 4.min(ivf_nlist.max(1)),
                kmeans_iters: 15,
                rerank_top: 0,
                seed: 42,
            },
        );
        let sq8 = Sq8Index::build(
            &dataset,
            metric,
            Sq8Config {
                oversample_factor: 4,
                store_raw: false,
            },
        );
        let binary_quant = BinaryQuantIndex::build(
            &dataset,
            metric,
            BinaryQuantConfig {
                rescore_k: 64,
                store_raw: false,
            },
        );

        Self {
            dataset,
            metric,
            brute_force,
            hnsw,
            vamana,
            ivf_pq,
            sq8,
            binary_quant,
            vocab,
            pca: PcaProjection::default(),
            bm25,
            docs,
        }
    }

    fn from_documents_inner(
        docs_json: &str,
        vocab_bytes: &[u8],
        metric: Metric,
    ) -> Result<Self, String> {
        let inputs: Vec<CustomDocInput> =
            serde_json::from_str(docs_json).map_err(|e| format!("invalid documents JSON: {e}"))?;
        let n = inputs.len();
        if n == 0 || n > 5000 {
            return Err(format!(
                "document count {n} out of supported range (expected 1..=5000)"
            ));
        }

        let vocab = VocabSq8::from_bytes(vocab_bytes)
            .map_err(|e| format!("failed to parse VQB1 vocab: {e}"))?;
        let dim = vocab.dim();

        let mut docs = Vec::with_capacity(n);
        let mut labels = Vec::with_capacity(n);
        let mut data = Vec::with_capacity(n * dim);

        for (idx, item) in inputs.into_iter().enumerate() {
            let label = if item.title.trim().is_empty() {
                format!("Document {}", idx + 1)
            } else {
                item.title.clone()
            };
            let doc = DocText {
                title: item.title,
                abstract_text: item.abstract_text,
            };
            let vec = embed_document(&doc, &vocab, idx);
            data.extend_from_slice(&vec);
            labels.push(label);
            docs.push(doc);
        }

        let dataset = VectorDataset::new(dim, data, labels)
            .map_err(|e| format!("failed to construct vector dataset: {e}"))?;
        let bm25 = Bm25Index::build(&docs);
        let ivf_nlist = if n < 4 { n } else { (n / 8).clamp(2, 16) };

        Ok(Self::build_with_dataset(
            dataset,
            metric,
            ivf_nlist,
            Some(vocab),
            Some(bm25),
            docs,
        ))
    }

    fn explain_bm25_inner(
        &self,
        query_text: &str,
        doc_id: usize,
    ) -> Result<Vec<Bm25TermBreakdown>, String> {
        if doc_id >= self.dataset.len() {
            return Err(format!(
                "doc_id {doc_id} out of bounds (count={})",
                self.dataset.len()
            ));
        }
        let bm25 = self
            .bm25
            .as_ref()
            .ok_or_else(|| "documents not loaded: call load_documents(...) first".to_string())?;
        Ok(bm25.explain(query_text, doc_id))
    }

    fn find_similar_inner(
        &self,
        doc_id: usize,
        algorithm: &str,
        k: usize,
        param: usize,
    ) -> Result<FindSimilarResponse, JsValue> {
        let query = self.get_dataset_vec(doc_id)?;
        let n = self.dataset.len();
        if k == 0 || n <= 1 {
            let mut trace = self.search_trace_inner(algorithm, query, 0, param)?;
            trace.results.clear();
            return Ok(FindSimilarResponse {
                source_id: doc_id,
                trace,
                exact_recall_at_10: 1.0,
                hits: Vec::new(),
            });
        }

        let self_u32 = doc_id as u32;
        let fetch_k = (k + 1).min(n);
        let mut trace = self.search_trace_inner(algorithm, query, fetch_k, param)?;
        trace.results.retain(|r| r.id != self_u32);
        trace.results.truncate(k);

        let truth: Vec<u32> = self
            .brute_force
            .search(query, fetch_k)
            .into_iter()
            .filter(|r| r.id != self_u32)
            .take(k)
            .map(|r| r.id)
            .collect();

        let exact_recall_at_10 = if truth.is_empty() {
            if trace.results.is_empty() {
                1.0
            } else {
                0.0
            }
        } else {
            recall_at_k(&trace.results, &truth, k.min(truth.len()))
        };

        let hits: Vec<SimilarHitResponse> = trace
            .results
            .iter()
            .enumerate()
            .map(|(idx, r)| SimilarHitResponse {
                id: r.id,
                distance: r.distance,
                rank: idx + 1,
            })
            .collect();

        Ok(FindSimilarResponse {
            source_id: doc_id,
            trace,
            exact_recall_at_10,
            hits,
        })
    }

    fn algo_memory_bytes(&self, algorithm: &str) -> Result<(String, usize), JsValue> {
        match algorithm.to_ascii_lowercase().as_str() {
            "brute_force" => Ok((
                "brute_force".to_string(),
                self.brute_force.stats().memory_bytes,
            )),
            "hnsw" => Ok(("hnsw".to_string(), self.hnsw.stats().memory_bytes)),
            "vamana" => Ok(("vamana".to_string(), self.vamana.stats().memory_bytes)),
            "ivf_pq" => Ok(("ivf_pq".to_string(), self.ivf_pq.stats().memory_bytes)),
            "sq8" => Ok(("sq8".to_string(), self.sq8.stats().memory_bytes)),
            "binary_quant" => Ok((
                "binary_quant".to_string(),
                self.binary_quant.stats().memory_bytes,
            )),
            other => Err(JsValue::from_str(&format!(
                "unknown algorithm '{other}': expected brute_force, hnsw, vamana, ivf_pq, sq8, or binary_quant"
            ))),
        }
    }

    fn run_single_algo_bench_inner(
        &self,
        algorithm: &str,
        param: usize,
        num_queries: usize,
    ) -> Result<SingleAlgoBenchResponse, JsValue> {
        let (canon_algo, memory_bytes) = self.algo_memory_bytes(algorithm)?;
        let n = self.dataset.len();
        if n == 0 {
            return Err(JsValue::from_str("cannot benchmark an empty dataset"));
        }

        let queries_run = num_queries.clamp(1, n);
        let k = 10usize;
        let mut param_label = String::new();
        let mut recall_sum = 0.0f64;
        let mut evals_sum = 0.0f64;

        for i in 0..queries_run {
            let qid = (i * n) / queries_run;
            let query = self.dataset.get(qid);
            let trace = self.search_trace_inner(&canon_algo, query, k, param)?;
            if i == 0 {
                param_label = trace.param_label.clone();
            }
            let recall = if canon_algo == "brute_force" {
                1.0
            } else {
                let truth: Vec<u32> = self
                    .brute_force
                    .search(query, k)
                    .into_iter()
                    .map(|r| r.id)
                    .collect();
                recall_at_k(&trace.results, &truth, k)
            };
            recall_sum += recall;
            evals_sum += f64::from(trace.distance_evals);
        }

        Ok(SingleAlgoBenchResponse {
            algorithm: canon_algo,
            param_label,
            recall_at_10: recall_sum / queries_run as f64,
            avg_distance_evals: evals_sum / queries_run as f64,
            memory_bytes,
            queries_run,
        })
    }
    fn get_dataset_vec(&self, id: usize) -> Result<&[f32], JsValue> {
        if id >= self.dataset.len() {
            return Err(JsValue::from_str(&format!(
                "vector id {id} out of bounds (count={})",
                self.dataset.len()
            )));
        }
        Ok(self.dataset.get(id))
    }

    fn validate_query(&self, query: &[f32]) -> Result<(), JsValue> {
        if query.len() != self.dataset.dim {
            return Err(JsValue::from_str(&format!(
                "query dim {} does not match dataset dim {}",
                query.len(),
                self.dataset.dim
            )));
        }
        Ok(())
    }

    fn search_inner(
        &self,
        algorithm: &str,
        query: &[f32],
        k: usize,
        param: usize,
    ) -> Result<Vec<SearchResult>, JsValue> {
        self.validate_query(query)?;
        let raw = Some(self.dataset.data.as_slice());
        match algorithm.to_ascii_lowercase().as_str() {
            "brute_force" => Ok(self.brute_force.search(query, k)),
            "hnsw" => Ok(self.hnsw.search_with_ef(query, k, param.max(1))),
            "vamana" => Ok(self.vamana.search_with_l(query, k, param.max(1))),
            "ivf_pq" => Ok(self.ivf_pq.search_with_nprobe(query, k, param.max(1))),
            "sq8" => Ok(self.sq8.search_with_rescore_trace(query, k, param, raw).0),
            "binary_quant" => Ok(self.binary_quant.search_with_rescore(query, k, param, raw)),
            other => Err(JsValue::from_str(&format!(
                "unknown algorithm '{other}': expected brute_force, hnsw, vamana, ivf_pq, sq8, or binary_quant"
            ))),
        }
    }

    fn search_trace_inner(
        &self,
        algorithm: &str,
        query: &[f32],
        k: usize,
        param: usize,
    ) -> Result<SearchTrace, JsValue> {
        self.validate_query(query)?;
        let raw = Some(self.dataset.data.as_slice());
        match algorithm.to_ascii_lowercase().as_str() {
            "brute_force" => Ok(self.brute_force.search_with_trace(query, k).1),
            "hnsw" => Ok(self.hnsw.search_with_ef_trace(query, k, param.max(1)).1),
            "vamana" => Ok(self.vamana.search_with_l_trace(query, k, param.max(1)).1),
            "ivf_pq" => Ok(self
                .ivf_pq
                .search_with_nprobe_trace(query, k, param.max(1))
                .1),
            "sq8" => Ok(self.sq8.search_with_rescore_trace(query, k, param, raw).1),
            "binary_quant" => Ok(self
                .binary_quant
                .search_with_rescore_trace(query, k, param, raw)
                .1),
            other => Err(JsValue::from_str(&format!(
                "unknown algorithm '{other}': expected brute_force, hnsw, vamana, ivf_pq, sq8, or binary_quant"
            ))),
        }
    }

    fn search_expression_inner(
        &self,
        expr: &str,
        algorithm: &str,
        k: usize,
        param: usize,
    ) -> Result<SemanticSearchResponse, JsValue> {
        let vocab = self.vocab.as_ref().ok_or_else(|| {
            JsValue::from_str("vocabulary not loaded: call load_vocab(...) first")
        })?;
        let parsed = vocab
            .parse_semantic_query(expr, &self.pca)
            .map_err(|e| JsValue::from_str(&format!("semantic query error: {e}")))?;
        let trace = self.search_trace_inner(algorithm, &parsed.vector, k, param)?;
        let truth: Vec<u32> = self
            .brute_force
            .search(&parsed.vector, k)
            .into_iter()
            .map(|r| r.id)
            .collect();
        let exact_recall_at_10 = recall_at_k(&trace.results, &truth, k.max(1));

        Ok(SemanticSearchResponse {
            query_coord3d: parsed.coord3d,
            matched_tokens: parsed.matched_tokens,
            unknown_tokens: parsed.unknown_tokens,
            expression: expr.to_string(),
            trace,
            exact_recall_at_10,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn race_vector_inner(
        &self,
        query: &[f32],
        k: usize,
        ef_hnsw: usize,
        l_vamana: usize,
        nprobe_ivfpq: usize,
        rescore_sq8: usize,
        rescore_bq: usize,
        semantic_meta: Option<SemanticMeta>,
    ) -> Result<RaceResponse, JsValue> {
        self.validate_query(query)?;
        let truth: Vec<u32> = self
            .brute_force
            .search(query, k)
            .into_iter()
            .map(|r| r.id)
            .collect();
        let rk = k.max(1);

        let hnsw_trace = self.search_trace_inner("hnsw", query, k, ef_hnsw)?;
        let vamana_trace = self.search_trace_inner("vamana", query, k, l_vamana)?;
        let ivf_trace = self.search_trace_inner("ivf_pq", query, k, nprobe_ivfpq)?;
        let sq8_trace = self.search_trace_inner("sq8", query, k, rescore_sq8)?;
        let bq_trace = self.search_trace_inner("binary_quant", query, k, rescore_bq)?;

        let (query_coord3d, matched_tokens, unknown_tokens, expression) = match semantic_meta {
            Some(meta) => (
                Some(meta.coord3d),
                Some(meta.matched_tokens),
                Some(meta.unknown_tokens),
                Some(meta.expression),
            ),
            None => (None, None, None, None),
        };

        Ok(RaceResponse {
            query_coord3d,
            matched_tokens,
            unknown_tokens,
            expression,
            hnsw: RaceTraceEntry {
                recall: recall_at_k(&hnsw_trace.results, &truth, rk),
                trace: hnsw_trace,
            },
            vamana: RaceTraceEntry {
                recall: recall_at_k(&vamana_trace.results, &truth, rk),
                trace: vamana_trace,
            },
            ivf_pq: RaceTraceEntry {
                recall: recall_at_k(&ivf_trace.results, &truth, rk),
                trace: ivf_trace,
            },
            sq8: RaceTraceEntry {
                recall: recall_at_k(&sq8_trace.results, &truth, rk),
                trace: sq8_trace,
            },
            binary_quant: RaceTraceEntry {
                recall: recall_at_k(&bq_trace.results, &truth, rk),
                trace: bq_trace,
            },
        })
    }

    fn exact_filtered_truth(&self, query: &[f32], k: usize, mask: &[bool]) -> Vec<u32> {
        let mut exact_candidates: Vec<(f32, u32)> = mask
            .iter()
            .enumerate()
            .filter_map(|(id, &ok)| {
                if ok {
                    Some((
                        distance(self.metric, query, self.dataset.get(id)),
                        id as u32,
                    ))
                } else {
                    None
                }
            })
            .collect();
        exact_candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        exact_candidates
            .into_iter()
            .take(k)
            .map(|(_, id)| id)
            .collect()
    }

    fn filtered_search_inner(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        allowed: &[u8],
        inline: bool,
    ) -> Result<FilteredSearchResponse, JsValue> {
        if allowed.len() != self.dataset.len() {
            return Err(JsValue::from_str(&format!(
                "allowed mask len {} does not match dataset count {}",
                allowed.len(),
                self.dataset.len()
            )));
        }
        let mask: Vec<bool> = allowed.iter().map(|&v| v != 0).collect();
        let truth = self.exact_filtered_truth(query, k, &mask);

        let (results, trace) = if inline {
            self.hnsw
                .search_filtered_inline_trace(query, k, ef.max(1), &mask)
        } else {
            self.hnsw
                .search_filtered_post_trace(query, k, ef.max(1), &mask)
        };

        let exact_recall_at_10 = if truth.is_empty() {
            if results.is_empty() {
                1.0
            } else {
                0.0
            }
        } else {
            recall_at_k(&results, &truth, k.min(truth.len()))
        };

        Ok(FilteredSearchResponse {
            returned_count: results.len(),
            ground_truth_count: truth.len(),
            trace,
            exact_recall_at_10,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn search_hybrid_inner(
        &self,
        query_text: &str,
        algorithm: &str,
        k: usize,
        param: usize,
        retrieval_mode: &str,
        allowed: Option<&[u8]>,
        filter_strategy: Option<&str>,
    ) -> Result<HybridSearchResponse, JsValue> {
        let mode = retrieval_mode.to_ascii_lowercase();
        if !matches!(mode.as_str(), "hybrid" | "dense" | "bm25") {
            return Err(JsValue::from_str(&format!(
                "unsupported retrieval_mode '{retrieval_mode}': expected hybrid, dense, or bm25"
            )));
        }

        let mask: Option<Vec<bool>> = match allowed {
            Some(bytes) => {
                if bytes.len() != self.dataset.len() {
                    return Err(JsValue::from_str(&format!(
                        "allowed mask len {} does not match dataset count {}",
                        bytes.len(),
                        self.dataset.len()
                    )));
                }
                Some(bytes.iter().map(|&b| b != 0).collect())
            }
            None => None,
        };

        let inline = !matches!(
            filter_strategy.map(|s| s.to_ascii_lowercase()).as_deref(),
            Some("post" | "naive_post_filter")
        );

        let trimmed = query_text.trim();
        if trimmed.is_empty() {
            return Err(JsValue::from_str("query_text cannot be empty"));
        }

        // Parse query embedding via VocabSq8 when available/required.
        let mut matched_tokens = Vec::new();
        let mut unknown_tokens = Vec::new();
        let parsed_semantic = match mode.as_str() {
            "dense" => {
                let vocab = self.vocab.as_ref().ok_or_else(|| {
                    JsValue::from_str("vocabulary not loaded: call load_vocab(...) first")
                })?;
                let parsed = vocab
                    .parse_semantic_query(trimmed, &self.pca)
                    .map_err(|e| JsValue::from_str(&format!("semantic query error: {e}")))?;
                matched_tokens = parsed.matched_tokens.clone();
                unknown_tokens = parsed.unknown_tokens.clone();
                Some(parsed)
            }
            "hybrid" => {
                let vocab = self.vocab.as_ref().ok_or_else(|| {
                    JsValue::from_str("vocabulary not loaded: call load_vocab(...) first")
                })?;
                match vocab.parse_semantic_query(trimmed, &self.pca) {
                    Ok(parsed) => {
                        matched_tokens = parsed.matched_tokens.clone();
                        unknown_tokens = parsed.unknown_tokens.clone();
                        Some(parsed)
                    }
                    Err(VocabError::NoMatchingTokens { .. } | VocabError::ZeroResultVector) => {
                        unknown_tokens = trimmed
                            .split_whitespace()
                            .map(|s| s.to_ascii_lowercase())
                            .collect();
                        None
                    }
                    Err(e) => {
                        return Err(JsValue::from_str(&format!("semantic query error: {e}")));
                    }
                }
            }
            "bm25" => match self.vocab.as_ref() {
                Some(vocab) => match vocab.parse_semantic_query(trimmed, &self.pca) {
                    Ok(parsed) => {
                        matched_tokens = parsed.matched_tokens.clone();
                        unknown_tokens = parsed.unknown_tokens.clone();
                        Some(parsed)
                    }
                    Err(_) => {
                        unknown_tokens = trimmed
                            .split_whitespace()
                            .map(|s| s.to_ascii_lowercase())
                            .collect();
                        None
                    }
                },
                None => None,
            },
            _ => unreachable!(),
        };

        // Run BM25 lexical search when in "bm25" or "hybrid" mode.
        let bm25_hits: Vec<Bm25Hit> = if mode == "bm25" || mode == "hybrid" {
            let bm25 = self.bm25.as_ref().ok_or_else(|| {
                JsValue::from_str("documents not loaded: call load_documents(...) first")
            })?;
            let bm25_k = if mode == "hybrid" {
                (k * 4).max(40).min(self.dataset.len())
            } else {
                k
            };
            bm25.search(trimmed, bm25_k, mask.as_deref())
        } else {
            Vec::new()
        };

        // Run dense ANN search (supporting inline vs post filter) when in "dense" or "hybrid" mode.
        let dense_trace_opt: Option<SearchTrace> = if mode != "bm25" {
            if let Some(ref parsed) = parsed_semantic {
                let is_hnsw = algorithm.eq_ignore_ascii_case("hnsw");
                let is_bf = algorithm.eq_ignore_ascii_case("brute_force");
                let fetch_k = if mode == "hybrid" {
                    if mask.is_some() && !inline {
                        k
                    } else if is_hnsw || algorithm.eq_ignore_ascii_case("vamana") {
                        (k * 3).min(param.max(k)).max(k)
                    } else {
                        (k * 3).max(30).min(self.dataset.len())
                    }
                } else {
                    k
                };

                let mut trace = match mask.as_deref() {
                    Some(m) if is_hnsw => {
                        if inline {
                            self.hnsw
                                .search_filtered_inline_trace(
                                    &parsed.vector,
                                    fetch_k,
                                    param.max(1),
                                    m,
                                )
                                .1
                        } else {
                            self.hnsw
                                .search_filtered_post_trace(
                                    &parsed.vector,
                                    fetch_k,
                                    param.max(1),
                                    m,
                                )
                                .1
                        }
                    }
                    Some(m) if is_bf => {
                        let (_, mut bf_trace) = self
                            .brute_force
                            .search_with_trace(&parsed.vector, self.dataset.len());
                        bf_trace.results.retain(|r| m[r.id as usize]);
                        bf_trace.results.truncate(fetch_k);
                        bf_trace
                    }
                    Some(m) => {
                        let cand_k = if inline {
                            (fetch_k * 4).max(40).min(self.dataset.len())
                        } else {
                            fetch_k
                        };
                        let cand_param = if inline { param.max(cand_k) } else { param };
                        let mut tr =
                            self.search_trace_inner(algorithm, &parsed.vector, cand_k, cand_param)?;
                        tr.results.retain(|r| m[r.id as usize]);
                        tr.results.truncate(fetch_k);
                        tr
                    }
                    None => self.search_trace_inner(algorithm, &parsed.vector, fetch_k, param)?,
                };
                if mode == "dense" {
                    trace.results.truncate(k);
                }
                Some(trace)
            } else {
                None
            }
        } else {
            None
        };

        let dense_results: Vec<SearchResult> = dense_trace_opt
            .as_ref()
            .map(|t| t.results.clone())
            .unwrap_or_default();

        // Build final hit list according to retrieval_mode.
        let mut hits: Vec<HybridSearchHitResponse> = match mode.as_str() {
            "dense" => dense_results
                .iter()
                .take(k)
                .enumerate()
                .map(|(idx, r)| {
                    let rank = idx + 1;
                    self.make_hybrid_hit(
                        r.id,
                        1.0 / (60.0 + rank as f32),
                        Some(rank),
                        None,
                        Some(r.distance),
                        None,
                        trimmed,
                    )
                })
                .collect(),
            "bm25" => bm25_hits
                .iter()
                .take(k)
                .enumerate()
                .map(|(idx, h)| {
                    let rank = idx + 1;
                    let dense_dist = parsed_semantic
                        .as_ref()
                        .map(|p| distance(self.metric, &p.vector, self.dataset.get(h.id as usize)));
                    self.make_hybrid_hit(
                        h.id,
                        1.0 / (60.0 + rank as f32),
                        None,
                        Some(rank),
                        dense_dist,
                        Some(h.score),
                        trimmed,
                    )
                })
                .collect(),
            "hybrid" => rrf_fuse(&dense_results, &bm25_hits, k)
                .into_iter()
                .map(|f| {
                    self.make_hybrid_hit(
                        f.id,
                        f.rrf_score,
                        f.dense_rank,
                        f.bm25_rank,
                        f.dense_distance,
                        f.bm25_score,
                        trimmed,
                    )
                })
                .collect(),
            _ => unreachable!(),
        };

        // Ensure trace exists and has at most k results.
        let mut trace = match dense_trace_opt {
            Some(mut tr) => {
                tr.results.truncate(k);
                tr
            }
            None => {
                let steps: Vec<TraceStep> = hits
                    .iter()
                    .enumerate()
                    .map(|(idx, h)| TraceStep {
                        step: idx as u32,
                        kind: TraceStepKind::Result,
                        layer: 0,
                        from_node: None,
                        to_node: h.id,
                        distance: h.dense_distance.unwrap_or(0.0),
                        best_distance: hits.first().and_then(|x| x.dense_distance).unwrap_or(0.0),
                        visited_count: bm25_hits.len() as u32,
                    })
                    .collect();
                let results: Vec<SearchResult> = hits
                    .iter()
                    .map(|h| SearchResult {
                        id: h.id,
                        distance: h.dense_distance.unwrap_or(0.0),
                    })
                    .collect();
                SearchTrace {
                    algorithm: "bm25".to_string(),
                    param_label: "k1=1.5, b=0.75".to_string(),
                    distance_evals: bm25_hits.len() as u32,
                    elapsed_us: 0.0,
                    max_layer: 0,
                    entry_node: hits.first().map_or(0, |h| h.id),
                    steps,
                    results,
                }
            }
        };
        if mode == "hybrid" && !hits.is_empty() {
            trace.results = hits
                .iter()
                .map(|h| SearchResult {
                    id: h.id,
                    distance: h.dense_distance.unwrap_or_else(|| {
                        parsed_semantic.as_ref().map_or(0.0, |p| {
                            distance(self.metric, &p.vector, self.dataset.get(h.id as usize))
                        })
                    }),
                })
                .collect();
        }

        let query_coord3d = if let Some(ref parsed) = parsed_semantic {
            parsed.coord3d
        } else if let Some(first) = hits.first() {
            self.pca
                .project_normalized(self.dataset.get(first.id as usize))
        } else {
            [0.0, 0.0, 0.0]
        };

        let (exact_recall_at_10, ground_truth_count) = if let Some(ref parsed) = parsed_semantic {
            let truth: Vec<u32> = match mask.as_deref() {
                Some(m) => self.exact_filtered_truth(&parsed.vector, k, m),
                None => self
                    .brute_force
                    .search(&parsed.vector, k)
                    .into_iter()
                    .map(|r| r.id)
                    .collect(),
            };
            let eval_res: Vec<SearchResult> = hits
                .iter()
                .map(|h| SearchResult {
                    id: h.id,
                    distance: h.dense_distance.unwrap_or(0.0),
                })
                .collect();
            let recall = if truth.is_empty() {
                if eval_res.is_empty() {
                    1.0
                } else {
                    0.0
                }
            } else {
                recall_at_k(&eval_res, &truth, k.min(truth.len()))
            };
            (recall, truth.len())
        } else {
            let gt_count = match mask.as_deref() {
                Some(m) => m.iter().filter(|&&ok| ok).count().min(k),
                None => self.dataset.len().min(k),
            };
            let recall = if hits.is_empty() && gt_count > 0 {
                0.0
            } else {
                1.0
            };
            (recall, gt_count)
        };

        let returned_count = hits.len();
        hits.shrink_to_fit();

        Ok(HybridSearchResponse {
            query_coord3d,
            matched_tokens,
            unknown_tokens,
            retrieval_mode: mode,
            trace,
            exact_recall_at_10,
            returned_count,
            ground_truth_count,
            hits,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_hybrid_hit(
        &self,
        id: u32,
        rrf_score: f32,
        dense_rank: Option<usize>,
        bm25_rank: Option<usize>,
        dense_distance: Option<f32>,
        bm25_score: Option<f32>,
        query_text: &str,
    ) -> HybridSearchHitResponse {
        let (snippet, matched_terms) = self
            .docs
            .get(id as usize)
            .map(|doc| {
                let grounded = extract_grounded_snippet(&doc.abstract_text, query_text);
                (grounded.snippet, grounded.matched_terms)
            })
            .unwrap_or_default();

        HybridSearchHitResponse {
            id,
            rrf_score,
            dense_rank,
            bm25_rank,
            dense_distance,
            bm25_score,
            snippet,
            matched_terms,
        }
    }

    fn topology_inner(&self, algorithm: &str) -> Result<GraphTopology, JsValue> {
        match algorithm.to_ascii_lowercase().as_str() {
            "hnsw" => Ok(self.hnsw.export_topology()),
            "vamana" => Ok(self.vamana.export_topology()),
            "brute_force" | "sq8" | "binary_quant" => Ok(GraphTopology {
                max_layer: 0,
                entry_node: 0,
                node_max_layer: vec![0; self.dataset.len()],
                layer_edges: vec![Vec::new()],
            }),
            other => Err(JsValue::from_str(&format!(
                "topology unavailable for '{other}'"
            ))),
        }
    }
}

fn accumulate_vocab_tokens(
    text: &str,
    weight: f32,
    vocab: &VocabSq8,
    acc: &mut [f32],
    scratch: &mut [f32],
) -> usize {
    let dim = vocab.dim();
    let mut matched = 0usize;
    for tok in tokenize_terms(text) {
        if let Some(word_id) = vocab.word_index(&tok) {
            vocab.decode_into(word_id, scratch);
            let norm = l2_norm_simd(scratch);
            if norm > f32::EPSILON {
                let scale = weight / norm;
                for d in 0..dim {
                    acc[d] += scratch[d] * scale;
                }
                matched += 1;
            }
        }
    }
    matched
}

fn embed_document(doc: &DocText, vocab: &VocabSq8, doc_idx: usize) -> Vec<f32> {
    let dim = vocab.dim();
    let mut acc = vec![0.0f32; dim];
    let mut scratch = vec![0.0f32; dim];

    let matched = accumulate_vocab_tokens(&doc.title, 2.0, vocab, &mut acc, &mut scratch)
        + accumulate_vocab_tokens(&doc.abstract_text, 1.0, vocab, &mut acc, &mut scratch);

    if matched > 0 {
        let norm = l2_norm_simd(&acc);
        if norm > f32::EPSILON {
            let inv = 1.0 / norm;
            for x in &mut acc {
                *x *= inv;
            }
            return acc;
        }
    }

    let combined = format!("{} {}", doc.title, doc.abstract_text);
    trigram_hash_vector(&combined, dim, doc_idx)
}

fn trigram_hash_vector(text: &str, dim: usize, doc_idx: usize) -> Vec<f32> {
    let mut vec = vec![0.0f32; dim];
    let normalized: String = text
        .chars()
        .flat_map(|c| c.to_lowercase())
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect();
    let padded = format!("  {}  ", normalized.trim());
    let chars: Vec<char> = padded.chars().collect();
    for win in chars.windows(3) {
        let mut h: u64 = 0xcbf29ce484222325;
        for &ch in win {
            h ^= u64::from(ch as u32);
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58476d1ce4e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d049bb133111eb);
        h ^= h >> 31;

        let bucket = (h as usize) % dim;
        let sign = if (h >> 63) == 0 { 1.0f32 } else { -1.0f32 };
        vec[bucket] += sign;
    }

    let norm = l2_norm_simd(&vec);
    if norm > f32::EPSILON {
        let inv = 1.0 / norm;
        for x in &mut vec {
            *x *= inv;
        }
    } else {
        vec[doc_idx % dim] = 1.0;
    }
    vec
}

#[cfg(test)]
mod tests {
    use super::*;
    use ann_core::l2_norm_simd;

    #[test]
    fn engine_loads_vbin_and_queries_all_six_algorithms() {
        let ds = VectorDataset::generate_clustered(160, 32, 6, 42);
        let bytes = ds.to_vbin_bytes().expect("vbin bytes");
        let engine = VectorAtlasEngine::new(&bytes, "cosine").expect("construct engine");
        assert_eq!(engine.count(), 160);
        assert_eq!(engine.dim(), 32);
        assert_eq!(engine.metric_name(), "Cosine");

        let q = ds.get(5);
        for (alg, param) in [
            ("brute_force", 1),
            ("hnsw", 32),
            ("vamana", 32),
            ("ivf_pq", 8),
            ("sq8", 40),
            ("binary_quant", 60),
        ] {
            let res = engine.search_inner(alg, q, 10, param).expect(alg);
            assert_eq!(res.len(), 10, "algo={alg}");
            let trace = engine.search_trace_inner(alg, q, 10, param).expect(alg);
            assert_eq!(trace.results.len(), 10, "algo={alg}");
            assert!(!trace.steps.is_empty(), "algo={alg}");
        }

        let race = engine
            .race_vector_inner(q, 10, 32, 32, 8, 40, 60, None)
            .expect("race");
        assert!(race.hnsw.recall >= 0.9);
        assert!(race.vamana.recall >= 0.9);
        assert!(race.sq8.recall >= 0.9);
        assert!(race.binary_quant.recall >= 0.7);
    }

    #[test]
    fn engine_vocab_semantic_search_and_filtered_inline_beats_post() {
        let ds = VectorDataset::generate_clustered(600, 32, 12, 42);
        let bytes = ds.to_vbin_bytes().expect("vbin bytes");
        let mut engine = VectorAtlasEngine::new(&bytes, "cosine").expect("construct engine");

        // Build matching VocabSq8 from a few normalized dataset vectors.
        let mut words = Vec::new();
        let mut flat = Vec::new();
        for (i, label) in ["king", "man", "woman", "queen"].iter().enumerate() {
            words.push((*label).to_string());
            let v = ds.get(i);
            let n = l2_norm_simd(v);
            flat.extend(v.iter().map(|&x| x / n));
        }
        let vocab = VocabSq8::from_vectors(32, words, &flat).expect("vocab");
        let pca = PcaProjection {
            mean: vec![0.0; 32],
            components: vec![vec![1.0; 32], vec![0.5; 32], vec![-0.5; 32]],
            scale: 1.0,
        };
        engine.vocab = Some(vocab);
        engine.pca = pca;

        let sem = engine
            .search_expression_inner("king + queen", "hnsw", 10, 32)
            .expect("search_expression");
        assert_eq!(sem.matched_tokens, vec!["king", "queen"]);
        assert_eq!(sem.trace.results.len(), 10);
        assert!(sem.exact_recall_at_10 >= 0.8);

        // Filtered search at ~8.3% selectivity (cluster 0: i % 12 == 0).
        let allowed: Vec<u8> = (0..600).map(|i| u8::from(i % 12 == 0)).collect();
        let q = ds.get(12);
        let post = engine
            .filtered_search_inner(q, 10, 24, &allowed, false)
            .expect("post filter");
        let inline = engine
            .filtered_search_inner(q, 10, 24, &allowed, true)
            .expect("inline filter");
        assert!(
            inline.exact_recall_at_10 >= post.exact_recall_at_10,
            "inline ({:.3}) should be >= post ({:.3})",
            inline.exact_recall_at_10,
            post.exact_recall_at_10
        );
        assert!(inline.exact_recall_at_10 >= 0.8);
    }

    #[test]
    fn engine_hybrid_bm25_dense_rrf_and_filtered_modes() {
        let ds = VectorDataset::generate_clustered(160, 32, 8, 42);
        let bytes = ds.to_vbin_bytes().expect("vbin bytes");
        let mut engine = VectorAtlasEngine::new(&bytes, "cosine").expect("construct engine");

        let mut words = Vec::new();
        let mut flat = Vec::new();
        for (i, label) in [
            (0usize, "attention"),
            (8, "gpu"),
            (16, "memory"),
            (1, "consensus"),
        ] {
            words.push(label.to_string());
            let v = ds.get(i);
            let n = l2_norm_simd(v);
            flat.extend(v.iter().map(|&x| x / n));
        }
        engine.vocab = Some(VocabSq8::from_vectors(32, words, &flat).expect("vocab"));
        engine.pca = PcaProjection {
            mean: vec![0.0; 32],
            components: vec![vec![1.0; 32], vec![0.5; 32], vec![-0.5; 32]],
            scale: 1.0,
        };

        let docs: Vec<DocText> = (0..160)
            .map(|i| {
                if i == 0 {
                    DocText {
                        title: "FlashAttention GPU Memory Bandwidth".to_string(),
                        abstract_text:
                            "We optimize attention kernels. Tiled SRAM cuts GPU memory bandwidth."
                                .to_string(),
                    }
                } else if i % 8 == 0 {
                    DocText {
                        title: format!("Attention Paper {i}"),
                        abstract_text: "Neural attention model evaluated on cluster benchmarks."
                            .to_string(),
                    }
                } else {
                    DocText {
                        title: format!("Distributed Consensus Protocol {i}"),
                        abstract_text: "Fault-tolerant replication across cloud clusters."
                            .to_string(),
                    }
                }
            })
            .collect();
        let docs_json = serde_json::to_string(&docs).expect("serialize docs");
        let loaded = engine.load_documents(&docs_json).expect("load_documents");
        assert_eq!(loaded, 160);
        assert!(engine.has_documents());
        assert!(engine.bm25_memory_bytes() > 0);

        let hybrid = engine
            .search_hybrid_inner(
                "FlashAttention gpu memory",
                "hnsw",
                10,
                48,
                "hybrid",
                None,
                None,
            )
            .expect("hybrid search");
        assert_eq!(hybrid.retrieval_mode, "hybrid");
        assert_eq!(hybrid.hits.len(), 10);
        assert_eq!(hybrid.hits[0].id, 0);
        assert!(hybrid.hits[0].bm25_rank.is_some());
        assert!(hybrid.hits[0].dense_rank.is_some());
        assert!(hybrid.hits[0].snippet.contains("GPU memory bandwidth"));
        assert!(hybrid.hits[0].matched_terms.contains(&"gpu".to_string()));
        assert_eq!(hybrid.unknown_tokens, vec!["flashattention"]);

        let bm25_only = engine
            .search_hybrid_inner("FlashAttention", "hnsw", 5, 48, "bm25", None, None)
            .expect("bm25 search");
        assert_eq!(bm25_only.hits.len(), 1);
        assert_eq!(bm25_only.hits[0].id, 0);

        let dense_only = engine
            .search_hybrid_inner("attention gpu", "hnsw", 10, 48, "dense", None, None)
            .expect("dense search");
        assert_eq!(dense_only.hits.len(), 10);
        assert!(dense_only.hits.iter().all(|h| h.bm25_rank.is_none()));

        let allowed: Vec<u8> = (0..160).map(|i| u8::from(i % 8 == 0)).collect();
        let filtered = engine
            .search_hybrid_inner(
                "attention",
                "hnsw",
                10,
                32,
                "hybrid",
                Some(&allowed),
                Some("inline"),
            )
            .expect("filtered hybrid");
        assert_eq!(filtered.returned_count, 10);
        assert!(filtered.hits.iter().all(|h| allowed[h.id as usize] == 1));
    }

    #[test]
    fn real_arxiv_1600_hybrid_search_if_present() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let vbin_path = root.join("data").join("arxiv_1600.vbin");
        let meta_path = root.join("data").join("arxiv_1600_meta.json");
        let vocab_path = root.join("data").join("glove100_vocab_sq8.bin");
        if !vbin_path.exists() || !meta_path.exists() || !vocab_path.exists() {
            return;
        }

        #[derive(serde::Deserialize)]
        struct MetaPaper {
            title: String,
            category: String,
            abstract_text: String,
        }
        #[derive(serde::Deserialize)]
        struct ArxivMeta {
            pca: PcaProjection,
            papers: Vec<MetaPaper>,
        }

        let vbin_bytes = std::fs::read(&vbin_path).expect("read arxiv_1600.vbin");
        let mut engine = VectorAtlasEngine::new(&vbin_bytes, "cosine").expect("engine");
        let meta_raw = std::fs::read_to_string(&meta_path).expect("read arxiv_1600_meta.json");
        let meta: ArxivMeta = serde_json::from_str(&meta_raw).expect("parse meta");
        let vocab_bytes = std::fs::read(&vocab_path).expect("read vocab");
        engine.vocab = Some(VocabSq8::from_bytes(&vocab_bytes).expect("vocab"));
        engine.pca = meta.pca;

        let docs_json = serde_json::to_string(
            &meta
                .papers
                .iter()
                .map(|p| DocText {
                    title: p.title.clone(),
                    abstract_text: p.abstract_text.clone(),
                })
                .collect::<Vec<_>>(),
        )
        .expect("serialize docs");
        assert_eq!(engine.load_documents(&docs_json).expect("load_docs"), 1600);

        for q in [
            "FlashAttention GPU memory bandwidth",
            "Sparse Mixture of Experts routing",
            "Diffusion robotic manipulation",
            "Adversarial prompt security attacks",
            "Distributed database consensus",
        ] {
            let res = engine
                .search_hybrid_inner(q, "hnsw", 5, 48, "hybrid", None, None)
                .expect("hybrid query");
            assert!(!res.hits.is_empty(), "empty hits for '{q}'");
            println!("Query: \"{q}\" | matched={:?} | top3:", res.matched_tokens);
            for (rank, hit) in res.hits.iter().take(3).enumerate() {
                let p = &meta.papers[hit.id as usize];
                println!(
                    "  #{} [{}] {} (rrf={:.5}, dense={:?}, bm25={:?}) | snippet: {}",
                    rank + 1,
                    p.category,
                    p.title,
                    hit.rrf_score,
                    hit.dense_rank,
                    hit.bm25_rank,
                    hit.snippet
                );
            }
        }
    }

    fn build_test_vocab(dim: usize) -> VocabSq8 {
        let words = vec![
            "attention".to_string(),
            "gpu".to_string(),
            "memory".to_string(),
            "consensus".to_string(),
            "distributed".to_string(),
            "neural".to_string(),
        ];
        let mut flat = vec![0.0f32; words.len() * dim];
        for (i, row) in flat.chunks_exact_mut(dim).enumerate() {
            for (d, val) in row.iter_mut().enumerate() {
                *val = if (d % words.len()) == i { 1.0 } else { 0.05 };
            }
            let norm = l2_norm_simd(row);
            for x in row.iter_mut() {
                *x /= norm;
            }
        }
        VocabSq8::from_vectors(dim, words, &flat).expect("test vocab")
    }

    #[test]
    fn from_documents_tiny_5doc_corpus_and_oov_trigram_fallback() {
        let vocab_bytes = build_test_vocab(100).to_bytes();
        let docs = vec![
            DocText {
                title: "FlashAttention GPU Memory".to_string(),
                abstract_text: "Attention kernels optimize GPU memory bandwidth.".to_string(),
            },
            DocText {
                title: "Neural Attention Scaling".to_string(),
                abstract_text: "Neural attention models scale with GPU compute.".to_string(),
            },
            DocText {
                title: "Distributed Consensus Protocols".to_string(),
                abstract_text: "Distributed fault tolerant consensus in clusters.".to_string(),
            },
            DocText {
                title: "Zqxwvy OOV Document One".to_string(),
                abstract_text: "Klmnpqrst uvxyz completely out of vocabulary text.".to_string(),
            },
            DocText {
                title: "Zqxwvy OOV Document Two".to_string(),
                abstract_text: "Klmnpqrst uvxyz similar out of vocabulary text.".to_string(),
            },
        ];
        let docs_json = serde_json::to_string(&docs).expect("serialize 5 docs");

        let engine =
            VectorAtlasEngine::from_documents_inner(&docs_json, &vocab_bytes, Metric::Cosine)
                .expect("from_documents 5 docs");
        assert_eq!(engine.count(), 5);
        assert_eq!(engine.dim(), 100);
        assert!(engine.has_vocab());
        assert!(engine.has_documents());

        // Every document vector (including OOV docs 3 and 4) must be unit-normalized and non-zero.
        for i in 0..5 {
            let norm = l2_norm_simd(engine.dataset.get(i));
            assert!((norm - 1.0).abs() < 1e-4, "doc {i} norm={norm}");
        }

        // Hybrid search works immediately on the custom corpus.
        let hybrid = engine
            .search_hybrid_inner("gpu memory attention", "hnsw", 5, 16, "hybrid", None, None)
            .expect("hybrid on custom docs");
        assert_eq!(hybrid.hits.len(), 5);
        assert_eq!(hybrid.hits[0].id, 0);

        // explain_bm25 returns descending per-term breakdown.
        let breakdown = engine
            .explain_bm25_inner("gpu memory attention", 0)
            .expect("explain_bm25");
        assert_eq!(breakdown.len(), 3);
        for w in breakdown.windows(2) {
            assert!(w[0].score >= w[1].score);
        }

        // export_vbin roundtrips cleanly.
        let vbin = engine.export_vbin();
        let decoded = VectorDataset::from_vbin_bytes(&vbin).expect("roundtrip vbin");
        assert_eq!(decoded.len(), 5);
        assert_eq!(decoded.dim, 100);

        // find_similar excludes source doc_id and computes exact recall.
        for alg in [
            "brute_force",
            "hnsw",
            "vamana",
            "ivf_pq",
            "sq8",
            "binary_quant",
        ] {
            let sim = engine.find_similar_inner(0, alg, 4, 16).expect(alg);
            assert_eq!(sim.source_id, 0);
            assert_eq!(sim.hits.len(), 4, "algo={alg}");
            assert!(
                sim.hits.iter().all(|h| h.id != 0),
                "algo={alg} returned self"
            );
            assert_eq!(sim.hits[0].rank, 1);
            assert!(sim.exact_recall_at_10 >= 0.5, "algo={alg}");
        }

        // run_single_algo_bench works across all 6 algorithms on tiny corpus.
        for (alg, param) in [
            ("brute_force", 1),
            ("hnsw", 16),
            ("vamana", 16),
            ("ivf_pq", 2),
            ("sq8", 10),
            ("binary_quant", 10),
        ] {
            let bench = engine
                .run_single_algo_bench_inner(alg, param, 5)
                .expect(alg);
            assert_eq!(bench.algorithm, alg);
            assert_eq!(bench.queries_run, 5);
            assert!(bench.memory_bytes > 0);
            assert!(bench.avg_distance_evals > 0.0);
            assert!(!bench.param_label.is_empty());
            assert!((0.0..=1.0).contains(&bench.recall_at_10));
        }
    }

    #[test]
    fn from_documents_handles_single_doc_and_validation_errors() {
        let vocab_bytes = build_test_vocab(100).to_bytes();

        // Empty array rejected cleanly.
        assert!(
            VectorAtlasEngine::from_documents_inner("[]", &vocab_bytes, Metric::Cosine).is_err()
        );

        // > 5000 docs rejected cleanly.
        let too_many: Vec<DocText> = (0..5001)
            .map(|i| DocText {
                title: format!("Doc {i}"),
                abstract_text: "attention gpu".to_string(),
            })
            .collect();
        let too_many_json = serde_json::to_string(&too_many).expect("serialize");
        assert!(VectorAtlasEngine::from_documents_inner(
            &too_many_json,
            &vocab_bytes,
            Metric::Cosine
        )
        .is_err());

        // Single-doc corpus works safely across all 6 indexes and methods.
        let single_json = r#"[{"title":"Solo GPU","abstract_text":"Memory bandwidth"}]"#;
        let single =
            VectorAtlasEngine::from_documents_inner(single_json, &vocab_bytes, Metric::Cosine)
                .expect("1-doc corpus");
        assert_eq!(single.count(), 1);
        let sim = single
            .find_similar_inner(0, "hnsw", 5, 16)
            .expect("find_similar 1 doc");
        assert!(sim.hits.is_empty());
        assert!((sim.exact_recall_at_10 - 1.0).abs() < 1e-9);
        let bench = single
            .run_single_algo_bench_inner("ivf_pq", 4, 10)
            .expect("bench 1 doc");
        assert_eq!(bench.queries_run, 1);
        assert!((bench.recall_at_10 - 1.0).abs() < 1e-9);
    }
}
