use ann_core::{
    distance, recall_at_k, AnnIndex, BruteForceIndex, GraphTopology, IndexStats, Metric,
    PcaProjection, SearchResult, SearchTrace, VectorDataset, VocabSq8, VoronoiCentroid,
};
use ann_hnsw::{HnswConfig, HnswIndex};
use ann_ivfpq::{IvfPqConfig, IvfPqIndex};
use ann_quant::{BinaryQuantConfig, BinaryQuantIndex, Sq8Config, Sq8Index};
use ann_vamana::{VamanaConfig, VamanaIndex};
use serde::Serialize;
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

struct SemanticMeta {
    coord3d: [f32; 3],
    matched_tokens: Vec<String>,
    unknown_tokens: Vec<String>,
    expression: String,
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

        let brute_force = BruteForceIndex::build(&dataset, parsed_metric);
        let hnsw = HnswIndex::build(
            &dataset,
            parsed_metric,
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
            parsed_metric,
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
            parsed_metric,
            IvfPqConfig {
                nlist: (n / 125).clamp(4, 24),
                m_subspaces: dataset.dim.clamp(1, 20),
                nbits: 8,
                nprobe: 4,
                kmeans_iters: 15,
                rerank_top: 0,
                seed: 42,
            },
        );
        let sq8 = Sq8Index::build(
            &dataset,
            parsed_metric,
            Sq8Config {
                oversample_factor: 4,
                store_raw: false,
            },
        );
        let binary_quant = BinaryQuantIndex::build(
            &dataset,
            parsed_metric,
            BinaryQuantConfig {
                rescore_k: 64,
                store_raw: false,
            },
        );

        Ok(Self {
            dataset,
            metric: parsed_metric,
            brute_force,
            hnsw,
            vamana,
            ivf_pq,
            sq8,
            binary_quant,
            vocab: None,
            pca: PcaProjection::default(),
        })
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
}

impl VectorAtlasEngine {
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

        // Exact filtered brute-force ground truth.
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
        let truth: Vec<u32> = exact_candidates
            .into_iter()
            .take(k)
            .map(|(_, id)| id)
            .collect();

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
}
