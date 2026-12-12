use ann_core::{
    recall_at_k, AnnIndex, BruteForceIndex, GraphTopology, IndexStats, Metric, SearchResult,
    SearchTrace, VectorDataset,
};
use ann_hnsw::{HnswConfig, HnswIndex};
use ann_ivfpq::{IvfPqConfig, IvfPqIndex};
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

/// Browser-side WASM engine wrapping Brute-Force, HNSW, IVF-PQ, and Vamana indices.
#[wasm_bindgen]
pub struct VectorAtlasEngine {
    dataset: VectorDataset,
    metric: Metric,
    brute_force: BruteForceIndex,
    hnsw: HnswIndex,
    ivf_pq: IvfPqIndex,
    vamana: VamanaIndex,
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
        let ivf_pq = IvfPqIndex::build(
            &dataset,
            parsed_metric,
            IvfPqConfig {
                nlist: (n / 32).clamp(4, 64),
                m_subspaces: dataset.dim.clamp(1, 20),
                nbits: 8,
                nprobe: 8,
                kmeans_iters: 15,
                rerank_top: 0,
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

        Ok(Self {
            dataset,
            metric: parsed_metric,
            brute_force,
            hnsw,
            ivf_pq,
            vamana,
        })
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

    /// Searches using `algorithm` (`"brute_force" | "hnsw" | "ivf_pq" | "vamana"`).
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
        if query_id >= self.dataset.len() {
            return Err(JsValue::from_str(&format!(
                "query_id {query_id} out of bounds (count={})",
                self.dataset.len()
            )));
        }
        let query = self.dataset.get(query_id);
        let trace = self.search_trace_inner(algorithm, query, k, param)?;
        to_js(&trace)
    }

    /// Returns exact brute-force top-k results for a raw query vector.
    pub fn exact_top_k(&self, query: &[f32], k: usize) -> Result<JsValue, JsValue> {
        self.validate_query(query)?;
        to_js(&self.brute_force.search(query, k))
    }

    /// Returns exact brute-force top-k results for a dataset vector ID.
    pub fn exact_top_k_id(&self, query_id: usize, k: usize) -> Result<JsValue, JsValue> {
        if query_id >= self.dataset.len() {
            return Err(JsValue::from_str(&format!(
                "query_id {query_id} out of bounds (count={})",
                self.dataset.len()
            )));
        }
        let query = self.dataset.get(query_id);
        to_js(&self.brute_force.search(query, k))
    }

    /// Computes exact Recall@k for `predicted_ids` against brute-force ground truth on `query_id`.
    pub fn recall_at_k_for_id(
        &self,
        query_id: usize,
        predicted_ids: &[u32],
        k: usize,
    ) -> Result<f64, JsValue> {
        if query_id >= self.dataset.len() {
            return Err(JsValue::from_str(&format!(
                "query_id {query_id} out of bounds (count={})",
                self.dataset.len()
            )));
        }
        let truth: Vec<u32> = self
            .brute_force
            .search(self.dataset.get(query_id), k)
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

    /// Returns index statistics for all 4 loaded indices.
    pub fn index_stats(&self) -> Result<JsValue, JsValue> {
        let stats: Vec<IndexStats> = vec![
            self.brute_force.stats(),
            self.hnsw.stats(),
            self.ivf_pq.stats(),
            self.vamana.stats(),
        ];
        to_js(&stats)
    }
}

impl VectorAtlasEngine {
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
        match algorithm.to_ascii_lowercase().as_str() {
            "brute_force" => Ok(self.brute_force.search(query, k)),
            "hnsw" => Ok(self.hnsw.search_with_ef(query, k, param.max(1))),
            "ivf_pq" => Ok(self.ivf_pq.search_with_nprobe(query, k, param.max(1))),
            "vamana" => Ok(self.vamana.search_with_l(query, k, param.max(1))),
            other => Err(JsValue::from_str(&format!(
                "unknown algorithm '{other}': expected brute_force, hnsw, ivf_pq, or vamana"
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
        match algorithm.to_ascii_lowercase().as_str() {
            "brute_force" => Ok(self.brute_force.search_with_trace(query, k).1),
            "hnsw" => Ok(self.hnsw.search_with_ef_trace(query, k, param.max(1)).1),
            "ivf_pq" => Ok(self
                .ivf_pq
                .search_with_nprobe_trace(query, k, param.max(1))
                .1),
            "vamana" => Ok(self.vamana.search_with_l_trace(query, k, param.max(1)).1),
            other => Err(JsValue::from_str(&format!(
                "unknown algorithm '{other}': expected brute_force, hnsw, ivf_pq, or vamana"
            ))),
        }
    }

    fn topology_inner(&self, algorithm: &str) -> Result<GraphTopology, JsValue> {
        match algorithm.to_ascii_lowercase().as_str() {
            "hnsw" => Ok(self.hnsw.export_topology()),
            "vamana" => Ok(self.vamana.export_topology()),
            "brute_force" => Ok(GraphTopology {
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

    #[test]
    fn engine_loads_vbin_and_queries_all_four_algorithms() {
        let ds = VectorDataset::generate_clustered(120, 32, 6, 42);
        let bytes = ds.to_vbin_bytes().expect("vbin bytes");
        let engine = VectorAtlasEngine::new(&bytes, "cosine").expect("construct engine");
        assert_eq!(engine.count(), 120);
        assert_eq!(engine.dim(), 32);
        assert_eq!(engine.metric_name(), "Cosine");

        let q = ds.get(5);
        for (alg, param) in [
            ("brute_force", 1),
            ("hnsw", 32),
            ("ivf_pq", 8),
            ("vamana", 32),
        ] {
            let res = engine.search_inner(alg, q, 10, param).expect(alg);
            assert_eq!(res.len(), 10);
            let trace = engine.search_trace_inner(alg, q, 10, param).expect(alg);
            assert_eq!(trace.results.len(), 10);
            assert!(!trace.steps.is_empty());
        }

        let hnsw_topo = engine.topology_inner("hnsw").expect("hnsw topology");
        assert_eq!(hnsw_topo.node_max_layer.len(), 120);
        let vamana_topo = engine.topology_inner("vamana").expect("vamana topology");
        assert_eq!(vamana_topo.max_layer, 0);

        let truth: Vec<u32> = engine
            .brute_force
            .search(q, 10)
            .into_iter()
            .map(|r| r.id)
            .collect();
        let hnsw_res = engine.search_inner("hnsw", q, 10, 48).expect("hnsw");
        assert!(recall_at_k(&hnsw_res, &truth, 10) >= 0.9);
    }
}
