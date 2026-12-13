use std::path::{Path, PathBuf};
use std::time::Instant;

use ann_core::{
    compute_ground_truth, recall_at_k, AnnIndex, BenchmarkSuite, BruteForceIndex, GraphTopology,
    Metric, PcaProjection, SweepPoint, VectorDataset, VoronoiCentroid,
};
use ann_hnsw::{HnswBuildStage, HnswConfig, HnswIndex};
use ann_ivfpq::{IvfPqConfig, IvfPqIndex};
use ann_quant::{BinaryQuantConfig, BinaryQuantIndex, Sq8Config, Sq8Index};
use ann_vamana::{VamanaConfig, VamanaIndex, VamanaPruneDiff};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
struct CliArgs {
    dataset: Option<PathBuf>,
    dataset_3d: Option<PathBuf>,
    meta_3d: Option<PathBuf>,
    arxiv_vbin: Option<PathBuf>,
    arxiv_meta: Option<PathBuf>,
    vocab: Option<PathBuf>,
    queries: usize,
    metric: Metric,
    verify: bool,
    export_dir: Option<PathBuf>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            dataset: None,
            dataset_3d: None,
            meta_3d: None,
            arxiv_vbin: None,
            arxiv_meta: None,
            vocab: None,
            queries: 1000,
            metric: Metric::Cosine,
            verify: false,
            export_dir: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Meta3DInput {
    name: String,
    dim: usize,
    metric: String,
    count: usize,
    labels: Vec<String>,
    coords3d: Vec<[f32; 3]>,
    clusters: Vec<usize>,
    #[serde(default)]
    cluster_names: Vec<String>,
    #[serde(default)]
    pca: PcaProjection,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Dataset3DOutput {
    name: String,
    dim: usize,
    metric: String,
    count: usize,
    labels: Vec<String>,
    coords3d: Vec<[f32; 3]>,
    clusters: Vec<usize>,
    cluster_names: Vec<String>,
    pca: PcaProjection,
    topology: GraphTopology,
    voronoi: Vec<VoronoiCentroid>,
    vamana_prune_diff: VamanaPruneDiff,
    hnsw_build_stages: Vec<HnswBuildStage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ArxivPaperMeta {
    id: usize,
    arxiv_id: String,
    title: String,
    authors: Vec<String>,
    year: u16,
    category: String,
    category_name: String,
    cluster: usize,
    abstract_text: String,
    url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ArxivMetaInput {
    name: String,
    dim: usize,
    metric: String,
    count: usize,
    labels: Vec<String>,
    coords3d: Vec<[f32; 3]>,
    clusters: Vec<usize>,
    cluster_names: Vec<String>,
    pca: PcaProjection,
    papers: Vec<ArxivPaperMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Arxiv3DOutput {
    name: String,
    dim: usize,
    metric: String,
    count: usize,
    labels: Vec<String>,
    papers: Vec<ArxivPaperMeta>,
    coords3d: Vec<[f32; 3]>,
    clusters: Vec<usize>,
    cluster_names: Vec<String>,
    pca: PcaProjection,
    topology: GraphTopology,
    voronoi: Vec<VoronoiCentroid>,
    vamana_prune_diff: VamanaPruneDiff,
    hnsw_build_stages: Vec<HnswBuildStage>,
}

struct BenchContext<'a> {
    queries: &'a [Vec<f32>],
    ground_truth: &'a [Vec<u32>],
    k: usize,
}

fn parse_metric(s: &str) -> Result<Metric, String> {
    match s.to_ascii_lowercase().as_str() {
        "l2" => Ok(Metric::L2),
        "cosine" => Ok(Metric::Cosine),
        "dot" => Ok(Metric::Dot),
        other => Err(format!(
            "unknown metric '{other}' (expected l2, cosine, dot)"
        )),
    }
}

fn parse_args<I>(args: I) -> Result<CliArgs, String>
where
    I: IntoIterator<Item = String>,
{
    let mut cfg = CliArgs::default();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--dataset" => {
                let p = iter.next().ok_or("--dataset requires a path")?;
                cfg.dataset = Some(PathBuf::from(p));
            }
            "--dataset-3d" => {
                let p = iter.next().ok_or("--dataset-3d requires a path")?;
                cfg.dataset_3d = Some(PathBuf::from(p));
            }
            "--meta-3d" => {
                let p = iter.next().ok_or("--meta-3d requires a path")?;
                cfg.meta_3d = Some(PathBuf::from(p));
            }
            "--arxiv-vbin" => {
                let p = iter.next().ok_or("--arxiv-vbin requires a path")?;
                cfg.arxiv_vbin = Some(PathBuf::from(p));
            }
            "--arxiv-meta" => {
                let p = iter.next().ok_or("--arxiv-meta requires a path")?;
                cfg.arxiv_meta = Some(PathBuf::from(p));
            }
            "--vocab" => {
                let p = iter.next().ok_or("--vocab requires a path")?;
                cfg.vocab = Some(PathBuf::from(p));
            }
            "--queries" => {
                let v = iter.next().ok_or("--queries requires an integer")?;
                cfg.queries = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --queries: {e}"))?;
            }
            "--metric" => {
                let v = iter.next().ok_or("--metric requires l2|cosine|dot")?;
                cfg.metric = parse_metric(&v)?;
            }
            "--verify" => cfg.verify = true,
            "--export-dir" => {
                let p = iter.next().ok_or("--export-dir requires a directory")?;
                cfg.export_dir = Some(PathBuf::from(p));
            }
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(cfg)
}

fn print_help() {
    println!(
        "ann-bench — Vector Atlas benchmark & verification CLI\n\
         Options:\n  \
           --dataset <vbin>      Path to .vbin dataset (default: synthetic 1000x64)\n  \
           --dataset-3d <vbin>   Path to .vbin 3D explorer dataset\n  \
           --meta-3d <json>      Path to 3D PCA/cluster metadata JSON\n  \
           --arxiv-vbin <vbin>   Path to ArXiv .vbin dataset (exports arxiv-3d.json)\n  \
           --arxiv-meta <json>   Path to ArXiv metadata JSON\n  \
           --vocab <bin>         Path to VQB1 SQ8 vocabulary binary\n  \
           --queries <n>         Number of held-out query vectors (default: 1000)\n  \
           --metric <m>          Metric: l2 | cosine | dot (default: cosine)\n  \
           --verify              Run oracle recall & sweep monotonicity assertions\n  \
           --export-dir <dir>    Export benchmarks.json, dataset-3d.json, and data binaries"
    );
}

/// Splits `dataset` into a base index dataset and held-out query vectors.
fn split_base_and_queries(
    dataset: &VectorDataset,
    requested_queries: usize,
) -> (VectorDataset, Vec<Vec<f32>>) {
    let n = dataset.len();
    let q_count = requested_queries.min(n / 4).max(1);
    let base_n = n - q_count;

    let split_float = base_n * dataset.dim;
    let base_data = dataset.data[..split_float].to_vec();
    let base_labels = if dataset.labels.is_empty() {
        Vec::new()
    } else {
        dataset.labels[..base_n].to_vec()
    };
    let base =
        VectorDataset::new(dataset.dim, base_data, base_labels).expect("valid base dataset split");

    let queries = (base_n..n).map(|id| dataset.get(id).to_vec()).collect();
    (base, queries)
}

#[allow(clippy::too_many_arguments)]
fn measure_sweep_point<F, G>(
    algorithm: &str,
    param_name: &str,
    param_value: f64,
    memory_bytes: usize,
    build_time_ms: f64,
    ctx: &BenchContext<'_>,
    search_fn: F,
    trace_fn: G,
) -> SweepPoint
where
    F: Fn(&[f32], usize) -> Vec<ann_core::SearchResult>,
    G: Fn(&[f32], usize) -> (Vec<ann_core::SearchResult>, ann_core::SearchTrace),
{
    let start = Instant::now();
    let mut recall_sum = 0.0f64;
    for (q, gt) in ctx.queries.iter().zip(ctx.ground_truth.iter()) {
        let res = search_fn(q, ctx.k);
        recall_sum += recall_at_k(&res, gt, ctx.k);
    }
    let elapsed_s = start.elapsed().as_secs_f64().max(1e-9);

    let mut evals_sum = 0.0f64;
    for q in ctx.queries {
        let (_, trace) = trace_fn(q, ctx.k);
        evals_sum += f64::from(trace.distance_evals);
    }

    let q_count = ctx.queries.len().max(1) as f64;
    let qps = q_count / elapsed_s;
    let avg_latency_ms = (elapsed_s * 1000.0) / q_count;

    SweepPoint {
        algorithm: algorithm.to_string(),
        param_name: param_name.to_string(),
        param_value,
        recall_at_10: recall_sum / q_count,
        qps,
        avg_latency_ms,
        avg_distance_evals: evals_sum / q_count,
        memory_bytes,
        build_time_ms,
    }
}

fn assert_monotonic(points: &[SweepPoint], algo: &str) {
    for w in points.windows(2) {
        assert!(
            w[1].recall_at_10 + 1e-6 >= w[0].recall_at_10,
            "{algo} recall must be monotonically non-decreasing: {}={} ({:.4}) -> {}={} ({:.4})",
            w[0].param_name,
            w[0].param_value,
            w[0].recall_at_10,
            w[1].param_name,
            w[1].param_value,
            w[1].recall_at_10
        );
    }
}

fn run_suite(dataset: &VectorDataset, dataset_name: &str, cfg: &CliArgs) -> BenchmarkSuite {
    let (base, queries) = split_base_and_queries(dataset, cfg.queries);
    let bf = BruteForceIndex::build(&base, cfg.metric);
    let ground_truth = compute_ground_truth(&bf, &queries, 10);
    let ctx = BenchContext {
        queries: &queries,
        ground_truth: &ground_truth,
        k: 10,
    };

    let mut points = Vec::new();

    // 1. Brute-Force exact baseline
    let bf_point = measure_sweep_point(
        "brute_force",
        "exact",
        1.0,
        bf.memory_bytes(),
        bf.build_time_ms(),
        &ctx,
        |q, k| bf.search(q, k),
        |q, k| bf.search_with_trace(q, k),
    );
    if cfg.verify {
        assert!(
            (bf_point.recall_at_10 - 1.0).abs() < 1e-9,
            "brute_force Recall@10 must be 1.0, got {}",
            bf_point.recall_at_10
        );
    }
    points.push(bf_point);

    // 2. HNSW sweep
    let hnsw_cfg = HnswConfig {
        m: 16,
        m_max0: 32,
        ef_construction: 128,
        ef_search: 64,
        seed: 42,
    };
    let hnsw = HnswIndex::build(&base, cfg.metric, hnsw_cfg);
    let mut hnsw_points = Vec::new();
    for &ef in &[16usize, 32, 64, 128, 256] {
        hnsw_points.push(measure_sweep_point(
            "hnsw",
            "ef_search",
            ef as f64,
            hnsw.memory_bytes(),
            hnsw.build_time_ms(),
            &ctx,
            |q, k| hnsw.search_with_ef(q, k, ef),
            |q, k| hnsw.search_with_ef_trace(q, k, ef),
        ));
    }
    if cfg.verify {
        assert_monotonic(&hnsw_points, "hnsw");
        let max_recall = hnsw_points
            .iter()
            .map(|p| p.recall_at_10)
            .fold(0.0f64, f64::max);
        assert!(
            max_recall >= 0.90,
            "hnsw max Recall@10 too low: {max_recall:.4}"
        );
    }
    points.extend(hnsw_points);

    // 3. Vamana sweep
    let vamana_cfg = VamanaConfig {
        r_max_degree: 32,
        l_build: 64,
        l_search: 64,
        alpha: 1.2,
        seed: 42,
    };
    let vamana = VamanaIndex::build(&base, cfg.metric, vamana_cfg);
    let mut vamana_points = Vec::new();
    for &l_search in &[16usize, 32, 64, 128, 256] {
        vamana_points.push(measure_sweep_point(
            "vamana",
            "l_search",
            l_search as f64,
            vamana.memory_bytes(),
            vamana.build_time_ms(),
            &ctx,
            |q, k| vamana.search_with_l(q, k, l_search),
            |q, k| vamana.search_with_l_trace(q, k, l_search),
        ));
    }
    if cfg.verify {
        assert_monotonic(&vamana_points, "vamana");
        let max_recall = vamana_points
            .iter()
            .map(|p| p.recall_at_10)
            .fold(0.0f64, f64::max);
        assert!(
            max_recall >= 0.85,
            "vamana max Recall@10 too low: {max_recall:.4}"
        );
    }
    points.extend(vamana_points);

    // 4. IVF-PQ sweep
    let nlist = (base.len() / 128).clamp(8, 128);
    let m_subspaces = if base.dim >= 20 { 20 } else { base.dim.max(1) };
    let ivf_cfg = IvfPqConfig {
        nlist,
        m_subspaces,
        nbits: 8,
        nprobe: 8,
        kmeans_iters: 20,
        rerank_top: 0,
        seed: 42,
    };
    let ivf = IvfPqIndex::build(&base, cfg.metric, ivf_cfg);
    let mut ivf_points = Vec::new();
    for &nprobe in &[1usize, 4, 8, 16, 32, 64] {
        if nprobe > ivf.num_lists() {
            continue;
        }
        ivf_points.push(measure_sweep_point(
            "ivf_pq",
            "nprobe",
            nprobe as f64,
            ivf.memory_bytes(),
            ivf.build_time_ms(),
            &ctx,
            |q, k| ivf.search_with_nprobe(q, k, nprobe),
            |q, k| ivf.search_with_nprobe_trace(q, k, nprobe),
        ));
    }
    if cfg.verify {
        assert_monotonic(&ivf_points, "ivf_pq");
        if base.len() >= 2000 {
            assert!(
                ivf.memory_bytes() < bf.memory_bytes(),
                "ivf_pq memory ({}) must be smaller than brute_force ({})",
                ivf.memory_bytes(),
                bf.memory_bytes()
            );
        }
    }
    points.extend(ivf_points);

    // 5. SQ8 (Int8) sweep (store_raw: false for ~4x compressed index memory, external rescore)
    let sq8_cfg = Sq8Config {
        oversample_factor: 4,
        store_raw: false,
    };
    let sq8 = Sq8Index::build(&base, cfg.metric, sq8_cfg);
    let mut sq8_points = Vec::new();
    for &oversample in &[1usize, 2, 4, 8] {
        let rescore_k = ctx.k * oversample;
        sq8_points.push(measure_sweep_point(
            "sq8",
            "rescore_k",
            rescore_k as f64,
            sq8.compressed_memory_bytes(),
            sq8.build_time_ms(),
            &ctx,
            |q, k| sq8.search_with_oversample(q, k, oversample, Some(base.data.as_slice())),
            |q, k| sq8.search_with_rescore_trace(q, k, k * oversample, Some(base.data.as_slice())),
        ));
    }
    if cfg.verify {
        assert_monotonic(&sq8_points, "sq8");
        let max_recall = sq8_points
            .iter()
            .map(|p| p.recall_at_10)
            .fold(0.0f64, f64::max);
        assert!(
            max_recall >= 0.90,
            "sq8 max Recall@10 too low: {max_recall:.4}"
        );
        if base.len() >= 1000 {
            assert!(
                sq8.compressed_memory_bytes() * 3 < bf.memory_bytes(),
                "sq8 compressed memory ({}) should be >=3x smaller than brute_force ({})",
                sq8.compressed_memory_bytes(),
                bf.memory_bytes()
            );
        }
    }
    points.extend(sq8_points);

    // 6. Binary 1-bit Quantization sweep (store_raw: false for ~25x compressed memory)
    let bq_cfg = BinaryQuantConfig {
        rescore_k: 64,
        store_raw: false,
    };
    let bq = BinaryQuantIndex::build(&base, cfg.metric, bq_cfg);
    let mut bq_points = Vec::new();
    for &rescore_k in &[0usize, 20, 64, 128, 256] {
        bq_points.push(measure_sweep_point(
            "binary_quant",
            "rescore_k",
            rescore_k as f64,
            bq.compressed_memory_bytes(),
            bq.build_time_ms(),
            &ctx,
            |q, k| bq.search_with_rescore(q, k, rescore_k, Some(base.data.as_slice())),
            |q, k| bq.search_with_rescore_trace(q, k, rescore_k, Some(base.data.as_slice())),
        ));
    }
    if cfg.verify {
        assert_monotonic(&bq_points, "binary_quant");
        let max_recall = bq_points
            .iter()
            .map(|p| p.recall_at_10)
            .fold(0.0f64, f64::max);
        assert!(
            max_recall >= 0.70,
            "binary_quant max Recall@10 too low: {max_recall:.4}"
        );
        if base.len() >= 1000 {
            assert!(
                bq.compressed_memory_bytes() * 16 < bf.memory_bytes(),
                "binary_quant compressed memory ({}) should be >=16x smaller than brute_force ({})",
                bq.compressed_memory_bytes(),
                bf.memory_bytes()
            );
        }
    }
    points.extend(bq_points);

    let hardware = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
    BenchmarkSuite {
        dataset_name: dataset_name.to_string(),
        num_vectors: base.len(),
        num_queries: queries.len(),
        dim: base.dim,
        metric: format!("{:?}", cfg.metric),
        hardware,
        generated_at: "2026-12-13T00:00:00Z".to_string(),
        points,
    }
}

fn build_voronoi_centroids(
    ivf: &IvfPqIndex,
    pca: &PcaProjection,
    coords3d: &[[f32; 3]],
) -> Vec<VoronoiCentroid> {
    let (flat_centroids, nlist, dim) = ivf.coarse_centroids();
    let mut out = Vec::with_capacity(nlist);

    for list_id in 0..nlist {
        let centroid = &flat_centroids[list_id * dim..(list_id + 1) * dim];
        let coord3d = pca.project_normalized(centroid);
        let members = ivf.list_members(list_id);

        let mut dists: Vec<f32> = members
            .iter()
            .filter_map(|&id| coords3d.get(id as usize))
            .map(|p| {
                let dx = p[0] - coord3d[0];
                let dy = p[1] - coord3d[1];
                let dz = p[2] - coord3d[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
            .collect();

        let radius = if dists.is_empty() {
            0.75
        } else {
            dists.sort_by(f32::total_cmp);
            let idx80 = ((dists.len() as f32) * 0.80).floor() as usize;
            dists[idx80.min(dists.len() - 1)].clamp(0.35, 4.5)
        };

        out.push(VoronoiCentroid {
            id: list_id as u32,
            coord3d,
            radius,
            member_count: members.len() as u32,
        });
    }

    out
}

struct Built3DArtifacts {
    topology: GraphTopology,
    voronoi: Vec<VoronoiCentroid>,
    vamana_prune_diff: VamanaPruneDiff,
    hnsw_build_stages: Vec<HnswBuildStage>,
}

fn build_3d_artifacts(
    ds_3d: &VectorDataset,
    pca: &PcaProjection,
    coords3d: &[[f32; 3]],
    nlist: usize,
    max_visual_edges: usize,
) -> Built3DArtifacts {
    let (hnsw_3d, hnsw_build_stages) = HnswIndex::build_with_snapshots(
        ds_3d,
        Metric::Cosine,
        HnswConfig {
            m: 12,
            m_max0: 24,
            ef_construction: 100,
            ef_search: 48,
            seed: 42,
        },
        6,
    );
    let topology = hnsw_3d.export_topology();

    let (_, vamana_prune_diff) = VamanaIndex::build_with_prune_diff(
        ds_3d,
        Metric::Cosine,
        VamanaConfig {
            r_max_degree: 24,
            l_build: 48,
            l_search: 48,
            alpha: 1.2,
            seed: 42,
        },
        max_visual_edges,
    );

    let ivf_3d = IvfPqIndex::build(
        ds_3d,
        Metric::Cosine,
        IvfPqConfig {
            nlist,
            m_subspaces: ds_3d.dim.clamp(1, 20),
            nbits: 8,
            nprobe: 4,
            kmeans_iters: 15,
            rerank_top: 0,
            seed: 42,
        },
    );

    let voronoi = build_voronoi_centroids(&ivf_3d, pca, coords3d);

    Built3DArtifacts {
        topology,
        voronoi,
        vamana_prune_diff,
        hnsw_build_stages,
    }
}

#[allow(clippy::too_many_arguments)]
fn export_outputs(
    export_dir: &Path,
    suite: Option<&BenchmarkSuite>,
    dataset_3d_path: Option<&Path>,
    meta_3d_path: Option<&Path>,
    arxiv_vbin_path: Option<&Path>,
    arxiv_meta_path: Option<&Path>,
    vocab_path: Option<&Path>,
) -> Result<(), String> {
    std::fs::create_dir_all(export_dir).map_err(|e| format!("create_dir_all failed: {e}"))?;

    if let Some(suite) = suite {
        let bench_path = export_dir.join("benchmarks.json");
        let bench_json = serde_json::to_string_pretty(suite)
            .map_err(|e| format!("serialize benchmarks.json failed: {e}"))?;
        std::fs::write(&bench_path, bench_json)
            .map_err(|e| format!("write {} failed: {e}", bench_path.display()))?;
        println!("Exported {}", bench_path.display());
    }

    if let Some(ds3d_src) = dataset_3d_path {
        let ds_3d = VectorDataset::load_vbin(ds3d_src)
            .map_err(|e| format!("load {} failed: {e}", ds3d_src.display()))?;
        let meta_path = meta_3d_path.ok_or("--meta-3d is required when --dataset-3d is given")?;
        let raw = std::fs::read_to_string(meta_path)
            .map_err(|e| format!("read {} failed: {e}", meta_path.display()))?;
        let meta: Meta3DInput = serde_json::from_str(&raw)
            .map_err(|e| format!("parse {} failed: {e}", meta_path.display()))?;

        if meta.count != ds_3d.len() {
            return Err(format!(
                "meta-3d count ({}) does not match dataset-3d count ({})",
                meta.count,
                ds_3d.len()
            ));
        }

        let artifacts = build_3d_artifacts(&ds_3d, &meta.pca, &meta.coords3d, 24, 2500);

        let out = Dataset3DOutput {
            name: meta.name,
            dim: meta.dim,
            metric: meta.metric,
            count: meta.count,
            labels: meta.labels,
            coords3d: meta.coords3d,
            clusters: meta.clusters,
            cluster_names: meta.cluster_names,
            pca: meta.pca,
            topology: artifacts.topology,
            voronoi: artifacts.voronoi,
            vamana_prune_diff: artifacts.vamana_prune_diff,
            hnsw_build_stages: artifacts.hnsw_build_stages,
        };
        let ds_path = export_dir.join("dataset-3d.json");
        let ds_json = serde_json::to_string(&out)
            .map_err(|e| format!("serialize dataset-3d.json failed: {e}"))?;
        std::fs::write(&ds_path, &ds_json)
            .map_err(|e| format!("write {} failed: {e}", ds_path.display()))?;
        println!(
            "Exported {} ({:.1} KiB)",
            ds_path.display(),
            ds_json.len() as f64 / 1024.0
        );

        let vbin_name = ds3d_src
            .file_name()
            .unwrap_or_else(|| std::ffi::OsStr::new("glove100_3000.vbin"));
        let vbin_dest = export_dir.join(vbin_name);
        std::fs::copy(ds3d_src, &vbin_dest).map_err(|e| {
            format!(
                "copy {} -> {} failed: {e}",
                ds3d_src.display(),
                vbin_dest.display()
            )
        })?;
        println!("Copied {}", vbin_dest.display());

        // Remove obsolete v1 2500 file if replaced by 3000.
        if vbin_name != "glove100_2500.vbin" {
            let legacy_vbin = export_dir.join("glove100_2500.vbin");
            if legacy_vbin.exists() {
                let _ = std::fs::remove_file(&legacy_vbin);
                println!("Removed legacy {}", legacy_vbin.display());
            }
        }
    }

    if let Some(arxiv_src) = arxiv_vbin_path {
        let ds_arxiv = VectorDataset::load_vbin(arxiv_src)
            .map_err(|e| format!("load {} failed: {e}", arxiv_src.display()))?;
        let meta_path =
            arxiv_meta_path.ok_or("--arxiv-meta is required when --arxiv-vbin is given")?;
        let raw = std::fs::read_to_string(meta_path)
            .map_err(|e| format!("read {} failed: {e}", meta_path.display()))?;
        let meta: ArxivMetaInput = serde_json::from_str(&raw)
            .map_err(|e| format!("parse {} failed: {e}", meta_path.display()))?;

        if meta.count != ds_arxiv.len() || meta.papers.len() != ds_arxiv.len() {
            return Err(format!(
                "arxiv meta count ({}, papers={}) does not match arxiv vbin count ({})",
                meta.count,
                meta.papers.len(),
                ds_arxiv.len()
            ));
        }

        let artifacts = build_3d_artifacts(&ds_arxiv, &meta.pca, &meta.coords3d, 16, 2000);
        let out = Arxiv3DOutput {
            name: meta.name,
            dim: meta.dim,
            metric: meta.metric,
            count: meta.count,
            labels: meta.labels,
            papers: meta.papers,
            coords3d: meta.coords3d,
            clusters: meta.clusters,
            cluster_names: meta.cluster_names,
            pca: meta.pca,
            topology: artifacts.topology,
            voronoi: artifacts.voronoi,
            vamana_prune_diff: artifacts.vamana_prune_diff,
            hnsw_build_stages: artifacts.hnsw_build_stages,
        };
        let arxiv_json_path = export_dir.join("arxiv-3d.json");
        let arxiv_json = serde_json::to_string(&out)
            .map_err(|e| format!("serialize arxiv-3d.json failed: {e}"))?;
        std::fs::write(&arxiv_json_path, &arxiv_json)
            .map_err(|e| format!("write {} failed: {e}", arxiv_json_path.display()))?;
        println!(
            "Exported {} ({:.1} KiB, {:.2} MiB)",
            arxiv_json_path.display(),
            arxiv_json.len() as f64 / 1024.0,
            arxiv_json.len() as f64 / (1024.0 * 1024.0)
        );

        let vbin_dest = export_dir.join("arxiv_1600.vbin");
        std::fs::copy(arxiv_src, &vbin_dest).map_err(|e| {
            format!(
                "copy {} -> {} failed: {e}",
                arxiv_src.display(),
                vbin_dest.display()
            )
        })?;
        println!("Copied {}", vbin_dest.display());
    }

    let resolved_vocab = vocab_path.map(PathBuf::from).or_else(|| {
        dataset_3d_path
            .and_then(|p| p.parent())
            .map(|dir| dir.join("glove100_vocab_sq8.bin"))
            .filter(|p| p.exists())
    });
    if let Some(vocab_src) = resolved_vocab {
        let vocab_dest = export_dir.join(
            vocab_src
                .file_name()
                .unwrap_or_else(|| std::ffi::OsStr::new("glove100_vocab_sq8.bin")),
        );
        std::fs::copy(&vocab_src, &vocab_dest).map_err(|e| {
            format!(
                "copy {} -> {} failed: {e}",
                vocab_src.display(),
                vocab_dest.display()
            )
        })?;
        println!("Copied {}", vocab_dest.display());
    }

    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = match parse_args(args) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("Error: {err}");
            std::process::exit(2);
        }
    };

    let should_run_bench =
        cfg.dataset.is_some() || (cfg.arxiv_vbin.is_none() && cfg.dataset_3d.is_none());

    let suite = if should_run_bench {
        let (dataset, dataset_name) = match &cfg.dataset {
            Some(path) => {
                let ds = VectorDataset::load_vbin(path).unwrap_or_else(|e| {
                    eprintln!("Failed to load {}: {e}", path.display());
                    std::process::exit(1);
                });
                let name = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("dataset")
                    .to_string();
                (ds, name)
            }
            None => (
                VectorDataset::generate_clustered(1000, 64, 16, 42),
                "synthetic-1000x64".to_string(),
            ),
        };

        let suite = run_suite(&dataset, &dataset_name, &cfg);
        println!(
            "Benchmark summary ({}, n={}, dim={}, q={}, metric={}):",
            suite.dataset_name, suite.num_vectors, suite.dim, suite.num_queries, suite.metric
        );
        for p in &suite.points {
            println!(
                "  {:<12} {:<10}={:<6} recall@10={:.4}  qps={:>9.1}  evals={:>8.1}  mem={:.2} MiB  build={:.1} ms",
                p.algorithm,
                p.param_name,
                p.param_value,
                p.recall_at_10,
                p.qps,
                p.avg_distance_evals,
                p.memory_bytes as f64 / (1024.0 * 1024.0),
                p.build_time_ms
            );
        }
        Some(suite)
    } else {
        None
    };

    if let Some(export_dir) = &cfg.export_dir {
        if let Err(err) = export_outputs(
            export_dir,
            suite.as_ref(),
            cfg.dataset_3d.as_deref(),
            cfg.meta_3d.as_deref(),
            cfg.arxiv_vbin.as_deref(),
            cfg.arxiv_meta.as_deref(),
            cfg.vocab.as_deref(),
        ) {
            eprintln!("Export failed: {err}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_args_parse_and_verify_synthetic_suite() {
        let cfg = parse_args(vec![
            "--queries".to_string(),
            "20".to_string(),
            "--metric".to_string(),
            "cosine".to_string(),
            "--verify".to_string(),
        ])
        .expect("parse args");
        assert_eq!(cfg.queries, 20);
        assert_eq!(cfg.metric, Metric::Cosine);
        assert!(cfg.verify);

        let ds = VectorDataset::generate_clustered(300, 32, 8, 42);
        let suite = run_suite(&ds, "test-300x32", &cfg);
        assert!(suite.points.len() >= 18);
        assert!((suite.points[0].recall_at_10 - 1.0).abs() < 1e-9);
    }
}
