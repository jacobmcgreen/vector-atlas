# Vector Atlas

**Live Demo:** https://web-virid-psi-51.vercel.app  
**Repository:** https://github.com/jacobmcgreen/vector-atlas

**Vector Atlas** is a from-scratch Rust + WebAssembly Approximate Nearest Neighbor (ANN) search engine and interactive 3D traversal explorer built on real **GloVe-100d** semantic word embeddings.

Every core index—SIMD Brute-Force, **HNSW**, **IVF-PQ**, and **Vamana (DiskANN)**—is implemented in pure Rust with zero external ANN libraries, compiled both to native SIMD (`aarch64` NEON / `x86_64` AVX2+FMA) and to a **181 KiB WebAssembly** module running live in the browser.

## Architecture

```
vector-atlas/
├── crates/
│   ├── ann-core/       # SIMD kernels (NEON, AVX2/FMA, scalar), Metric, VectorDataset (.vbin), AnnIndex, SearchTrace, eval
│   ├── ann-hnsw/       # Hierarchical Navigable Small World (Malkov & Yashunin 2018) w/ Algorithm 4 heuristic pruning
│   ├── ann-ivfpq/      # Inverted File + Residual Product Quantization (k-means++, ADC LUTs, optional rerank)
│   ├── ann-vamana/     # DiskANN / Vamana single-layer directed graph w/ 2-pass RobustPrune (alpha = 1.0 -> 1.2)
│   ├── ann-bench/      # Native benchmark & oracle verification CLI (--verify, --export-dir)
│   └── ann-wasm/       # wasm-bindgen VectorAtlasEngine powering browser-side queries & topology inspection
├── scripts/
│   └── prepare_glove.py # Stdlib-only GloVe-100d downloader, .vbin converter, and 3D PCA + k-means exporter
└── web/                # React 19 + TypeScript + Tailwind + Three.js 3D Graph Explorer & Pareto Analyzer
```

## Implemented ANN Algorithms

1. **SIMD Brute-Force (`ann-core`)**: Exact baseline using `aarch64` NEON and runtime-detected `x86_64` AVX2/FMA kernels across `L2`, `Cosine`, and `Dot` metrics.
2. **HNSW (`ann-hnsw`)**: Deterministic `ChaCha8Rng` geometric level sampling, greedy upper-layer descent (`ef=1`), beam search construction, `SELECT-NEIGHBORS-HEURISTIC` (Algorithm 4), and bidirectional edge pruning (`m=16`, `m_max0=32`).
3. **IVF-PQ (`ann-ivfpq`)**: Deterministic k-means++ coarse quantizer (`nlist=128`) + residual Product Quantization (`M=20` subspaces, `nbits=8` -> `256` centroids/subspace) + Asymmetric Distance Computation (ADC) lookup tables, delivering **13.2x memory compression** over raw `f32` vectors.
4. **Vamana / DiskANN (`ann-vamana`)**: Dataset medoid entry point, random `R`-regular initialization, `GreedySearch` beam traversal, and two-pass `RobustPrune` (`alpha=1.0`, then `alpha=1.2`) with reverse-edge pruning.

## Real GloVe-100d Benchmark Results

Evaluated via `ann-bench --release` on **24,500 base vectors** + **500 held-out query vectors** (`dim = 100`, `Cosine` distance, Apple Silicon `aarch64` NEON):

| Algorithm | Sweep Parameter | Recall@10 | QPS | Avg Distance Evals | Memory | Build Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Brute-Force** | `exact = 1` | 1.0000 | 3,965.6 | 24,500.0 | 9.35 MiB | 0.8 ms |
| **HNSW** | `ef_search = 16` | 0.9294 | 98,840.3 | 373.1 | 13.13 MiB | 1,783.6 ms |
| **HNSW** | `ef_search = 64` | 0.9906 | 31,116.6 | 940.9 | 13.13 MiB | 1,783.6 ms |
| **HNSW** | `ef_search = 256` | 0.9994 | 9,953.5 | 2,740.4 | 13.13 MiB | 1,783.6 ms |
| **IVF-PQ** (`M=20`) | `nprobe = 1` | 0.4948 | 76,824.6 | 330.5 | **0.71 MiB** | 819.4 ms |
| **IVF-PQ** (`M=20`) | `nprobe = 16` | 0.7172 | 6,929.7 | 3,186.4 | **0.71 MiB** | 819.4 ms |
| **IVF-PQ** (`M=20`) | `nprobe = 64` | 0.7286 | 1,763.5 | 12,379.4 | **0.71 MiB** | 819.4 ms |
| **Vamana** (`R=32`) | `l_search = 16` | 0.9376 | 71,116.2 | 410.7 | 12.90 MiB | 2,563.6 ms |
| **Vamana** (`R=32`) | `l_search = 64` | 0.9930 | 25,038.6 | 1,002.3 | 12.90 MiB | 2,563.6 ms |
| **Vamana** (`R=32`) | `l_search = 256` | 0.9996 | 7,395.8 | 2,867.0 | 12.90 MiB | 2,563.6 ms |

## WebAssembly + 3D Graph Explorer

- **Live Browser Engine (`crates/ann-wasm`)**: Loads the 2,500-word GloVe-100d `.vbin` binary directly in the browser (`VectorAtlasEngine`), builds all 4 indices in WASM, executes real-time `search_id_with_trace` queries, and computes exact live Recall@10 via `recall_at_k_for_id`.
- **3D Graph Explorer (`web/`)**: Renders 2,500 GPU-instanced semantic word embeddings across hierarchical HNSW layers (`L0–Lmax`) or Vamana's single-layer graph with spring-damped orbit inertia, interactive hop timeline scrubbing, and a custom SVG Recall@10 vs. log-QPS Pareto chart.

## Reproducing Locally

### 1. Rust Workspace & Unit Tests

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check -p ann-wasm --target wasm32-unknown-unknown
```

### 2. Download GloVe-100d & Run Benchmark Verification

```bash
python3 scripts/prepare_glove.py

cargo run --release -p ann-bench -- \
  --dataset data/glove100_25k.vbin \
  --dataset-3d data/glove100_2500.vbin \
  --meta-3d data/glove100_2500_meta.json \
  --queries 500 \
  --metric cosine \
  --verify \
  --export-dir web/public/data
```

### 3. Build WASM & Web Frontend

```bash
wasm-pack build crates/ann-wasm --target web --release --out-dir ../../web/src/wasm-pkg
rm -f web/src/wasm-pkg/.gitignore

cd web
npm ci
npx tsc --noEmit
npm test
npm run build
```
