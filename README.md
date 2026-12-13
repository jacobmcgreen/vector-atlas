# Vector Atlas

**Live Demo:** https://web-virid-psi-51.vercel.app  
**Repository:** https://github.com/jacobmcgreen/vector-atlas

**Vector Atlas** is a from-scratch Rust + WebAssembly (`simd128`) Approximate Nearest Neighbor (ANN) & Hybrid Retrieval search engine and interactive 3D laboratory built on real **ArXiv AI/ML papers (1,600 papers across 8 CS domains)** and **50k GloVe-100d** benchmarks.

Every core index—**SIMD Brute-Force**, **HNSW**, **Vamana (DiskANN)**, **IVF-PQ**, **SQ8 (Int8)**, **Binary 1-Bit Quantization**, and **BM25 + Reciprocal Rank Fusion (`ann-hybrid`)**—is implemented in pure Rust with zero external ANN or search-engine libraries, compiled both to native SIMD (`aarch64` NEON / `x86_64` AVX2+FMA) and to a **~405 KiB WASM SIMD128** module running live in the browser alongside a **12,000-word Int8 (`VQB1`) semantic vocabulary**.

## Architecture

```
vector-atlas/
├── crates/
│   ├── ann-core/       # SIMD kernels (NEON, AVX2/FMA, WASM SIMD128, scalar), Metric, VBIN, VQB1 VocabSq8, PcaProjection, eval
│   ├── ann-hnsw/       # HNSW (Malkov & Yashunin 2018) w/ Algorithm 4 pruning, ACORN-style inline filtering & build snapshots
│   ├── ann-hybrid/     # From-scratch BM25 inverted index (k1=1.5, b=0.75, 2x title), RRF fusion, grounded snippet highlighter
│   ├── ann-vamana/     # DiskANN / Vamana single-layer directed graph w/ 2-pass RobustPrune (alpha = 1.0 -> 1.2) & prune diff
│   ├── ann-ivfpq/      # Inverted File + Residual Product Quantization (k-means++, ADC LUTs, Voronoi centroid/list exports)
│   ├── ann-quant/      # 8-bit Scalar Quantization (Sq8Index) & 1-bit Binary Quantization (BinaryQuantIndex, XOR+popcnt)
│   ├── ann-bench/      # Native 50k benchmark, oracle verification (--verify), and ArXiv 3D export CLI (--arxiv-vbin, --export-dir)
│   └── ann-wasm/       # wasm-bindgen SIMD128 VectorAtlasEngine (6 ANN indexes, BM25 + RRF Hybrid Search, VocabSq8, Race, Filtered ANN)
├── scripts/
│   ├── fetch_arxiv.py   # Stdlib-only ArXiv Atom API pipeline: 1,600 papers (8 CS categories), SIF 100D embeddings, 3D PCA
│   └── prepare_glove.py # Stdlib-only GloVe-100d pipeline: 50k .vbin, 3k PCA + named clusters, 12k VQB1 SQ8 vocab
└── web/                # React 19 + TypeScript + Tailwind + Three.js 3D Hybrid Retrieval & ANN Laboratory
```

## Implemented ANN Algorithms

1. **SIMD Brute-Force (`ann-core`)**: Exact baseline using `aarch64` NEON, runtime-detected `x86_64` AVX2/FMA, and `wasm32` `simd128` (`v128_load`, `f32x4_*`) kernels across `L2`, `Cosine`, and `Dot`.
2. **HNSW (`ann-hnsw`)**: Deterministic `ChaCha8Rng` level sampling, greedy upper-layer descent, `SELECT-NEIGHBORS-HEURISTIC` (Algorithm 4), bidirectional pruning (`m=16, m_max0=32`), incremental 6-stage build snapshots, and ACORN-style inline predicate-aware filtered search.
3. **Vamana / DiskANN (`ann-vamana`)**: Dataset medoid entry point, random `R`-regular initialization, `GreedySearch`, two-pass `RobustPrune` (`alpha=1.0 -> 1.2`), and Pass 1 vs. Pass 2 edge-pruning diff snapshots.
4. **IVF-PQ (`ann-ivfpq`)**: Deterministic k-means++ coarse quantizer + residual Product Quantization (`M=20`, `nbits=8`) + Asymmetric Distance Computation (ADC) lookup tables (~14.6x compression on 49k GloVe-100d) + coarse Voronoi cell exports.
5. **SQ8 Int8 (`ann-quant`)**: Per-dimension `[min, scale]` 8-bit scalar quantization (~4.0x compression) with oversampled exact `f32` rescoring.
6. **Binary 1-Bit Quantization (`ann-quant`)**: Mean-centered sign-bit packing into `u64` words (~24.9x compression on 100d vectors), `(a ^ b).count_ones()` (`popcnt`) Hamming scan, and asymmetric `f32` top-`rescore_k` re-ranking.

## Real 50k GloVe-100d Benchmark Results

Evaluated via `ann-bench --release` on **49,000 base vectors** + **1,000 held-out query vectors** (`dim = 100`, `Cosine` distance, Apple Silicon `aarch64` NEON):

| Algorithm | Sweep Parameter | Recall@10 | QPS | Avg Distance Evals | Memory | Build Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Brute-Force** | `exact = 1` | 1.0000 | 2,078.0 | 49,000.0 | 18.69 MiB | 2.2 ms |
| **HNSW** | `ef_search = 16` | 0.8874 | 74,875.5 | 426.4 | 26.34 MiB | 3,783.9 ms |
| **HNSW** | `ef_search = 64` | 0.9824 | 24,838.9 | 1,086.6 | 26.34 MiB | 3,783.9 ms |
| **HNSW** | `ef_search = 256` | 0.9983 | 7,915.7 | 3,221.5 | 26.34 MiB | 3,783.9 ms |
| **Vamana** (`R=32`) | `l_search = 16` | 0.9139 | 50,923.1 | 475.1 | 25.80 MiB | 6,698.1 ms |
| **Vamana** (`R=32`) | `l_search = 64` | 0.9834 | 16,979.8 | 1,153.9 | 25.80 MiB | 6,698.1 ms |
| **Vamana** (`R=32`) | `l_search = 256` | 0.9982 | 4,484.5 | 3,364.1 | 25.80 MiB | 6,698.1 ms |
| **IVF-PQ** (`M=20`) | `nprobe = 1` | 0.4802 | 65,538.3 | 552.9 | **1.28 MiB** | 1,911.2 ms |
| **IVF-PQ** (`M=20`) | `nprobe = 16` | 0.6718 | 5,779.9 | 6,719.0 | **1.28 MiB** | 1,911.2 ms |
| **IVF-PQ** (`M=20`) | `nprobe = 64` | 0.6800 | 1,442.9 | 25,443.7 | **1.28 MiB** | 1,911.2 ms |
| **SQ8 (Int8)** | `rescore_k = 10` | 0.9888 | 546.6 | 49,010.0 | **4.67 MiB** | 5.9 ms |
| **SQ8 (Int8)** | `rescore_k = 40` | 1.0000 | 543.9 | 49,040.0 | **4.67 MiB** | 5.9 ms |
| **Binary 1-Bit** | `rescore_k = 0` | 0.3090 | 11,923.1 | 49,000.0 | **0.75 MiB** | 19.2 ms |
| **Binary 1-Bit** | `rescore_k = 128` | 0.7386 | 8,274.3 | 49,128.0 | **0.75 MiB** | 19.2 ms |
| **Binary 1-Bit** | `rescore_k = 256` | 0.8238 | 6,285.1 | 49,256.0 | **0.75 MiB** | 19.2 ms |

## Vector Atlas v3 — 5-Act Interactive Experience

1. **Act I · WebGL Liquid Cursor Reveal Hero**: Editorial obsidian landing (`"Search inside the machine."`) backed by an interactive 192×192 WebGL ping-pong FBO fluid reveal shader with automatic fallback and `prefers-reduced-motion` static reveal toggle.
2. **Act II · Scroll-Scrubbed 3D Benchmark Flythrough**: Damped-spring 3D perspective stage (`rotateX <= 14°`) walking through *Highway Maps Over Brute Force*, *Compress Memory 25×*, and *Why Enterprise Filters Break AI* with live 50k benchmark figures.
3. **Act III · Live ArXiv AI/ML Hybrid Search & 3D X-Ray Lab**: Searches **1,600 real ArXiv papers** across 8 balanced CS categories (`cs.AI`, `cs.LG`, `cs.CL`, `cs.CV`, `cs.RO`, `cs.DB`, `cs.CR`, `cs.DC`) inside the browser via **Rust WASM SIMD128** (`405 KiB` bundle). Combines **BM25 (`k1=1.5, b=0.75`, 2× title boost)** + **Dense ANN (`VocabSq8` 12k word embeddings)** via **Reciprocal Rank Fusion (`1/(60+r)`)** with query-grounded abstract snippet highlighting, 3D traversal inspection, **Engine Race**, **Permission Filters** (Naive Post-Filter vs. Inline ACORN), **Graph Build X-Ray** (Vamana `RobustPrune` diff & 6-stage HNSW), and **BYO Vectors**.
4. **Act IV · Enterprise Cloud Cost & SLA Simulator**: Interactive capacity & TCO planner (`100K`–`1B` vectors, `384d`–`3072d`, target QPS, recall SLA, filter selectivity) comparing AWS `r7g.2xlarge` / `i4i.2xlarge` cluster sizing across all 6 engines with Pareto trade-off visualization and copyable **Rust SDK** + **Kubernetes StatefulSet YAML** export.
5. **Act V · 3D Cylinder Blueprint Carousel**: Spring-damped 6-card 3D cylinder of production retrieval blueprints (*Legal RAG*, *Multimodal Catalog*, *Codebase Search*, *Medical Triage*, *Fraud Telemetry*, *Agent Memory*) that load directly into both the Enterprise Simulator and Live Lab.

## Reproducing Locally

### 1. Rust Workspace & Unit Tests

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTFLAGS="-C target-feature=+simd128" cargo check -p ann-wasm --target wasm32-unknown-unknown
```

### 2. Prepare GloVe-100d & ArXiv 1,600 Datasets & Run Verification

```bash
python3 scripts/prepare_glove.py
python3 scripts/fetch_arxiv.py

cargo run --release -p ann-bench -- \
  --dataset data/glove100_50k.vbin \
  --arxiv-vbin data/arxiv_1600.vbin \
  --arxiv-meta data/arxiv_1600_meta.json \
  --vocab data/glove100_vocab_sq8.bin \
  --queries 1000 \
  --metric cosine \
  --verify \
  --export-dir web/public/data
```

### 3. Build WASM SIMD128 & Web Frontend

```bash
RUSTFLAGS="-C target-feature=+simd128" wasm-pack build crates/ann-wasm --target web --release --out-dir ../../web/src/wasm-pkg
rm -f web/src/wasm-pkg/.gitignore

cd web
npm ci
npx tsc --noEmit
npm test
npm run build
```
