# Vector Atlas

**Live Demo:** https://web-virid-psi-51.vercel.app  
**Repository:** https://github.com/jacobmcgreen/vector-atlas

**Vector Atlas** is a from-scratch Rust + WebAssembly (`simd128`) Approximate Nearest Neighbor (ANN) & Hybrid Retrieval library paired with a minimal client-side web demo over **1,600 ArXiv AI/ML papers** and **50k GloVe-100d** benchmarks.

Every core index—**SIMD Brute-Force**, **HNSW**, **Vamana (DiskANN)**, **IVF-PQ**, **SQ8 (Int8)**, **Binary 1-Bit Quantization**, and **BM25 + Reciprocal Rank Fusion (`ann-hybrid`)**—is implemented in pure Rust with zero external ANN or search-engine libraries, compiled both to native SIMD (`aarch64` NEON / `x86_64` AVX2+FMA) and to a **~435 KiB WASM SIMD128** module running live in the browser alongside a **12,000-word Int8 (`VQB1`) semantic vocabulary**.

## Architecture

```
vector-atlas/
├── crates/
│   ├── ann-core/       # SIMD kernels (NEON, AVX2/FMA, WASM SIMD128, scalar), Metric, VBIN, VQB1 VocabSq8, PcaProjection, eval
│   ├── ann-hnsw/       # HNSW (Malkov & Yashunin 2018) w/ Algorithm 4 pruning, ACORN-style inline filtering & build snapshots
│   ├── ann-hybrid/     # From-scratch BM25 inverted index (k1=1.5, b=0.75, 2x title, per-term explain), RRF fusion, grounded snippets
│   ├── ann-vamana/     # DiskANN / Vamana single-layer directed graph w/ 2-pass RobustPrune (alpha = 1.0 -> 1.2) & prune diff
│   ├── ann-ivfpq/      # Inverted File + Residual Product Quantization (k-means++, ADC LUTs, Voronoi centroid/list exports)
│   ├── ann-quant/      # 8-bit Scalar Quantization (Sq8Index) & 1-bit Binary Quantization (BinaryQuantIndex, XOR+popcnt)
│   ├── ann-bench/      # Native 50k benchmark, oracle verification (--verify), and ArXiv 3D export CLI (--arxiv-vbin, --export-dir)
│   └── ann-wasm/       # wasm-bindgen SIMD128 VectorAtlasEngine (6 ANN indexes, BM25+RRF, live custom corpus, explain_bm25, find_similar, live bench)
├── scripts/
│   ├── fetch_arxiv.py   # Stdlib-only ArXiv Atom API pipeline: 1,600 papers (8 CS categories), SIF 100D embeddings, 3D PCA
│   └── prepare_glove.py # Stdlib-only GloVe-100d pipeline: 50k .vbin, 3k PCA + named clusters, 12k VQB1 SQ8 vocab
└── web/                # React 19 + TypeScript + Tailwind 3-tab Search, My Corpus & Benchmarks workbench (Rust WASM)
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

## Web Interface

The web frontend (`web/`) provides a clean three-tab research & retrieval workbench backed directly by `ann-wasm`:

1. **Search:** Client-side hybrid retrieval (`Hybrid RRF` / `Vector` / `BM25`) over **1,600 ArXiv papers** across 8 CS categories (or any custom corpus loaded in **My Corpus**), with selectable ANN index (`HNSW`, `Vamana`, `IVF-PQ`, `SQ8`, `Binary 1-Bit`, `Brute-Force`), live tuning parameter slider, inline ACORN vs. post-filter recall comparison, **Paper Inspector Drawer** (full abstract highlights, BibTeX copy, per-term BM25 score breakdown, and 100D `Find Similar` vector navigation), **Side-by-Side Compare** view with rank deltas, and shareable URL permalinks.
2. **My Corpus:** Private, 100% client-side Rust WASM indexing for `.md`, `.txt`, `.json`, `.csv`, pasted text, or 1-click sample corpora—embedding documents into 100D vectors via `VocabSq8` (+ deterministic trigram hash fallback), building all 6 ANN indexes + `Bm25Index` locally in-browser (`from_documents`), and exporting standard `.vbin` datasets.
3. **Benchmarks:** Interactive Recall@10 vs. log-QPS Pareto chart and memory/build comparison table over the native 50k GloVe-100d evaluation suite, plus an in-browser **Live WASM Benchmark** runner measuring real WebAssembly SIMD128 QPS, latency, Recall@10, distance evaluations, and RAM on the user's device.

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
