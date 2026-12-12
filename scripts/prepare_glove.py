#!/usr/bin/env python3
"""Download GloVe-100d and generate .vbin datasets + 3D PCA metadata using Python stdlib."""

from __future__ import annotations

import json
import math
import random
import re
import struct
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data"
ZIP_PATH = RAW_DIR / "glove.6B.zip"

GLOVE_URLS = [
    "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip",
    "https://nlp.stanford.edu/data/glove.6B.zip",
]

DIM = 100
TARGET_25K = 25_000
TARGET_2500 = 2_500
NUM_CLUSTERS = 12
SEED = 42

STOPWORDS = {
    "the", "and", "for", "that", "with", "was", "are", "from", "this", "have",
    "has", "had", "not", "but", "they", "his", "her", "she", "you", "were",
    "been", "will", "would", "could", "should", "there", "their", "what",
    "which", "when", "who", "all", "more", "one", "two", "also", "can", "out",
    "into", "its", "about", "than", "other", "into", "over", "after", "only",
    "new", "some", "such", "may", "most", "like", "then", "them", "these",
    "those", "being", "where", "while", "each", "many", "very", "just", "any",
    "even", "through", "between", "under", "much", "before", "because", "since",
}
CLEAN_WORD_RE = re.compile(r"^[a-z]{3,16}$")


def download_glove_zip() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists() and zipfile.is_zipfile(ZIP_PATH):
        print(f"Using cached {ZIP_PATH}")
        return

    for url in GLOVE_URLS:
        print(f"Downloading {url} -> {ZIP_PATH} ...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "vector-atlas/0.1"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(ZIP_PATH, "wb") as out:
                total = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    total += len(chunk)
                    if total % (100 * 1024 * 1024) < len(chunk):
                        print(f"  downloaded {total / (1024 * 1024):.1f} MiB")
            if zipfile.is_zipfile(ZIP_PATH):
                print(f"Downloaded valid zip ({ZIP_PATH.stat().st_size / (1024 * 1024):.1f} MiB)")
                return
        except Exception as exc:
            print(f"Download failed from {url}: {exc}")
            if ZIP_PATH.exists():
                ZIP_PATH.unlink()

    raise RuntimeError("Failed to download glove.6B.zip from all mirrors")


def write_vbin(path: Path, dim: int, vectors: list[list[float]], labels: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(vectors)
    assert len(labels) == n
    with open(path, "wb") as f:
        f.write(b"VBIN")
        f.write(struct.pack("<III", 1, dim, n))
        pack_fmt = f"<{dim}f"
        for vec in vectors:
            f.write(struct.pack(pack_fmt, *vec))
        f.write(struct.pack("<I", n))
        for label in labels:
            b = label.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
    print(f"Wrote {path} ({n} vectors, dim={dim}, {path.stat().st_size / 1024:.1f} KiB)")


def normalize_vec(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v))
    if norm <= 1e-12:
        return v[:]
    inv = 1.0 / norm
    return [x * inv for x in v]


def compute_pca_3d(vectors: list[list[float]]) -> list[list[float]]:
    n = len(vectors)
    d = len(vectors[0])

    # Center vectors.
    mean = [0.0] * d
    for v in vectors:
        for j, x in enumerate(v):
            mean[j] += x
    inv_n = 1.0 / n
    mean = [m * inv_n for m in mean]
    centered = [[v[j] - mean[j] for j in range(d)] for v in vectors]

    # Compute d x d covariance matrix (d=100 is tiny).
    cov = [[0.0] * d for _ in range(d)]
    for v in centered:
        for i in range(d):
            vi = v[i]
            row = cov[i]
            for j in range(i, d):
                row[j] += vi * v[j]
    for i in range(d):
        for j in range(i, d):
            cov[i][j] *= inv_n
            cov[j][i] = cov[i][j]

    # Extract top 3 eigenvectors via power iteration with Hotelling deflation.
    rng = random.Random(SEED)
    components: list[list[float]] = []
    for _ in range(3):
        vec = normalize_vec([rng.gauss(0.0, 1.0) for _ in range(d)])
        for _ in range(80):
            nxt = [0.0] * d
            for i in range(d):
                row = cov[i]
                nxt[i] = sum(row[j] * vec[j] for j in range(d))
            # Orthogonalize against previously found components.
            for prev in components:
                proj = sum(nxt[j] * prev[j] for j in range(d))
                for j in range(d):
                    nxt[j] -= proj * prev[j]
            vec = normalize_vec(nxt)

        # Eigenvalue = Rayleigh quotient
        av = [sum(cov[i][j] * vec[j] for j in range(d)) for i in range(d)]
        eig = sum(vec[i] * av[i] for i in range(d))
        for i in range(d):
            for j in range(d):
                cov[i][j] -= eig * vec[i] * vec[j]
        components.append(vec)

    raw_coords = []
    max_abs = 1e-6
    for v in centered:
        c = [sum(v[j] * comp[j] for j in range(d)) for comp in components]
        max_abs = max(max_abs, abs(c[0]), abs(c[1]), abs(c[2]))
        raw_coords.append(c)

    # Scale cleanly into [-8.0, 8.0] for 3D WebGL scene framing.
    scale = 8.0 / max_abs
    return [[round(c[0] * scale, 5), round(c[1] * scale, 5), round(c[2] * scale, 5)] for c in raw_coords]


def kmeans_clusters(vectors: list[list[float]], k: int, iters: int = 25) -> list[int]:
    rng = random.Random(SEED)
    n = len(vectors)
    d = len(vectors[0])
    normed = [normalize_vec(v) for v in vectors]

    chosen = rng.sample(range(n), k)
    centroids = [normed[idx][:] for idx in chosen]
    assignments = [0] * n

    for _ in range(iters):
        changed = False
        for i, v in enumerate(normed):
            best_c = 0
            best_sim = -1e9
            for c_idx, cent in enumerate(centroids):
                sim = sum(v[j] * cent[j] for j in range(d))
                if sim > best_sim:
                    best_sim = sim
                    best_c = c_idx
            if assignments[i] != best_c:
                assignments[i] = best_c
                changed = True

        sums = [[0.0] * d for _ in range(k)]
        counts = [0] * k
        for i, cid in enumerate(assignments):
            counts[cid] += 1
            v = normed[i]
            s = sums[cid]
            for j in range(d):
                s[j] += v[j]
        for c_idx in range(k):
            if counts[c_idx] > 0:
                centroids[c_idx] = normalize_vec(sums[c_idx])
        if not changed:
            break

    return assignments


def main() -> None:
    download_glove_zip()

    vecs_25k: list[list[float]] = []
    labels_25k: list[str] = []
    vecs_2500: list[list[float]] = []
    labels_2500: list[str] = []
    seen_2500: set[str] = set()

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        member_name = next(
            (name for name in zf.namelist() if name.endswith("glove.6B.100d.txt")),
            None,
        )
        if member_name is None:
            raise RuntimeError("glove.6B.100d.txt not found inside zip")

        print(f"Parsing {member_name} ...")
        with zf.open(member_name, "r") as stream:
            for raw_line in stream:
                parts = raw_line.decode("utf-8", errors="replace").rstrip().split(" ")
                if len(parts) != DIM + 1:
                    continue
                word = parts[0]
                vec = [float(x) for x in parts[1:]]

                if len(vecs_25k) < TARGET_25K:
                    labels_25k.append(word)
                    vecs_25k.append(vec)

                if (
                    len(vecs_2500) < TARGET_2500
                    and word not in seen_2500
                    and word not in STOPWORDS
                    and CLEAN_WORD_RE.match(word)
                ):
                    seen_2500.add(word)
                    labels_2500.append(word)
                    vecs_2500.append(vec)

                if len(vecs_25k) >= TARGET_25K and len(vecs_2500) >= TARGET_2500:
                    break

    write_vbin(DATA_DIR / "glove100_25k.vbin", DIM, vecs_25k, labels_25k)
    write_vbin(DATA_DIR / "glove100_2500.vbin", DIM, vecs_2500, labels_2500)

    print("Computing 3D PCA and k-means clusters for 2,500 semantic words ...")
    coords3d = compute_pca_3d([normalize_vec(v) for v in vecs_2500])
    clusters = kmeans_clusters(vecs_2500, NUM_CLUSTERS)

    meta = {
        "name": "glove-100d-2500",
        "dim": DIM,
        "metric": "Cosine",
        "count": len(labels_2500),
        "labels": labels_2500,
        "coords3d": coords3d,
        "clusters": clusters,
    }
    meta_path = DATA_DIR / "glove100_2500_meta.json"
    meta_path.write_text(json.dumps(meta))
    print(f"Wrote {meta_path} ({meta_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
