#!/usr/bin/env python3
"""Prepare GloVe-100d datasets, 3D PCA + named clusters metadata, and VQB1 SQ8 vocabulary."""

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
TXT_PATH = RAW_DIR / "glove.6B.100d.txt"

GLOVE_URLS = [
    "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip",
    "https://nlp.stanford.edu/data/glove.6B.zip",
]

DIM = 100
TARGET_50K = 50_000
TARGET_3000 = 3_000
TARGET_VOCAB_12K = 12_000
NUM_CLUSTERS = 12
SEED = 42

STOPWORDS = {
    "the", "and", "for", "that", "with", "was", "are", "from", "this", "have",
    "has", "had", "not", "but", "they", "his", "her", "she", "you", "were",
    "been", "will", "would", "could", "should", "there", "their", "what",
    "which", "when", "who", "all", "more", "one", "two", "also", "can", "out",
    "into", "its", "about", "than", "other", "over", "after", "only",
    "new", "some", "such", "may", "most", "like", "then", "them", "these",
    "those", "being", "where", "while", "each", "many", "very", "just", "any",
    "even", "through", "between", "under", "much", "before", "because", "since",
}
CLEAN_WORD_RE = re.compile(r"^[a-z]{3,16}$")
VOCAB_WORD_RE = re.compile(r"^[a-z]{2,20}$")

# Ensure key semantic & vector-arithmetic demo words are retained in the 12k SQ8 table
# even if their raw Wikipedia corpus rank falls slightly past 12,000.
PINNED_VOCAB_WORDS = {
    "king", "queen", "man", "woman", "prince", "princess",
    "paris", "france", "japan", "tokyo", "berlin", "germany", "italy", "rome",
    "quantum", "physics", "black", "hole", "galaxy", "nebula",
    "sushi", "ramen", "coffee", "espresso",
    "neural", "algorithm", "vector", "matrix", "cluster", "ocean", "mountain",
}

TOPIC_TAXONOMY: list[tuple[str, set[str]]] = [
    ("Finance & Markets", {
        "market", "sales", "price", "prices", "bank", "company", "billion", "million",
        "dollars", "cost", "costs", "economy", "trade", "growth", "stock", "revenue",
        "percent", "financial", "increase", "rise", "higher", "investment",
    }),
    ("Politics & Government", {
        "government", "president", "minister", "officials", "party", "election",
        "parliament", "policy", "senate", "congress", "political", "campaign",
        "leader", "administration", "decision", "saying", "suggested",
    }),
    ("Conflict & Security", {
        "military", "forces", "attack", "attacks", "war", "army", "soldiers", "troops",
        "police", "security", "armed", "militants", "weapons", "battle", "defense",
        "killed", "iraq", "israel",
    }),
    ("Sports & Competition", {
        "game", "games", "team", "winning", "final", "championship", "season",
        "league", "match", "player", "coach", "score", "victory", "olympic", "cup",
        "second", "third", "fourth", "first",
    }),
    ("Media & Culture", {
        "show", "shows", "film", "series", "book", "music", "album", "feature",
        "featured", "features", "television", "movie", "stage", "art", "novel",
        "story", "original", "history",
    }),
    ("Nations & Geopolitics", {
        "country", "countries", "united", "states", "europe", "china", "republic",
        "foreign", "international", "western", "nation", "border", "treaty", "south",
    }),
    ("Education & Institutions", {
        "school", "university", "college", "students", "academy", "institute",
        "research", "law", "court", "federal", "state", "california", "york",
        "established", "national", "american",
    }),
    ("Society & Family", {
        "people", "family", "children", "child", "women", "life", "community",
        "parents", "social", "health", "living", "young", "found", "others",
    }),
    ("People & Leadership", {
        "john", "james", "smith", "david", "robert", "richard", "michael", "miller",
        "director", "chief", "chairman", "spokesman", "former", "head", "born",
    }),
    ("Places & Motion", {
        "city", "town", "street", "road", "around", "along", "near", "north",
        "away", "home", "days", "turned", "down", "came", "during",
    }),
    ("Discourse & Actions", {
        "come", "make", "going", "way", "sure", "nothing", "though", "want",
        "think", "know", "take", "give", "made", "still", "well", "time",
    }),
    ("Concepts & Process", {
        "addition", "provide", "example", "particular", "certain", "system",
        "process", "method", "used", "use", "work", "major", "number", "public",
        "including", "both", "part",
    }),
]


def ensure_glove_source() -> None:
    if TXT_PATH.exists():
        print(f"Using cached {TXT_PATH}")
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists() and zipfile.is_zipfile(ZIP_PATH):
        print(f"Using cached {ZIP_PATH}")
        return

    for url in GLOVE_URLS:
        print(f"Downloading {url} -> {ZIP_PATH} ...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "vector-atlas/0.2"})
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


def iter_glove_lines():
    if TXT_PATH.exists():
        print(f"Streaming {TXT_PATH} ...")
        with open(TXT_PATH, "rb") as stream:
            yield from stream
        return

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        member_name = next(
            (name for name in zf.namelist() if name.endswith("glove.6B.100d.txt")),
            None,
        )
        if member_name is None:
            raise RuntimeError("glove.6B.100d.txt not found inside zip")
        print(f"Streaming {member_name} from {ZIP_PATH} ...")
        with zf.open(member_name, "r") as stream:
            yield from stream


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


def write_vocab_sq8(path: Path, dim: int, vectors: list[list[float]], words: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(vectors)
    assert len(words) == n

    normed = [normalize_vec(v) for v in vectors]
    mins = [min(v[d] for v in normed) for d in range(dim)]
    maxs = [max(v[d] for v in normed) for d in range(dim)]
    scales = [(maxs[d] - mins[d]) / 255.0 if maxs[d] - mins[d] > 1e-12 else 1.0 for d in range(dim)]

    with open(path, "wb") as f:
        f.write(b"VQB1")
        f.write(struct.pack("<II", n, dim))
        f.write(struct.pack(f"<{dim}f", *mins))
        f.write(struct.pack(f"<{dim}f", *scales))
        for word in words:
            b = word.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
        codes = bytearray(n * dim)
        offset = 0
        for v in normed:
            for d in range(dim):
                q = round((v[d] - mins[d]) / scales[d])
                codes[offset + d] = 0 if q < 0 else (255 if q > 255 else q)
            offset += dim
        f.write(codes)

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"Wrote {path} ({n} words, dim={dim}, {size_mb:.2f} MiB)")


def normalize_vec(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v))
    if norm <= 1e-12:
        return v[:]
    inv = 1.0 / norm
    return [x * inv for x in v]


def compute_pca_3d(
    vectors: list[list[float]],
) -> tuple[list[list[float]], dict[str, object]]:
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

    # Compute d x d covariance matrix.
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
            for prev in components:
                proj = sum(nxt[j] * prev[j] for j in range(d))
                for j in range(d):
                    nxt[j] -= proj * prev[j]
            vec = normalize_vec(nxt)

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
    pca_payload = {
        "mean": [round(x, 6) for x in mean],
        "components": [[round(x, 6) for x in comp] for comp in components],
        "scale": round(scale, 6),
    }
    coords3d = [
        [round(c[0] * scale, 5), round(c[1] * scale, 5), round(c[2] * scale, 5)]
        for c in raw_coords
    ]
    return coords3d, pca_payload


def kmeans_clusters(
    vectors: list[list[float]], k: int, iters: int = 25
) -> tuple[list[int], list[list[float]]]:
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

    return assignments, centroids


def derive_cluster_names(
    labels: list[str],
    normed_vecs: list[list[float]],
    assignments: list[int],
    centroids: list[list[float]],
) -> list[str]:
    k = len(centroids)
    d = len(centroids[0])

    # Rank representative words per cluster (centroid similarity + frequency balance).
    cluster_rep_words: list[list[str]] = []
    cluster_freq_words: list[list[str]] = []
    for c_idx in range(k):
        scored = []
        freq_words = []
        cent = centroids[c_idx]
        for i, cid in enumerate(assignments):
            if cid != c_idx:
                continue
            freq_words.append(labels[i])
            sim = sum(normed_vecs[i][j] * cent[j] for j in range(d))
            scored.append((sim, -i, labels[i]))
        scored.sort(reverse=True)
        cluster_rep_words.append([w for _, _, w in scored[:20]])
        cluster_freq_words.append(freq_words[:15])

    # Compute (score, cluster_idx, topic_idx) pairs and greedily assign unique semantic labels.
    candidates: list[tuple[float, int, int]] = []
    for c_idx in range(k):
        rep_set = {w: max(1.0, 2.5 - 0.1 * rank) for rank, w in enumerate(cluster_rep_words[c_idx])}
        for rank, w in enumerate(cluster_freq_words[c_idx]):
            rep_set[w] = rep_set.get(w, 0.0) + max(0.5, 1.5 - 0.08 * rank)
        for t_idx, (_, keywords) in enumerate(TOPIC_TAXONOMY):
            score = sum(weight for word, weight in rep_set.items() if word in keywords)
            candidates.append((score, c_idx, t_idx))

    candidates.sort(reverse=True)
    assigned_topics: dict[int, str] = {}
    used_topics: set[int] = set()
    for score, c_idx, t_idx in candidates:
        if score <= 0.0:
            break
        if c_idx in assigned_topics or t_idx in used_topics:
            continue
        assigned_topics[c_idx] = TOPIC_TAXONOMY[t_idx][0]
        used_topics.add(t_idx)

    names: list[str] = []
    for c_idx in range(k):
        top3 = cluster_rep_words[c_idx][:3]
        if c_idx in assigned_topics:
            topic = assigned_topics[c_idx]
        elif len(top3) >= 2:
            topic = f"{top3[0].title()} & {top3[1].title()}"
        elif top3:
            topic = top3[0].title()
        else:
            topic = f"Cluster {c_idx}"
        names.append(f"{topic} ({', '.join(top3)})" if top3 else topic)
    return names


def main() -> None:
    ensure_glove_source()

    vecs_50k: list[list[float]] = []
    labels_50k: list[str] = []

    vecs_3000: list[list[float]] = []
    labels_3000: list[str] = []
    seen_3000: set[str] = set()

    vecs_vocab: list[list[float]] = []
    labels_vocab: list[str] = []
    seen_vocab: set[str] = set()
    remaining_pinned = set(PINNED_VOCAB_WORDS)

    for raw_line in iter_glove_lines():
        parts = raw_line.decode("utf-8", errors="replace").rstrip().split(" ")
        if len(parts) != DIM + 1:
            continue
        word = parts[0]
        vec = [float(x) for x in parts[1:]]

        if len(vecs_50k) < TARGET_50K:
            labels_50k.append(word)
            vecs_50k.append(vec)

        if (
            len(vecs_3000) < TARGET_3000
            and word not in seen_3000
            and word not in STOPWORDS
            and CLEAN_WORD_RE.match(word)
        ):
            seen_3000.add(word)
            labels_3000.append(word)
            vecs_3000.append(vec)

        if word not in seen_vocab and VOCAB_WORD_RE.match(word):
            if len(vecs_vocab) < TARGET_VOCAB_12K or word in remaining_pinned:
                seen_vocab.add(word)
                labels_vocab.append(word)
                vecs_vocab.append(vec)
                remaining_pinned.discard(word)

        if (
            len(vecs_50k) >= TARGET_50K
            and len(vecs_3000) >= TARGET_3000
            and len(vecs_vocab) >= TARGET_VOCAB_12K
            and not remaining_pinned
        ):
            break

    # Trim tail non-pinned words if pinned words pushed vocab slightly past TARGET_VOCAB_12K.
    if len(vecs_vocab) > TARGET_VOCAB_12K:
        extra = len(vecs_vocab) - TARGET_VOCAB_12K
        kept: list[tuple[str, list[float]]] = []
        dropped = 0
        for w, v in reversed(list(zip(labels_vocab, vecs_vocab))):
            if dropped < extra and w not in PINNED_VOCAB_WORDS:
                dropped += 1
                continue
            kept.append((w, v))
        kept.reverse()
        labels_vocab = [w for w, _ in kept]
        vecs_vocab = [v for _, v in kept]

    write_vbin(DATA_DIR / "glove100_50k.vbin", DIM, vecs_50k, labels_50k)
    write_vbin(DATA_DIR / "glove100_3000.vbin", DIM, vecs_3000, labels_3000)
    write_vocab_sq8(DATA_DIR / "glove100_vocab_sq8.bin", DIM, vecs_vocab, labels_vocab)

    print("Computing 3D PCA, k-means clusters, and cluster names for 3,000 semantic words ...")
    normed_3000 = [normalize_vec(v) for v in vecs_3000]
    coords3d, pca_payload = compute_pca_3d(normed_3000)
    clusters, centroids = kmeans_clusters(normed_3000, NUM_CLUSTERS)
    cluster_names = derive_cluster_names(labels_3000, normed_3000, clusters, centroids)

    for cid, cname in enumerate(cluster_names):
        count = sum(1 for c in clusters if c == cid)
        print(f"  Cluster {cid:2d} ({count:3d} words): {cname}")

    meta = {
        "name": "glove-100d-3000",
        "dim": DIM,
        "metric": "Cosine",
        "count": len(labels_3000),
        "labels": labels_3000,
        "coords3d": coords3d,
        "pca": pca_payload,
        "clusters": clusters,
        "cluster_names": cluster_names,
    }
    meta_path = DATA_DIR / "glove100_3000_meta.json"
    meta_path.write_text(json.dumps(meta))
    print(f"Wrote {meta_path} ({meta_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
