#!/usr/bin/env python3
"""Fetch 1,600 real ArXiv papers across 8 CS categories, embed via SIF (GloVe-100d),
compute 3D PCA projection, and export data/arxiv_1600.vbin + data/arxiv_1600_meta.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data"
RAW_CACHE_PATH = RAW_DIR / "arxiv_papers.json"
ZIP_PATH = RAW_DIR / "glove.6B.zip"
TXT_PATH = RAW_DIR / "glove.6B.100d.txt"

DIM = 100
PAPERS_PER_CAT = 200
SIF_A = 1e-3
TITLE_WEIGHT = 2.5
SEED = 42
MAX_ABSTRACT_CHARS = 380

CATEGORIES: list[tuple[str, str]] = [
    ("cs.AI", "Artificial Intelligence"),
    ("cs.LG", "Machine Learning"),
    ("cs.CL", "Language & LLMs"),
    ("cs.CV", "Computer Vision"),
    ("cs.RO", "Robotics"),
    ("cs.DB", "Databases & Systems"),
    ("cs.CR", "Security & Privacy"),
    ("cs.DC", "Distributed Computing"),
]

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
TOKEN_RE = re.compile(r"[a-z0-9]+")


def clean_ws(text: str) -> str:
    return " ".join(text.split())


def truncate_abstract(text: str, limit: int = MAX_ABSTRACT_CHARS) -> str:
    cleaned = clean_ws(text)
    if len(cleaned) <= limit:
        return cleaned

    # Try cutting at a clean sentence boundary if enough text remains.
    head = cleaned[:limit]
    best_end = -1
    for sep in (". ", "! ", "? "):
        idx = head.rfind(sep)
        if idx >= 200:
            best_end = max(best_end, idx + 1)
    if best_end > 0:
        return cleaned[:best_end].strip()

    # Fallback: cut at word boundary with ellipsis.
    cut = cleaned[: limit - 3].rstrip()
    space_idx = cut.rfind(" ")
    if space_idx > limit // 2:
        cut = cut[:space_idx]
    return cut.rstrip(".,;:") + "..."


def extract_arxiv_id(raw_id: str) -> str:
    stripped = raw_id.strip()
    stripped = re.sub(r"^https?://arxiv\.org/abs/", "", stripped)
    stripped = re.sub(r"v\d+$", "", stripped)
    return stripped


def fetch_atom_page(category: str, start: int, max_results: int) -> list[dict[str, object]]:
    params = urllib.parse.urlencode(
        {
            "search_query": f"cat:{category}",
            "sortBy": "relevance",
            "start": start,
            "max_results": max_results,
        }
    )
    url = f"https://export.arxiv.org/api/query?{params}"

    last_err: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "vector-atlas/0.3 (mailto:dev@vector-atlas.local)"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            entries = root.findall("atom:entry", ATOM_NS)
            parsed: list[dict[str, object]] = []
            for entry in entries:
                id_el = entry.find("atom:id", ATOM_NS)
                title_el = entry.find("atom:title", ATOM_NS)
                summary_el = entry.find("atom:summary", ATOM_NS)
                published_el = entry.find("atom:published", ATOM_NS)
                if id_el is None or title_el is None or summary_el is None:
                    continue
                raw_id = id_el.text or ""
                arxiv_id = extract_arxiv_id(raw_id)
                title = clean_ws(title_el.text or "")
                full_abstract = clean_ws(summary_el.text or "")
                if not arxiv_id or not title or not full_abstract:
                    continue
                authors = []
                for a_el in entry.findall("atom:author", ATOM_NS):
                    name_el = a_el.find("atom:name", ATOM_NS)
                    if name_el is not None and name_el.text:
                        authors.append(clean_ws(name_el.text))
                published = (published_el.text or "2024") if published_el is not None else "2024"
                try:
                    year = int(published[:4])
                except ValueError:
                    year = 2024
                parsed.append(
                    {
                        "arxiv_id": arxiv_id,
                        "title": title,
                        "authors": authors[:5],
                        "year": year,
                        "full_abstract": full_abstract,
                        "url": f"https://arxiv.org/abs/{arxiv_id}",
                    }
                )
            return parsed
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ET.ParseError) as exc:
            last_err = exc
            wait_s = 4.0 * (2**attempt)
            print(f"  ArXiv API retry {attempt + 1}/4 for {category} (start={start}): {exc}; sleeping {wait_s:.1f}s")
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to fetch ArXiv category {category}: {last_err}")


def fetch_all_papers(refresh: bool = False) -> list[dict[str, object]]:
    if not refresh and RAW_CACHE_PATH.exists():
        cached = json.loads(RAW_CACHE_PATH.read_text(encoding="utf-8"))
        if isinstance(cached, list) and len(cached) == len(CATEGORIES) * PAPERS_PER_CAT:
            ids = {p["arxiv_id"] for p in cached}
            if len(ids) == len(cached):
                print(f"Using cached {len(cached)} deduplicated ArXiv papers from {RAW_CACHE_PATH}")
                return cached

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    all_papers: list[dict[str, object]] = []

    for cluster_idx, (cat_code, cat_name) in enumerate(CATEGORIES):
        collected: list[dict[str, object]] = []
        start = 0
        page_size = PAPERS_PER_CAT
        while len(collected) < PAPERS_PER_CAT:
            print(f"Fetching {cat_code} ({cat_name}) start={start} max_results={page_size} ...")
            page = fetch_atom_page(cat_code, start=start, max_results=page_size)
            if not page:
                break
            for item in page:
                aid = str(item["arxiv_id"])
                if aid in seen_ids:
                    continue
                seen_ids.add(aid)
                collected.append(
                    {
                        "id": len(all_papers) + len(collected),
                        "arxiv_id": aid,
                        "title": item["title"],
                        "authors": item["authors"],
                        "year": item["year"],
                        "category": cat_code,
                        "category_name": cat_name,
                        "cluster": cluster_idx,
                        "full_abstract": item["full_abstract"],
                        "abstract_text": truncate_abstract(str(item["full_abstract"])),
                        "url": item["url"],
                    }
                )
                if len(collected) >= PAPERS_PER_CAT:
                    break
            start += page_size
            page_size = 100
            time.sleep(3.2)

        if len(collected) < PAPERS_PER_CAT:
            raise RuntimeError(f"Only collected {len(collected)} unique papers for {cat_code}")
        print(f"  -> {cat_code}: {len(collected)} unique papers (total={len(all_papers) + len(collected)})")
        all_papers.extend(collected)

    RAW_CACHE_PATH.write_text(json.dumps(all_papers, indent=2), encoding="utf-8")
    print(f"Cached {len(all_papers)} raw ArXiv papers to {RAW_CACHE_PATH}")
    return all_papers


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def iter_glove_lines():
    if TXT_PATH.exists():
        print(f"Streaming {TXT_PATH} ...")
        with open(TXT_PATH, "rb") as stream:
            yield from stream
        return
    if not ZIP_PATH.exists() or not zipfile.is_zipfile(ZIP_PATH):
        raise FileNotFoundError(
            f"Cached GloVe archive not found at {ZIP_PATH}; run scripts/prepare_glove.py first."
        )
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        member_name = next(
            (name for name in zf.namelist() if name.endswith("glove.6B.100d.txt")),
            None,
        )
        if member_name is None:
            raise RuntimeError("glove.6B.100d.txt not found inside glove.6B.zip")
        print(f"Streaming {member_name} from {ZIP_PATH} ...")
        with zf.open(member_name, "r") as stream:
            yield from stream


def load_glove_subset(needed_words: set[str]) -> tuple[dict[str, list[float]], dict[str, float]]:
    # GloVe-6B contains ~400k words ordered by decreasing corpus frequency.
    # Harmonic sum H_400000 gives Zipf unigram probabilities p(w) = (1 / rank) / H_N.
    n_vocab = 400_000
    harmonic_n = math.log(n_vocab) + 0.5772156649 + 1.0 / (2.0 * n_vocab)

    vectors: dict[str, list[float]] = {}
    weights: dict[str, float] = {}
    remaining = len(needed_words)

    for rank, raw_line in enumerate(iter_glove_lines(), start=1):
        parts = raw_line.decode("utf-8", errors="replace").rstrip().split(" ")
        if len(parts) != DIM + 1:
            continue
        word = parts[0]
        if word in needed_words and word not in vectors:
            vectors[word] = [float(x) for x in parts[1:]]
            p_w = (1.0 / rank) / harmonic_n
            weights[word] = SIF_A / (SIF_A + p_w)
            remaining -= 1
            if remaining == 0:
                break

    return vectors, weights


def normalize_vec(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v))
    if norm <= 1e-12:
        return v[:]
    inv = 1.0 / norm
    return [x * inv for x in v]


def embed_papers_sif(papers: list[dict[str, object]]) -> list[list[float]]:
    needed_words: set[str] = set()
    paper_tokens: list[tuple[list[str], list[str]]] = []
    for p in papers:
        t_toks = tokenize(str(p["title"]))
        a_toks = tokenize(str(p.get("full_abstract") or p["abstract_text"]))
        needed_words.update(t_toks)
        needed_words.update(a_toks)
        paper_tokens.append((t_toks, a_toks))

    glove_vecs, sif_weights = load_glove_subset(needed_words)
    print(f"Matched {len(glove_vecs)}/{len(needed_words)} unique paper tokens in GloVe-100d")

    raw_embeddings: list[list[float]] = []
    for t_toks, a_toks in paper_tokens:
        acc = [0.0] * DIM
        total_w = 0.0
        for tok in t_toks:
            vec = glove_vecs.get(tok)
            if vec is not None:
                w = TITLE_WEIGHT * sif_weights[tok]
                for d in range(DIM):
                    acc[d] += w * vec[d]
                total_w += w
        for tok in a_toks:
            vec = glove_vecs.get(tok)
            if vec is not None:
                w = sif_weights[tok]
                for d in range(DIM):
                    acc[d] += w * vec[d]
                total_w += w
        if total_w > 1e-12:
            inv_w = 1.0 / total_w
            acc = [x * inv_w for x in acc]
        else:
            acc = [1.0 / math.sqrt(DIM)] * DIM
        raw_embeddings.append(acc)

    # Arora et al. (ICLR 2017): remove top principal component via power iteration.
    n = len(raw_embeddings)
    inv_n = 1.0 / n
    gram = [[0.0] * DIM for _ in range(DIM)]
    for v in raw_embeddings:
        for i in range(DIM):
            vi = v[i]
            row = gram[i]
            for j in range(i, DIM):
                row[j] += vi * v[j]
    for i in range(DIM):
        for j in range(i, DIM):
            gram[i][j] *= inv_n
            gram[j][i] = gram[i][j]

    rng = random.Random(SEED)
    pc1 = normalize_vec([rng.gauss(0.0, 1.0) for _ in range(DIM)])
    for _ in range(80):
        nxt = [sum(gram[i][j] * pc1[j] for j in range(DIM)) for i in range(DIM)]
        pc1 = normalize_vec(nxt)

    final_embeddings: list[list[float]] = []
    for v in raw_embeddings:
        proj = sum(v[d] * pc1[d] for d in range(DIM))
        removed = [v[d] - proj * pc1[d] for d in range(DIM)]
        final_embeddings.append(normalize_vec(removed))

    return final_embeddings


def compute_pca_3d(vectors: list[list[float]]) -> tuple[list[list[float]], dict[str, object]]:
    n = len(vectors)
    d = len(vectors[0])

    mean = [0.0] * d
    for v in vectors:
        for j, x in enumerate(v):
            mean[j] += x
    inv_n = 1.0 / n
    mean = [m * inv_n for m in mean]
    centered = [[v[j] - mean[j] for j in range(d)] for v in vectors]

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

    rng = random.Random(SEED)
    components: list[list[float]] = []
    for _ in range(3):
        vec = normalize_vec([rng.gauss(0.0, 1.0) for _ in range(d)])
        for _ in range(80):
            nxt = [sum(cov[i][j] * vec[j] for j in range(d)) for i in range(d)]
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch ArXiv AI/ML papers and compute SIF + 3D PCA")
    parser.add_argument("--refresh", action="store_true", help="Re-fetch papers from ArXiv Atom API")
    args = parser.parse_args()

    raw_papers = fetch_all_papers(refresh=args.refresh)
    embeddings = embed_papers_sif(raw_papers)
    coords3d, pca_payload = compute_pca_3d(embeddings)

    # Re-index IDs cleanly 0..N-1 and omit full_abstract from exported meta JSON.
    meta_papers = []
    arxiv_ids = []
    titles = []
    clusters = []
    for idx, p in enumerate(raw_papers):
        aid = str(p["arxiv_id"])
        title = str(p["title"])
        cluster = int(p["cluster"])
        abstract_text = truncate_abstract(str(p.get("abstract_text") or p.get("full_abstract") or ""))
        arxiv_ids.append(aid)
        titles.append(title)
        clusters.append(cluster)
        meta_papers.append(
            {
                "id": idx,
                "arxiv_id": aid,
                "title": title,
                "authors": p["authors"],
                "year": int(p["year"]),
                "category": p["category"],
                "category_name": p["category_name"],
                "cluster": cluster,
                "abstract_text": abstract_text,
                "url": p["url"],
            }
        )

    write_vbin(DATA_DIR / "arxiv_1600.vbin", DIM, embeddings, arxiv_ids)

    meta = {
        "name": "ArXiv AI & Systems (1,600 papers)",
        "dim": DIM,
        "metric": "cosine",
        "count": len(meta_papers),
        "labels": titles,
        "clusters": clusters,
        "cluster_names": [cname for _, cname in CATEGORIES],
        "coords3d": coords3d,
        "pca": pca_payload,
        "papers": meta_papers,
    }
    meta_path = DATA_DIR / "arxiv_1600_meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    print(f"Wrote {meta_path} ({meta_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
