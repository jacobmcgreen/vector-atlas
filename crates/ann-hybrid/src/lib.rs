use std::collections::{HashMap, HashSet};

use ann_core::SearchResult;
use serde::{Deserialize, Serialize};

const BM25_K1: f32 = 1.5;
const BM25_B: f32 = 0.75;
const RRF_K: f32 = 60.0;

const STOPWORDS: &[&str] = &[
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "also",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "may",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
];

/// Text representation of a document indexed by [`Bm25Index`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocText {
    pub title: String,
    pub abstract_text: String,
}

/// Scored lexical hit returned by [`Bm25Index::search`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bm25Hit {
    pub id: u32,
    pub score: f32,
}

/// Per-term BM25 score contribution returned by [`Bm25Index::explain`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bm25TermBreakdown {
    pub term: String,
    pub tf: u32,
    pub idf: f32,
    pub score: f32,
}

/// Fused hybrid search hit returned by [`rrf_fuse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RrfHit {
    pub id: u32,
    pub rrf_score: f32,
    pub dense_rank: Option<usize>,
    pub bm25_rank: Option<usize>,
    pub dense_distance: Option<f32>,
    pub bm25_score: Option<f32>,
}

/// Query-grounded abstract sentence excerpt and matched query terms.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundedSnippet {
    pub snippet: String,
    pub matched_terms: Vec<String>,
}

#[derive(Debug, Clone)]
struct Posting {
    doc_id: u32,
    tf: u32,
}

#[derive(Debug, Clone)]
struct TermEntry {
    idf: f32,
    postings: Vec<Posting>,
}

/// From-scratch Okapi BM25 inverted index (`k1 = 1.5`, `b = 0.75`) with 2x title weighting.
#[derive(Debug, Clone)]
pub struct Bm25Index {
    num_docs: usize,
    avg_doc_len: f32,
    doc_lengths: Vec<u32>,
    terms: HashMap<String, TermEntry>,
}

impl Bm25Index {
    /// Builds an inverted index from `docs`, weighting title term frequencies by 2x.
    pub fn build(docs: &[DocText]) -> Self {
        let num_docs = docs.len();
        let mut doc_lengths = Vec::with_capacity(num_docs);
        let mut postings_map: HashMap<String, Vec<Posting>> = HashMap::new();
        let mut total_len: u64 = 0;

        for (doc_idx, doc) in docs.iter().enumerate() {
            let doc_id = doc_idx as u32;
            let mut tf_map: HashMap<String, u32> = HashMap::new();
            let mut dl: u32 = 0;

            for tok in tokenize_terms(&doc.title) {
                *tf_map.entry(tok).or_insert(0) += 2;
                dl += 2;
            }
            for tok in tokenize_terms(&doc.abstract_text) {
                *tf_map.entry(tok).or_insert(0) += 1;
                dl += 1;
            }

            doc_lengths.push(dl);
            total_len += u64::from(dl);

            for (term, tf) in tf_map {
                postings_map
                    .entry(term)
                    .or_default()
                    .push(Posting { doc_id, tf });
            }
        }

        let avg_doc_len = if num_docs == 0 {
            1.0
        } else {
            (total_len as f32 / num_docs as f32).max(1.0)
        };

        let n_f = num_docs as f32;
        let mut terms = HashMap::with_capacity(postings_map.len());
        for (term, postings) in postings_map {
            let df = postings.len() as f32;
            let idf = ((n_f - df + 0.5) / (df + 0.5) + 1.0).ln();
            terms.insert(term, TermEntry { idf, postings });
        }

        Self {
            num_docs,
            avg_doc_len,
            doc_lengths,
            terms,
        }
    }

    /// Number of indexed documents.
    #[inline]
    pub fn len(&self) -> usize {
        self.num_docs
    }

    /// Returns `true` if the index contains zero documents.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_docs == 0
    }

    /// Approximate heap footprint of the inverted index in bytes.
    pub fn memory_bytes(&self) -> usize {
        let doc_len_bytes = self.doc_lengths.capacity() * std::mem::size_of::<u32>();
        let postings_bytes: usize = self
            .terms
            .iter()
            .map(|(term, entry)| {
                term.capacity()
                    + std::mem::size_of::<String>()
                    + std::mem::size_of::<TermEntry>()
                    + entry.postings.capacity() * std::mem::size_of::<Posting>()
            })
            .sum();
        doc_len_bytes + postings_bytes
    }

    /// Searches the inverted index for `query`, returning up to `k` [`Bm25Hit`]s sorted by score.
    ///
    /// When `allowed` is provided, only documents with `allowed[id] == true` are returned.
    pub fn search(&self, query: &str, k: usize, allowed: Option<&[bool]>) -> Vec<Bm25Hit> {
        if self.num_docs == 0 || k == 0 {
            return Vec::new();
        }
        if let Some(mask) = allowed {
            assert_eq!(mask.len(), self.num_docs, "allowed mask length mismatch");
        }

        let query_terms = tokenize_terms(query);
        if query_terms.is_empty() {
            return Vec::new();
        }

        let mut scores = vec![0.0f32; self.num_docs];
        let mut seen_flags = vec![false; self.num_docs];
        let mut touched = Vec::new();

        for q_term in query_terms {
            let Some(entry) = self.terms.get(&q_term) else {
                continue;
            };
            let idf = entry.idf;
            for posting in &entry.postings {
                let idx = posting.doc_id as usize;
                if let Some(mask) = allowed {
                    if !mask[idx] {
                        continue;
                    }
                }
                let tf = posting.tf as f32;
                let dl = self.doc_lengths[idx] as f32;
                let norm = BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / self.avg_doc_len));
                let term_score = idf * ((tf * (BM25_K1 + 1.0)) / (tf + norm));

                if !seen_flags[idx] {
                    seen_flags[idx] = true;
                    touched.push(posting.doc_id);
                }
                scores[idx] += term_score;
            }
        }

        let mut hits: Vec<Bm25Hit> = touched
            .into_iter()
            .filter_map(|id| {
                let score = scores[id as usize];
                if score > 0.0 {
                    Some(Bm25Hit { id, score })
                } else {
                    None
                }
            })
            .collect();

        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        hits.truncate(k);
        hits
    }

    /// Computes per-term BM25 contributions for `doc_id` given `query`, sorted descending by score.
    pub fn explain(&self, query: &str, doc_id: usize) -> Vec<Bm25TermBreakdown> {
        if self.num_docs == 0 || doc_id >= self.num_docs {
            return Vec::new();
        }
        let query_terms = tokenize_terms(query);
        if query_terms.is_empty() {
            return Vec::new();
        }

        let target_id = doc_id as u32;
        let dl = self.doc_lengths[doc_id] as f32;
        let norm = BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / self.avg_doc_len));
        let mut by_term: HashMap<String, Bm25TermBreakdown> = HashMap::new();

        for q_term in query_terms {
            let Some(entry) = self.terms.get(&q_term) else {
                continue;
            };
            let Ok(pos) = entry
                .postings
                .binary_search_by_key(&target_id, |p| p.doc_id)
            else {
                continue;
            };
            let tf_u32 = entry.postings[pos].tf;
            let tf = tf_u32 as f32;
            let term_score = entry.idf * ((tf * (BM25_K1 + 1.0)) / (tf + norm));
            if term_score <= 0.0 {
                continue;
            }
            by_term
                .entry(q_term.clone())
                .and_modify(|existing| existing.score += term_score)
                .or_insert(Bm25TermBreakdown {
                    term: q_term,
                    tf: tf_u32,
                    idf: entry.idf,
                    score: term_score,
                });
        }

        let mut breakdown: Vec<Bm25TermBreakdown> = by_term.into_values().collect();
        breakdown.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.term.cmp(&b.term))
        });
        breakdown
    }
}

/// Combines dense ANN [`SearchResult`]s and lexical [`Bm25Hit`]s using Reciprocal Rank Fusion
/// (`score = 1 / (60 + rank_dense) + 1 / (60 + rank_bm25)` with 1-based ranks).
pub fn rrf_fuse(dense: &[SearchResult], bm25: &[Bm25Hit], k: usize) -> Vec<RrfHit> {
    if k == 0 || (dense.is_empty() && bm25.is_empty()) {
        return Vec::new();
    }

    let mut by_id: HashMap<u32, RrfHit> = HashMap::with_capacity(dense.len() + bm25.len());

    for (idx, res) in dense.iter().enumerate() {
        let rank = idx + 1;
        let entry = by_id.entry(res.id).or_insert(RrfHit {
            id: res.id,
            rrf_score: 0.0,
            dense_rank: None,
            bm25_rank: None,
            dense_distance: None,
            bm25_score: None,
        });
        if entry.dense_rank.is_none() {
            entry.dense_rank = Some(rank);
            entry.dense_distance = Some(res.distance);
            entry.rrf_score += 1.0 / (RRF_K + rank as f32);
        }
    }

    for (idx, hit) in bm25.iter().enumerate() {
        let rank = idx + 1;
        let entry = by_id.entry(hit.id).or_insert(RrfHit {
            id: hit.id,
            rrf_score: 0.0,
            dense_rank: None,
            bm25_rank: None,
            dense_distance: None,
            bm25_score: None,
        });
        if entry.bm25_rank.is_none() {
            entry.bm25_rank = Some(rank);
            entry.bm25_score = Some(hit.score);
            entry.rrf_score += 1.0 / (RRF_K + rank as f32);
        }
    }

    let mut fused: Vec<RrfHit> = by_id.into_values().collect();
    fused.sort_by(|a, b| {
        b.rrf_score
            .total_cmp(&a.rrf_score)
            .then_with(|| a.id.cmp(&b.id))
    });
    fused.truncate(k);
    fused
}

/// Splits `abstract_text` into sentences, selects the sentence with the highest query-term
/// overlap, and returns the snippet alongside the matched query terms.
pub fn extract_grounded_snippet(abstract_text: &str, query: &str) -> GroundedSnippet {
    let trimmed = abstract_text.trim();
    if trimmed.is_empty() {
        return GroundedSnippet {
            snippet: String::new(),
            matched_terms: Vec::new(),
        };
    }

    let query_terms = unique_query_terms(query);
    let sentences = split_sentences(trimmed);
    if sentences.is_empty() {
        return GroundedSnippet {
            snippet: trimmed.to_string(),
            matched_terms: Vec::new(),
        };
    }

    let mut best_idx = 0usize;
    let mut best_unique = 0usize;
    let mut best_total = 0usize;
    let mut best_matched: Vec<String> = Vec::new();

    for (idx, sentence) in sentences.iter().enumerate() {
        let sent_tokens = tokenize_terms(sentence);
        let mut unique_hits = 0usize;
        let mut total_hits = 0usize;
        let mut matched = Vec::new();

        for q_term in &query_terms {
            let count = sent_tokens
                .iter()
                .filter(|t| terms_match(t, q_term))
                .count();
            if count > 0 {
                unique_hits += 1;
                total_hits += count;
                matched.push(q_term.clone());
            }
        }

        if (unique_hits, total_hits) > (best_unique, best_total) {
            best_idx = idx;
            best_unique = unique_hits;
            best_total = total_hits;
            best_matched = matched;
        }
    }

    GroundedSnippet {
        snippet: sentences[best_idx].clone(),
        matched_terms: best_matched,
    }
}

/// Lowercase alphanumeric tokenizer with English stop-word filtering.
pub fn tokenize_terms(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
        } else if !current.is_empty() {
            if is_valid_token(&current) {
                tokens.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        }
    }
    if !current.is_empty() && is_valid_token(&current) {
        tokens.push(current);
    }
    tokens
}

fn is_valid_token(tok: &str) -> bool {
    tok.len() >= 2 && !is_stopword(tok)
}

fn is_stopword(tok: &str) -> bool {
    STOPWORDS.binary_search(&tok).is_ok()
}

fn unique_query_terms(query: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for tok in tokenize_terms(query) {
        if seen.insert(tok.clone()) {
            out.push(tok);
        }
    }
    out
}

fn terms_match(doc_tok: &str, query_tok: &str) -> bool {
    if doc_tok == query_tok {
        return true;
    }
    if doc_tok.len() >= 5 && query_tok.len() >= 5 {
        return doc_tok.starts_with(query_tok) || query_tok.starts_with(doc_tok);
    }
    false
}

fn split_sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut sentences = Vec::new();
    let mut start = 0usize;

    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if matches!(ch, '.' | '!' | '?') {
            let next_is_space = i + 1 < chars.len() && chars[i + 1].is_whitespace();
            let prev_is_digit = i > 0 && chars[i - 1].is_ascii_digit();
            let next_after_space_upper_or_digit = if i + 2 < chars.len() {
                let mut k = i + 1;
                while k < chars.len() && chars[k].is_whitespace() {
                    k += 1;
                }
                k < chars.len()
                    && (chars[k].is_uppercase()
                        || chars[k].is_ascii_digit()
                        || matches!(chars[k], '"' | '\'' | '('))
            } else {
                false
            };

            let prefix: String = chars[start..=i].iter().collect();
            let lower_prefix = prefix.to_ascii_lowercase();
            let is_abbrev = lower_prefix.ends_with("et al.")
                || lower_prefix.ends_with("e.g.")
                || lower_prefix.ends_with("i.e.")
                || lower_prefix.ends_with("fig.")
                || lower_prefix.ends_with("vs.");

            if next_is_space && next_after_space_upper_or_digit && !is_abbrev && !prev_is_digit {
                let seg: String = chars[start..=i].iter().collect();
                let seg_trimmed = seg.trim();
                if !seg_trimmed.is_empty() {
                    sentences.push(seg_trimmed.to_string());
                }
                start = i + 1;
            }
        }
        i += 1;
    }

    if start < chars.len() {
        let tail: String = chars[start..].iter().collect();
        let tail_trimmed = tail.trim();
        if !tail_trimmed.is_empty() {
            sentences.push(tail_trimmed.to_string());
        }
    }

    sentences
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_docs() -> Vec<DocText> {
        vec![
            DocText {
                title: "FlashAttention: Fast and Memory-Efficient Exact Attention".to_string(),
                abstract_text: "Transformers are slow on long sequences due to quadratic attention. We use IO-aware tiling on GPU SRAM to cut HBM memory bandwidth overhead.".to_string(),
            },
            DocText {
                title: "Sparse Mixture of Experts Routing at Scale".to_string(),
                abstract_text: "We study token routing strategies in sparse mixture of experts language models to balance compute across accelerator devices.".to_string(),
            },
            DocText {
                title: "Byzantine Consensus in Distributed Databases".to_string(),
                abstract_text: "Modern distributed databases require fault-tolerant consensus protocols under network partitions and adversarial message delays.".to_string(),
            },
            DocText {
                title: "GPU Memory Hierarchy for Deep Learning".to_string(),
                abstract_text: "An empirical survey of memory allocation and bandwidth utilization in modern GPU training workloads.".to_string(),
            },
        ]
    }

    #[test]
    fn bm25_ranks_title_boost_and_relevant_docs_highest() {
        let docs = sample_docs();
        let index = Bm25Index::build(&docs);
        assert_eq!(index.len(), 4);
        assert!(index.memory_bytes() > 0);

        let hits = index.search("FlashAttention GPU memory bandwidth", 4, None);
        assert!(!hits.is_empty());
        assert_eq!(
            hits[0].id, 0,
            "expected FlashAttention doc #0 first, got {hits:?}"
        );

        let moe_hits = index.search("sparse mixture experts routing", 4, None);
        assert_eq!(moe_hits[0].id, 1);
    }

    #[test]
    fn bm25_respects_allowed_filter_mask() {
        let docs = sample_docs();
        let index = Bm25Index::build(&docs);
        let allowed = vec![false, true, false, true];

        let hits = index.search("GPU memory bandwidth", 4, Some(&allowed));
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, 3);
    }

    #[test]
    fn rrf_fusion_combines_dense_and_bm25_ranks() {
        let dense = vec![
            SearchResult {
                id: 10,
                distance: 0.12,
            },
            SearchResult {
                id: 20,
                distance: 0.18,
            },
            SearchResult {
                id: 30,
                distance: 0.25,
            },
        ];
        let bm25 = vec![
            Bm25Hit { id: 20, score: 8.5 },
            Bm25Hit { id: 40, score: 6.1 },
            Bm25Hit { id: 10, score: 4.0 },
        ];

        let fused = rrf_fuse(&dense, &bm25, 4);
        assert_eq!(fused.len(), 4);
        // Doc 20 is dense #2 + bm25 #1 -> 1/62 + 1/61, beating doc 10 (dense #1 + bm25 #3 -> 1/61 + 1/63).
        assert_eq!(fused[0].id, 20);
        assert_eq!(fused[0].dense_rank, Some(2));
        assert_eq!(fused[0].bm25_rank, Some(1));
        assert!((fused[0].dense_distance.unwrap() - 0.18).abs() < 1e-6);
        assert!((fused[0].bm25_score.unwrap() - 8.5).abs() < 1e-6);
        let expected_rrf = 1.0 / 62.0 + 1.0 / 61.0;
        assert!((fused[0].rrf_score - expected_rrf).abs() < 1e-6);

        // Doc 40 only appeared in BM25 (#2).
        let d40 = fused.iter().find(|h| h.id == 40).unwrap();
        assert_eq!(d40.dense_rank, None);
        assert_eq!(d40.bm25_rank, Some(2));
        assert!((d40.rrf_score - 1.0 / 62.0).abs() < 1e-6);
    }

    #[test]
    fn grounded_snippet_selects_highest_overlap_sentence() {
        let docs = sample_docs();
        let res = extract_grounded_snippet(&docs[0].abstract_text, "GPU HBM memory bandwidth");
        assert!(res.snippet.contains("IO-aware tiling on GPU SRAM"));
        assert_eq!(res.matched_terms, vec!["gpu", "hbm", "memory", "bandwidth"]);

        let fallback = extract_grounded_snippet(&docs[2].abstract_text, "unrelated xyzzy");
        assert!(fallback.snippet.contains("Modern distributed databases"));
        assert!(fallback.matched_terms.is_empty());
    }

    #[test]
    fn bm25_explain_returns_sorted_breakdown_matching_search_score() {
        let docs = sample_docs();
        let index = Bm25Index::build(&docs);

        let query = "FlashAttention GPU memory bandwidth";
        let hits = index.search(query, 4, None);
        let doc0_hit = hits.iter().find(|h| h.id == 0).expect("doc 0 hit");

        let breakdown = index.explain(query, 0);
        assert_eq!(breakdown.len(), 4);
        for w in breakdown.windows(2) {
            assert!(w[0].score >= w[1].score, "expected descending scores");
        }

        let sum_score: f32 = breakdown.iter().map(|b| b.score).sum();
        assert!(
            (sum_score - doc0_hit.score).abs() < 1e-5,
            "explain sum {sum_score} != search score {}",
            doc0_hit.score
        );

        // Title terms receive 2x tf weight ("flashattention" in title -> tf=2).
        let fa = breakdown
            .iter()
            .find(|b| b.term == "flashattention")
            .expect("flashattention term");
        assert_eq!(fa.tf, 2);
        assert!(fa.idf > 0.0);

        // Edge cases: out-of-bounds doc_id, empty query, no-match query.
        assert!(index.explain(query, 99).is_empty());
        assert!(index.explain("   ", 0).is_empty());
        assert!(index.explain("nonexistent xyzzy", 0).is_empty());
    }
}
