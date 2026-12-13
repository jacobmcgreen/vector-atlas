use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Cursor, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::metric::{distance, l2_norm_simd, Metric};
use crate::trace::PcaProjection;

const VQB1_MAGIC: &[u8; 4] = b"VQB1";

/// Errors returned when reading or querying a [`VocabSq8`] vocabulary table.
#[derive(Debug, Error)]
pub enum VocabError {
    #[error("invalid VQB1 magic header")]
    InvalidMagic,
    #[error("vocabulary dimension must be positive")]
    ZeroDim,
    #[error(
        "vocabulary vector length {data_len} does not match words ({words_len}) * dim ({dim})"
    )]
    VectorLengthMismatch {
        data_len: usize,
        words_len: usize,
        dim: usize,
    },
    #[error("corrupt or truncated VQB1 payload")]
    CorruptPayload,
    #[error("query expression is empty")]
    EmptyQuery,
    #[error("no vocabulary tokens matched query '{query}'")]
    NoMatchingTokens { query: String },
    #[error("query terms cancelled out to a zero vector")]
    ZeroResultVector,
    #[error("PCA dimension {pca_dim} does not match vocabulary dimension {vocab_dim}")]
    PcaDimensionMismatch { pca_dim: usize, vocab_dim: usize },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("UTF-8 error in vocabulary word: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
}

/// Output of [`VocabSq8::parse_semantic_query`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticQueryResult {
    /// L2-normalized semantic query embedding in vocabulary space.
    pub vector: Vec<f32>,
    /// Vocabulary words matched in the expression (in order of appearance).
    pub matched_tokens: Vec<String>,
    /// Non-operator tokens from the expression not found in the vocabulary.
    pub unknown_tokens: Vec<String>,
    /// 3D scene coordinates projected via [`PcaProjection`].
    pub coord3d: [f32; 3],
}

/// Compact Int8 scalar-quantized (`VQB1`) word vocabulary for instant semantic search
/// and vector arithmetic (`"king - man + woman"`) in native Rust or browser WASM.
#[derive(Debug, Clone, PartialEq)]
pub struct VocabSq8 {
    dim: usize,
    mins: Vec<f32>,
    scales: Vec<f32>,
    words: Vec<String>,
    codes: Vec<u8>,
    index: HashMap<String, usize>,
}

impl VocabSq8 {
    /// Quantizes row-major `f32` vectors into a [`VocabSq8`] vocabulary.
    pub fn from_vectors(
        dim: usize,
        words: Vec<String>,
        vectors: &[f32],
    ) -> Result<Self, VocabError> {
        if dim == 0 {
            return Err(VocabError::ZeroDim);
        }
        let expected_len = words
            .len()
            .checked_mul(dim)
            .ok_or(VocabError::CorruptPayload)?;
        if vectors.len() != expected_len {
            return Err(VocabError::VectorLengthMismatch {
                data_len: vectors.len(),
                words_len: words.len(),
                dim,
            });
        }

        let count = words.len();
        let mut mins = vec![0.0f32; dim];
        let mut scales = vec![1.0f32; dim];

        if count > 0 {
            mins.copy_from_slice(&vectors[..dim]);
            let mut maxs = vectors[..dim].to_vec();
            for row in vectors.chunks_exact(dim).skip(1) {
                for d in 0..dim {
                    if row[d] < mins[d] {
                        mins[d] = row[d];
                    }
                    if row[d] > maxs[d] {
                        maxs[d] = row[d];
                    }
                }
            }
            for d in 0..dim {
                let span = maxs[d] - mins[d];
                scales[d] = if span > 1e-12 { span / 255.0 } else { 1.0 };
            }
        }

        let mut codes = Vec::with_capacity(expected_len);
        for row in vectors.chunks_exact(dim) {
            for d in 0..dim {
                let q = ((row[d] - mins[d]) / scales[d]).round().clamp(0.0, 255.0);
                codes.push(q as u8);
            }
        }

        let index = build_word_index(&words);
        Ok(Self {
            dim,
            mins,
            scales,
            words,
            codes,
            index,
        })
    }

    /// Reads a [`VocabSq8`] from `VQB1` binary bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VocabError> {
        let mut cursor = Cursor::new(bytes);
        Self::read_vqb1(&mut cursor)
    }

    /// Loads a [`VocabSq8`] from a `VQB1` binary file on disk.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, VocabError> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        Self::read_vqb1(&mut reader)
    }

    /// Serializes this vocabulary into the compact `VQB1` binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let count = self.words.len();
        let word_bytes_est: usize = self.words.iter().map(|w| 4 + w.len()).sum();
        let total_est = 12 + self.dim * 8 + word_bytes_est + self.codes.len();
        let mut out = Vec::with_capacity(total_est);

        out.extend_from_slice(VQB1_MAGIC);
        out.extend_from_slice(&(count as u32).to_le_bytes());
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        for &m in &self.mins {
            out.extend_from_slice(&m.to_le_bytes());
        }
        for &s in &self.scales {
            out.extend_from_slice(&s.to_le_bytes());
        }
        for word in &self.words {
            let b = word.as_bytes();
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        out.extend_from_slice(&self.codes);
        out
    }

    fn read_vqb1<R: Read>(reader: &mut R) -> Result<Self, VocabError> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != VQB1_MAGIC {
            return Err(VocabError::InvalidMagic);
        }

        let count = read_u32(reader)? as usize;
        let dim = read_u32(reader)? as usize;
        if dim == 0 {
            return Err(VocabError::ZeroDim);
        }

        let mins = read_f32_vec(reader, dim)?;
        let scales = read_f32_vec(reader, dim)?;

        let mut words = Vec::with_capacity(count);
        for _ in 0..count {
            let len = read_u32(reader)? as usize;
            let mut str_bytes = vec![0u8; len];
            reader.read_exact(&mut str_bytes)?;
            words.push(String::from_utf8(str_bytes)?);
        }

        let total_codes = count.checked_mul(dim).ok_or(VocabError::CorruptPayload)?;
        let mut codes = vec![0u8; total_codes];
        reader.read_exact(&mut codes)?;

        let index = build_word_index(&words);
        Ok(Self {
            dim,
            mins,
            scales,
            words,
            codes,
            index,
        })
    }

    /// Number of words in the vocabulary.
    #[inline]
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// Returns `true` if the vocabulary contains zero words.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Vector dimensionality.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Approximate in-memory footprint in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.mins.len() * 4
            + self.scales.len() * 4
            + self.codes.len()
            + self.words.iter().map(|w| w.len() + 24).sum::<usize>()
    }

    /// Slice of all vocabulary words in index order.
    #[inline]
    pub fn words(&self) -> &[String] {
        &self.words
    }

    /// Returns `true` if `word` (case-insensitive) exists in the vocabulary.
    pub fn contains(&self, word: &str) -> bool {
        self.word_index(word).is_some()
    }

    /// Looks up the index of `word` (case-insensitive).
    pub fn word_index(&self, word: &str) -> Option<usize> {
        if let Some(&idx) = self.index.get(word) {
            return Some(idx);
        }
        let lower = word.to_ascii_lowercase();
        self.index.get(&lower).copied()
    }

    /// Dequantizes the vector at `id` into `out` (`out.len() == self.dim()`).
    pub fn decode_into(&self, id: usize, out: &mut [f32]) -> bool {
        if id >= self.words.len() || out.len() != self.dim {
            return false;
        }
        let start = id * self.dim;
        let row = &self.codes[start..start + self.dim];
        for d in 0..self.dim {
            out[d] = self.mins[d] + f32::from(row[d]) * self.scales[d];
        }
        true
    }

    /// Dequantizes and returns the vector at `id`.
    pub fn decode_vector(&self, id: usize) -> Option<Vec<f32>> {
        if id >= self.words.len() {
            return None;
        }
        let mut out = vec![0.0f32; self.dim];
        self.decode_into(id, &mut out);
        Some(out)
    }

    /// Dequantizes and returns the vector for `word` (case-insensitive).
    pub fn decode_by_word(&self, word: &str) -> Option<Vec<f32>> {
        let id = self.word_index(word)?;
        self.decode_vector(id)
    }

    /// Parses a free-text phrase or vector-arithmetic expression (`+`/`-`), e.g.
    /// `"king - man + woman"` or `"quantum physics black hole"`, returning an
    /// L2-normalized embedding, matched tokens, and 3D PCA coordinates.
    pub fn parse_semantic_query(
        &self,
        expr: &str,
        pca: &PcaProjection,
    ) -> Result<SemanticQueryResult, VocabError> {
        let trimmed = expr.trim();
        if trimmed.is_empty() {
            return Err(VocabError::EmptyQuery);
        }
        if !pca.mean.is_empty() && pca.mean.len() != self.dim {
            return Err(VocabError::PcaDimensionMismatch {
                pca_dim: pca.mean.len(),
                vocab_dim: self.dim,
            });
        }

        let terms = self.tokenize_expression(trimmed);
        let mut acc = vec![0.0f32; self.dim];
        let mut scratch = vec![0.0f32; self.dim];
        let mut matched_tokens = Vec::new();
        let mut unknown_tokens = Vec::new();

        for (sign, word) in terms {
            if let Some(id) = self.word_index(&word) {
                self.decode_into(id, &mut scratch);
                let norm = l2_norm_simd(&scratch);
                let inv = if norm > f32::EPSILON {
                    sign / norm
                } else {
                    sign
                };
                for d in 0..self.dim {
                    acc[d] += scratch[d] * inv;
                }
                matched_tokens.push(self.words[id].clone());
            } else if !word.is_empty() {
                unknown_tokens.push(word);
            }
        }

        if matched_tokens.is_empty() {
            return Err(VocabError::NoMatchingTokens {
                query: trimmed.to_string(),
            });
        }

        let acc_norm = l2_norm_simd(&acc);
        if acc_norm <= f32::EPSILON {
            return Err(VocabError::ZeroResultVector);
        }
        let inv = 1.0 / acc_norm;
        for x in &mut acc {
            *x *= inv;
        }

        let coord3d = pca.project(&acc);
        Ok(SemanticQueryResult {
            vector: acc,
            matched_tokens,
            unknown_tokens,
            coord3d,
        })
    }

    /// Finds the `k` closest vocabulary words to `query` under Cosine distance,
    /// excluding any words listed in `exclude` (case-insensitive).
    pub fn nearest_words(&self, query: &[f32], k: usize, exclude: &[&str]) -> Vec<(String, f32)> {
        if query.len() != self.dim || k == 0 || self.words.is_empty() {
            return Vec::new();
        }
        let excluded: HashSet<String> = exclude.iter().map(|w| w.to_ascii_lowercase()).collect();
        let mut scratch = vec![0.0f32; self.dim];
        let mut scored: Vec<(f32, usize)> = Vec::with_capacity(self.words.len());

        for (id, word) in self.words.iter().enumerate() {
            if excluded.contains(word) {
                continue;
            }
            self.decode_into(id, &mut scratch);
            let d = distance(Metric::Cosine, query, &scratch);
            scored.push((d, id));
        }

        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        scored
            .into_iter()
            .take(k)
            .map(|(d, id)| (self.words[id].clone(), d))
            .collect()
    }

    fn tokenize_expression(&self, expr: &str) -> Vec<(f32, String)> {
        let mut tokens = Vec::new();
        let mut pending_sign = 1.0f32;

        for raw_chunk in expr.split_whitespace() {
            if raw_chunk == "+" {
                pending_sign = 1.0;
                continue;
            }
            if raw_chunk == "-" {
                pending_sign = -1.0;
                continue;
            }

            let cleaned = strip_outer_punctuation(raw_chunk).to_ascii_lowercase();
            if !cleaned.is_empty() && self.index.contains_key(&cleaned) {
                tokens.push((pending_sign, cleaned));
                pending_sign = 1.0;
                continue;
            }

            let mut local_sign = pending_sign;
            let mut current = String::new();
            for ch in raw_chunk.chars() {
                if ch == '+' || ch == '-' {
                    let word = strip_outer_punctuation(&current).to_ascii_lowercase();
                    if !word.is_empty() {
                        tokens.push((local_sign, word));
                    }
                    current.clear();
                    local_sign = if ch == '-' { -1.0 } else { 1.0 };
                } else {
                    current.push(ch);
                }
            }
            let tail = strip_outer_punctuation(&current).to_ascii_lowercase();
            if !tail.is_empty() {
                tokens.push((local_sign, tail));
            }
            pending_sign = 1.0;
        }

        tokens
    }
}

fn build_word_index(words: &[String]) -> HashMap<String, usize> {
    let mut index = HashMap::with_capacity(words.len());
    for (id, word) in words.iter().enumerate() {
        index.entry(word.to_ascii_lowercase()).or_insert(id);
    }
    index
}

fn strip_outer_punctuation(s: &str) -> &str {
    s.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
}

fn read_u32<R: Read>(reader: &mut R) -> Result<u32, VocabError> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_f32_vec<R: Read>(reader: &mut R, len: usize) -> Result<Vec<f32>, VocabError> {
    let byte_len = len.checked_mul(4).ok_or(VocabError::CorruptPayload)?;
    let mut raw = vec![0u8; byte_len];
    reader.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normalize(v: &[f32]) -> Vec<f32> {
        let n = l2_norm_simd(v);
        v.iter().map(|&x| x / n).collect()
    }

    fn synthetic_analogy_vocab() -> (VocabSq8, PcaProjection) {
        let dim = 8;
        // Axis 0: royalty (+1) vs common (0)
        // Axis 1: male (+1) vs female (-1)
        // Axis 2: geography/capital (+1)
        // Axis 3: japan (+1) vs france (-1)
        let entries: [(&str, [f32; 8]); 7] = [
            ("king", [0.90, 0.70, 0.05, 0.00, 0.12, -0.08, 0.04, 0.02]),
            ("man", [0.05, 0.70, 0.02, 0.00, 0.10, -0.05, 0.03, 0.01]),
            ("woman", [0.05, -0.70, 0.02, 0.00, 0.10, -0.05, 0.03, 0.01]),
            ("queen", [0.90, -0.70, 0.05, 0.00, 0.12, -0.08, 0.04, 0.02]),
            ("paris", [0.00, 0.00, 0.85, -0.75, 0.02, 0.05, -0.02, 0.04]),
            ("france", [0.00, 0.00, 0.10, -0.75, 0.02, 0.04, -0.01, 0.03]),
            ("japan", [0.00, 0.00, 0.10, 0.75, 0.02, 0.04, -0.01, 0.03]),
        ];

        let mut words = Vec::with_capacity(entries.len() + 1);
        let mut flat = Vec::with_capacity((entries.len() + 1) * dim);
        for (w, v) in entries {
            words.push(w.to_string());
            flat.extend_from_slice(&normalize(&v));
        }
        words.push("tokyo".to_string());
        flat.extend_from_slice(&normalize(&[
            0.00, 0.00, 0.85, 0.75, 0.02, 0.05, -0.02, 0.04,
        ]));

        let vocab = VocabSq8::from_vectors(dim, words, &flat).expect("build vocab");
        let pca = PcaProjection {
            mean: vec![0.0; dim],
            components: vec![
                vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            scale: 8.0,
        };
        (vocab, pca)
    }

    #[test]
    fn vqb1_binary_roundtrip_and_error_cases() {
        let (vocab, _) = synthetic_analogy_vocab();
        let bytes = vocab.to_bytes();
        assert_eq!(&bytes[..4], b"VQB1");

        let decoded = VocabSq8::from_bytes(&bytes).expect("decode VQB1");
        assert_eq!(vocab, decoded);
        assert_eq!(decoded.len(), 8);
        assert_eq!(decoded.dim(), 8);
        assert!(decoded.contains("Queen"));

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            VocabSq8::from_bytes(&bad_magic),
            Err(VocabError::InvalidMagic)
        ));

        let truncated = &bytes[..bytes.len() - 5];
        assert!(VocabSq8::from_bytes(truncated).is_err());
    }

    #[test]
    fn king_minus_man_plus_woman_lands_near_queen() {
        let (vocab, pca) = synthetic_analogy_vocab();

        let res = vocab
            .parse_semantic_query("king - man + woman", &pca)
            .expect("semantic arithmetic");
        assert_eq!(res.matched_tokens, vec!["king", "man", "woman"]);
        assert!(res.unknown_tokens.is_empty());
        assert!((l2_norm_simd(&res.vector) - 1.0).abs() < 1e-5);
        assert!(res.coord3d[0] > 0.0 && res.coord3d[1] < 0.0);

        let top = vocab.nearest_words(&res.vector, 3, &["king", "man", "woman"]);
        assert_eq!(top[0].0, "queen");

        // Compact arithmetic without spaces should match identically.
        let compact = vocab
            .parse_semantic_query("king-man+woman", &pca)
            .expect("compact arithmetic");
        assert_eq!(compact.matched_tokens, vec!["king", "man", "woman"]);
        let top_compact = vocab.nearest_words(&compact.vector, 1, &["king", "man", "woman"]);
        assert_eq!(top_compact[0].0, "queen");

        // Capital analogy check.
        let cap = vocab
            .parse_semantic_query("paris - france + japan", &pca)
            .expect("capital analogy");
        let top_cap = vocab.nearest_words(&cap.vector, 1, &["paris", "france", "japan"]);
        assert_eq!(top_cap[0].0, "tokyo");
    }

    #[test]
    fn parse_semantic_query_handles_freetext_unknowns_and_cancellation() {
        let (vocab, pca) = synthetic_analogy_vocab();

        let free = vocab
            .parse_semantic_query("King, Queen! unknownword", &pca)
            .expect("free-text multi-word");
        assert_eq!(free.matched_tokens, vec!["king", "queen"]);
        assert_eq!(free.unknown_tokens, vec!["unknownword"]);
        assert!((l2_norm_simd(&free.vector) - 1.0).abs() < 1e-5);

        assert!(matches!(
            vocab.parse_semantic_query("   ", &pca),
            Err(VocabError::EmptyQuery)
        ));
        assert!(matches!(
            vocab.parse_semantic_query("nonexistent_token", &pca),
            Err(VocabError::NoMatchingTokens { .. })
        ));
        assert!(matches!(
            vocab.parse_semantic_query("king - king", &pca),
            Err(VocabError::ZeroResultVector)
        ));
    }

    #[test]
    fn real_glove_sq8_vocab_if_present_solves_analogies() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("data")
            .join("glove100_vocab_sq8.bin");
        if !path.exists() {
            return;
        }

        let vocab = VocabSq8::load(&path).expect("load real glove100_vocab_sq8.bin");
        assert_eq!(vocab.dim(), 100);
        assert!(vocab.len() >= 12_000);

        let pca = PcaProjection::default();
        let res = vocab
            .parse_semantic_query("king - man + woman", &pca)
            .expect("king - man + woman");
        let top = vocab.nearest_words(&res.vector, 3, &["king", "man", "woman"]);
        assert_eq!(top[0].0, "queen", "expected queen #1, got {top:?}");

        let cap = vocab
            .parse_semantic_query("paris - france + japan", &pca)
            .expect("paris - france + japan");
        let top_cap = vocab.nearest_words(&cap.vector, 3, &["paris", "france", "japan"]);
        assert_eq!(top_cap[0].0, "tokyo", "expected tokyo #1, got {top_cap:?}");
    }
}
