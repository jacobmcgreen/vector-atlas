use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::metric::l2_norm_simd;

const VBIN_MAGIC: &[u8; 4] = b"VBIN";
const VBIN_VERSION: u32 = 1;

/// Errors returned when constructing or serializing a [`VectorDataset`].
#[derive(Debug, Error)]
pub enum DatasetError {
    #[error("vector dimension must be positive")]
    ZeroDim,
    #[error("data length {data_len} is not divisible by dim {dim}")]
    UnalignedData { data_len: usize, dim: usize },
    #[error("label count {labels_len} does not match vector count {expected}")]
    LabelCountMismatch { labels_len: usize, expected: usize },
    #[error("invalid vbin magic header")]
    InvalidMagic,
    #[error("unsupported vbin version {0}")]
    UnsupportedVersion(u32),
    #[error("corrupt or truncated vbin payload")]
    CorruptPayload,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("UTF-8 error in label: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
}

/// Row-major dense `f32` vector dataset with optional string labels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorDataset {
    pub dim: usize,
    pub data: Vec<f32>,
    pub labels: Vec<String>,
}

impl VectorDataset {
    /// Creates a new dataset, validating dimension alignment and label count.
    ///
    /// `labels` may be empty (for unlabeled datasets) or have length `data.len() / dim`.
    pub fn new(dim: usize, data: Vec<f32>, labels: Vec<String>) -> Result<Self, DatasetError> {
        if dim == 0 {
            return Err(DatasetError::ZeroDim);
        }
        if !data.len().is_multiple_of(dim) {
            return Err(DatasetError::UnalignedData {
                data_len: data.len(),
                dim,
            });
        }
        let n = data.len() / dim;
        if !labels.is_empty() && labels.len() != n {
            return Err(DatasetError::LabelCountMismatch {
                labels_len: labels.len(),
                expected: n,
            });
        }
        Ok(Self { dim, data, labels })
    }

    /// Number of vectors in the dataset.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len().checked_div(self.dim).unwrap_or(0)
    }

    /// Returns `true` if the dataset contains zero vectors.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the vector slice for `id`.
    #[inline]
    pub fn get(&self, id: usize) -> &[f32] {
        let start = id * self.dim;
        &self.data[start..start + self.dim]
    }

    /// Returns the label for `id` if labels are present.
    #[inline]
    pub fn label(&self, id: usize) -> Option<&str> {
        self.labels.get(id).map(String::as_str)
    }

    /// L2-normalizes every vector in place, leaving zero-norm vectors unchanged.
    pub fn normalize_all(&mut self) {
        if self.dim == 0 {
            return;
        }
        for chunk in self.data.chunks_exact_mut(self.dim) {
            let norm = l2_norm_simd(chunk);
            if norm > f32::EPSILON {
                let inv = 1.0 / norm;
                for x in chunk.iter_mut() {
                    *x *= inv;
                }
            }
        }
    }

    /// Deterministically generates `n` clustered `f32` vectors of dimension `dim`.
    ///
    /// Useful for fast reproducible tests and benchmarks without external downloads.
    pub fn generate_clustered(n: usize, dim: usize, n_clusters: usize, seed: u64) -> Self {
        assert!(dim > 0, "dim must be positive");
        let k_clusters = n_clusters.max(1);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        let mut centers = Vec::with_capacity(k_clusters * dim);
        for _ in 0..k_clusters * dim {
            centers.push(rng.gen_range(-1.0f32..1.0f32));
        }

        let mut data = Vec::with_capacity(n * dim);
        let mut labels = Vec::with_capacity(n);

        for i in 0..n {
            let cid = i % k_clusters;
            let c_offset = cid * dim;
            for d in 0..dim {
                // Approximate zero-mean noise via sum of two uniform draws.
                let noise =
                    (rng.gen_range(-0.25f32..0.25f32) + rng.gen_range(-0.25f32..0.25f32)) * 0.6;
                data.push(centers[c_offset + d] + noise);
            }
            labels.push(format!("c{cid}_{i}"));
        }

        Self { dim, data, labels }
    }

    /// Serializes the dataset into the compact little-endian `.vbin` binary format.
    pub fn to_vbin_bytes(&self) -> Result<Vec<u8>, DatasetError> {
        let mut buf = Vec::new();
        self.write_vbin(&mut buf)?;
        Ok(buf)
    }

    /// Deserializes a dataset from `.vbin` bytes.
    pub fn from_vbin_bytes(bytes: &[u8]) -> Result<Self, DatasetError> {
        let mut cursor = std::io::Cursor::new(bytes);
        Self::read_vbin(&mut cursor)
    }

    /// Saves the dataset to a `.vbin` file.
    pub fn save_vbin(&self, path: impl AsRef<Path>) -> Result<(), DatasetError> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_vbin(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    /// Loads a dataset from a `.vbin` file.
    pub fn load_vbin(path: impl AsRef<Path>) -> Result<Self, DatasetError> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        Self::read_vbin(&mut reader)
    }

    fn write_vbin<W: Write>(&self, writer: &mut W) -> Result<(), DatasetError> {
        if self.dim == 0 {
            return Err(DatasetError::ZeroDim);
        }
        let n = self.len();
        writer.write_all(VBIN_MAGIC)?;
        writer.write_all(&VBIN_VERSION.to_le_bytes())?;
        writer.write_all(&(self.dim as u32).to_le_bytes())?;
        writer.write_all(&(n as u32).to_le_bytes())?;

        for &val in &self.data {
            writer.write_all(&val.to_le_bytes())?;
        }

        writer.write_all(&(self.labels.len() as u32).to_le_bytes())?;
        for label in &self.labels {
            let bytes = label.as_bytes();
            writer.write_all(&(bytes.len() as u32).to_le_bytes())?;
            writer.write_all(bytes)?;
        }
        Ok(())
    }

    fn read_vbin<R: Read>(reader: &mut R) -> Result<Self, DatasetError> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != VBIN_MAGIC {
            return Err(DatasetError::InvalidMagic);
        }

        let version = read_u32(reader)?;
        if version != VBIN_VERSION {
            return Err(DatasetError::UnsupportedVersion(version));
        }

        let dim = read_u32(reader)? as usize;
        let n = read_u32(reader)? as usize;
        if dim == 0 {
            return Err(DatasetError::ZeroDim);
        }

        let total_floats = n.checked_mul(dim).ok_or(DatasetError::CorruptPayload)?;
        let mut raw_floats = vec![0u8; total_floats * 4];
        reader.read_exact(&mut raw_floats)?;

        let mut data = Vec::with_capacity(total_floats);
        for chunk in raw_floats.chunks_exact(4) {
            data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        let label_count = read_u32(reader)? as usize;
        if label_count != 0 && label_count != n {
            return Err(DatasetError::LabelCountMismatch {
                labels_len: label_count,
                expected: n,
            });
        }

        let mut labels = Vec::with_capacity(label_count);
        for _ in 0..label_count {
            let len = read_u32(reader)? as usize;
            let mut str_bytes = vec![0u8; len];
            reader.read_exact(&mut str_bytes)?;
            labels.push(String::from_utf8(str_bytes)?);
        }

        Self::new(dim, data, labels)
    }
}

fn read_u32<R: Read>(reader: &mut R) -> Result<u32, DatasetError> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_clustered_is_deterministic_and_normalizable() {
        let ds1 = VectorDataset::generate_clustered(120, 32, 6, 99);
        let ds2 = VectorDataset::generate_clustered(120, 32, 6, 99);
        assert_eq!(ds1, ds2);
        assert_eq!(ds1.len(), 120);
        assert!(!ds1.is_empty());
        assert_eq!(ds1.get(5).len(), 32);

        let mut normalized = ds1.clone();
        normalized.normalize_all();
        for i in 0..normalized.len() {
            let norm = l2_norm_simd(normalized.get(i));
            assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
        }
    }

    #[test]
    fn vbin_roundtrip_bytes_and_file() {
        let ds = VectorDataset::generate_clustered(50, 16, 4, 7);
        let bytes = ds.to_vbin_bytes().expect("serialize");
        let decoded = VectorDataset::from_vbin_bytes(&bytes).expect("deserialize");
        assert_eq!(ds, decoded);

        let tmp_path =
            std::env::temp_dir().join(format!("ann_core_test_{}_{}.vbin", std::process::id(), 50));
        ds.save_vbin(&tmp_path).expect("save vbin");
        let from_file = VectorDataset::load_vbin(&tmp_path).expect("load vbin");
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(ds, from_file);
    }
}
