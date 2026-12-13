use serde::{Deserialize, Serialize};

/// Distance metric used by all ANN indices.
///
/// Lower distance always means closer/more similar across all metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Metric {
    /// Squared Euclidean distance: sum_i (a[i] - b[i])^2.
    L2,
    /// Cosine distance: 1.0 - cosine_similarity(a, b).
    Cosine,
    /// Negative inner product: -sum_i (a[i] * b[i]).
    Dot,
}

impl Metric {
    /// Computes distance between two equal-length vectors using SIMD kernels.
    #[inline]
    pub fn distance(self, a: &[f32], b: &[f32]) -> f32 {
        distance(self, a, b)
    }
}

/// Computes the distance between `a` and `b` under `metric`.
///
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn distance(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "vector length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    match metric {
        Metric::L2 => l2_squared_simd(a, b),
        Metric::Dot => -dot_simd(a, b),
        Metric::Cosine => {
            let (dot, norm_a_sq, norm_b_sq) = dot_and_norms_sq(a, b);
            let denom = (norm_a_sq * norm_b_sq).sqrt();
            if denom <= f32::EPSILON {
                1.0
            } else {
                let sim = (dot / denom).clamp(-1.0, 1.0);
                1.0 - sim
            }
        }
    }
}

/// Computes squared Euclidean (L2^2) distance between `a` and `b`.
///
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn l2_squared_simd(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector length mismatch");

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { return l2_squared_neon(a, b) }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: simd128 is enabled at compile time via target_feature.
        unsafe { return l2_squared_wasm_simd128(a, b) }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2 and fma availability was just checked at runtime.
            unsafe { return l2_squared_avx2_fma(a, b) }
        }
    }

    #[allow(unreachable_code)]
    l2_squared_scalar(a, b)
}

/// Computes inner product `sum_i a[i] * b[i]`.
///
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn dot_simd(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector length mismatch");

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { return dot_neon(a, b) }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: simd128 is enabled at compile time via target_feature.
        unsafe { return dot_wasm_simd128(a, b) }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2 and fma availability was just checked at runtime.
            unsafe { return dot_avx2_fma(a, b) }
        }
    }

    #[allow(unreachable_code)]
    dot_scalar(a, b)
}

/// Computes the L2 norm `sqrt(sum_i a[i]^2)` of `a`.
#[inline]
pub fn l2_norm_simd(a: &[f32]) -> f32 {
    dot_simd(a, a).max(0.0).sqrt()
}

#[inline]
fn dot_and_norms_sq(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { return dot_and_norms_sq_neon(a, b) }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: simd128 is enabled at compile time via target_feature.
        unsafe { return dot_and_norms_sq_wasm_simd128(a, b) }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2 and fma availability was just checked at runtime.
            unsafe { return dot_and_norms_sq_avx2_fma(a, b) }
        }
    }

    #[allow(unreachable_code)]
    (dot_scalar(a, b), dot_scalar(a, a), dot_scalar(b, b))
}

#[inline]
fn l2_squared_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;

    let chunks = a.len() / 4;
    let mut i = 0;
    for _ in 0..chunks {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        sum0 += d0 * d0;
        sum1 += d1 * d1;
        sum2 += d2 * d2;
        sum3 += d3 * d3;
        i += 4;
    }

    let mut total = (sum0 + sum1) + (sum2 + sum3);
    while i < a.len() {
        let d = a[i] - b[i];
        total += d * d;
        i += 1;
    }
    total
}

#[inline]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;

    let chunks = a.len() / 4;
    let mut i = 0;
    for _ in 0..chunks {
        sum0 += a[i] * b[i];
        sum1 += a[i + 1] * b[i + 1];
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
        i += 4;
    }

    let mut total = (sum0 + sum1) + (sum2 + sum3);
    while i < a.len() {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn l2_squared_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    while i + 16 <= n {
        let va0 = vld1q_f32(pa.add(i));
        let vb0 = vld1q_f32(pb.add(i));
        let d0 = vsubq_f32(va0, vb0);
        acc0 = vfmaq_f32(acc0, d0, d0);

        let va1 = vld1q_f32(pa.add(i + 4));
        let vb1 = vld1q_f32(pb.add(i + 4));
        let d1 = vsubq_f32(va1, vb1);
        acc1 = vfmaq_f32(acc1, d1, d1);

        let va2 = vld1q_f32(pa.add(i + 8));
        let vb2 = vld1q_f32(pb.add(i + 8));
        let d2 = vsubq_f32(va2, vb2);
        acc2 = vfmaq_f32(acc2, d2, d2);

        let va3 = vld1q_f32(pa.add(i + 12));
        let vb3 = vld1q_f32(pb.add(i + 12));
        let d3 = vsubq_f32(va3, vb3);
        acc3 = vfmaq_f32(acc3, d3, d3);

        i += 16;
    }

    let mut acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    while i + 4 <= n {
        let va = vld1q_f32(pa.add(i));
        let vb = vld1q_f32(pb.add(i));
        let d = vsubq_f32(va, vb);
        acc = vfmaq_f32(acc, d, d);
        i += 4;
    }

    let mut total = vaddvq_f32(acc);
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        total += d * d;
        i += 1;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    while i + 16 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
        i += 16;
    }

    let mut acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    while i + 4 <= n {
        acc = vfmaq_f32(acc, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        i += 4;
    }

    let mut total = vaddvq_f32(acc);
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_and_norms_sq_neon(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    use std::arch::aarch64::*;

    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;

    let mut acc_ab = vdupq_n_f32(0.0);
    let mut acc_aa = vdupq_n_f32(0.0);
    let mut acc_bb = vdupq_n_f32(0.0);

    while i + 4 <= n {
        let va = vld1q_f32(pa.add(i));
        let vb = vld1q_f32(pb.add(i));
        acc_ab = vfmaq_f32(acc_ab, va, vb);
        acc_aa = vfmaq_f32(acc_aa, va, va);
        acc_bb = vfmaq_f32(acc_bb, vb, vb);
        i += 4;
    }

    let mut dot = vaddvq_f32(acc_ab);
    let mut na = vaddvq_f32(acc_aa);
    let mut nb = vaddvq_f32(acc_bb);

    while i < n {
        let va = *pa.add(i);
        let vb = *pb.add(i);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        i += 1;
    }
    (dot, na, nb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn hsum_avx(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let low = _mm256_castps256_ps128(v);
    let high = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(low, high);
    let shuf = _mm_movehl_ps(sum128, sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps(sums, sums, 0x55);
    let sum = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn l2_squared_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    while i + 16 <= n {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);

        let d1 = _mm256_sub_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
        );
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);

        i += 16;
    }

    let mut acc = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let d = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
        acc = _mm256_fmadd_ps(d, d, acc);
        i += 8;
    }

    let mut total = hsum_avx(acc);
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        total += d * d;
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            acc1,
        );
        i += 16;
    }

    let mut acc = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc);
        i += 8;
    }

    let mut total = hsum_avx(acc);
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_and_norms_sq_avx2_fma(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    use std::arch::x86_64::*;

    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;

    let mut acc_ab = _mm256_setzero_ps();
    let mut acc_aa = _mm256_setzero_ps();
    let mut acc_bb = _mm256_setzero_ps();

    while i + 8 <= n {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        acc_ab = _mm256_fmadd_ps(va, vb, acc_ab);
        acc_aa = _mm256_fmadd_ps(va, va, acc_aa);
        acc_bb = _mm256_fmadd_ps(vb, vb, acc_bb);
        i += 8;
    }

    let mut dot = hsum_avx(acc_ab);
    let mut na = hsum_avx(acc_aa);
    let mut nb = hsum_avx(acc_bb);

    while i < n {
        let va = *pa.add(i);
        let vb = *pb.add(i);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        i += 1;
    }
    (dot, na, nb)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn hsum_wasm_f32x4(v: core::arch::wasm32::v128) -> f32 {
    use core::arch::wasm32::*;
    (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
        + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn l2_squared_wasm_simd128(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::wasm32::*;

    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;

    let mut acc0 = f32x4_splat(0.0);
    let mut acc1 = f32x4_splat(0.0);
    let mut acc2 = f32x4_splat(0.0);
    let mut acc3 = f32x4_splat(0.0);

    while i + 16 <= n {
        let d0 = f32x4_sub(
            v128_load(pa.add(i) as *const v128),
            v128_load(pb.add(i) as *const v128),
        );
        acc0 = f32x4_add(acc0, f32x4_mul(d0, d0));

        let d1 = f32x4_sub(
            v128_load(pa.add(i + 4) as *const v128),
            v128_load(pb.add(i + 4) as *const v128),
        );
        acc1 = f32x4_add(acc1, f32x4_mul(d1, d1));

        let d2 = f32x4_sub(
            v128_load(pa.add(i + 8) as *const v128),
            v128_load(pb.add(i + 8) as *const v128),
        );
        acc2 = f32x4_add(acc2, f32x4_mul(d2, d2));

        let d3 = f32x4_sub(
            v128_load(pa.add(i + 12) as *const v128),
            v128_load(pb.add(i + 12) as *const v128),
        );
        acc3 = f32x4_add(acc3, f32x4_mul(d3, d3));

        i += 16;
    }

    let mut acc = f32x4_add(f32x4_add(acc0, acc1), f32x4_add(acc2, acc3));
    while i + 4 <= n {
        let d = f32x4_sub(
            v128_load(pa.add(i) as *const v128),
            v128_load(pb.add(i) as *const v128),
        );
        acc = f32x4_add(acc, f32x4_mul(d, d));
        i += 4;
    }

    let mut total = hsum_wasm_f32x4(acc);
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        total += d * d;
        i += 1;
    }
    total
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn dot_wasm_simd128(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::wasm32::*;

    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;

    let mut acc0 = f32x4_splat(0.0);
    let mut acc1 = f32x4_splat(0.0);
    let mut acc2 = f32x4_splat(0.0);
    let mut acc3 = f32x4_splat(0.0);

    while i + 16 <= n {
        acc0 = f32x4_add(
            acc0,
            f32x4_mul(
                v128_load(pa.add(i) as *const v128),
                v128_load(pb.add(i) as *const v128),
            ),
        );
        acc1 = f32x4_add(
            acc1,
            f32x4_mul(
                v128_load(pa.add(i + 4) as *const v128),
                v128_load(pb.add(i + 4) as *const v128),
            ),
        );
        acc2 = f32x4_add(
            acc2,
            f32x4_mul(
                v128_load(pa.add(i + 8) as *const v128),
                v128_load(pb.add(i + 8) as *const v128),
            ),
        );
        acc3 = f32x4_add(
            acc3,
            f32x4_mul(
                v128_load(pa.add(i + 12) as *const v128),
                v128_load(pb.add(i + 12) as *const v128),
            ),
        );
        i += 16;
    }

    let mut acc = f32x4_add(f32x4_add(acc0, acc1), f32x4_add(acc2, acc3));
    while i + 4 <= n {
        acc = f32x4_add(
            acc,
            f32x4_mul(
                v128_load(pa.add(i) as *const v128),
                v128_load(pb.add(i) as *const v128),
            ),
        );
        i += 4;
    }

    let mut total = hsum_wasm_f32x4(acc);
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn dot_and_norms_sq_wasm_simd128(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    use core::arch::wasm32::*;

    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;

    let mut acc_ab = f32x4_splat(0.0);
    let mut acc_aa = f32x4_splat(0.0);
    let mut acc_bb = f32x4_splat(0.0);

    while i + 4 <= n {
        let va = v128_load(pa.add(i) as *const v128);
        let vb = v128_load(pb.add(i) as *const v128);
        acc_ab = f32x4_add(acc_ab, f32x4_mul(va, vb));
        acc_aa = f32x4_add(acc_aa, f32x4_mul(va, va));
        acc_bb = f32x4_add(acc_bb, f32x4_mul(vb, vb));
        i += 4;
    }

    let mut dot = hsum_wasm_f32x4(acc_ab);
    let mut na = hsum_wasm_f32x4(acc_aa);
    let mut nb = hsum_wasm_f32x4(acc_bb);

    while i < n {
        let va = *pa.add(i);
        let vb = *pb.add(i);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        i += 1;
    }
    (dot, na, nb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn naive_l2_f64(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum()
    }

    fn naive_dot_f64(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum()
    }

    fn naive_cosine_f64(a: &[f32], b: &[f32]) -> f64 {
        let dot = naive_dot_f64(a, b);
        let na = naive_dot_f64(a, a).sqrt();
        let nb = naive_dot_f64(b, b).sqrt();
        if na * nb <= f64::from(f32::EPSILON) {
            1.0
        } else {
            1.0 - (dot / (na * nb)).clamp(-1.0, 1.0)
        }
    }

    #[test]
    fn simd_parity_across_dimensions() {
        let dims = [1, 3, 7, 15, 16, 31, 64, 100, 128, 131, 257];
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        for &dim in &dims {
            for _ in 0..8 {
                let a: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.5f32..1.5f32)).collect();
                let b: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.5f32..1.5f32)).collect();

                let l2_got = f64::from(l2_squared_simd(&a, &b));
                let l2_ref = naive_l2_f64(&a, &b);
                assert!(
                    (l2_got - l2_ref).abs() < 1e-4,
                    "L2 parity mismatch at dim={dim}: got={l2_got} ref={l2_ref}"
                );

                let dot_got = f64::from(dot_simd(&a, &b));
                let dot_ref = naive_dot_f64(&a, &b);
                assert!(
                    (dot_got - dot_ref).abs() < 1e-4,
                    "Dot parity mismatch at dim={dim}: got={dot_got} ref={dot_ref}"
                );

                let norm_got = f64::from(l2_norm_simd(&a));
                let norm_ref = naive_dot_f64(&a, &a).sqrt();
                assert!(
                    (norm_got - norm_ref).abs() < 1e-4,
                    "Norm parity mismatch at dim={dim}: got={norm_got} ref={norm_ref}"
                );

                let cos_got = f64::from(distance(Metric::Cosine, &a, &b));
                let cos_ref = naive_cosine_f64(&a, &b);
                assert!(
                    (cos_got - cos_ref).abs() < 1e-4,
                    "Cosine parity mismatch at dim={dim}: got={cos_got} ref={cos_ref}"
                );

                let dot_dist_got = f64::from(distance(Metric::Dot, &a, &b));
                assert!(
                    (dot_dist_got + dot_ref).abs() < 1e-4,
                    "Dot distance mismatch at dim={dim}"
                );

                let l2_dist_got = f64::from(distance(Metric::L2, &a, &b));
                assert!(
                    (l2_dist_got - l2_ref).abs() < 1e-4,
                    "L2 distance mismatch at dim={dim}"
                );
            }
        }
    }

    #[test]
    fn cosine_handles_zero_norms_safely() {
        let zero = vec![0.0f32; 37];
        let nonzero = vec![1.0f32; 37];

        let d1 = distance(Metric::Cosine, &zero, &nonzero);
        let d2 = distance(Metric::Cosine, &nonzero, &zero);
        let d3 = distance(Metric::Cosine, &zero, &zero);
        let d_self = distance(Metric::Cosine, &nonzero, &nonzero);

        assert!((d1 - 1.0).abs() < 1e-6);
        assert!((d2 - 1.0).abs() < 1e-6);
        assert!((d3 - 1.0).abs() < 1e-6);
        assert!(d_self.abs() < 1e-6);
        assert!(l2_norm_simd(&zero).abs() < 1e-6);
    }
}
