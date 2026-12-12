use ann_core::l2_squared_simd;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

/// Output of k-means clustering: flattened row-major centroids `[k, dim]`
/// and per-point cluster assignments `[n]`.
pub(crate) struct KMeansResult {
    pub centroids: Vec<f32>,
    pub assignments: Vec<usize>,
    pub distances: Vec<f32>,
}

/// Runs deterministic k-means++ initialization followed by Lloyd's iterations.
///
/// Requires `points.len() == n * dim`, `dim > 0`, and `k <= n`.
pub(crate) fn train_kmeans(
    points: &[f32],
    dim: usize,
    k: usize,
    max_iters: usize,
    seed: u64,
) -> KMeansResult {
    assert!(dim > 0, "k-means dim must be positive");
    assert_eq!(
        points.len() % dim,
        0,
        "points length must be divisible by dim"
    );
    let n = points.len() / dim;

    if n == 0 || k == 0 {
        return KMeansResult {
            centroids: Vec::new(),
            assignments: Vec::new(),
            distances: Vec::new(),
        };
    }

    let k = k.min(n);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut centroids = kmeans_plus_plus(points, dim, n, k, &mut rng);

    let (mut assignments, mut distances) = assign_all(points, dim, &centroids, k);

    let mut sums = vec![0.0f32; k * dim];
    let mut counts = vec![0usize; k];

    for _ in 0..max_iters {
        sums.fill(0.0);
        counts.fill(0);

        for (i, &c) in assignments.iter().enumerate() {
            counts[c] += 1;
            let p = &points[i * dim..(i + 1) * dim];
            let s = &mut sums[c * dim..(c + 1) * dim];
            for (acc, &val) in s.iter_mut().zip(p.iter()) {
                *acc += val;
            }
        }

        // Re-seed any empty clusters from the farthest point of a non-singleton cluster.
        for c in 0..k {
            if counts[c] != 0 {
                continue;
            }
            if let Some((best_i, _)) = distances
                .iter()
                .enumerate()
                .filter(|&(i, _)| counts[assignments[i]] > 1)
                .max_by(|a, b| a.1.total_cmp(b.1))
            {
                let old_c = assignments[best_i];
                let p = &points[best_i * dim..(best_i + 1) * dim];
                let old_s = &mut sums[old_c * dim..(old_c + 1) * dim];
                for (acc, &val) in old_s.iter_mut().zip(p.iter()) {
                    *acc -= val;
                }
                counts[old_c] -= 1;

                sums[c * dim..(c + 1) * dim].copy_from_slice(p);
                counts[c] = 1;
                assignments[best_i] = c;
                distances[best_i] = 0.0;
            }
        }

        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                let s = &sums[c * dim..(c + 1) * dim];
                let cent = &mut centroids[c * dim..(c + 1) * dim];
                for (dst, &val) in cent.iter_mut().zip(s.iter()) {
                    *dst = val * inv;
                }
            }
        }

        let (next_assignments, next_distances) = assign_all(points, dim, &centroids, k);
        let changed = assignments
            .iter()
            .zip(next_assignments.iter())
            .any(|(a, b)| a != b);
        assignments = next_assignments;
        distances = next_distances;

        if !changed {
            break;
        }
    }

    KMeansResult {
        centroids,
        assignments,
        distances,
    }
}

/// Initializes `k` centroids via k-means++ D^2 weighted sampling.
fn kmeans_plus_plus(
    points: &[f32],
    dim: usize,
    n: usize,
    k: usize,
    rng: &mut ChaCha8Rng,
) -> Vec<f32> {
    let mut centroids = Vec::with_capacity(k * dim);
    let first = rng.gen_range(0..n);
    centroids.extend_from_slice(&points[first * dim..(first + 1) * dim]);

    if k == 1 {
        return centroids;
    }

    let first_c = &centroids[0..dim];
    let mut min_dist_sq = compute_min_dists(points, dim, first_c);

    for _ in 1..k {
        let total: f64 = min_dist_sq.iter().map(|&d| d.max(0.0) as f64).sum();
        let chosen = if total <= 1e-12 {
            rng.gen_range(0..n)
        } else {
            let mut target = rng.gen_range(0.0..total);
            let mut pick = n - 1;
            for (i, &d) in min_dist_sq.iter().enumerate() {
                target -= d.max(0.0) as f64;
                if target <= 0.0 {
                    pick = i;
                    break;
                }
            }
            pick
        };

        let new_c = &points[chosen * dim..(chosen + 1) * dim];
        centroids.extend_from_slice(new_c);
        update_min_dists(points, dim, new_c, &mut min_dist_sq);
    }

    centroids
}

#[inline]
pub(crate) fn nearest_centroid(
    point: &[f32],
    centroids: &[f32],
    k: usize,
    dim: usize,
) -> (usize, f32) {
    let mut best_c = 0usize;
    let mut best_d = f32::INFINITY;
    for c in 0..k {
        let cent = &centroids[c * dim..(c + 1) * dim];
        let d = l2_squared_simd(point, cent);
        if d < best_d {
            best_d = d;
            best_c = c;
        }
    }
    (best_c, best_d)
}

fn assign_all(points: &[f32], dim: usize, centroids: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let n = points.len() / dim;

    #[cfg(not(target_arch = "wasm32"))]
    let pairs: Vec<(usize, f32)> = if n * k >= 4096 {
        points
            .par_chunks_exact(dim)
            .map(|p| nearest_centroid(p, centroids, k, dim))
            .collect()
    } else {
        points
            .chunks_exact(dim)
            .map(|p| nearest_centroid(p, centroids, k, dim))
            .collect()
    };

    #[cfg(target_arch = "wasm32")]
    let pairs: Vec<(usize, f32)> = points
        .chunks_exact(dim)
        .map(|p| nearest_centroid(p, centroids, k, dim))
        .collect();

    let mut assignments = Vec::with_capacity(n);
    let mut distances = Vec::with_capacity(n);
    for (c, d) in pairs {
        assignments.push(c);
        distances.push(d);
    }
    (assignments, distances)
}

fn compute_min_dists(points: &[f32], dim: usize, centroid: &[f32]) -> Vec<f32> {
    #[cfg(not(target_arch = "wasm32"))]
    if points.len() >= 16384 {
        return points
            .par_chunks_exact(dim)
            .map(|p| l2_squared_simd(p, centroid))
            .collect();
    }

    points
        .chunks_exact(dim)
        .map(|p| l2_squared_simd(p, centroid))
        .collect()
}

fn update_min_dists(points: &[f32], dim: usize, centroid: &[f32], min_dists: &mut [f32]) {
    #[cfg(not(target_arch = "wasm32"))]
    if points.len() >= 16384 {
        min_dists
            .par_iter_mut()
            .zip(points.par_chunks_exact(dim))
            .for_each(|(cur, p)| {
                let d = l2_squared_simd(p, centroid);
                if d < *cur {
                    *cur = d;
                }
            });
        return;
    }

    for (cur, p) in min_dists.iter_mut().zip(points.chunks_exact(dim)) {
        let d = l2_squared_simd(p, centroid);
        if d < *cur {
            *cur = d;
        }
    }
}
