//! RANSAC (Fischler and Bolles, "Random sample consensus: a paradigm for model fitting with
//! applications to image analysis and automated cartography", CACM 1981), scored with the
//! truncated quadratic cost of MSAC (Torr and Zisserman, "MLESAC: a new robust estimator with
//! application to estimating image geometry", CVIU 2000), the number of iterations adapted to
//! the inlier ratio found so far.

use crate::rng::Rng;

/// Iterations needed for a sample of `k` points to be all inliers with probability
/// `confidence`, at inlier ratio `w`.
pub fn iterations_needed(w: f64, k: usize, confidence: f64) -> usize {
    let p = w.powi(k as i32).clamp(1e-12, 1.0 - 1e-12);
    ((1.0 - confidence).ln() / (1.0 - p).ln()).ceil().max(1.0) as usize
}

/// Result of a RANSAC run: the best model and its inliers.
pub struct Found<M> {
    pub model: M,
    pub inliers: Vec<usize>,
    pub cost: f64,
}

/// Generic RANSAC: `fit` gives models from a minimal sample (indices), `error` the squared error
/// of datum `i` under a model; a datum is an inlier below `thr2`.
pub fn ransac<M: Clone>(
    n: usize,
    k: usize,
    thr2: f64,
    max_iter: usize,
    seed: u64,
    mut fit: impl FnMut(&[usize]) -> Vec<M>,
    error: impl Fn(&M, usize) -> f64,
) -> Option<Found<M>> {
    if n < k {
        return None;
    }
    let mut rng = Rng::new(seed);
    let mut best: Option<Found<M>> = None;
    let mut sample = Vec::with_capacity(k);
    let mut needed = max_iter;
    let mut it = 0;
    while it < needed.min(max_iter) {
        it += 1;
        rng.sample(n, k, &mut sample);
        for m in fit(&sample) {
            let mut cost = 0.0;
            let mut count = 0usize;
            for i in 0..n {
                let e = error(&m, i);
                if e < thr2 {
                    cost += e;
                    count += 1;
                } else {
                    cost += thr2;
                }
                if best.as_ref().is_some_and(|b| cost > b.cost) {
                    break;
                }
            }
            if best.as_ref().is_none_or(|b| cost < b.cost) {
                let inliers: Vec<usize> = (0..n).filter(|&i| error(&m, i) < thr2).collect();
                let _ = count;
                needed = iterations_needed(inliers.len() as f64 / n as f64, k, 0.999).max(20);
                best = Some(Found { model: m, inliers, cost });
            }
        }
    }
    best
}
