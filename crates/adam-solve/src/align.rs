//! Least-squares alignment of point sets: S. Umeyama, "Least-squares estimation of
//! transformation parameters between two point patterns", IEEE PAMI 13(4), 1991 (rotation,
//! translation and scale), and the rotation alone between rotations (chordal mean).

use crate::{M3, V3};

/// Similarity (s, R, t) minimizing Σ |s R a_i + t − b_i|²; `with_scale` false keeps s = 1.
pub fn umeyama(a: &[V3], b: &[V3], with_scale: bool) -> Option<(f64, M3, V3)> {
    let n = a.len();
    if n < 3 || n != b.len() {
        return None;
    }
    let ma = a.iter().sum::<V3>() / n as f64;
    let mb = b.iter().sum::<V3>() / n as f64;
    let mut cov = M3::zeros();
    let mut va = 0.0;
    for (p, q) in a.iter().zip(b) {
        let (da, db) = (p - ma, q - mb);
        cov += db * da.transpose();
        va += da.norm_squared();
    }
    cov /= n as f64;
    va /= n as f64;
    let svd = cov.svd(true, true);
    let (u, vt) = (svd.u?, svd.v_t?);
    let mut d = M3::identity();
    if (u * vt).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }
    let r = u * d * vt;
    let s = if with_scale {
        let tr = svd.singular_values[0] * d[(0, 0)] + svd.singular_values[1] * d[(1, 1)] + svd.singular_values[2] * d[(2, 2)];
        if va < 1e-300 {
            return None;
        }
        tr / va
    } else {
        1.0
    };
    Some((s, r, mb - r * ma * s))
}

/// Rotation Q minimizing Σ |Q a_i − b_i|²_F over rotation matrices (chordal mean of b_i a_iᵀ).
pub fn rotation_between(a: &[M3], b: &[M3]) -> M3 {
    let mut m = M3::zeros();
    for (p, q) in a.iter().zip(b) {
        m += q * p.transpose();
    }
    crate::camera::nearest_rotation(&m)
}
