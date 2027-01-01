//! Camera pose from 3D–2D correspondences: EPnP, V. Lepetit, F. Moreno-Noguer and P. Fua,
//! "EPnP: an accurate O(n) solution to the PnP problem", IJCV 81(2), 2009.
//!
//! Each world point is a weighted sum of four control points (barycentric coordinates); their
//! camera coordinates lie in the null space of a 2n × 12 system, a combination of its last
//! eigenvectors whose weights (betas) come from the distances between control points, kept
//! from the world (N = 1, 2, 3 and 4 approximations, then Gauss–Newton on the betas). The pose
//! is then the rigid fit of the points onto their camera coordinates; the solution with the
//! smallest reprojection error wins. `refine` follows with Gauss–Newton on the reprojection.

use crate::align::umeyama;
use crate::camera::{exp_so3, skew};
use crate::{Pose, V3};
use nalgebra::{DMatrix, DVector, SMatrix, Vector6};

type M12 = SMatrix<f64, 12, 12>;

/// Pose from n ≥ 4 world points `pw` seen at normalized coordinates `uv`.
pub fn epnp(pw: &[V3], uv: &[[f64; 2]]) -> Option<Pose> {
    let n = pw.len();
    if n < 4 || uv.len() != n {
        return None;
    }
    // control points: centroid and principal directions
    let c0 = pw.iter().sum::<V3>() / n as f64;
    let mut cov = crate::M3::zeros();
    for p in pw {
        let d = p - c0;
        cov += d * d.transpose();
    }
    let eig = cov.symmetric_eigen();
    let lmax = eig.eigenvalues.max().max(1e-300);
    let mut cws = [c0; 4];
    for k in 0..3 {
        let l = eig.eigenvalues[k].max(1e-3 * lmax);
        cws[k + 1] = c0 + eig.eigenvectors.column(k).into_owned() * (l / n as f64).sqrt();
    }
    let cc = crate::M3::from_columns(&[cws[1] - c0, cws[2] - c0, cws[3] - c0]);
    let cci = cc.try_inverse()?;
    let alphas: Vec<[f64; 4]> = pw
        .iter()
        .map(|p| {
            let a = cci * (p - c0);
            [1.0 - a.x - a.y - a.z, a.x, a.y, a.z]
        })
        .collect();
    let mut mtm = M12::zeros();
    for (a, o) in alphas.iter().zip(uv) {
        let mut r1 = SMatrix::<f64, 1, 12>::zeros();
        let mut r2 = SMatrix::<f64, 1, 12>::zeros();
        for j in 0..4 {
            r1[3 * j] = a[j];
            r1[3 * j + 2] = -a[j] * o[0];
            r2[3 * j + 1] = a[j];
            r2[3 * j + 2] = -a[j] * o[1];
        }
        mtm += r1.transpose() * r1 + r2.transpose() * r2;
    }
    let e = mtm.symmetric_eigen();
    let mut order: Vec<usize> = (0..12).collect();
    order.sort_by(|&i, &j| e.eigenvalues[i].total_cmp(&e.eigenvalues[j]));
    // v[0]: the smallest eigenvalue's eigenvector
    let v: [[f64; 12]; 4] = std::array::from_fn(|k| std::array::from_fn(|i| e.eigenvectors[(i, order[k])]));
    const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let mut l = SMatrix::<f64, 6, 10>::zeros();
    let mut rho = SMatrix::<f64, 6, 1>::zeros();
    for (row, &(a, b)) in PAIRS.iter().enumerate() {
        let dv: [V3; 4] =
            std::array::from_fn(|k| V3::new(v[k][3 * a] - v[k][3 * b], v[k][3 * a + 1] - v[k][3 * b + 1], v[k][3 * a + 2] - v[k][3 * b + 2]));
        let vals = [
            dv[0].dot(&dv[0]),
            2.0 * dv[0].dot(&dv[1]),
            dv[1].dot(&dv[1]),
            2.0 * dv[0].dot(&dv[2]),
            2.0 * dv[1].dot(&dv[2]),
            dv[2].dot(&dv[2]),
            2.0 * dv[0].dot(&dv[3]),
            2.0 * dv[1].dot(&dv[3]),
            2.0 * dv[2].dot(&dv[3]),
            dv[3].dot(&dv[3]),
        ];
        for (c, x) in vals.iter().enumerate() {
            l[(row, c)] = *x;
        }
        rho[row] = (cws[a] - cws[b]).norm_squared();
    }
    let lsq = |cols: &[usize]| -> Option<DVector<f64>> {
        let a = DMatrix::from_fn(6, cols.len(), |r, c| l[(r, cols[c])]);
        let b = DVector::from_fn(6, |r, _| rho[r]);
        a.svd(true, true).solve(&b, 1e-12).ok()
    };
    let mut candidates: Vec<[f64; 4]> = Vec::new();
    // N = 4 approximation: B11, B12, B13, B14
    if let Some(b4) = lsq(&[0, 1, 3, 6]) {
        let mut be = [0.0; 4];
        if b4[0] < 0.0 {
            be[0] = (-b4[0]).sqrt();
            for i in 1..4 {
                be[i] = -b4[i] / be[0];
            }
        } else {
            be[0] = b4[0].sqrt();
            for i in 1..4 {
                be[i] = b4[i] / be[0].max(1e-300);
            }
        }
        candidates.push(be);
    }
    // N = 2: B11, B12, B22
    if let Some(b3) = lsq(&[0, 1, 2]) {
        let mut be = [0.0; 4];
        if b3[0] < 0.0 {
            be[0] = (-b3[0]).sqrt();
            be[1] = if b3[2] < 0.0 { (-b3[2]).sqrt() } else { 0.0 };
        } else {
            be[0] = b3[0].sqrt();
            be[1] = if b3[2] > 0.0 { b3[2].sqrt() } else { 0.0 };
        }
        if b3[1] < 0.0 {
            be[0] = -be[0];
        }
        candidates.push(be);
    }
    // N = 3: B11, B12, B22, B13, B23
    if let Some(b5) = lsq(&[0, 1, 2, 3, 4]) {
        let mut be = [0.0; 4];
        if b5[0] < 0.0 {
            be[0] = (-b5[0]).sqrt();
            be[1] = if b5[2] < 0.0 { (-b5[2]).sqrt() } else { 0.0 };
        } else {
            be[0] = b5[0].sqrt();
            be[1] = if b5[2] > 0.0 { b5[2].sqrt() } else { 0.0 };
        }
        if b5[1] < 0.0 {
            be[0] = -be[0];
        }
        be[2] = b5[3] / if be[0].abs() > 1e-300 { be[0] } else { 1.0 };
        candidates.push(be);
    }
    let mut best: Option<(Pose, f64)> = None;
    for mut be in candidates {
        gauss_newton(&l, &rho, &mut be);
        let Some(pose) = pose_from_betas(&v, &be, &alphas, pw) else { continue };
        let err = reprojection(&pose, pw, uv);
        if best.as_ref().is_none_or(|b| err < b.1) {
            best = Some((pose, err));
        }
    }
    best.map(|b| b.0)
}

fn gauss_newton(l: &SMatrix<f64, 6, 10>, rho: &SMatrix<f64, 6, 1>, be: &mut [f64; 4]) {
    for _ in 0..5 {
        let mut a = SMatrix::<f64, 6, 4>::zeros();
        let mut b = SMatrix::<f64, 6, 1>::zeros();
        for i in 0..6 {
            let r = |k: usize| l[(i, k)];
            a[(i, 0)] = 2.0 * r(0) * be[0] + r(1) * be[1] + r(3) * be[2] + r(6) * be[3];
            a[(i, 1)] = r(1) * be[0] + 2.0 * r(2) * be[1] + r(4) * be[2] + r(7) * be[3];
            a[(i, 2)] = r(3) * be[0] + r(4) * be[1] + 2.0 * r(5) * be[2] + r(8) * be[3];
            a[(i, 3)] = r(6) * be[0] + r(7) * be[1] + r(8) * be[2] + 2.0 * r(9) * be[3];
            b[i] = rho[i]
                - (r(0) * be[0] * be[0]
                    + r(1) * be[0] * be[1]
                    + r(2) * be[1] * be[1]
                    + r(3) * be[0] * be[2]
                    + r(4) * be[1] * be[2]
                    + r(5) * be[2] * be[2]
                    + r(6) * be[0] * be[3]
                    + r(7) * be[1] * be[3]
                    + r(8) * be[2] * be[3]
                    + r(9) * be[3] * be[3]);
        }
        let Ok(x) = a.svd(true, true).solve(&b, 1e-12) else { return };
        for k in 0..4 {
            be[k] += x[k];
        }
    }
}

fn pose_from_betas(v: &[[f64; 12]; 4], be: &[f64; 4], alphas: &[[f64; 4]], pw: &[V3]) -> Option<Pose> {
    let mut ccs = [V3::zeros(); 4];
    for (i, c) in ccs.iter_mut().enumerate() {
        for k in 0..4 {
            *c += V3::new(v[k][3 * i], v[k][3 * i + 1], v[k][3 * i + 2]) * be[k];
        }
    }
    let mut pcs: Vec<V3> = alphas.iter().map(|a| ccs[0] * a[0] + ccs[1] * a[1] + ccs[2] * a[2] + ccs[3] * a[3]).collect();
    // the points in front of the camera
    let front = pcs.iter().filter(|p| p.z > 0.0).count();
    if 2 * front < pcs.len() {
        for p in &mut pcs {
            *p = -*p;
        }
    }
    let (_, r, t) = umeyama(pw, &pcs, false)?;
    Some(Pose { r, t })
}

/// Mean squared reprojection error in normalized coordinates.
fn reprojection(p: &Pose, pw: &[V3], uv: &[[f64; 2]]) -> f64 {
    let mut s = 0.0;
    for (x, o) in pw.iter().zip(uv) {
        let c = p.apply(x);
        if c.z <= 1e-12 {
            s += 1e6;
            continue;
        }
        s += (c.x / c.z - o[0]).powi(2) + (c.y / c.z - o[1]).powi(2);
    }
    s / pw.len().max(1) as f64
}

/// Gauss–Newton (Levenberg–Marquardt damped) refinement of a pose on the reprojection error
/// in normalized coordinates, Huber weighted beyond `huber` (normalized units).
pub fn refine(pose: &Pose, pw: &[V3], uv: &[[f64; 2]], huber: f64, iters: usize) -> Pose {
    let mut p = *pose;
    let cost = |p: &Pose| -> f64 {
        pw.iter()
            .zip(uv)
            .map(|(x, o)| {
                let c = p.apply(x);
                if c.z <= 1e-12 {
                    return huber * huber * 100.0;
                }
                let e2 = (c.x / c.z - o[0]).powi(2) + (c.y / c.z - o[1]).powi(2);
                if e2 <= huber * huber {
                    e2
                } else {
                    2.0 * huber * e2.sqrt() - huber * huber
                }
            })
            .sum()
    };
    let mut lambda = 1e-4;
    let mut cur = cost(&p);
    for _ in 0..iters {
        let mut h = SMatrix::<f64, 6, 6>::zeros();
        let mut g = Vector6::<f64>::zeros();
        for (x, o) in pw.iter().zip(uv) {
            let rx = p.r * x;
            let c = rx + p.t;
            if c.z <= 1e-12 {
                continue;
            }
            let (u, v) = (c.x / c.z, c.y / c.z);
            let r = [u - o[0], v - o[1]];
            let e = (r[0] * r[0] + r[1] * r[1]).sqrt();
            let w = if e <= huber { 1.0 } else { huber / e };
            let dproj = SMatrix::<f64, 2, 3>::new(1.0 / c.z, 0.0, -u / c.z, 0.0, 1.0 / c.z, -v / c.z);
            let drot = -skew(&rx);
            let mut j = SMatrix::<f64, 2, 6>::zeros();
            j.fixed_view_mut::<2, 3>(0, 0).copy_from(&(dproj * drot));
            j.fixed_view_mut::<2, 3>(0, 3).copy_from(&dproj);
            h += j.transpose() * j * w;
            g -= j.transpose() * nalgebra::Vector2::new(r[0], r[1]) * w;
        }
        let mut improved = false;
        for _ in 0..8 {
            let mut hd = h;
            for i in 0..6 {
                hd[(i, i)] += lambda * (h[(i, i)] + 1e-12);
            }
            let Some(d) = hd.cholesky().map(|c| c.solve(&g)) else {
                lambda *= 10.0;
                continue;
            };
            let np = Pose { r: exp_so3(&V3::new(d[0], d[1], d[2])) * p.r, t: p.t + V3::new(d[3], d[4], d[5]) };
            let nc = cost(&np);
            if nc < cur {
                let small = d.norm() < 1e-12;
                p = np;
                cur = nc;
                lambda = (lambda / 3.0).max(1e-9);
                improved = !small;
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn pose_exacte() {
        let mut rng = Rng::new(3);
        for trial in 0..30 {
            let truth = Pose {
                r: exp_so3(&V3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0))),
                t: V3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(5.0, 8.0)),
            };
            let n = 6 + trial % 10;
            let mut pw = Vec::new();
            let mut uv = Vec::new();
            while pw.len() < n {
                let x = V3::new(rng.range(-2.0, 2.0), rng.range(-2.0, 2.0), rng.range(-2.0, 2.0));
                // planar scenes too
                let x = if trial % 3 == 0 { V3::new(x.x, x.y, 0.3) } else { x };
                let c = truth.apply(&x);
                if c.z < 0.5 {
                    continue;
                }
                pw.push(x);
                uv.push([c.x / c.z, c.y / c.z]);
            }
            let p = epnp(&pw, &uv).unwrap();
            let p = refine(&p, &pw, &uv, 1.0, 10);
            assert!((p.r - truth.r).norm() < 1e-6 && (p.t - truth.t).norm() < 1e-6, "trial {trial}: {:?} {:?}", p, truth);
        }
    }
}
