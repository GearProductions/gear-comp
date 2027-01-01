//! Sparse bundle adjustment: B. Triggs, P. McLauchlan, R. Hartley and A. Fitzgibbon, "Bundle
//! adjustment — a modern synthesis", Vision Algorithms: Theory and Practice, LNCS 1883, 2000.
//!
//! Levenberg–Marquardt (Marquardt, "An algorithm for least-squares estimation of nonlinear
//! parameters", SIAM J. Appl. Math. 11(2), 1963: damping scaled by the diagonal) over the
//! camera poses (6 per camera: a rotation increment, the translation), the points (3 each) and
//! the lens shared by every frame (focal length, k1, k2). The normal equations are reduced to
//! the cameras and the lens by the Schur complement (the point blocks are 3 × 3, inverted one by
//! one), the reduced system solved by a Cholesky factorization that keeps to its envelope (a
//! shot's cameras share points only with their neighbours in time: the matrix is banded, the
//! lens rows last). Residuals are Huber weighted (P. Huber, "Robust estimation of a location
//! parameter", Ann. Math. Statist. 35(1), 1964), observations behind a camera count as a fixed
//! penalty. The Jacobians and the reduction run on every core (rayon).

use crate::camera::{exp_so3, skew};
#[cfg(test)]
use crate::M3;
use crate::{Intrinsics, Pose, V3};
use nalgebra::{Matrix3, SMatrix, Vector3};
use rayon::prelude::*;

type M63 = SMatrix<f64, 6, 3>;
type M66 = SMatrix<f64, 6, 6>;
type V6 = SMatrix<f64, 6, 1>;

/// Largest radial distortion term adjusted.
pub const K_MAX: f64 = 1.0;

/// One observation: point `pt` seen by camera `cam` at pixel `xy` (y down).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obs {
    pub cam: usize,
    pub pt: usize,
    pub xy: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct Options {
    /// Cameras whose pose is held (the gauge: at least the first one).
    pub fixed_cams: Vec<bool>,
    /// Points held (local adjustments); empty: none.
    pub fixed_points: Vec<bool>,
    /// Translations held (a rotation-only shot: the camera turns on its centre).
    pub rotation_only: bool,
    /// Which of focal length, k1, k2 are adjusted.
    pub refine: [bool; 3],
    /// Focal length prior (value, standard deviation in pixels).
    pub focal_prior: Option<(f64, f64)>,
    /// Huber threshold, pixels.
    pub huber: f64,
    pub max_iters: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            fixed_cams: Vec::new(),
            fixed_points: Vec::new(),
            rotation_only: false,
            refine: [false; 3],
            focal_prior: None,
            huber: 2.0,
            max_iters: 50,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    pub initial_cost: f64,
    pub final_cost: f64,
    pub iterations: usize,
    /// Root mean square reprojection error (pixels) of every observation, after.
    pub rms: f64,
    /// Standard deviation of focal length, k1 and k2 (0 for those held, infinite for those the
    /// observations do not determine): the lens block of the inverse of the undamped normal
    /// matrix at the solution (marginal covariance, from the trailing block of its Cholesky
    /// factor), scaled by the residual variance.
    pub lens_sigma: [f64; 3],
}

/// Linearization of one observation.
#[derive(Clone, Copy)]
struct Lin {
    r: [f64; 2],
    jc: SMatrix<f64, 2, 6>,
    jp: SMatrix<f64, 2, 3>,
    ji: SMatrix<f64, 2, 3>,
    w: f64,
    ok: bool,
}

/// Pixel of `x` (world) seen by `p` through `k`, and the Jacobians.
fn linearize(p: &Pose, x: &V3, k: &Intrinsics, o: [f64; 2], huber: f64, rotation_only: bool) -> Lin {
    let rx = p.r * x;
    let c = rx + p.t;
    if c.z <= 1e-9 {
        return Lin { r: [0.0; 2], jc: SMatrix::zeros(), jp: SMatrix::zeros(), ji: SMatrix::zeros(), w: 0.0, ok: false };
    }
    let (xn, yn) = (c.x / c.z, c.y / c.z);
    let r2 = xn * xn + yn * yn;
    let d = 1.0 + k.k1 * r2 + k.k2 * r2 * r2;
    let dd = k.k1 + 2.0 * k.k2 * r2;
    let u = k.f * xn * d + k.cx;
    let v = k.f * yn * d + k.cy;
    let r = [u - o[0], v - o[1]];
    let dp =
        nalgebra::Matrix2::new(k.f * (d + 2.0 * xn * xn * dd), k.f * 2.0 * xn * yn * dd, k.f * 2.0 * xn * yn * dd, k.f * (d + 2.0 * yn * yn * dd));
    let dn = SMatrix::<f64, 2, 3>::new(1.0 / c.z, 0.0, -xn / c.z, 0.0, 1.0 / c.z, -yn / c.z);
    let jx = dp * dn;
    let mut jc = SMatrix::<f64, 2, 6>::zeros();
    jc.fixed_view_mut::<2, 3>(0, 0).copy_from(&(jx * -skew(&rx)));
    if !rotation_only {
        jc.fixed_view_mut::<2, 3>(0, 3).copy_from(&jx);
    }
    let jp = jx * p.r;
    let ji = SMatrix::<f64, 2, 3>::new(xn * d, k.f * xn * r2, k.f * xn * r2 * r2, yn * d, k.f * yn * r2, k.f * yn * r2 * r2);
    let e = (r[0] * r[0] + r[1] * r[1]).sqrt();
    let w = if e <= huber { 1.0 } else { huber / e };
    Lin { r, jc, jp, ji, w, ok: true }
}

/// Huber cost of a squared error.
fn rho(e2: f64, huber: f64) -> f64 {
    if e2 <= huber * huber {
        e2
    } else {
        2.0 * huber * e2.sqrt() - huber * huber
    }
}

/// Squared reprojection error of each observation (pixels²); None behind the camera.
pub fn errors2(poses: &[Pose], points: &[V3], k: &Intrinsics, obs: &[Obs]) -> Vec<Option<f64>> {
    obs.par_iter()
        .map(|o| {
            let q = poses[o.cam].project(k, &points[o.pt])?;
            Some((q[0] - o.xy[0]).powi(2) + (q[1] - o.xy[1]).powi(2))
        })
        .collect()
}

fn total_cost(poses: &[Pose], points: &[V3], k: &Intrinsics, obs: &[Obs], o: &Options) -> f64 {
    let behind = 100.0 * o.huber * o.huber;
    let c: f64 = errors2(poses, points, k, obs).iter().map(|e| e.map_or(behind, |e| rho(e, o.huber))).sum();
    c + o.focal_prior.map_or(0.0, |(f0, s)| ((k.f - f0) / s).powi(2))
}

/// Block size of the parallel Cholesky factorization (columns per panel).
const CHOL_BLOCK: usize = 64;

/// Symmetric positive definite solve (`a`: n × n, row major, its lower triangle overwritten by
/// the Cholesky factor L, `b` by the solution). A small system is factored keeping to the
/// envelope of each row; a large one by blocks of columns on every core: each panel's diagonal
/// block factored, the rows below it solved against it, then the rest of the matrix updated
/// (the right-looking blocked algorithm, G. Golub and C. Van Loan, "Matrix Computations",
/// 4th ed., 2013, § 4.2.9). The reduced camera matrix of a long shot is dense: tracks seen over
/// hundreds of frames couple cameras far apart in time, so its envelope is nearly full.
fn cholesky_solve(a: &mut [f64], n: usize, b: &mut [f64]) -> bool {
    let first: Vec<usize> = (0..n).map(|i| (0..=i).find(|&j| a[i * n + j] != 0.0).unwrap_or(i)).collect();
    let factored = if n <= 4 * CHOL_BLOCK { envelope_factor(a, n, &first) } else { blocked_factor(a, n, &first) };
    if !factored {
        return false;
    }
    // L y = b
    for i in 0..n {
        let mut s = b[i];
        for k in first[i]..i {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    // Lᵀ x = y
    for i in (0..n).rev() {
        b[i] /= a[i * n + i];
        let bi = b[i];
        for k in first[i]..i {
            b[k] -= a[i * n + k] * bi;
        }
    }
    true
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    // four sums: the compiler vectorizes them
    let mut s = [0.0f64; 4];
    let (cx, cy) = (x.chunks_exact(4), y.chunks_exact(4));
    let (rx, ry) = (cx.remainder(), cy.remainder());
    for (a, b) in cx.zip(cy) {
        for l in 0..4 {
            s[l] += a[l] * b[l];
        }
    }
    let mut t = (s[0] + s[1]) + (s[2] + s[3]);
    for (a, b) in rx.iter().zip(ry) {
        t += a * b;
    }
    t
}

/// The blocked factorization, the rows of each step on every core (rayon). Entries left of a
/// row's first non-zero stay zero in its factor: skipped.
fn blocked_factor(a: &mut [f64], n: usize, first: &[usize]) -> bool {
    let mut k0 = 0;
    while k0 < n {
        let k1 = (k0 + CHOL_BLOCK).min(n);
        let nb = k1 - k0;
        // the diagonal block
        for i in k0..k1 {
            for j in k0..=i {
                let (ri, rj) = (i * n, j * n);
                let s = a[ri + j] - dot(&a[ri + k0..ri + j], &a[rj + k0..rj + j]);
                if i == j {
                    if s <= 0.0 || !s.is_finite() {
                        return false;
                    }
                    a[ri + i] = s.sqrt();
                } else {
                    a[ri + j] = s / a[rj + j];
                }
            }
        }
        if k1 == n {
            break;
        }
        let diag: Vec<f64> = (k0..k1).flat_map(|i| (k0..k1).map(move |j| (i, j))).map(|(i, j)| if j <= i { a[i * n + j] } else { 0.0 }).collect();
        // the panel below it: each row solved against the diagonal block, then copied apart
        let rows = &mut a[k1 * n..];
        let panel: Vec<Option<Vec<f64>>> = rows
            .par_chunks_mut(n)
            .enumerate()
            .map(|(r, row)| {
                if first[k1 + r] >= k1 {
                    return None;
                }
                let p = &mut row[k0..k1];
                for j in 0..nb {
                    let s = p[j] - dot(&p[..j], &diag[j * nb..j * nb + j]);
                    p[j] = s / diag[j * nb + j];
                }
                Some(p.to_vec())
            })
            .collect();
        // the rest: A₂₂ −= L₂₁ L₂₁ᵀ (lower triangle)
        rows.par_chunks_mut(n).enumerate().for_each(|(r, row)| {
            let Some(pi) = &panel[r] else { return };
            for (c, pj) in panel[..=r].iter().enumerate() {
                if let Some(pj) = pj {
                    row[k1 + c] -= dot(pi, pj);
                }
            }
        });
        k0 = k1;
    }
    true
}

/// The factorization keeping to each row's envelope (one core).
fn envelope_factor(a: &mut [f64], n: usize, first: &[usize]) -> bool {
    for i in 0..n {
        let fi = first[i];
        for j in fi..=i {
            let fj = first[j].max(fi);
            let (ri, rj) = (i * n, j * n);
            let mut s = a[ri + j];
            let mut k = fj;
            while k < j {
                s -= a[ri + k] * a[rj + k];
                k += 1;
            }
            if i == j {
                if s <= 0.0 || !s.is_finite() {
                    return false;
                }
                a[ri + i] = s.sqrt();
            } else {
                a[ri + j] = s / a[rj + j];
            }
        }
    }
    true
}

/// Adjusts `poses`, `points` and `k` to the observations `obs`. Cameras and points no
/// observation refers to are left as they are.
pub fn adjust(poses: &mut [Pose], points: &mut [V3], k: &mut Intrinsics, obs: &[Obs], o: &Options) -> Report {
    adjust_with(poses, points, k, obs, o, &|| true)
}

/// `adjust`, calling `tick` after each iteration (at most `max_iters` times): it stops at the
/// first false (the solve called off), keeping what it reached.
pub fn adjust_with(poses: &mut [Pose], points: &mut [V3], k: &mut Intrinsics, obs: &[Obs], o: &Options, tick: &(dyn Fn() -> bool + Sync)) -> Report {
    let (nc, np) = (poses.len(), points.len());
    let cam_fixed = |c: usize| o.fixed_cams.get(c).copied().unwrap_or(false);
    let pt_fixed = |p: usize| o.fixed_points.get(p).copied().unwrap_or(false);
    // variables
    let mut cam_obs: Vec<Vec<usize>> = vec![Vec::new(); nc];
    let mut pt_obs: Vec<Vec<usize>> = vec![Vec::new(); np];
    for (i, ob) in obs.iter().enumerate() {
        cam_obs[ob.cam].push(i);
        pt_obs[ob.pt].push(i);
    }
    let mut cam_var = vec![usize::MAX; nc];
    let mut ncv = 0;
    for c in 0..nc {
        if !cam_fixed(c) && !cam_obs[c].is_empty() {
            cam_var[c] = ncv;
            ncv += 1;
        }
    }
    let free_cams: Vec<usize> = (0..nc).filter(|&c| cam_var[c] != usize::MAX).collect();
    let free_pts: Vec<usize> = (0..np).filter(|&p| !pt_fixed(p) && !pt_obs[p].is_empty()).collect();
    let intr_idx: Vec<usize> = (0..3).filter(|&i| o.refine[i]).collect();
    let ni = intr_idx.len();
    let dim = 6 * ncv + ni;
    if dim == 0 {
        // nothing to adjust but the points, whose cameras are all held: nothing done
        let e = errors2(poses, points, k, obs);
        let valid: Vec<f64> = e.iter().flatten().copied().collect();
        let rms = (valid.iter().sum::<f64>() / valid.len().max(1) as f64).sqrt();
        return Report { rms, ..Default::default() };
    }
    let mut report = Report { initial_cost: total_cost(poses, points, k, obs, o), ..Default::default() };
    let mut cost = report.initial_cost;
    let mut lambda = 1e-4;
    let mut stall = 0;
    // diagonal of (L₂₂ L₂₂ᵀ)⁻¹ at the end, without damping: the lens covariance up to the
    // residual variance (None: the lens is not determined at all)
    let mut lens_cov: Option<Vec<f64>> = None;
    // once converged, one more pass factors the undamped system for the covariance only
    let mut finishing = false;
    for it in 0..=o.max_iters {
        if it == o.max_iters {
            if ni == 0 {
                break;
            }
            finishing = true;
        }
        if !finishing {
            report.iterations = it + 1;
        }
        let lin: Vec<Lin> = obs.par_iter().map(|ob| linearize(&poses[ob.cam], &points[ob.pt], k, ob.xy, o.huber, o.rotation_only)).collect();
        // intrinsics Jacobian restricted to the adjusted ones
        let ji = |l: &Lin| -> SMatrix<f64, 2, 3> {
            let mut m = SMatrix::<f64, 2, 3>::zeros();
            for (c, &i) in intr_idx.iter().enumerate() {
                m.set_column(c, &l.ji.column(i));
            }
            m
        };
        // camera blocks
        let ucam: Vec<(M66, V6, M63)> = free_cams
            .par_iter()
            .map(|&c| {
                let (mut u, mut g, mut wci) = (M66::zeros(), V6::zeros(), M63::zeros());
                for &i in &cam_obs[c] {
                    let l = &lin[i];
                    if !l.ok {
                        continue;
                    }
                    let r = nalgebra::Vector2::new(l.r[0], l.r[1]);
                    u += l.jc.transpose() * l.jc * l.w;
                    g -= l.jc.transpose() * r * l.w;
                    wci += l.jc.transpose() * ji(l) * l.w;
                }
                (u, g, wci)
            })
            .collect();
        // point blocks: V, g, W_ip
        let upt: Vec<(Matrix3<f64>, Vector3<f64>, Matrix3<f64>)> = free_pts
            .par_iter()
            .map(|&p| {
                let (mut v, mut g, mut wip) = (Matrix3::zeros(), Vector3::zeros(), Matrix3::zeros());
                for &i in &pt_obs[p] {
                    let l = &lin[i];
                    if !l.ok {
                        continue;
                    }
                    let r = nalgebra::Vector2::new(l.r[0], l.r[1]);
                    v += l.jp.transpose() * l.jp * l.w;
                    g -= l.jp.transpose() * r * l.w;
                    wip += ji(l).transpose() * l.jp * l.w;
                }
                (v, g, wip)
            })
            .collect();
        let mut pt_slot = vec![usize::MAX; np];
        for (s, &p) in free_pts.iter().enumerate() {
            pt_slot[p] = s;
        }
        // lens block
        let (mut ui, mut gi) = (Matrix3::<f64>::zeros(), Vector3::<f64>::zeros());
        for l in lin.iter().filter(|l| l.ok) {
            let j = ji(l);
            ui += j.transpose() * j * l.w;
            gi -= j.transpose() * nalgebra::Vector2::new(l.r[0], l.r[1]) * l.w;
        }
        if let Some((f0, s)) = o.focal_prior {
            if let Some(c) = intr_idx.iter().position(|&i| i == 0) {
                ui[(c, c)] += 1.0 / (s * s);
                gi[c] -= (k.f - f0) / (s * s);
            }
        }
        // LM tries at this linearization
        let mut accepted = false;
        for _ in 0..10 {
            let lam = if finishing { 1e-12 } else { lambda };
            let damp = |m: f64| m * (1.0 + lam) + 1e-9;
            // inverse damped point blocks, Y = W V⁻¹ per observation
            let vinv: Vec<Matrix3<f64>> = upt
                .par_iter()
                .map(|(v, _, _)| {
                    let mut vd = *v;
                    for i in 0..3 {
                        vd[(i, i)] = damp(v[(i, i)]);
                    }
                    vd.try_inverse().unwrap_or_else(Matrix3::zeros)
                })
                .collect();
            let wcp = |i: usize| -> M63 {
                let l = &lin[i];
                l.jc.transpose() * l.jp * l.w
            };
            // rows of the reduced system, by free camera, in parallel
            let mut s = vec![0.0f64; dim * dim];
            let mut rhs = vec![0.0f64; dim];
            {
                let (cam_rows, _) = s.split_at_mut(6 * ncv * dim);
                let (rhs_c, _) = rhs.split_at_mut(6 * ncv);
                cam_rows.par_chunks_mut(6 * dim).zip(rhs_c.par_chunks_mut(6)).enumerate().for_each(|(cv, (rows, rh))| {
                    let c = free_cams[cv];
                    let (u, g, wci) = &ucam[cv];
                    for a in 0..6 {
                        for b in 0..6 {
                            rows[a * dim + 6 * cv + b] += if a == b { damp(u[(a, a)]) } else { u[(a, b)] };
                        }
                        for b in 0..ni {
                            rows[a * dim + 6 * ncv + b] += wci[(a, b)];
                        }
                        rh[a] += g[a];
                    }
                    for &i in &cam_obs[c] {
                        let ob = &obs[i];
                        let slot = pt_slot[ob.pt];
                        if slot == usize::MAX || !lin[i].ok {
                            continue;
                        }
                        let y = wcp(i) * vinv[slot];
                        let (_, gp, wip) = &upt[slot];
                        let yg = y * gp;
                        for a in 0..6 {
                            rh[a] -= yg[a];
                        }
                        // lens column: − Y W_ipᵀ
                        if ni > 0 {
                            let yw = y * wip.transpose();
                            for a in 0..6 {
                                for b in 0..ni {
                                    rows[a * dim + 6 * ncv + b] -= yw[(a, b)];
                                }
                            }
                        }
                        for &j in &pt_obs[ob.pt] {
                            let cj = obs[j].cam;
                            let vj = cam_var[cj];
                            if vj == usize::MAX || !lin[j].ok {
                                continue;
                            }
                            let m = y * wcp(j).transpose();
                            for a in 0..6 {
                                for b in 0..6 {
                                    rows[a * dim + 6 * vj + b] -= m[(a, b)];
                                }
                            }
                        }
                    }
                });
            }
            if ni > 0 {
                // lens rows: the transpose of the lens columns, and the lens block
                for cv in 0..ncv {
                    for a in 0..6 {
                        for b in 0..ni {
                            s[(6 * ncv + b) * dim + 6 * cv + a] = s[(6 * cv + a) * dim + 6 * ncv + b];
                        }
                    }
                }
                let (mut sii, mut ri) = (Matrix3::<f64>::zeros(), Vector3::<f64>::zeros());
                for (slot, (_, gp, wip)) in upt.iter().enumerate() {
                    let y = wip * vinv[slot];
                    sii -= y * wip.transpose();
                    ri -= y * gp;
                }
                for a in 0..ni {
                    for b in 0..ni {
                        s[(6 * ncv + a) * dim + 6 * ncv + b] = if a == b { damp(ui[(a, a)]) } else { ui[(a, b)] } + sii[(a, b)];
                    }
                    rhs[6 * ncv + a] = gi[a] + ri[a];
                }
            }
            if o.rotation_only {
                // translations held: identity rows, zero steps
                for cv in 0..ncv {
                    for a in 3..6 {
                        let r = 6 * cv + a;
                        for q in 0..dim {
                            s[r * dim + q] = 0.0;
                            s[q * dim + r] = 0.0;
                        }
                        s[r * dim + r] = 1.0;
                        rhs[r] = 0.0;
                    }
                }
            }
            let mut dx = rhs.clone();
            let factored = cholesky_solve(&mut s, dim, &mut dx);
            if finishing {
                if factored {
                    let o = 6 * ncv;
                    let l22 = nalgebra::DMatrix::from_fn(ni, ni, |i, j| if j <= i { s[(o + i) * dim + o + j] } else { 0.0 });
                    lens_cov = (&l22 * l22.transpose()).try_inverse().map(|inv| (0..ni).map(|i| inv[(i, i)]).collect());
                }
                break;
            }
            if !factored {
                lambda *= 10.0;
                continue;
            }
            // back-substitution of the points
            let di = Vector3::from_fn(|i, _| if i < ni { dx[6 * ncv + i] } else { 0.0 });
            let dpts: Vec<Vector3<f64>> = free_pts
                .par_iter()
                .enumerate()
                .map(|(slot, &p)| {
                    let (_, gp, wip) = &upt[slot];
                    let mut b = *gp - wip.transpose() * di;
                    for &i in &pt_obs[p] {
                        let vj = cam_var[obs[i].cam];
                        if vj == usize::MAX || !lin[i].ok {
                            continue;
                        }
                        let dc = V6::from_fn(|a, _| dx[6 * vj + a]);
                        b -= wcp(i).transpose() * dc;
                    }
                    vinv[slot] * b
                })
                .collect();
            // trial
            let mut np_ = poses.to_vec();
            for (cv, &c) in free_cams.iter().enumerate() {
                let d = &dx[6 * cv..6 * cv + 6];
                np_[c].r = exp_so3(&V3::new(d[0], d[1], d[2])) * np_[c].r;
                if !o.rotation_only {
                    np_[c].t += V3::new(d[3], d[4], d[5]);
                }
            }
            let mut npts = points.to_vec();
            for (slot, &p) in free_pts.iter().enumerate() {
                npts[p] += dpts[slot];
                if o.rotation_only {
                    let n = npts[p].norm();
                    if n > 1e-12 {
                        npts[p] /= n;
                    }
                }
            }
            let mut nk = *k;
            for (c, &i) in intr_idx.iter().enumerate() {
                match i {
                    0 => nk.f = (nk.f + dx[6 * ncv + c]).max(1.0),
                    // a lens is held within what lenses do (|k| ≤ 1 on normalized coordinates):
                    // beyond, the distortion only fits things that move
                    1 => nk.k1 = (nk.k1 + dx[6 * ncv + c]).clamp(-K_MAX, K_MAX),
                    _ => nk.k2 = (nk.k2 + dx[6 * ncv + c]).clamp(-K_MAX, K_MAX),
                }
            }
            let nc_ = total_cost(&np_, &npts, &nk, obs, o);
            if nc_.is_finite() && nc_ < cost {
                let rel = (cost - nc_) / cost.max(1e-300);
                poses.copy_from_slice(&np_);
                points.copy_from_slice(&npts);
                *k = nk;
                cost = nc_;
                lambda = (lambda / 3.0).max(1e-12);
                accepted = true;
                stall = if rel < 1e-7 { stall + 1 } else { 0 };
                break;
            }
            lambda = (lambda * 6.0).min(1e12);
        }
        if finishing {
            break;
        }
        if !tick() {
            break;
        }
        if !accepted || stall >= 2 {
            if ni == 0 {
                break;
            }
            finishing = true;
        }
    }
    report.final_cost = cost;
    if ni > 0 {
        let dof = (2 * obs.len()).saturating_sub(6 * ncv + 3 * free_pts.len() + ni).max(1) as f64;
        let var = cost / dof;
        for (c, &i) in intr_idx.iter().enumerate() {
            report.lens_sigma[i] =
                lens_cov.as_ref().and_then(|v| v.get(c)).map_or(f64::INFINITY, |v| if *v > 0.0 { (v * var).sqrt() } else { f64::INFINITY });
        }
    }
    let e = errors2(poses, points, k, obs);
    let valid: Vec<f64> = e.iter().flatten().copied().collect();
    report.rms = (valid.iter().sum::<f64>() / valid.len().max(1) as f64).sqrt();
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// The blocked factorization (a large system) and the envelope one (a small) solve as a
    /// dense reference does, on a banded matrix with full last rows (a shot's cameras, the lens).
    #[test]
    fn cholesky_par_blocs() {
        let mut rng = Rng::new(5);
        for n in [40usize, 600] {
            let mut m = nalgebra::DMatrix::<f64>::zeros(n, n);
            for i in 0..n {
                for j in 0..=i {
                    if i - j < 70 || i + 3 >= n {
                        let v = rng.range(-1.0, 1.0);
                        m[(i, j)] = v;
                        m[(j, i)] = v;
                    }
                }
                m[(i, i)] = 200.0 + rng.range(0.0, 1.0);
            }
            let b = nalgebra::DVector::<f64>::from_fn(n, |_, _| rng.normal());
            let x = m.clone().cholesky().unwrap().solve(&b);
            let mut a: Vec<f64> = (0..n * n).map(|k| m[(k / n, k % n)]).collect();
            let mut y: Vec<f64> = b.iter().copied().collect();
            assert!(cholesky_solve(&mut a, n, &mut y));
            let err = y.iter().zip(x.iter()).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
            assert!(err < 1e-10, "{n}: {err}");
        }
    }

    /// Ring of cameras around a cloud, perturbed: the adjustment brings the reprojection back
    /// to the noise, the lens included.
    #[test]
    fn ajustement_converge() {
        let mut rng = Rng::new(11);
        let truth_k = Intrinsics { f: 1200.0, cx: 960.0, cy: 540.0, k1: -0.05, k2: 0.0 };
        let pts: Vec<V3> = (0..300).map(|_| V3::new(rng.range(-3.0, 3.0), rng.range(-2.0, 2.0), rng.range(8.0, 14.0))).collect();
        let poses: Vec<Pose> = (0..20)
            .map(|i| {
                let c = V3::new(-2.0 + 0.2 * i as f64, 0.1 * (i as f64 * 0.7).sin(), 0.05 * i as f64);
                Pose::from_centre(exp_so3(&V3::new(0.0, -0.01 * i as f64, 0.0)), c)
            })
            .collect();
        let mut obs = Vec::new();
        for (c, p) in poses.iter().enumerate() {
            for (j, x) in pts.iter().enumerate() {
                if let Some(q) = p.project(&truth_k, x) {
                    if q[0] > 0.0 && q[0] < 1920.0 && q[1] > 0.0 && q[1] < 1080.0 {
                        obs.push(Obs { cam: c, pt: j, xy: [q[0] + 0.3 * rng.normal(), q[1] + 0.3 * rng.normal()] });
                    }
                }
            }
        }
        let mut ps: Vec<Pose> = poses
            .iter()
            .map(|p| Pose {
                r: exp_so3(&V3::new(0.003 * rng.normal(), 0.003 * rng.normal(), 0.003 * rng.normal())) * p.r,
                t: p.t + V3::new(0.02 * rng.normal(), 0.02 * rng.normal(), 0.02 * rng.normal()),
            })
            .collect();
        ps[0] = poses[0];
        let mut xs: Vec<V3> = pts.iter().map(|x| x + V3::new(0.05 * rng.normal(), 0.05 * rng.normal(), 0.05 * rng.normal())).collect();
        let mut k = Intrinsics { f: 1100.0, k1: 0.0, ..truth_k };
        let mut fixed = vec![false; 20];
        fixed[0] = true;
        let rep =
            adjust(&mut ps, &mut xs, &mut k, &obs, &Options { fixed_cams: fixed, refine: [true, true, false], max_iters: 100, ..Default::default() });
        assert!(rep.rms < 0.45, "{rep:?}");
        assert!((k.f - 1200.0).abs() / 1200.0 < 0.02, "{k:?}");
        assert!((k.k1 + 0.05).abs() < 0.01, "{k:?}");
        assert!(rep.lens_sigma[0] > 0.0 && rep.lens_sigma[0] < 0.01 * k.f, "{rep:?}");
        // a sideways move without rotation: the focal length trades exactly against depth
        // (critical motion: P. Sturm, "Critical motion sequences for monocular
        // self-calibration and uncalibrated Euclidean reconstruction", CVPR 1997)
        let slide: Vec<Pose> = (0..20).map(|i| Pose::from_centre(M3::identity(), V3::new(0.1 * i as f64, 0.0, 0.0))).collect();
        let mut obs = Vec::new();
        for (c, p) in slide.iter().enumerate() {
            for (j, x) in pts.iter().enumerate() {
                if let Some(q) = p.project(&truth_k, x) {
                    obs.push(Obs { cam: c, pt: j, xy: [q[0] + 0.3 * rng.normal(), q[1] + 0.3 * rng.normal()] });
                }
            }
        }
        let (mut ps, mut xs, mut k) = (slide.clone(), pts.clone(), truth_k);
        let mut fixed = vec![false; 20];
        fixed[0] = true;
        let rep =
            adjust(&mut ps, &mut xs, &mut k, &obs, &Options { fixed_cams: fixed, refine: [true, true, false], max_iters: 30, ..Default::default() });
        assert!(!(rep.lens_sigma[0] < 0.1 * k.f), "{rep:?}");
    }
}
