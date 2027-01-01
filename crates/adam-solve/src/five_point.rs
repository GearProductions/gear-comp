//! Relative pose of two calibrated views from five point correspondences: D. Nistér, "An
//! efficient solution to the five-point relative pose problem", IEEE PAMI 26(6), 2004.
//!
//! The essential matrix lies in the 4-dimensional null space of the five epipolar constraints,
//! E = x X + y Y + z Z + W. The cubic constraints det(E) = 0 and 2 E Eᵀ E − tr(E Eᵀ) E = 0 give
//! ten equations in the twenty monomials of x, y, z up to degree 3 (Nistér's order); Gauss–Jordan
//! elimination of the first ten, then the three differences ⟨e⟩ − z⟨f⟩, ⟨g⟩ − z⟨h⟩, ⟨i⟩ − z⟨j⟩
//! (polynomials in x, y, 1 with coefficients in z) whose 3 × 3 determinant is a polynomial of
//! degree 10 in z. Its real roots (eigenvalues of the companion matrix, polished by Newton's
//! method) give x and y by the null vector of that 3 × 3 matrix: up to ten essential matrices.
//!
//! Poses: view 1 is the identity, view 2 is (R, t) with X₂ = R X₁ + t, E = [t]× R, x₂ᵀ E x₁ = 0
//! for normalized homogeneous points.

use crate::camera::skew;
use crate::triangulate::triangulate_two;
use crate::{Pose, M3, V3};
use nalgebra::{DMatrix, SMatrix};

/// Polynomial in x, y, z, each exponent ≤ 3, coefficient of x^a y^b z^c at a·16 + b·4 + c.
#[derive(Clone, Copy)]
struct P3([f64; 64]);

impl P3 {
    fn zero() -> P3 {
        P3([0.0; 64])
    }
    fn linear(x: f64, y: f64, z: f64, w: f64) -> P3 {
        let mut p = P3::zero();
        p.0[16] = x;
        p.0[4] = y;
        p.0[1] = z;
        p.0[0] = w;
        p
    }
    fn mul(&self, o: &P3) -> P3 {
        let mut r = P3::zero();
        for i in 0..64 {
            if self.0[i] == 0.0 {
                continue;
            }
            let (a, b, c) = (i / 16, (i / 4) % 4, i % 4);
            for j in 0..64 {
                if o.0[j] == 0.0 {
                    continue;
                }
                let (d, e, f) = (j / 16, (j / 4) % 4, j % 4);
                debug_assert!(a + d <= 3 && b + e <= 3 && c + f <= 3);
                r.0[(a + d) * 16 + (b + e) * 4 + c + f] += self.0[i] * o.0[j];
            }
        }
        r
    }
    fn add(&self, o: &P3) -> P3 {
        let mut r = *self;
        for i in 0..64 {
            r.0[i] += o.0[i];
        }
        r
    }
    fn scale(&self, s: f64) -> P3 {
        let mut r = *self;
        for v in &mut r.0 {
            *v *= s;
        }
        r
    }
}

/// Nistér's order of the twenty monomials (exponents of x, y, z).
const ORDER: [(usize, usize, usize); 20] = [
    (3, 0, 0),
    (0, 3, 0),
    (2, 1, 0),
    (1, 2, 0),
    (2, 0, 1),
    (2, 0, 0),
    (0, 2, 1),
    (0, 2, 0),
    (1, 1, 1),
    (1, 1, 0),
    (1, 0, 2),
    (1, 0, 1),
    (1, 0, 0),
    (0, 1, 2),
    (0, 1, 1),
    (0, 1, 0),
    (0, 0, 3),
    (0, 0, 2),
    (0, 0, 1),
    (0, 0, 0),
];

/// Polynomial in z, ascending powers.
type Pz = Vec<f64>;

fn pz_mul(a: &[f64], b: &[f64]) -> Pz {
    let mut r = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            r[i + j] += x * y;
        }
    }
    r
}

fn pz_add(a: &[f64], b: &[f64], sb: f64) -> Pz {
    let mut r = vec![0.0; a.len().max(b.len())];
    for (i, x) in a.iter().enumerate() {
        r[i] += x;
    }
    for (i, y) in b.iter().enumerate() {
        r[i] += sb * y;
    }
    r
}

fn pz_eval(a: &[f64], z: f64) -> f64 {
    a.iter().rev().fold(0.0, |acc, c| acc * z + c)
}

/// Real roots of a polynomial (ascending coefficients): eigenvalues of its companion matrix,
/// each polished by Newton's method.
pub fn real_roots(p: &[f64]) -> Vec<f64> {
    let mut p: Vec<f64> = p.to_vec();
    let scale = p.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if scale == 0.0 {
        return Vec::new();
    }
    while p.len() > 1 && p.last().unwrap().abs() < 1e-14 * scale {
        p.pop();
    }
    let n = p.len() - 1;
    if n == 0 {
        return Vec::new();
    }
    let lead = p[n];
    let mut c = DMatrix::<f64>::zeros(n, n);
    for i in 1..n {
        c[(i, i - 1)] = 1.0;
    }
    for i in 0..n {
        c[(i, n - 1)] = -p[i] / lead;
    }
    let ev = c.complex_eigenvalues();
    let dp: Vec<f64> = (1..=n).map(|i| p[i] * i as f64).collect();
    let mut roots = Vec::new();
    for z in ev.iter() {
        if z.im.abs() > 1e-4 * (1.0 + z.re.abs()) {
            continue;
        }
        let mut r = z.re;
        for _ in 0..8 {
            let d = pz_eval(&dp, r);
            if d.abs() < 1e-300 {
                break;
            }
            let s = pz_eval(&p, r) / d;
            r -= s;
            if s.abs() < 1e-15 * (1.0 + r.abs()) {
                break;
            }
        }
        if r.is_finite() {
            roots.push(r);
        }
    }
    roots
}

/// Essential matrices compatible with five correspondences `a[i]` ↔ `b[i]` (normalized image
/// coordinates of views 1 and 2): up to ten.
pub fn essentials(a: &[[f64; 2]], b: &[[f64; 2]]) -> Vec<M3> {
    assert!(a.len() == 5 && b.len() == 5);
    // epipolar constraints, E row major: coefficient of E_ij is b_i a_j
    let mut q = SMatrix::<f64, 9, 9>::zeros();
    for k in 0..5 {
        let (pa, pb) = ([a[k][0], a[k][1], 1.0], [b[k][0], b[k][1], 1.0]);
        for i in 0..3 {
            for j in 0..3 {
                q[(k, 3 * i + j)] = pb[i] * pa[j];
            }
        }
    }
    let svd = q.svd(false, true);
    let vt = svd.v_t.unwrap();
    let mut idx: Vec<usize> = (0..9).collect();
    idx.sort_by(|&i, &j| svd.singular_values[i].total_cmp(&svd.singular_values[j]));
    // the four smallest (the null space: four of them are zero, padded rows included)
    let basis: Vec<[f64; 9]> = idx[..4].iter().map(|&r| std::array::from_fn(|c| vt[(r, c)])).collect();
    let (x, y, z, w) = (&basis[0], &basis[1], &basis[2], &basis[3]);
    let e: [[P3; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| P3::linear(x[3 * i + j], y[3 * i + j], z[3 * i + j], w[3 * i + j])));
    // the ten cubic constraints
    let mut eqs: Vec<P3> = Vec::with_capacity(10);
    let det = e[0][0]
        .mul(&e[1][1].mul(&e[2][2]).add(&e[1][2].mul(&e[2][1]).scale(-1.0)))
        .add(&e[0][1].mul(&e[1][2].mul(&e[2][0]).add(&e[1][0].mul(&e[2][2]).scale(-1.0))))
        .add(&e[0][2].mul(&e[1][0].mul(&e[2][1]).add(&e[1][1].mul(&e[2][0]).scale(-1.0))));
    eqs.push(det);
    // E Eᵀ
    let eet: [[P3; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| (0..3).fold(P3::zero(), |acc, k| acc.add(&e[i][k].mul(&e[j][k])))));
    let tr = eet[0][0].add(&eet[1][1]).add(&eet[2][2]);
    #[allow(clippy::needless_range_loop)]
    for i in 0..3 {
        for j in 0..3 {
            let mut s = P3::zero();
            for k in 0..3 {
                s = s.add(&eet[i][k].mul(&e[k][j]).scale(2.0));
            }
            s = s.add(&tr.mul(&e[i][j]).scale(-1.0));
            eqs.push(s);
        }
    }
    let mut m = SMatrix::<f64, 10, 20>::zeros();
    for (r, eq) in eqs.iter().enumerate() {
        for (c, &(ea, eb, ec)) in ORDER.iter().enumerate() {
            m[(r, c)] = eq.0[ea * 16 + eb * 4 + ec];
        }
    }
    // Gauss-Jordan: [I | B]
    let left: SMatrix<f64, 10, 10> = m.fixed_view::<10, 10>(0, 0).into_owned();
    let right: SMatrix<f64, 10, 10> = m.fixed_view::<10, 10>(0, 10).into_owned();
    let Some(bm) = left.lu().solve(&right) else { return Vec::new() };
    // row r (r = 4..9) of B: the remainder of monomial r over the basis monomials 10..19;
    // its x, y and constant parts as polynomials in z
    let parts = |r: usize| -> [Pz; 3] {
        let c = |k: usize| bm[(r, k - 10)];
        [vec![c(12), c(11), c(10)], vec![c(15), c(14), c(13)], vec![c(19), c(18), c(17), c(16)]]
    };
    // ⟨row r⟩ − z ⟨row r+1⟩ cancels the leading monomials (x²z − z·x², ...)
    let diff = |r: usize| -> [Pz; 3] {
        let (e, f) = (parts(r), parts(r + 1));
        std::array::from_fn(|k| pz_add(&e[k], &pz_mul(&[0.0, 1.0], &f[k]), -1.0))
    };
    let bz = [diff(4), diff(6), diff(8)];
    let det3 = |m: &[[Pz; 3]; 3]| -> Pz {
        // expansion along the first row
        let m11 = pz_add(&pz_mul(&m[1][1], &m[2][2]), &pz_mul(&m[1][2], &m[2][1]), -1.0);
        let m10 = pz_add(&pz_mul(&m[1][0], &m[2][2]), &pz_mul(&m[1][2], &m[2][0]), -1.0);
        let m12 = pz_add(&pz_mul(&m[1][0], &m[2][1]), &pz_mul(&m[1][1], &m[2][0]), -1.0);
        let a = pz_mul(&m[0][0], &m11);
        let b = pz_mul(&m[0][1], &m10);
        let c = pz_mul(&m[0][2], &m12);
        pz_add(&pz_add(&a, &b, -1.0), &c, 1.0)
    };
    let poly = det3(&bz);
    let mut out = Vec::new();
    for zr in real_roots(&poly) {
        let row = |i: usize| V3::new(pz_eval(&bz[i][0], zr), pz_eval(&bz[i][1], zr), pz_eval(&bz[i][2], zr));
        let (r0, r1, r2) = (row(0), row(1), row(2));
        // null vector of the 3 × 3 matrix: the largest cross product of two rows
        let cands = [r0.cross(&r1), r0.cross(&r2), r1.cross(&r2)];
        let v = cands.iter().max_by(|a, b| a.norm().total_cmp(&b.norm())).unwrap();
        if v.z.abs() < 1e-12 {
            continue;
        }
        let (xr, yr) = (v.x / v.z, v.y / v.z);
        let em = M3::from_fn(|i, j| xr * x[3 * i + j] + yr * y[3 * i + j] + zr * z[3 * i + j] + w[3 * i + j]);
        let n = em.norm();
        if n > 1e-12 && n.is_finite() {
            out.push(em / n);
        }
    }
    out
}

/// The four poses an essential matrix allows (R from U W Vᵀ or U Wᵀ Vᵀ, t = ±u₃).
pub fn decompose(e: &M3) -> [Pose; 4] {
    let svd = e.svd(true, true);
    let (mut u, mut vt) = (svd.u.unwrap(), svd.v_t.unwrap());
    if u.determinant() < 0.0 {
        u = -u;
    }
    if vt.determinant() < 0.0 {
        vt = -vt;
    }
    let w = M3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    let r1 = u * w * vt;
    let r2 = u * w.transpose() * vt;
    let t = V3::new(u[(0, 2)], u[(1, 2)], u[(2, 2)]);
    [Pose { r: r1, t }, Pose { r: r1, t: -t }, Pose { r: r2, t }, Pose { r: r2, t: -t }]
}

/// Sampson's first-order squared distance of a correspondence to the epipolar geometry of E
/// (normalized coordinates).
pub fn sampson(e: &M3, a: [f64; 2], b: [f64; 2]) -> f64 {
    let (pa, pb) = (V3::new(a[0], a[1], 1.0), V3::new(b[0], b[1], 1.0));
    let ea = e * pa;
    let etb = e.transpose() * pb;
    let num = pb.dot(&ea);
    let den = ea.x * ea.x + ea.y * ea.y + etb.x * etb.x + etb.y * etb.y;
    num * num / den.max(1e-300)
}

/// Of the four poses of E, the one that puts the most correspondences in front of both
/// cameras, and how many.
pub fn choose_pose(e: &M3, a: &[[f64; 2]], b: &[[f64; 2]]) -> (Pose, usize) {
    let mut best = (Pose::IDENTITY, 0usize);
    for p in decompose(e) {
        let n = a
            .iter()
            .zip(b)
            .filter(|(pa, pb)| triangulate_two(&Pose::IDENTITY, &p, **pa, **pb).is_some_and(|x| x.z > 0.0 && p.apply(&x).z > 0.0))
            .count();
        if n > best.1 {
            best = (p, n);
        }
    }
    best
}

/// `E = [t]× R` of a pose.
pub fn essential_of(p: &Pose) -> M3 {
    skew(&p.t) * p.r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::exp_so3;
    use crate::rng::Rng;

    #[test]
    fn cinq_points() {
        let mut rng = Rng::new(7);
        for trial in 0..50 {
            let r = exp_so3(&V3::new(rng.range(-0.3, 0.3), rng.range(-0.3, 0.3), rng.range(-0.3, 0.3)));
            let t = V3::new(rng.range(-1.0, 1.0), rng.range(-0.3, 0.3), rng.range(-0.3, 0.3)).normalize();
            let pose = Pose { r, t };
            let mut a = Vec::new();
            let mut b = Vec::new();
            while a.len() < 5 {
                let x = V3::new(rng.range(-3.0, 3.0), rng.range(-2.0, 2.0), rng.range(4.0, 10.0));
                let y = pose.apply(&x);
                if y.z <= 0.1 {
                    continue;
                }
                a.push([x.x / x.z, x.y / x.z]);
                b.push([y.x / y.z, y.y / y.z]);
            }
            let es = essentials(&a, &b);
            let truth = essential_of(&pose);
            let truth = truth / truth.norm();
            let best = es.iter().map(|e| (e - truth).norm().min((e + truth).norm())).fold(f64::MAX, f64::min);
            assert!(best < 1e-6, "trial {trial}: {} solutions, difference {best}", es.len());
            let gap = |e: &M3| (e - truth).norm().min((e + truth).norm());
            let nearest = es.iter().min_by(|x, y| gap(x).total_cmp(&gap(y))).unwrap();
            let (p, n) = choose_pose(nearest, &a, &b);
            assert_eq!(n, 5);
            assert!((p.r - r).norm() < 1e-6 && (p.t - t).norm() < 1e-6, "trial {trial}");
        }
    }
}
