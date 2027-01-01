//! Homography between two views by the normalized direct linear transform (Hartley, "In
//! defense of the eight-point algorithm", IEEE PAMI 19(6), 1997): a rotation alone, or a
//! plane, maps one view onto the other by a homography. Its fit, against the essential
//! matrix's, tells a shot without parallax.

use crate::M3;
use nalgebra::{SMatrix, Vector3};

/// Homography from four or more correspondences `a[i]` → `b[i]`; None when degenerate.
pub fn fit(a: &[[f64; 2]], b: &[[f64; 2]]) -> Option<M3> {
    let n = a.len();
    if n < 4 {
        return None;
    }
    let norm = |p: &[[f64; 2]]| -> M3 {
        let (mx, my) = (p.iter().map(|q| q[0]).sum::<f64>() / n as f64, p.iter().map(|q| q[1]).sum::<f64>() / n as f64);
        let d = p.iter().map(|q| ((q[0] - mx).powi(2) + (q[1] - my).powi(2)).sqrt()).sum::<f64>() / n as f64;
        let s = std::f64::consts::SQRT_2 / d.max(1e-12);
        M3::new(s, 0.0, -s * mx, 0.0, s, -s * my, 0.0, 0.0, 1.0)
    };
    let (ta, tb) = (norm(a), norm(b));
    let mut ata = SMatrix::<f64, 9, 9>::zeros();
    for i in 0..n {
        let pa = ta * Vector3::new(a[i][0], a[i][1], 1.0);
        let pb = tb * Vector3::new(b[i][0], b[i][1], 1.0);
        let (x, y, u, v) = (pa.x, pa.y, pb.x, pb.y);
        let r1 = SMatrix::<f64, 1, 9>::from_row_slice(&[-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u]);
        let r2 = SMatrix::<f64, 1, 9>::from_row_slice(&[0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v]);
        ata += r1.transpose() * r1 + r2.transpose() * r2;
    }
    let eig = ata.symmetric_eigen();
    let k = (0..9).min_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]))?;
    let h = eig.eigenvectors.column(k);
    let hn = M3::new(h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8]);
    let hm = tb.try_inverse()? * hn * ta;
    let s = hm[(2, 2)];
    if s.abs() < 1e-12 {
        return Some(hm / hm.norm());
    }
    Some(hm / s)
}

/// Squared transfer error of `a` → `b` under `h`.
pub fn error2(h: &M3, a: [f64; 2], b: [f64; 2]) -> f64 {
    let p = h * Vector3::new(a[0], a[1], 1.0);
    if p.z.abs() < 1e-12 {
        return f64::MAX;
    }
    (p.x / p.z - b[0]).powi(2) + (p.y / p.z - b[1]).powi(2)
}
