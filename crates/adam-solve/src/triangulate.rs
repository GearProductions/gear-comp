//! Triangulation: the linear (DLT) method of Hartley and Sturm, "Triangulation", CVIU 68(2),
//! 1997, on normalized image coordinates; bundle adjustment refines it afterwards.

use crate::{Pose, V3};
use nalgebra::Matrix4;

/// World point seen at normalized coordinates `obs[i]` by cameras `poses[i]` (two or more), by
/// the homogeneous linear method; None when it lies at infinity.
pub fn triangulate(poses: &[&Pose], obs: &[[f64; 2]]) -> Option<V3> {
    let mut a = Matrix4::<f64>::zeros();
    for (p, o) in poses.iter().zip(obs) {
        let row = |k: usize| nalgebra::RowVector4::new(p.r[(k, 0)], p.r[(k, 1)], p.r[(k, 2)], p.t[k]);
        let (p0, p1, p2) = (row(0), row(1), row(2));
        for r in [p2 * o[0] - p0, p2 * o[1] - p1] {
            // normalized rows: each observation weighs the same
            let r = r / r.norm().max(1e-300);
            a += r.transpose() * r;
        }
    }
    let eig = a.symmetric_eigen();
    let mut k = 0;
    for i in 1..4 {
        if eig.eigenvalues[i] < eig.eigenvalues[k] {
            k = i;
        }
    }
    let v = eig.eigenvectors.column(k);
    if v[3].abs() < 1e-12 {
        return None;
    }
    let x = V3::new(v[0] / v[3], v[1] / v[3], v[2] / v[3]);
    x.iter().all(|c| c.is_finite()).then_some(x)
}

pub fn triangulate_two(a: &Pose, b: &Pose, xa: [f64; 2], xb: [f64; 2]) -> Option<V3> {
    triangulate(&[a, b], &[xa, xb])
}

/// Largest angle (degrees) between the rays from the camera centres `centres` to `x`.
pub fn max_angle_deg(centres: &[V3], x: &V3) -> f64 {
    let rays: Vec<V3> = centres.iter().map(|c| (x - c).normalize()).collect();
    let mut best = 0.0f64;
    for i in 0..rays.len() {
        for j in i + 1..rays.len() {
            best = best.max(rays[i].dot(&rays[j]).clamp(-1.0, 1.0).acos());
        }
    }
    best.to_degrees()
}
