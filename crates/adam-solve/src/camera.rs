//! Pinhole camera with radial distortion, rigid poses, rotations.

use crate::{M3, V3};

/// Lens of the camera, shared by every frame (fixed focal length).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Intrinsics {
    /// Focal length in pixels.
    pub f: f64,
    /// Principal point (pixels, y down).
    pub cx: f64,
    pub cy: f64,
    /// Radial distortion (Brown, "Decentering distortion of lenses", 1966): a normalized point
    /// (x, y) is seen at (x, y)·(1 + k1 r² + k2 r⁴), r² = x² + y².
    pub k1: f64,
    pub k2: f64,
}

impl Default for Intrinsics {
    fn default() -> Self {
        Intrinsics { f: 1000.0, cx: 0.0, cy: 0.0, k1: 0.0, k2: 0.0 }
    }
}

impl Intrinsics {
    /// Centred principal point, no distortion.
    pub fn new(f: f64, width: u32, height: u32) -> Intrinsics {
        Intrinsics { f, cx: width as f64 / 2.0, cy: height as f64 / 2.0, k1: 0.0, k2: 0.0 }
    }

    /// Distortion factor at squared radius `r2`.
    pub fn radial(&self, r2: f64) -> f64 {
        1.0 + self.k1 * r2 + self.k2 * r2 * r2
    }

    /// Normalized undistorted coordinates → pixel.
    pub fn to_pixel(&self, n: [f64; 2]) -> [f64; 2] {
        let d = self.radial(n[0] * n[0] + n[1] * n[1]);
        [self.f * n[0] * d + self.cx, self.f * n[1] * d + self.cy]
    }

    /// Pixel → normalized undistorted coordinates (the distortion inverted by fixed-point
    /// iterations, then Newton steps).
    pub fn to_normalized(&self, p: [f64; 2]) -> [f64; 2] {
        let (xd, yd) = ((p[0] - self.cx) / self.f, (p[1] - self.cy) / self.f);
        if self.k1 == 0.0 && self.k2 == 0.0 {
            return [xd, yd];
        }
        // the radius alone: rd = r·(1 + k1 r² + k2 r⁴)
        let rd = (xd * xd + yd * yd).sqrt();
        if rd < 1e-12 {
            return [xd, yd];
        }
        let mut r = rd;
        for _ in 0..30 {
            let r2 = r * r;
            let g = r * (1.0 + self.k1 * r2 + self.k2 * r2 * r2) - rd;
            let dg = 1.0 + 3.0 * self.k1 * r2 + 5.0 * self.k2 * r2 * r2;
            if dg.abs() < 1e-9 {
                break;
            }
            let step = g / dg;
            r -= step;
            if step.abs() < 1e-14 {
                break;
            }
        }
        if !r.is_finite() || r <= 0.0 {
            return [xd, yd];
        }
        let s = r / rd;
        [xd * s, yd * s]
    }

    /// Unit ray through a pixel, in camera space.
    pub fn ray(&self, p: [f64; 2]) -> V3 {
        let n = self.to_normalized(p);
        V3::new(n[0], n[1], 1.0).normalize()
    }
}

/// A camera's pose: world → camera (`X_c = r X_w + t`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Pose {
    pub r: M3,
    pub t: V3,
}

impl Default for Pose {
    fn default() -> Self {
        Pose::IDENTITY
    }
}

impl Pose {
    pub const IDENTITY: Pose = Pose { r: M3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), t: V3::new(0.0, 0.0, 0.0) };

    /// World point in camera space.
    pub fn apply(&self, x: &V3) -> V3 {
        self.r * x + self.t
    }

    /// Centre of the camera in the world.
    pub fn centre(&self) -> V3 {
        -(self.r.transpose() * self.t)
    }

    /// From a camera-to-world rotation and the centre.
    pub fn from_centre(r_wc: M3, c: V3) -> Pose {
        let r = r_wc.transpose();
        Pose { r, t: -(r * c) }
    }

    /// Pixel of a world point, None behind the camera.
    pub fn project(&self, k: &Intrinsics, x: &V3) -> Option<[f64; 2]> {
        let c = self.apply(x);
        if c.z <= 1e-9 {
            return None;
        }
        Some(k.to_pixel([c.x / c.z, c.y / c.z]))
    }
}

/// Skew-symmetric matrix of `v` ([v]× w = v × w).
pub fn skew(v: &V3) -> M3 {
    M3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Rotation of angle |w| around w (Rodrigues' formula).
pub fn exp_so3(w: &V3) -> M3 {
    let th = w.norm();
    let k = skew(w);
    if th < 1e-10 {
        return M3::identity() + k;
    }
    let a = th.sin() / th;
    let b = (1.0 - th.cos()) / (th * th);
    M3::identity() + k * a + k * k * b
}

/// Axis × angle of a rotation matrix.
pub fn log_so3(r: &M3) -> V3 {
    let c = ((r.trace() - 1.0) / 2.0).clamp(-1.0, 1.0);
    let th = c.acos();
    let v = V3::new(r[(2, 1)] - r[(1, 2)], r[(0, 2)] - r[(2, 0)], r[(1, 0)] - r[(0, 1)]);
    if th < 1e-7 {
        return v * 0.5;
    }
    if std::f64::consts::PI - th < 1e-5 {
        // near π: the axis from the symmetric part
        let s = (r + r.transpose()) * 0.5 - M3::identity() * c;
        let mut best = 0;
        for i in 1..3 {
            if s[(i, i)] > s[(best, best)] {
                best = i;
            }
        }
        let mut axis = V3::new(s[(0, best)], s[(1, best)], s[(2, best)]);
        axis /= axis.norm().max(1e-300);
        if axis.dot(&v) < 0.0 {
            axis = -axis;
        }
        return axis * th;
    }
    v * (th / (2.0 * th.sin()))
}

/// Angle between two rotations, degrees.
pub fn rotation_angle_deg(a: &M3, b: &M3) -> f64 {
    let c = (((a.transpose() * b).trace() - 1.0) / 2.0).clamp(-1.0, 1.0);
    c.acos().to_degrees()
}

/// The rotation nearest to `m` (Frobenius norm), through its SVD.
pub fn nearest_rotation(m: &M3) -> M3 {
    let svd = m.svd(true, true);
    let (u, vt) = (svd.u.unwrap(), svd.v_t.unwrap());
    let mut d = M3::identity();
    if (u * vt).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }
    u * d * vt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distorsion_inverse() {
        let k = Intrinsics { f: 1500.0, cx: 960.0, cy: 540.0, k1: -0.08, k2: 0.02 };
        for p in [[100.0, 50.0], [1900.0, 1070.0], [960.0, 540.0], [500.0, 900.0]] {
            let n = k.to_normalized(p);
            let q = k.to_pixel(n);
            assert!((q[0] - p[0]).abs() < 1e-8 && (q[1] - p[1]).abs() < 1e-8, "{p:?} {q:?}");
        }
    }

    #[test]
    fn rotations() {
        for w in [V3::new(0.1, -0.2, 0.3), V3::new(0.0, 0.0, 1e-12), V3::new(3.0, 0.1, 0.0)] {
            let r = exp_so3(&w);
            assert!((r.determinant() - 1.0).abs() < 1e-12);
            let w2 = log_so3(&r);
            assert!((exp_so3(&w2) - r).norm() < 1e-9, "{w:?} {w2:?}");
        }
    }
}
