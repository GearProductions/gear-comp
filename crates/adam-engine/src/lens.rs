//! LensDistortion node: undistort or distort an image according to a published lens model.
//!
//! Models (public formulas, coefficients compatible with OpenCV calibrations):
//! - "brown": Brown-Conrady, radial k1 k2 k3 and tangential p1 p2 (OpenCV convention);
//! - "fisheye": Kannala-Brandt (OpenCV fisheye), θd = θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸);
//! - "division": division model (Fitzgibbon), undistorted point = distorted point / (1 + k1 r² + k2 r⁴).
//!
//! Normalized coordinates: (pixel − centre) / N, y down (like OpenCV). N = half-diagonal
//! (r = 1 in the corners), half-width (r = 1 at the left and right edges) or focal length in pixels
//! (fx, fy: OpenCV calibrations). Zoom enlarges the output image around the centre.
//!
//! "Undistort": the output image is distortion-free; each pixel reads the input image at the
//! corresponding distorted point. "Distort": the inverse (CG render put back into the lens).
//! The direction without a direct formula is obtained by Newton (12 steps), written the same way in `k_lens`.

use crate::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct LensDistortionParams {
    /// "brown", "fisheye", "division".
    pub model: String,
    /// "undistort" or "distort".
    pub direction: String,
    /// k1..k4 (Brown: k1..k3; division: k1, k2).
    pub k: [f32; 4],
    /// Tangential p1, p2 (Brown).
    pub p: [f32; 2],
    /// "diagonal", "width", "focal".
    pub norm: String,
    /// Focal length in full-resolution pixels (fx, fy), for "focal" normalization.
    pub focal: [f32; 2],
    /// Offset of the optical centre from the image centre, pixels, y up.
    pub center: [f32; 2],
    /// Output scaling (1 = none).
    pub scale: f32,
    pub filter: String,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for LensDistortionParams {
    fn default() -> Self {
        LensDistortionParams {
            model: "brown".into(),
            direction: "undistort".into(),
            k: [0.0; 4],
            p: [0.0; 2],
            norm: "diagonal".into(),
            focal: [1000.0, 1000.0],
            center: [0.0, 0.0],
            scale: 1.0,
            filter: "Cubic".into(),
            mix: 1.0,
            mask_invert: false,
        }
    }
}

pub const MODELS: [&str; 3] = ["brown", "fisheye", "division"];

impl LensDistortionParams {
    pub fn model_id(&self) -> u32 {
        MODELS.iter().position(|m| *m == self.model).unwrap_or(0) as u32
    }

    /// Centre (full-resolution pixels, y down) and normalization (Nx, Ny).
    pub fn frame(&self, w: u32, h: u32) -> ([f64; 2], [f64; 2]) {
        let c = [w as f64 * 0.5 + self.center[0] as f64, h as f64 * 0.5 - self.center[1] as f64];
        let n = match self.norm.as_str() {
            "width" => [w as f64 * 0.5; 2],
            "focal" => [self.focal[0].max(1e-3) as f64, self.focal[1].max(1e-3) as f64],
            _ => [0.5 * ((w as f64).powi(2) + (h as f64).powi(2)).sqrt(); 2],
        };
        (c, n)
    }

    /// The model has no direct formula in this direction: Newton.
    fn needs_inverse(&self) -> bool {
        let division = self.model_id() == 2;
        (self.direction == "distort") != division
    }

    /// Direct formula of the model (f32, like the kernel): Brown / fisheye: undistorted → distorted;
    /// division: distorted → undistorted.
    fn forward(&self, v: [f32; 2]) -> [f32; 2] {
        let [k1, k2, k3, k4] = self.k;
        let (x, y) = (v[0], v[1]);
        let r2 = x * x + y * y;
        match self.model_id() {
            1 => {
                let r = r2.sqrt();
                if r < 1e-8 {
                    return v;
                }
                let t = r.atan();
                let t2 = t * t;
                let td = t * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))));
                let s = td / r;
                [x * s, y * s]
            }
            2 => {
                let s = 1.0 / (1.0 + r2 * (k1 + r2 * k2));
                [x * s, y * s]
            }
            _ => {
                let [p1, p2] = self.p;
                let rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
                [x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x), y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y]
            }
        }
    }

    /// Normalized input point read by normalized output point `o` (None: no
    /// solution, the pixel stays black).
    pub fn map_norm(&self, o: [f32; 2]) -> Option<[f32; 2]> {
        if !self.needs_inverse() {
            let s = self.forward(o);
            return (s[0].is_finite() && s[1].is_finite()).then_some(s);
        }
        // Newton: forward(s) = o, starting at o, Jacobian by central differences
        let mut s = o;
        let e = 1e-3f32;
        for _ in 0..12 {
            let f = self.forward(s);
            let (rx, ry) = (f[0] - o[0], f[1] - o[1]);
            let fx1 = self.forward([s[0] + e, s[1]]);
            let fx0 = self.forward([s[0] - e, s[1]]);
            let fy1 = self.forward([s[0], s[1] + e]);
            let fy0 = self.forward([s[0], s[1] - e]);
            let (a, c) = ((fx1[0] - fx0[0]) / (2.0 * e), (fx1[1] - fx0[1]) / (2.0 * e));
            let (b, d) = ((fy1[0] - fy0[0]) / (2.0 * e), (fy1[1] - fy0[1]) / (2.0 * e));
            let det = a * d - b * c;
            if det.abs() < 1e-12 || !det.is_finite() {
                return None;
            }
            s = [s[0] - (d * rx - b * ry) / det, s[1] - (-c * rx + a * ry) / det];
        }
        let f = self.forward(s);
        let err = ((f[0] - o[0]).powi(2) + (f[1] - o[1]).powi(2)).sqrt();
        (err < 1e-3 && s[0].is_finite() && s[1].is_finite()).then_some(s)
    }

    /// Position read in the input (full-resolution pixels, y down) for point `p`
    /// of the output.
    pub fn map(&self, w: u32, h: u32, p: [f32; 2]) -> Option<[f32; 2]> {
        let (c, n) = self.frame(w, h);
        let z = self.scale.max(1e-3);
        let o = [((p[0] as f64 - c[0]) / n[0]) as f32 / z, ((p[1] as f64 - c[1]) / n[1]) as f32 / z];
        let s = self.map_norm(o)?;
        Some([(c[0] + s[0] as f64 * n[0]) as f32, (c[1] + s[1] as f64 * n[1]) as f32])
    }
}

/// Header of the `k_lens` aux block (words): 0 model, 1 Newton, 2 filter, 3 invert mask,
/// 4..8 k, 8..10 p, 10..12 N, 12..14 centre, 15 zoom, 16 level scale, 17 mix,
/// 18 start of the input tile table (relative), 19 w, 20 h of the level.
pub const LENS_HDR: usize = 24;

impl Engine {
    pub(crate) fn lens_eval(&mut self, p: &LensDistortionParams, inputs: &[Option<usize>], mask_ch: &MaskChannel, level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let mut out = vec![NO_TILE; tiles.len()];
        let Some(inp) = inputs.first().copied().flatten() else { return out };
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let s = (1u32 << level) as f32;
        let filter = crate::warp::filter_id(&p.filter);
        let marg = if filter == 0 { 1.0 } else { 4.0 };
        // input tiles read: source positions of a 9 × 9 point grid per tile
        let mut need: std::collections::BTreeSet<(u32, u32)> = std::collections::BTreeSet::new();
        let t = TILE as f32;
        for tc in tiles {
            let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            for iy in 0..=8 {
                for ix in 0..=8 {
                    let q = [(tc.tx as f32 * t + t * ix as f32 / 8.0) * s, (tc.ty as f32 * t + t * iy as f32 / 8.0) * s];
                    if let Some(m) = p.map(w, h, q) {
                        x0 = x0.min(m[0] / s);
                        x1 = x1.max(m[0] / s);
                        y0 = y0.min(m[1] / s);
                        y1 = y1.max(m[1] / s);
                    }
                }
            }
            if x0 > x1 {
                continue;
            }
            // margin: filter, plus the curvature between two grid points
            let mg = marg + 0.25 * t;
            if x1 + mg < 0.0 || y1 + mg < 0.0 || x0 - mg >= lw as f32 || y0 - mg >= lh as f32 {
                continue;
            }
            let cl = |v: f32, m: u32| ((v / t).floor() as i64).clamp(0, m as i64 - 1) as u32;
            for ty in cl(y0 - mg, gy)..=cl(y1 + mg, gy) {
                for tx in cl(x0 - mg, gx)..=cl(x1 + mg, gx) {
                    need.insert((tx, ty));
                }
            }
        }
        let need: Vec<TileCoord> = need.into_iter().map(|(tx, ty)| TileCoord { tx, ty }).collect();
        let table: Vec<u32> = if need.is_empty() {
            vec![0, 0, 0, 0]
        } else {
            let ins = self.eval(inp, RGBA, level, &need);
            let map: HashMap<TileCoord, TileRef> = need.iter().copied().zip(ins).collect();
            let (ox, oy) = (need.iter().map(|t| t.tx).min().unwrap(), need.iter().map(|t| t.ty).min().unwrap());
            let (ex, ey) = (need.iter().map(|t| t.tx).max().unwrap() + 1, need.iter().map(|t| t.ty).max().unwrap() + 1);
            let mut v = vec![ox, oy, ex - ox, ey - oy];
            for ty in oy..ey {
                for tx in ox..ex {
                    v.push(map.get(&TileCoord { tx, ty }).map_or(NONE, |r| r[0]));
                }
            }
            v
        };
        let srcs = self.eval(inp, RGBA, level, tiles);
        let masks = match inputs.get(1).copied().flatten() {
            Some(mk) => self.eval_mask(mask_ch, mk, level, tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        let (c, n) = p.frame(w, h);
        let f = |v: f32| v.to_bits();
        let mut blk = vec![0u32; LENS_HDR];
        blk[0] = p.model_id();
        blk[1] = p.needs_inverse() as u32;
        blk[2] = filter;
        blk[3] = p.mask_invert as u32;
        for i in 0..4 {
            blk[4 + i] = f(p.k[i]);
        }
        blk[8] = f(p.p[0]);
        blk[9] = f(p.p[1]);
        blk[10] = f(n[0] as f32);
        blk[11] = f(n[1] as f32);
        blk[12] = f(c[0] as f32);
        blk[13] = f(c[1] as f32);
        blk[15] = f(p.scale.max(1e-3));
        blk[16] = f(s);
        blk[17] = f(p.mix.clamp(0.0, 1.0));
        blk[18] = LENS_HDR as u32;
        blk[19] = lw;
        blk[20] = lh;
        blk.extend(table);
        let Some(off) = self.push_aux(&blk) else { return out };
        let mut jobs = Vec::with_capacity(tiles.len());
        for (i, tc) in tiles.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*tc), false) else { continue };
            let mut j = Job::new(r[0], level, *tc, lw, lh, [0.0; 16]);
            j.a[4] = srcs[i][0];
            j.b[4] = masks[i][0];
            j.pad2 = off;
            jobs.push(j);
            out[i] = r;
        }
        self.dispatch(Kernel::Lens, &jobs);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lp(model: &str, dir: &str, k: [f32; 4], p: [f32; 2]) -> LensDistortionParams {
        LensDistortionParams { model: model.into(), direction: dir.into(), k, p, ..Default::default() }
    }

    #[test]
    fn identite_sans_coefficients() {
        // (the fisheye without coefficients is the equidistant fisheye θd = θ, not the identity)
        for m in ["brown", "division"] {
            for d in ["undistort", "distort"] {
                let q = lp(m, d, [0.0; 4], [0.0; 2]).map(1920, 1080, [100.5, 900.5]).unwrap();
                assert!((q[0] - 100.5).abs() < 1e-3 && (q[1] - 900.5).abs() < 1e-3, "{m} {d} {q:?}");
            }
        }
    }

    #[test]
    fn aller_retour() {
        // distorting then undistorting returns the starting point
        let cases = [lp("brown", "", [-0.12, 0.03, -0.004, 0.0], [0.002, -0.001]), lp("fisheye", "", [0.05, -0.01, 0.002, 0.0], [0.0; 2]), lp("division", "", [-0.15, 0.02, 0.0, 0.0], [0.0; 2])];
        for c in cases {
            let und = LensDistortionParams { direction: "undistort".into(), ..c.clone() };
            let dis = LensDistortionParams { direction: "distort".into(), ..c.clone() };
            for pt in [[10.5f32, 20.5], [960.0, 540.0], [1800.5, 1000.5], [400.0, 700.0]] {
                let a = dis.map(1920, 1080, pt).unwrap();
                let b = und.map(1920, 1080, a).unwrap();
                assert!((b[0] - pt[0]).abs() < 0.05 && (b[1] - pt[1]).abs() < 0.05, "{} {pt:?} → {a:?} → {b:?}", c.model);
            }
        }
    }

    #[test]
    fn brown_opencv() {
        // value computed by hand with the OpenCV formulas (focal length 1000, centre in the middle)
        let mut q = lp("brown", "undistort", [0.1, 0.0, 0.0, 0.0], [0.01, 0.0]);
        q.norm = "focal".into();
        let m = q.map(2000, 1000, [1500.0, 500.0]).unwrap();
        // x = 0.5, y = 0: xd = 0.5 (1 + 0.1 × 0.25) = 0.5125; yd = p1 (r² + 2y²) = 0.0025
        assert!((m[0] - 1512.5).abs() < 1e-2 && (m[1] - 502.5).abs() < 1e-2, "{m:?}");
    }
}
