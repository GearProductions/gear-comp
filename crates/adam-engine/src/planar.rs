//! PlanarTracker node: a planar surface, marked by a polygon drawn on it, tracked from frame to
//! frame with a full homography (perspective), and the plane's four corners ("surface") that
//! follow it. Renders as a CornerPin (match-move or stabilize); exports a keyed CornerPin.
//!
//! Coordinates: full-resolution pixels, y up (like the CornerPin). `region` and `surface` are
//! expressed at frame `base`; each tracked frame f holds the homography H_f (base → frame f).
//!
//! Tracking a frame: the template (pixels inside the polygon, read at the nearest key frame
//! through its homography) is aligned with the image by Gauss-Newton on the 8 homography
//! parameters, plus gain and bias, coarse to fine (box-blurred images), starting from the
//! predicted homography after a coarse translation search. Robust (Huber) weights limit the
//! effect of occlusions. Error = 1 − normalized correlation of the template and the aligned
//! image.
//!
//! With a learned guide (`tracker::PointGuide`), a grid of points inside the polygon is
//! followed by the guide; the homography that best maps the points it sees visible (RANSAC,
//! then least squares on the consistent ones) is the starting point of the alignment instead
//! of the prediction, and a frame that does not align gets no sample without stopping the run.

use crate::tracker::{Keys, PointGuide, Region};
use crate::warp::{self, M3};
use crate::*;
use std::collections::BTreeMap;

pub const IDENT: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

fn m3(h: &[f64; 9]) -> M3 {
    [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]]
}

/// Flattened, normalized (last entry 1).
fn flat(m: &M3) -> [f64; 9] {
    let s = if m[2][2].abs() > 1e-12 { m[2][2] } else { 1.0 };
    [m[0][0] / s, m[0][1] / s, m[0][2] / s, m[1][0] / s, m[1][1] / s, m[1][2] / s, m[2][0] / s, m[2][1] / s, 1.0]
}

/// y up ↔ y down for an image of height h (its own inverse).
fn flip(h: f64) -> M3 {
    [[1.0, 0.0, 0.0], [0.0, -1.0, h], [0.0, 0.0, 1.0]]
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PlanarSample {
    /// Homography base → this frame (y up), row major, last entry 1.
    pub h: [f64; 9],
    /// 1 − normalized correlation with the template (0 = perfect).
    pub error: f32,
    /// Key frame: its image is a template source.
    pub key: bool,
}

impl Default for PlanarSample {
    fn default() -> Self {
        PlanarSample { h: IDENT, error: 0.0, key: false }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PlanarParams {
    /// Tracked area (polygon, 3 points or more), y up, at frame `base`.
    pub region: Vec<[f32; 2]>,
    /// Plane corners (bottom left, bottom right, top right, top left), y up, at frame `base`.
    pub surface: [[f32; 2]; 4],
    /// False until the region is filled (then: a rectangle at the image centre).
    pub set: bool,
    /// Frame where `region` and `surface` are expressed (its homography is the identity).
    pub base: i32,
    pub samples: BTreeMap<i32, PlanarSample>,
    /// "none", "matchmove", "stabilize".
    pub mode: String,
    pub reference_frame: i32,
    /// Tracking stops when the error goes above this.
    pub error_max: f32,
    /// Tolerates brightness / contrast changes (gain and bias solved).
    pub adjust_luminance: bool,
    /// Takes a new template every N tracked frames (0 = only at key frames).
    pub grab_every: u32,
    /// Starts from the homography the motion predicts.
    pub predict: bool,
    /// Learned guide (see TrackerParams::guide), "" for none.
    pub guide: String,
    pub filter: String,
    pub black_outside: bool,
    /// Motion blur of the match-move / stabilisation (see warp::TransformParams).
    pub motion_samples: u32,
    pub shutter: f32,
    pub shutter_mode: String,
    pub shutter_offset: f32,
}

impl Default for PlanarParams {
    fn default() -> Self {
        PlanarParams {
            region: Vec::new(),
            surface: [[0.0; 2]; 4],
            set: false,
            base: 1,
            samples: BTreeMap::new(),
            mode: "none".into(),
            reference_frame: 1,
            error_max: 0.35,
            adjust_luminance: true,
            grab_every: 0,
            predict: true,
            guide: crate::tracker::DEFAULT_GUIDE.into(),
            filter: "Cubic".into(),
            black_outside: true,
            motion_samples: 1,
            shutter: 0.5,
            shutter_mode: "centred".into(),
            shutter_offset: -0.25,
        }
    }
}

impl PlanarParams {
    /// New node (or emptied region): a rectangle at the image centre, a third of its size,
    /// surface on it. Returns true when it did.
    pub fn init(&mut self, w: u32, h: u32) -> bool {
        // a region given before the panel opened (by a script, an agent's set_params) is kept;
        // a surface left at zero takes the region's bounds
        if self.region.len() >= 3 {
            if !self.set && self.surface.iter().all(|c| c[0] == 0.0 && c[1] == 0.0) {
                let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
                for p in &self.region {
                    for k in 0..2 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                self.surface = [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]];
            }
            self.set = true;
            return false;
        }
        let (w, h) = (w as f32, h as f32);
        let q = [[w / 3.0, h / 3.0], [2.0 * w / 3.0, h / 3.0], [2.0 * w / 3.0, 2.0 * h / 3.0], [w / 3.0, 2.0 * h / 3.0]];
        self.region = q.to_vec();
        self.surface = q;
        self.set = true;
        true
    }

    /// Homography base → frame f (y up): the sample, else interpolated between the nearest
    /// ones, else held; identity without samples.
    pub fn h_at(&self, f: i32) -> M3 {
        if let Some(s) = self.samples.get(&f) {
            return m3(&s.h);
        }
        let before = self.samples.range(..f).next_back();
        let after = self.samples.range(f + 1..).next();
        match (before, after) {
            (Some((fa, a)), Some((fb, b))) => {
                let t = (f - fa) as f64 / (fb - fa) as f64;
                let mut h = [0.0; 9];
                for i in 0..9 {
                    h[i] = a.h[i] + (b.h[i] - a.h[i]) * t;
                }
                m3(&h)
            }
            (Some((_, a)), None) => m3(&a.h),
            (None, Some((_, b))) => m3(&b.h),
            (None, None) => m3(&IDENT),
        }
    }

    pub fn map(&self, f: i32, p: [f32; 2]) -> [f32; 2] {
        let q = warp::apply(&self.h_at(f), [p[0] as f64, p[1] as f64]);
        [q[0] as f32, q[1] as f32]
    }

    /// Back from frame f to base coordinates (editing the shapes at any frame).
    pub fn unmap(&self, f: i32, p: [f32; 2]) -> [f32; 2] {
        match warp::inv(&self.h_at(f)) {
            Some(m) => {
                let q = warp::apply(&m, [p[0] as f64, p[1] as f64]);
                [q[0] as f32, q[1] as f32]
            }
            None => p,
        }
    }

    pub fn surface_at(&self, f: i32) -> [[f32; 2]; 4] {
        self.surface.map(|p| self.map(f, p))
    }

    pub fn region_at(&self, f: i32) -> Vec<[f32; 2]> {
        self.region.iter().map(|p| self.map(f, *p)).collect()
    }

    /// A CornerPin carrying this node's motion blur settings (the rest by default).
    fn blur_of_export(&self) -> CornerPinParams {
        CornerPinParams { motion_samples: self.motion_samples, shutter: self.shutter, shutter_mode: self.shutter_mode.clone(), shutter_offset: self.shutter_offset, ..Default::default() }
    }

    /// The output at frame f: the surface at the reference frame moved onto the surface at f
    /// (stabilize: inverted).
    pub fn cornerpin_at(&self, f: i32) -> CornerPinParams {
        let moving = self.mode != "none" && !self.samples.is_empty();
        let to = self.surface_at(if moving { f } else { self.reference_frame });
        CornerPinParams { to, from: self.surface_at(self.reference_frame), set: true, invert: self.mode == "stabilize", filter: self.filter.clone(), black_outside: self.black_outside, ..self.blur_of_export() }
    }

    /// The output changes from frame to frame.
    pub fn animated(&self) -> bool {
        self.mode != "none" && !self.samples.is_empty()
    }

    /// Key frame used as template source when tracking from `f` in direction `dir`.
    pub fn key_frame(&self, f: i32, dir: i32) -> Option<i32> {
        let behind: Vec<(&i32, &PlanarSample)> = if dir >= 0 { self.samples.range(..=f).rev().collect() } else { self.samples.range(f..).collect() };
        behind.iter().find(|(_, s)| s.key).or(behind.first()).map(|(k, _)| **k).or_else(|| self.samples.keys().next().copied())
    }

    /// Removes the samples after (`dir` > 0) or before (`dir` < 0) frame `f`, or all of them
    /// but the keys (`dir` = 0).
    pub fn clear_dir(&mut self, f: i32, dir: i32) {
        self.samples.retain(|k, s| s.key || (dir > 0 && *k <= f) || (dir < 0 && *k >= f));
    }

    /// Export as a CornerPin: "from" = the surface at the reference frame, "to" keyed at every
    /// tracked frame (stabilize: inverted). None without tracked frames.
    pub fn bake_cornerpin(&self, stabilize: bool) -> Option<(CornerPinParams, Keys)> {
        if self.samples.is_empty() {
            return None;
        }
        let from = self.surface_at(self.reference_frame);
        let mut keys = Keys::new();
        for &f in self.samples.keys() {
            for (i, p) in self.surface_at(f).iter().enumerate() {
                for (c, v) in p.iter().enumerate() {
                    keys.entry(format!("/kind/CornerPin/to/{i}/{c}")).or_default().keys.push(crate::anim::Key { frame: f as f32, value: *v, interp: crate::anim::Interp::Linear, ..Default::default() });
                }
            }
        }
        keys.retain(|_, c| c.keys.iter().any(|k| (k.value - c.keys[0].value).abs() > 1e-6));
        Some((CornerPinParams { to: from, from, set: true, invert: stabilize, filter: self.filter.clone(), black_outside: self.black_outside, ..self.blur_of_export() }, keys))
    }
}

/// Point inside a polygon (even-odd rule).
pub fn inside(poly: &[[f64; 2]], p: [f64; 2]) -> bool {
    let mut c = false;
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + n - 1) % n]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
    }
    c
}

/// Template at one blur level: points (base coordinates, y down) and their values.
#[derive(Clone, Debug)]
pub struct Level {
    pub k: i32,
    pub pts: Vec<[f64; 2]>,
    pub vals: Vec<f32>,
}

/// Blur sizes used for a polygon of this bounding size (finest first).
pub fn level_sizes(bw: f64, bh: f64) -> Vec<i32> {
    let mut v = vec![1];
    let mut k = 2;
    while k <= 16 && bw.min(bh) / k as f64 >= 12.0 {
        v.push(k);
        k *= 2;
    }
    v
}

/// The image at every blur size of `ks` (k = 1: the image itself).
pub fn blurred(img: &Region, ks: &[i32]) -> Vec<Region> {
    ks.iter().map(|&k| if k == 1 { Region { x0: img.x0, y0: img.y0, w: img.w, h: img.h, data: img.data.clone() } } else { img.box_blur(k) }).collect()
}

/// Template of the polygon `poly` (base coordinates, y down), read in `imgs` (blur levels of
/// `ks`) through `hm` (base → that image, y down). About 30 000 points at the finest level.
pub fn template(poly: &[[f64; 2]], imgs: &[Region], ks: &[i32], hm: &M3) -> Vec<Level> {
    template_at(poly, imgs, ks, hm, 1.0)
}

/// `template` read in an image where the surface is `px` times its base size: the points of a
/// blur level k are spaced k pixels of that image apart (k / px in base coordinates).
pub fn template_at(poly: &[[f64; 2]], imgs: &[Region], ks: &[i32], hm: &M3, px: f64) -> Vec<Level> {
    let (x0, x1) = (poly.iter().map(|p| p[0]).fold(f64::MAX, f64::min), poly.iter().map(|p| p[0]).fold(f64::MIN, f64::max));
    let (y0, y1) = (poly.iter().map(|p| p[1]).fold(f64::MAX, f64::min), poly.iter().map(|p| p[1]).fold(f64::MIN, f64::max));
    let n = poly.len();
    let area = (0..n).map(|i| poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1]).sum::<f64>().abs() / 2.0;
    let s0 = (area / 30000.0).sqrt().max(1.0);
    ks.iter()
        .zip(imgs)
        .map(|(&k, img)| {
            let step = s0.max(k as f64 / px.max(1e-3));
            let mut pts = Vec::new();
            let mut vals = Vec::new();
            let mut y = y0 + step / 2.0;
            while y < y1 {
                let mut x = x0 + step / 2.0;
                while x < x1 {
                    if inside(poly, [x, y]) {
                        let q = warp::apply(hm, [x, y]);
                        pts.push([x, y]);
                        vals.push(img.sample(q[0] as f32, q[1] as f32));
                    }
                    x += step;
                }
                y += step;
            }
            Level { k, pts, vals }
        })
        .collect()
}

fn ncc(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len()) as f64;
    if n < 2.0 {
        return 0.0;
    }
    let (ma, mb) = (a.iter().map(|v| *v as f64).sum::<f64>() / n, b.iter().map(|v| *v as f64).sum::<f64>() / n);
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64 - ma, *y as f64 - mb);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa < 1e-12 || bb < 1e-12 {
        return 0.0;
    }
    ab / (aa * bb).sqrt()
}

fn within(img: &Region, u: f64, v: f64) -> bool {
    u >= img.x0 as f64 + 1.0 && v >= img.y0 as f64 + 1.0 && u <= (img.x0 + img.w) as f64 - 1.0 && v <= (img.y0 + img.h) as f64 - 1.0
}

/// Solves the n × n system a · x = b (Gauss elimination, partial pivoting).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let piv = (c..n).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))?;
        if a[piv][c].abs() < 1e-14 {
            return None;
        }
        a.swap(c, piv);
        b.swap(c, piv);
        for r in 0..n {
            if r != c {
                let f = a[r][c] / a[c][c];
                for cc in c..n {
                    a[r][cc] -= f * a[c][cc];
                }
                b[r] -= f * b[c];
            }
        }
    }
    Some((0..n).map(|r| b[r] / a[r][r]).collect())
}

/// Normalized correlation of a template level with the image seen through `hm`, and the share
/// of the points inside the image.
fn level_ncc(lv: &Level, img: &Region, hm: &M3) -> (f64, f64) {
    let (mut tv, mut iv) = (Vec::with_capacity(lv.pts.len()), Vec::with_capacity(lv.pts.len()));
    for (p, v) in lv.pts.iter().zip(&lv.vals) {
        let q = warp::apply(hm, *p);
        if within(img, q[0], q[1]) {
            tv.push(*v);
            iv.push(img.sample(q[0] as f32, q[1] as f32));
        }
    }
    (ncc(&tv, &iv), tv.len() as f64 / lv.pts.len().max(1) as f64)
}

/// Gauss-Newton on one level (Levenberg-Marquardt damping, Huber weights): normalized
/// homography `hn` (8 parameters), gain and bias when `adjust`.
#[allow(clippy::too_many_arguments)]
fn gn_level(lv: &Level, img: &Region, mut hn: [f64; 9], mut gain: f64, mut bias: f64, centre: [f64; 2], scale: f64, adjust: bool, iters: usize) -> ([f64; 9], f64, f64) {
    let np = if adjust { 10 } else { 8 };
    let xn: Vec<[f64; 2]> = lv.pts.iter().map(|p| [(p[0] - centre[0]) / scale, (p[1] - centre[1]) / scale]).collect();
    // residuals and cost for a parameter set
    let eval = |hn: &[f64; 9], gain: f64, bias: f64, thr: f64| -> (f64, Vec<f64>) {
        let mut cost = 0.0;
        let mut res = Vec::with_capacity(xn.len());
        for (x, tv) in xn.iter().zip(&lv.vals) {
            let w = hn[6] * x[0] + hn[7] * x[1] + 1.0;
            let (un, vn) = ((hn[0] * x[0] + hn[1] * x[1] + hn[2]) / w, (hn[3] * x[0] + hn[4] * x[1] + hn[5]) / w);
            let (u, v) = (centre[0] + scale * un, centre[1] + scale * vn);
            if !within(img, u, v) || w <= 1e-6 {
                res.push(f64::NAN);
                continue;
            }
            let r = *tv as f64 - (gain * img.sample(u as f32, v as f32) as f64 + bias);
            cost += if r.abs() <= thr { 0.5 * r * r } else { thr * (r.abs() - 0.5 * thr) };
            res.push(r);
        }
        (cost, res)
    };
    let mut lambda = 1e-3;
    for _ in 0..iters {
        // robust scale from the current residuals
        let (_, res0) = eval(&hn, gain, bias, f64::MAX);
        let mut absr: Vec<f64> = res0.iter().filter(|r| r.is_finite()).map(|r| r.abs()).collect();
        if absr.len() < 16 {
            break;
        }
        let mid = absr.len() / 2;
        absr.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let thr = (1.5 * 1.4826 * absr[mid]).max(1e-4);
        let (cost0, res) = eval(&hn, gain, bias, thr);
        let mut a = vec![vec![0.0f64; np]; np];
        let mut g = vec![0.0f64; np];
        for (x, r) in xn.iter().zip(&res) {
            if !r.is_finite() {
                continue;
            }
            let wgt = if r.abs() <= thr { 1.0 } else { thr / r.abs() };
            let w = hn[6] * x[0] + hn[7] * x[1] + 1.0;
            let (un, vn) = ((hn[0] * x[0] + hn[1] * x[1] + hn[2]) / w, (hn[3] * x[0] + hn[4] * x[1] + hn[5]) / w);
            let (u, v) = ((centre[0] + scale * un) as f32, (centre[1] + scale * vn) as f32);
            let iv = img.sample(u, v) as f64;
            let ix = 0.5 * (img.sample(u + 1.0, v) - img.sample(u - 1.0, v)) as f64;
            let iy = 0.5 * (img.sample(u, v + 1.0) - img.sample(u, v - 1.0)) as f64;
            let (gx, gy) = (gain * ix * scale / w, gain * iy * scale / w);
            let mut j = [0.0f64; 10];
            j[0] = gx * x[0];
            j[1] = gx * x[1];
            j[2] = gx;
            j[3] = gy * x[0];
            j[4] = gy * x[1];
            j[5] = gy;
            j[6] = -(gx * un + gy * vn) * x[0];
            j[7] = -(gx * un + gy * vn) * x[1];
            if adjust {
                j[8] = iv;
                j[9] = 1.0;
            }
            for p in 0..np {
                g[p] += wgt * j[p] * r;
                for q in p..np {
                    a[p][q] += wgt * j[p] * j[q];
                }
            }
        }
        for p in 0..np {
            for q in 0..p {
                a[p][q] = a[q][p];
            }
        }
        // damped step, retried with more damping while the cost does not go down
        let mut improved = false;
        let mut small = false;
        for _ in 0..6 {
            let mut ad = a.clone();
            for p in 0..np {
                ad[p][p] += lambda * a[p][p].max(1e-9);
            }
            let Some(d) = solve(ad, g.clone()) else { break };
            let mut h2 = hn;
            for p in 0..8 {
                h2[p] += d[p];
            }
            let (g2, b2) = if adjust { (gain + d[8], bias + d[9]) } else { (gain, bias) };
            let (cost1, _) = eval(&h2, g2, b2, thr);
            if cost1 < cost0 {
                hn = h2;
                gain = g2;
                bias = b2;
                lambda = (lambda / 3.0).max(1e-7);
                improved = true;
                // step below 1/1000 pixel: converged
                small = d[..8].iter().all(|v| v.abs() * scale < 1e-3);
                break;
            }
            lambda *= 4.0;
        }
        if !improved || small {
            break;
        }
    }
    (hn, gain, bias)
}

/// Aligns the template with `imgs` (same blur levels), from `h0` (base → image, y down).
/// `centre`, `scale`: normalization of the coordinates (template centre and size). Returns
/// the homography and the error, None when nothing correlates.
pub fn align(levels: &[Level], imgs: &[Region], h0: &M3, centre: [f64; 2], scale: f64, adjust: bool) -> Option<(M3, f32)> {
    let t = [[1.0 / scale, 0.0, -centre[0] / scale], [0.0, 1.0 / scale, -centre[1] / scale], [0.0, 0.0, 1.0]];
    let ti = [[scale, 0.0, centre[0]], [0.0, scale, centre[1]], [0.0, 0.0, 1.0]];
    // normalized homography (template normalized → image normalized)
    let mut hn = flat(&warp::mul(&t, &warp::mul(h0, &ti)));
    let to_pix = |hn: &[f64; 9]| warp::mul(&ti, &warp::mul(&m3(hn), &t));
    // 1. coarse translation search at the coarsest level (step k/2, ±6k), keeping the four
    // best distinct offsets: each one is refined at that level and the best correlation wins
    // (a repetitive texture gives several peaks)
    let last = levels.len() - 1;
    let (lv, img) = (&levels[last], &imgs[last]);
    let k = lv.k as f64;
    let hp = to_pix(&hn);
    let base: Vec<[f64; 2]> = lv.pts.iter().map(|p| warp::apply(&hp, *p)).collect();
    let r = if levels.len() > 1 { 12 } else { 8 };
    let step = (k / 2.0).max(1.0);
    let mut scores: Vec<(f64, f64, f64)> = Vec::new();
    let (mut tv, mut iv) = (Vec::with_capacity(base.len()), Vec::with_capacity(base.len()));
    for oy in -r..=r {
        for ox in -r..=r {
            let (dx, dy) = (ox as f64 * step, oy as f64 * step);
            tv.clear();
            iv.clear();
            for (q, v) in base.iter().zip(&lv.vals) {
                let (u, w) = (q[0] + dx, q[1] + dy);
                if within(img, u, w) {
                    iv.push(img.sample(u as f32, w as f32));
                    tv.push(*v);
                }
            }
            if tv.len() * 2 < base.len() {
                continue;
            }
            // slight preference for the predicted position
            scores.push((ncc(&tv, &iv) - 1e-3 * ((ox * ox + oy * oy) as f64).sqrt(), dx, dy));
        }
    }
    scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut cands: Vec<(f64, f64)> = Vec::new();
    for (s, dx, dy) in &scores {
        if *s <= 0.0 || cands.len() == 4 {
            break;
        }
        if cands.iter().all(|c| (c.0 - dx).abs() > k || (c.1 - dy).abs() > k) {
            cands.push((*dx, *dy));
        }
    }
    // each candidate refined down to the finest level; the best full-resolution correlation wins
    let mut best: Option<(f64, [f64; 9])> = None;
    for (dx, dy) in cands {
        let mut h1 = flat(&warp::mul(&t, &warp::mul(&warp::mul(&[[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], &hp), &ti)));
        let (mut g1, mut b1) = (1.0, 0.0);
        for li in (0..=last).rev() {
            (h1, g1, b1) = gn_level(&levels[li], &imgs[li], h1, g1, b1, centre, scale, adjust, if li == last { 30 } else { 12 });
        }
        let s = level_ncc(&levels[0], &imgs[0], &to_pix(&h1)).0;
        if std::env::var_os("PLANAR_LOG").is_some() {
            eprintln!("candidate ({dx}, {dy}) → correlation {s:.4}");
        }
        if best.as_ref().is_none_or(|b| s > b.0) {
            best = Some((s, h1));
        }
        // clearly right: no need to try the others
        if s > 0.995 {
            break;
        }
    }
    let Some((_, h1)) = best else { return None };
    hn = h1;
    let hm = to_pix(&hn);
    if hm.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    // error: normalized correlation at the finest level
    let (c, share) = level_ncc(&levels[0], &imgs[0], &hm);
    if share < 0.34 {
        return None;
    }
    Some((hm, (1.0 - c).clamp(0.0, 2.0) as f32))
}

/// Homography from four pairs or more, by least squares (last entry 1), in coordinates centred
/// and scaled on each set of points (so that the system is well conditioned).
fn fit_pairs(pairs: &[([f64; 2], [f64; 2])], idx: &[usize]) -> Option<M3> {
    let norm = |pick: fn(&([f64; 2], [f64; 2])) -> [f64; 2]| -> (M3, M3) {
        let n = idx.len() as f64;
        let c = idx.iter().fold([0.0, 0.0], |s, &i| [s[0] + pick(&pairs[i])[0] / n, s[1] + pick(&pairs[i])[1] / n]);
        let d = idx.iter().map(|&i| ((pick(&pairs[i])[0] - c[0]).powi(2) + (pick(&pairs[i])[1] - c[1]).powi(2)).sqrt()).sum::<f64>() / n;
        let s = if d > 1e-9 { std::f64::consts::SQRT_2 / d } else { 1.0 };
        ([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]], [[1.0 / s, 0.0, c[0]], [0.0, 1.0 / s, c[1]], [0.0, 0.0, 1.0]])
    };
    let (ta, _) = norm(|p| p.0);
    let (tb, tbi) = norm(|p| p.1);
    let mut ata = vec![vec![0.0; 8]; 8];
    let mut atb = vec![0.0; 8];
    for &i in idx {
        let (a, b) = (warp::apply(&ta, pairs[i].0), warp::apply(&tb, pairs[i].1));
        let (x, y, u, v) = (a[0], a[1], b[0], b[1]);
        for (row, rhs) in [([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y], u), ([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y], v)] {
            for r in 0..8 {
                atb[r] += row[r] * rhs;
                for c in 0..8 {
                    ata[r][c] += row[r] * row[c];
                }
            }
        }
    }
    let h = solve(ata, atb)?;
    let hn = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]];
    let m = warp::mul(&tbi, &warp::mul(&hn, &ta));
    m.iter().flatten().all(|v| v.is_finite()).then_some(m)
}

/// The homography mapping the most pairs (a → b) within `tol` pixels, robust to wrong pairs:
/// fitted on four pairs at a time (RANSAC, fixed seed, so the same points give the same
/// answer), then on every pair within `tol` of the best, twice. None under six such pairs.
pub fn fit_homography(pairs: &[([f64; 2], [f64; 2])], tol: f64) -> Option<M3> {
    let n = pairs.len();
    if n < 6 {
        return None;
    }
    let inliers = |m: &M3| -> Vec<usize> {
        (0..n)
            .filter(|&i| {
                let p = warp::apply(m, pairs[i].0);
                (p[0] - pairs[i].1[0]).powi(2) + (p[1] - pairs[i].1[1]).powi(2) <= tol * tol
            })
            .collect()
    };
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |k: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % k as u64) as usize
    };
    let mut best: Vec<usize> = Vec::new();
    for _ in 0..300 {
        let mut s = [0usize; 4];
        for j in 0..4 {
            s[j] = loop {
                let c = next(n);
                if !s[..j].contains(&c) {
                    break c;
                }
            };
        }
        if let Some(m) = fit_pairs(pairs, &s) {
            let inl = inliers(&m);
            if inl.len() > best.len() {
                best = inl;
                if best.len() == n {
                    break;
                }
            }
        }
    }
    for _ in 0..2 {
        if best.len() < 6 {
            return None;
        }
        best = inliers(&fit_pairs(pairs, &best)?);
    }
    (best.len() >= 6).then(|| fit_pairs(pairs, &best)).flatten()
}

/// Points for the guide inside polygon `q` (y down): a grid of about 10 × 10 over its box,
/// those inside it.
fn guide_grid(q: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let (x0, x1) = (q.iter().map(|p| p[0]).fold(f64::MAX, f64::min), q.iter().map(|p| p[0]).fold(f64::MIN, f64::max));
    let (y0, y1) = (q.iter().map(|p| p[1]).fold(f64::MAX, f64::min), q.iter().map(|p| p[1]).fold(f64::MIN, f64::max));
    let mut v = Vec::new();
    for j in 0..10 {
        for i in 0..10 {
            let p = [x0 + (x1 - x0) * (i as f64 + 0.5) / 10.0, y0 + (y1 - y0) * (j as f64 + 0.5) / 10.0];
            if inside(q, p) {
                v.push(p);
            }
        }
    }
    v
}

/// Tracking run of a PlanarTracker (one frame per step, the engine moved by the caller).
pub struct PlanarRun {
    pub node: usize,
    pub dir: i32,
    pub frame: i32,
    levels: Vec<Level>,
    ks: Vec<i32>,
    /// Polygon in base coordinates, y down.
    poly: Vec<[f64; 2]>,
    centre: [f64; 2],
    scale: f64,
    /// Last two homographies (base → frame, y down).
    last: M3,
    prev: Option<M3>,
    since_grab: u32,
    hf: f64,
    guide: Option<Box<dyn PointGuide>>,
    /// The guide's points at the start frame (y down), and the homography base → start frame
    /// they were placed through.
    guide_pts: Vec<[f64; 2]>,
    guide_h: M3,
    /// The run started with a guide; why it stopped, when it did; frames without a sample.
    pub guided: bool,
    pub guide_error: Option<String>,
    pub gaps: u32,
    /// Why the run stopped on a fit it did not believe (a jump, a deformation), and where.
    lost: Vec<crate::tracker::LostTrack>,
    /// Homography (base → that frame, y down) of the frame the template was read in, and the
    /// times it was read again because the surface's size changed.
    tmpl_h: M3,
    pub regrabs: u32,
    /// The picture around the polygon at the last frame reached, for a second try.
    last_img: Option<Region>,
    /// Frames a second try kept the run going on.
    pub rescues: u32,
}

/// The template is read again once the surface's size (square root of its area) is this much
/// smaller or larger than in the frame it was read in: a template read on a surface three times
/// larger than it now is holds detail the image no longer has, and the fit drifts.
const REGRAB_SIZE: f64 = 1.25;

/// The largest move of a corner, in one frame, that is never taken for a jump (pixels): a
/// shake of a few pixels, a fast pan, never stop the run.
const JUMP_MIN_PX: f64 = 48.0;
/// Beyond that, a corner may move this much of the surface's size (the square root of its area)
/// away both from where it was and from where its motion led.
const JUMP_OF_SIZE: f64 = 0.35;
/// The area of the outline may change by this factor at most in one frame.
const AREA_RATIO_MAX: f64 = 1.6;

fn area(p: &[[f64; 2]]) -> f64 {
    let n = p.len();
    (0..n).map(|i| p[i][0] * p[(i + 1) % n][1] - p[(i + 1) % n][0] * p[i][1]).sum::<f64>() / 2.0
}

/// A fit `hm` of polygon `poly` (base → frame) that the tracking should not believe although its
/// error is low: a corner far both from the last frame's place and from where the last motion
/// (`prev` → `last`) led, or an outline whose area changed too much or turned over. The error
/// alone does not see it: once the surface is small, the fit can settle on another detail as
/// well as on it.
fn implausible(poly: &[[f64; 2]], last: &M3, prev: Option<&M3>, hm: &M3) -> Option<crate::tracker::Lost> {
    use crate::tracker::Lost;
    let (r, moved, limit) = fit_change(poly, last, prev, hm);
    if r <= 0.0 || !r.is_finite() || r > AREA_RATIO_MAX || r < 1.0 / AREA_RATIO_MAX {
        return Some(Lost::Deformed(r.abs() as f32));
    }
    (moved > limit).then_some(Lost::Jump(moved as f32))
}

/// What `implausible` measures: the ratio of the outline's area (new / last, 1 when the last is
/// flat), the largest corner move (pixels, from the nearer of the last place and the led one),
/// and the move allowed.
pub fn fit_change(poly: &[[f64; 2]], last: &M3, prev: Option<&M3>, hm: &M3) -> (f64, f64, f64) {
    let at = |m: &M3| poly.iter().map(|p| warp::apply(m, *p)).collect::<Vec<_>>();
    let led = prev.and_then(warp::inv).map(|pi| warp::mul(&warp::mul(last, &pi), last)).unwrap_or(*last);
    let (was, now, expected) = (at(last), at(hm), at(&led));
    let (a0, a1) = (area(&was), area(&now));
    let r = if a0.abs() > 1e-9 { a1 / a0 } else { 1.0 };
    let d = |a: &[f64; 2], b: &[f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    let moved = (0..poly.len()).map(|i| d(&now[i], &was[i]).min(d(&now[i], &expected[i]))).fold(0.0, f64::max);
    (r, moved, JUMP_MIN_PX.max(JUMP_OF_SIZE * a0.abs().sqrt()))
}

/// The frames of a tracked surface whose fit `implausible` refuses, from its samples (y up, as
/// stored): each sample checked against the two before it. For checking a run already made.
pub fn implausible_frames(pp: &PlanarParams) -> Vec<(i32, crate::tracker::Lost)> {
    let poly: Vec<[f64; 2]> = pp.region.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
    let hs: Vec<(i32, M3)> = pp.samples.iter().map(|(f, s)| (*f, m3(&s.h))).collect();
    let mut out = Vec::new();
    for i in 1..hs.len() {
        let prev = (i >= 2 && hs[i - 1].0 - hs[i - 2].0 == 1).then(|| &hs[i - 2].1);
        if let Some(why) = implausible(&poly, &hs[i - 1].1, prev, &hs[i].1) {
            out.push((hs[i].0, why));
        }
    }
    out
}

/// Size of polygon `poly` seen through `hm` against its base size (square root of the areas).
fn size_through(poly: &[[f64; 2]], hm: &M3) -> f64 {
    let q: Vec<[f64; 2]> = poly.iter().map(|p| warp::apply(hm, *p)).collect();
    let (a0, a1) = (area(poly).abs(), area(&q).abs());
    if a0 > 1e-9 { (a1 / a0).sqrt() } else { 1.0 }
}

/// The template is due again: the surface's size changed more than `REGRAB_SIZE` since the frame
/// it was read in (`tmpl_h`), and the fit `hm` is sure enough (error at most half the limit).
fn resized(poly: &[[f64; 2]], tmpl_h: &M3, hm: &M3, err: f32, error_max: f32) -> bool {
    let grown = size_through(poly, hm) / size_through(poly, tmpl_h);
    (grown > REGRAB_SIZE || grown < 1.0 / REGRAB_SIZE) && err <= 0.5 * error_max
}

/// A new template for a surface now seen through `hm`, read in this frame's picture `img` with
/// the blur levels of the size it now has. (Read in the key frame's picture blurred to that size
/// instead, it drifts less on a synthetic shot but is lost sooner on a real one: the light and
/// the angle of view change along a shot.)
fn retemplate(poly: &[[f64; 2]], img: &Region, hm: &M3) -> (Vec<Level>, Vec<i32>) {
    let ks = levels_through(poly, hm);
    (template_at(poly, &blurred(img, &ks), &ks, hm, size_through(poly, hm)), ks)
}

/// Blur levels for polygon `poly` seen through `hm` (its size in that image).
fn levels_through(poly: &[[f64; 2]], hm: &M3) -> Vec<i32> {
    let q: Vec<[f64; 2]> = poly.iter().map(|p| warp::apply(hm, *p)).collect();
    let span = |i: usize| q.iter().map(|p| p[i]).fold(f64::MIN, f64::max) - q.iter().map(|p| p[i]).fold(f64::MAX, f64::min);
    level_sizes(span(0), span(1))
}

/// Bounding box (y down) of the polygon seen through `hm`, plus a margin, inside the image.
fn bbox(poly: &[[f64; 2]], hm: &M3, margin: f64, w: u32, h: u32) -> (i32, i32, i32, i32) {
    let q: Vec<[f64; 2]> = poly.iter().map(|p| warp::apply(hm, *p)).collect();
    let x0 = q.iter().map(|p| p[0]).fold(f64::MAX, f64::min) - margin;
    let x1 = q.iter().map(|p| p[0]).fold(f64::MIN, f64::max) + margin;
    let y0 = q.iter().map(|p| p[1]).fold(f64::MAX, f64::min) - margin;
    let y1 = q.iter().map(|p| p[1]).fold(f64::MIN, f64::max) + margin;
    let cl = |v: f64, n: u32| (v.floor() as i64).clamp(0, n as i64) as i32;
    (cl(x0, w), cl(y0, h), cl(x1.ceil(), w), cl(y1.ceil(), h))
}

impl PlanarRun {
    /// Template of PlanarTracker `node` read at its key frame (the engine is moved there and
    /// back to `frame`). A first run sets the base frame here. `guide`: the learned guide to
    /// follow, started here on a grid of points inside the polygon.
    pub fn start(e: &mut Engine, node: usize, frame: i32, dir: i32, guide: Option<Box<dyn PointGuide>>) -> Option<PlanarRun> {
        let input = e.graph.passthrough(node)?;
        let (w, h) = e.graph.size(input, &e.sources);
        let hf = h as f64;
        {
            let Some(NodeKind::PlanarTracker(pp)) = e.graph.get_mut(node).map(|n| &mut n.kind) else { return None };
            if pp.region.len() < 3 {
                return None;
            }
            pp.set = true;
            if pp.samples.is_empty() {
                pp.base = frame;
                pp.samples.insert(frame, PlanarSample { h: IDENT, error: 0.0, key: true });
            } else if !pp.samples.contains_key(&frame) {
                let hm = flat(&pp.h_at(frame));
                pp.samples.insert(frame, PlanarSample { h: hm, error: 0.0, key: false });
            }
        }
        let NodeKind::PlanarTracker(pp) = e.graph.get(node)?.kind.clone() else { return None };
        let kf = pp.key_frame(frame, dir)?;
        let down = |m: &M3| warp::mul(&flip(hf), &warp::mul(m, &flip(hf)));
        let poly: Vec<[f64; 2]> = pp.region.iter().map(|p| [p[0] as f64, hf - p[1] as f64]).collect();
        let (bw, bh) = (
            poly.iter().map(|p| p[0]).fold(f64::MIN, f64::max) - poly.iter().map(|p| p[0]).fold(f64::MAX, f64::min),
            poly.iter().map(|p| p[1]).fold(f64::MIN, f64::max) - poly.iter().map(|p| p[1]).fold(f64::MAX, f64::min),
        );
        let hk = down(&pp.h_at(kf));
        let ks = levels_through(&poly, &hk);
        if e.graph.frame != kf {
            e.set_frame(kf);
        }
        let (x0, y0, x1, y1) = bbox(&poly, &hk, 40.0, w, h);
        let img = e.read_luma(input, x0, y0, x1, y1);
        let levels = template_at(&poly, &blurred(&img, &ks), &ks, &hk, size_through(&poly, &hk));
        if e.graph.frame != frame {
            e.set_frame(frame);
        }
        if levels[0].pts.len() < 16 {
            return None;
        }
        let n = poly.len() as f64;
        let centre = [poly.iter().map(|p| p[0]).sum::<f64>() / n, poly.iter().map(|p| p[1]).sum::<f64>() / n];
        let last = down(&pp.h_at(frame));
        let prev = pp.samples.get(&(frame - dir)).map(|s| down(&m3(&s.h)));
        let mut run = PlanarRun { node, dir, frame, levels, ks, poly, centre, scale: (bw.max(bh) / 2.0).max(1.0), last, prev, since_grab: 0, hf, guide: None, guide_pts: Vec::new(), guide_h: last, guided: false, guide_error: None, gaps: 0, lost: Vec::new(), tmpl_h: hk, regrabs: 0, last_img: None, rescues: 0 };
        if let Some(mut g) = guide {
            let q: Vec<[f64; 2]> = run.poly.iter().map(|p| warp::apply(&last, *p)).collect();
            let pts = guide_grid(&q);
            let as32: Vec<[f32; 2]> = pts.iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
            match g.start(e, input, &as32) {
                Ok(()) => {
                    run.guide = Some(g);
                    run.guide_pts = pts;
                    run.guided = true;
                }
                Err(m) => run.guide_error = Some(m),
            }
        }
        Some(run)
    }

    /// With the guide: the homography base → frame (y down) from the points it sees, None when
    /// too few are visible and consistent (or the guide failed: it is then dropped).
    fn guided_guess(&mut self, e: &mut Engine, input: usize) -> Option<M3> {
        let seen = crate::tracker::guide_step(&mut self.guide, &mut self.guide_error, e, input, self.guide_pts.len())?;
        let pairs: Vec<([f64; 2], [f64; 2])> = seen.iter().zip(&self.guide_pts).filter(|(s, _)| s.1).map(|(s, p)| (*p, [s.0[0] as f64, s.0[1] as f64])).collect();
        let rel = fit_homography(&pairs, (0.03 * self.scale).max(3.0))?;
        Some(warp::mul(&rel, &self.guide_h))
    }

    /// Tracks the next frame (`self.frame + dir`; the engine must already be there). False when
    /// the surface is lost.
    pub fn step(&mut self, e: &mut Engine) -> bool {
        let f = self.frame + self.dir;
        let Some(input) = e.graph.passthrough(self.node) else { return false };
        let Some(NodeKind::PlanarTracker(pp)) = e.graph.get(self.node).map(|n| n.kind.clone()) else { return false };
        let (w, h) = e.graph.size(input, &e.sources);
        let guided = self.guide.is_some();
        let from_guide = if guided { self.guided_guess(e, input) } else { None };
        // prediction: the last frame-to-frame motion again
        let predicted = match (pp.predict, self.prev.and_then(|p| warp::inv(&p))) {
            (true, Some(pi)) => warp::mul(&warp::mul(&self.last, &pi), &self.last),
            _ => self.last,
        };
        let guess = from_guide.unwrap_or(predicted);
        // with a guide a frame that does not align is skipped: the next one starts from what
        // the guide sees
        let skip = |run: &mut PlanarRun| {
            run.gaps += 1;
            run.last = guess;
            run.prev = None;
            run.frame = f;
            true
        };
        let kmax = *self.ks.last().unwrap_or(&1) as f64;
        let (x0, y0, x1, y1) = bbox(&self.poly, &guess, 8.0 * kmax + 2.0 * kmax + 8.0, w, h);
        if x1 - x0 < 8 || y1 - y0 < 8 {
            return guided && skip(self);
        }
        let img = e.read_luma(input, x0, y0, x1, y1);
        let imgs = blurred(&img, &self.ks);
        let mut found = align(&self.levels, &imgs, &guess, self.centre, self.scale, pp.adjust_luminance);
        // what refuses a fit: nothing matched, the error, or a fit not to be believed
        let refused = |found: &Option<(M3, f32)>, run: &PlanarRun| match found {
            None => Some(crate::tracker::Lost::NotFound),
            Some((_, err)) if *err > pp.error_max => Some(crate::tracker::Lost::Error(*err)),
            Some((hm, _)) => implausible(&run.poly, &run.last, run.prev.as_ref(), hm),
        };
        let mut why = refused(&found, self);
        // a second try before giving up: the template read in the last frame reached (one frame
        // of change instead of many), from where the surface was there instead of where its
        // motion led (a jolt of the camera breaks the prediction)
        if why.is_some() {
            if let Some(li) = self.last_img.take() {
                let (lv, ks) = retemplate(&self.poly, &li, &self.last);
                let imgs2 = if ks == self.ks { None } else { Some(blurred(&img, &ks)) };
                let again = align(&lv, imgs2.as_ref().unwrap_or(&imgs), &self.last, self.centre, self.scale, pp.adjust_luminance);
                if refused(&again, self).is_none() {
                    (found, why) = (again, None);
                    (self.levels, self.ks, self.tmpl_h) = (lv, ks, self.last);
                    self.since_grab = 0;
                    self.rescues += 1;
                }
            }
        }
        // a run without a guide stops here: why, for the message
        if let Some(why) = why.filter(|w| !guided || matches!(w, crate::tracker::Lost::Jump(_) | crate::tracker::Lost::Deformed(_))) {
            let name = e.graph.get(self.node).map(|n| n.name.clone()).unwrap_or_default();
            let stop = matches!(why, crate::tracker::Lost::Jump(_) | crate::tracker::Lost::Deformed(_));
            self.lost.push(crate::tracker::LostTrack { name, frame: f, why });
            if stop {
                return false;
            }
        }
        let ok = match found {
            Some((hm, err)) if err <= pp.error_max => {
                self.prev = Some(self.last);
                self.last = hm;
                self.since_grab += 1;
                if resized(&self.poly, &self.tmpl_h, &hm, err, pp.error_max) {
                    (self.levels, self.ks) = retemplate(&self.poly, &img, &hm);
                    self.tmpl_h = hm;
                    self.since_grab = 0;
                    self.regrabs += 1;
                } else if pp.grab_every > 0 && self.since_grab >= pp.grab_every {
                    // read again in this frame, with the blur levels of the size it now has
                    let ks = levels_through(&self.poly, &hm);
                    let again = if ks == self.ks { None } else { Some(blurred(&img, &ks)) };
                    self.levels = template_at(&self.poly, again.as_ref().unwrap_or(&imgs), &ks, &hm, size_through(&self.poly, &hm));
                    self.ks = ks;
                    self.tmpl_h = hm;
                    self.since_grab = 0;
                }
                let up = warp::mul(&flip(self.hf), &warp::mul(&hm, &flip(self.hf)));
                self.last_img = Some(Region { x0: img.x0, y0: img.y0, w: img.w, h: img.h, data: img.data.clone() });
                Some(PlanarSample { h: flat(&up), error: err, key: false })
            }
            _ => None,
        };
        let Some(s) = ok else { return guided && skip(self) };
        if let Some(NodeKind::PlanarTracker(pp)) = e.graph.get_mut(self.node).map(|n| &mut n.kind) {
            if !pp.samples.get(&f).is_some_and(|o| o.key) {
                pp.samples.insert(f, s);
            }
        }
        self.frame = f;
        true
    }
}

impl crate::tracker::StepRun for PlanarRun {
    fn node(&self) -> usize {
        self.node
    }
    fn frame(&self) -> i32 {
        self.frame
    }
    fn dir(&self) -> i32 {
        self.dir
    }
    fn step(&mut self, e: &mut Engine) -> bool {
        PlanarRun::step(self, e)
    }
    fn gaps(&self) -> Vec<(String, u32)> {
        if self.gaps > 0 {
            vec![(String::new(), self.gaps)]
        } else {
            Vec::new()
        }
    }
    fn guide(&self) -> (bool, Option<String>) {
        (self.guided, self.guide_error.clone())
    }
    fn lost(&self) -> Vec<crate::tracker::LostTrack> {
        self.lost.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex(x: f64, y: f64) -> f32 {
        (0.5 + 0.2 * (x * 0.21 + 1.3).sin() * (y * 0.17).cos() + 0.15 * ((x + y) * 0.11).sin() + 0.1 * (x * 0.05 - y * 0.31).cos() + 0.1 * (x * 0.013).sin() * (y * 0.021).cos()) as f32
    }

    /// Image of the texture seen through `hm` (texture point p appears at hm(p)), y down.
    fn shot(hm: &M3, x0: i32, y0: i32, w: i32, h: i32) -> Region {
        let hi = warp::inv(hm).unwrap();
        let mut data = vec![0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = warp::apply(&hi, [(x0 + x) as f64 + 0.5, (y0 + y) as f64 + 0.5]);
                data[(y * w + x) as usize] = tex(p[0], p[1]);
            }
        }
        Region { x0, y0, w, h, data }
    }

    #[test]
    fn homographie_retrouvee() {
        let poly = vec![[300.0, 200.0], [620.0, 220.0], [600.0, 430.0], [320.0, 410.0]];
        let ks = level_sizes(320.0, 230.0);
        let img0 = shot(&m3(&IDENT), 200, 100, 520, 430);
        let levels = template(&poly, &blurred(&img0, &ks), &ks, &m3(&IDENT));
        // true motion: perspective, rotation, 23 px translation
        let truth = [1.03, 0.05, 18.0, -0.04, 0.98, -9.0, 4e-5, -3e-5, 1.0];
        let tm = m3(&truth);
        let img1 = shot(&tm, 150, 60, 650, 520);
        let t0 = std::time::Instant::now();
        let (hm, err) = align(&levels, &blurred(&img1, &ks), &m3(&IDENT), [460.0, 315.0], 160.0, true).unwrap();
        let worst = poly.iter().map(|p| {
            let (a, b) = (warp::apply(&hm, *p), warp::apply(&tm, *p));
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
        });
        let worst = worst.fold(0.0f64, f64::max);
        assert!(worst < 0.05 && err < 0.01, "difference at the corners {worst:.4} px, error {err}, {:?}", t0.elapsed());
    }

    #[test]
    fn homographie_robuste() {
        // a grid seen through a perspective, a third of the points sent elsewhere
        let hm = [[1.1, 0.08, 30.0], [-0.05, 0.95, -12.0], [0.0004, -0.0002, 1.0]];
        let mut pairs = Vec::new();
        for j in 0..8 {
            for i in 0..8 {
                let a = [100.0 + 40.0 * i as f64, 80.0 + 35.0 * j as f64];
                let mut b = warp::apply(&hm, a);
                if (i + j) % 3 == 0 {
                    b = [b[0] + 60.0 + 7.0 * j as f64, b[1] - 45.0];
                }
                pairs.push((a, b));
            }
        }
        let m = fit_homography(&pairs, 3.0).unwrap();
        for (a, _) in &pairs {
            let (p, q) = (warp::apply(&m, *a), warp::apply(&hm, *a));
            assert!((p[0] - q[0]).abs() < 1e-6 && (p[1] - q[1]).abs() < 1e-6, "{p:?} {q:?}");
        }
        // too few consistent points
        assert!(fit_homography(&pairs[..5], 3.0).is_none());
        // the grid of the guide lies inside the polygon
        let tri = [[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]];
        let g = guide_grid(&tri);
        assert!(g.len() > 30 && g.len() < 60 && g.iter().all(|p| p[0] + p[1] < 100.0), "{}", g.len());
    }

    #[test]
    fn export_cornerpin() {
        let mut pp = PlanarParams::default();
        pp.init(1000, 600);
        pp.reference_frame = 1;
        pp.samples.insert(1, PlanarSample { h: IDENT, error: 0.0, key: true });
        pp.samples.insert(5, PlanarSample { h: [1.0, 0.0, 10.0, 0.0, 1.0, -4.0, 0.0, 0.0, 1.0], error: 0.0, key: false });
        let (cp, keys) = pp.bake_cornerpin(false).unwrap();
        assert_eq!(cp.from, pp.surface);
        assert_eq!(keys.len(), 8);
        assert!((keys["/kind/CornerPin/to/2/0"].eval(5.0) - (pp.surface[2][0] + 10.0)).abs() < 1e-4);
        assert!((keys["/kind/CornerPin/to/2/1"].eval(3.0) - (pp.surface[2][1] - 2.0)).abs() < 1e-4);
    }

    /// A region set before the panel first opens (a script, an agent) is kept, its surface taken
    /// from the region's bounds when none was given; an empty one gets the centred rectangle.
    #[test]
    fn init_keeps_a_given_region() {
        let mut pp = PlanarParams { region: vec![[10.0, 20.0], [50.0, 20.0], [40.0, 90.0]], ..Default::default() };
        assert!(!pp.init(1000, 600));
        assert!(pp.set);
        assert_eq!(pp.region, vec![[10.0, 20.0], [50.0, 20.0], [40.0, 90.0]]);
        assert_eq!(pp.surface, [[10.0, 20.0], [50.0, 20.0], [50.0, 90.0], [10.0, 90.0]]);
        let given = [[0.0, 0.0], [60.0, 0.0], [60.0, 100.0], [0.0, 100.0]];
        let mut pp = PlanarParams { region: vec![[10.0, 20.0], [50.0, 20.0], [40.0, 90.0]], surface: given, ..Default::default() };
        pp.init(1000, 600);
        assert_eq!(pp.surface, given);
        let mut pp = PlanarParams::default();
        assert!(pp.init(1000, 600));
        assert_eq!(pp.region.len(), 4);
    }

    /// A surface that recedes to a fifth of its size and tilts away (a drone flying off):
    /// followed to the end, the corners within 2 % of its size of the truth at every frame, with
    /// the template read again as it shrinks; with the first template only the fit is lost on
    /// the way (a jump at half the size).
    #[test]
    fn receding_surface_followed() {
        let poly = vec![[300.0, 200.0], [620.0, 220.0], [600.0, 430.0], [320.0, 410.0]];
        let truth = |f: i32| -> M3 {
            let s = 0.955f64.powi(f);
            let (cx, cy) = (460.0, 315.0);
            // shrinks around a point that drifts, turns a little, tilts away
            let (tx, ty) = (cx + 3.0 * f as f64, cy - 1.5 * f as f64);
            let th = (0.15 * f as f64).to_radians();
            let g = 2e-5 * f as f64;
            [[s * th.cos(), -s * th.sin(), tx - s * (th.cos() * cx - th.sin() * cy)], [s * th.sin(), s * th.cos(), ty - s * (th.sin() * cx + th.cos() * cy)], [g, 0.0, 1.0 - g * cx]]
        };
        // 22 frames: from 300 pixels across to 64 (below about 50 the texture is a blur)
        let frames = 22;
        let pic = |hm: &M3| {
            let q: Vec<[f64; 2]> = poly.iter().map(|p| warp::apply(hm, *p)).collect();
            let (x0, x1) = (q.iter().map(|p| p[0]).fold(f64::MAX, f64::min), q.iter().map(|p| p[0]).fold(f64::MIN, f64::max));
            let (y0, y1) = (q.iter().map(|p| p[1]).fold(f64::MAX, f64::min), q.iter().map(|p| p[1]).fold(f64::MIN, f64::max));
            let m = 0.6 * (x1 - x0).max(y1 - y0) + 40.0;
            shot_aa(hm, (x0 - m) as i32, (y0 - m) as i32, (x1 - x0 + 2.0 * m) as i32, (y1 - y0 + 2.0 * m) as i32)
        };
        let run = |again: bool| -> (i32, f64) {
            let h0 = truth(0);
            let key_img = pic(&h0);
            let mut ks = levels_through(&poly, &h0);
            let mut levels = template_at(&poly, &blurred(&key_img, &ks), &ks, &h0, 1.0);
            let (mut last, mut prev, mut tmpl_h) = (h0, None::<M3>, h0);
            let n = poly.len() as f64;
            let centre = [poly.iter().map(|p| p[0]).sum::<f64>() / n, poly.iter().map(|p| p[1]).sum::<f64>() / n];
            let mut worst = 0.0f64;
            for f in 1..=frames {
                let guess = prev.and_then(|p| warp::inv(&p)).map_or(last, |pi| warp::mul(&warp::mul(&last, &pi), &last));
                let img = pic(&truth(f));
                let Some((hm, err)) = align(&levels, &blurred(&img, &ks), &guess, centre, 160.0, true) else { return (f, worst) };
                if err > 0.35 || implausible(&poly, &last, prev.as_ref(), &hm).is_some() {
                    return (f, worst);
                }
                let size = size_through(&poly, &truth(f)) * 300.0;
                let d = poly.iter().map(|p| {
                    let (a, b) = (warp::apply(&hm, *p), warp::apply(&truth(f), *p));
                    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
                });
                let dd = d.fold(0.0, f64::max) / size;
                worst = worst.max(dd);
                (prev, last) = (Some(last), hm);
                if again && resized(&poly, &tmpl_h, &hm, err, 0.35) {
                    (levels, ks) = retemplate(&poly, &img, &hm);
                    tmpl_h = hm;
                }
            }
            (frames + 1, worst)
        };
        let (end, worst) = run(true);
        let (end0, worst0) = run(false);
        assert!(end > frames && worst < 0.02, "read again: lost at {end}, worst corner {:.2} % of the size", worst * 100.0);
        assert!(end0 <= frames || worst0 > worst, "first template only: lost at {end0}, worst {:.2} %", worst0 * 100.0);
    }

    /// `shot`, each pixel the mean of 4 × 4 samples (a camera integrates its pixel's area: a
    /// surface far away is blurred, not aliased).
    fn shot_aa(hm: &M3, x0: i32, y0: i32, w: i32, h: i32) -> Region {
        let hi = warp::inv(hm).unwrap();
        let mut data = vec![0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let mut v = 0.0;
                for j in 0..4 {
                    for i in 0..4 {
                        let p = warp::apply(&hi, [(x0 + x) as f64 + (i as f64 + 0.5) / 4.0, (y0 + y) as f64 + (j as f64 + 0.5) / 4.0]);
                        v += tex(p[0], p[1]);
                    }
                }
                data[(y * w + x) as usize] = v / 16.0;
            }
        }
        Region { x0, y0, w, h, data }
    }

    /// A shake of a few pixels and a steady fast pan are believed; a corner jumping far from both
    /// where it was and where its motion led, an outline grown threefold or turned over are not.
    #[test]
    fn jumps_and_deformations_refused() {
        use crate::tracker::Lost;
        let poly = vec![[0.0, 0.0], [300.0, 0.0], [300.0, 90.0], [0.0, 90.0]];
        let tr = |x: f64, y: f64| [[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]];
        let (prev, last) = (tr(1000.0, 500.0), tr(1100.0, 505.0));
        // a shake of 13 px around the pan's next place, and the pan itself (100 px a frame)
        assert!(implausible(&poly, &last, Some(&prev), &tr(1213.0, 498.0)).is_none());
        assert!(implausible(&poly, &last, None, &tr(1140.0, 505.0)).is_none());
        // one corner 200 px away: the fit took hold of something else
        let mut one = tr(1200.0, 510.0);
        one[2][0] = 0.6 / 300.0;
        assert!(matches!(implausible(&poly, &last, Some(&prev), &one), Some(Lost::Jump(_)) | Some(Lost::Deformed(_))));
        // the whole surface 200 px off its motion
        assert!(matches!(implausible(&poly, &last, Some(&prev), &tr(1400.0, 505.0)), Some(Lost::Jump(d)) if d > 150.0));
        // three times the area, and turned over
        let big = [[1.75, 0.0, 1100.0], [0.0, 1.75, 505.0], [0.0, 0.0, 1.0]];
        assert!(matches!(implausible(&poly, &last, Some(&prev), &big), Some(Lost::Deformed(r)) if r > 3.0));
        let over = [[-1.0, 0.0, 1400.0], [0.0, 1.0, 505.0], [0.0, 0.0, 1.0]];
        assert!(matches!(implausible(&poly, &last, Some(&prev), &over), Some(Lost::Deformed(_))));
    }
}
