//! Geometry nodes: Transform (standard settings + 4-corner free transform),
//! Reformat, Crop, Crop Factor (studio ratio crop) and Constant.
//!
//! Everything that moves pixels goes through a single kernel, `k_warp`, which reproduces the
//! reference Transform resampling (measured on impulses):
//! - two separable passes: first along source columns (position v taken on the
//!   output line), then along rows (u), the order chosen from the matrix;
//! - sub-pixel position rounded to 1/64 pixel;
//! - when downscaling, the filter is widened by the matrix's diagonal terms (|du/dx|, |dv/dy|);
//! - filters: Impulse, Cubic (B=0, C=0), Keys, Simon, Rifman, Mitchell, Parzen,
//!   Notch, Lanczos4, Lanczos6, Sinc4 (for those last three, the nearest tap takes the remainder).
//!
//! Conventions: settings are in image coordinates (y up, origin at bottom
//! left, as in the studio scripts); the engine works with y down.
//!
//! Concatenation: a warp node (Transform, CornerPin, Reformat, Tracker, PlanarTracker) whose
//! input is another enabled warp node (through Dots and disabled nodes) does not resample that
//! node's result: their matrices are composed and the first input that is not a warp is
//! sampled once. Rules: the filter is the one of the last (downstream) node; the
//! edges of the source image follow the first (upstream) node (black outside or extended);
//! a Reformat's area beyond its image stays black. The intermediate formats do not crop: an
//! image moved out of the frame by one node and back by the next comes back whole (the image is
//! kept beyond the frame until the chain ends). Crop Factor (a framing crop) never concatenates. `GEAR_COMP_NO_CONCAT=1`
//! turns concatenation off (debugging).
//!
//! 2D motion blur (Transform, CornerPin, Tracker, PlanarTracker): the chain is evaluated at
//! `motion_samples` instants spread over the shutter (same settings and conventions as
//! Render3D), each instant resampled from the source and the results averaged, in one pass.
//! A concatenated chain is blurred with the settings of its most downstream node that has
//! motion blur on; every node of the chain moves during the shutter.

use crate::*;

pub const FILTERS: [&str; 11] = ["Impulse", "Cubic", "Keys", "Simon", "Rifman", "Mitchell", "Parzen", "Notch", "Lanczos4", "Lanczos6", "Sinc4"];

pub fn filter_id(name: &str) -> u32 {
    FILTERS.iter().position(|f| f.eq_ignore_ascii_case(name)).unwrap_or(1) as u32
}

/// Standard Transform, plus a free transform (4 corners).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct TransformParams {
    pub translate: [f32; 2],
    /// Degrees, counter-clockwise (usual convention).
    pub rotate: f32,
    pub scale: [f32; 2],
    pub skew: [f32; 2],
    /// Rotation and scale centre (y-up coordinates); None = image centre.
    pub center: Option<[f32; 2]>,
    pub invert: bool,
    pub filter: String,
    pub black_outside: bool,
    /// Free transform: position of the image's 4 corners (bottom-left, bottom-right,
    /// top-right, top-left, y-up coordinates), applied before the settings above.
    pub corners: Option<[[f32; 2]; 4]>,
    /// Motion blur: instants over the shutter, averaged (1: none). Same knobs as Render3D.
    pub motion_samples: u32,
    /// Shutter length in frames (0.5: 180°).
    pub shutter: f32,
    /// "centred", "start", "end" or "custom" (opens at `shutter_offset` frames from the frame).
    pub shutter_mode: String,
    pub shutter_offset: f32,
}

impl Default for TransformParams {
    fn default() -> Self {
        TransformParams {
            translate: [0.0; 2],
            rotate: 0.0,
            scale: [1.0; 2],
            skew: [0.0; 2],
            center: None,
            invert: false,
            filter: "Cubic".into(),
            black_outside: true,
            corners: None,
            motion_samples: 1,
            shutter: 0.5,
            shutter_mode: "centred".into(),
            shutter_offset: -0.25,
        }
    }
}

/// Motion blur settings of a node (Render3D's conventions: `samples` instants, the centre of
/// each slice of the shutter).
#[derive(Clone, Debug, PartialEq)]
pub struct MotionBlur {
    pub samples: u32,
    pub shutter: f32,
    pub mode: String,
    pub offset: f32,
}

impl MotionBlur {
    pub fn new(samples: u32, shutter: f32, mode: &str, offset: f32) -> Self {
        MotionBlur { samples, shutter, mode: mode.to_string(), offset }
    }

    /// More than one instant over a shutter that is open.
    pub fn active(&self) -> bool {
        self.samples > 1 && self.shutter > 0.0
    }

    /// Shutter opening, in frames from the frame.
    pub fn start(&self) -> f32 {
        match self.mode.as_str() {
            "start" => 0.0,
            "end" => -self.shutter,
            "custom" => self.offset,
            _ => -self.shutter / 2.0,
        }
    }

    /// Instants rendered for frame `f`: the frame itself without motion blur.
    pub fn times(&self, f: i32) -> Vec<f64> {
        if !self.active() {
            return vec![f as f64];
        }
        let n = self.samples.min(64);
        (0..n).map(|k| f as f64 + self.start() as f64 + self.shutter as f64 * (k as f64 + 0.5) / n as f64).collect()
    }
}

/// Motion blur settings of a warp node (None: a node without motion blur knobs).
pub fn motion_blur_of(kind: &NodeKind) -> Option<MotionBlur> {
    match kind {
        NodeKind::Transform(p) => Some(MotionBlur::new(p.motion_samples, p.shutter, &p.shutter_mode, p.shutter_offset)),
        NodeKind::CornerPin(p) => Some(MotionBlur::new(p.motion_samples, p.shutter, &p.shutter_mode, p.shutter_offset)),
        NodeKind::Tracker(p) => Some(MotionBlur::new(p.motion_samples, p.shutter, &p.shutter_mode, p.shutter_offset)),
        NodeKind::PlanarTracker(p) => Some(MotionBlur::new(p.motion_samples, p.shutter, &p.shutter_mode, p.shutter_offset)),
        _ => None,
    }
}

/// Standard Reformat.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ReformatParams {
    /// "format" (width × height), "scale" (factor).
    pub mode: String,
    pub width: u32,
    pub height: u32,
    pub scale: [f32; 2],
    /// "none", "width", "height", "fit", "fill", "distort".
    pub resize: String,
    pub center: bool,
    pub flip: bool,
    pub flop: bool,
    pub filter: String,
    pub black_outside: bool,
}

impl Default for ReformatParams {
    fn default() -> Self {
        ReformatParams {
            mode: "format".into(),
            width: 1920,
            height: 1080,
            scale: [0.5, 0.5],
            resize: "width".into(),
            center: true,
            flip: false,
            flop: false,
            filter: "Cubic".into(),
            black_outside: false,
        }
    }
}

/// Standard Crop.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CropParams {
    /// x, y, r, t (y-up coordinates); None = the whole image.
    pub area: Option<[f32; 4]>,
    pub softness: f32,
    /// The format becomes the box (otherwise: same format, black around).
    pub reformat: bool,
}

impl Default for CropParams {
    fn default() -> Self {
        CropParams { area: None, softness: 0.0, reformat: false }
    }
}

/// CornerPin: the image is deformed so that the four "from" points go to the four "to" points
/// (homography). Points: y up, order bottom left, bottom right, top right, top left. `set`:
/// false until the points are filled (then both quads are the image corners).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CornerPinParams {
    pub to: [[f32; 2]; 4],
    pub from: [[f32; 2]; 4],
    pub set: bool,
    pub invert: bool,
    pub filter: String,
    pub black_outside: bool,
    /// Motion blur (see TransformParams).
    pub motion_samples: u32,
    pub shutter: f32,
    pub shutter_mode: String,
    pub shutter_offset: f32,
}

impl Default for CornerPinParams {
    fn default() -> Self {
        CornerPinParams {
            to: [[0.0; 2]; 4],
            from: [[0.0; 2]; 4],
            set: false,
            invert: false,
            filter: "Cubic".into(),
            black_outside: true,
            motion_samples: 1,
            shutter: 0.5,
            shutter_mode: "centred".into(),
            shutter_offset: -0.25,
        }
    }
}

impl CornerPinParams {
    /// Image corners of a w × h image, in the point order.
    pub fn corners(w: u32, h: u32) -> [[f32; 2]; 4] {
        [[0.0, 0.0], [w as f32, 0.0], [w as f32, h as f32], [0.0, h as f32]]
    }

    /// Fills both quads with the image corners: new node, or both quads collapsed to one
    /// point (nothing usable). Returns true when it did.
    pub fn init(&mut self, w: u32, h: u32) -> bool {
        let collapsed = |q: &[[f32; 2]; 4]| q.iter().all(|p| *p == q[0]);
        if !self.set || (collapsed(&self.to) && collapsed(&self.from)) {
            self.to = Self::corners(w, h);
            self.from = Self::corners(w, h);
            self.set = true;
            return true;
        }
        false
    }

    /// Forward matrix (y up): from quad → to quad, inverted if `invert`.
    pub fn matrix(&self, w: u32, h: u32) -> Option<M3> {
        let (to, from) = if self.set { (self.to, self.from) } else { (Self::corners(w, h), Self::corners(w, h)) };
        let q = |a: [[f32; 2]; 4]| a.map(|p| [p[0] as f64, p[1] as f64]);
        let f = mul(&square_to_quad(&q(to)), &inv(&square_to_quad(&q(from)))?);
        if self.invert {
            inv(&f)
        } else {
            Some(f)
        }
    }
}

/// Ratio crop (the studio's Crop_Factor gizmo): position, rotation, ratio, zoom.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CropFactorParams {
    /// "16:9", "9:16", "4:5", "5:4", "1:1", "2.39:1", "3:2", "2:3", "full", "custom".
    pub ratio: String,
    /// Free width / height ratio.
    pub custom: [f32; 2],
    /// Image offset within the frame (pixels, y-up coordinates).
    pub translate: [f32; 2],
    pub rotate: f32,
    /// Frame size (1 = the largest frame of the ratio inside the image; < 1 = tight crop).
    pub scale: f32,
    pub filter: String,
}

impl Default for CropFactorParams {
    fn default() -> Self {
        CropFactorParams { ratio: "16:9".into(), custom: [16.0, 9.0], translate: [0.0; 2], rotate: 0.0, scale: 1.0, filter: "Cubic".into() }
    }
}

pub const CROP_RATIOS: [&str; 13] = ["full", "16:9", "4:3", "9:16", "1:1", "21:9", "2.39:1", "3:4", "4:5", "5:4", "3:2", "2:3", "custom"];

/// Constant: a solid colour at the project format (or at a given format).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ConstantParams {
    pub color: [f32; 4],
    /// 0 = project format.
    pub width: u32,
    pub height: u32,
}

impl Default for ConstantParams {
    fn default() -> Self {
        ConstantParams { color: [0.0, 0.0, 0.0, 1.0], width: 0, height: 0 }
    }
}

pub type M3 = [[f64; 3]; 3];

pub fn mul(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

/// None for a flat matrix, and for one with a NaN or an infinity (its determinant is not a
/// number) or whose inverse is not finite.
pub fn inv(m: &M3) -> Option<M3> {
    let d = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if !d.is_finite() || d.abs() < 1e-18 {
        return None;
    }
    let c = |a: usize, b: usize, cc: usize, dd: usize| m[a][b] * m[cc][dd] - m[a][dd] * m[cc][b];
    let r = [
        [c(1, 1, 2, 2) / d, -c(0, 1, 2, 2) / d, c(0, 1, 1, 2) / d],
        [-c(1, 0, 2, 2) / d, c(0, 0, 2, 2) / d, -c(0, 0, 1, 2) / d],
        [c(1, 0, 2, 1) / d, -c(0, 0, 2, 1) / d, c(0, 0, 1, 1) / d],
    ];
    finite3(&r).then_some(r)
}

/// Every number of the matrix is finite.
pub fn finite3(m: &M3) -> bool {
    m.iter().flatten().all(|v| v.is_finite())
}

fn translate(x: f64, y: f64) -> M3 {
    [[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]]
}

fn scale(x: f64, y: f64) -> M3 {
    [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, 1.0]]
}

fn rotate(deg: f64) -> M3 {
    let (s, c) = deg.to_radians().sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

/// Homography mapping the unit square (0,0),(1,0),(1,1),(0,1) onto quadrilateral `q`.
fn square_to_quad(q: &[[f64; 2]; 4]) -> M3 {
    let [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = *q;
    let (dx1, dx2, dx3) = (x1 - x2, x3 - x2, x0 - x1 + x2 - x3);
    let (dy1, dy2, dy3) = (y1 - y2, y3 - y2, y0 - y1 + y2 - y3);
    if dx3.abs() < 1e-12 && dy3.abs() < 1e-12 {
        return [[x1 - x0, x3 - x0, x0], [y1 - y0, y3 - y0, y0], [0.0, 0.0, 1.0]];
    }
    let den = dx1 * dy2 - dx2 * dy1;
    let g = (dx3 * dy2 - dx2 * dy3) / den;
    let h = (dx1 * dy3 - dx3 * dy1) / den;
    [[x1 - x0 + g * x1, x3 - x0 + h * x3, x0], [y1 - y0 + g * y1, y3 - y0 + h * y3, y0], [g, h, 1.0]]
}

/// Affine part of the Transform (without the 4 corners), y-up coordinates.
pub fn affine_matrix(tp: &TransformParams, w: u32, h: u32) -> M3 {
    let mut t = tp.clone();
    t.corners = None;
    t.invert = false;
    transform_matrix(&t, w, h)
}

/// Effective centre (y-up coordinates).
pub fn center_of(tp: &TransformParams, w: u32, h: u32) -> [f64; 2] {
    tp.center.map(|c| [c[0] as f64, c[1] as f64]).unwrap_or([w as f64 / 2.0, h as f64 / 2.0])
}

/// Forward matrix of the Transform (y-up coordinates), w × h input image.
pub fn transform_matrix(tp: &TransformParams, w: u32, h: u32) -> M3 {
    let (cx, cy) = tp.center.map(|c| (c[0] as f64, c[1] as f64)).unwrap_or((w as f64 / 2.0, h as f64 / 2.0));
    // skew: Kx · Ky ("skew order" XY, measured)
    let kx: M3 = [[1.0, tp.skew[0] as f64, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let ky: M3 = [[1.0, 0.0, 0.0], [tp.skew[1] as f64, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let sk = mul(&kx, &ky);
    let mut f = mul(
        &mul(&mul(&translate(tp.translate[0] as f64, tp.translate[1] as f64), &translate(cx, cy)), &mul(&rotate(tp.rotate as f64), &sk)),
        &mul(&scale(tp.scale[0] as f64, tp.scale[1] as f64), &translate(-cx, -cy)),
    );
    if let Some(c) = tp.corners {
        let q = c.map(|p| [p[0] as f64, p[1] as f64]);
        let pin = mul(&square_to_quad(&q), &scale(1.0 / w.max(1) as f64, 1.0 / h.max(1) as f64));
        f = mul(&f, &pin);
    }
    if tp.invert {
        f = inv(&f).unwrap_or(f);
    }
    f
}

/// Largest side of a format a node makes for itself (Reformat, Crop, Crop Factor, Constant, Kernel):
/// 4096 tiles, 1 048 576 pixels. Measured, not derived: it is the largest square every node still
/// draws right on a graphics card and on the processor's renderer. The Crop sets it, with its
/// table of all its input's tiles: on the processor it reads black from 4097 tiles a side; on a
/// card from 5793, where the table no longer fits the aux buffer (`AUX_BYTES`). Everything after
/// the Crop is black with it. A Transform, a Blur, a Merge, the tile pool and a Write of a small
/// crop are right up to it. (The limit was 2^31 - 1, where the kernels' signed pixel coordinates
/// wrap: no Crop drew a format that large.)
pub const MAX_SIDE: u32 = 4096 * TILE;

/// A format held to the largest side drawn: the one place where it is (`Graph::size` for every
/// node that makes its own format, and `output_size` below for the kernels of the same nodes).
pub fn held((w, h): (u32, u32)) -> (u32, u32) {
    (w.min(MAX_SIDE), h.min(MAX_SIDE))
}

/// Output size of a geometry node (None: same format as the input), as the graph gives it: held.
pub fn output_size(kind: &NodeKind, w: u32, h: u32) -> Option<(u32, u32)> {
    typed_size(kind, w, h).map(held)
}

/// Output size of a geometry node as typed in it, however large (None: same format as the input).
pub fn typed_size(kind: &NodeKind, w: u32, h: u32) -> Option<(u32, u32)> {
    match kind {
        NodeKind::Reformat(rp) => Some(match rp.mode.as_str() {
            "scale" => (((w as f32 * rp.scale[0]).round() as u32).max(1), ((h as f32 * rp.scale[1]).round() as u32).max(1)),
            _ => (rp.width.max(1), rp.height.max(1)),
        }),
        NodeKind::Crop(cp) if cp.reformat => {
            let a = cp.area.unwrap_or([0.0, 0.0, w as f32, h as f32]);
            // held in 64 bits first: an area wider than 2^32 pixels wrapped to a small width
            let side = |lo: f32, hi: f32| ((hi.ceil() - lo.floor()) as i64).clamp(1, u32::MAX as i64) as u32;
            Some((side(a[0], a[2]), side(a[1], a[3])))
        }
        NodeKind::CropFactor(cf) => {
            let (bw, bh) = crop_factor_box(cf, w, h);
            Some(((bw as f64 * cf.scale.max(0.01) as f64).round().max(1.0) as u32, (bh as f64 * cf.scale.max(0.01) as f64).round().max(1.0) as u32))
        }
        _ => None,
    }
}

/// Width / height ratio of a Crop Factor (None = the whole image).
pub fn crop_ratio(cf: &CropFactorParams) -> Option<f64> {
    match cf.ratio.as_str() {
        "full" => None,
        "custom" => Some(cf.custom[0].max(1e-3) as f64 / cf.custom[1].max(1e-3) as f64),
        r => {
            let (a, b) = r.split_once(':')?;
            Some(a.parse::<f64>().ok()? / b.parse::<f64>().ok()?)
        }
    }
}

/// Ratio frame within the image (like the gizmo's Reformat "to box": full width
/// for a ratio wider than the image, otherwise full height).
pub fn crop_factor_box(cf: &CropFactorParams, w: u32, h: u32) -> (u32, u32) {
    match crop_ratio(cf) {
        None => (w, h),
        Some(r) => {
            if r >= w as f64 / h as f64 {
                (w, ((w as f64 / r) as u32).max(1))
            } else {
                (((h as f64 * r) as u32).max(1), h)
            }
        }
    }
}

/// Description of a warp: output ow × oh, output → input matrix (engine, y
/// down, pixel centres at +0.5), filter, edges.
pub struct Warp {
    pub ow: u32,
    pub oh: u32,
    pub m: M3,
    pub filter: u32,
    /// Edges: true = edge pixels extended (Reformat), false = black outside the image.
    pub clamp: bool,
    /// Output area receiving the image (beyond: black), in engine pixels.
    pub area: Option<[f64; 4]>,
}

/// y up (settings) ↔ y down (engine), for an image of height h.
fn flip(h: u32) -> M3 {
    [[1.0, 0.0, 0.0], [0.0, -1.0, h as f64], [0.0, 0.0, 1.0]]
}

/// `out`: the node's output format in the graph (a Transform placed over another image takes
/// that image's format); None: the one the node itself gives.
pub fn warp_of(kind: &NodeKind, iw: u32, ih: u32, out: Option<(u32, u32)>) -> Option<Warp> {
    let (ow, oh) = match (kind, out) {
        (NodeKind::Transform(_), Some(o)) => o,
        _ => output_size(kind, iw, ih).unwrap_or((iw, ih)),
    };
    // forward matrix in y-up coordinates, then inverse and conversion to y down
    let (fwd, filter, clamp, area): (M3, &str, bool, Option<[f64; 4]>) = match kind {
        NodeKind::Transform(tp) => {
            let f = transform_matrix(tp, iw, ih);
            // edges ("black outside") handled in the kernel, during the two passes
            let area = None;
            (f, &tp.filter, !tp.black_outside, area)
        }
        NodeKind::Reformat(rp) => {
            let (fx, fy) = (ow as f64 / iw as f64, oh as f64 / ih as f64);
            let (sx, sy) = match rp.resize.as_str() {
                "width" => (fx, fx),
                "height" => (fy, fy),
                "fit" => (fx.min(fy), fx.min(fy)),
                "fill" => (fx.max(fy), fx.max(fy)),
                "distort" => (fx, fy),
                _ => (1.0, 1.0),
            };
            let (tx, ty) = if !rp.center {
                (0.0, 0.0)
            } else if rp.resize == "none" {
                // integer offset (integer division, truncated towards zero)
                (((ow as i64 - iw as i64) / 2) as f64, ((oh as i64 - ih as i64) / 2) as f64)
            } else {
                ((ow as f64 - iw as f64 * sx) / 2.0, (oh as f64 - ih as f64 * sy) / 2.0)
            };
            let mut f = mul(&translate(tx, ty), &scale(sx, sy));
            if rp.flop {
                f = mul(&[[-1.0, 0.0, ow as f64], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], &f);
            }
            if rp.flip {
                f = mul(&[[1.0, 0.0, 0.0], [0.0, -1.0, oh as f64], [0.0, 0.0, 1.0]], &f);
            }
            // the transformed image (plus one pixel of margin) receives the pixels; beyond, black
            let corners = [[0.0, 0.0], [iw as f64, 0.0], [iw as f64, ih as f64], [0.0, ih as f64]].map(|p| apply(&f, p));
            let (x0, x1) = (corners.iter().map(|p| p[0]).fold(f64::MAX, f64::min), corners.iter().map(|p| p[0]).fold(f64::MIN, f64::max));
            let (y0, y1) = (corners.iter().map(|p| p[1]).fold(f64::MAX, f64::min), corners.iter().map(|p| p[1]).fold(f64::MIN, f64::max));
            let area = [x0.floor() - 1.0, oh as f64 - (y1.ceil() + 1.0), x1.ceil() + 1.0, oh as f64 - (y0.floor() - 1.0)];
            (f, &rp.filter, !rp.black_outside, Some(area))
        }
        NodeKind::CornerPin(cp) => (cp.matrix(iw, ih)?, &cp.filter, !cp.black_outside, None),
        NodeKind::CropFactor(cf) => {
            // Transform (translation, rotation around the centre), centred frame (without
            // resizing, integer offset), then frame zoom (without resizing)
            let tp = TransformParams { translate: cf.translate, rotate: cf.rotate, ..Default::default() };
            let t = transform_matrix(&tp, iw, ih);
            let (bw, bh) = crop_factor_box(cf, iw, ih);
            let c1 = translate(((bw as i64 - iw as i64) / 2) as f64, ((bh as i64 - ih as i64) / 2) as f64);
            let c2 = translate(((ow as i64 - bw as i64) / 2) as f64, ((oh as i64 - bh as i64) / 2) as f64);
            (mul(&c2, &mul(&c1, &t)), &cf.filter, false, None)
        }
        _ => return None,
    };
    let inv_n = inv(&fwd)?;
    // engine: output (y down) → output (y up) → input (y up) → engine input. Transform on a
    // larger format: the image keeps its place at the top left, as Merge places it
    // (same vertical frame as the input), the Transform moves it from there.
    let out_flip = if matches!(kind, NodeKind::Transform(_)) { ih } else { oh };
    let m = mul(&flip(ih), &mul(&inv_n, &flip(out_flip)));
    let area = area;
    Some(Warp { ow, oh, m, filter: filter_id(filter), clamp, area })
}

pub fn apply(m: &M3, p: [f64; 2]) -> [f64; 2] {
    let w = m[2][0] * p[0] + m[2][1] * p[1] + m[2][2];
    [(m[0][0] * p[0] + m[0][1] * p[1] + m[0][2]) / w, (m[1][0] * p[0] + m[1][1] * p[1] + m[1][2]) / w]
}

/// Max taps of a widened filter (kernel radius × width), to bound the tiles read.
fn radius(filter: u32) -> f64 {
    match filter {
        0 => 1.0,
        9 => 3.0,
        _ => 2.0,
    }
}

/// Concatenation state: 0 not read yet, 1 on, 2 off.
static CONCAT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Concatenation of stacked warp nodes is on (off with `GEAR_COMP_NO_CONCAT=1`, for debugging).
pub fn concat_enabled() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match CONCAT.load(Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var_os("GEAR_COMP_NO_CONCAT").is_none_or(|v| v.is_empty() || v == "0");
            CONCAT.store(if on { 1 } else { 2 }, Relaxed);
            on
        }
    }
}

/// Turns concatenation on or off for the whole process (comparisons, debugging). The node
/// fingerprints include the state: rehash the graph after a change.
pub fn set_concat(on: bool) {
    CONCAT.store(if on { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
}

/// Warp nodes that concatenate: their result is a matrix (or homography) applied to their
/// input. Crop Factor is a framing crop: it stays apart.
pub fn concatenable(kind: &NodeKind) -> bool {
    matches!(kind, NodeKind::Transform(_) | NodeKind::CornerPin(_) | NodeKind::Reformat(_) | NodeKind::Tracker(_) | NodeKind::PlanarTracker(_))
}

/// Black outside with the sharp edge of the kernel (Transform, CornerPin).
fn black_cut(kind: &NodeKind) -> bool {
    matches!(kind, NodeKind::Transform(tp) if tp.black_outside) || matches!(kind, NodeKind::CornerPin(cp) if cp.black_outside)
}

impl Graph {
    /// The warp nodes computed together with warp node `n`: `n` first, then each enabled
    /// warp node upstream that it absorbs (through Dots and disabled nodes), and the input
    /// that is sampled (the first one that is not a concatenable warp).
    pub fn warp_chain(&self, n: usize) -> (Vec<usize>, Option<usize>) {
        self.warp_chain_with(n, concat_enabled())
    }

    pub(crate) fn warp_chain_with(&self, n: usize, concat: bool) -> (Vec<usize>, Option<usize>) {
        let mut chain = vec![n];
        let mut inp = self.passthrough(n);
        let mut steps = 0;
        while let Some(i) = inp {
            steps += 1;
            let Some(node) = self.get(i) else { break };
            if steps > 10_000 || chain.contains(&i) {
                break;
            }
            // Dots and disabled nodes give their input as it is (all layers, same frame)
            let routes = matches!(node.kind, NodeKind::Dot | NodeKind::Measure(_)) || (node.disabled && !matches!(node.kind, NodeKind::Read { .. }));
            if routes {
                match self.passthrough(i) {
                    Some(j) => {
                        inp = Some(j);
                        continue;
                    }
                    None => break,
                }
            }
            if !concat || !concatenable(&node.kind) || self.passthrough(i).is_none() || chain.len() >= 64 {
                break;
            }
            chain.push(i);
            inp = self.passthrough(i);
        }
        (chain, inp)
    }

    /// Motion blur applied to the chain of warp node `n`: the settings of its most downstream
    /// node with motion blur on.
    pub fn warp_motion_blur(&self, chain: &[usize]) -> Option<MotionBlur> {
        chain.iter().filter_map(|&id| self.get(id)).find_map(|n| motion_blur_of(&n.kind).filter(|b| b.active()))
    }
}

/// The node moves between frames: key curves, or tracking data.
fn warp_node_animated(n: &Node) -> bool {
    n.anim.values().any(|c| c.keys.len() >= 2)
        || match &n.kind {
            NodeKind::Tracker(tp) => tp.animated(),
            NodeKind::PlanarTracker(pp) => pp.animated(),
            _ => false,
        }
}

/// What a warp node's tiles depend on besides its settings and its inputs' fingerprints:
/// with motion blur on a moving chain, the frame and the key curves of the chain (the
/// instants between frames); concatenation turned off.
pub(crate) fn feed_hash(g: &Graph, id: usize, h: &mut blake3::Hasher) {
    let Some(node) = g.get(id) else { return };
    if !concatenable(&node.kind) {
        return;
    }
    if !concat_enabled() {
        h.update(b"no concatenation");
    }
    let (chain, _) = g.warp_chain(id);
    if g.warp_motion_blur(&chain).is_none() {
        return;
    }
    let nodes: Vec<&Node> = chain.iter().filter_map(|&c| g.get(c)).collect();
    if nodes.iter().any(|n| warp_node_animated(n)) {
        h.update(&g.frame.to_le_bytes());
        for n in nodes {
            crate::hash_ser::feed(h, &n.anim);
        }
    }
}

/// Settings of `node` at instant `t`: its key curves evaluated there (`frame`, the current
/// frame: the settings as they are).
pub fn kind_at(node: &Node, t: f64, frame: i32) -> NodeKind {
    if t == frame as f64 || node.anim.values().all(|c| c.keys.len() < 2) {
        return node.kind.clone();
    }
    let mut v = anim::node_value(node);
    for (path, c) in &node.anim {
        if !c.keys.is_empty() {
            anim::set_path(&mut v, path, c.eval(t as f32));
        }
    }
    v.get("kind").and_then(|k| serde_json::from_value(k.clone()).ok()).unwrap_or_else(|| node.kind.clone())
}

/// Tracker match-move / stabilisation at instant `t`: between two frames, the transforms of
/// both frames mixed linearly (rotation the short way round).
pub fn tracker_at(tp: &TrackerParams, t: f64) -> TransformParams {
    let f0 = t.floor();
    let a = tp.transform_at(f0 as i32);
    let s = (t - f0) as f32;
    if s == 0.0 {
        return a;
    }
    let b = tp.transform_at(f0 as i32 + 1);
    let l = |x: f32, y: f32| x + (y - x) * s;
    let dr = b.rotate - a.rotate;
    let dr = dr - 360.0 * (dr / 360.0).round();
    let center = match (a.center, b.center) {
        (Some(p), Some(q)) => Some([l(p[0], q[0]), l(p[1], q[1])]),
        (p, q) => p.or(q),
    };
    TransformParams {
        translate: [l(a.translate[0], b.translate[0]), l(a.translate[1], b.translate[1])],
        rotate: a.rotate + dr * s,
        scale: [l(a.scale[0], b.scale[0]), l(a.scale[1], b.scale[1])],
        center,
        ..a
    }
}

/// PlanarTracker at instant `t`: the "to" corners of both frames mixed linearly.
pub fn planar_at(pp: &PlanarParams, t: f64) -> CornerPinParams {
    let f0 = t.floor();
    let a = pp.cornerpin_at(f0 as i32);
    let s = (t - f0) as f32;
    if s == 0.0 {
        return a;
    }
    let b = pp.cornerpin_at(f0 as i32 + 1);
    let mut to = a.to;
    for (p, q) in to.iter_mut().zip(b.to) {
        *p = [p[0] + (q[0] - p[0]) * s, p[1] + (q[1] - p[1]) * s];
    }
    CornerPinParams { to, ..a }
}

/// The warp a node applies at instant `t`, as a Transform, CornerPin or Reformat.
pub fn stage_kind(node: &Node, t: f64, frame: i32) -> NodeKind {
    match kind_at(node, t, frame) {
        NodeKind::Tracker(tp) => NodeKind::Transform(Box::new(tracker_at(&tp, t))),
        NodeKind::PlanarTracker(pp) => NodeKind::CornerPin(Box::new(planar_at(&pp, t))),
        k => k,
    }
}

/// One instant of a warp seen from its output: the output → source matrix (engine
/// coordinates, full resolution), and the areas of the concatenated upstream nodes (output →
/// that node's output, and its area there: black beyond).
#[derive(Clone, Debug, PartialEq)]
pub struct WarpSample {
    pub m: M3,
    pub clips: Vec<(M3, [f64; 4])>,
}

/// A warp to compute: source size, output size, filter, edges, and its instants (averaged).
#[derive(Clone, Debug)]
pub struct WarpPlan {
    pub iw: u32,
    pub ih: u32,
    pub ow: u32,
    pub oh: u32,
    pub filter: u32,
    /// Extended edges of the source (otherwise black).
    pub clamp: bool,
    /// Black outside with the sharp edge (see k_warp).
    pub cut: bool,
    /// Output area receiving the image (beyond: black), engine pixels.
    pub area: Option<[f64; 4]>,
    pub samples: Vec<WarpSample>,
}

impl WarpPlan {
    /// One node at one instant (`kind`: Transform, CornerPin, Reformat or Crop Factor).
    pub fn single(kind: &NodeKind, iw: u32, ih: u32, out: Option<(u32, u32)>) -> Option<WarpPlan> {
        let wp = warp_of(kind, iw, ih, out)?;
        Some(WarpPlan { iw, ih, ow: wp.ow, oh: wp.oh, filter: wp.filter, clamp: wp.clamp, cut: black_cut(kind), area: wp.area, samples: vec![WarpSample { m: wp.m, clips: Vec::new() }] })
    }

    /// Warp node `chain[0]` with the warp nodes it concatenates (`chain`, from
    /// Graph::warp_chain) over the image of node `src`, at the instants of its motion blur.
    /// None: no usable matrix at the frame (flat quad…), the node gives black as before.
    pub fn chain(g: &Graph, sources: &[Arc<Source>], chain: &[usize], src: usize) -> Option<WarpPlan> {
        let frame = g.frame;
        let nodes: Vec<&Node> = chain.iter().map(|&id| g.get(id)).collect::<Option<_>>()?;
        if nodes.is_empty() {
            return None;
        }
        let src_size = g.size(src, sources);
        let sizes: Vec<(u32, u32)> = chain.iter().map(|&id| g.size(id, sources)).collect();
        let in_size = |i: usize| if i + 1 < chain.len() { sizes[i + 1] } else { src_size };
        // the warps of the chain at instant t (downstream first)
        let warps_at = |t: f64| -> Option<Vec<(Warp, NodeKind)>> {
            (0..nodes.len())
                .map(|i| {
                    let k = stage_kind(nodes[i], t, frame);
                    let (iw, ih) = in_size(i);
                    warp_of(&k, iw, ih, Some(sizes[i])).map(|w| (w, k))
                })
                .collect()
        };
        let now = warps_at(frame as f64)?;
        let sample = |ws: &[(Warp, NodeKind)]| -> WarpSample {
            // output → each node's output, from downstream up: the composed matrix
            let mut acc: Option<M3> = None;
            let mut clips = Vec::new();
            for (w, _) in ws {
                if let (Some(c), Some(a)) = (acc, w.area) {
                    clips.push((c, a));
                }
                acc = Some(match acc {
                    None => w.m,
                    Some(c) => mul(&w.m, &c),
                });
            }
            WarpSample { m: acc.unwrap_or(IDENT3), clips }
        };
        let times = g.warp_motion_blur(chain).map_or(vec![frame as f64], |b| b.times(frame));
        let mut samples: Vec<WarpSample> = if times.len() > 1 {
            // an instant without a usable matrix is left out
            times.iter().filter_map(|t| warps_at(*t)).map(|ws| sample(&ws)).collect()
        } else {
            vec![sample(&now)]
        };
        // a chain that does not move during the shutter: one instant (exactly the unblurred image)
        if samples.iter().all(|s| *s == samples[0]) {
            samples.truncate(1);
        }
        if samples.is_empty() {
            return None;
        }
        let (head, _) = &now[0];
        let (last, last_kind) = &now[now.len() - 1];
        Some(WarpPlan {
            iw: src_size.0,
            ih: src_size.1,
            ow: head.ow,
            oh: head.oh,
            filter: head.filter,
            clamp: last.clamp,
            cut: black_cut(last_kind),
            area: head.area,
            samples,
        })
    }
}

const IDENT3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

impl Engine {
    /// Tiles `tiles` (level `level`) of a warp given by its settings `kind` over node `inp`
    /// (alone: no concatenation, no motion blur).
    pub(crate) fn warp_eval(&mut self, kind: &NodeKind, inp: usize, out_size: (u32, u32), level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let (iw, ih) = self.graph.size(inp, &self.sources);
        let Some(plan) = WarpPlan::single(kind, iw, ih, Some(out_size)) else { return vec![NO_TILE; tiles.len()] };
        self.warp_plan_eval(&plan, inp, level, tiles, key_of)
    }

    /// Tiles of warp node `n` (Transform, CornerPin, Reformat, Tracker, PlanarTracker): with
    /// the warp nodes it concatenates and its motion blur.
    pub(crate) fn warp_node_eval(&mut self, n: usize, level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let (chain, src) = self.graph.warp_chain(n);
        let Some(src) = src else { return vec![NO_TILE; tiles.len()] };
        let Some(plan) = WarpPlan::chain(&self.graph, &self.sources, &chain, src) else { return vec![NO_TILE; tiles.len()] };
        self.warp_plan_eval(&plan, src, level, tiles, key_of)
    }

    /// Tiles of a warp plan over node `inp`: one pass of `k_warp`, every instant resampled from
    /// the source and averaged.
    fn warp_plan_eval(&mut self, wp: &WarpPlan, inp: usize, level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let mut out = vec![NO_TILE; tiles.len()];
        let (iw, ih) = (wp.iw, wp.ih);
        let (lw, lh) = level_size(wp.ow, wp.oh, level);
        let (liw, lih) = level_size(iw, ih, level);
        // matrices at the level: coordinates divided by 2^level
        let k = (1u32 << level) as f64;
        let at_level = |m: &M3| mul(&scale(1.0 / k, 1.0 / k), &mul(m, &scale(k, k)));
        let ms: Vec<M3> = wp.samples.iter().map(|s| at_level(&s.m)).collect();
        // input tiles read: corners of each output tile, plus the filter support, every instant
        let (igx, igy) = tile_grid(liw, lih);
        let mut need: std::collections::BTreeSet<(u32, u32)> = std::collections::BTreeSet::new();
        for m in &ms {
            let jac = |x: f64, y: f64| -> [f64; 4] {
                let w = m[2][0] * x + m[2][1] * y + m[2][2];
                let p = apply(m, [x, y]);
                [(m[0][0] - p[0] * m[2][0]) / w, (m[0][1] - p[0] * m[2][1]) / w, (m[1][0] - p[1] * m[2][0]) / w, (m[1][1] - p[1] * m[2][1]) / w]
            };
            for t in tiles {
                let (x0, y0) = ((t.tx * TILE) as f64, (t.ty * TILE) as f64);
                let (x1, y1) = (x0 + TILE as f64, y0 + TILE as f64);
                let pts: Vec<[f64; 2]> = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [(x0 + x1) / 2.0, (y0 + y1) / 2.0]].iter().map(|p| apply(m, *p)).collect();
                let mut marg = 0.0f64;
                for p in [[x0, y0], [x1, y1], [x0, y1], [x1, y0]] {
                    let j = jac(p[0], p[1]);
                    let sx = j[0].abs().max(j[1].abs()).clamp(1.0, 64.0);
                    let sy = j[2].abs().max(j[3].abs()).clamp(1.0, 64.0);
                    let ratio = (j[2] / j[0]).abs().min((j[3] / j[1]).abs()).min(64.0);
                    marg = marg.max(radius(wp.filter) * (sx * (1.0 + ratio) + sy) + 2.0);
                }
                if pts.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
                    continue;
                }
                let ax0 = pts.iter().map(|p| p[0]).fold(f64::MAX, f64::min) - marg;
                let ax1 = pts.iter().map(|p| p[0]).fold(f64::MIN, f64::max) + marg;
                let ay0 = pts.iter().map(|p| p[1]).fold(f64::MAX, f64::min) - marg;
                let ay1 = pts.iter().map(|p| p[1]).fold(f64::MIN, f64::max) + marg;
                // extended edges: the edge tiles also serve beyond the image
                let cl = |v: f64, n: u32| -> i64 { (v.floor() as i64).clamp(-1, n as i64) };
                let (tx0, tx1) = (cl(ax0, liw) / TILE as i64, cl(ax1, liw) / TILE as i64);
                let (ty0, ty1) = (cl(ay0, lih) / TILE as i64, cl(ay1, lih) / TILE as i64);
                for ty in ty0.max(0)..=ty1.min(igy as i64 - 1) {
                    for tx in tx0.max(0)..=tx1.min(igx as i64 - 1) {
                        need.insert((tx as u32, ty as u32));
                    }
                }
            }
        }
        let need: Vec<TileCoord> = need.into_iter().map(|(tx, ty)| TileCoord { tx, ty }).collect();
        let ins = self.eval(inp, RGBA, level, &need);
        let map: HashMap<TileCoord, TileRef> = need.iter().copied().zip(ins).collect();
        // random-access table over the area read
        let (mut ox, mut oy, mut ex, mut ey) = (u32::MAX, u32::MAX, 0, 0);
        for t in &need {
            ox = ox.min(t.tx);
            oy = oy.min(t.ty);
            ex = ex.max(t.tx + 1);
            ey = ey.max(t.ty + 1);
        }
        let mut table: Vec<u32> = if need.is_empty() { vec![0, 0, 0, 0] } else { vec![ox, oy, ex - ox, ey - oy] };
        if !need.is_empty() {
            for ty in oy..ey {
                for tx in ox..ex {
                    table.push(map.get(&TileCoord { tx, ty }).map_or(NONE, |r| r[0]));
                }
            }
        }
        let f = |v: f64| (v as f32).to_bits();
        let area = wp.area.map(|a| a.map(|v| v / k)).unwrap_or([-1e9, -1e9, 1e9, 1e9]);
        // black outside (Transform, CornerPin): extended edges, hard cut outside the image + 1 pixel
        let mut blk: Vec<u32> = vec![wp.cut as u32, wp.filter, wp.clamp as u32, liw, lih];
        blk.extend(area.iter().map(|v| f(*v)));
        blk.extend(ms[0].iter().flatten().map(|v| f(*v)));
        blk.extend(table);
        // after the table: the instants (count, clip count, matrices, then for each instant
        // its clips: matrix output → upstream node output, and that node's area)
        let nc = wp.samples[0].clips.len();
        blk.extend([ms.len() as u32, nc as u32]);
        for m in &ms {
            blk.extend(m.iter().flatten().map(|v| f(*v)));
        }
        for s in &wp.samples {
            for i in 0..nc {
                let (c, a) = s.clips.get(i).copied().unwrap_or((IDENT3, [-1e9, -1e9, 1e9, 1e9]));
                blk.extend(at_level(&c).iter().flatten().map(|v| f(*v)));
                blk.extend(a.iter().map(|v| f(*v / k)));
            }
        }
        // a matrix that is not finite (settings past f64, a product that overflowed): no plan, as
        // for a flat one, rather than NaN coordinates on the card
        if !ms.iter().all(finite3) || !wp.samples.iter().flat_map(|s| &s.clips).all(|(c, _)| finite3(&at_level(c))) {
            return out;
        }
        let Some(off) = self.push_aux(&blk) else { return out };
        let mut jobs = Vec::with_capacity(tiles.len());
        for (i, t) in tiles.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
            j.pad2 = off;
            jobs.push(j);
            out[i] = r;
        }
        self.dispatch(Kernel::Warp, &jobs);
        out
    }

    /// Crop: same format (black outside the box) or box format (reformat).
    pub(crate) fn crop_eval(&mut self, cp: &CropParams, inp: usize, level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let mut out = vec![NO_TILE; tiles.len()];
        let (iw, ih) = self.graph.size(inp, &self.sources);
        let (ow, oh) = output_size(&NodeKind::Crop(Box::new(cp.clone())), iw, ih).unwrap_or((iw, ih));
        let a = cp.area.unwrap_or([0.0, 0.0, iw as f32, ih as f32]);
        // box in the input's engine coordinates (y down)
        let bx = [a[0], ih as f32 - a[3], a[2], ih as f32 - a[1]];
        // integer offset output → input (reformat: origin at the rounded box corner)
        let (dx, dy) = if cp.reformat { (a[0].floor() as i64, (ih as f32 - a[3].ceil()) as i64) } else { (0, 0) };
        let k = (1u32 << level) as i64;
        let (lw, lh) = level_size(ow, oh, level);
        let (liw, lih) = level_size(iw, ih, level);
        let (igx, igy) = tile_grid(liw, lih);
        // input tiles: integer offset at the level (rounded), four neighbours at most
        let (ldx, ldy) = (dx.div_euclid(k), dy.div_euclid(k));
        let mut need = Vec::new();
        for t in tiles {
            for (ex, ey) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let x = (t.tx * TILE) as i64 + ldx + ex * (TILE as i64 - 1);
                let y = (t.ty * TILE) as i64 + ldy + ey * (TILE as i64 - 1);
                if x >= 0 && y >= 0 && (x / TILE as i64) < igx as i64 && (y / TILE as i64) < igy as i64 {
                    need.push(TileCoord { tx: (x / TILE as i64) as u32, ty: (y / TILE as i64) as u32 });
                }
            }
        }
        need.sort();
        need.dedup();
        let ins = self.eval(inp, RGBA, level, &need);
        let map: HashMap<TileCoord, TileRef> = need.iter().copied().zip(ins).collect();
        let table = self.map_table(&map, igx, igy);
        let mut jobs = Vec::new();
        for (i, t) in tiles.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut p = [0.0f32; 16];
            p[0] = ldx as f32;
            p[1] = ldy as f32;
            p[2..6].copy_from_slice(&bx.map(|v| v / k as f32));
            p[6] = cp.softness / k as f32;
            p[7] = liw as f32;
            p[8] = lih as f32;
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.pad2 = table;
            jobs.push(j);
            out[i] = r;
        }
        self.dispatch(Kernel::Crop, &jobs);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::{Curve, Interp};

    const W: u32 = 640;
    const H: u32 = 360;

    fn graph() -> (Graph, Vec<Arc<Source>>, usize) {
        let mut g = Graph::default();
        let rd = g.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        (g, vec![Arc::new(Source::synthetic(W, H))], rd)
    }

    fn tr(tp: TransformParams) -> NodeKind {
        NodeKind::Transform(Box::new(tp))
    }

    fn close(a: &M3, b: &M3, tol: f64) -> bool {
        a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| (x - y).abs() <= tol)
    }

    fn linear(keys: &[(f32, f32)]) -> Curve {
        let mut c = Curve::default();
        for (f, v) in keys {
            c.set_key(*f, *v);
        }
        for k in &mut c.keys {
            k.interp = Interp::Linear;
        }
        c
    }

    #[test]
    fn shutter_like_render3d() {
        for mode in ["centred", "start", "end", "custom"] {
            let rp = crate::geo3d::Render3DParams { motion_samples: 5, shutter: 0.75, shutter_mode: mode.into(), shutter_offset: -0.4, ..Default::default() };
            let mb = MotionBlur::new(5, 0.75, mode, -0.4);
            assert_eq!(mb.start(), rp.shutter_start());
            let t = mb.times(10);
            assert_eq!(t.len(), 5);
            assert!((t[0] - (10.0 + rp.shutter_start() as f64 + 0.075)).abs() < 1e-9);
        }
        // one instant, or a closed shutter: the frame itself
        assert_eq!(MotionBlur::new(1, 0.5, "start", 0.0).times(7), vec![7.0]);
        assert_eq!(MotionBlur::new(8, 0.0, "centred", 0.0).times(7), vec![7.0]);
    }

    #[test]
    fn chain_through_dots_and_disabled_nodes() {
        let (mut g, _, rd) = graph();
        let t1 = g.add("T1", tr(TransformParams { rotate: 10.0, ..Default::default() }), vec![Some(rd)], [0.0, 0.0]);
        let dot = g.add("Dot", NodeKind::Dot, vec![Some(t1)], [0.0, 0.0]);
        let off = g.add("Off", tr(TransformParams { scale: [3.0; 2], ..Default::default() }), vec![Some(dot)], [0.0, 0.0]);
        g.get_mut(off).unwrap().disabled = true;
        let cp = g.add("CP", NodeKind::CornerPin(Box::default()), vec![Some(off)], [0.0, 0.0]);
        let t3 = g.add("T3", tr(TransformParams::default()), vec![Some(cp)], [0.0, 0.0]);
        assert_eq!(g.warp_chain_with(t3, true), (vec![t3, cp, t1], Some(rd)));
        assert_eq!(g.warp_chain_with(t3, false), (vec![t3], Some(cp)));
        // a node that is not a warp, or a Crop Factor, stops the chain
        let gr = g.add("Grade", NodeKind::Grade, vec![Some(t1)], [0.0, 0.0]);
        let t4 = g.add("T4", tr(TransformParams::default()), vec![Some(gr)], [0.0, 0.0]);
        assert_eq!(g.warp_chain_with(t4, true), (vec![t4], Some(gr)));
        let cf = g.add("CF", NodeKind::CropFactor(Box::default()), vec![Some(t1)], [0.0, 0.0]);
        let t5 = g.add("T5", tr(TransformParams::default()), vec![Some(cf)], [0.0, 0.0]);
        assert_eq!(g.warp_chain_with(t5, true), (vec![t5], Some(cf)));
    }

    #[test]
    fn composed_matrix() {
        let (mut g, s, rd) = graph();
        let a = TransformParams { rotate: 12.0, scale: [0.7; 2], translate: [5.5, -3.0], ..Default::default() };
        let b = TransformParams { rotate: -4.0, skew: [0.1, 0.0], translate: [-20.0, 7.25], filter: "Lanczos4".into(), black_outside: false, ..Default::default() };
        let t1 = g.add("T1", tr(a.clone()), vec![Some(rd)], [0.0, 0.0]);
        let t2 = g.add("T2", tr(b.clone()), vec![Some(t1)], [0.0, 0.0]);
        let (chain, src) = g.warp_chain_with(t2, true);
        let p = WarpPlan::chain(&g, &s, &chain, src.unwrap()).unwrap();
        assert_eq!(p.samples.len(), 1);
        assert!(p.samples[0].clips.is_empty());
        // output → source = (output → T1's output) then (T1's output → source)
        let m1 = warp_of(&tr(a), W, H, Some((W, H))).unwrap().m;
        let m2 = warp_of(&tr(b), W, H, Some((W, H))).unwrap().m;
        assert!(close(&p.samples[0].m, &mul(&m1, &m2), 1e-9));
        // the filter of the last node, the edges of the first
        assert_eq!(p.filter, filter_id("Lanczos4"));
        assert!(p.cut && !p.clamp);
        // scale 0.5 then scale 2: the identity
        let h1 = g.add("H1", tr(TransformParams { scale: [0.5; 2], ..Default::default() }), vec![Some(rd)], [0.0, 0.0]);
        let h2 = g.add("H2", tr(TransformParams { scale: [2.0; 2], ..Default::default() }), vec![Some(h1)], [0.0, 0.0]);
        let (chain, src) = g.warp_chain_with(h2, true);
        let p = WarpPlan::chain(&g, &s, &chain, src.unwrap()).unwrap();
        assert!(close(&p.samples[0].m, &IDENT3, 1e-12));
        // a Reformat upstream: its area beyond the image stays black (a clip)
        let rf = g.add("Rf", NodeKind::Reformat(Box::new(ReformatParams { width: 800, height: 800, resize: "fit".into(), ..Default::default() })), vec![Some(rd)], [0.0, 0.0]);
        let t = g.add("T", tr(TransformParams { rotate: 30.0, ..Default::default() }), vec![Some(rf)], [0.0, 0.0]);
        let (chain, src) = g.warp_chain_with(t, true);
        let p = WarpPlan::chain(&g, &s, &chain, src.unwrap()).unwrap();
        assert_eq!(p.samples[0].clips.len(), 1);
        assert!(p.clamp, "edges of the Reformat (extended)");
        assert_eq!((p.ow, p.oh, p.iw, p.ih), (800, 800, W, H));
    }

    #[test]
    fn motion_blur_instants() {
        let (mut g, s, rd) = graph();
        let tp = TransformParams { motion_samples: 4, shutter: 1.0, ..Default::default() };
        let t = g.add("T", tr(tp), vec![Some(rd)], [0.0, 0.0]);
        // not animated: one instant
        g.frame = 5;
        let (chain, src) = g.warp_chain_with(t, true);
        assert_eq!(WarpPlan::chain(&g, &s, &chain, src.unwrap()).unwrap().samples.len(), 1);
        // translate x: 10 pixels per frame
        g.get_mut(t).unwrap().anim.insert("/kind/Transform/translate/0".into(), linear(&[(0.0, 0.0), (10.0, 100.0)]));
        g.apply_anim(5.0);
        let p = WarpPlan::chain(&g, &s, &chain, src.unwrap()).unwrap();
        assert_eq!(p.samples.len(), 4);
        // output → source: x − translate; instants 4.625 … 5.375
        for (k, sm) in p.samples.iter().enumerate() {
            let tx = 10.0 * (4.5 + (k as f64 + 0.5) / 4.0);
            assert!((sm.m[0][2] + tx).abs() < 1e-3, "{k}: {}", sm.m[0][2]);
        }
    }

    #[test]
    fn blurred_fingerprint_follows_the_frame() {
        let (mut g, s, rd) = graph();
        let t = g.add("T", tr(TransformParams::default()), vec![Some(rd)], [0.0, 0.0]);
        // a peak: the same value at frames 4 and 6
        g.get_mut(t).unwrap().anim.insert("/kind/Transform/translate/0".into(), linear(&[(0.0, 0.0), (5.0, 50.0), (10.0, 0.0)]));
        let h = |g: &mut Graph, f: i32| {
            g.frame = f;
            g.apply_anim(f as f32);
            g.rehash(&s);
            g.get(t).unwrap().hash
        };
        assert_eq!(h(&mut g, 4), h(&mut g, 6), "without motion blur, the value at the frame is enough");
        let NodeKind::Transform(tp) = &mut g.get_mut(t).unwrap().kind else { unreachable!() };
        tp.motion_samples = 8;
        assert_ne!(h(&mut g, 4), h(&mut g, 6), "with it, the instants around the frame count");
        // a node downstream that blurs the chain: same
        let d = g.add("D", tr(TransformParams { motion_samples: 8, ..Default::default() }), vec![Some(t)], [0.0, 0.0]);
        let NodeKind::Transform(tp) = &mut g.get_mut(t).unwrap().kind else { unreachable!() };
        tp.motion_samples = 1;
        let hd = |g: &mut Graph, f: i32| {
            g.frame = f;
            g.apply_anim(f as f32);
            g.rehash(&s);
            g.get(d).unwrap().hash
        };
        assert_ne!(hd(&mut g, 4), hd(&mut g, 6));
        // a still chain keeps its fingerprint from frame to frame
        g.get_mut(t).unwrap().anim.clear();
        assert_eq!(hd(&mut g, 4), hd(&mut g, 6));
    }

    #[test]
    fn downstream_blur_moves_upstream_nodes() {
        let (mut g, s, rd) = graph();
        let up = g.add("Up", tr(TransformParams::default()), vec![Some(rd)], [0.0, 0.0]);
        g.get_mut(up).unwrap().anim.insert("/kind/Transform/translate/1".into(), linear(&[(0.0, 0.0), (10.0, 50.0)]));
        let down = g.add("Down", tr(TransformParams { motion_samples: 3, shutter: 0.5, ..Default::default() }), vec![Some(up)], [0.0, 0.0]);
        g.frame = 4;
        g.apply_anim(4.0);
        let (chain, src) = g.warp_chain_with(down, true);
        let p = WarpPlan::chain(&g, &s, &chain, src.unwrap()).unwrap();
        assert_eq!(p.samples.len(), 3);
        // engine y down: translate y goes up 5 pixels per frame, instants 1/6 frame apart
        let ty: Vec<f64> = p.samples.iter().map(|sm| sm.m[1][2]).collect();
        assert!((ty[1] - ty[0] - 5.0 / 6.0).abs() < 1e-3 && (ty[2] - ty[1] - 5.0 / 6.0).abs() < 1e-3, "{ty:?}");
    }

    #[test]
    fn tracker_between_frames() {
        let tp = TrackerParams::default();
        assert_eq!(tracker_at(&tp, 3.0), tp.transform_at(3));
        assert_eq!(tracker_at(&tp, 3.5), tp.transform_at(3));
        let pp = PlanarParams::default();
        assert_eq!(planar_at(&pp, 2.25), pp.cornerpin_at(2));
    }

    /// A Reformat, Crop or Crop Factor typed huge gives at most the largest side the engine draws
    /// (the measured one; a Crop's table of its input's tiles has to fit the aux buffer at it).
    #[test]
    fn huge_output_size_is_held_to_the_largest_side() {
        let most = MAX_SIDE;
        // a square of tiles that large has a table (4 words, then one per tile) that fits the aux buffer
        let words = crate::AUX_BYTES / 4;
        let g = (most / TILE) as u64;
        assert_eq!((most, most % TILE), (1_048_576, 0));
        assert!(g * g + 4 <= words, "{g} tiles a side for {words} words");
        let huge = [
            NodeKind::Reformat(Box::new(ReformatParams { mode: "scale".into(), scale: [1e9, 1e9], ..Default::default() })),
            NodeKind::Reformat(Box::new(ReformatParams { mode: "format".into(), width: u32::MAX, height: u32::MAX, ..Default::default() })),
            NodeKind::Crop(Box::new(CropParams { reformat: true, area: Some([-3e9, -3e9, 3e9, 3e9]), ..Default::default() })),
            NodeKind::CropFactor(Box::new(CropFactorParams { scale: 1e9, ..Default::default() })),
        ];
        for k in &huge {
            assert_eq!(output_size(k, W, H), Some((most, most)), "{k:?}");
        }
        // sizes up to the limit are untouched
        let big = NodeKind::Reformat(Box::new(ReformatParams { mode: "format".into(), width: most, height: 7, ..Default::default() }));
        assert_eq!(output_size(&big, W, H), Some((most, 7)));
        let twice = NodeKind::Reformat(Box::new(ReformatParams { mode: "scale".into(), scale: [2.0, 0.5], ..Default::default() }));
        assert_eq!(output_size(&twice, W, H), Some((2 * W, H / 2)));
    }

    /// A matrix with a NaN or an infinity has no inverse (its determinant is not a number: the
    /// test against zero let it through), and a warp from one gives no plan, as a flat one does,
    /// instead of sending NaN coordinates to the card.
    #[test]
    fn a_matrix_that_is_not_finite_has_no_inverse_and_warps_nothing() {
        let mut m = IDENT3;
        assert!(inv(&m).is_some());
        m[0][0] = f64::NAN;
        assert!(inv(&m).is_none());
        let mut m = IDENT3;
        m[0][2] = f64::INFINITY;
        assert!(inv(&m).is_none());
        for tp in [
            TransformParams { scale: [f32::NAN, 1.0], ..Default::default() },
            TransformParams { translate: [f32::INFINITY, 0.0], ..Default::default() },
            TransformParams { rotate: f32::NAN, ..Default::default() },
        ] {
            assert!(WarpPlan::single(&tr(tp.clone()), W, H, None).is_none(), "{tp:?}");
        }
        // a matrix whose inverse overflows (determinant 1, a cofactor of 1e400)
        let huge = [[1.0, 1e200, 1e200], [0.0, 1.0, 1e200], [0.0, 0.0, 1.0]];
        assert!(inv(&huge).is_none());
    }
}
