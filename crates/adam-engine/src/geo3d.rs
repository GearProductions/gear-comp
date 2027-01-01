//! 3D for compositing: Camera, Card, Scene and Render3D nodes.
//!
//! Conventions: right-handed, y up; a camera looks down its −z axis; matrices act on column
//! vectors (p' = M p); rotations in degrees, applied in the order of `rot_order` ("XYZ": X
//! first, then Y, then Z), after the scale and before the translation, around the pivot.
//! A Card is a plane one unit wide in its local XY, centred, its height from its image's
//! aspect, facing +z; its image's bottom-left corner is at (−0.5, −aspect / 2).
//! Camera film: focal length and apertures in the same unit (mm); horizontal fit by default
//! (the horizontal aperture spans the image width); offsets move the film centre.
//!
//! Render3D: a card seen through a pinhole camera is a homography between the card's image
//! and the output, so each card is resampled exactly like a warp (same filters), its depth
//! comes from the plane equation, edges are antialiased by sub-pixel coverage, and the cards
//! are composited front to back over the "bg" input.

use crate::warp::{self, M3};
use crate::*;
use std::collections::BTreeMap;
use std::sync::mpsc;

pub use crate::geo_load::MeshList;

pub type M4 = [[f64; 4]; 4];

pub const IDENT4: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

pub fn mul4(a: &M4, b: &M4) -> M4 {
    let mut r = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

/// General inverse (Gauss-Jordan with partial pivoting). None for a singular matrix, and for
/// one with a NaN or an infinity (a pivot that is not finite).
pub fn inv4(m: &M4) -> Option<M4> {
    let mut a = *m;
    let mut r = IDENT4;
    for c in 0..4 {
        let p = (c..4).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))?;
        if !a[p][c].is_finite() || a[p][c].abs() < 1e-14 {
            return None;
        }
        a.swap(c, p);
        r.swap(c, p);
        let d = a[c][c];
        for k in 0..4 {
            a[c][k] /= d;
            r[c][k] /= d;
        }
        for i in 0..4 {
            if i != c {
                let f = a[i][c];
                for k in 0..4 {
                    a[i][k] -= f * a[c][k];
                    r[i][k] -= f * r[c][k];
                }
            }
        }
    }
    // finite numbers whose inverse is not
    r.iter().flatten().all(|v| v.is_finite()).then_some(r)
}

/// Point transform (affine matrices).
pub fn apply4(m: &M4, p: [f64; 3]) -> [f64; 3] {
    let v = |i: usize| m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3];
    [v(0), v(1), v(2)]
}

pub fn flat4(m: &M4) -> [f64; 16] {
    let mut r = [0.0; 16];
    for i in 0..4 {
        for j in 0..4 {
            r[i * 4 + j] = m[i][j];
        }
    }
    r
}

pub fn unflat4(v: &[f64; 16]) -> M4 {
    let mut r = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] = v[i * 4 + j];
        }
    }
    r
}

fn translate4(t: [f64; 3]) -> M4 {
    let mut m = IDENT4;
    m[0][3] = t[0];
    m[1][3] = t[1];
    m[2][3] = t[2];
    m
}

/// Rotation of `deg` degrees around axis 0 (x), 1 (y) or 2 (z).
pub fn rot4(axis: usize, deg: f64) -> M4 {
    let (s, c) = deg.to_radians().sin_cos();
    let mut m = IDENT4;
    let (i, j) = match axis {
        0 => (1, 2),
        1 => (2, 0),
        _ => (0, 1),
    };
    m[i][i] = c;
    m[i][j] = -s;
    m[j][i] = s;
    m[j][j] = c;
    m
}

pub const ROT_ORDERS: [&str; 6] = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"];

/// Rotation applied in the order of `order` (first letter first).
pub fn rotation(r: [f32; 3], order: &str) -> M4 {
    let mut m = IDENT4;
    for ch in order.chars() {
        let axis = match ch {
            'X' | 'x' => 0,
            'Y' | 'y' => 1,
            _ => 2,
        };
        m = mul4(&rot4(axis, r[axis] as f64), &m);
    }
    m
}

/// Scale, then rotation (around the pivot), then translation.
pub fn trs(t: [f32; 3], r: [f32; 3], s: [f32; 3], uniform: f32, order: &str, pivot: [f32; 3]) -> M4 {
    let mut sc = IDENT4;
    for i in 0..3 {
        sc[i][i] = (s[i] * uniform) as f64;
    }
    let pv = [pivot[0] as f64, pivot[1] as f64, pivot[2] as f64];
    let m = mul4(&rotation(r, order), &sc);
    mul4(&translate4([t[0] as f64 + pv[0], t[1] as f64 + pv[1], t[2] as f64 + pv[2]]), &mul4(&m, &translate4([-pv[0], -pv[1], -pv[2]])))
}

/// Translation and rotation (degrees, `order`) of a rigid matrix (no scale, no shear).
pub fn decompose(m: &M4, order: &str) -> ([f32; 3], [f32; 3]) {
    // solve the angles for this order by trying both solutions of the middle angle
    let t = [m[0][3] as f32, m[1][3] as f32, m[2][3] as f32];
    let target = |r: [f32; 3]| {
        let q = rotation(r, order);
        (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).map(|(i, j)| (q[i][j] - m[i][j]).abs()).sum::<f64>()
    };
    // generic search: Gauss-Newton from a few starts
    let mut best = ([0.0f32; 3], f64::MAX);
    for start in [[0.0f32; 3], [180.0, 0.0, 180.0], [90.0, 0.0, 0.0], [0.0, 90.0, 0.0], [0.0, 0.0, 90.0], [-90.0, 0.0, 0.0], [0.0, -90.0, 0.0]] {
        let mut r = [start[0] as f64, start[1] as f64, start[2] as f64];
        for _ in 0..60 {
            let e0 = target([r[0] as f32, r[1] as f32, r[2] as f32]);
            let mut moved = false;
            for k in 0..3 {
                for step in [10.0, 1.0, 0.1, 0.01, 0.001, 0.0001] {
                    for sg in [1.0, -1.0] {
                        let mut q = r;
                        q[k] += sg * step;
                        if target([q[0] as f32, q[1] as f32, q[2] as f32]) < e0 - 1e-12 {
                            r = q;
                            moved = true;
                        }
                    }
                }
            }
            if !moved {
                break;
            }
        }
        let rr = [r[0] as f32, r[1] as f32, r[2] as f32];
        let e = target(rr);
        if e < best.1 {
            best = (rr, e);
        }
    }
    let wrap = |a: f32| (a + 180.0).rem_euclid(360.0) - 180.0;
    (t, best.0.map(wrap))
}

/// A camera at one frame, read from a file (world matrix and lens).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CamSample {
    /// Camera to world, row major, column-vector convention.
    pub world: [f64; 16],
    pub focal: f64,
    pub haperture: f64,
    pub vaperture: f64,
    pub hoffset: f64,
    pub voffset: f64,
    pub near: f64,
    pub far: f64,
    /// Aperture (f-number) and focus distance (scene units): 0 is unknown, as USD writes a
    /// camera without depth of field (a scene saved before they were read has neither).
    pub fstop: f64,
    pub focus_distance: f64,
}

impl Default for CamSample {
    fn default() -> Self {
        CamSample { world: flat4(&IDENT4), focal: 50.0, haperture: 24.576, vaperture: 18.672, hoffset: 0.0, voffset: 0.0, near: 0.1, far: 10000.0, fstop: 0.0, focus_distance: 0.0 }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CameraParams {
    pub translate: [f32; 3],
    pub rotate: [f32; 3],
    pub rot_order: String,
    /// Focal length and film size (mm).
    pub focal: f32,
    pub haperture: f32,
    pub vaperture: f32,
    /// Film offsets (mm).
    pub hoffset: f32,
    pub voffset: f32,
    pub near: f32,
    pub far: f32,
    /// Aperture (f-number) and focus distance (scene units), read by a Bokeh whose camera input
    /// is this camera. 0: unknown, the Bokeh keeps its own (a camera made to project or render
    /// cards does not change a linked Bokeh's look until it is given a lens).
    pub fstop: f32,
    pub focus_distance: f32,
    /// Screen window: offset (−1..1 across the image) and scale.
    pub win_translate: [f32; 2],
    pub win_scale: [f32; 2],
    /// "horizontal": the horizontal aperture spans the image width; "vertical": the vertical
    /// aperture spans its height.
    pub fit: String,
    /// Imported file and camera (USD prim path, or empty for a .chan file).
    pub file: String,
    pub prim: String,
    /// Imported camera, one sample per frame (used instead of the settings when `use_file`).
    pub samples: BTreeMap<i32, CamSample>,
    pub use_file: bool,
}

impl Default for CameraParams {
    fn default() -> Self {
        CameraParams {
            translate: [0.0; 3],
            rotate: [0.0; 3],
            rot_order: "ZXY".into(),
            focal: 50.0,
            haperture: 24.576,
            vaperture: 18.672,
            hoffset: 0.0,
            voffset: 0.0,
            near: 0.1,
            far: 10000.0,
            fstop: 0.0,
            focus_distance: 0.0,
            win_translate: [0.0; 2],
            win_scale: [1.0; 2],
            fit: "horizontal".into(),
            file: String::new(),
            prim: String::new(),
            samples: BTreeMap::new(),
            use_file: false,
        }
    }
}

/// A camera at one frame, ready to project.
#[derive(Clone, Copy, Debug)]
pub struct Cam {
    pub world: M4,
    pub focal: f64,
    pub haperture: f64,
    pub vaperture: f64,
    pub hoffset: f64,
    pub voffset: f64,
    pub near: f64,
    pub far: f64,
    /// f-number and focus distance (scene units); 0: unknown.
    pub fstop: f64,
    pub focus_distance: f64,
    pub win_translate: [f64; 2],
    pub win_scale: [f64; 2],
    pub vertical_fit: bool,
}

impl CameraParams {
    /// From the file: imported, used and holding samples.
    pub fn from_file(&self) -> bool {
        self.use_file && !self.samples.is_empty()
    }

    /// The camera changes from frame to frame (file samples; keyed settings change the node).
    pub fn animated(&self) -> bool {
        self.from_file() && self.samples.len() > 1
    }

    pub fn at(&self, f: i32) -> Cam {
        let wt = [self.win_translate[0] as f64, self.win_translate[1] as f64];
        let ws = [self.win_scale[0].max(1e-6) as f64, self.win_scale[1].max(1e-6) as f64];
        let vertical_fit = self.fit == "vertical";
        if self.from_file() {
            let s = sample_at(&self.samples, f);
            return Cam {
                world: unflat4(&s.world),
                focal: s.focal,
                haperture: s.haperture,
                vaperture: s.vaperture,
                hoffset: s.hoffset,
                voffset: s.voffset,
                near: s.near,
                far: s.far,
                fstop: s.fstop,
                focus_distance: s.focus_distance,
                win_translate: wt,
                win_scale: ws,
                vertical_fit,
            };
        }
        Cam {
            world: trs(self.translate, self.rotate, [1.0; 3], 1.0, &self.rot_order, [0.0; 3]),
            focal: self.focal as f64,
            haperture: self.haperture as f64,
            vaperture: self.vaperture as f64,
            hoffset: self.hoffset as f64,
            voffset: self.voffset as f64,
            near: self.near as f64,
            far: self.far as f64,
            fstop: self.fstop as f64,
            focus_distance: self.focus_distance as f64,
            win_translate: wt,
            win_scale: ws,
            vertical_fit,
        }
    }
}

/// The sample at frame f: exact, linearly interpolated between the nearest ones, or held.
fn sample_at(s: &BTreeMap<i32, CamSample>, f: i32) -> CamSample {
    if let Some(v) = s.get(&f) {
        return *v;
    }
    let before = s.range(..f).next_back();
    let after = s.range(f + 1..).next();
    match (before, after) {
        (Some((fa, a)), Some((fb, b))) => {
            let t = (f - fa) as f64 / (fb - fa) as f64;
            let l = |x: f64, y: f64| x + (y - x) * t;
            let w = flat4(&interp_cam(&unflat4(&a.world), &unflat4(&b.world), t));
            CamSample {
                world: w,
                focal: l(a.focal, b.focal),
                haperture: l(a.haperture, b.haperture),
                vaperture: l(a.vaperture, b.vaperture),
                hoffset: l(a.hoffset, b.hoffset),
                voffset: l(a.voffset, b.voffset),
                near: l(a.near, b.near),
                far: l(a.far, b.far),
                fstop: lerp_known(a.fstop, b.fstop, t),
                focus_distance: lerp_known(a.focus_distance, b.focus_distance, t),
            }
        }
        (Some((_, a)), None) => *a,
        (None, Some((_, b))) => *b,
        (None, None) => CamSample::default(),
    }
}

/// A lens value between two samples where 0 means unknown: blended when both are known, else
/// the nearer one's (half an unknown f-stop is not an f-stop).
fn lerp_known(a: f64, b: f64, t: f64) -> f64 {
    if a > 0.0 && b > 0.0 {
        a + (b - a) * t
    } else if t < 0.5 {
        a
    } else {
        b
    }
}

impl Cam {
    /// Camera space (X, Y, −Z) → output pixels of a w × h image (y down), homogeneous with
    /// w = −Z (the depth in front of the camera).
    pub fn k(&self, w: u32, h: u32) -> M3 {
        let (w, h) = (w as f64, h as f64);
        // (held as the camera tracker's are: an aperture of 0 divided by zero, a NaN went everywhere)
        let (focal, hap, vap) = (self.focal.max(0.01), self.haperture.max(0.01), self.vaperture.max(0.01));
        let (ex, ey) = if self.vertical_fit { (vap * w / h, vap) } else { (hap, hap * h / w) };
        let (sx, sy) = (2.0 * focal / ex / self.win_scale[0], 2.0 * focal / ey / self.win_scale[1]);
        let (ox, oy) = ((2.0 * self.hoffset / ex + self.win_translate[0]) / self.win_scale[0], (2.0 * self.voffset / ey + self.win_translate[1]) / self.win_scale[1]);
        [[w / 2.0 * sx, 0.0, w / 2.0 * (1.0 - ox)], [0.0, -h / 2.0 * sy, h / 2.0 * (1.0 + oy)], [0.0, 0.0, 1.0]]
    }

    /// World point → output pixel (y up) and depth; None behind the camera.
    pub fn project(&self, p: [f64; 3], w: u32, h: u32) -> Option<([f64; 2], f64)> {
        let c = apply4(&inv4(&self.world)?, p);
        if c[2] >= 0.0 {
            return None;
        }
        let q = warp::apply(&self.k(w, h), [c[0] / -c[2], c[1] / -c[2]]);
        Some(([q[0], h as f64 - q[1]], -c[2]))
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CardParams {
    pub translate: [f32; 3],
    pub rotate: [f32; 3],
    pub scale: [f32; 3],
    pub uniform_scale: f32,
    pub rot_order: String,
    pub pivot: [f32; 3],
}

impl Default for CardParams {
    fn default() -> Self {
        CardParams { translate: [0.0; 3], rotate: [0.0; 3], scale: [1.0; 3], uniform_scale: 1.0, rot_order: "ZXY".into(), pivot: [0.0; 3] }
    }
}

impl CardParams {
    pub fn matrix(&self) -> M4 {
        trs(self.translate, self.rotate, self.scale, self.uniform_scale, &self.rot_order, self.pivot)
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Render3DParams {
    pub filter: String,
    /// Sub-pixel samples per axis for the edges (coverage).
    pub antialiasing: u32,
    /// Motion blur: instants rendered over the shutter and averaged (1: none).
    pub motion_samples: u32,
    /// Shutter length in frames (0.5: 180°).
    pub shutter: f32,
    /// Shutter placement: "centred" on the frame, "start" (opens on the frame), "end" (closes on
    /// it) or "custom" (opens at `shutter_offset` frames from it).
    pub shutter_mode: String,
    pub shutter_offset: f32,
    /// depth pass: "real" (distance along the camera axis) or "inverse" (1 / distance).
    pub depth_style: String,
    /// Shade the cards and meshes with the scene's Light nodes (off: their textures as they
    /// are); the light everywhere (ambient); shadows cast by the cards and meshes.
    pub lighting: bool,
    pub ambient: f32,
    pub shadows: bool,
}

/// A 3D light (Light node): placed like a camera, it shines along its −z (spot), or from its +z
/// side (directional); a point light shines all around.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct LightParams {
    pub light: crate::LightType,
    pub color: [f32; 3],
    /// Stops (2^exposure).
    pub exposure: f32,
    pub translate: [f32; 3],
    pub rotate: [f32; 3],
    pub rot_order: String,
    /// Point and spot: distance at which it has its full strength (inverse square falloff from
    /// there); 0: no falloff.
    pub falloff_ref: f32,
    /// Spot: full cone angle and its soft edge (degrees).
    pub cone: f32,
    pub softness: f32,
}

impl Default for LightParams {
    fn default() -> Self {
        LightParams { light: crate::LightType::Directional, color: [1.0; 3], exposure: 0.0, translate: [0.0, 5.0, 5.0], rotate: [-45.0, 0.0, 0.0], rot_order: "ZXY".into(), falloff_ref: 5.0, cone: 40.0, softness: 10.0 }
    }
}

impl LightParams {
    pub fn matrix(&self) -> M4 {
        trs(self.translate, self.rotate, [1.0; 3], 1.0, &self.rot_order, [0.0; 3])
    }
}

/// A light of the scene, in the world: what the kernel needs.
#[derive(Clone, Debug, PartialEq)]
pub struct LightInst {
    pub node: usize,
    pub kind: crate::LightType,
    /// Colour × 2^exposure.
    pub color: [f32; 3],
    pub pos: [f64; 3],
    /// Directional: towards the light; spot: where it points to.
    pub dir: [f64; 3],
    pub cos_outer: f32,
    pub cos_inner: f32,
    pub falloff_ref: f32,
}

impl LightInst {
    pub fn of(node: usize, lp: &LightParams, world: &M4) -> LightInst {
        let pos = apply4(world, [0.0; 3]);
        let z = apply4(world, [0.0, 0.0, 1.0]);
        let mut dir = [z[0] - pos[0], z[1] - pos[1], z[2] - pos[2]];
        let n = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-12);
        dir = dir.map(|v| v / n);
        if lp.light == crate::LightType::Spot {
            dir = dir.map(|v| -v);
        }
        let half = (lp.cone * 0.5).to_radians();
        let soft = lp.softness.to_radians().min(half);
        let g = 2f32.powf(lp.exposure);
        LightInst { node, kind: lp.light, color: lp.color.map(|c| c * g), pos, dir, cos_outer: half.cos(), cos_inner: (half - soft).cos(), falloff_ref: lp.falloff_ref }
    }
}

/// The lights of the scene arriving at `node` (Light nodes, under their Axis and Scene nodes).
pub fn scene_lights(g: &Graph, node: usize) -> Vec<LightInst> {
    fn walk(g: &Graph, node: usize, parent: &M4, depth: u32, out: &mut Vec<LightInst>) {
        if depth > 64 || out.len() >= 8 {
            return;
        }
        let Some(n) = g.get(node) else { return };
        if n.disabled && !matches!(n.kind, NodeKind::Axis(_)) {
            return;
        }
        match &n.kind {
            NodeKind::Axis(ap) => {
                let m = if n.disabled { *parent } else { mul4(parent, &ap.matrix()) };
                if let Some(i) = n.inputs.first().copied().flatten() {
                    walk(g, i, &m, depth + 1, out);
                }
            }
            NodeKind::Light(lp) => {
                // its own parent axes (its "axis" input), then where the scene places it
                let world = mul4(parent, &mul4(&axis_of(g, n.inputs.first().copied().flatten()), &lp.matrix()));
                out.push(LightInst::of(node, lp, &world));
            }
            NodeKind::Scene => {
                for i in n.inputs.iter().flatten() {
                    walk(g, *i, parent, depth + 1, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(g, node, &IDENT4, 0, &mut out);
    out
}

impl Render3DParams {
    /// Shutter opening, in frames from the frame.
    pub fn shutter_start(&self) -> f32 {
        match self.shutter_mode.as_str() {
            "start" => 0.0,
            "end" => -self.shutter,
            "custom" => self.shutter_offset,
            _ => -self.shutter / 2.0,
        }
    }
}

impl Default for Render3DParams {
    fn default() -> Self {
        Render3DParams { filter: "Cubic".into(), antialiasing: 4, motion_samples: 1, shutter: 0.5, shutter_mode: "centred".into(), shutter_offset: -0.25, depth_style: "real".into(), lighting: false, ambient: 0.1, shadows: true }
    }
}

/// Axis: moves what arrives at its input (cards, scenes), or parents a camera.
pub type AxisParams = CardParams;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ProjectParams {
    /// Only inside the projected image's frame (otherwise its edges are extended).
    pub crop: bool,
    /// Only the surfaces the projector sees first receive the image.
    pub occlusion: bool,
    /// Projector frozen at `frame` (patch projected from one frame).
    pub freeze: bool,
    pub frame: i32,
}

impl Default for ProjectParams {
    fn default() -> Self {
        ProjectParams { crop: true, occlusion: true, freeze: false, frame: 1 }
    }
}

/// Meshes read from a USD scene.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ReadGeoParams {
    pub file: String,
    /// Mesh, group or material paths (empty: every mesh of the scene).
    pub prims: Vec<String>,
    /// UV set (primvar).
    pub uv_set: String,
    /// Read again at every frame (deforming meshes); otherwise read at `frame`.
    pub animated: bool,
    pub frame: i32,
    /// The scene is Z up: turned Y up (found when the file is chosen).
    pub zup: bool,
    /// Only the proxy meshes (a chosen group gives its proxies; the outliner shows only them).
    pub proxy_only: bool,
}

impl Default for ReadGeoParams {
    fn default() -> Self {
        ReadGeoParams { file: String::new(), prims: Vec::new(), uv_set: "st".into(), animated: false, frame: 1, zup: false, proxy_only: false }
    }
}

/// ReadGeo error when the outliner chooses nothing.
pub const NO_MESH: &str = "no mesh chosen";

/// ReadGeo error when the chosen meshes hold nothing at this frame (an effect that has not begun):
/// nothing is left out of the picture.
pub const NO_TRIANGLE: &str = "no triangle in the chosen meshes";

/// Z up → Y up: (x, y, z) → (x, z, −y).
pub const ZUP: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// A mesh of a scene: placement, ReadGeo settings, texture (its image, or a projection).
#[derive(Clone, Debug)]
pub struct MeshRef {
    /// The ReadGeo node.
    pub node: usize,
    pub world: M4,
    pub params: ReadGeoParams,
    pub image: Option<usize>,
    pub size: (u32, u32),
    pub proj: Option<ProjInst>,
}

/// A projection received by a card.
#[derive(Clone, Debug)]
pub struct ProjInst {
    pub cam: Cam,
    /// Projected image (None: nothing projected).
    pub image: Option<usize>,
    pub size: (u32, u32),
    pub crop: bool,
    pub occlusion: bool,
}

/// A card of a scene: placement and image (its own, or a projection).
#[derive(Clone, Debug)]
pub struct CardInst {
    /// The Card node.
    pub node: usize,
    pub world: M4,
    /// Image node (None: a plain white card, square).
    pub image: Option<usize>,
    pub size: (u32, u32),
    pub proj: Option<ProjInst>,
}

/// Plane local (x, y, 1) of a placed plane → pixels of a camera's w × h image (y down),
/// homogeneous with w = depth in front of that camera.
fn plane_to(world: &M4, cam: &Cam, w: u32, h: u32) -> Option<M3> {
    let m = mul4(&inv4(&cam.world)?, world);
    // camera rows X, Y, −Z on the plane's columns x, y, 1 (z = 0)
    let c3 = [[m[0][0], m[0][1], m[0][3]], [m[1][0], m[1][1], m[1][3]], [-m[2][0], -m[2][1], -m[2][3]]];
    Some(warp::mul(&cam.k(w, h), &c3))
}

impl CardInst {
    fn aspect(&self) -> f64 {
        self.size.1.max(1) as f64 / self.size.0.max(1) as f64
    }

    /// Unit square (s right, t down, 0..1) → card local plane (x, y, 1).
    fn unit(&self) -> M3 {
        let a = self.aspect();
        [[1.0, 0.0, -0.5], [0.0, -a, 0.5 * a], [0.0, 0.0, 1.0]]
    }

    /// Card pixels (full resolution, y down) → card local plane (x, y, 1).
    fn local(&self) -> M3 {
        let (iw, ih) = (self.size.0.max(1) as f64, self.size.1.max(1) as f64);
        warp::mul(&self.unit(), &[[1.0 / iw, 0.0, 0.0], [0.0, 1.0 / ih, 0.0], [0.0, 0.0, 1.0]])
    }

    /// Card pixels → output pixels of a w × h image (y down), homogeneous with w = depth.
    pub fn to_screen(&self, cam: &Cam, w: u32, h: u32) -> Option<M3> {
        Some(warp::mul(&plane_to(&self.world, cam, w, h)?, &self.local()))
    }

    /// Corners of the card in the world (bottom left, bottom right, top right, top left).
    pub fn corners(&self) -> [[f64; 3]; 4] {
        let a = self.aspect();
        [[-0.5, -a / 2.0], [0.5, -a / 2.0], [0.5, a / 2.0], [-0.5, a / 2.0]].map(|p| apply4(&self.world, [p[0], p[1], 0.0]))
    }
}

/// World matrix of the parent axes arriving at `node` (Axis nodes chained by their input).
pub fn axis_of(g: &Graph, node: Option<usize>) -> M4 {
    let mut m = IDENT4;
    let mut cur = node;
    for _ in 0..64 {
        let Some(n) = cur.and_then(|c| g.get(c)) else { break };
        let NodeKind::Axis(ap) = &n.kind else { break };
        if !n.disabled {
            m = mul4(&ap.matrix(), &m);
        }
        cur = n.inputs.first().copied().flatten();
    }
    m
}

/// Texture plugged into a Card or ReadGeo image input (through Dots): its own image, or a
/// projection (Project node).
fn texture_of(g: &Graph, sources: &[Arc<Source>], input: Option<usize>) -> (Option<usize>, (u32, u32), Option<ProjInst>) {
    let mut image = input;
    for _ in 0..64 {
        match image.and_then(|i| g.get(i)) {
            Some(d) if matches!(d.kind, NodeKind::Dot) => image = d.inputs.first().copied().flatten(),
            _ => break,
        }
    }
    let size = image.map(|i| g.size(i, sources)).unwrap_or((1, 1));
    let proj = image.and_then(|i| {
        let pn = g.get(i)?;
        let NodeKind::Project(pp) = &pn.kind else { return None };
        if pn.disabled {
            return None;
        }
        let img = pn.inputs.first().copied().flatten();
        let camn = pn.inputs.get(1).copied().flatten()?;
        let cam = camera_at(g, camn, if pp.freeze { pp.frame } else { g.frame })?;
        Some(ProjInst { cam, image: img, size: img.map(|i| g.size(i, sources)).unwrap_or((1, 1)), crop: pp.crop, occlusion: pp.occlusion })
    });
    let image = if proj.is_some() { None } else { image };
    (image, size, proj)
}

/// A Position to Points or Scatter Points node of a scene, placed in the world by its axes
/// (its cloud is read or made when the scene is rendered, `Engine::point_cloud`,
/// `Engine::scatter_cloud`).
#[derive(Clone, Debug)]
pub struct PointsRef {
    pub node: usize,
    pub world: M4,
}

/// Cards and meshes of the scene arriving at `node` (Card, ReadGeo, Scene, Axis; depth-first,
/// at most 64 objects).
pub fn scene_objects(g: &Graph, sources: &[Arc<Source>], node: usize) -> (Vec<CardInst>, Vec<MeshRef>) {
    let (cards, meshes, _) = scene_all(g, sources, node);
    (cards, meshes)
}

/// Cards, meshes and point clouds of the scene arriving at `node`.
fn scene_all(g: &Graph, sources: &[Arc<Source>], node: usize) -> (Vec<CardInst>, Vec<MeshRef>, Vec<PointsRef>) {
    struct Out {
        cards: Vec<CardInst>,
        meshes: Vec<MeshRef>,
        points: Vec<PointsRef>,
    }
    fn walk(g: &Graph, sources: &[Arc<Source>], node: usize, parent: &M4, depth: u32, o: &mut Out) {
        if depth > 64 || o.cards.len() + o.meshes.len() + o.points.len() >= 64 {
            return;
        }
        let Some(n) = g.get(node) else { return };
        match &n.kind {
            NodeKind::Axis(ap) => {
                let m = if n.disabled { *parent } else { mul4(parent, &ap.matrix()) };
                if let Some(i) = n.inputs.first().copied().flatten() {
                    walk(g, sources, i, &m, depth + 1, o);
                }
            }
            _ if n.disabled => {}
            NodeKind::Card(cp) => {
                let (image, size, proj) = texture_of(g, sources, n.inputs.first().copied().flatten());
                o.cards.push(CardInst { node, world: mul4(parent, &cp.matrix()), image, size, proj });
            }
            NodeKind::ReadGeo(gp) => {
                let (image, size, proj) = texture_of(g, sources, n.inputs.first().copied().flatten());
                let world = if gp.zup { mul4(parent, &ZUP) } else { *parent };
                o.meshes.push(MeshRef { node, world, params: (**gp).clone(), image, size, proj });
            }
            NodeKind::PositionToPoints(_) => o.points.push(PointsRef { node, world: *parent }),
            // its own parent axes (its "axis" input), then where the scene places it
            NodeKind::ScatterPoints(_) => o.points.push(PointsRef { node, world: mul4(parent, &axis_of(g, n.inputs.first().copied().flatten())) }),
            NodeKind::Scene => {
                for i in n.inputs.iter().flatten() {
                    walk(g, sources, *i, parent, depth + 1, o);
                }
            }
            _ => {}
        }
    }
    let mut o = Out { cards: Vec::new(), meshes: Vec::new(), points: Vec::new() };
    walk(g, sources, node, &IDENT4, 0, &mut o);
    (o.cards, o.meshes, o.points)
}

/// Cards of the scene arriving at `node`.
pub fn scene_of(g: &Graph, sources: &[Arc<Source>], node: usize) -> Vec<CardInst> {
    scene_objects(g, sources, node).0
}

/// Camera arriving at `node` (a Camera node, under its parent axes) at frame f.
pub fn camera_at(g: &Graph, node: usize, f: i32) -> Option<Cam> {
    let n = g.get(node)?;
    match &n.kind {
        NodeKind::Camera(cp) => {
            let mut c = cp.at(f);
            c.world = mul4(&axis_of(g, n.inputs.first().copied().flatten()), &c.world);
            Some(c)
        }
        _ => None,
    }
}

/// Camera-to-world matrix `t` of the way from `a` to `b`: the position moved in a straight line,
/// the orientation turned the short way at a steady rate (quaternions), each axis's scale mixed.
/// Mixed number by number, a turning camera shrank (by 0.71 halfway through a quarter turn, to
/// nothing through a half turn). A matrix that is not a rotation and scales (a shear, a flat
/// axis) is still mixed number by number.
pub fn interp_cam(a: &M4, b: &M4, t: f64) -> M4 {
    let lerp = |x: f64, y: f64| x + (y - x) * t;
    let mut c = *a;
    if t <= 0.0 {
        return *a;
    }
    if t >= 1.0 {
        return *b;
    }
    // (a mirrored sample and one that is not: no turn leads from one to the other)
    let turns = match (rot_scale(a), rot_scale(b)) {
        (Some(ra), Some(rb)) if (ra.1[0] < 0.0) == (rb.1[0] < 0.0) => Some((ra, rb)),
        _ => None,
    };
    let Some(((ra, sa), (rb, sb))) = turns else {
        for i in 0..4 {
            for j in 0..4 {
                c[i][j] = lerp(a[i][j], b[i][j]);
            }
        }
        return c;
    };
    let (qa, mut qb) = (quat_of(&ra), quat_of(&rb));
    let mut d: f64 = (0..4).map(|k| qa[k] * qb[k]).sum();
    // the short way round
    if d < 0.0 {
        qb = qb.map(|v| -v);
        d = -d;
    }
    let (wa, wb) = if d > 0.9995 {
        (1.0 - t, t)
    } else {
        let th = d.min(1.0).acos();
        (((1.0 - t) * th).sin() / th.sin(), (t * th).sin() / th.sin())
    };
    let q: [f64; 4] = std::array::from_fn(|k| wa * qa[k] + wb * qb[k]);
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    let r = rot_of_quat(q.map(|v| v / n));
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = r[i][j] * lerp(sa[j], sb[j]);
        }
        c[i][3] = lerp(a[i][3], b[i][3]);
    }
    for j in 0..4 {
        c[3][j] = lerp(a[3][j], b[3][j]);
    }
    c
}

/// The rotation and the scale of each axis of an affine matrix's 3 × 3 part (a mirror: the first
/// axis's scale negative). None for a flat axis, a shear or a number that is not finite; axes off
/// square by single precision's rounding are made square again.
fn rot_scale(m: &M4) -> Option<([[f64; 3]; 3], [f64; 3])> {
    let mut s: [f64; 3] = std::array::from_fn(|j| (0..3).map(|i| m[i][j] * m[i][j]).sum::<f64>().sqrt());
    if s.iter().any(|v| !v.is_finite() || *v < 1e-12) {
        return None;
    }
    let mut r: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| m[i][j] / s[j]));
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    if det < 0.0 {
        s[0] = -s[0];
        for row in r.iter_mut() {
            row[0] = -row[0];
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            let d: f64 = (0..3).map(|k| r[k][i] * r[k][j]).sum();
            if (d - if i == j { 1.0 } else { 0.0 }).abs() > 1e-4 {
                return None;
            }
        }
    }
    // square again (Gram-Schmidt): the first axis kept, the second made at right angles to it,
    // the third their cross product (the turn without a mirror, the determinant made positive above)
    let col = |r: &[[f64; 3]; 3], j: usize| [r[0][j], r[1][j], r[2][j]];
    let (x, y) = (col(&r, 0), col(&r, 1));
    let xy: f64 = (0..3).map(|k| x[k] * y[k]).sum();
    let y: [f64; 3] = std::array::from_fn(|k| y[k] - xy * x[k]);
    let n = y.iter().map(|v| v * v).sum::<f64>().sqrt();
    let y = y.map(|v| v / n);
    let z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
    for (i, row) in r.iter_mut().enumerate() {
        *row = [x[i], y[i], z[i]];
    }
    Some((r, s))
}

/// Unit quaternion [w, x, y, z] of a rotation matrix.
fn quat_of(r: &[[f64; 3]; 3]) -> [f64; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [s / 4.0, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        [(r[2][1] - r[1][2]) / s, s / 4.0, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s]
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        [(r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, s / 4.0, (r[1][2] + r[2][1]) / s]
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        [(r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, s / 4.0]
    }
}

/// Rotation matrix of a unit quaternion [w, x, y, z].
fn rot_of_quat([w, x, y, z]: [f64; 4]) -> [[f64; 3]; 3] {
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// Camera arriving at `node` at instant t (between frames: the two frames' cameras blended).
pub fn camera_at_t(g: &Graph, node: usize, t: f64) -> Option<Cam> {
    let f0 = t.floor();
    let a = camera_at(g, node, f0 as i32)?;
    let k = t - f0;
    if k <= 0.0 {
        return Some(a);
    }
    let b = camera_at(g, node, f0 as i32 + 1)?;
    let l = |x: f64, y: f64| x + (y - x) * k;
    let mut c = a;
    c.world = interp_cam(&a.world, &b.world, k);
    c.focal = l(a.focal, b.focal);
    c.haperture = l(a.haperture, b.haperture);
    c.vaperture = l(a.vaperture, b.vaperture);
    c.hoffset = l(a.hoffset, b.hoffset);
    c.voffset = l(a.voffset, b.voffset);
    c.fstop = lerp_known(a.fstop, b.fstop, k);
    c.focus_distance = lerp_known(a.focus_distance, b.focus_distance, k);
    Some(c)
}

/// Camera arriving at `node` at the current frame.
pub fn camera_of(g: &Graph, node: usize) -> Option<Cam> {
    camera_at(g, node, g.frame)
}

/// The Camera node wired to an input, through Dots, group routes and disabled nodes (which pass
/// their main input on). None when it leads elsewhere, or to a disabled Camera: switching the
/// camera off unlinks it.
pub fn camera_source(g: &Graph, input: Option<usize>) -> Option<usize> {
    let mut cur = input?;
    for _ in 0..1000 {
        let n = g.get(cur)?;
        match &n.kind {
            NodeKind::Camera(_) if !n.disabled => return Some(cur),
            NodeKind::Dot => cur = n.inputs.first().copied().flatten()?,
            k if k.is_group_route() || (n.disabled && !matches!(k, NodeKind::Camera(_))) => cur = n.inputs.get(k.passthrough_input()).copied().flatten()?,
            _ => return None,
        }
    }
    None
}

/// Meshes of a ReadGeo selection: being read, ready (hierarchy and GPU words) or failed.
pub(crate) enum GeoState {
    Pending(mpsc::Receiver<Result<(crate::texture::MeshBvh, Vec<u32>), String>>),
    Ready(Arc<crate::texture::MeshBvh>, Arc<Vec<u32>>),
    Failed(String),
}

pub(crate) struct GeoSet {
    pub(crate) state: GeoState,
    /// Last engine frame it was used.
    pub(crate) used: u64,
}

/// What a ReadGeo gives now: its meshes (or the previous selection's while reading).
pub(crate) struct GeoMesh {
    pub(crate) mesh: Option<(Arc<crate::texture::MeshBvh>, Arc<Vec<u32>>)>,
    pub(crate) pending: bool,
}

/// What a click in the 3D view hits: a Card or ReadGeo node, the prim of a mesh, and the
/// world box of that prim (its eight corners).
#[derive(Clone, Debug, PartialEq)]
pub struct Pick3d {
    pub node: usize,
    pub prim: Option<String>,
    pub corners: Option<[[f64; 3]; 8]>,
}

/// Distance along ray (o, d) to triangle `t` (in units of d), if hit in front.
fn ray_tri(o: [f64; 3], d: [f64; 3], t: [[f64; 3]; 3]) -> Option<f64> {
    let e1 = [0, 1, 2].map(|k| t[1][k] - t[0][k]);
    let e2 = [0, 1, 2].map(|k| t[2][k] - t[0][k]);
    let pv = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
    let det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
    if det.abs() < 1e-18 {
        return None;
    }
    let tv = [0, 1, 2].map(|k| o[k] - t[0][k]);
    let u = (tv[0] * pv[0] + tv[1] * pv[1] + tv[2] * pv[2]) / det;
    let qv = [tv[1] * e1[2] - tv[2] * e1[1], tv[2] * e1[0] - tv[0] * e1[2], tv[0] * e1[1] - tv[1] * e1[0]];
    let v = (d[0] * qv[0] + d[1] * qv[1] + d[2] * qv[2]) / det;
    let s = (e2[0] * qv[0] + e2[1] * qv[1] + e2[2] * qv[2]) / det;
    ((0.0..=1.0).contains(&u) && v >= 0.0 && u + v <= 1.0 && s > 1e-9).then_some(s)
}

/// Data passes of Render3D besides rgba (float layers): name, channels, kernel pass number.
/// depth: distance along the camera axis; P: world position; N: world normal turned towards
/// the camera. Values of the nearest surface at the pixel centre; 0 where nothing.
/// forward: motion to the next frame (x, y) and to the previous one (z, w), in full-resolution
/// pixels, Y up (VectorBlur's standard preset).
pub const R3_PASSES: [(&str, &[&str], u32); 4] = [("depth", &["Z"], 1), ("P", &["x", "y", "z"], 2), ("N", &["x", "y", "z"], 3), ("forward", &["x", "y", "z", "w"], 4)];

/// Kernel pass of a Render3D layer (0: rgba), None for a layer it does not make.
pub fn r3_pass(layer: &str) -> Option<u32> {
    if layer == RGBA {
        return Some(0);
    }
    R3_PASSES.iter().find(|p| p.0 == layer).map(|p| p.2)
}

/// The scene at one instant: its cards, meshes and point clouds, and the camera.
#[derive(Clone, Default)]
pub(crate) struct R3Sample {
    /// The instant, in frames (moving points are drawn there).
    pub(crate) time: f64,
    pub(crate) cards: Vec<CardInst>,
    pub(crate) meshes: Vec<MeshRef>,
    pub(crate) points: Vec<PointsRef>,
    pub(crate) cam: Option<Cam>,
    pub(crate) lights: Vec<LightInst>,
}

/// The scene at the next and previous frames (motion pass).
pub(crate) struct R3Motion {
    pub(crate) next: R3Sample,
    pub(crate) prev: R3Sample,
}

/// Object → full-resolution pixels of a w × h image (y down), homogeneous with w = depth.
fn obj_to_pixels(world: &M4, cam: &Cam, w: u32, h: u32) -> Option<[[f64; 4]; 3]> {
    let vm = mul4(&inv4(&cam.world)?, world);
    let k = cam.k(w, h);
    let rows = [vm[0], vm[1], [-vm[2][0], -vm[2][1], -vm[2][2], -vm[2][3]]];
    let mut m = [[0.0; 4]; 3];
    for i in 0..3 {
        for j in 0..4 {
            m[i][j] = (0..3).map(|q| k[i][q] * rows[q][j]).sum();
        }
    }
    Some(m)
}

/// Words of the kernel block: header, per card.
const R3_HDR: usize = 16;
const R3_CARD: usize = 72;
const R3_MESH: usize = 112;

fn push_m3(v: &mut Vec<u32>, m: &M3) {
    for row in m {
        for x in row {
            v.push((*x as f32).to_bits());
        }
    }
}

impl Engine {
    /// Where a ReadGeo selection sits in `geo_sets` at frame `f`: the base of its pending set
    /// (file at the frame, uv set), its key (plus the prims and the proxy choice), the resolved
    /// file and the sorted prims; or why there is nothing to read.
    fn geo_key(&self, gp: &ReadGeoParams, f: i32) -> Result<(u64, u64, String, Vec<String>), String> {
        if gp.file.is_empty() {
            return Err("ReadGeo: no file".into());
        }
        let frame = if gp.animated { f } else { gp.frame };
        // "/-": the outliner's "none" (nothing chosen)
        let mut prims: Vec<String> =
            if gp.prims.is_empty() { vec!["/".to_string()] } else { gp.prims.iter().filter(|p| *p != "/-").cloned().collect() };
        if prims.is_empty() {
            return Err(NO_MESH.into());
        }
        prims.sort();
        let file = self.resolve_path(&gp.file);
        let base = hash_words(&[crate::texture::blake3_u64(&file), frame as u64, crate::texture::blake3_u64(&gp.uv_set)]);
        let key = hash_words(&[base, crate::texture::blake3_u64(&prims.join("|")), gp.proxy_only as u64]);
        Ok((base, key, file, prims))
    }

    /// Why the ReadGeo's last read failed, if it did (the loader's message, as `geo_mesh` keeps
    /// it): a file that is not there, a scene the USD tools cannot open. Nothing while it reads,
    /// or before anything asked for its meshes.
    pub fn readgeo_error(&self, gp: &ReadGeoParams) -> Option<String> {
        let (_, key, _, _) = self.geo_key(gp, self.graph.frame).ok()?;
        match &self.geo_sets.get(&key)?.state {
            GeoState::Failed(e) => Some(e.clone()),
            _ => None,
        }
    }

    /// Meshes of a ReadGeo at frame f (read in the background, piece by piece, cached on disk):
    /// the hierarchy and its GPU words when ready; while the selection is being read, the last
    /// one read from the same file (pending set), so adding a piece keeps the others on screen.
    pub(crate) fn geo_mesh(&mut self, gp: &ReadGeoParams, f: i32) -> Result<GeoMesh, String> {
        let (base, key, file, prims) = self.geo_key(gp, f)?;
        let frame = if gp.animated { f } else { gp.frame };
        let tick = self.frame;
        self.geo_sets.entry(key).or_insert_with(|| GeoSet { state: GeoState::Pending(crate::geo_load::start_geo_job(file, frame, gp.uv_set.clone(), prims, gp.proxy_only)), used: tick });
        // every read in progress is collected (also those of a selection changed since)
        let wait = self.exact;
        let mut done = false;
        for (k, s) in self.geo_sets.iter_mut() {
            let GeoState::Pending(rx) = &s.state else { continue };
            let r = if wait && *k == key {
                rx.recv().map_err(|_| "USD reading interrupted".to_string())
            } else {
                match rx.try_recv() {
                    Ok(r) => Ok(r),
                    Err(mpsc::TryRecvError::Empty) => continue,
                    Err(mpsc::TryRecvError::Disconnected) => Err("USD reading interrupted".to_string()),
                }
            };
            s.state = match r.and_then(|r| r) {
                Ok((m, w)) => GeoState::Ready(Arc::new(m), Arc::new(w)),
                Err(e) => GeoState::Failed(e),
            };
            done = true;
        }
        if done {
            // at most 3 selections kept in memory (the least recently used go first)
            loop {
                let ready: Vec<(u64, u64)> = self.geo_sets.iter().filter(|(k, s)| **k != key && matches!(s.state, GeoState::Ready(..))).map(|(k, s)| (*k, s.used)).collect();
                if ready.len() < 3 {
                    break;
                }
                let old = ready.iter().min_by_key(|r| r.1).unwrap().0;
                self.geo_sets.remove(&old);
            }
        }
        let s = self.geo_sets.get_mut(&key).unwrap();
        s.used = tick;
        match &s.state {
            GeoState::Ready(m, w) => {
                let r = (m.clone(), w.clone());
                self.geo_last.insert(base, key);
                Ok(GeoMesh { mesh: Some(r), pending: false })
            }
            GeoState::Failed(e) => Err(e.clone()),
            GeoState::Pending(_) => {
                let last = self.geo_last.get(&base).and_then(|k| self.geo_sets.get_mut(k));
                let mesh = match last {
                    Some(GeoSet { state: GeoState::Ready(m, w), used }) => {
                        *used = tick;
                        Some((m.clone(), w.clone()))
                    }
                    _ => None,
                };
                Ok(GeoMesh { mesh, pending: true })
            }
        }
    }

    /// What is seen at pixel `px` (y down) of a w × h view through `cam`, in the scene arriving
    /// at `scene`: the nearest card or mesh (a mesh with its prim and that prim's world box,
    /// its eight corners). Meshes not read yet are not seen.
    pub fn pick_3d(&mut self, scene: usize, cam: &Cam, size: (u32, u32), px: [f64; 2]) -> Option<Pick3d> {
        let ki = warp::inv(&cam.k(size.0, size.1))?;
        let q = warp::apply(&ki, px);
        let o = apply4(&cam.world, [0.0; 3]);
        let a = apply4(&cam.world, [q[0], q[1], -1.0]);
        let d = [a[0] - o[0], a[1] - o[1], a[2] - o[2]];
        let (cards, meshes) = scene_objects(&self.graph, &self.sources, scene);
        let mut best: Option<(f64, Pick3d)> = None;
        for c in &cards {
            let k = c.corners();
            for tri in [[k[0], k[1], k[2]], [k[0], k[2], k[3]]] {
                if let Some(t) = ray_tri(o, d, tri) {
                    if best.as_ref().is_none_or(|b| t < b.0) {
                        best = Some((t, Pick3d { node: c.node, prim: None, corners: None }));
                    }
                }
            }
        }
        let f = self.graph.frame;
        for m in &meshes {
            let Ok(GeoMesh { mesh: Some((bvh, _)), .. }) = self.geo_mesh(&m.params, f) else { continue };
            let Some(wi) = inv4(&m.world) else { continue };
            let (lo, la) = (apply4(&wi, o), apply4(&wi, a));
            let ld = [la[0] - lo[0], la[1] - lo[1], la[2] - lo[2]];
            // the same ray in object space: its parameter t is the same
            let Some((prim, t)) = bvh.ray_prim(lo, ld) else { continue };
            if best.as_ref().is_some_and(|b| t >= b.0) {
                continue;
            }
            let corners = prim.and_then(|p| bvh.prim_bounds(p)).map(|(mn, mx)| {
                let mut c = [[0.0; 3]; 8];
                for (i, v) in c.iter_mut().enumerate() {
                    let p = [if i & 1 == 0 { mn[0] } else { mx[0] }, if i & 2 == 0 { mn[1] } else { mx[1] }, if i & 4 == 0 { mn[2] } else { mx[2] }];
                    *v = apply4(&m.world, p.map(|x| x as f64));
                }
                c
            });
            best = Some((t, Pick3d { node: m.node, prim: prim.map(str::to_string), corners }));
        }
        best.map(|b| b.1)
    }

    /// Points framing the scene arriving at `scene` (3D view, F): the corners of its cards and
    /// of the boxes around its meshes and point clouds already read.
    pub fn scene_frame_points(&mut self, scene: usize) -> Vec<[f64; 3]> {
        let (cards, meshes, clouds) = scene_all(&self.graph, &self.sources, scene);
        let mut pts: Vec<[f64; 3]> = cards.iter().flat_map(|c| c.corners()).collect();
        for pr in &clouds {
            // scattered points: their box
            if let Some(NodeKind::ScatterPoints(sp)) = self.graph.get(pr.node).map(|n| &n.kind) {
                pts.extend(sp.corners().iter().map(|c| apply4(&pr.world, *c)));
                continue;
            }
            if let Some((lo, hi)) = self.point_cloud_read(pr.node).and_then(|c| c.bounds()) {
                for k in 0..8 {
                    let c = [if k & 1 == 0 { lo[0] } else { hi[0] }, if k & 2 == 0 { lo[1] } else { hi[1] }, if k & 4 == 0 { lo[2] } else { hi[2] }];
                    pts.push(apply4(&pr.world, [c[0] as f64, c[1] as f64, c[2] as f64]));
                }
            }
        }
        let f = self.graph.frame;
        for m in &meshes {
            if let Ok(GeoMesh { mesh: Some((b, _)), .. }) = self.geo_mesh(&m.params, f) {
                let (lo, hi) = b.bounds();
                for k in 0..8 {
                    let c = [if k & 1 == 0 { lo[0] } else { hi[0] }, if k & 2 == 0 { lo[1] } else { hi[1] }, if k & 4 == 0 { lo[2] } else { hi[2] }];
                    pts.push(apply4(&m.world, [c[0] as f64, c[1] as f64, c[2] as f64]));
                }
            }
        }
        pts
    }

    /// ReadGeo state for its panel: triangle count when read, None while reading.
    pub fn readgeo_info(&mut self, gp: &ReadGeoParams) -> Result<Option<usize>, String> {
        let f = self.graph.frame;
        let g = self.geo_mesh(gp, f)?;
        Ok(if g.pending { None } else { g.mesh.map(|(m, _)| m.tri_count()) })
    }

    /// A ReadGeo read is in progress (the display must be relaunched).
    pub fn readgeo_busy(&self) -> bool {
        self.geo_sets.values().any(|s| matches!(s.state, GeoState::Pending(_)))
    }

    /// Forgets the meshes read (they are read again from the files).
    pub fn readgeo_forget(&mut self) {
        self.geo_sets.clear();
        self.geo_last.clear();
        crate::geo_load::forget_parts();
    }

    /// Render3D: the cards of the "scene" input seen by the "cam" input, over "bg".
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render3d_eval(&mut self, rp: &Render3DParams, inputs: &[Option<usize>], layer: &str, out_size: (u32, u32), level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let bg = inputs.first().copied().flatten();
        let cam = inputs.get(2).copied().flatten().and_then(|c| camera_of(&self.graph, c));
        let pass = r3_pass(layer).unwrap_or(0);
        let scene = inputs.get(1).copied().flatten();
        let cam_node = inputs.get(2).copied().flatten();
        let f = self.graph.frame;
        let at = |e: &Engine, t: f64| -> R3Sample {
            let Some(s) = scene else { return R3Sample::default() };
            if t == f as f64 {
                let (cards, meshes, points) = scene_all(&e.graph, &e.sources, s);
                return R3Sample { time: t, cards, meshes, points, cam, lights: scene_lights(&e.graph, s) };
            }
            // the graph's animation at instant t
            let mut g = e.graph.clone();
            g.apply_anim(t as f32);
            g.frame = t.floor() as i32;
            let (cards, meshes, points) = scene_all(&g, &e.sources, s);
            R3Sample { time: t, cards, meshes, points, cam: cam_node.and_then(|c| camera_at_t(&g, c, t)), lights: scene_lights(&g, s) }
        };
        let motion = (pass == 4).then(|| R3Motion { next: at(self, f as f64 + 1.0), prev: at(self, f as f64 - 1.0) });
        let samples: Vec<R3Sample> = if pass == 0 && rp.motion_samples > 1 {
            // instants spread over the shutter (centre of each slice)
            let n = rp.motion_samples.min(64);
            (0..n).map(|k| at(self, f as f64 + rp.shutter_start() as f64 + rp.shutter as f64 * (k as f64 + 0.5) / n as f64)).collect()
        } else {
            vec![at(self, f as f64)]
        };
        self.render3d_core(rp, bg, &samples, pass, motion.as_ref(), out_size, level, tiles, key_of)
    }

    /// The viewer's 3D view: the scene arriving at `scene` seen by a free camera, w × h at full
    /// resolution, over black (cached like any node, keyed by the scene and the camera).
    pub fn eval_view3d(&mut self, scene: Option<usize>, cam: &Cam, size: (u32, u32), tiles: &[TileCoord]) -> Vec<TileRef> {
        let mut h = blake3::Hasher::new();
        h.update(b"view3d");
        h.update(&scene.and_then(|s| self.graph.get(s)).map(|n| n.hash).unwrap_or(0).to_le_bytes());
        h.update(&self.graph.frame.to_le_bytes());
        h.update(&size.0.to_le_bytes());
        h.update(&size.1.to_le_bytes());
        for v in flat4(&cam.world).iter().chain([cam.focal, cam.haperture, cam.vaperture, cam.near, cam.far].iter()) {
            h.update(&v.to_le_bytes());
        }
        let hash = u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap());
        let key_of = |t: TileCoord| TileKey { hash, level: 0, tx: t.tx, ty: t.ty, part: 0 };
        if self.view3d_tiles.0 != hash {
            for k in std::mem::take(&mut self.view3d_tiles.1) {
                if let Some(&s) = self.cache.get(&k) {
                    self.release(s);
                }
            }
            self.view3d_tiles.0 = hash;
        }
        let mut out = vec![NO_TILE; tiles.len()];
        let mut missing = Vec::new();
        for (i, t) in tiles.iter().enumerate() {
            match self.lookup(key_of(*t), false) {
                Some(r) => out[i] = r,
                None => missing.push(i),
            }
        }
        if missing.is_empty() {
            return out;
        }
        let miss: Vec<TileCoord> = missing.iter().map(|&i| tiles[i]).collect();
        let (cards, meshes, points) = scene.map(|s| scene_all(&self.graph, &self.sources, s)).unwrap_or_default();
        let smp = R3Sample { time: self.graph.frame as f64, cards, meshes, points, cam: Some(*cam), lights: Vec::new() };
        let refs = self.render3d_core(&Render3DParams::default(), None, &[smp], 0, None, size, 0, &miss, &key_of);
        // a pending mesh renders under another key (see render3d_core): both are freed
        self.view3d_tiles.1.extend(miss.iter().flat_map(|&t| [key_of(t), TileKey { hash: hash ^ 0x9E37_79B9_7F4A_7C15, ..key_of(t) }]));
        for (i, r) in missing.into_iter().zip(refs) {
            out[i] = r;
        }
        out
    }

    /// Cards of `scene` seen by `cam` over `bg`, output w × h at `level`. Each card's texture
    /// (its image, or the image projected on it) is read at the pyramid level that matches its
    /// size on screen (its most magnified part).
    /// Render3D tiles: the scene at one or more instants (`samples`: one, or several over the
    /// shutter for motion blur, averaged), over "bg". `pass`: 0 the image (rgba), else a data
    /// pass (R3_PASSES, float tiles, first sample only); the motion pass needs `motion`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render3d_core(&mut self, rp: &Render3DParams, bg: Option<usize>, samples: &[R3Sample], pass: u32, motion: Option<&R3Motion>, out_size: (u32, u32), level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let mut out = vec![NO_TILE; tiles.len()];
        // point clouds: read (their input read back) before anything else is computed, then
        // splatted once, at the middle instant (the frame itself, unless the shutter is not
        // centred), for every instant; the points sized in scene units at each instant of the
        // image, moved by their velocity (points3d.rs)
        let at_frame = samples.get(samples.len() / 2).or(samples.first());
        let how = crate::points3d::SplatPass { pass, inverse_depth: rp.depth_style == "inverse", next: motion.and_then(|m| m.next.cam), prev: motion.and_then(|m| m.prev.cam) };
        let frame = self.graph.frame as f64;
        let instants: Vec<(Cam, f64)> = if pass == 0 && samples.len() > 1 { samples.iter().filter_map(|s| Some((s.cam?, s.time - frame))).collect() } else { Vec::new() };
        let pts = match at_frame {
            Some(smp) if !smp.points.is_empty() => self.r3_points(&smp.points, smp.cam.as_ref(), &instants, how, out_size, level, tiles, key_of),
            _ => vec![None; tiles.len()],
        };
        let bgs = match bg.filter(|_| pass == 0) {
            Some(b) => self.eval(b, RGBA, level, tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        let (lw, lh) = level_size(out_size.0, out_size.1, level);
        let n = if pass == 0 { samples.len().clamp(1, 64) } else { 1 };
        let mut pending = false;
        let mut subs = Vec::with_capacity(n);
        for smp in samples.iter().take(n) {
            let (b, p) = self.r3_block(rp, smp, pass, motion, out_size, level, tiles);
            pending |= p;
            subs.push(b);
        }
        if subs.is_empty() {
            subs.push(self.r3_block(rp, &R3Sample::default(), pass, None, out_size, level, tiles).0);
        }
        // while a mesh is being read, nothing is stored under the node's keys
        let key_of = |t: TileCoord| {
            let mut k = key_of(t);
            if pending {
                k.hash ^= 0x9E37_79B9_7F4A_7C15;
            }
            k
        };
        // table of the instants: [count, offset of each block], then the blocks
        let mut blk = vec![subs.len() as u32];
        let mut off = 1 + subs.len();
        for b in &subs {
            blk.push(off as u32);
            off += b.len();
        }
        for b in &subs {
            blk.extend_from_slice(b);
        }
        let Some(boff) = self.push_aux(&blk) else { return out };
        let mut jobs = Vec::with_capacity(tiles.len());
        for (i, tc) in tiles.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*tc), pass > 0) else { continue };
            let mut j = Job::new(r[0], level, *tc, lw, lh, [0.0; 16]);
            j.a[4] = bgs[i][0];
            // the points' nearest fragment: value a[5] / b[5] (float), depth a[6]
            if let Some(p) = pts[i] {
                j.a[5] = p[0];
                j.b[5] = p[1];
                j.a[6] = p[2];
            }
            j.pad2 = boff;
            j.pad3 = r[1];
            jobs.push(j);
            out[i] = r;
        }
        self.dispatch(Kernel::Render3D, &jobs);
        out
    }

    /// Kernel block of one instant: header, card records, mesh records, then their tables;
    /// and whether a mesh is still being read.
    #[allow(clippy::too_many_arguments)]
    fn r3_block(&mut self, rp: &Render3DParams, smp: &R3Sample, pass: u32, motion: Option<&R3Motion>, out_size: (u32, u32), level: u32, tiles: &[TileCoord]) -> (Vec<u32>, bool) {
        let (w, h) = out_size;
        let s = (1u32 << level) as f64;
        let filter = crate::warp::filter_id(&rp.filter);
        let t = TILE as f64;
        let sc = |k: f64| -> M3 { [[k, 0.0, 0.0], [0.0, k, 0.0], [0.0, 0.0, 1.0]] };
        // per card: record, texture tile table, occluders
        let mut recs: Vec<([u32; R3_CARD], Vec<u32>, Vec<u32>)> = Vec::new();
        let (cards, meshes, cam) = (&smp.cards, &smp.meshes, smp.cam);
        if let Some(cam) = cam {
            for (ci, c) in cards.iter().enumerate() {
                // card local → output pixels at this level (w = depth)
                let Some(pr) = plane_to(&c.world, &cam, w, h) else { continue };
                let pr = warp::mul(&sc(1.0 / s), &pr);
                let Some(pri) = warp::inv(&pr) else { continue };
                // texture: the card's own image (its pixels) or the projector's image
                let (tex_node, tex_size, tex_from_local) = match &c.proj {
                    Some(p) => match plane_to(&c.world, &p.cam, p.size.0, p.size.1) {
                        Some(m) => (p.image, p.size, m),
                        None => continue,
                    },
                    None => match warp::inv(&c.local()) {
                        Some(m) => (c.image, c.size, m),
                        None => continue,
                    },
                };
                let mut hi = warp::mul(&warp::mul(&sc(1.0 / s), &tex_from_local), &pri);
                // smallest footprint of an output pixel on the texture (texture pixels at this level)
                let mut fmin = f64::MAX;
                for tc in tiles {
                    for iy in 0..=2 {
                        for ix in 0..=2 {
                            let (x, y) = (tc.tx as f64 * t + t * ix as f64 / 2.0, tc.ty as f64 * t + t * iy as f64 / 2.0);
                            let wh = hi[2][0] * x + hi[2][1] * y + hi[2][2];
                            if wh <= 0.0 {
                                continue;
                            }
                            let u = (hi[0][0] * x + hi[0][1] * y + hi[0][2]) / wh;
                            let v = (hi[1][0] * x + hi[1][1] * y + hi[1][2]) / wh;
                            let a = ((hi[0][0] - u * hi[2][0]) / wh).hypot((hi[1][0] - v * hi[2][0]) / wh);
                            let b = ((hi[0][1] - u * hi[2][1]) / wh).hypot((hi[1][1] - v * hi[2][1]) / wh);
                            fmin = fmin.min(a.min(b));
                        }
                    }
                }
                // texture read lower in the pyramid when it is seen smaller than its pixels
                let mut tex_level = level;
                if tex_node.is_some() && fmin.is_finite() {
                    let maxl = level_count(tex_size.0, tex_size.1).saturating_sub(1);
                    while tex_level < maxl && fmin / (1u32 << (tex_level - level + 1)) as f64 >= 1.0 {
                        tex_level += 1;
                    }
                }
                let kt = (1u32 << (tex_level - level)) as f64;
                hi = warp::mul(&sc(1.0 / kt), &hi);
                let (iw, ih) = match tex_node {
                    Some(_) => level_size(tex_size.0, tex_size.1, tex_level),
                    None => (1, 1),
                };
                // texture tiles read: source positions of a 5 × 5 grid per output tile
                let (mut x0, mut y0, mut x1, mut y1, mut sx) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN, 1.0f64);
                for tc in tiles {
                    for iy in 0..=4 {
                        for ix in 0..=4 {
                            let (x, y) = (tc.tx as f64 * t + t * ix as f64 / 4.0, tc.ty as f64 * t + t * iy as f64 / 4.0);
                            let wh = hi[2][0] * x + hi[2][1] * y + hi[2][2];
                            if wh <= 0.0 {
                                continue;
                            }
                            let u = (hi[0][0] * x + hi[0][1] * y + hi[0][2]) / wh;
                            let v = (hi[1][0] * x + hi[1][1] * y + hi[1][2]) / wh;
                            let a = ((hi[0][0] - u * hi[2][0]) / wh).abs().max(((hi[0][1] - u * hi[2][1]) / wh).abs());
                            let b = ((hi[1][0] - v * hi[2][0]) / wh).abs().max(((hi[1][1] - v * hi[2][1]) / wh).abs());
                            sx = sx.max(a.max(b).min(32.0));
                            x0 = x0.min(u);
                            x1 = x1.max(u);
                            y0 = y0.min(v);
                            y1 = y1.max(v);
                        }
                    }
                }
                let mut table = vec![0u32, 0, 0, 0];
                if let (Some(tn), true) = (tex_node.filter(|_| pass == 0), x0 <= x1) {
                    let mg = 3.0 * sx + 2.0;
                    let (gx, gy) = tile_grid(iw, ih);
                    let cl = |v: f64, n: u32| ((v / t).floor() as i64).clamp(0, n as i64 - 1) as u32;
                    if !(x1 + mg < 0.0 || y1 + mg < 0.0 || x0 - mg >= iw as f64 || y0 - mg >= ih as f64) {
                        let need: Vec<TileCoord> = (cl(y0 - mg, gy)..=cl(y1 + mg, gy)).flat_map(|ty| (cl(x0 - mg, gx)..=cl(x1 + mg, gx)).map(move |tx| TileCoord { tx, ty })).collect();
                        let ins = self.eval(tn, RGBA, tex_level, &need);
                        let map: HashMap<TileCoord, TileRef> = need.iter().copied().zip(ins).collect();
                        let (ox, oy) = (need.iter().map(|t| t.tx).min().unwrap(), need.iter().map(|t| t.ty).min().unwrap());
                        let (ex, ey) = (need.iter().map(|t| t.tx).max().unwrap() + 1, need.iter().map(|t| t.ty).max().unwrap() + 1);
                        table = vec![ox, oy, ex - ox, ey - oy];
                        for ty in oy..ey {
                            for tx in ox..ex {
                                table.push(map.get(&TileCoord { tx, ty }).map_or(NONE, |r| r[0]));
                            }
                        }
                    }
                }
                // coverage: output → unit square of the card, depth row on the unit square
                let Some(unit_inv) = warp::inv(&c.unit()) else { continue };
                let hcov = warp::mul(&unit_inv, &pri);
                let drow = warp::mul(&pr, &c.unit())[2];
                // occlusion of a projection: projector pixel (texture, this level) → unit square
                // of each card with its depth from the projector; the card itself first
                let mut occ = Vec::new();
                let mut n_occ = 0u32;
                if let Some(p) = c.proj.as_ref().filter(|p| p.occlusion) {
                    let order = std::iter::once(ci).chain((0..cards.len()).filter(|&k| k != ci));
                    for k in order {
                        let o = &cards[k];
                        let Some(pk) = plane_to(&o.world, &p.cam, p.size.0, p.size.1) else { continue };
                        let pk = warp::mul(&sc(1.0 / (s * kt)), &warp::mul(&pk, &o.unit()));
                        let Some(g) = warp::inv(&pk) else { continue };
                        push_m3(&mut occ, &g);
                        for x in pk[2] {
                            occ.push((x as f32).to_bits());
                        }
                        n_occ += 1;
                    }
                }
                let mut rec = [0u32; R3_CARD];
                let mut v = Vec::with_capacity(21);
                push_m3(&mut v, &hi);
                push_m3(&mut v, &hcov);
                for x in drow {
                    v.push((x as f32).to_bits());
                }
                rec[..21].copy_from_slice(&v);
                rec[21] = iw;
                rec[22] = ih;
                let mut flags = tex_node.is_none() as u32;
                if let Some(p) = &c.proj {
                    flags |= 8; // projection: behind the projector, nothing
                    if p.crop {
                        flags |= 2;
                    }
                    if p.occlusion && n_occ > 0 {
                        flags |= 4;
                    }
                }
                rec[24] = flags;
                rec[26] = n_occ;
                // projector position in the world (meshes in the way of a projection)
                if let Some(p) = &c.proj {
                    for k in 0..3 {
                        rec[63 + k] = (p.cam.world[k][3] as f32).to_bits();
                    }
                }
                // for the passes: unit square (s right, t down) → world, origin and axes
                let a = c.aspect();
                let o = apply4(&c.world, [-0.5, a / 2.0, 0.0]);
                let ax = |d: [f64; 3]| [0, 1, 2].map(|i| c.world[i][0] * d[0] + c.world[i][1] * d[1] + c.world[i][2] * d[2]);
                for (k, x) in o.iter().chain(ax([1.0, 0.0, 0.0]).iter()).chain(ax([0.0, -a, 0.0]).iter()).enumerate() {
                    rec[27 + k] = (*x as f32).to_bits();
                }
                // motion pass: unit square → full-resolution pixels now, at the next and previous
                // frames (the same card of the scene there, else still)
                if let Some(mo) = motion {
                    let at = |ci: Option<&CardInst>, cm: Option<Cam>| ci.zip(cm).and_then(|(k, cm)| plane_to(&k.world, &cm, w, h).map(|m| warp::mul(&m, &k.unit())));
                    let now = at(Some(c), Some(cam));
                    for (base, m) in [(36, at(mo.next.cards.get(ci), mo.next.cam).or(now)), (45, at(mo.prev.cards.get(ci), mo.prev.cam).or(now)), (54, now)] {
                        if let Some(m) = m {
                            let mut v = Vec::new();
                            push_m3(&mut v, &m);
                            rec[base..base + 9].copy_from_slice(&v);
                        }
                    }
                }
                recs.push((rec, table, occ));
            }
        }
        // meshes: ray traced (their data in the geo buffer, kept from one frame to the next)
        let mut pending = false;
        let mut mrecs: Vec<([u32; R3_MESH], Vec<u32>)> = Vec::new();
        if let Some(cam) = cam {
            let frame = self.graph.frame;
            let mut found = Vec::new();
            for (mi, mr) in meshes.iter().enumerate().take(8) {
                match self.geo_mesh(&mr.params, frame) {
                    Ok(g) => {
                        pending |= g.pending;
                        self.scene_read(mr.node, None);
                        if let Some((_, words)) = g.mesh {
                            found.push(((mi, mr), words));
                        }
                    }
                    // left out of the picture: a render must say so (`missing_inputs`)
                    Err(_) => {
                        let why = self.readgeo_error(&mr.params);
                        self.scene_read(mr.node, why);
                    }
                }
            }
            let words: Vec<Arc<Vec<u32>>> = found.iter().map(|f| f.1.clone()).collect();
            let offs = self.geo_upload(&words).unwrap_or_default();
            for (((mi, mr), _), mb) in found.into_iter().zip(offs) {
                let (Some(wi), Some(_)) = (inv4(&mr.world), inv4(&cam.world)) else { continue };
                let m = mul4(&wi, &cam.world);
                let k = warp::mul(&sc(1.0 / s), &cam.k(w, h));
                // texture: the image at the level matching its size against the output
                let (tex_node, tex_size, tex_cam) = match &mr.proj {
                    Some(p) => (p.image, p.size, Some(p.cam)),
                    None => (mr.image, mr.size, None),
                };
                let ratio = (tex_size.0 as f64 / w.max(1) as f64).max(tex_size.1 as f64 / h.max(1) as f64);
                let mut tex_level = level + if ratio > 1.0 { ratio.log2().floor() as u32 } else { 0 };
                tex_level = tex_level.min(level_count(tex_size.0, tex_size.1).saturating_sub(1));
                let (iw, ih) = match tex_node {
                    Some(_) => level_size(tex_size.0, tex_size.1, tex_level),
                    None => (1, 1),
                };
                let mut table = vec![0u32, 0, 0, 0];
                if let Some(tn) = tex_node.filter(|_| pass == 0) {
                    let (gx, gy) = tile_grid(iw, ih);
                    let need: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
                    let ins = self.eval(tn, RGBA, tex_level, &need);
                    table = vec![0, 0, gx, gy];
                    table.extend(ins.iter().map(|r| r[0]));
                }
                let f = |v: f64| (v as f32).to_bits();
                let mut rec = [0u32; R3_MESH];
                for i in 0..3 {
                    for j in 0..4 {
                        rec[i * 4 + j] = f(m[i][j]);
                    }
                }
                rec[12] = f(k[0][0]);
                rec[13] = f(k[0][2]);
                rec[14] = f(k[1][1]);
                rec[15] = f(k[1][2]);
                rec[16] = mb;
                rec[18] = iw;
                rec[19] = ih;
                let mut flags = tex_node.is_none() as u32;
                if let (Some(p), Some(pc)) = (&mr.proj, tex_cam) {
                    flags = (flags & !1) | 8 | if p.crop { 2 } else { 0 } | if p.occlusion { 4 } else { 0 };
                    if tex_node.is_none() {
                        flags |= 1;
                    }
                    // object → projector pixels at the texture level: K · rows (X, Y, −Z) of view · world
                    if let Some(pv) = inv4(&pc.world) {
                        let vm = mul4(&pv, &mr.world);
                        let kp = warp::mul(&sc(1.0 / (1u32 << tex_level) as f64), &pc.k(p.size.0, p.size.1));
                        let rows = [vm[0], vm[1], [-vm[2][0], -vm[2][1], -vm[2][2], -vm[2][3]]];
                        for i in 0..3 {
                            for j in 0..4 {
                                rec[21 + i * 4 + j] = f((0..3).map(|q| kp[i][q] * rows[q][j]).sum());
                            }
                        }
                        let po = apply4(&wi, apply4(&pc.world, [0.0; 3]));
                        rec[33] = f(po[0]);
                        rec[34] = f(po[1]);
                        rec[35] = f(po[2]);
                    }
                }
                rec[20] = flags;
                // for the passes: object → world, and its normal matrix (inverse transpose)
                for i in 0..3 {
                    for j in 0..4 {
                        rec[36 + i * 4 + j] = f(mr.world[i][j]);
                    }
                }
                let l3 = [[wi[0][0], wi[0][1], wi[0][2]], [wi[1][0], wi[1][1], wi[1][2]], [wi[2][0], wi[2][1], wi[2][2]]];
                for i in 0..3 {
                    for j in 0..3 {
                        rec[48 + i * 3 + j] = f(l3[j][i]);
                    }
                }
                // world → object (shadow rays of the other objects' projections)
                for i in 0..3 {
                    for j in 0..4 {
                        rec[96 + i * 4 + j] = f(wi[i][j]);
                    }
                }
                // motion pass: object → full-resolution pixels now, next and previous frames
                if let Some(mo) = motion {
                    let now = obj_to_pixels(&mr.world, &cam, w, h);
                    let next = mo.next.meshes.get(mi).zip(mo.next.cam).and_then(|(m, c)| obj_to_pixels(&m.world, &c, w, h)).or(now);
                    let prev = mo.prev.meshes.get(mi).zip(mo.prev.cam).and_then(|(m, c)| obj_to_pixels(&m.world, &c, w, h)).or(now);
                    for (base, m) in [(57, now), (69, next), (81, prev)] {
                        if let Some(m) = m {
                            for i in 0..3 {
                                for j in 0..4 {
                                    rec[base + i * 4 + j] = f(m[i][j]);
                                }
                            }
                        }
                    }
                }
                mrecs.push((rec, table));
            }
        }
        // block: header, records, then the tables and occluder lists (offsets from the block)
        let mut blk = vec![0u32; R3_HDR];
        blk[0] = recs.len().min(16) as u32;
        recs.truncate(16);
        blk[1] = rp.antialiasing.clamp(1, 8);
        blk[2] = filter;
        // meshes cost a ray per sample: lighter while working, full in an exact render
        blk[7] = if self.exact { blk[1] } else { blk[1].min(2) };
        // passes: the surface at the pixel centre (one sample)
        if pass > 0 {
            blk[1] = 1;
            blk[7] = 1;
        }
        if let Some(cam) = cam {
            for k in 0..3 {
                blk[8 + k] = (cam.world[k][3] as f32).to_bits();
            }
        }
        blk[11] = pass;
        blk[12] = (rp.depth_style == "inverse") as u32;
        if let Some(cam) = cam {
            blk[3] = (cam.near as f32).to_bits();
            blk[4] = (cam.far as f32).to_bits();
        }
        let mut off = R3_HDR + recs.len() * R3_CARD;
        for (rec, tb, oc) in recs.iter_mut() {
            rec[23] = off as u32;
            off += tb.len();
            rec[25] = off as u32;
            off += oc.len();
        }
        for (rec, _, _) in &recs {
            blk.extend_from_slice(rec);
        }
        for (_, tb, oc) in &recs {
            blk.extend_from_slice(tb);
            blk.extend_from_slice(oc);
        }
        // mesh records, then their texture tables
        blk[5] = mrecs.len() as u32;
        blk[6] = blk.len() as u32;
        let mut moff = blk.len() + mrecs.len() * R3_MESH;
        for (rec, tb) in mrecs.iter_mut() {
            rec[17] = moff as u32;
            moff += tb.len();
        }
        for (rec, _) in &mrecs {
            blk.extend_from_slice(rec);
        }
        for (_, tb) in &mrecs {
            blk.extend_from_slice(tb);
        }
        // lights (rgba only): header 13 their offset, 14 their count, 15 the ambient light;
        // 16 words each: kind, colour, position, direction, cone cosines, falloff, shadows
        if pass == 0 && rp.lighting && !smp.lights.is_empty() {
            blk[13] = blk.len() as u32;
            blk[14] = smp.lights.len().min(8) as u32;
            blk[15] = rp.ambient.to_bits();
            for l in smp.lights.iter().take(8) {
                let kind = match l.kind {
                    crate::LightType::Directional => 0u32,
                    crate::LightType::Point => 1,
                    crate::LightType::Spot => 2,
                };
                blk.push(kind);
                blk.extend(l.color.iter().map(|c| c.to_bits()));
                blk.extend(l.pos.iter().chain(l.dir.iter()).map(|v| (*v as f32).to_bits()));
                blk.extend([l.cos_outer, l.cos_inner, l.falloff_ref].map(f32::to_bits));
                blk.push(rp.shadows as u32);
                blk.extend([0, 0]);
            }
        }
        (blk, pending)
    }
}

// ------------------------------------------------------------------ imports --

const USD_CAMERA_PY: &str = include_str!("usd_camera.py");

/// Runs the USD camera script (`list` or `read`), returns its JSON output.
pub(crate) fn usd_camera_run(args: &[&str]) -> Result<serde_json::Value, String> {
    let py = crate::install::python().ok_or(crate::install::PYTHON_MISSING)?;
    let dir = adam_core::platform::cache_dir().join("usd");
    let _ = std::fs::create_dir_all(&dir);
    // one script per version (two readings at once never write the same file)
    let script = dir.join(format!("usd_camera_{}.py", &blake3::hash(USD_CAMERA_PY.as_bytes()).to_hex()[..8]));
    if !script.is_file() {
        let tmp = script.with_extension(format!("{}.tmp", std::process::id()));
        std::fs::write(&tmp, USD_CAMERA_PY).map_err(|e| e.to_string())?;
        let _ = std::fs::rename(&tmp, &script);
    }
    let mut cmd = crate::install::python_command(&py);
    cmd.arg(&script).args(args);
    let out = cmd.output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("USD reading failed").to_string());
    }
    serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())
}

/// Cameras of a USD scene (prim paths) and its frame range.
pub fn usd_cameras(path: &str) -> Result<(Vec<String>, i32, i32), String> {
    let v = usd_camera_run(&["list", &crate::paths::resolve(path, None)])?;
    let cams = v["cameras"].as_array().map(|a| a.iter().filter_map(|c| c.as_str().map(String::from)).collect()).unwrap_or_default();
    Ok((cams, v["start"].as_f64().unwrap_or(1.0).round() as i32, v["end"].as_f64().unwrap_or(1.0).round() as i32))
}

/// Meshes of a USD scene (prim paths, proxies, up axis), listed once per version of the file.
pub fn usd_meshes(path: &str) -> Result<Arc<crate::geo_load::MeshList>, String> {
    crate::geo_load::mesh_list(&crate::paths::resolve(path, None))
}

/// Samples of a USD camera (one per frame when animated).
pub fn usd_camera_samples(path: &str, prim: &str) -> Result<BTreeMap<i32, CamSample>, String> {
    usd_samples_of(&usd_camera_run(&["read", &crate::paths::resolve(path, None), prim])?)
}

/// The samples of the script's `read` answer. A value it does not give reads as 0: an older
/// script's answer (no f-stop, no focus distance) gives an unknown lens, as USD's own 0 does.
fn usd_samples_of(v: &serde_json::Value) -> Result<BTreeMap<i32, CamSample>, String> {
    let mut out = BTreeMap::new();
    for s in v["samples"].as_array().ok_or("no samples")? {
        let g = |k: &str| s[k].as_f64().unwrap_or(0.0);
        let mut world = [0.0; 16];
        for (i, x) in s["world"].as_array().ok_or("no matrix")?.iter().enumerate().take(16) {
            world[i] = x.as_f64().unwrap_or(0.0);
        }
        out.insert(
            g("frame").round() as i32,
            CamSample {
                world,
                focal: g("focal"),
                haperture: g("haperture"),
                vaperture: g("vaperture"),
                hoffset: g("hoffset"),
                voffset: g("voffset"),
                near: g("near"),
                far: g("far"),
                fstop: g("fstop").max(0.0),
                focus_distance: g("focus_distance").max(0.0),
            },
        );
    }
    if out.is_empty() {
        return Err("no samples".into());
    }
    Ok(out)
}

/// Samples of a .chan file: `frame tx ty tz rx ry rz [vertical field of view]` per line,
/// rotations in degrees applied in `order`; the film size, f-stop and focus distance come from the
/// current settings.
pub fn chan_samples(text: &str, order: &str, base: &CameraParams) -> Result<BTreeMap<i32, CamSample>, String> {
    let mut out = BTreeMap::new();
    for (n, line) in text.lines().enumerate() {
        let v: Vec<f64> = line.split_whitespace().filter_map(|w| w.parse().ok()).collect();
        if v.is_empty() {
            continue;
        }
        if v.len() < 7 {
            return Err(format!("line {}: 7 values expected", n + 1));
        }
        let world = trs([v[1] as f32, v[2] as f32, v[3] as f32], [v[4] as f32, v[5] as f32, v[6] as f32], [1.0; 3], 1.0, order, [0.0; 3]);
        let mut focal = base.focal as f64;
        if v.len() >= 8 && v[7] > 0.0 && v[7] < 180.0 {
            focal = base.vaperture as f64 / 2.0 / (v[7].to_radians() / 2.0).tan();
        }
        // (no lens columns: the aperture and focus distance come from the settings, as the film size)
        out.insert(
            v[0].round() as i32,
            CamSample {
                world: flat4(&world),
                focal,
                haperture: base.haperture as f64,
                vaperture: base.vaperture as f64,
                hoffset: base.hoffset as f64,
                voffset: base.voffset as f64,
                near: base.near as f64,
                far: base.far as f64,
                fstop: base.fstop as f64,
                focus_distance: base.focus_distance as f64,
            },
        );
    }
    if out.is_empty() {
        return Err("empty file".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pivot that is not a number, or infinite, gives no inverse: NaN compared below the
    /// threshold as false, and the "inverse" came back full of NaN.
    #[test]
    fn a_matrix_that_is_not_finite_has_no_inverse() {
        assert_eq!(inv4(&IDENT4), Some(IDENT4));
        for (i, j, v) in [(0, 0, f64::NAN), (1, 1, f64::INFINITY), (0, 3, f64::INFINITY), (2, 1, f64::NAN)] {
            let mut m = IDENT4;
            m[i][j] = v;
            assert_eq!(inv4(&m), None, "[{i}][{j}] = {v}");
        }
        // finite numbers whose inverse is not (1e154 · 1e200)
        let m = [[1.0, 1e154, 0.0, 0.0], [0.0, 1.0, 0.0, 1e200], [0.0, 0.0, 1.0, 1e150], [0.0, 0.0, 0.0, 1.0]];
        assert_eq!(inv4(&m), None);
    }

    /// A camera with a focal length or an aperture of 0 (or not a number) projects through finite
    /// numbers, held at 0.01 as the camera tracker's are: a division by zero made the whole render
    /// NaN.
    #[test]
    fn a_camera_with_no_focal_or_aperture_projects_finitely() {
        for (focal, hap, vap) in [(0.0, 24.576, 18.672), (50.0, 0.0, 0.0), (f64::NAN, 24.576, 18.672), (50.0, f64::NAN, -1.0)] {
            for vertical_fit in [false, true] {
                let cam = Cam { focal, haperture: hap, vaperture: vap, vertical_fit, ..CameraParams::default().at(1) };
                let k = cam.k(1920, 1080);
                assert!(k.iter().flatten().all(|v| v.is_finite()), "{focal} {hap} {vap} {vertical_fit}: {k:?}");
            }
        }
    }

    /// Between two camera samples a quarter turn apart, the camera halfway turns by half (45°),
    /// keeps its axes at right angles and of unit length, and moves halfway: the matrices were
    /// mixed number by number, which shrank the camera (by 0.71 at 90°, to nothing at 180°).
    #[test]
    fn a_camera_between_two_samples_turns_and_moves_halfway() {
        let a = mul4(&translate4([0.0, 1.0, 0.0]), &rot4(1, 0.0));
        let b = mul4(&translate4([4.0, 1.0, -2.0]), &rot4(1, 90.0));
        let mut samples = BTreeMap::new();
        samples.insert(1, CamSample { world: flat4(&a), ..Default::default() });
        samples.insert(3, CamSample { world: flat4(&b), ..Default::default() });
        let mid = unflat4(&sample_at(&samples, 2).world);
        let want = mul4(&translate4([2.0, 1.0, -1.0]), &rot4(1, 45.0));
        for (m, how) in [(mid, "sample_at"), (interp_cam(&a, &b, 0.5), "interp_cam")] {
            for i in 0..4 {
                for j in 0..4 {
                    assert!((m[i][j] - want[i][j]).abs() < 1e-9, "{how} [{i}][{j}]: {} for {}", m[i][j], want[i][j]);
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    let d: f64 = (0..3).map(|k| m[k][i] * m[k][j]).sum();
                    assert!((d - if i == j { 1.0 } else { 0.0 }).abs() < 1e-9, "{how}: axes {i} {j}: {d}");
                }
            }
        }
        // half a turn: still a whole camera, turned by 90°
        let c = rot4(1, 180.0);
        let m = interp_cam(&IDENT4, &c, 0.5);
        let d: f64 = (0..3).map(|k| m[k][0] * m[k][0]).sum();
        assert!((d - 1.0).abs() < 1e-9, "{m:?}");
        // a scaled camera keeps its scale
        let mut s = IDENT4;
        s[0][0] = 2.0;
        let m = interp_cam(&s, &mul4(&rot4(1, 90.0), &s), 0.5);
        let len: f64 = (0..3).map(|k| m[k][0] * m[k][0]).sum::<f64>().sqrt();
        assert!((len - 2.0).abs() < 1e-9, "{len}");
        // the ends are the samples themselves
        assert_eq!(interp_cam(&a, &b, 0.0), a);
    }

    /// Camera samples written in single precision (axes off square by about 1e-5) still turn
    /// whole, through a rotation made square again: they were mixed number by number, which
    /// shrank the camera halfway.
    #[test]
    fn a_camera_from_single_precision_samples_turns_whole() {
        let f32ish = |m: M4, e: f64| {
            let mut m = m.map(|r| r.map(|v| v as f32 as f64));
            m[0][1] += e;
            m[2][0] -= e;
            m
        };
        let (a, b) = (f32ish(rot4(1, 0.0), 2e-5), f32ish(rot4(1, 90.0), -3e-5));
        let m = interp_cam(&a, &b, 0.5);
        let want = rot4(1, 45.0);
        for i in 0..3 {
            for j in 0..3 {
                assert!((m[i][j] - want[i][j]).abs() < 1e-3, "[{i}][{j}]: {} for {}", m[i][j], want[i][j]);
            }
        }
    }

    /// Between a mirrored sample and one that is not, the camera is mixed number by number:
    /// turning one into the other went through a first axis of length 0 at a rotation of its own.
    #[test]
    fn a_camera_between_a_mirrored_sample_and_a_plain_one_is_mixed() {
        let mut mirror = IDENT4;
        mirror[0][0] = -1.0;
        let (a, b) = (rot4(1, 10.0), mul4(&rot4(1, 90.0), &mirror));
        let m = interp_cam(&a, &b, 0.25);
        for i in 0..4 {
            for j in 0..4 {
                let want = a[i][j] + (b[i][j] - a[i][j]) * 0.25;
                assert!((m[i][j] - want).abs() < 1e-12, "[{i}][{j}]: {} for {want}", m[i][j]);
            }
        }
    }

    #[test]
    fn carte_face_camera_remplit_l_image() {
        // camera at z = 1 looking down −z, focal = aperture (half field of view: tan = 0.5):
        // the 1-unit card at z = 0 fills the width exactly
        let cp = CameraParams { translate: [0.0, 0.0, 1.0], focal: 24.576, ..Default::default() };
        let cam = cp.at(1);
        let card = CardInst { node: 0, world: IDENT4, image: Some(0), size: (1000, 500), proj: None };
        let p = card.to_screen(&cam, 1000, 500).unwrap();
        for (q, e) in [([0.0, 0.0], [0.0, 0.0]), ([1000.0, 500.0], [1000.0, 500.0]), ([250.0, 125.0], [250.0, 125.0])] {
            let r = warp::apply(&p, q);
            assert!((r[0] - e[0]).abs() < 1e-9 && (r[1] - e[1]).abs() < 1e-9, "{r:?}");
        }
        // depth: 1 everywhere on the card
        let w = p[2][0] * 300.0 + p[2][1] * 200.0 + p[2][2];
        assert!((w - 1.0).abs() < 1e-12);
    }

    #[test]
    fn projection_et_decomposition() {
        let cp = CameraParams { translate: [3.0, 2.0, 10.0], rotate: [-10.0, 15.0, 5.0], ..Default::default() };
        let cam = cp.at(1);
        // a point straight ahead projects to the image centre
        let ahead = apply4(&cam.world, [0.0, 0.0, -7.0]);
        let (p, d) = cam.project(ahead, 1920, 1080).unwrap();
        assert!((p[0] - 960.0).abs() < 1e-9 && (p[1] - 540.0).abs() < 1e-9 && (d - 7.0).abs() < 1e-9);
        let (t, r) = decompose(&cam.world, "ZXY");
        assert!(t == cp.translate && r.iter().zip(cp.rotate).all(|(a, b)| (a - b).abs() < 1e-3), "{t:?} {r:?}");
    }

    #[test]
    fn chan() {
        let base = CameraParams::default();
        let s = chan_samples("1 0 0 5 0 0 0 30\n2 1 0 5 0 90 0 30\n", "ZXY", &base).unwrap();
        assert_eq!(s.len(), 2);
        let w = unflat4(&s[&2].world);
        // rotated 90° around y: its z axis points to +x (it looks down −x)
        let z = [w[0][2], w[1][2], w[2][2]];
        assert!((z[0] - 1.0).abs() < 1e-9, "{z:?}");
        let fov = 2.0 * (base.vaperture as f64 / 2.0 / s[&1].focal).atan();
        assert!((fov.to_degrees() - 30.0).abs() < 1e-9);
    }

    /// The USD script's samples carry the f-stop and focus distance; an older script's answer
    /// (without them) reads as an unknown lens (0), as USD's own default.
    #[test]
    fn usd_samples_read_the_lens() {
        let world: Vec<f64> = flat4(&IDENT4).to_vec();
        let base = serde_json::json!({"world": world, "focal": 35.0, "haperture": 36.0, "vaperture": 24.0, "hoffset": 0.0, "voffset": 0.0, "near": 0.1, "far": 1000.0});
        let mut a = base.clone();
        a["frame"] = 1.into();
        a["fstop"] = 2.8.into();
        a["focus_distance"] = 3.0.into();
        let mut b = a.clone();
        b["frame"] = 2.into();
        b["focus_distance"] = 6.0.into();
        let s = usd_samples_of(&serde_json::json!({"samples": [a, b]})).unwrap();
        assert_eq!((s[&1].fstop, s[&1].focus_distance, s[&2].focus_distance), (2.8, 3.0, 6.0));
        assert_eq!(s[&1].focal, 35.0);
        let mut old = base;
        old["frame"] = 1.into();
        let s = usd_samples_of(&serde_json::json!({"samples": [old]})).unwrap();
        assert_eq!((s[&1].fstop, s[&1].focus_distance), (0.0, 0.0));
        // a scene saved before: its samples and camera settings without them
        let saved: CamSample = serde_json::from_str(r#"{"focal": 35.0, "near": 0.1}"#).unwrap();
        assert_eq!((saved.focal, saved.fstop, saved.focus_distance), (35.0, 0.0, 0.0));
        let cp: CameraParams = serde_json::from_str(r#"{"focal": 35.0}"#).unwrap();
        assert_eq!((cp.fstop, cp.focus_distance), (0.0, 0.0));
    }

    /// Between two samples the focus distance blends; an unknown f-stop (0) is not blended with a
    /// known one (half of f/4 is no f-stop the file gave): the nearer sample's is taken.
    #[test]
    fn lens_samples_between_frames() {
        let mut cp = CameraParams { use_file: true, ..Default::default() };
        cp.samples.insert(1, CamSample { fstop: 0.0, focus_distance: 2.0, ..Default::default() });
        cp.samples.insert(5, CamSample { fstop: 4.0, focus_distance: 10.0, ..Default::default() });
        let at = |cp: &CameraParams, f| {
            let c = cp.at(f);
            (c.fstop, c.focus_distance)
        };
        assert_eq!(at(&cp, 1), (0.0, 2.0));
        assert_eq!(at(&cp, 2), (0.0, 4.0));
        assert_eq!(at(&cp, 3), (4.0, 6.0));
        assert_eq!(at(&cp, 5), (4.0, 10.0));
        // from the settings when the file is not used
        cp.use_file = false;
        (cp.fstop, cp.focus_distance) = (1.4, 7.5);
        assert_eq!(at(&cp, 3), (1.4f32 as f64, 7.5));
    }
}
