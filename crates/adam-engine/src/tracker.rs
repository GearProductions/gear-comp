//! Tracker node: 2D point tracks (pattern + search area), tracked frame by frame, and the
//! transform they give (match-move or stabilize), rendered through the Transform path.
//!
//! Coordinates: track positions are full-resolution pixels, y up, origin bottom left (like the
//! Transform settings). Internally the image is read y down (engine).
//!
//! Tracking a frame: the reference pattern (read at the track's key frame, bilinear, so at the
//! exact sub-pixel position) is searched around the predicted position by normalized
//! cross-correlation at whole-pixel offsets, then refined by Gauss-Newton (translation, plus gain
//! and bias when `adjust_luminance` is on). Error = 1 − normalized correlation at the result.
//!
//! With a learned guide (`PointGuide`, the interface's model), the search starts where the guide
//! sees the point instead of where its speed leads, a point the guide sees hidden gets no
//! sample on that frame, and a track that fails is not stopped: it comes back on the frames
//! where the guide sees it again and the pattern matches.

use crate::vectorblur::vb_raw;
use crate::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct TrackSample {
    /// Full-resolution pixels, y up.
    pub pos: [f32; 2],
    /// 1 − normalized correlation with the reference pattern (0 = perfect).
    pub error: f32,
    /// Key frame: set by hand, its pattern is a reference for tracking.
    pub key: bool,
}

impl Default for TrackSample {
    fn default() -> Self {
        TrackSample { pos: [0.0; 2], error: 0.0, key: false }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Track {
    pub name: String,
    pub enabled: bool,
    /// Used for the translation, rotation, scale of the output transform.
    pub use_t: bool,
    pub use_r: bool,
    pub use_s: bool,
    /// Half sizes (pixels) of the pattern and of the search area around the track position.
    pub pattern: [f32; 2],
    pub search: [f32; 2],
    pub samples: BTreeMap<i32, TrackSample>,
}

/// Largest pattern and search half sizes (pixels) a track is tracked with: the interface's own
/// limits. Far past them a frame's search allocates gigabytes or scans for minutes (measured on
/// a 256-pixel image: two frames take 7 s with a search half size of 5 000, do not end in 2
/// minutes with 50 000 or with a pattern half size of 2 000, and a pattern of 1e9 aborts on its
/// allocation), so a track set larger (a scene edited by hand) is left out of a run and its node
/// says why.
pub const PATTERN_MAX: f32 = 200.0;
pub const SEARCH_MAX: f32 = 500.0;

impl Default for Track {
    fn default() -> Self {
        Track { name: "track1".into(), enabled: true, use_t: true, use_r: false, use_s: false, pattern: [15.0, 15.0], search: [35.0, 35.0], samples: BTreeMap::new() }
    }
}

impl Track {
    /// A new track named `name`, its pattern and search area sized for a `w` × `h` plate: the
    /// defaults suit 2K, a larger plate gets them in proportion (up to 4 times), so that the
    /// pattern still covers a detail and the search area still covers a frame's motion.
    pub fn sized_for(name: String, w: u32, h: u32) -> Track {
        let k = (w.max(h) as f32 / 2048.0).clamp(1.0, 4.0);
        let d = Track::default();
        Track { name, pattern: [(d.pattern[0] * k).round(), (d.pattern[1] * k).round()], search: [(d.search[0] * k).round(), (d.search[1] * k).round()], ..d }
    }

    /// Why the track cannot be tracked: a pattern or search half size past the largest one
    /// (PATTERN_MAX, SEARCH_MAX), or not a number. None when its sizes are fine.
    pub fn size_problem(&self) -> Option<String> {
        let past = |v: [f32; 2], max: f32| v.iter().any(|x| x.is_nan() || *x > max);
        let what = if past(self.pattern, PATTERN_MAX) {
            format!("pattern half size {} × {} px past the largest, {PATTERN_MAX}", self.pattern[0], self.pattern[1])
        } else if past(self.search, SEARCH_MAX) {
            format!("search half size {} × {} px past the largest, {SEARCH_MAX}", self.search[0], self.search[1])
        } else {
            return None;
        };
        Some(format!("{}: {what}: the track is not tracked", self.name))
    }

    /// First and last frames holding a sample.
    pub fn span(&self) -> Option<(i32, i32)> {
        Some((*self.samples.keys().next()?, *self.samples.keys().next_back()?))
    }

    /// `f` lies within the frames the track was placed or tracked on (its position there is
    /// known or interpolated, not held).
    pub fn covers(&self, f: i32) -> bool {
        self.span().is_some_and(|(a, b)| a <= f && f <= b)
    }

    /// Position at `f`: the sample, else linear between the surrounding samples, else the
    /// nearest one (held).
    pub fn pos_at(&self, f: i32) -> Option<[f32; 2]> {
        if let Some(s) = self.samples.get(&f) {
            return Some(s.pos);
        }
        let before = self.samples.range(..f).next_back();
        let after = self.samples.range(f + 1..).next();
        match (before, after) {
            (Some((fa, a)), Some((fb, b))) => {
                let t = (f - fa) as f32 / (fb - fa) as f32;
                Some([a.pos[0] + (b.pos[0] - a.pos[0]) * t, a.pos[1] + (b.pos[1] - a.pos[1]) * t])
            }
            (Some((_, a)), None) => Some(a.pos),
            (None, Some((_, b))) => Some(b.pos),
            (None, None) => None,
        }
    }

    /// Key frame used as reference when tracking from `f` in direction `dir` (the nearest key at
    /// or behind `f`; else the nearest sample at or behind; else any sample).
    pub fn ref_frame(&self, f: i32, dir: i32) -> Option<i32> {
        let behind: Vec<(&i32, &TrackSample)> = if dir >= 0 { self.samples.range(..=f).rev().collect() } else { self.samples.range(f..).collect() };
        behind.iter().find(|(_, s)| s.key).or(behind.first()).map(|(k, _)| **k).or_else(|| self.samples.keys().next().copied())
    }

    /// Removes the samples after (`dir` > 0) or before (`dir` < 0) frame `f`, or all of them
    /// (`dir` = 0); key frames are kept.
    pub fn clear_dir(&mut self, f: i32, dir: i32) {
        self.samples.retain(|k, s| s.key || (dir > 0 && *k <= f) || (dir < 0 && *k >= f));
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct TrackerParams {
    pub tracks: Vec<Track>,
    /// "none", "matchmove", "stabilize".
    pub mode: String,
    pub reference_frame: i32,
    /// Tracking stops on a track when its error goes above this.
    pub error_max: f32,
    /// Tolerates brightness / contrast changes of the pattern (gain and bias solved).
    pub adjust_luminance: bool,
    /// Takes a new reference pattern every N tracked frames (0 = only at key frames).
    pub grab_every: u32,
    /// Starts the search where the track's speed predicts it.
    pub predict: bool,
    /// Learned guide: the model (adam-track's MODELS) the interface follows the tracks with,
    /// "" for none. Used only when that model is installed.
    pub guide: String,
    /// Deformations of the pattern followed besides the translation (WARP_TYPES).
    pub warp: String,
    pub filter: String,
    pub black_outside: bool,
    /// Motion blur of the match-move / stabilisation (see warp::TransformParams).
    pub motion_samples: u32,
    pub shutter: f32,
    pub shutter_mode: String,
    pub shutter_offset: f32,
}

impl Default for TrackerParams {
    fn default() -> Self {
        TrackerParams {
            tracks: Vec::new(),
            mode: "none".into(),
            reference_frame: 1,
            error_max: 0.2,
            adjust_luminance: true,
            grab_every: 0,
            predict: true,
            guide: DEFAULT_GUIDE.into(),
            warp: "translate".into(),
            filter: "Cubic".into(),
            black_outside: true,
            motion_samples: 1,
            shutter: 0.5,
            shutter_mode: "centred".into(),
            shutter_offset: -0.25,
        }
    }
}

impl TrackerParams {
    /// Name for a new track (track1, track2…).
    pub fn new_track_name(&self) -> String {
        (1..).map(|i| format!("track{i}")).find(|n| !self.tracks.iter().any(|t| t.name == *n)).unwrap()
    }

    /// The transform at frame `f` relative to the reference frame: (translate, rotate in degrees,
    /// uniform scale, centre), y up. None when no enabled track gives a translation.
    ///
    /// The tracks that count are the best placed ones (`TrackerParams::rank`): a track placed
    /// but never tracked, or tracked over another part of the shot, holds a still position that
    /// would pull the motion towards none, so it counts only when no better track is there.
    pub fn motion(&self, f: i32) -> Option<([f32; 2], f32, f32, [f32; 2])> {
        let r = self.reference_frame;
        let usable = |t: &&Track| t.enabled && !t.samples.is_empty();
        let best = self.tracks.iter().filter(usable).filter(|t| t.use_t).map(|t| Self::rank(t, r, f)).max()?;
        let pairs = |sel: fn(&Track) -> bool| -> Vec<([f64; 2], [f64; 2])> {
            self.tracks
                .iter()
                .filter(usable)
                .filter(|t| sel(t) && Self::rank(t, r, f) >= best)
                .filter_map(|t| Some((t.pos_at(r)?, t.pos_at(f)?)))
                .map(|(a, b)| ([a[0] as f64, a[1] as f64], [b[0] as f64, b[1] as f64]))
                .collect()
        };
        let tp = pairs(|t| t.use_t);
        if tp.is_empty() {
            return None;
        }
        let n = tp.len() as f64;
        let c = [tp.iter().map(|p| p.0[0]).sum::<f64>() / n, tp.iter().map(|p| p.0[1]).sum::<f64>() / n];
        let d = [tp.iter().map(|p| p.1[0] - p.0[0]).sum::<f64>() / n, tp.iter().map(|p| p.1[1] - p.0[1]).sum::<f64>() / n];
        // rotation and scale: similarity fitted on the tracks marked R or S (two or more)
        let rs = pairs(|t| t.use_r || t.use_s);
        let (mut rot, mut sc) = (0.0f64, 1.0f64);
        if rs.len() >= 2 {
            let m = rs.len() as f64;
            let ca = [rs.iter().map(|p| p.0[0]).sum::<f64>() / m, rs.iter().map(|p| p.0[1]).sum::<f64>() / m];
            let cb = [rs.iter().map(|p| p.1[0]).sum::<f64>() / m, rs.iter().map(|p| p.1[1]).sum::<f64>() / m];
            let (mut dot, mut cross, mut aa, mut bb) = (0.0, 0.0, 0.0, 0.0);
            for (a, b) in &rs {
                let (ax, ay, bx, by) = (a[0] - ca[0], a[1] - ca[1], b[0] - cb[0], b[1] - cb[1]);
                dot += ax * bx + ay * by;
                cross += ax * by - ay * bx;
                aa += ax * ax + ay * ay;
                bb += bx * bx + by * by;
            }
            if aa > 1e-9 {
                if self.tracks.iter().any(|t| t.enabled && t.use_r) {
                    rot = cross.atan2(dot).to_degrees();
                }
                if self.tracks.iter().any(|t| t.enabled && t.use_s) {
                    sc = (bb / aa).sqrt();
                }
            }
        }
        Some(([d[0] as f32, d[1] as f32], rot as f32, sc as f32, [c[0] as f32, c[1] as f32]))
    }

    /// How well track `t` knows its motion from the reference frame `r` to frame `f`: 2 when it
    /// covers both (tracked there, or between two samples), 1 when it was tracked through `r`
    /// and holds its last position at `f` (past its end: the transform stays where tracking
    /// ended), 0 otherwise (placed but never tracked, or tracked over another part of the shot).
    fn rank(t: &Track, r: i32, f: i32) -> u8 {
        if t.covers(r) && t.covers(f) {
            2
        } else if t.covers(r) && t.samples.len() > 1 {
            1
        } else {
            0
        }
    }

    /// Transform applied by the node at frame `f` (identity when the mode is "none").
    pub fn transform_at(&self, f: i32) -> TransformParams {
        let base = TransformParams { filter: self.filter.clone(), black_outside: self.black_outside, ..Default::default() };
        let Some((d, rot, sc, c)) = self.motion(f) else { return base };
        match self.mode.as_str() {
            "matchmove" => TransformParams { translate: d, rotate: rot, scale: [sc, sc], center: Some(c), ..base },
            // inverse of x' = c + d + R S (x − c): centre c + d, translate −d, rotate −θ, scale 1/s
            "stabilize" => TransformParams { translate: [-d[0], -d[1]], rotate: -rot, scale: [1.0 / sc.max(1e-6); 2], center: Some([c[0] + d[0], c[1] + d[1]]), ..base },
            _ => base,
        }
    }

    /// The output changes from frame to frame.
    pub fn animated(&self) -> bool {
        self.mode != "none" && self.tracks.iter().any(|t| t.enabled && !t.samples.is_empty())
    }

    /// Frames holding a sample on at least one of the given tracks (sorted).
    fn frames_of(tracks: &[&Track]) -> Vec<i32> {
        let mut v: Vec<i32> = tracks.iter().flat_map(|t| t.samples.keys().copied()).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Export as a Transform (baked: one linear key per tracked frame). `mode`: "matchmove" or
    /// "stabilize". None when no enabled track has samples.
    pub fn bake_transform(&self, mode: &str) -> Option<(TransformParams, Keys)> {
        let tracks: Vec<&Track> = self.tracks.iter().filter(|t| t.enabled && t.use_t && !t.samples.is_empty()).collect();
        let frames = Self::frames_of(&tracks);
        if frames.is_empty() {
            return None;
        }
        let tp = TrackerParams { mode: mode.into(), ..self.clone() };
        let keys = bake(&frames, |f| {
            let t = tp.transform_at(f);
            let c = t.center.unwrap_or([0.0; 2]);
            vec![
                ("/kind/Transform/translate/0", t.translate[0]),
                ("/kind/Transform/translate/1", t.translate[1]),
                ("/kind/Transform/rotate", t.rotate),
                ("/kind/Transform/scale/0", t.scale[0]),
                ("/kind/Transform/scale/1", t.scale[1]),
                ("/kind/Transform/center/0", c[0]),
                ("/kind/Transform/center/1", c[1]),
            ]
        });
        // values of the reference frame (the centre must exist for its keys to apply)
        Some((tp.transform_at(self.reference_frame), keys))
    }

    /// Export as a CornerPin from the first four enabled tracks: "from" = their positions at the
    /// reference frame, "to" keyed at every tracked frame (stabilize: inverted). The four points
    /// are ordered bottom left, bottom right, top right, top left (by angle around their centre).
    pub fn bake_cornerpin(&self, stabilize: bool) -> Option<(CornerPinParams, Keys)> {
        let tracks: Vec<&Track> = self.tracks.iter().filter(|t| t.enabled && !t.samples.is_empty()).take(4).collect();
        if tracks.len() < 4 {
            return None;
        }
        let r = self.reference_frame;
        let from: Vec<[f32; 2]> = tracks.iter().map(|t| t.pos_at(r)).collect::<Option<_>>()?;
        let (cx, cy) = (from.iter().map(|p| p[0]).sum::<f32>() / 4.0, from.iter().map(|p| p[1]).sum::<f32>() / 4.0);
        let mut order = [0usize, 1, 2, 3];
        // counter-clockwise from the left direction: bottom left first
        let k = |i: usize| ((from[i][1] - cy).atan2(from[i][0] - cx) + std::f32::consts::PI).rem_euclid(2.0 * std::f32::consts::PI);
        order.sort_by(|&a, &b| k(a).total_cmp(&k(b)));
        let tracks: Vec<&Track> = order.iter().map(|&i| tracks[i]).collect();
        let from: [[f32; 2]; 4] = order.map(|i| from[i]);
        let frames = Self::frames_of(&tracks);
        const PATHS: [[&str; 2]; 4] = [
            ["/kind/CornerPin/to/0/0", "/kind/CornerPin/to/0/1"],
            ["/kind/CornerPin/to/1/0", "/kind/CornerPin/to/1/1"],
            ["/kind/CornerPin/to/2/0", "/kind/CornerPin/to/2/1"],
            ["/kind/CornerPin/to/3/0", "/kind/CornerPin/to/3/1"],
        ];
        let keys = bake(&frames, |f| {
            let mut v = Vec::new();
            for (t, p) in tracks.iter().zip(PATHS) {
                let q = t.pos_at(f).unwrap_or([0.0; 2]);
                v.push((p[0], q[0]));
                v.push((p[1], q[1]));
            }
            v
        });
        let to = from;
        let cp = CornerPinParams {
            to,
            from,
            set: true,
            invert: stabilize,
            filter: self.filter.clone(),
            black_outside: self.black_outside,
            motion_samples: self.motion_samples,
            shutter: self.shutter,
            shutter_mode: self.shutter_mode.clone(),
            shutter_offset: self.shutter_offset,
        };
        Some((cp, keys))
    }
}

/// The guide model a new tracker uses (adam-track's finest).
pub const DEFAULT_GUIDE: &str = "tapnextpp_512";

/// A learned point tracker run beside the engine (the interface's model): it follows points
/// through the shot by itself and says, frame after frame, where each one is and whether it is
/// visible. The trackers search where it says and refine the position themselves.
pub trait PointGuide {
    /// Starts on the engine's current frame with these points (full resolution, y down).
    fn start(&mut self, e: &mut Engine, input: usize, points: &[[f32; 2]]) -> Result<(), String>;
    /// The engine is at the next frame: each point's position (full resolution, y down) and
    /// whether it is visible, in the order given to `start`.
    fn step(&mut self, e: &mut Engine, input: usize) -> Result<Vec<([f32; 2], bool)>, String>;
}

/// The guide's answer for one frame, kept when it fits the run (one entry per point); its
/// failure turns it off for the rest of the run and is kept in `error`.
pub(crate) fn guide_step(guide: &mut Option<Box<dyn PointGuide>>, error: &mut Option<String>, e: &mut Engine, input: usize, n: usize) -> Option<Vec<([f32; 2], bool)>> {
    match guide.as_mut()?.step(e, input) {
        Ok(v) if v.len() == n => Some(v),
        Ok(v) => {
            *error = Some(format!("the guide answered {} points, {n} expected", v.len()));
            *guide = None;
            None
        }
        Err(m) => {
            *error = Some(m);
            *guide = None;
            None
        }
    }
}

/// Key curves of an exported node, by parameter path.
pub type Keys = BTreeMap<String, crate::anim::Curve>;

/// One linear key per frame and parameter; parameters that never change get no curve.
fn bake<'a>(frames: &[i32], values: impl Fn(i32) -> Vec<(&'a str, f32)>) -> Keys {
    let mut keys = Keys::new();
    for &f in frames {
        for (path, v) in values(f) {
            keys.entry(path.to_string()).or_default().keys.push(crate::anim::Key { frame: f as f32, value: v, interp: crate::anim::Interp::Linear, ..Default::default() });
        }
    }
    keys.retain(|_, c| c.keys.iter().any(|k| (k.value - c.keys[0].value).abs() > 1e-6));
    keys
}

/// An image side as a pixel coordinate. A side past what a signed 32-bit number holds (a Crop
/// Factor or a Reformat scale typed huge) read as one became -1, and `clamp(0, -1)` stopped the
/// program at the first pixel read.
fn side(n: u32) -> i32 {
    n.min(i32::MAX as u32) as i32
}

/// Luminance of a part of the image, y down, full resolution; outside the image: 0.
pub struct Region {
    pub x0: i32,
    pub y0: i32,
    pub w: i32,
    pub h: i32,
    pub data: Vec<f32>,
}

impl Region {
    fn px(&self, x: i32, y: i32) -> f32 {
        let (lx, ly) = ((x - self.x0).clamp(0, self.w - 1), (y - self.y0).clamp(0, self.h - 1));
        self.data[(ly * self.w + lx) as usize]
    }

    /// Bilinear sample at continuous position `p` (pixel centres at i + 0.5).
    pub fn sample(&self, x: f32, y: f32) -> f32 {
        let (fx, fy) = (x - 0.5, y - 0.5);
        let (ix, iy) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - ix, fy - iy);
        let (ix, iy) = (ix as i32, iy as i32);
        let a = self.px(ix, iy) * (1.0 - tx) + self.px(ix + 1, iy) * tx;
        let b = self.px(ix, iy + 1) * (1.0 - tx) + self.px(ix + 1, iy + 1) * tx;
        a * (1.0 - ty) + b * ty
    }
}

/// Reference pattern of a track (values at whole-pixel offsets around the key position).
#[derive(Clone, Debug)]
pub struct RefPatch {
    pub hw: i32,
    pub hh: i32,
    pub values: Vec<f32>,
}

/// Shape of the pattern relative to its reference: 2 × 2 matrix [a, b, c, d] applied to the
/// offsets (y down): sample = centre + (a·dx + b·dy, c·dx + d·dy).
pub type Warp2 = [f32; 4];
pub const IDENTITY: Warp2 = [1.0, 0.0, 0.0, 1.0];

/// Warp types: which deformations of the pattern are followed besides the translation.
pub const WARP_TYPES: [&str; 5] = ["translate", "translate_rotate", "translate_scale", "translate_rotate_scale", "affine"];

pub fn warp_type_id(name: &str) -> u32 {
    WARP_TYPES.iter().position(|w| *w == name).unwrap_or(0) as u32
}

fn patch_at(img: &Region, c: [f32; 2], hw: i32, hh: i32, m: &Warp2) -> Vec<f32> {
    let mut v = Vec::with_capacity(((2 * hw + 1) * (2 * hh + 1)) as usize);
    for dy in -hh..=hh {
        for dx in -hw..=hw {
            let (ox, oy) = (dx as f32, dy as f32);
            v.push(img.sample(c[0] + m[0] * ox + m[1] * oy, c[1] + m[2] * ox + m[3] * oy));
        }
    }
    v
}

/// Normalized correlation of two patches (−1..1); 0 for a flat patch.
pub fn ncc(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len() as f64;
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
    (ab / (aa * bb).sqrt()) as f32
}

/// Rotation and scale of a similarity matrix (y down).
fn rot_scale(m: &Warp2) -> (f64, f64) {
    let s = ((m[0] * m[3] - m[1] * m[2]) as f64).abs().sqrt().max(1e-6);
    ((m[2] as f64).atan2(m[0] as f64), s)
}

fn similarity(theta: f64, s: f64) -> Warp2 {
    let (sn, cs) = theta.sin_cos();
    [(s * cs) as f32, (-s * sn) as f32, (s * sn) as f32, (s * cs) as f32]
}

impl Region {
    /// k × k box average (k even: centred on the pixel corner below-right), same size.
    pub fn box_blur(&self, k: i32) -> Region {
        let (w, h) = (self.w as usize, self.h as usize);
        // integral image
        let mut sat = vec![0f64; (w + 1) * (h + 1)];
        for y in 0..h {
            let mut row = 0f64;
            for x in 0..w {
                row += self.data[y * w + x] as f64;
                sat[(y + 1) * (w + 1) + x + 1] = sat[y * (w + 1) + x + 1] + row;
            }
        }
        let r0 = k / 2;
        let mut data = vec![0f32; w * h];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let (x0, x1) = ((x - r0).clamp(0, w as i32), (x - r0 + k).clamp(0, w as i32));
                let (y0, y1) = ((y - r0).clamp(0, h as i32), (y - r0 + k).clamp(0, h as i32));
                let n = ((x1 - x0) * (y1 - y0)).max(1) as f64;
                let at = |xx: i32, yy: i32| sat[yy as usize * (w + 1) + xx as usize];
                data[y as usize * w + x as usize] = ((at(x1, y1) - at(x0, y1) - at(x1, y0) + at(x0, y0)) / n) as f32;
            }
        }
        Region { x0: self.x0, y0: self.y0, w: self.w, h: self.h, data }
    }
}

impl RefPatch {
    /// The pattern box-averaged k × k (same grid), for the coarse search.
    fn box_blur(&self, k: i32) -> RefPatch {
        let (w, h) = (2 * self.hw + 1, 2 * self.hh + 1);
        let r0 = k / 2;
        let mut values = vec![0f32; self.values.len()];
        for y in 0..h {
            for x in 0..w {
                let (mut s, mut n) = (0f32, 0);
                for yy in (y - r0).max(0)..(y - r0 + k).min(h) {
                    for xx in (x - r0).max(0)..(x - r0 + k).min(w) {
                        s += self.values[(yy * w + xx) as usize];
                        n += 1;
                    }
                }
                values[(y * w + x) as usize] = s / n.max(1) as f32;
            }
        }
        RefPatch { hw: self.hw, hh: self.hh, values }
    }

    /// Normalized correlation with `img` at `c` through warp `m`, reading every `step` pixels
    /// of the pattern (no allocation).
    fn ncc_at(&self, img: &Region, c: [f32; 2], m: &Warp2, step: i32) -> f32 {
        let (mut sa, mut sb, mut sab, mut saa, mut sbb, mut n) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        let w = 2 * self.hw + 1;
        let mut dy = -self.hh;
        while dy <= self.hh {
            let mut dx = -self.hw;
            while dx <= self.hw {
                let a = self.values[((dy + self.hh) * w + dx + self.hw) as usize] as f64;
                let (ox, oy) = (dx as f32, dy as f32);
                let b = img.sample(c[0] + m[0] * ox + m[1] * oy, c[1] + m[2] * ox + m[3] * oy) as f64;
                sa += a;
                sb += b;
                sab += a * b;
                saa += a * a;
                sbb += b * b;
                n += 1.0;
                dx += step;
            }
            dy += step;
        }
        let cov = sab - sa * sb / n;
        let (va, vb) = (saa - sa * sa / n, sbb - sb * sb / n);
        if va < 1e-12 || vb < 1e-12 {
            return 0.0;
        }
        (cov / (va * vb).sqrt()) as f32
    }

    /// Pattern of `img` around `c` (y down), sampled through the warp `m`.
    pub fn grab(img: &Region, c: [f32; 2], half: [f32; 2], m: &Warp2) -> RefPatch {
        let (hw, hh) = (half[0].round().max(2.0) as i32, half[1].round().max(2.0) as i32);
        RefPatch { hw, hh, values: patch_at(img, c, hw, hh, m) }
    }

    /// Finds the pattern in `img` around `guess` (y down) within `search` half sizes, starting
    /// from the pattern shape `m0`. Returns the position, the error and the new shape, or None
    /// when nothing correlates. `warp`: index in WARP_TYPES.
    pub fn find(&self, img: &Region, guess: [f32; 2], search: [f32; 2], adjust_luminance: bool, warp: u32, m0: Warp2) -> Option<([f32; 2], f32, Warp2)> {
        let (sx, sy) = ((search[0] - self.hw as f32).max(1.0) as i32, (search[1] - self.hh as f32).max(1.0) as i32);
        // 1. whole-pixel offsets, current shape. A large search area is scanned coarse first
        // (step k on a k × k box-blurred image, pattern read every k pixels), then fine (step 1)
        // around the best coarse position: the cost stays bounded whatever the search size.
        let mut k = 1i32;
        while ((2 * sx + 1) * (2 * sy + 1)) as i64 / ((k * k) as i64) > 1500 && 2 * k <= (2 * self.hw.min(self.hh) + 1) / 5 {
            k *= 2;
        }
        let mut best = (f32::MIN, guess);
        // fine search areas: (half sizes, centre); several coarse candidates are kept, the fine
        // search decides (repetitive textures)
        let mut fine = vec![(sx, sy, guess)];
        if k > 1 {
            let bimg = img.box_blur(k);
            let bref = self.box_blur(k);
            let mut scores: Vec<(f32, [f32; 2])> = Vec::new();
            for oy in -sy / k..=sy / k {
                for ox in -sx / k..=sx / k {
                    let c = [guess[0] + (ox * k) as f32, guess[1] + (oy * k) as f32];
                    scores.push((bref.ncc_at(&bimg, c, &m0, k), c));
                }
            }
            scores.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut picks: Vec<[f32; 2]> = Vec::new();
            for (_, c) in scores {
                if picks.iter().all(|q| (q[0] - c[0]).abs() > 1.5 * k as f32 || (q[1] - c[1]).abs() > 1.5 * k as f32) {
                    picks.push(c);
                }
                if picks.len() == 6 {
                    break;
                }
            }
            fine = picks.into_iter().map(|c| (k, k, c)).collect();
        }
        for (fx, fy, fc) in fine {
            for oy in -fy..=fy {
                for ox in -fx..=fx {
                    let c = [fc[0] + ox as f32, fc[1] + oy as f32];
                    if (c[0] - guess[0]).abs() > sx as f32 + 0.5 || (c[1] - guess[1]).abs() > sy as f32 + 0.5 {
                        continue;
                    }
                    let s = self.ncc_at(img, c, &m0, 1);
                    if s > best.0 {
                        best = (s, c);
                    }
                }
            }
        }
        if best.0 <= 0.0 {
            return None;
        }
        // 2. sub-pixel Gauss-Newton: translation, shape (by warp type), gain and bias
        let mut p = best.1;
        let mut m = m0;
        let (mut theta, mut sc) = rot_scale(&m0);
        if (1..=3).contains(&warp) {
            m = similarity(theta, sc);
        }
        let (mut gain, mut bias) = (1.0f64, 0.0f64);
        if adjust_luminance {
            let cur = patch_at(img, p, self.hw, self.hh, &m);
            let n = cur.len() as f64;
            let (mc, mr) = (cur.iter().map(|v| *v as f64).sum::<f64>() / n, self.values.iter().map(|v| *v as f64).sum::<f64>() / n);
            let sdc = (cur.iter().map(|v| (*v as f64 - mc).powi(2)).sum::<f64>() / n).sqrt();
            let sdr = (self.values.iter().map(|v| (*v as f64 - mr).powi(2)).sum::<f64>() / n).sqrt();
            if sdc > 1e-9 {
                gain = sdr / sdc;
                bias = mr - gain * mc;
            }
        }
        // unknowns: tx, ty, shape parameters, then gain and bias
        let nshape = match warp {
            1 | 2 => 1,
            3 => 2,
            4 => 4,
            _ => 0,
        };
        let k = 2 + nshape + if adjust_luminance { 2 } else { 0 };
        for _ in 0..30 {
            let mut h = [[0.0f64; 8]; 8];
            let mut g = [0.0f64; 8];
            let mut i = 0;
            let (sn, cs) = theta.sin_cos();
            for dy in -self.hh..=self.hh {
                for dx in -self.hw..=self.hw {
                    let (ox, oy) = (dx as f64, dy as f64);
                    let x = p[0] + m[0] * dx as f32 + m[1] * dy as f32;
                    let y = p[1] + m[2] * dx as f32 + m[3] * dy as f32;
                    let v = img.sample(x, y) as f64;
                    let ix = (img.sample(x + 0.5, y) - img.sample(x - 0.5, y)) as f64;
                    let iy = (img.sample(x, y + 0.5) - img.sample(x, y - 0.5)) as f64;
                    let r = self.values[i] as f64 - (gain * v + bias);
                    i += 1;
                    let mut j = [0.0f64; 8];
                    j[0] = gain * ix;
                    j[1] = gain * iy;
                    // derivatives of the sample position with respect to the shape parameters
                    let d_theta = [sc * (-sn * ox - cs * oy), sc * (cs * ox - sn * oy)];
                    let d_scale = [cs * ox - sn * oy, sn * ox + cs * oy];
                    let shape: [[f64; 2]; 4] = match warp {
                        1 => [d_theta, [0.0; 2], [0.0; 2], [0.0; 2]],
                        2 => [d_scale, [0.0; 2], [0.0; 2], [0.0; 2]],
                        3 => [d_theta, d_scale, [0.0; 2], [0.0; 2]],
                        4 => [[ox, 0.0], [oy, 0.0], [0.0, ox], [0.0, oy]],
                        _ => [[0.0; 2]; 4],
                    };
                    for q in 0..nshape {
                        j[2 + q] = gain * (ix * shape[q][0] + iy * shape[q][1]);
                    }
                    if adjust_luminance {
                        j[2 + nshape] = v;
                        j[3 + nshape] = 1.0;
                    }
                    for a in 0..k {
                        g[a] += j[a] * r;
                        for b in 0..k {
                            h[a][b] += j[a] * j[b];
                        }
                    }
                }
            }
            let Some(sol) = solve(&h, &g, k) else { break };
            p = [p[0] + sol[0] as f32, p[1] + sol[1] as f32];
            match warp {
                1 => theta += sol[2],
                2 => sc += sol[2],
                3 => {
                    theta += sol[2];
                    sc += sol[3];
                }
                4 => {
                    for q in 0..4 {
                        m[q] += sol[2 + q] as f32;
                    }
                }
                _ => {}
            }
            if (1..=3).contains(&warp) {
                sc = sc.clamp(0.2, 5.0);
                m = similarity(theta, sc);
            }
            if adjust_luminance {
                gain += sol[2 + nshape];
                bias += sol[3 + nshape];
            }
            if sol[0].abs() < 1e-4 && sol[1].abs() < 1e-4 && (2..2 + nshape).all(|q| sol[q].abs() < 1e-6) {
                break;
            }
        }
        // the refinement must stay inside the search area
        if (p[0] - guess[0]).abs() > search[0] || (p[1] - guess[1]).abs() > search[1] || !p[0].is_finite() || !p[1].is_finite() || m.iter().any(|v| !v.is_finite()) {
            p = best.1;
            m = m0;
        }
        let s = ncc(&self.values, &patch_at(img, p, self.hw, self.hh, &m));
        Some((p, (1.0 - s).clamp(0.0, 2.0), m))
    }
}

/// Solves the k × k system h · x = g (Gauss elimination with partial pivoting), k ≤ 8.
fn solve(h: &[[f64; 8]; 8], g: &[f64; 8], k: usize) -> Option<[f64; 8]> {
    let mut a = [[0.0f64; 9]; 8];
    for r in 0..k {
        a[r][..k].copy_from_slice(&h[r][..k]);
        a[r][8] = g[r];
    }
    for c in 0..k {
        let piv = (c..k).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))?;
        if a[piv][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, piv);
        for r in 0..k {
            if r != c {
                let f = a[r][c] / a[c][c];
                for cc in c..k {
                    a[r][cc] -= f * a[c][cc];
                }
                a[r][8] -= f * a[c][8];
            }
        }
    }
    let mut x = [0.0f64; 8];
    for r in 0..k {
        x[r] = a[r][8] / a[r][r];
    }
    Some(x)
}

impl Engine {
    /// Luminance (ACEScg weights) of node `node` at the current frame, full resolution, over the
    /// rectangle [x0, x1) × [y0, y1) (y down), clipped to the image.
    pub fn read_luma(&mut self, node: usize, x0: i32, y0: i32, x1: i32, y1: i32) -> Region {
        let (w, h) = self.graph.size(node, &self.sources);
        let (x0, y0, x1, y1) = (x0.clamp(0, side(w)), y0.clamp(0, side(h)), x1.clamp(0, side(w)), y1.clamp(0, side(h)));
        let (rw, rh) = ((x1 - x0).max(1), (y1 - y0).max(1));
        let mut data = vec![0f32; (rw * rh) as usize];
        let t = TILE as i32;
        let tiles: Vec<TileCoord> = if x1 > x0 && y1 > y0 {
            (y0 / t..=(y1 - 1) / t).flat_map(|ty| (x0 / t..=(x1 - 1) / t).map(move |tx| TileCoord { tx: tx as u32, ty: ty as u32 })).collect()
        } else {
            Vec::new()
        };
        if !tiles.is_empty() {
            self.begin_frame();
            let refs = self.eval(node, RGBA, 0, &tiles);
            self.end_frame();
            for (tc, words) in tiles.iter().zip(self.read_tiles_half(&refs)) {
                if words.is_empty() {
                    continue;
                }
                let (tx0, ty0) = (tc.tx as i32 * t, tc.ty as i32 * t);
                for y in ty0.max(y0)..(ty0 + t).min(y1) {
                    for x in tx0.max(x0)..(tx0 + t).min(x1) {
                        let v = vb_raw(false, &words, None, ((y - ty0) * t + (x - tx0)) as usize);
                        data[((y - y0) * rw + (x - x0)) as usize] = 0.272229 * v[0] + 0.674082 * v[1] + 0.0536895 * v[2];
                    }
                }
            }
        }
        Region { x0, y0, w: rw, h: rh, data }
    }

    /// Pixels (4 channels) of a layer of node `node` at the current frame, full resolution,
    /// over [x0, x1) × [y0, y1) (y down), clipped to the image; row by row from (x0, y0).
    pub fn read_pixels(&mut self, node: usize, layer: &str, x0: i32, y0: i32, x1: i32, y1: i32) -> (i32, i32, Vec<[f32; 4]>) {
        let (w, h, data, _) = self.read_pixels_with(node, layer, [x0, y0, x1, y1], false);
        (w, h, data)
    }

    /// `read_pixels`, and the number of tiles that could not be computed (their pixels stay 0);
    /// `fit`: computed in bands when the video memory runs short (`eval_fit`).
    pub fn read_pixels_with(&mut self, node: usize, layer: &str, rect: [i32; 4], fit: bool) -> (i32, i32, Vec<[f32; 4]>, usize) {
        let [x0, y0, x1, y1] = rect;
        let (w, h) = self.graph.size(node, &self.sources);
        let (x0, y0, x1, y1) = (x0.clamp(0, side(w)), y0.clamp(0, side(h)), x1.clamp(0, side(w)), y1.clamp(0, side(h)));
        let (rw, rh) = ((x1 - x0).max(0), (y1 - y0).max(0));
        let mut data = vec![[0f32; 4]; (rw * rh) as usize];
        let t = TILE as i32;
        if rw == 0 || rh == 0 {
            return (rw, rh, data, 0);
        }
        let tiles: Vec<TileCoord> = (y0 / t..=(y1 - 1) / t).flat_map(|ty| (x0 / t..=(x1 - 1) / t).map(move |tx| TileCoord { tx: tx as u32, ty: ty as u32 })).collect();
        let float = self.layer_is_float(node, layer);
        self.begin_frame();
        let refs = if fit {
            self.eval_fit(node, layer, 0, &tiles)
        } else {
            let rect = [x0 as u32, y0 as u32, x1 as u32, y1 as u32];
            self.eval_need(node, layer, 0, &tiles, Some(&vec![rect; tiles.len()]))
        };
        self.end_frame();
        let mut missing = 0;
        for (tc, r) in tiles.iter().zip(refs) {
            if r[0] == NONE {
                missing += 1;
                continue;
            }
            let words = self.read_tile(r);
            let n = SLOT_U32 as usize;
            let (d0, d1) = (&words[..n], words.get(n..2 * n));
            let (tx0, ty0) = (tc.tx as i32 * t, tc.ty as i32 * t);
            for y in ty0.max(y0)..(ty0 + t).min(y1) {
                for x in tx0.max(x0)..(tx0 + t).min(x1) {
                    data[((y - y0) * rw + (x - x0)) as usize] = vb_raw(float && d1.is_some(), d0, d1, ((y - ty0) * t + (x - tx0)) as usize);
                }
            }
        }
        (rw, rh, data, missing)
    }

    /// Region read for a track centred at `c` (y down): search area + pattern + margin.
    pub fn track_region(&mut self, input: usize, c: [f32; 2], tr: &Track) -> Region {
        let mx = (tr.search[0] + tr.pattern[0] + 4.0).ceil() as i32;
        let my = (tr.search[1] + tr.pattern[1] + 4.0).ceil() as i32;
        let (cx, cy) = (c[0].floor() as i32, c[1].floor() as i32);
        self.read_luma(input, cx - mx, cy - my, cx + mx + 1, cy + my + 1)
    }
}

/// Why a track stopped during a run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lost {
    /// Its error went above the limit (the error found).
    Error(f32),
    /// Nothing correlates in its search area.
    NotFound,
    /// The match found is far from where its motion led (pixels from the predicted position):
    /// most often another detail that looks like it (a repeated texture, an occlusion).
    Jump(f32),
    /// A planar surface whose outline changed area too much in one frame (the ratio of the
    /// new area to the last), or turned over: the fit took hold of something else.
    Deformed(f32),
}

/// A track that stopped: its name, the frame it could not be tracked on, why.
#[derive(Clone, Debug, PartialEq)]
pub struct LostTrack {
    pub name: String,
    pub frame: i32,
    pub why: Lost,
}

/// A tracking run advanced one frame at a time by the interface (point or planar tracker).
pub trait StepRun {
    fn node(&self) -> usize;
    /// Last tracked frame.
    fn frame(&self) -> i32;
    fn dir(&self) -> i32;
    /// Tracks `frame() + dir()` (the engine must already be there); false when lost.
    fn step(&mut self, e: &mut Engine) -> bool;
    /// The tracks that stopped so far, in order.
    fn lost(&self) -> Vec<LostTrack> {
        Vec::new()
    }
    /// With a guide: the frames each track got no position on (hidden, or no match), by name.
    fn gaps(&self) -> Vec<(String, u32)> {
        Vec::new()
    }
    /// Whether the run follows a guide, and why the guide stopped when it did.
    fn guide(&self) -> (bool, Option<String>) {
        (false, None)
    }
    /// A Measure node's analysis (measure.rs) rather than a tracking: how many frames got a
    /// value, and the frames left without one (why). None for a tracking.
    fn analysis(&self) -> Option<(usize, Vec<(i32, String)>)> {
        None
    }
    /// Whether this is a Measure node's analysis (cheap: `analysis` copies its list).
    fn is_analysis(&self) -> bool {
        false
    }
}

impl StepRun for TrackRun {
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
        TrackRun::step(self, e)
    }
    fn lost(&self) -> Vec<LostTrack> {
        self.lost.clone()
    }
    fn gaps(&self) -> Vec<(String, u32)> {
        self.states.iter().filter(|s| s.gaps > 0).map(|s| (s.name.clone(), s.gaps)).collect()
    }
    fn guide(&self) -> (bool, Option<String>) {
        (self.guided, self.guide_error.clone())
    }
}

/// A match this far from the predicted position (pixels) stops the track: the larger of three
/// pattern half sizes and six times the distance moved on the last frame. A track that moves
/// steadily, even fast, stays well inside; a jump onto another detail that looks the same
/// (the usual false match: a repeated texture, a detail passing in front) does not.
pub fn jump_limit(pattern: [f32; 2], speed: f32) -> f32 {
    (3.0 * pattern[0].max(pattern[1])).max(6.0 * speed)
}

/// Tracking state of one track during a run (reference pattern and last positions).
#[derive(Clone, Debug)]
pub struct TrackState {
    pub track: usize,
    pub patch: RefPatch,
    /// Last two positions (y up), for the prediction.
    pub last: [f32; 2],
    pub prev: Option<[f32; 2]>,
    pub since_grab: u32,
    pub lost: bool,
    /// Current shape of the pattern relative to its reference.
    pub shape: Warp2,
    pub name: String,
    /// The guide's last position of the point (y down), and the frames since the track last
    /// got a position while the guide ran (hidden, or no match).
    pub seen: Option<[f32; 2]>,
    pub missed: u32,
    /// Frames without a position over the run.
    pub gaps: u32,
}

/// Frame-by-frame tracking of a Tracker node. The caller moves the engine to the frames
/// (`Engine::set_frame`) and calls `start` at the first frame, then `step` at each next one.
pub struct TrackRun {
    pub node: usize,
    pub dir: i32,
    pub frame: i32,
    pub states: Vec<TrackState>,
    /// The tracks that stopped, in order.
    pub lost: Vec<LostTrack>,
    guide: Option<Box<dyn PointGuide>>,
    /// The run started with a guide; why it stopped, when it did.
    pub guided: bool,
    pub guide_error: Option<String>,
}

impl TrackRun {
    /// Reference patterns of the tracks `which` of Tracker `node`: each one is read at its key
    /// frame (the engine is moved there and back to `frame`). `guide`: the learned guide to
    /// follow, started here on the tracks' positions at `frame`.
    pub fn start(e: &mut Engine, node: usize, which: &[usize], frame: i32, dir: i32, guide: Option<Box<dyn PointGuide>>) -> Option<TrackRun> {
        let input = e.graph.passthrough(node)?;
        let NodeKind::Tracker(tp) = e.graph.get(node)?.kind.clone() else { return None };
        let (_, h) = e.graph.size(input, &e.sources);
        let hf = h as f32;
        let mut states = Vec::new();
        for &ti in which {
            // sizes past the largest: left out (the node's issue says why)
            let Some(tr) = tp.tracks.get(ti).filter(|t| t.size_problem().is_none()) else { continue };
            let Some(kf) = tr.ref_frame(frame, dir) else { continue };
            let Some(kp) = tr.pos_at(kf) else { continue };
            if e.graph.frame != kf {
                e.set_frame(kf);
            }
            let c = [kp[0], hf - kp[1]];
            let img = e.track_region(input, c, tr);
            let patch = RefPatch::grab(&img, c, tr.pattern, &IDENTITY);
            let last = tr.pos_at(frame).unwrap_or(kp);
            let prev = tr.samples.get(&(frame - dir)).map(|s| s.pos);
            states.push(TrackState { track: ti, patch, last, prev, since_grab: 0, lost: false, shape: IDENTITY, name: tr.name.clone(), seen: None, missed: 0, gaps: 0 });
        }
        if e.graph.frame != frame {
            e.set_frame(frame);
        }
        // the start frame holds a sample (the key position, or the interpolated one)
        if let Some(NodeKind::Tracker(tp)) = e.graph.get_mut(node).map(|n| &mut n.kind) {
            for s in &states {
                let tr = &mut tp.tracks[s.track];
                tr.samples.entry(frame).or_insert(TrackSample { pos: s.last, error: 0.0, key: false });
            }
        }
        if states.is_empty() {
            return None;
        }
        let mut run = TrackRun { node, dir, frame, states, lost: Vec::new(), guide: None, guided: false, guide_error: None };
        if let Some(mut g) = guide {
            let pts: Vec<[f32; 2]> = run.states.iter().map(|s| [s.last[0], hf - s.last[1]]).collect();
            match g.start(e, input, &pts) {
                Ok(()) => {
                    for (s, p) in run.states.iter_mut().zip(pts) {
                        s.seen = Some(p);
                    }
                    run.guide = Some(g);
                    run.guided = true;
                }
                Err(m) => run.guide_error = Some(m),
            }
        }
        Some(run)
    }

    /// Tracks the next frame (`self.frame + dir`; the engine must already be at that frame).
    /// Returns false when every track is lost.
    pub fn step(&mut self, e: &mut Engine) -> bool {
        let f = self.frame + self.dir;
        let Some(input) = e.graph.passthrough(self.node) else { return false };
        let Some(NodeKind::Tracker(tp)) = e.graph.get(self.node).map(|n| n.kind.clone()) else { return false };
        // tracks removed under the run (an agent's revert or settings, which do not stop it as an
        // undo does): the run ends here instead of reading past the end of the list
        if self.states.iter().any(|s| s.track >= tp.tracks.len()) {
            return false;
        }
        let (_, h) = e.graph.size(input, &e.sources);
        let hf = h as f32;
        if self.guide.is_some() {
            if let Some(seen) = guide_step(&mut self.guide, &mut self.guide_error, e, input, self.states.len()) {
                return self.step_guided(e, input, &tp, f, hf, &seen);
            }
            // the guide failed: the run goes on without it, from where each track is
        }
        let mut results = Vec::new();
        for st in self.states.iter_mut().filter(|s| !s.lost) {
            let tr = &tp.tracks[st.track];
            let guess_up = match (tp.predict, st.prev) {
                (true, Some(p)) => [2.0 * st.last[0] - p[0], 2.0 * st.last[1] - p[1]],
                _ => st.last,
            };
            let guess = [guess_up[0], hf - guess_up[1]];
            let img = e.track_region(input, guess, tr);
            let speed = st.prev.map(|p| ((st.last[0] - p[0]).powi(2) + (st.last[1] - p[1]).powi(2)).sqrt()).unwrap_or(0.0);
            let found = st.patch.find(&img, guess, tr.search, tp.adjust_luminance, warp_type_id(&tp.warp), st.shape);
            let jump = found.map(|(p, _, _)| ((p[0] - guess[0]).powi(2) + (p[1] - guess[1]).powi(2)).sqrt()).unwrap_or(0.0);
            let why = match found {
                None => Some(Lost::NotFound),
                Some((_, err, _)) if err > tp.error_max => Some(Lost::Error(err)),
                _ if jump > jump_limit(tr.pattern, speed) => Some(Lost::Jump(jump)),
                _ => None,
            };
            if let Some(why) = why {
                st.lost = true;
                self.lost.push(LostTrack { name: tr.name.clone(), frame: f, why });
                continue;
            }
            match found {
                Some((p, err, shape)) => {
                    st.shape = shape;
                    let up = [p[0], hf - p[1]];
                    st.prev = Some(st.last);
                    st.last = up;
                    st.since_grab += 1;
                    if tp.grab_every > 0 && st.since_grab >= tp.grab_every {
                        st.patch = RefPatch::grab(&img, p, tr.pattern, &st.shape);
                        st.since_grab = 0;
                    }
                    results.push((st.track, TrackSample { pos: up, error: err, key: false }));
                }
                None => st.lost = true,
            }
        }
        self.store(e, f, results);
        self.frame = f;
        self.states.iter().any(|s| !s.lost)
    }

    /// The samples of frame `f` into the node (a key frame keeps its own).
    fn store(&self, e: &mut Engine, f: i32, results: Vec<(usize, TrackSample)>) {
        if let Some(NodeKind::Tracker(tp)) = e.graph.get_mut(self.node).map(|n| &mut n.kind) {
            for (ti, s) in results {
                let keep_key = tp.tracks[ti].samples.get(&f).is_some_and(|o| o.key);
                if !keep_key {
                    tp.tracks[ti].samples.insert(f, s);
                }
            }
        }
    }

    /// Frame `f` with the guide's positions `seen` (y down, visibility). Each track is searched
    /// where its last position moves with the guide's point (the guide's motion is steadier than
    /// its position), and at the guide's position itself when the two differ (after a gap, or
    /// when the track and the guide part): the better match wins. A hidden point, or no match,
    /// leaves the frame without a sample; the track goes on.
    fn step_guided(&mut self, e: &mut Engine, input: usize, tp: &TrackerParams, f: i32, hf: f32, seen: &[([f32; 2], bool)]) -> bool {
        let mut results = Vec::new();
        for (st, &(g, visible)) in self.states.iter_mut().zip(seen) {
            let tr = &tp.tracks[st.track];
            let before = st.seen.replace(g);
            if !visible {
                st.missed += 1;
                st.gaps += 1;
                continue;
            }
            let last = [st.last[0], hf - st.last[1]];
            let mut guesses = Vec::new();
            if let (Some(b), 0) = (before, st.missed) {
                guesses.push([last[0] + g[0] - b[0], last[1] + g[1] - b[1]]);
            }
            if guesses.iter().all(|q| (q[0] - g[0]).abs() > 2.0 || (q[1] - g[1]).abs() > 2.0) {
                guesses.push(g);
            }
            let speed = before.map(|b| ((g[0] - b[0]).powi(2) + (g[1] - b[1]).powi(2)).sqrt()).unwrap_or(0.0);
            let mut best: Option<([f32; 2], f32, Warp2, Region)> = None;
            for guess in guesses {
                let img = e.track_region(input, guess, tr);
                let Some((p, err, shape)) = st.patch.find(&img, guess, tr.search, tp.adjust_luminance, warp_type_id(&tp.warp), st.shape) else { continue };
                let jump = ((p[0] - guess[0]).powi(2) + (p[1] - guess[1]).powi(2)).sqrt();
                if err <= tp.error_max && jump <= jump_limit(tr.pattern, speed) && best.as_ref().is_none_or(|b| err < b.1) {
                    best = Some((p, err, shape, img));
                }
            }
            let Some((p, err, shape, img)) = best else {
                st.missed += 1;
                st.gaps += 1;
                continue;
            };
            st.shape = shape;
            let up = [p[0], hf - p[1]];
            // after a gap the speed is unknown: the prediction starts again from here
            st.prev = if st.missed == 0 { Some(st.last) } else { None };
            st.last = up;
            st.missed = 0;
            st.lost = false;
            st.since_grab += 1;
            if tp.grab_every > 0 && st.since_grab >= tp.grab_every {
                st.patch = RefPatch::grab(&img, p, tr.pattern, &st.shape);
                st.since_grab = 0;
            }
            results.push((st.track, TrackSample { pos: up, error: err, key: false }));
        }
        self.store(e, f, results);
        self.frame = f;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Smooth random-looking texture, continuous (so sub-pixel shifts are exact).
    fn tex(x: f32, y: f32) -> f32 {
        0.5 + 0.2 * (x * 0.21 + 1.3).sin() * (y * 0.17).cos() + 0.15 * ((x + y) * 0.11).sin() + 0.1 * (x * 0.05 - y * 0.31).cos()
    }

    fn region(shift: [f32; 2], gain: f32, bias: f32) -> Region {
        let (w, h) = (200, 160);
        let mut data = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                data[y * w + x] = gain * tex(x as f32 + 0.5 - shift[0], y as f32 + 0.5 - shift[1]) + bias;
            }
        }
        Region { x0: 0, y0: 0, w: w as i32, h: h as i32, data }
    }

    #[test]
    fn suivi_sous_pixel() {
        let a = region([0.0, 0.0], 1.0, 0.0);
        let rp = RefPatch::grab(&a, [100.0, 80.0], [12.0, 12.0], &IDENTITY);
        for (shift, gain, bias) in [([3.3, -2.7], 1.0, 0.0), ([-7.85, 4.4], 1.0, 0.0), ([1.25, 0.5], 1.3, -0.1)] {
            let b = region(shift, gain, bias);
            let (p, err, _) = rp.find(&b, [100.0, 80.0], [30.0, 30.0], true, 0, IDENTITY).unwrap();
            assert!((p[0] - 100.0 - shift[0]).abs() < 0.03 && (p[1] - 80.0 - shift[1]).abs() < 0.03, "{shift:?} → {p:?}");
            assert!(err < 0.01, "{err}");
        }
    }

    /// The texture turned by `deg` and scaled by `s` around (100, 80), then shifted.
    fn region_rs(shift: [f32; 2], deg: f32, s: f32) -> Region {
        let (w, h) = (200, 160);
        let (sn, cs) = deg.to_radians().sin_cos();
        let mut data = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let (u, v) = (x as f32 + 0.5 - 100.0 - shift[0], y as f32 + 0.5 - 80.0 - shift[1]);
                // inverse rotation and scale
                let (ru, rv) = ((cs * u + sn * v) / s, (-sn * u + cs * v) / s);
                data[y * w + x] = tex(ru + 100.0, rv + 80.0);
            }
        }
        Region { x0: 0, y0: 0, w: w as i32, h: h as i32, data }
    }

    #[test]
    fn export_transform_et_cornerpin() {
        // four tracks moving by a known similarity: x' = c + d + R s (x - c)
        let (c, d, th, sc) = ([500.0f32, 300.0], [12.0f32, -7.0], 0.1f32, 1.05f32);
        let pts = [[300.0f32, 150.0], [700.0, 160.0], [690.0, 450.0], [310.0, 440.0]];
        let moved = |p: [f32; 2], k: f32| {
            let (s, co) = (th * k).sin_cos();
            let z = 1.0 + (sc - 1.0) * k;
            let (x, y) = (p[0] - c[0], p[1] - c[1]);
            [c[0] + d[0] * k + z * (co * x - s * y), c[1] + d[1] * k + z * (s * x + co * y)]
        };
        let mut tp = TrackerParams::default();
        // given out of order: the export sorts them bottom left, bottom right, top right, top left
        for (i, p) in [pts[2], pts[0], pts[3], pts[1]].iter().enumerate() {
            let mut t = Track { name: format!("track{}", i + 1), use_r: true, use_s: true, ..Default::default() };
            for f in 1..=11 {
                t.samples.insert(f, TrackSample { pos: moved(*p, (f - 1) as f32 / 10.0), error: 0.0, key: f == 1 });
            }
            tp.tracks.push(t);
        }
        let (w, h) = (1000u32, 600u32);
        let (cp, keys) = tp.bake_cornerpin(false).unwrap();
        assert_eq!(cp.from, pts);
        assert_eq!(cp.to, pts);
        assert_eq!(keys.len(), 8);
        assert_eq!(keys["/kind/CornerPin/to/2/0"].keys.len(), 11);
        // frame 11 applied: the corner pin maps each point onto its tracked position
        let mut at11 = cp.clone();
        for (i, p) in pts.iter().enumerate() {
            at11.to[i] = [keys[&format!("/kind/CornerPin/to/{i}/0")].eval(11.0), keys[&format!("/kind/CornerPin/to/{i}/1")].eval(11.0)];
            let b = moved(*p, 1.0);
            assert!((at11.to[i][0] - b[0]).abs() < 1e-3 && (at11.to[i][1] - b[1]).abs() < 1e-3);
        }
        let m = at11.matrix(w, h).unwrap();
        for p in pts {
            let a = crate::warp::apply(&m, [p[0] as f64, p[1] as f64]);
            let b = moved(p, 1.0);
            assert!((a[0] as f32 - b[0]).abs() < 0.01 && (a[1] as f32 - b[1]).abs() < 0.01, "{a:?} {b:?}");
        }
        // stabilize: the inverse brings frame 11 back onto the reference
        let mut st = at11.clone();
        st.invert = true;
        let m = st.matrix(w, h).unwrap();
        let a = crate::warp::apply(&m, { let b = moved(pts[1], 1.0); [b[0] as f64, b[1] as f64] });
        assert!((a[0] as f32 - pts[1][0]).abs() < 0.01 && (a[1] as f32 - pts[1][1]).abs() < 0.01, "{a:?}");
        // Transform: the keyed values at frame 11 give the same motion (similarity)
        for (mode, fwd) in [("matchmove", true), ("stabilize", false)] {
            let (t0, keys) = tp.bake_transform(mode).unwrap();
            let mut v = serde_json::json!({ "kind": { "Transform": serde_json::to_value(&t0).unwrap() } });
            for (path, c) in &keys {
                assert!(crate::anim::set_path(&mut v, path, c.eval(11.0)), "{path}");
            }
            let t: TransformParams = serde_json::from_value(v["kind"]["Transform"].clone()).unwrap();
            let m = crate::warp::transform_matrix(&t, w, h);
            for p in pts {
                let (src, dst) = if fwd { (p, moved(p, 1.0)) } else { (moved(p, 1.0), p) };
                let a = crate::warp::apply(&m, [src[0] as f64, src[1] as f64]);
                assert!((a[0] as f32 - dst[0]).abs() < 0.02 && (a[1] as f32 - dst[1]).abs() < 0.02, "{mode} {a:?} {dst:?}");
            }
        }
    }

    #[test]
    fn piste_jamais_suivie_ignoree() {
        // track1 tracked from 1 to 10, 2 px a frame to the right; track2 placed at frame 1 only;
        // track3 tracked over frames 20 to 30 only
        let mut tp = TrackerParams { mode: "matchmove".into(), reference_frame: 1, ..Default::default() };
        let mut t1 = Track::default();
        for f in 1..=10 {
            t1.samples.insert(f, TrackSample { pos: [100.0 + 2.0 * (f - 1) as f32, 50.0], ..Default::default() });
        }
        let mut t2 = Track { name: "track2".into(), ..Default::default() };
        t2.samples.insert(1, TrackSample { pos: [300.0, 80.0], key: true, ..Default::default() });
        let mut t3 = Track { name: "track3".into(), ..Default::default() };
        for f in 20..=30 {
            t3.samples.insert(f, TrackSample { pos: [500.0, 90.0 + f as f32], ..Default::default() });
        }
        tp.tracks = vec![t1, t2, t3];
        let (d, ..) = tp.motion(10).unwrap();
        assert!((d[0] - 18.0).abs() < 1e-4 && d[1].abs() < 1e-4, "{d:?}");
        // past the end of track1, the motion holds where it ended
        let (d, ..) = tp.motion(25).unwrap();
        assert!((d[0] - 18.0).abs() < 1e-4 && d[1].abs() < 1e-4, "{d:?}");
        // with only the placed track, it is used as before (no motion)
        tp.tracks.truncate(2);
        tp.tracks.remove(0);
        assert_eq!(tp.motion(10).unwrap().0, [0.0, 0.0]);
    }

    #[test]
    fn taille_selon_la_plaque() {
        let t = Track::sized_for("a".into(), 1920, 1080);
        assert_eq!((t.pattern, t.search), ([15.0, 15.0], [35.0, 35.0]));
        let t = Track::sized_for("a".into(), 7680, 4096);
        assert_eq!((t.pattern, t.search), ([56.0, 56.0], [131.0, 131.0]));
        // the 180 px jump of a track moving 3 px a frame stops it, a steady fast move does not
        assert!(180.0 > jump_limit([15.0, 15.0], 3.0));
        assert!(150.0 < jump_limit([15.0, 15.0], 30.0));
    }

    #[test]
    fn grande_zone_de_recherche() {
        let a = region([0.0, 0.0], 1.0, 0.0);
        let rp = RefPatch::grab(&a, [100.0, 80.0], [12.0, 12.0], &IDENTITY);
        let b = region([-41.3, 22.6], 1.0, 0.0);
        let t0 = std::time::Instant::now();
        let (p, err, _) = rp.find(&b, [100.0, 80.0], [90.0, 75.0], true, 0, IDENTITY).unwrap();
        assert!((p[0] - 58.7).abs() < 0.03 && (p[1] - 102.6).abs() < 0.03 && err < 0.01, "{p:?} {err}");
        assert!(t0.elapsed().as_secs_f64() < 0.5, "too slow: {:?}", t0.elapsed());
        // the size a user can reach by dragging the search box: still one frame in well under a second
        let rp = RefPatch::grab(&a, [100.0, 80.0], [15.0, 15.0], &IDENTITY);
        let t0 = std::time::Instant::now();
        rp.find(&b, [100.0, 80.0], [280.0, 305.0], true, 0, IDENTITY);
        let dt = t0.elapsed().as_secs_f64();
        eprintln!("search 280 × 305: {:.0} ms", dt * 1e3);
        assert!(dt < 0.5, "too slow: {dt} s");
    }

    /// Pattern and search half sizes past the interface's limits (a scene edited by hand): the
    /// track is named as not trackable and left out of a run, which would otherwise allocate
    /// gigabytes or scan for minutes; the sizes the interface gives are taken as before.
    #[test]
    fn tailles_hors_limites() {
        let ok = Track { pattern: [PATTERN_MAX; 2], search: [SEARCH_MAX; 2], ..Default::default() };
        assert_eq!(ok.size_problem(), None);
        for t in [Track::default(), Track::sized_for("a".into(), 7680, 4320), Track { pattern: [3.0, 3.0], search: [5.0, 5.0], ..Default::default() }] {
            assert_eq!(t.size_problem(), None, "{:?} {:?}", t.pattern, t.search);
        }
        for (pattern, search) in [([1e9, 15.0], [35.0, 35.0]), ([15.0, 15.0], [35.0, 50000.0]), ([15.0, f32::INFINITY], [35.0, 35.0]), ([15.0, 15.0], [f32::NAN, 35.0]), ([PATTERN_MAX + 1.0, 15.0], [SEARCH_MAX; 2])] {
            let t = Track { name: "far".into(), pattern, search, ..Default::default() };
            let why = t.size_problem().unwrap_or_else(|| panic!("{pattern:?} {search:?} taken"));
            assert!(why.starts_with("far: "), "{why}");
        }
    }

    #[test]
    fn suivi_rotation_echelle() {
        let a = region([0.0, 0.0], 1.0, 0.0);
        let rp = RefPatch::grab(&a, [100.0, 80.0], [12.0, 12.0], &IDENTITY);
        let b = region_rs([2.6, -1.3], 8.0, 1.1);
        for (warp, tol) in [(3u32, 0.03f32), (4, 0.03)] {
            let (p, err, m) = rp.find(&b, [100.0, 80.0], [30.0, 30.0], true, warp, IDENTITY).unwrap();
            assert!((p[0] - 102.6).abs() < tol && (p[1] - 78.7).abs() < tol, "type {warp}: {p:?}");
            assert!(err < 0.01, "type {warp}: error {err}");
            let (th, sc) = rot_scale(&m);
            assert!((th.to_degrees() - 8.0).abs() < 0.2 && (sc - 1.1).abs() < 0.01, "type {warp}: {} {sc}", th.to_degrees());
        }
    }

    #[test]
    fn transformation() {
        let mut tp = TrackerParams { mode: "matchmove".into(), reference_frame: 1, ..Default::default() };
        let mut t1 = Track { use_r: true, use_s: true, ..Default::default() };
        let mut t2 = Track { name: "track2".into(), use_r: true, use_s: true, ..Default::default() };
        // frame 1: (100, 100) and (200, 100); frame 2: rotated 90° and scaled ×2 around (150, 100), moved (+10, +5)
        t1.samples.insert(1, TrackSample { pos: [100.0, 100.0], ..Default::default() });
        t2.samples.insert(1, TrackSample { pos: [200.0, 100.0], ..Default::default() });
        t1.samples.insert(2, TrackSample { pos: [160.0, 5.0], ..Default::default() });
        t2.samples.insert(2, TrackSample { pos: [160.0, 205.0], ..Default::default() });
        tp.tracks = vec![t1, t2];
        let (d, rot, sc, c) = tp.motion(2).unwrap();
        assert!((d[0] - 10.0).abs() < 1e-4 && (d[1] - 5.0).abs() < 1e-4 && (rot - 90.0).abs() < 1e-3 && (sc - 2.0).abs() < 1e-4, "{d:?} {rot} {sc}");
        assert_eq!(c, [150.0, 100.0]);
        // match-move moves the reference points onto the tracked ones; stabilize brings them back
        let m = crate::warp::transform_matrix(&tp.transform_at(2), 300, 200);
        let q = crate::warp::apply(&m, [100.0, 100.0]);
        assert!((q[0] - 160.0).abs() < 1e-3 && (q[1] - 5.0).abs() < 1e-3, "{q:?}");
        tp.mode = "stabilize".into();
        let s = crate::warp::transform_matrix(&tp.transform_at(2), 300, 200);
        let q = crate::warp::apply(&s, [160.0, 205.0]);
        assert!((q[0] - 200.0).abs() < 1e-3 && (q[1] - 100.0).abs() < 1e-3, "{q:?}");
        // in between, positions are interpolated
        assert_eq!(tp.tracks[0].pos_at(5), Some([160.0, 5.0]));
    }
}
