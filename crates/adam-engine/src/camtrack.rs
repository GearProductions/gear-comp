//! CameraTracker node: many points tracked automatically over the whole plate, the camera
//! solved from them (adam-solve), and the scene it gives: a Camera, a point cloud, locators, a
//! USD export.
//!
//! Automatic tracks (`AutoTracker`): corners are detected by the minimum eigenvalue of the local
//! structure tensor (J. Shi and C. Tomasi, "Good features to track", CVPR 1994), spread over the
//! plate by a minimum distance, away from the mask. Each is followed from frame to frame by the
//! Tracker's correlation search (`tracker::RefPatch`: normalized cross-correlation, then
//! sub-pixel Gauss–Newton) on a proxy of the plate, its pattern taken on the previous frame,
//! searched where its speed leads. A match is kept only if tracking it back lands on where it
//! came from (forward-backward error: Z. Kalal, K. Mikolajczyk and J. Matas,
//! "Forward-backward error: automatic detection of tracking failures", ICPR 2010) and its
//! correlation is high enough; new corners replace the tracks that end. Before a solve, tracks
//! are cut where they jump (an acceleration far beyond the plate's) and short ones are left
//! out (`clean`).
//!
//! Coordinates: full-resolution pixels, y up (like the Tracker). The solve works y down
//! (computer-vision conventions, see adam-solve); the scene it gives is turned into the
//! engine's (y up, the camera looking down −z), then placed by the scene transform (ground
//! plane, origin, scale) chosen in the panel.
//!
//! A learned point tracker (adam-track's guide) could later give the search start, as it does
//! for the Tracker: `AutoTracker::feed` takes the positions it is given before searching.

use crate::geo3d::{flat4, CamSample, CameraParams, M4};
use crate::lens::LensDistortionParams;
use crate::tracker::{LostTrack, RefPatch, Region, StepRun, IDENTITY};
use crate::*;
/// How far a camera solve is, and its Stop (shared with the thread waiting for it).
pub use adam_solve::Progress as SolveProgress;
use adam_solve::{FocalMode, Mode, Pose, SolveInput, SolveTrack};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// One automatic track: its positions on consecutive frames from `first`.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct AutoTrack {
    pub first: i32,
    /// Full-resolution pixels, y up, one per frame.
    pub pos: Vec<[f32; 2]>,
}

impl AutoTrack {
    pub fn last(&self) -> i32 {
        self.first + self.pos.len() as i32 - 1
    }

    pub fn at(&self, f: i32) -> Option<[f32; 2]> {
        if f < self.first {
            return None;
        }
        self.pos.get((f - self.first) as usize).copied()
    }
}

/// The solve, in the solver's conventions (y down, camera looking down +z).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CamSolve {
    /// Plate size the solve was made on.
    pub width: u32,
    pub height: u32,
    /// Focal length (pixels), radial distortion.
    pub focal: f64,
    pub k1: f64,
    pub k2: f64,
    /// Standard deviation of the focal length (pixels; 0: held; −1: the shot does not
    /// determine it).
    pub focal_sigma: f64,
    /// World → camera of each solved frame: rotation (row major) then translation.
    pub poses: BTreeMap<i32, [f64; 12]>,
    /// 3D point of each track (a direction for a rotation-only solve).
    pub points: Vec<Option<[f64; 3]>>,
    /// Reprojection RMS (pixels) of each track (negative: not solved), of each frame, of all.
    pub track_error: Vec<f32>,
    pub frame_error: BTreeMap<i32, f32>,
    pub rms: f64,
    pub rotation_only: bool,
    pub log: Vec<String>,
}

impl CamSolve {
    pub fn pose(&self, f: i32) -> Option<Pose> {
        let p = self.poses.get(&f)?;
        Some(Pose { r: adam_solve::M3::new(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]), t: adam_solve::V3::new(p[9], p[10], p[11]) })
    }

    pub fn intrinsics(&self) -> adam_solve::Intrinsics {
        adam_solve::Intrinsics { f: self.focal, cx: self.width as f64 / 2.0, cy: self.height as f64 / 2.0, k1: self.k1, k2: self.k2 }
    }

    /// Where the solved point of track `t` falls on frame `f` (full-resolution pixels, y up).
    pub fn reproject(&self, t: usize, f: i32) -> Option<[f32; 2]> {
        let x = self.points.get(t).copied().flatten()?;
        let q = self.pose(f)?.project(&self.intrinsics(), &adam_solve::V3::new(x[0], x[1], x[2]))?;
        Some([q[0] as f32, self.height as f32 - q[1] as f32])
    }
}

/// Placement of the solved scene: world = scale · rotation · (solve, y up) + translate.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct SceneTransform {
    /// Rotation, row major.
    pub rotate: [f64; 9],
    pub translate: [f64; 3],
    pub scale: f64,
}

impl Default for SceneTransform {
    fn default() -> Self {
        SceneTransform { rotate: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], translate: [0.0; 3], scale: 1.0 }
    }
}

impl SceneTransform {
    fn q(&self) -> adam_solve::M3 {
        let r = &self.rotate;
        adam_solve::M3::new(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8])
    }

    /// A point of the solve (y down) in the world of the scene (y up).
    pub fn point(&self, x: [f64; 3]) -> [f64; 3] {
        let v = self.q() * adam_solve::V3::new(x[0], -x[1], -x[2]) * self.scale + adam_solve::V3::from(self.translate);
        [v.x, v.y, v.z]
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CameraTrackerParams {
    pub tracks: Vec<AutoTrack>,
    /// Tracks followed at once (new corners replace those that end).
    pub features: u32,
    /// Half size of the pattern, full-resolution pixels (0: from the plate size).
    pub pattern: f32,
    /// Largest motion searched between two frames, full-resolution pixels (0: from the plate).
    pub search: f32,
    /// Tracks shorter than this (frames) are left out of the solve.
    pub min_length: u32,
    /// A match whose correlation error (1 − NCC) is above this ends the track.
    pub error_max: f32,
    /// A track is cut where its acceleration goes above this (pixels per frame²).
    pub jump: f32,
    /// What the mask input marks: "alpha" (its alpha above one half is left out), "inverted"
    /// (its alpha below one half), "none".
    pub mask: String,
    /// "unknown", "approximate" (a prior), "known".
    pub focal_mode: String,
    /// Focal length and film back width (mm), for the prior or the known focal length, and the
    /// Camera made.
    pub focal: f32,
    pub haperture: f32,
    /// Radial distortion terms solved: 0, 1 or 2.
    pub distortion: u32,
    /// "auto", "free" (general motion) or "rotation" (tripod).
    pub motion: String,
    pub solve: Option<Box<CamSolve>>,
    pub scene: SceneTransform,
    /// Viewer overlay: tracks, solved points reprojected.
    pub show_tracks: bool,
    pub show_points: bool,
}

impl Default for CameraTrackerParams {
    fn default() -> Self {
        CameraTrackerParams {
            tracks: Vec::new(),
            features: 400,
            pattern: 0.0,
            search: 0.0,
            min_length: 10,
            error_max: 0.25,
            jump: 3.0,
            mask: "alpha".into(),
            focal_mode: "unknown".into(),
            focal: 35.0,
            haperture: 24.576,
            distortion: 1,
            motion: "auto".into(),
            solve: None,
            scene: SceneTransform::default(),
            show_tracks: true,
            show_points: true,
        }
    }
}

pub const FOCAL_MODES: [&str; 3] = ["unknown", "approximate", "known"];
pub const MOTIONS: [&str; 3] = ["auto", "free", "rotation"];
pub const MASK_MODES: [&str; 3] = ["alpha", "inverted", "none"];

/// Settings of an automatic tracking run, on the proxy.
#[derive(Clone, Copy, Debug)]
pub struct AutoSettings {
    /// Live tracks wanted.
    pub features: usize,
    /// Proxy factor (1, 2, 3…): the plate is box-averaged that much before tracking.
    pub scale: usize,
    /// Pattern half size and largest motion between two frames (proxy pixels).
    pub pattern: f32,
    pub search: f32,
    /// Smallest distance between two tracks (proxy pixels).
    pub min_distance: f32,
    pub error_max: f32,
    /// Forward-backward error allowed (proxy pixels).
    pub fb_max: f32,
}

impl AutoSettings {
    /// For a `w` × `h` plate: a proxy whose largest side is at most 2048 pixels, a pattern of
    /// 15 × 15 and a 40-pixel motion on it unless the settings say otherwise.
    pub fn for_plate(p: &CameraTrackerParams, w: u32, h: u32) -> AutoSettings {
        let scale = (w.max(h) as usize).div_ceil(2048).max(1);
        let s = scale as f32;
        let pattern = if p.pattern > 0.0 { (p.pattern / s).max(3.0) } else { 7.0 };
        let search = if p.search > 0.0 { p.search / s } else { 40.0 };
        let diag = ((w * w + h * h) as f32).sqrt() / s;
        let features = p.features.clamp(8, 5000) as usize;
        // spread: about the spacing of `features` points over the proxy, at least a pattern
        let min_distance = (((w as f32 * h as f32) / (s * s) / features as f32).sqrt() * 0.5).max(pattern).min(diag / 8.0);
        AutoSettings {
            features,
            scale,
            pattern,
            search: search.max(pattern + 4.0),
            min_distance,
            error_max: p.error_max.clamp(0.01, 1.0),
            fb_max: 0.75,
        }
    }
}

/// `r` box-averaged `s` × `s` (`s` = 1: a copy).
pub fn downsample(r: &Region, s: usize) -> Region {
    if s <= 1 {
        return Region { x0: r.x0, y0: r.y0, w: r.w, h: r.h, data: r.data.clone() };
    }
    let (w, h) = (r.w as usize / s, r.h as usize / s);
    let mut data = vec![0f32; w * h];
    data.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
        for (x, v) in row.iter_mut().enumerate() {
            let mut sum = 0.0;
            for yy in 0..s {
                let o = (y * s + yy) * r.w as usize + x * s;
                sum += r.data[o..o + s].iter().sum::<f32>();
            }
            *v = sum / (s * s) as f32;
        }
    });
    Region { x0: 0, y0: 0, w: w as i32, h: h as i32, data }
}

/// Smaller eigenvalue of the structure tensor summed over a (2·`win` + 1)² window, at every
/// pixel (Shi and Tomasi); 0 at the border.
pub fn corner_score(img: &Region, win: usize) -> Vec<f32> {
    let (w, h) = (img.w as usize, img.h as usize);
    if w < 3 || h < 3 {
        return vec![0.0; w * h];
    }
    // gradient products, then their integral images
    let mut prod = vec![[0f64; 3]; w * h];
    prod.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        if y == 0 || y + 1 >= h {
            return;
        }
        for (x, v) in row.iter_mut().enumerate().take(w - 1).skip(1) {
            let i = y * w + x;
            let gx = 0.5 * (img.data[i + 1] - img.data[i - 1]) as f64;
            let gy = 0.5 * (img.data[i + w] - img.data[i - w]) as f64;
            *v = [gx * gx, gy * gy, gx * gy];
        }
    });
    let mut sat = vec![[0f64; 3]; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut acc = [0f64; 3];
        for x in 0..w {
            let p = prod[y * w + x];
            for k in 0..3 {
                acc[k] += p[k];
                sat[(y + 1) * (w + 1) + x + 1][k] = sat[y * (w + 1) + x + 1][k] + acc[k];
            }
        }
    }
    let mut out = vec![0f32; w * h];
    let r = win;
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        if y < r + 1 || y + r + 1 >= h {
            return;
        }
        for (x, v) in row.iter_mut().enumerate().take(w.saturating_sub(r + 1)).skip(r + 1) {
            let (x0, x1, y0, y1) = (x - r, x + r + 1, y - r, y + r + 1);
            let s = |k: usize| sat[y1 * (w + 1) + x1][k] - sat[y0 * (w + 1) + x1][k] - sat[y1 * (w + 1) + x0][k] + sat[y0 * (w + 1) + x0][k];
            let (a, c, b) = (s(0), s(1), s(2));
            let l = 0.5 * (a + c) - (0.25 * (a - c) * (a - c) + b * b).sqrt();
            *v = l.max(0.0) as f32;
        }
    });
    out
}

/// Corners of `img` (y down, its own pixels): up to `want`, the strongest first, `min_dist`
/// apart and from `taken`, `border` pixels inside the image, not where `excluded` says.
pub fn detect(img: &Region, want: usize, min_dist: f32, border: f32, taken: &[[f32; 2]], excluded: &dyn Fn(f32, f32) -> bool) -> Vec<[f32; 2]> {
    if want == 0 {
        return Vec::new();
    }
    let (w, h) = (img.w as usize, img.h as usize);
    let score = corner_score(img, 2);
    let max = score.par_iter().cloned().reduce(|| 0.0, f32::max);
    if max <= 0.0 {
        return Vec::new();
    }
    let floor = 0.01 * max;
    let b = border.ceil() as usize + 1;
    let mut cands: Vec<(f32, usize, usize)> = (b..h.saturating_sub(b))
        .into_par_iter()
        .flat_map_iter(|y| {
            let score = &score;
            (b..w.saturating_sub(b)).filter_map(move |x| {
                let s = score[y * w + x];
                if s < floor {
                    return None;
                }
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if (dx, dy) != (0, 0) && score[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize] > s {
                            return None;
                        }
                    }
                }
                Some((s, x, y))
            })
        })
        .collect();
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    // occupancy grid, cells of min_dist
    let cell = min_dist.max(1.0);
    let (gw, gh) = ((w as f32 / cell) as usize + 1, (h as f32 / cell) as usize + 1);
    let mut grid: Vec<Vec<[f32; 2]>> = vec![Vec::new(); gw * gh];
    let put = |grid: &mut Vec<Vec<[f32; 2]>>, p: [f32; 2]| {
        let (cx, cy) = ((p[0] / cell) as usize, (p[1] / cell) as usize);
        if cx < gw && cy < gh {
            grid[cy * gw + cx].push(p);
        }
    };
    let free = |grid: &Vec<Vec<[f32; 2]>>, p: [f32; 2]| {
        let (cx, cy) = ((p[0] / cell) as i32, (p[1] / cell) as i32);
        for yy in cy - 1..=cy + 1 {
            for xx in cx - 1..=cx + 1 {
                if xx < 0 || yy < 0 || xx >= gw as i32 || yy >= gh as i32 {
                    continue;
                }
                if grid[yy as usize * gw + xx as usize].iter().any(|q| (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) < min_dist * min_dist) {
                    return false;
                }
            }
        }
        true
    };
    for &p in taken {
        put(&mut grid, p);
    }
    let mut out = Vec::new();
    for (_, x, y) in cands {
        let p = [x as f32 + 0.5, y as f32 + 0.5];
        if excluded(p[0], p[1]) || !free(&grid, p) {
            continue;
        }
        put(&mut grid, p);
        out.push(p);
        if out.len() >= want {
            break;
        }
    }
    out
}

/// A track being followed: index in the output, position on the last frame (proxy, y down),
/// motion over the last frame.
#[derive(Clone, Copy, Debug)]
struct Live {
    track: usize,
    p: [f32; 2],
    v: [f32; 2],
}

/// Automatic tracking of a plate, fed one frame after the other.
pub struct AutoTracker {
    pub s: AutoSettings,
    full_h: f32,
    prev: Option<(i32, Region)>,
    live: Vec<Live>,
    /// The tracks so far (full resolution, y up).
    pub tracks: Vec<AutoTrack>,
    /// Tracks ended on the last frame fed, and why (correlation, jump, forward-backward…).
    pub ended: usize,
}

impl AutoTracker {
    pub fn new(s: AutoSettings, full_h: u32) -> AutoTracker {
        AutoTracker { s, full_h: full_h as f32, prev: None, live: Vec::new(), tracks: Vec::new(), ended: 0 }
    }

    fn to_full(&self, p: [f32; 2]) -> [f32; 2] {
        let s = self.s.scale as f32;
        [p[0] * s, self.full_h - p[1] * s]
    }

    pub fn live(&self) -> usize {
        self.live.len()
    }

    /// Frame `frame` of the plate (full-resolution luminance, y down) and its mask (values above
    /// one half are left out; same size), after the previous frame fed. A frame that does not
    /// follow the previous one ends every track.
    pub fn feed(&mut self, frame: i32, luma: &Region, mask: Option<&Region>) {
        let img = downsample(luma, self.s.scale);
        let m = mask.map(|m| downsample(m, self.s.scale));
        let excluded = |x: f32, y: f32| m.as_ref().is_some_and(|m| m.sample(x, y) > 0.5);
        let margin = self.s.pattern + 2.0;
        let inside = |p: [f32; 2]| p[0] >= margin && p[1] >= margin && p[0] <= img.w as f32 - margin && p[1] <= img.h as f32 - margin;
        self.ended = 0;
        match self.prev.take() {
            Some((pf, prev)) if pf + 1 == frame => {
                let s = self.s;
                let median_v = {
                    let mut vx: Vec<f32> = self.live.iter().map(|l| l.v[0]).collect();
                    let mut vy: Vec<f32> = self.live.iter().map(|l| l.v[1]).collect();
                    vx.sort_by(f32::total_cmp);
                    vy.sort_by(f32::total_cmp);
                    if vx.is_empty() {
                        [0.0, 0.0]
                    } else {
                        [vx[vx.len() / 2], vy[vy.len() / 2]]
                    }
                };
                let found: Vec<Option<[f32; 2]>> = self
                    .live
                    .par_iter()
                    .map(|l| {
                        let half = [s.pattern, s.pattern];
                        let patch = RefPatch::grab(&prev, l.p, half, &IDENTITY);
                        // where its own motion leads, else where the plate's does
                        let mut best: Option<([f32; 2], f32)> = None;
                        for v in [l.v, median_v] {
                            let guess = [l.p[0] + v[0], l.p[1] + v[1]];
                            let search = (s.search * 0.5).max(s.pattern + 4.0);
                            if let Some((q, err, _)) = patch.find(&img, guess, [search, search], true, 0, IDENTITY) {
                                if best.is_none_or(|b| err < b.1) {
                                    best = Some((q, err));
                                }
                            }
                            if best.is_some_and(|b| b.1 < s.error_max * 0.5) {
                                break;
                            }
                        }
                        let (q, err) = best?;
                        if err > s.error_max {
                            return None;
                        }
                        // back to the previous frame
                        let back_patch = RefPatch::grab(&img, q, half, &IDENTITY);
                        let (b, _, _) = back_patch.find(&prev, l.p, [s.pattern + 4.0, s.pattern + 4.0], true, 0, IDENTITY)?;
                        let fb = ((b[0] - l.p[0]).powi(2) + (b[1] - l.p[1]).powi(2)).sqrt();
                        (fb <= s.fb_max).then_some(q)
                    })
                    .collect();
                let mut kept = Vec::with_capacity(self.live.len());
                for (l, q) in self.live.iter().zip(found) {
                    match q {
                        Some(q) if inside(q) && !excluded(q[0], q[1]) => {
                            let full = self.to_full(q);
                            self.tracks[l.track].pos.push(full);
                            kept.push(Live { track: l.track, p: q, v: [q[0] - l.p[0], q[1] - l.p[1]] });
                        }
                        _ => self.ended += 1,
                    }
                }
                self.live = kept;
            }
            _ => {
                self.ended = self.live.len();
                self.live.clear();
            }
        }
        // new corners where tracks are missing
        if self.live.len() < self.s.features * 9 / 10 || self.live.is_empty() {
            let taken: Vec<[f32; 2]> = self.live.iter().map(|l| l.p).collect();
            let v0 = if self.live.is_empty() {
                [0.0, 0.0]
            } else {
                [
                    self.live.iter().map(|l| l.v[0]).sum::<f32>() / self.live.len() as f32,
                    self.live.iter().map(|l| l.v[1]).sum::<f32>() / self.live.len() as f32,
                ]
            };
            for p in detect(&img, self.s.features - self.live.len().min(self.s.features), self.s.min_distance, margin, &taken, &excluded) {
                let track = self.tracks.len();
                self.tracks.push(AutoTrack { first: frame, pos: vec![self.to_full(p)] });
                self.live.push(Live { track, p, v: v0 });
            }
        }
        self.prev = Some((frame, img));
    }
}

/// Cuts the tracks where they jump and removes those shorter than `min_len` frames. A jump: a
/// motion between two frames that differs from the motion before it and from the one after it
/// by more than `jump` pixels and five times the track's typical change of motion (a detail
/// sliding onto another, a false match on one frame). Returns (tracks cut, pieces removed).
pub fn clean(tracks: &mut Vec<AutoTrack>, min_len: usize, jump: f32) -> (usize, usize) {
    let mut out = Vec::with_capacity(tracks.len());
    let (mut cut, mut removed) = (0, 0);
    for t in tracks.drain(..) {
        let n = t.pos.len();
        let d: Vec<[f32; 2]> = t.pos.windows(2).map(|w| [w[1][0] - w[0][0], w[1][1] - w[0][1]]).collect();
        let change = |a: [f32; 2], b: [f32; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
        let mut changes: Vec<f32> = d.windows(2).map(|w| change(w[0], w[1])).collect();
        changes.sort_by(f32::total_cmp);
        let typical = changes.get(changes.len() / 2).copied().unwrap_or(0.0);
        let limit = jump.max(5.0 * typical);
        let mut pieces = Vec::new();
        let mut start = 0;
        for k in 0..d.len() {
            let before = (k >= 1).then(|| change(d[k], d[k - 1]) > limit);
            let after = (k + 1 < d.len()).then(|| change(d[k], d[k + 1]) > limit);
            let jumps = match (before, after) {
                (Some(a), Some(b)) => a && b,
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => false,
            };
            if jumps {
                pieces.push((start, k + 1));
                start = k + 1;
            }
        }
        pieces.push((start, n));
        if pieces.len() > 1 {
            cut += 1;
        }
        for (a, b) in pieces {
            if b - a >= min_len.max(1) {
                out.push(AutoTrack { first: t.first + a as i32, pos: t.pos[a..b].to_vec() });
            } else {
                removed += 1;
            }
        }
    }
    *tracks = out;
    (cut, removed)
}

impl CameraTrackerParams {
    /// Focal length in pixels of a `w`-wide plate from the focal length and film width (mm).
    pub fn focal_px(&self, w: u32) -> f64 {
        self.focal as f64 * w as f64 / self.haperture.max(0.01) as f64
    }

    /// The solver's input from the tracks (y down).
    pub fn solve_input(&self, w: u32, h: u32) -> SolveInput {
        let tracks = self
            .tracks
            .iter()
            .map(|t| SolveTrack { obs: t.pos.iter().enumerate().map(|(i, p)| (t.first + i as i32, [p[0] as f64, h as f64 - p[1] as f64])).collect() })
            .collect();
        let mut input = SolveInput::new(w, h, tracks);
        input.focal = match self.focal_mode.as_str() {
            "known" => FocalMode::Known(self.focal_px(w)),
            "approximate" => FocalMode::Prior(self.focal_px(w)),
            _ => FocalMode::Unknown,
        };
        input.distortion = self.distortion.min(2) as u8;
        input.mode = match self.motion.as_str() {
            "free" => Mode::General,
            "rotation" => Mode::Rotation,
            _ => Mode::Auto,
        };
        input
    }

    /// Cleans the tracks (`clean`) and solves the camera; the solution is stored (None and the
    /// reason when it fails). Long: run it away from the interface's thread.
    pub fn run_solve(&mut self, w: u32, h: u32) -> Result<(), String> {
        self.run_solve_with(w, h, None)
    }

    /// `run_solve`, telling how far it is in `progress` and stopping when it is called off there
    /// (the tracks cleaned, so the previous solve, which follows their order, is dropped all the same).
    pub fn run_solve_with(&mut self, w: u32, h: u32, progress: Option<std::sync::Arc<SolveProgress>>) -> Result<(), String> {
        clean(&mut self.tracks, self.min_length.max(2) as usize, self.jump.max(0.5));
        self.solve = None;
        let mut input = self.solve_input(w, h);
        input.progress = progress.clone();
        let sol = adam_solve::solve(&input);
        if progress.is_some_and(|p| p.cancelled()) {
            return Err("solve stopped".to_string());
        }
        let sol = sol.ok_or_else(|| "the camera could not be solved: too few tracks seen over enough frames, or not enough parallax".to_string())?;
        self.solve = Some(Box::new(CamSolve::from_solution(&sol, w, h)));
        self.scene = SceneTransform::default();
        Ok(())
    }

    /// Bundle adjustment again from the current solve, the tracks deleted since left out (Refine).
    pub fn refine(&mut self) -> Result<(), String> {
        let s = self.solve.as_ref().ok_or("nothing solved yet")?;
        let (w, h) = (s.width, s.height);
        let input = self.solve_input(w, h);
        let mut poses: Vec<Pose> = Vec::new();
        let mut frames = Vec::new();
        for f in s.poses.keys() {
            frames.push(*f);
            poses.push(s.pose(*f).unwrap());
        }
        let index: BTreeMap<i32, usize> = frames.iter().enumerate().map(|(i, f)| (*f, i)).collect();
        let mut pts: Vec<adam_solve::V3> =
            s.points.iter().map(|p| p.map_or(adam_solve::V3::zeros(), |p| adam_solve::V3::new(p[0], p[1], p[2]))).collect();
        let mut obs = Vec::new();
        for (t, tr) in input.tracks.iter().enumerate() {
            if s.points.get(t).copied().flatten().is_none() {
                continue;
            }
            for (f, p) in &tr.obs {
                if let Some(&c) = index.get(f) {
                    obs.push(adam_solve::ba::Obs { cam: c, pt: t, xy: *p });
                }
            }
        }
        // the observations far from their reprojection stay out
        let mut k = s.intrinsics();
        let e = adam_solve::ba::errors2(&poses, &pts, &k, &obs);
        let thr = (3.0 * s.rms).max(2.5);
        let obs: Vec<_> = obs.into_iter().zip(e).filter(|(_, e)| e.is_some_and(|e| e < thr * thr)).map(|(o, _)| o).collect();
        let mut fixed = vec![false; poses.len()];
        fixed[0] = true;
        let refine = [!matches!(input.focal, FocalMode::Known(_)), input.distortion >= 1, input.distortion >= 2];
        let prior = if let FocalMode::Prior(f) = input.focal { Some((f, 0.03 * f)) } else { None };
        let rep = adam_solve::ba::adjust(
            &mut poses,
            &mut pts,
            &mut k,
            &obs,
            &adam_solve::ba::Options {
                fixed_cams: fixed,
                rotation_only: s.rotation_only,
                refine,
                focal_prior: prior,
                huber: 2.0,
                max_iters: 100,
                ..Default::default()
            },
        );
        let mut sol = adam_solve::Solution { k, rotation_only: s.rotation_only, log: s.log.clone(), ..Default::default() };
        for (i, f) in frames.iter().enumerate() {
            sol.poses.insert(*f, poses[i]);
        }
        sol.points = s.points.iter().enumerate().map(|(i, p)| p.map(|_| pts[i])).collect();
        sol.focal_sigma = rep.lens_sigma[0];
        sol.log.push(format!("refined: rms {:.3} px, focal {:.1} ± {:.1} px", rep.rms, k.f, rep.lens_sigma[0]));
        let mut cs = CamSolve::from_solution(&sol, w, h);
        cs.measure(&input);
        self.solve = Some(Box::new(cs));
        Ok(())
    }

    /// Removes tracks (and their solved points).
    pub fn delete_tracks(&mut self, which: &[usize]) {
        let mut del: Vec<usize> = which.to_vec();
        del.sort_unstable();
        del.dedup();
        for &i in del.iter().rev() {
            if i < self.tracks.len() {
                self.tracks.remove(i);
                if let Some(s) = self.solve.as_mut() {
                    if i < s.points.len() {
                        s.points.remove(i);
                    }
                    if i < s.track_error.len() {
                        s.track_error.remove(i);
                    }
                }
            }
        }
    }

    /// Solved points in the scene's world (y up), by track.
    pub fn world_points(&self) -> Vec<(usize, [f64; 3])> {
        let Some(s) = &self.solve else { return Vec::new() };
        if s.rotation_only {
            // directions: placed at a distance of 10 (the scene unit)
            return s
                .points
                .iter()
                .enumerate()
                .filter_map(|(i, p)| p.map(|p| (i, self.scene.point([p[0] * 10.0, p[1] * 10.0, p[2] * 10.0]))))
                .collect();
        }
        s.points.iter().enumerate().filter_map(|(i, p)| p.map(|p| (i, self.scene.point(p)))).collect()
    }

    /// Camera to world of frame `f` in the scene (y up, looking down −z).
    pub fn camera_world(&self, f: i32) -> Option<M4> {
        let s = self.solve.as_ref()?;
        let p = s.pose(f)?;
        let flip = adam_solve::M3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
        let r = self.scene.q() * flip * p.r.transpose() * flip;
        let c = p.centre();
        let t = self.scene.point([c.x, c.y, c.z]);
        Some([
            [r[(0, 0)], r[(0, 1)], r[(0, 2)], t[0]],
            [r[(1, 0)], r[(1, 1)], r[(1, 2)], t[1]],
            [r[(2, 0)], r[(2, 1)], r[(2, 2)], t[2]],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// The solved camera as a Camera node's settings (one sample per solved frame).
    pub fn camera_params(&self) -> Option<CameraParams> {
        let s = self.solve.as_ref()?;
        let hap = self.haperture.max(0.01) as f64;
        let focal = s.focal * hap / s.width as f64;
        let vap = hap * s.height as f64 / s.width as f64;
        let mut cp = CameraParams {
            focal: focal as f32,
            haperture: hap as f32,
            vaperture: vap as f32,
            use_file: true,
            file: String::new(),
            ..Default::default()
        };
        for f in s.poses.keys() {
            let w = self.camera_world(*f)?;
            cp.samples.insert(
                *f,
                CamSample { world: flat4(&w), focal, haperture: hap, vaperture: vap, hoffset: 0.0, voffset: 0.0, near: 0.1, far: 10000.0, fstop: 0.0, focus_distance: 0.0 },
            );
        }
        Some(cp)
    }

    /// The solved distortion as a LensDistortion node (undistorts the plate), None without any.
    pub fn lens_params(&self) -> Option<LensDistortionParams> {
        let s = self.solve.as_ref()?;
        if s.k1 == 0.0 && s.k2 == 0.0 {
            return None;
        }
        Some(LensDistortionParams {
            model: "brown".into(),
            direction: "undistort".into(),
            k: [s.k1 as f32, s.k2 as f32, 0.0, 0.0],
            norm: "focal".into(),
            focal: [s.focal as f32; 2],
            ..Default::default()
        })
    }

    /// Ground plane through three solved tracks: the world turned so that their plane is
    /// y = 0 (the cameras above it), the first point at the origin.
    pub fn set_ground(&mut self, a: usize, b: usize, c: usize) -> Result<(), String> {
        let raw = |i: usize| -> Result<adam_solve::V3, String> {
            let s = self.solve.as_ref().ok_or("nothing solved yet")?;
            let p = s.points.get(i).copied().flatten().ok_or("a track chosen has no solved point")?;
            Ok(adam_solve::V3::new(p[0], -p[1], -p[2]))
        };
        let (pa, pb, pc) = (raw(a)?, raw(b)?, raw(c)?);
        let mut n = (pb - pa).cross(&(pc - pa));
        if n.norm() < 1e-9 {
            return Err("the three points are in a line".into());
        }
        n = n.normalize();
        // the cameras above the ground
        let s = self.solve.as_ref().unwrap();
        let cams: Vec<adam_solve::V3> =
            s.poses.keys().filter_map(|f| s.pose(*f)).map(|p| p.centre()).map(|c| adam_solve::V3::new(c.x, -c.y, -c.z)).collect();
        let mean = cams.iter().sum::<adam_solve::V3>() / cams.len().max(1) as f64;
        if (mean - pa).dot(&n) < 0.0 {
            n = -n;
        }
        // rotation taking n to +y, the x axis along a → b projected on the plane
        let x = {
            let d = pb - pa;
            (d - n * d.dot(&n)).normalize()
        };
        let z = x.cross(&n);
        let q = adam_solve::M3::from_rows(&[x.transpose(), n.transpose(), z.transpose()]);
        let o = -(q * pa) * self.scene.scale;
        self.scene.rotate = [q[(0, 0)], q[(0, 1)], q[(0, 2)], q[(1, 0)], q[(1, 1)], q[(1, 2)], q[(2, 0)], q[(2, 1)], q[(2, 2)]];
        self.scene.translate = [o.x, o.y, o.z];
        Ok(())
    }

    /// The world moved so that the solved point of track `t` is the origin.
    pub fn set_origin(&mut self, t: usize) -> Result<(), String> {
        let p = self.world_points().into_iter().find(|(i, _)| *i == t).ok_or("the track chosen has no solved point")?.1;
        for (t, v) in self.scene.translate.iter_mut().zip(p) {
            *t -= v;
        }
        Ok(())
    }

    /// The world scaled (around the origin) so that tracks `a` and `b` are `dist` apart.
    pub fn set_scale(&mut self, a: usize, b: usize, dist: f64) -> Result<(), String> {
        let pts = self.world_points();
        let get = |t: usize| pts.iter().find(|(i, _)| *i == t).map(|p| p.1).ok_or("a track chosen has no solved point");
        let (pa, pb) = (get(a)?, get(b)?);
        let d = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2)).sqrt();
        if d < 1e-12 || dist <= 0.0 {
            return Err("the two points are at the same place".into());
        }
        let k = dist / d;
        self.scene.scale *= k;
        for v in &mut self.scene.translate {
            *v *= k;
        }
        Ok(())
    }

    /// The solved camera and points as a USD stage (text, .usda): one Camera with a time sample
    /// per solved frame (focal length and apertures in millimetres, Y up) and the points.
    pub fn usda(&self, fps: f64) -> Option<String> {
        let s = self.solve.as_ref()?;
        let cp = self.camera_params()?;
        let (first, last) = (*s.poses.keys().next()?, *s.poses.keys().next_back()?);
        let mut o = String::new();
        o += &format!("#usda 1.0\n(\n    defaultPrim = \"CameraTracker\"\n    startTimeCode = {first}\n    endTimeCode = {last}\n    timeCodesPerSecond = {fps}\n    framesPerSecond = {fps}\n    upAxis = \"Y\"\n    metersPerUnit = 1\n)\n\n");
        o += "def Xform \"CameraTracker\"\n{\n    def Camera \"camera\"\n    {\n";
        o += &format!("        float focalLength = {}\n", cp.focal);
        o += &format!("        float horizontalAperture = {}\n        float verticalAperture = {}\n", cp.haperture, cp.vaperture);
        o += "        float2 clippingRange = (0.1, 10000)\n";
        o += "        matrix4d xformOp:transform.timeSamples = {\n";
        for (f, smp) in &cp.samples {
            // USD matrices are row vectors: the transpose of ours
            let m = smp.world;
            let row = |j: usize| format!("({}, {}, {}, {})", m[j], m[4 + j], m[8 + j], m[12 + j]);
            o += &format!("            {f}: ({}, {}, {}, {}),\n", row(0), row(1), row(2), row(3));
        }
        o += "        }\n        uniform token[] xformOpOrder = [\"xformOp:transform\"]\n    }\n";
        let pts = self.world_points();
        if !pts.is_empty() {
            o += "\n    def Points \"points\"\n    {\n        point3f[] points = [";
            o += &pts.iter().map(|(_, p)| format!("({}, {}, {})", p[0] as f32, p[1] as f32, p[2] as f32)).collect::<Vec<_>>().join(", ");
            o += "]\n        float[] widths = [";
            o += &vec!["0.02"; pts.len()].join(", ");
            o += "]\n    }\n";
        }
        o += "}\n";
        Some(o)
    }
}

impl CamSolve {
    pub fn from_solution(sol: &adam_solve::Solution, w: u32, h: u32) -> CamSolve {
        let mut c = CamSolve {
            width: w,
            height: h,
            focal: sol.k.f,
            // undetermined: −1 (kept finite in the scene file)
            focal_sigma: if sol.focal_sigma.is_finite() { sol.focal_sigma } else { -1.0 },
            k1: sol.k.k1,
            k2: sol.k.k2,
            rms: sol.rms,
            rotation_only: sol.rotation_only,
            log: sol.log.clone(),
            ..Default::default()
        };
        for (f, p) in &sol.poses {
            let r = &p.r;
            c.poses
                .insert(*f, [r[(0, 0)], r[(0, 1)], r[(0, 2)], r[(1, 0)], r[(1, 1)], r[(1, 2)], r[(2, 0)], r[(2, 1)], r[(2, 2)], p.t.x, p.t.y, p.t.z]);
        }
        c.points = sol.points.iter().map(|p| p.map(|p| [p.x, p.y, p.z])).collect();
        c.track_error = sol.track_error.iter().map(|e| e.map_or(-1.0, |e| e as f32)).collect();
        c.frame_error = sol.frame_error.iter().map(|(f, e)| (*f, *e as f32)).collect();
        c
    }

    /// Errors per track and per frame, and the RMS, measured again on `input` (after a refine).
    pub fn measure(&mut self, input: &SolveInput) {
        let k = self.intrinsics();
        let mut fe: BTreeMap<i32, (f64, usize)> = BTreeMap::new();
        let (mut tot, mut n) = (0.0, 0usize);
        self.track_error = vec![-1.0; input.tracks.len()];
        let thr = (3.0 * self.rms).max(2.5);
        for (t, tr) in input.tracks.iter().enumerate() {
            let Some(x) = self.points.get(t).copied().flatten() else { continue };
            let x = adam_solve::V3::new(x[0], x[1], x[2]);
            let (mut te, mut tn) = (0.0, 0usize);
            for (f, p) in &tr.obs {
                let Some(q) = self.pose(*f).and_then(|pose| pose.project(&k, &x)) else { continue };
                let e2 = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2);
                if e2 > thr * thr {
                    continue;
                }
                te += e2;
                tn += 1;
                let a = fe.entry(*f).or_default();
                a.0 += e2;
                a.1 += 1;
            }
            if tn > 0 {
                self.track_error[t] = (te / tn as f64).sqrt() as f32;
                tot += te;
                n += tn;
            }
        }
        self.frame_error = fe.into_iter().map(|(f, (e, c))| (f, (e / c.max(1) as f64).sqrt() as f32)).collect();
        self.rms = (tot / n.max(1) as f64).sqrt();
    }
}

/// Automatic tracking of a CameraTracker node over its input, frame by frame (the interface's
/// run, like the Tracker's).
pub struct CamTrackRun {
    pub node: usize,
    pub frame: i32,
    auto: AutoTracker,
    input: usize,
    mask: Option<(usize, bool)>,
    size: (u32, u32),
}

impl CamTrackRun {
    /// Starts at `frame` (the engine must be there): the node's tracks are replaced.
    pub fn start(e: &mut Engine, node: usize, frame: i32) -> Option<CamTrackRun> {
        let input = e.graph.passthrough(node)?;
        let NodeKind::CameraTracker(cp) = &e.graph.get(node)?.kind else { return None };
        let mask_mode = cp.mask.clone();
        let (w, h) = e.graph.size(input, &e.sources);
        if w < 16 || h < 16 {
            return None;
        }
        let settings = AutoSettings::for_plate(cp, w, h);
        let mask = e.graph.get(node)?.inputs.get(1).copied().flatten().filter(|_| mask_mode != "none").map(|m| (m, mask_mode == "inverted"));
        let mut run = CamTrackRun { node, frame, auto: AutoTracker::new(settings, h), input, mask, size: (w, h) };
        run.feed(e);
        Some(run)
    }

    fn read_mask(&self, e: &mut Engine) -> Option<Region> {
        let (m, inverted) = self.mask?;
        let (w, h) = self.size;
        let (rw, rh, px) = e.read_pixels(m, "rgba", 0, 0, w as i32, h as i32);
        if rw != w as i32 || rh != h as i32 {
            return None;
        }
        let data = px.iter().map(|p| if inverted { 1.0 - p[3] } else { p[3] }).collect();
        Some(Region { x0: 0, y0: 0, w: rw, h: rh, data })
    }

    fn feed(&mut self, e: &mut Engine) {
        let (w, h) = self.size;
        let luma = e.read_luma(self.input, 0, 0, w as i32, h as i32);
        let mask = self.read_mask(e);
        self.auto.feed(self.frame, &luma, mask.as_ref());
        if let Some(NodeKind::CameraTracker(cp)) = e.graph.get_mut(self.node).map(|n| &mut n.kind) {
            cp.tracks = self.auto.tracks.clone();
            cp.solve = None;
        }
    }

    pub fn live(&self) -> usize {
        self.auto.live()
    }

    pub fn total(&self) -> usize {
        self.auto.tracks.len()
    }
}

impl StepRun for CamTrackRun {
    fn node(&self) -> usize {
        self.node
    }
    fn frame(&self) -> i32 {
        self.frame
    }
    fn dir(&self) -> i32 {
        1
    }
    fn step(&mut self, e: &mut Engine) -> bool {
        self.frame += 1;
        self.feed(e);
        true
    }
    fn lost(&self) -> Vec<LostTrack> {
        Vec::new()
    }
}

/// Test bench: a synthetic plate (y down) of a shot of `adam_solve::synth`, frame index `frame`
/// (0 for its first): the points `ids` of the scene drawn as soft dots of varied
/// brightness and size, through the shot's own camera (distortion included). `scale`
/// divides the plate size.
pub fn render_synthetic(s: &adam_solve::synth::Shot, frame: usize, scale: u32, ids: &[usize]) -> Region {
    let (w, h) = (s.width / scale, s.height / scale);
    let mut data = vec![0.2f32; (w * h) as usize];
    let pose = &s.poses[frame];
    let mut k = s.k;
    k.f /= scale as f64;
    k.cx /= scale as f64;
    k.cy /= scale as f64;
    for &j in ids {
        let x = s.points[j];
        let Some(q) = pose.project(&k, &x) else { continue };
        let depth = pose.apply(&x).z;
        let r = (6.0 / depth.max(1.0)).clamp(1.2, 3.5) as f32 / scale as f32 * 2.0;
        let r = r.max(1.2);
        let amp = 0.3 + 0.6 * ((j * 2654435761) % 1000) as f32 / 1000.0;
        let (cx, cy) = (q[0] as f32, q[1] as f32);
        let ext = (3.0 * r).ceil() as i32;
        for y in (cy as i32 - ext).max(0)..(cy as i32 + ext + 1).min(h as i32) {
            for xx in (cx as i32 - ext).max(0)..(cx as i32 + ext + 1).min(w as i32) {
                let d2 = (xx as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2);
                data[(y as u32 * w + xx as u32) as usize] += amp * (-d2 / (2.0 * r * r)).exp();
            }
        }
    }
    Region { x0: 0, y0: 0, w: w as i32, h: h as i32, data }
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_solve::synth::{shot, Case, Corruption};

    #[test]
    fn coins_detectes() {
        let mut data = vec![0f32; 100 * 80];
        for (cx, cy) in [(20, 20), (60, 30), (40, 60)] {
            for y in cy - 5..cy + 5 {
                for x in cx - 5..cx + 5 {
                    data[y * 100 + x] = 1.0;
                }
            }
        }
        let img = Region { x0: 0, y0: 0, w: 100, h: 80, data };
        let p = detect(&img, 50, 4.0, 3.0, &[], &|_, _| false);
        // four corners per square
        assert_eq!(p.len(), 12, "{p:?}");
        let masked = detect(&img, 50, 4.0, 3.0, &[], &|x, _| x < 50.0);
        assert_eq!(masked.len(), 4, "{masked:?}");
    }

    #[test]
    fn coupe_aux_sauts() {
        let mut t = AutoTrack { first: 5, pos: (0..30).map(|i| [i as f32 * 2.0, 100.0]).collect() };
        t.pos[15][0] += 40.0;
        for p in &mut t.pos[16..] {
            p[0] += 40.0;
        }
        let mut v = vec![t, AutoTrack { first: 1, pos: vec![[0.0, 0.0]; 4] }];
        let (cut, removed) = clean(&mut v, 10, 3.0);
        assert_eq!((cut, removed), (1, 1));
        assert_eq!(v.len(), 2);
        assert_eq!((v[0].first, v[0].pos.len()), (5, 15));
        assert_eq!((v[1].first, v[1].pos.len()), (20, 15));
    }

    /// The Camera made from a solve sees the solved points where the tracks are (the engine's
    /// conventions: y up, camera looking down −z), before and after the ground plane, origin
    /// and scale are set; the ground plane makes the ground y = 0.
    #[test]
    fn camera_et_scene_du_solve() {
        let s = shot(Case::Ground, Corruption { noise: 0.3, outliers: 0.0, moving: 0.0 }, 5);
        let (w, h) = (s.width, s.height);
        let tracks: Vec<AutoTrack> = s
            .tracks
            .iter()
            .filter(|t| t.obs.len() >= 10)
            .map(|t| AutoTrack { first: t.obs[0].0, pos: t.obs.iter().map(|(_, p)| [p[0] as f32, h as f32 - p[1] as f32]).collect() })
            .collect();
        let focal = (s.k.f * 24.576 / w as f64) as f32;
        let mut cp = CameraTrackerParams { tracks, distortion: 1, focal_mode: "approximate".into(), focal, ..Default::default() };
        cp.run_solve(w, h).unwrap();
        let check = |cp: &CameraTrackerParams| {
            let cam = cp.camera_params().unwrap();
            let sol = cp.solve.as_ref().unwrap();
            let pts = cp.world_points();
            let mut worst = 0.0f64;
            for (t, x) in pts.iter().take(200) {
                let tr = &cp.tracks[*t];
                let f = tr.first + tr.pos.len() as i32 / 2;
                let Some((q, _)) = cam.at(f).project(*x, w, h) else { continue };
                // the Camera has no distortion: compare with the solve's undistorted projection
                let Some(pose) = sol.pose(f) else { continue };
                let p = sol.points[*t].unwrap();
                let c = pose.apply(&adam_solve::V3::new(p[0], p[1], p[2]));
                let (u, v) = (sol.focal * c.x / c.z + w as f64 / 2.0, sol.focal * c.y / c.z + h as f64 / 2.0);
                worst = worst.max((q[0] - u).abs().max((q[1] - (h as f64 - v)).abs()));
            }
            assert!(worst < 1e-3, "{worst} px");
        };
        check(&cp);
        // three ground points (all the points of this shot are on the ground)
        let solved: Vec<usize> = cp.world_points().iter().map(|p| p.0).collect();
        let (a, b, c) = (solved[0], solved[solved.len() / 2], solved[solved.len() - 1]);
        cp.set_ground(a, b, c).unwrap();
        cp.set_scale(a, b, 2.0).unwrap();
        cp.set_origin(c).unwrap();
        check(&cp);
        let pts = cp.world_points();
        let get = |t: usize| pts.iter().find(|p| p.0 == t).unwrap().1;
        let (pa, pb, pc) = (get(a), get(b), get(c));
        assert!(pc.iter().all(|v| v.abs() < 1e-9), "{pc:?}");
        assert!((((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2)).sqrt() - 2.0).abs() < 1e-9);
        // flat ground (the truth is within 1 cm on a 25 m plot, here at an arbitrary scale)
        let span = pts.iter().map(|p| p.1[0].abs().max(p.1[2].abs())).fold(0.0, f64::max);
        let flat = pts.iter().map(|p| p.1[1].abs()).fold(0.0, f64::max);
        assert!(flat < 0.01 * span, "ground {flat} for {span}");
        // the cameras above it
        let f0 = *cp.solve.as_ref().unwrap().poses.keys().next().unwrap();
        assert!(cp.camera_world(f0).unwrap()[1][3] > 0.0);
        let usd = cp.usda(24.0).unwrap();
        assert!(usd.contains("def Camera") && usd.contains("def Points"));
        assert_eq!(usd.matches(": ((").count(), cp.solve.as_ref().unwrap().poses.len());
    }

    /// The whole chain on rendered plates: automatic tracks, then the solve, against the
    /// known camera.
    #[test]
    fn plaque_rendue_puis_resolue() {
        let s = shot(Case::Handheld, Corruption { noise: 0.0, outliers: 0.0, moving: 0.0 }, 3);
        let scale = 2;
        let ids: Vec<usize> = (0..s.points.len()).collect();
        let params = CameraTrackerParams { features: 250, ..Default::default() };
        let (w, h) = (s.width / scale, s.height / scale);
        let mut at = AutoTracker::new(AutoSettings::for_plate(&params, w, h), h);
        let frames = 60;
        for f in 0..frames {
            let img = render_synthetic(&s, f, scale, &ids);
            at.feed(f as i32 + 1, &img, None);
        }
        let mut cp = CameraTrackerParams { tracks: at.tracks, focal_mode: "unknown".into(), ..params };
        let n0 = cp.tracks.len();
        cp.run_solve(w, h).unwrap();
        let sol = cp.solve.as_ref().unwrap();
        eprintln!(
            "{} tracks ({} before cleaning), rms {:.3} px, focal {:.1} (truth {:.1})",
            cp.tracks.len(),
            n0,
            sol.rms,
            sol.focal,
            s.k.f / scale as f64
        );
        for l in &sol.log {
            eprintln!("  {l}");
        }
        assert_eq!(sol.poses.len(), frames);
        assert!(sol.rms < 0.5, "rms {}", sol.rms);
        assert!((sol.focal - s.k.f / scale as f64).abs() / (s.k.f / scale as f64) < 0.03, "focal {}", sol.focal);
        // orientations against the truth (aligned)
        let est: Vec<adam_solve::M3> = (1..=frames as i32).map(|f| sol.pose(f).unwrap().r.transpose()).collect();
        let gt: Vec<adam_solve::M3> = s.poses[..frames].iter().map(|p| p.r.transpose()).collect();
        let q = adam_solve::align::rotation_between(&est, &gt);
        let err = est.iter().zip(&gt).map(|(e, g)| adam_solve::camera::rotation_angle_deg(&(q * e), g)).fold(0.0, f64::max);
        assert!(err < 0.1, "rotation {err}°");
    }
}
