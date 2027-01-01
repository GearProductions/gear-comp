//! The incremental camera solve (structure from motion on one shot), after the incremental
//! scheme of N. Snavely, S. Seitz and R. Szeliski, "Photo tourism: exploring photo collections
//! in 3D", SIGGRAPH 2006, and J. Schönberger and J.-M. Frahm, "Structure-from-motion
//! revisited", CVPR 2016:
//!
//! 1. Initial pair: among pairs of frames that share many tracks, the relative pose from the
//!    essential matrix (five-point solver inside RANSAC); the pair whose triangulated points see
//!    the largest parallax (median angle between the two rays), with many inliers, wins.
//! 2. Registration: the frame that sees the most triangulated points next, its pose by EPnP
//!    inside RANSAC, refined; then every track that two registered frames see with enough angle
//!    is triangulated. Bundle adjustment of everything each time the solved part grows by a
//!    quarter.
//! 3. Final adjustments with the lens (focal length unless known, distortion if asked), each
//!    followed by the rejection of observations far from their reprojection and of tracks that
//!    mostly disagree (moving objects, false matches); tracks left aside are triangulated again.
//!
//! A shot without parallax (camera on a tripod) cannot be solved this way: its points have no
//! depth. It is solved as a pure rotation (`Mode::Rotation`): each frame's rotation from the
//! directions of the points (two-point rotation fit inside RANSAC), the points kept as
//! directions, the adjustment holding every camera at the same centre. The focal length stays
//! observable from a rotating camera (R. Hartley, "Self-calibration from multiple views with
//! a rotating camera", ECCV 1994). `Mode::Auto` solves both ways when the parallax is small and
//! keeps the rotation unless the general solve explains the tracks clearly better.
//!
//! Without a known focal length, the solve starts from a few focal lengths (fields of view from
//! 25° to 80°) in parallel and keeps the one whose adjusted result reprojects best.
//!
//! A long shot is solved on keyframes first (`keyframes`): a subset of its frames, each sharing
//! most of its tracks with the previous one, the first and last always in. The starts (focal
//! lengths, general motion or rotation) are tried on the keyframes only; the best one goes on:
//! every other frame is registered against its points (camera resection, the points held), the
//! tracks it had not solved are triangulated, then the final adjustments run over every frame.
//! This is how incremental reconstruction of video keeps its cost down (E. Mouragnon et al.,
//! "Real time localization and 3D reconstruction", CVPR 2006: keyframes chosen by the tracks
//! they share; C. Engels, H. Stewénius and D. Nistér, "Bundle adjustment rules", PCV 2006; the
//! global adjustment of all the frames once, at the end, as in Schönberger and Frahm 2016).

use crate::ba::{self, Obs};
use crate::camera::nearest_rotation;
use crate::epnp;
use crate::five_point;
use crate::homography;
use crate::ransac::ransac;
use crate::triangulate::{max_angle_deg, triangulate};
use crate::{Intrinsics, Pose, M3, V3};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

/// One 2D track: its positions (pixels, y down, origin top-left), by frame, frames increasing.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SolveTrack {
    pub obs: Vec<(i32, [f64; 2])>,
}

/// What is known of the focal length (pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FocalMode {
    /// Held.
    Known(f64),
    /// A starting value and a prior (from the camera's metadata): adjusted, pulled towards it.
    Prior(f64),
    /// Estimated.
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// General motion unless a rotation explains the shot as well.
    Auto,
    General,
    /// Tripod: the camera turns on its centre.
    Rotation,
}

#[derive(Clone, Debug)]
pub struct SolveInput {
    pub width: u32,
    pub height: u32,
    pub tracks: Vec<SolveTrack>,
    pub focal: FocalMode,
    /// Radial distortion terms adjusted: 0, 1 (k1) or 2 (k1, k2).
    pub distortion: u8,
    pub mode: Mode,
    /// RANSAC's random draws.
    pub seed: u64,
    /// Where the solve tells how far it is, and where it can be called off.
    pub progress: Option<Arc<Progress>>,
}

/// How far a solve is (frames registered and adjustments made by every start it tries, out of
/// all of theirs), shared with the thread that waits for it, which can also call it off.
#[derive(Debug, Default)]
pub struct Progress {
    done: AtomicU64,
    total: AtomicU64,
    cancel: AtomicBool,
}

impl Progress {
    /// From 0 to 1; None before the solve knows how much it has to do.
    pub fn fraction(&self) -> Option<f32> {
        let total = self.total.load(Ordering::Relaxed);
        (total > 0).then(|| (self.done.load(Ordering::Relaxed) as f32 / total as f32).min(1.0))
    }

    /// Calls the solve off: it stops at its next frame or adjustment and solves nothing.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    fn set_total(&self, n: u64) {
        self.done.store(0, Ordering::Relaxed);
        self.total.store(n, Ordering::Relaxed);
    }

    fn step(&self, n: u64) {
        self.done.fetch_add(n, Ordering::Relaxed);
    }

    /// The solve is over: the bar at its end.
    fn finish(&self) {
        self.done.fetch_max(self.total.load(Ordering::Relaxed), Ordering::Relaxed);
    }
}

/// Iterations of the adjustments: of the initial pair, during the registration, after it (three
/// with outlier rejection) and the last one. Each frame registered is a step of the progress,
/// each adjustment `steps(iterations)`: one per iteration up to that, the rest told at once
/// when it converges (most converge within half their iterations: the bar moves on steadily).
const INIT_ITERS: usize = 20;
const GROW_ITERS: usize = 15;
const PASS_ITERS: usize = 40;
const LAST_ITERS: usize = 60;
const PASSES: usize = 3;

/// Steps of the progress of an adjustment of at most `iters` iterations.
const fn steps(iters: usize) -> u64 {
    iters.div_ceil(2) as u64
}

/// The adjustments made while `n` frames are registered one by one (`Recon::register_rest`): one
/// each time the solved part grows by four frames and a quarter.
fn growth_bundles(n: usize) -> u64 {
    let (mut last, mut count) = (2usize, 0u64);
    for reg in 3..=n {
        if reg >= last + 4 && reg * 4 >= last * 5 {
            count += 1;
            last = reg;
        }
    }
    count
}

/// Steps of the progress of a start solving `n` frames, its final adjustments included.
fn start_share(n: usize) -> u64 {
    n as u64 + steps(INIT_ITERS) + steps(GROW_ITERS) * growth_bundles(n) + FINISH_STEPS
}

/// Steps of the final adjustments (`Recon::finish`).
const FINISH_STEPS: u64 = PASSES as u64 * steps(PASS_ITERS) + steps(LAST_ITERS);

/// A shot of at most this many frames is solved on all of them; a longer one on keyframes.
const KEY_ALL: usize = 150;
/// Keyframes wanted at least and at most (the overlap asked of consecutive ones is raised or
/// lowered until they fit).
const KEY_MIN: usize = 40;
const KEY_MAX: usize = 90;
/// Tracks two consecutive keyframes share at least (unless the first sees fewer).
const KEY_MIN_SHARED: usize = 40;

/// The shot's frames, in order.
fn frame_list(input: &SolveInput) -> Vec<i32> {
    let mut frames: Vec<i32> = input.tracks.iter().flat_map(|t| t.obs.iter().map(|o| o.0)).collect();
    frames.sort_unstable();
    frames.dedup();
    frames
}

/// Keyframes of the shot: the first frame, then each time the frame furthest on that still
/// shares a part of the last keyframe's tracks (70 %, more if that makes fewer than KEY_MIN
/// keyframes, less if more than KEY_MAX; at least KEY_MIN_SHARED tracks), the last frame always in. All the frames when
/// the shot has KEY_ALL or fewer (Mouragnon et al. 2006: a new keyframe when the tracks shared
/// with the last one fall under a threshold).
pub fn keyframes(input: &SolveInput) -> Vec<i32> {
    let frames = frame_list(input);
    if frames.len() <= KEY_ALL {
        return frames;
    }
    let index: BTreeMap<i32, usize> = frames.iter().enumerate().map(|(i, f)| (*f, i)).collect();
    // each track's first and last frame (index): a track covers the frames between
    let spans: Vec<(usize, usize)> =
        input.tracks.iter().filter(|t| t.obs.len() >= 2).map(|t| (index[&t.obs[0].0], index[&t.obs[t.obs.len() - 1].0])).collect();
    let n = frames.len();
    let mut alive: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (s, &(a, b)) in spans.iter().enumerate() {
        for f in alive.iter_mut().take(b + 1).skip(a) {
            f.push(s);
        }
    }
    let pick = |share: f64| -> Vec<usize> {
        let mut keys = vec![0usize];
        let mut k = 0usize;
        while k + 1 < n {
            let need = ((share * alive[k].len() as f64).ceil() as usize).max(KEY_MIN_SHARED.min(alive[k].len()));
            let mut j = k + 1;
            while j + 1 < n && alive[k].iter().filter(|&&s| spans[s].1 > j).count() >= need {
                j += 1;
            }
            keys.push(j);
            k = j;
        }
        keys
    };
    let mut share = 0.7;
    let mut keys = pick(share);
    while keys.len() < KEY_MIN && share < 0.94 {
        share += 0.05;
        keys = pick(share);
    }
    while keys.len() > KEY_MAX && share > 0.35 {
        share -= 0.1;
        keys = pick(share);
    }
    keys.into_iter().map(|i| frames[i]).collect()
}

/// `input` seen on the frames `keys` (sorted) only.
fn restrict(input: &SolveInput, keys: &[i32]) -> SolveInput {
    let tracks =
        input.tracks.iter().map(|t| SolveTrack { obs: t.obs.iter().filter(|o| keys.binary_search(&o.0).is_ok()).copied().collect() }).collect();
    SolveInput { tracks, progress: input.progress.clone(), ..input.clone() }
}

impl SolveInput {
    pub fn new(width: u32, height: u32, tracks: Vec<SolveTrack>) -> SolveInput {
        SolveInput { width, height, tracks, focal: FocalMode::Unknown, distortion: 1, mode: Mode::Auto, seed: 1, progress: None }
    }
}

/// The solved camera and points.
#[derive(Clone, Debug, Default)]
pub struct Solution {
    pub k: Intrinsics,
    /// Pose of each solved frame (world → camera).
    pub poses: BTreeMap<i32, Pose>,
    /// 3D point of each input track (a unit direction for a rotation-only solve), None when
    /// the track was not solved or was rejected.
    pub points: Vec<Option<V3>>,
    /// For each track, each observation kept (false: rejected as an outlier).
    pub inliers: Vec<Vec<bool>>,
    /// Reprojection RMS (pixels) of each solved track over its kept observations.
    pub track_error: Vec<Option<f64>>,
    /// Reprojection RMS (pixels) of each solved frame.
    pub frame_error: BTreeMap<i32, f64>,
    /// Over every kept observation.
    pub rms: f64,
    pub rotation_only: bool,
    /// The focal length and distortion could be measured (false: held at their start, the
    /// camera moving too little).
    pub lens_solved: bool,
    /// Standard deviation of the solved focal length (pixels; 0 when it was not solved): large
    /// when the shot hardly shows it (a sideways move without rotation, little depth).
    pub focal_sigma: f64,
    /// What the solve did, step by step (English).
    pub log: Vec<String>,
}

impl Solution {
    /// Observations kept.
    pub fn inlier_count(&self) -> usize {
        self.points.iter().zip(&self.inliers).filter(|(p, _)| p.is_some()).map(|(_, v)| v.iter().filter(|b| **b).count()).sum()
    }
}

/// Thresholds (pixels, degrees).
const INIT_THR: f64 = 1.5;
const PNP_THR: f64 = 4.0;
const TRI_THR: f64 = 4.0;
/// Rotation (degrees) a rotation-only shot needs for its focal length to be solved.
const MIN_TURN: f64 = 5.0;
/// Parallax needed of the initial pair (median), degrees.
const INIT_ANGLE: f64 = 0.7;

struct Recon<'a> {
    input: &'a SolveInput,
    frames: Vec<i32>,
    /// Per track: (frame index, pixel).
    tobs: Vec<Vec<(usize, [f64; 2])>>,
    /// Per frame: (track, observation index in the track).
    fobs: Vec<Vec<(usize, usize)>>,
    outlier: Vec<Vec<bool>>,
    poses: Vec<Option<Pose>>,
    points: Vec<Option<V3>>,
    k: Intrinsics,
    rotation: bool,
    /// The frame whose pose is the gauge.
    anchor: usize,
    log: Vec<String>,
    /// Largest median parallax (degrees) of the pairs tried for the start.
    init_angle: f64,
    /// Angle (degrees) a track's rays must make to be triangulated: up to 1°, less on a shot
    /// with little parallax.
    min_angle: f64,
    /// The camera turns too little for its lens to be measured: focal length and distortion held.
    lens_held: bool,
    /// The distortion went to its limit (it fitted things that move): held at none.
    distortion_held: bool,
    focal_sigma: f64,
    /// Progress steps this start has told (frames, adjustment iterations), out of its share.
    told: u64,
    share: u64,
    /// Steps per adjustment iteration.
    iter_steps: u64,
}

impl<'a> Recon<'a> {
    fn new(input: &'a SolveInput, f: f64, rotation: bool) -> Recon<'a> {
        let mut frames: Vec<i32> = input.tracks.iter().flat_map(|t| t.obs.iter().map(|o| o.0)).collect();
        frames.sort_unstable();
        frames.dedup();
        let index: BTreeMap<i32, usize> = frames.iter().enumerate().map(|(i, f)| (*f, i)).collect();
        let tobs: Vec<Vec<(usize, [f64; 2])>> = input.tracks.iter().map(|t| t.obs.iter().map(|(f, p)| (index[f], *p)).collect()).collect();
        let mut fobs = vec![Vec::new(); frames.len()];
        for (t, ob) in tobs.iter().enumerate() {
            for (k, (fi, _)) in ob.iter().enumerate() {
                fobs[*fi].push((t, k));
            }
        }
        let outlier = tobs.iter().map(|o| vec![false; o.len()]).collect();
        let n = frames.len();
        Recon {
            input,
            frames,
            outlier,
            poses: vec![None; n],
            points: vec![None; tobs.len()],
            tobs,
            fobs,
            k: Intrinsics::new(f, input.width, input.height),
            rotation,
            anchor: 0,
            log: Vec::new(),
            init_angle: 0.0,
            min_angle: 1.0,
            lens_held: false,
            distortion_held: false,
            focal_sigma: 0.0,
            told: 0,
            // a rotation-only start is cheap (no triangulation, translations held): a smaller
            // share, so that the bar does not jump when it ends
            share: if rotation { start_share(n) / 4 } else { start_share(n) },
            iter_steps: 1,
        }
    }

    /// The solve of every frame of `input`, from `key`'s solve of its keyframes (same tracks):
    /// its poses, points, rejections and lens carried over, the other frames still to register.
    fn from_keys(input: &'a SolveInput, key: &Recon, log: Vec<String>) -> Recon<'a> {
        let mut r = Recon::new(input, key.k.f, key.rotation);
        r.k = key.k;
        r.log = log;
        r.init_angle = key.init_angle;
        r.min_angle = key.min_angle;
        r.lens_held = key.lens_held;
        r.distortion_held = key.distortion_held;
        let index: BTreeMap<i32, usize> = r.frames.iter().enumerate().map(|(i, f)| (*f, i)).collect();
        for (i, p) in key.poses.iter().enumerate() {
            if let Some(p) = p {
                r.poses[index[&key.frames[i]]] = Some(*p);
            }
        }
        r.anchor = index[&key.frames[key.anchor]];
        r.points = key.points.clone();
        for t in 0..r.tobs.len() {
            let rejected = key.points[t].is_none() && !key.outlier[t].is_empty() && key.outlier[t].iter().all(|o| *o);
            if rejected {
                r.outlier[t].iter_mut().for_each(|o| *o = true);
                continue;
            }
            for (k, (fi, _)) in key.tobs[t].iter().enumerate() {
                if key.outlier[t][k] {
                    let f = index[&key.frames[*fi]];
                    if let Some(j) = r.tobs[t].iter().position(|o| o.0 == f) {
                        r.outlier[t][j] = true;
                    }
                }
            }
        }
        r
    }

    fn norm(&self, p: [f64; 2]) -> [f64; 2] {
        self.k.to_normalized(p)
    }

    /// Correspondences of tracks seen (not rejected) on frames `a` and `b`: (track, pixel a, pixel b).
    fn common(&self, a: usize, b: usize) -> Vec<(usize, [f64; 2], [f64; 2])> {
        let mut at: BTreeMap<usize, [f64; 2]> = BTreeMap::new();
        for &(t, k) in &self.fobs[a] {
            if !self.outlier[t][k] {
                at.insert(t, self.tobs[t][k].1);
            }
        }
        let mut v = Vec::new();
        for &(t, k) in &self.fobs[b] {
            if self.outlier[t][k] {
                continue;
            }
            if let Some(pa) = at.get(&t) {
                v.push((t, *pa, self.tobs[t][k].1));
            }
        }
        v
    }

    /// Relative pose of frames a → b: (pose, inlier tracks, median parallax in degrees).
    fn pair(&self, a: usize, b: usize, seed: u64) -> Option<(Pose, Vec<usize>, f64)> {
        let c = self.common(a, b);
        if c.len() < 30 {
            return None;
        }
        let na: Vec<[f64; 2]> = c.iter().map(|x| self.norm(x.1)).collect();
        let nb: Vec<[f64; 2]> = c.iter().map(|x| self.norm(x.2)).collect();
        let thr = INIT_THR / self.k.f;
        let found = ransac(
            c.len(),
            5,
            thr * thr,
            400,
            seed,
            |s| {
                let a5: Vec<[f64; 2]> = s.iter().map(|&i| na[i]).collect();
                let b5: Vec<[f64; 2]> = s.iter().map(|&i| nb[i]).collect();
                five_point::essentials(&a5, &b5)
            },
            |e, i| five_point::sampson(e, na[i], nb[i]),
        )?;
        let ia: Vec<[f64; 2]> = found.inliers.iter().map(|&i| na[i]).collect();
        let ib: Vec<[f64; 2]> = found.inliers.iter().map(|&i| nb[i]).collect();
        let (pose, _) = five_point::choose_pose(&found.model, &ia, &ib);
        let mut angles = Vec::new();
        let mut keep = Vec::new();
        let cb = pose.centre();
        for (j, &i) in found.inliers.iter().enumerate() {
            let Some(x) = triangulate(&[&Pose::IDENTITY, &pose], &[ia[j], ib[j]]) else { continue };
            if x.z <= 0.0 || pose.apply(&x).z <= 0.0 {
                continue;
            }
            angles.push(max_angle_deg(&[V3::zeros(), cb], &x));
            keep.push(c[i].0);
        }
        if keep.len() < 30 {
            return None;
        }
        angles.sort_by(f64::total_cmp);
        Some((pose, keep, angles[angles.len() / 2]))
    }

    /// The initial pair: frames, pose of the second relative to the first, inlier tracks.
    fn init_general(&mut self) -> bool {
        let n = self.frames.len();
        if n < 2 {
            return false;
        }
        let mut cands = Vec::new();
        let step = (n / 12).max(1);
        for a in (0..n).step_by(step) {
            let mut d = 2usize;
            while a + d < n {
                cands.push((a, a + d));
                d = d * 3 / 2 + 1;
            }
            // the widest baselines too (a short move over the whole shot)
            if a + 2 < n {
                cands.push((a, n - 1));
                cands.push((0, n - 1 - a));
            }
        }
        cands.sort_unstable();
        cands.dedup();
        let seed = self.input.seed;
        let results: Vec<(usize, usize, Pose, Vec<usize>, f64)> =
            cands.par_iter().filter_map(|&(a, b)| self.pair(a, b, seed ^ (a * 7919 + b) as u64).map(|(p, i, ang)| (a, b, p, i, ang))).collect();
        let best = results.iter().filter(|r| r.4 >= INIT_ANGLE).max_by(|x, y| {
            let s = |r: &(usize, usize, Pose, Vec<usize>, f64)| r.3.len() as f64 * r.4.min(5.0);
            s(x).total_cmp(&s(y))
        });
        self.init_angle = results.iter().map(|r| r.4).fold(0.0, f64::max);
        let Some((a, b, pose, inl, ang)) = best.cloned() else {
            self.log.push(format!("no pair of frames with {INIT_ANGLE}° of parallax (largest {:.2}°)", self.init_angle));
            return false;
        };
        self.log.push(format!("initial pair: frames {} and {}, {} points, median parallax {:.1}°", self.frames[a], self.frames[b], inl.len(), ang));
        self.poses[a] = Some(Pose::IDENTITY);
        self.poses[b] = Some(pose);
        self.anchor = a;
        self.min_angle = (0.5 * ang).clamp(0.3, 1.0);
        for t in inl {
            self.triangulate_track(t, 0.25);
        }
        self.bundle(false, 20);
        true
    }

    /// Rotation-only start: the frame seeing the most tracks, its rays as directions.
    fn init_rotation(&mut self) -> bool {
        let Some(a) = (0..self.frames.len()).max_by_key(|&i| self.fobs[i].len()) else { return false };
        if self.fobs[a].len() < 8 {
            return false;
        }
        self.poses[a] = Some(Pose::IDENTITY);
        self.anchor = a;
        for &(t, k) in &self.fobs[a] {
            self.points[t] = Some(self.k.ray(self.tobs[t][k].1));
        }
        self.log.push(format!("rotation only: frame {} as reference, {} directions", self.frames[a], self.fobs[a].len()));
        true
    }

    /// Triangulates track `t` from the registered frames that see it; kept when it is in front
    /// of them, reprojects within TRI_THR and the rays make `min_angle` degrees or more.
    fn triangulate_track(&mut self, t: usize, min_angle: f64) -> bool {
        match self.triangulated(t, min_angle) {
            Some(x) => {
                self.points[t] = Some(x);
                true
            }
            None => false,
        }
    }

    /// The point `triangulate_track` finds.
    fn triangulated(&self, t: usize, min_angle: f64) -> Option<V3> {
        let mut ps = Vec::new();
        let mut os = Vec::new();
        let mut px = Vec::new();
        for (k, (fi, p)) in self.tobs[t].iter().enumerate() {
            if self.outlier[t][k] {
                continue;
            }
            if let Some(pose) = &self.poses[*fi] {
                ps.push(*pose);
                os.push(self.norm(*p));
                px.push(*p);
            }
        }
        if self.rotation {
            if ps.is_empty() {
                return None;
            }
            let mut d = V3::zeros();
            for (pose, o) in ps.iter().zip(&os) {
                d += pose.r.transpose() * V3::new(o[0], o[1], 1.0).normalize();
            }
            return Some(d.normalize());
        }
        if ps.len() < 2 {
            return None;
        }
        // a long track: a sample of its views is enough for the linear estimate
        let (ps_s, os_s): (Vec<Pose>, Vec<[f64; 2]>) = if ps.len() > 12 {
            let step = ps.len() as f64 / 12.0;
            (0..12)
                .map(|i| ((i as f64 * step) as usize).min(ps.len() - 1))
                .map(|i| (ps[i], os[i]))
                .chain(std::iter::once((ps[ps.len() - 1], os[os.len() - 1])))
                .unzip()
        } else {
            (ps.clone(), os.clone())
        };
        let refs: Vec<&Pose> = ps_s.iter().collect();
        let x = triangulate(&refs, &os_s)?;
        let mut bad = 0;
        for (pose, p) in ps.iter().zip(&px) {
            match pose.project(&self.k, &x) {
                Some(q) if (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) < TRI_THR * TRI_THR => {}
                _ => bad += 1,
            }
        }
        if bad * 5 > ps.len() {
            return None;
        }
        let cs: Vec<V3> = [ps[0], ps[ps.len() / 2], ps[ps.len() - 1]].iter().map(|p| p.centre()).collect();
        if max_angle_deg(&cs, &x) < min_angle {
            return None;
        }
        Some(x)
    }

    /// Triangulates, on every core, the tracks neither solved nor rejected.
    fn triangulate_all(&mut self) {
        let found: Vec<(usize, V3)> = (0..self.tobs.len())
            .into_par_iter()
            .filter(|&t| self.points[t].is_none() && self.outlier[t].iter().any(|o| !o))
            .filter_map(|t| self.triangulated(t, self.min_angle).map(|x| (t, x)))
            .collect();
        for (t, x) in found {
            self.points[t] = Some(x);
        }
    }

    /// Registers one more frame; false when none can be.
    fn register_next(&mut self, failed: &mut [bool]) -> Option<usize> {
        // the unregistered frame with the most triangulated tracks
        let mut cands: Vec<(usize, usize)> = (0..self.frames.len())
            .filter(|&i| self.poses[i].is_none() && !failed[i])
            .map(|i| (i, self.fobs[i].iter().filter(|&&(t, k)| self.points[t].is_some() && !self.outlier[t][k]).count()))
            .filter(|c| c.1 >= 8)
            .collect();
        cands.sort_by_key(|c| std::cmp::Reverse(c.1));
        for &(fi, _) in cands.iter().take(3) {
            if let Some(p) = self.resection(fi) {
                self.poses[fi] = Some(p);
                return Some(fi);
            }
            failed[fi] = true;
        }
        None
    }

    /// Pose of frame `fi` from its triangulated tracks.
    fn resection(&self, fi: usize) -> Option<Pose> {
        let corr: Vec<(V3, [f64; 2])> = self.fobs[fi]
            .iter()
            .filter(|&&(t, k)| !self.outlier[t][k])
            .filter_map(|&(t, k)| Some((self.points[t]?, self.norm(self.tobs[t][k].1))))
            .collect();
        let n = corr.len();
        let thr = PNP_THR / self.k.f;
        let seed = self.input.seed ^ (fi as u64 * 104729);
        if self.rotation {
            // R d = ray for unit directions d: two pairs fix the rotation (Kabsch)
            let rays: Vec<V3> = corr.iter().map(|c| V3::new(c.1[0], c.1[1], 1.0).normalize()).collect();
            let fit = |idx: &[usize]| -> Vec<M3> {
                let mut m = M3::zeros();
                for &i in idx {
                    m += rays[i] * corr[i].0.transpose();
                }
                vec![nearest_rotation(&m)]
            };
            let err = |r: &M3, i: usize| -> f64 {
                let c = r * corr[i].0;
                if c.z <= 1e-9 {
                    return f64::MAX;
                }
                (c.x / c.z - corr[i].1[0]).powi(2) + (c.y / c.z - corr[i].1[1]).powi(2)
            };
            let found = ransac(n, 2, thr * thr, 300, seed, |s| fit(s), err)?;
            if found.inliers.len() < 8 || found.inliers.len() * 4 < n {
                return None;
            }
            let r = fit(&found.inliers).remove(0);
            return Some(Pose { r, t: V3::zeros() });
        }
        let pw: Vec<V3> = corr.iter().map(|c| c.0).collect();
        let uv: Vec<[f64; 2]> = corr.iter().map(|c| c.1).collect();
        let err = |p: &Pose, i: usize| -> f64 {
            let c = p.apply(&pw[i]);
            if c.z <= 1e-9 {
                return f64::MAX;
            }
            (c.x / c.z - uv[i][0]).powi(2) + (c.y / c.z - uv[i][1]).powi(2)
        };
        let found = ransac(
            n,
            6,
            thr * thr,
            300,
            seed,
            |s| {
                let a: Vec<V3> = s.iter().map(|&i| pw[i]).collect();
                let b: Vec<[f64; 2]> = s.iter().map(|&i| uv[i]).collect();
                epnp::epnp(&a, &b).into_iter().collect()
            },
            err,
        )?;
        if found.inliers.len() < 8 || found.inliers.len() * 4 < n {
            return None;
        }
        let a: Vec<V3> = found.inliers.iter().map(|&i| pw[i]).collect();
        let b: Vec<[f64; 2]> = found.inliers.iter().map(|&i| uv[i]).collect();
        let p = epnp::epnp(&a, &b).filter(|p| a.iter().zip(&b).filter(|(x, _)| p.apply(x).z > 0.0).count() * 2 > a.len()).unwrap_or(found.model);
        Some(epnp::refine(&p, &pw, &uv, 2.0 / self.k.f, 15))
    }

    /// Observations of the registered frames on solved tracks.
    fn observations(&self) -> Vec<Obs> {
        let mut v = Vec::new();
        for (t, ob) in self.tobs.iter().enumerate() {
            if self.points[t].is_none() {
                continue;
            }
            for (k, (fi, p)) in ob.iter().enumerate() {
                if !self.outlier[t][k] && self.poses[*fi].is_some() {
                    v.push(Obs { cam: *fi, pt: t, xy: *p });
                }
            }
        }
        v
    }

    /// Bundle adjustment of everything solved; with the lens when `lens`.
    fn bundle(&mut self, lens: bool, iters: usize) -> ba::Report {
        let obs = self.observations();
        let mut poses: Vec<Pose> = self.poses.iter().map(|p| p.unwrap_or(Pose::IDENTITY)).collect();
        let mut pts: Vec<V3> = self.points.iter().map(|p| p.unwrap_or(V3::zeros())).collect();
        let mut fixed = vec![false; poses.len()];
        fixed[self.anchor] = true;
        let refine = if lens && !self.lens_held {
            let d = if self.distortion_held { 0 } else { self.input.distortion };
            [!matches!(self.input.focal, FocalMode::Known(_)), d >= 1, d >= 2]
        } else {
            [false; 3]
        };
        let focal_prior = match self.input.focal {
            FocalMode::Prior(f) => Some((f, 0.03 * f)),
            _ => None,
        };
        let mut k = self.k;
        // each iteration a step of the progress (within this start's share)
        let told = AtomicU64::new(self.told);
        let ticks = AtomicU64::new(0);
        let budget = steps(iters);
        let (share, unit, progress) = (self.share, self.iter_steps, self.input.progress.clone());
        let tick = || match &progress {
            Some(p) => {
                if ticks.fetch_add(1, Ordering::Relaxed) < budget {
                    let t = told.load(Ordering::Relaxed);
                    let add = unit.min(share.saturating_sub(t));
                    p.step(add);
                    told.store(t + add, Ordering::Relaxed);
                }
                !p.cancelled()
            }
            None => true,
        };
        let rep = ba::adjust_with(
            &mut poses,
            &mut pts,
            &mut k,
            &obs,
            &ba::Options { fixed_cams: fixed, rotation_only: self.rotation, refine, focal_prior, huber: 2.0, max_iters: iters, ..Default::default() },
            &tick,
        );
        self.told = told.into_inner();
        // the steps of the iterations it did not need
        self.tell(unit * budget.saturating_sub(ticks.into_inner()));
        self.k = k;
        for (i, p) in self.poses.iter_mut().enumerate() {
            if p.is_some() {
                *p = Some(poses[i]);
            }
        }
        for (i, p) in self.points.iter_mut().enumerate() {
            if p.is_some() {
                *p = Some(pts[i]);
            }
        }
        rep
    }

    /// Rejects observations beyond `thr` pixels, then the tracks left with fewer than two
    /// observations (or three for a rotation solve) or mostly rejected. Returns how many
    /// observations were rejected.
    fn reject(&mut self, thr: f64) -> usize {
        let mut count = 0;
        for t in 0..self.tobs.len() {
            let Some(x) = self.points[t] else { continue };
            let (mut seen, mut bad) = (0, 0);
            for k in 0..self.tobs[t].len() {
                let (fi, p) = self.tobs[t][k];
                let Some(pose) = &self.poses[fi] else { continue };
                if self.outlier[t][k] {
                    bad += 1;
                    seen += 1;
                    continue;
                }
                seen += 1;
                let e = pose.project(&self.k, &x).map_or(f64::MAX, |q| ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt());
                if e > thr {
                    self.outlier[t][k] = true;
                    bad += 1;
                    count += 1;
                }
            }
            if seen - bad < 2 || bad * 3 > seen {
                // mostly wrong: a moving point or a track that slid
                self.points[t] = None;
                for k in 0..self.tobs[t].len() {
                    self.outlier[t][k] = true;
                }
            }
        }
        count
    }

    /// `n` steps of progress (frames registered, adjustment iterations), within the share.
    fn tell(&mut self, n: u64) {
        if let Some(p) = &self.input.progress {
            let add = n.min(self.share.saturating_sub(self.told));
            p.step(add);
            self.told += add;
        }
    }

    /// This start is over (done, failed or called off): the rest of its share of the progress.
    fn tell_rest(&mut self) {
        if let Some(p) = &self.input.progress {
            p.step(self.share.saturating_sub(self.told));
            self.told = self.share;
        }
    }

    fn cancelled(&self) -> bool {
        self.input.progress.as_ref().is_some_and(|p| p.cancelled())
    }

    fn run(&mut self) -> bool {
        let ok = self.incremental() && self.finish();
        self.tell_rest();
        ok
    }

    /// Registers the frames still without a pose: the best placed first (most solved points
    /// seen), points triangulated as frames come in; with `grow`, an adjustment each time the
    /// solved part grows by a quarter. A frame that fails is tried again once new points are in.
    fn register_rest(&mut self, grow: bool) -> bool {
        let mut failed = vec![false; self.frames.len()];
        let mut last_ba = self.poses.iter().filter(|p| p.is_some()).count().max(2);
        loop {
            if self.cancelled() {
                return false;
            }
            let Some(fi) = self.register_next(&mut failed) else {
                // points triangulated since may let a failed frame through
                if failed.iter().any(|f| *f) {
                    let before = self.points.iter().filter(|p| p.is_some()).count();
                    self.triangulate_all();
                    let after = self.points.iter().filter(|p| p.is_some()).count();
                    if after > before {
                        failed.iter_mut().for_each(|f| *f = false);
                        if self.register_next(&mut failed).is_some() {
                            self.tell(1);
                            continue;
                        }
                    }
                }
                break;
            };
            self.tell(1);
            for (t, _) in self.fobs[fi].clone() {
                if self.points[t].is_none() {
                    self.triangulate_track(t, self.min_angle);
                }
            }
            let reg = self.poses.iter().filter(|p| p.is_some()).count();
            if grow && reg >= last_ba + 4 && reg * 4 >= last_ba * 5 {
                // the lens: once ten frames are in, and for a rotation only at the end (when it
                // is known whether the camera turns enough to show it)
                self.bundle(reg >= 10 && !self.rotation, GROW_ITERS);
                self.reject(12.0);
                last_ba = reg;
            }
        }
        true
    }

    /// The initial pair (or reference frame), then every frame registered.
    fn incremental(&mut self) -> bool {
        let ok = if self.rotation { self.init_rotation() } else { self.init_general() };
        if !ok || self.cancelled() || !self.register_rest(true) {
            return false;
        }
        let reg = self.poses.iter().filter(|p| p.is_some()).count();
        self.log.push(format!("{} of {} frames registered", reg, self.frames.len()));
        // a rotation-only shot turning a few degrees does not show its lens (Hartley 1994: the
        // focal length comes from the rotation): held where it started
        if self.rotation {
            let a = self.poses[self.anchor].map_or(M3::identity(), |p| p.r);
            let turn = self.poses.iter().flatten().map(|p| crate::camera::rotation_angle_deg(&a, &p.r)).fold(0.0, f64::max);
            if turn < MIN_TURN {
                self.lens_held = true;
                self.log.push(format!("the camera turns {turn:.1}° only: too little to measure the lens, focal length held at {:.0} px", self.k.f));
            }
        }
        true
    }

    /// The frames between the keyframes (this solve made by `from_keys`): each one's pose from
    /// the keyframes' points (resection, the points held), on every core; the tracks not solved
    /// yet triangulated; the frames that failed tried again as points come in.
    fn extend(&mut self) -> bool {
        let todo: Vec<usize> = (0..self.frames.len()).filter(|&i| self.poses[i].is_none()).collect();
        let done = AtomicU64::new(0);
        let found: Vec<(usize, Option<Pose>)> = todo
            .par_iter()
            .map(|&fi| {
                if self.cancelled() {
                    return (fi, None);
                }
                let p = self.resection(fi);
                if let (Some(pr), Some(_)) = (&self.input.progress, &p) {
                    pr.step(1);
                    done.fetch_add(1, Ordering::Relaxed);
                }
                (fi, p)
            })
            .collect();
        self.told += done.into_inner();
        if self.cancelled() {
            return false;
        }
        for (fi, p) in found {
            self.poses[fi] = p;
        }
        self.triangulate_all();
        if !self.register_rest(false) {
            return false;
        }
        let reg = self.poses.iter().filter(|p| p.is_some()).count();
        self.log.push(format!("{} of {} frames registered against the keyframes' points", reg, self.frames.len()));
        true
    }

    /// The final adjustments with the lens, each followed by the outlier rejection.
    fn finish(&mut self) -> bool {
        for (pass, thr) in [(0, 6.0f64), (1, 3.0), (2, 2.5)] {
            if self.cancelled() {
                return false;
            }
            let rep = self.bundle(true, PASS_ITERS);
            let r = self.reject(thr.max(3.0 * rep.rms));
            self.triangulate_all();
            self.log.push(format!(
                "adjustment {}: rms {:.3} px, focal {:.1} px, k1 {:.4}, {} observations rejected",
                pass + 1,
                rep.rms,
                self.k.f,
                self.k.k1,
                r
            ));
        }
        if self.cancelled() {
            return false;
        }
        let mut rep = self.bundle(true, LAST_ITERS);
        if self.k.k1.abs() >= ba::K_MAX - 1e-9 || self.k.k2.abs() >= ba::K_MAX - 1e-9 {
            // a distortion at its limit is never a lens: what moves pulled it there
            self.k.k1 = 0.0;
            self.k.k2 = 0.0;
            self.distortion_held = true;
            rep = self.bundle(true, LAST_ITERS);
            self.log.push("the distortion went to its limit: held at none".into());
        }
        if self.cancelled() {
            return false;
        }
        self.focal_sigma = rep.lens_sigma[0];
        self.log.push(format!("final: rms {:.3} px, focal {:.1} ± {:.1} px", rep.rms, self.k.f, self.focal_sigma));
        if self.focal_sigma > 0.05 * self.k.f {
            self.log.push("the shot hardly shows the focal length (a sideways move without rotation, little depth): give it if it is known".into());
        }
        if rep.rms > 1.5 {
            self.log.push("the solve fits the tracks poorly: things moving in the plate (mask them) or tracks sliding".into());
        }
        true
    }

    fn solution(&self) -> Solution {
        let mut s = Solution {
            k: self.k,
            rotation_only: self.rotation,
            lens_solved: !self.lens_held,
            focal_sigma: self.focal_sigma,
            log: self.log.clone(),
            ..Default::default()
        };
        for (i, p) in self.poses.iter().enumerate() {
            if let Some(p) = p {
                s.poses.insert(self.frames[i], *p);
            }
        }
        let mut fe: Vec<(f64, usize)> = vec![(0.0, 0); self.frames.len()];
        let (mut tot, mut n) = (0.0, 0usize);
        for t in 0..self.tobs.len() {
            let x = self.points[t];
            s.points.push(x);
            let mut inl = Vec::new();
            let (mut te, mut tn) = (0.0, 0usize);
            for (k, (fi, p)) in self.tobs[t].iter().enumerate() {
                let keep = x.is_some() && !self.outlier[t][k];
                inl.push(keep && self.poses[*fi].is_some());
                if !keep {
                    continue;
                }
                let (Some(x), Some(pose)) = (x, &self.poses[*fi]) else { continue };
                if let Some(q) = pose.project(&self.k, &x) {
                    let e2 = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2);
                    te += e2;
                    tn += 1;
                    fe[*fi].0 += e2;
                    fe[*fi].1 += 1;
                }
            }
            s.inliers.push(inl);
            s.track_error.push((tn > 0).then(|| (te / tn as f64).sqrt()));
            tot += te;
            n += tn;
        }
        for (i, (e, c)) in fe.iter().enumerate() {
            if *c > 0 && self.poses[i].is_some() {
                s.frame_error.insert(self.frames[i], (e / *c as f64).sqrt());
            }
        }
        s.rms = (tot / n.max(1) as f64).sqrt();
        s
    }
}

/// Focal lengths (pixels) to start from when it is unknown: horizontal fields of view from 25°
/// to 80°.
fn focal_candidates(width: u32) -> Vec<f64> {
    [25.0f64, 38.0, 52.0, 66.0, 80.0].iter().map(|fov| width as f64 / 2.0 / (fov.to_radians() / 2.0).tan()).collect()
}

/// The focal lengths a solve starts from.
fn starts(input: &SolveInput) -> Vec<f64> {
    match input.focal {
        FocalMode::Known(f) | FocalMode::Prior(f) => vec![f],
        FocalMode::Unknown => focal_candidates(input.width),
    }
}

/// One solve per starting focal length (in parallel), the best kept, with its reconstruction.
fn solve_mode(input: &SolveInput, rotation: bool) -> Option<(Solution, Recon<'_>)> {
    let starts = starts(input);
    let mut runs: Vec<(Solution, Recon)> = starts
        .par_iter()
        .filter_map(|&f| {
            let mut r = Recon::new(input, f, rotation);
            let ok = r.run();
            let mut s = r.solution();
            s.log.insert(0, format!("start with focal {f:.0} px ({})", if rotation { "rotation only" } else { "general motion" }));
            (ok && s.poses.len() >= 2).then_some((s, r))
        })
        .collect();
    let max_inl = runs.iter().map(|r| r.0.inlier_count()).max()?;
    let max_frames = runs.iter().map(|r| r.0.poses.len()).max()?;
    // a lens no run could measure: the start in the middle of the range (a 52° field of view)
    if runs.iter().all(|r| !r.0.lens_solved) && starts.len() > 1 {
        let mid = starts[starts.len() / 2];
        if let Some(i) = runs.iter().position(|r| (r.0.k.f - mid).abs() < 1e-6 * mid) {
            return Some(runs.swap_remove(i));
        }
    }
    // the most frames solved, then the best reprojection among runs keeping most observations
    let best = runs
        .iter()
        .enumerate()
        .filter(|(_, r)| r.0.poses.len() * 10 >= max_frames * 9 && r.0.inlier_count() * 10 >= max_inl * 8)
        .min_by(|a, b| a.1 .0.rms.total_cmp(&b.1 .0.rms))?
        .0;
    Some(runs.swap_remove(best))
}

/// The input a solve can run on, or why it cannot: no image of size 0, a focal length (held or
/// the prior) that is a positive number, and only observations that are numbers (one that is not
/// spreads through every adjustment, and the solve then ends on NaN). Observations that are not
/// numbers are dropped, the rest of their track stays.
pub fn check_input(input: &SolveInput) -> Result<SolveInput, String> {
    if input.width == 0 || input.height == 0 {
        return Err(format!("the image is {} x {} pixels", input.width, input.height));
    }
    if let FocalMode::Known(f) | FocalMode::Prior(f) = input.focal {
        if !(f.is_finite() && f > 0.0) {
            return Err(format!("the focal length is {f} pixels (a positive number is needed)"));
        }
    }
    let tracks = input
        .tracks
        .iter()
        .map(|t| SolveTrack { obs: t.obs.iter().filter(|(_, p)| p[0].is_finite() && p[1].is_finite()).copied().collect() })
        .collect();
    Ok(SolveInput { width: input.width, height: input.height, tracks, focal: input.focal, distortion: input.distortion, mode: input.mode, seed: input.seed, progress: input.progress.clone() })
}

/// Solves the camera of a shot from its tracks. None for an input `check_input` refuses, as for
/// a shot that cannot be solved.
pub fn solve(input: &SolveInput) -> Option<Solution> {
    let input = &check_input(input).ok()?;
    let frames = frame_list(input);
    let keys = keyframes(input);
    let key_input = (keys.len() < frames.len()).then(|| restrict(input, &keys));
    // the steps of the frames between the keyframes and of the final adjustments over all,
    // whose iterations cost more than a keyframe start's by about (frames / keyframes)^1.7 (the
    // reduced camera system grows with the frames, its factorization faster; measured on a
    // 480-frame shot, 48 keyframes: an iteration over all frames about 50 times one over the keyframes)
    let full_steps = (frames.len() as f64 / keys.len().max(1) as f64).powf(1.7).ceil() as u64;
    let full_share = if key_input.is_some() { (frames.len() - keys.len()) as u64 + full_steps * FINISH_STEPS } else { 0 };
    if let Some(p) = &input.progress {
        let per_start = match input.mode {
            Mode::Auto => start_share(keys.len()) + start_share(keys.len()) / 4,
            Mode::General => start_share(keys.len()),
            Mode::Rotation => start_share(keys.len()) / 4,
        };
        p.set_total(starts(input).len() as u64 * per_start + full_share);
    }
    let sol = match &key_input {
        None => solve_modes(input).map(|r| r.0),
        Some(kin) => solve_modes(kin).and_then(|(sol, key)| {
            let mut log = sol.log;
            log.insert(0, format!("{} keyframes of {} frames", keys.len(), frames.len()));
            let mut full = Recon::from_keys(input, &key, log);
            full.share = full_share;
            full.iter_steps = full_steps;
            let ok = full.extend() && full.finish();
            full.tell_rest();
            ok.then(|| full.solution())
        }),
    };
    let cancelled = input.progress.as_ref().is_some_and(|p| p.cancelled());
    if let Some(p) = &input.progress {
        if !cancelled {
            p.finish();
        }
    }
    if cancelled {
        return None;
    }
    sol
}

fn solve_modes(input: &SolveInput) -> Option<(Solution, Recon<'_>)> {
    match input.mode {
        Mode::General => solve_mode(input, false),
        Mode::Rotation => solve_mode(input, true),
        Mode::Auto => {
            let general = solve_mode(input, false);
            // the rotation-only solve competes (it is cheap): a pan's parallax is noise, the
            // general solve cannot tell it
            let rot = solve_mode(input, true);
            match (general, rot) {
                (Some(g), Some(r)) => {
                    let keep_rot =
                        r.0.poses.len() >= g.0.poses.len() && r.0.inlier_count() * 10 >= g.0.inlier_count() * 9 && r.0.rms <= g.0.rms * 1.25 + 0.05;
                    let line = format!(
                        "general motion rms {:.3} px, rotation only rms {:.3} px: {}",
                        g.0.rms,
                        r.0.rms,
                        if keep_rot { "kept the rotation" } else { "kept the general motion" }
                    );
                    let mut s = if keep_rot { r } else { g };
                    s.0.log.push(line);
                    Some(s)
                }
                (Some(g), None) => Some(g),
                (None, Some(r)) => Some(r),
                (None, None) => None,
            }
        }
    }
}

/// Homography inlier ratio between two frames' tracks (pixels): near 1 for a rotation alone or
/// a flat scene. Diagnostic.
pub fn homography_ratio(a: &[[f64; 2]], b: &[[f64; 2]], thr: f64, seed: u64) -> f64 {
    let n = a.len();
    let found = ransac(
        n,
        4,
        thr * thr,
        300,
        seed,
        |s| homography::fit(&s.iter().map(|&i| a[i]).collect::<Vec<_>>(), &s.iter().map(|&i| b[i]).collect::<Vec<_>>()).into_iter().collect(),
        |h, i| homography::error2(h, a[i], b[i]),
    );
    found.map_or(0.0, |f| f.inliers.len() as f64 / n.max(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn some_tracks() -> Vec<SolveTrack> {
        vec![SolveTrack { obs: vec![(1, [10.0, 20.0]), (2, [f64::NAN, 3.0]), (3, [1.0, f64::INFINITY]), (4, [5.0, 6.0])] }]
    }

    /// An empty image, a focal that is not a positive number: refused with a reason, not solved
    /// into NaN (or a panic).
    #[test]
    fn an_input_that_cannot_be_solved_says_why() {
        assert!(check_input(&SolveInput::new(0, 1080, some_tracks())).unwrap_err().contains("0 x 1080"));
        assert!(check_input(&SolveInput::new(1920, 0, some_tracks())).is_err());
        for f in [0.0, -5.0, f64::NAN, f64::INFINITY] {
            for focal in [FocalMode::Known(f), FocalMode::Prior(f)] {
                let input = SolveInput { focal, ..SolveInput::new(1920, 1080, some_tracks()) };
                assert!(check_input(&input).unwrap_err().contains("focal"), "{focal:?}");
                assert!(solve(&input).is_none());
            }
        }
        assert!(solve(&SolveInput::new(0, 0, some_tracks())).is_none());
        let ok = SolveInput { focal: FocalMode::Known(1500.0), ..SolveInput::new(1920, 1080, some_tracks()) };
        assert!(check_input(&ok).is_ok());
    }

    /// Observations that are not numbers are dropped; the others of their track stay.
    #[test]
    fn observations_that_are_not_numbers_are_dropped() {
        let clean = check_input(&SolveInput::new(1920, 1080, some_tracks())).unwrap();
        assert_eq!(clean.tracks[0].obs, vec![(1, [10.0, 20.0]), (4, [5.0, 6.0])]);
    }

    /// A long shot: the first and last frames are keyframes, consecutive keyframes share most
    /// tracks, and their number stays within bounds; a short shot keeps every frame.
    #[test]
    fn keyframes_of_a_long_shot() {
        // 400 frames, a track starting at every frame, 30 frames long (a few longer)
        let tracks: Vec<SolveTrack> = (0..400)
            .flat_map(|s| (0..3).map(move |k| (s, k)))
            .map(|(s, k)| SolveTrack { obs: (s..(s + 30 + 60 * (k == 0 && s % 7 == 0) as i32).min(400)).map(|f| (f + 1, [0.0, 0.0])).collect() })
            .collect();
        let input = SolveInput::new(1920, 1080, tracks);
        let keys = keyframes(&input);
        assert_eq!(keys.first(), Some(&1));
        assert_eq!(keys.last(), Some(&400));
        assert!((KEY_MIN..=KEY_MAX).contains(&keys.len()), "{} keyframes", keys.len());
        assert!(keys.windows(2).all(|w| w[1] - w[0] < 30), "{keys:?}");
        let short = SolveInput::new(
            1920,
            1080,
            input
                .tracks
                .iter()
                .filter(|t| t.obs[0].0 <= 100)
                .map(|t| SolveTrack { obs: t.obs.iter().filter(|o| o.0 <= 100).copied().collect() })
                .collect(),
        );
        assert_eq!(keyframes(&short).len(), 100);
    }
}
