//! Test bench: synthetic shots of a static scene filmed by a known camera, and the measures of
//! a solve against them.
//!
//! A shot is a cloud of 3D points and a camera path; each point is seen over a window of frames
//! (it enters and leaves the frame, it is hidden), its 2D position carries Gaussian noise, a few
//! observations jump elsewhere (false matches), a few points move (a passer-by). The measures:
//! the reprojection error, and the camera positions and orientations against the truth after
//! the similarity that best aligns them (a solve is only known up to one), and the focal error.

use crate::align::rotation_between;
use crate::camera::{exp_so3, rotation_angle_deg};
use crate::rng::Rng;
use crate::solve::{Solution, SolveTrack};
use crate::{Intrinsics, Pose, M3, V3};

/// The camera paths of the bench.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Case {
    /// Sideways travelling, 3 m, the camera turning slightly towards the scene.
    Dolly,
    /// Walking forward 4 m with a hand-held camera: bob, sway, jitter, a slow pan.
    Handheld,
    /// Tripod pan of 40° and a small tilt: rotation only.
    TripodPan,
    /// A nearly flat ground seen by a camera tilted down, moving sideways.
    Ground,
    /// A short sideways move (25 cm) on a scene 8 to 20 m away.
    ShortBaseline,
}

impl Case {
    pub const ALL: [Case; 5] = [Case::Dolly, Case::Handheld, Case::TripodPan, Case::Ground, Case::ShortBaseline];

    pub fn name(&self) -> &'static str {
        match self {
            Case::Dolly => "dolly",
            Case::Handheld => "handheld walk",
            Case::TripodPan => "tripod pan",
            Case::Ground => "ground plane",
            Case::ShortBaseline => "short baseline",
        }
    }
}

/// Noise and corruption of the observations.
#[derive(Clone, Copy, Debug)]
pub struct Corruption {
    /// Standard deviation of the 2D noise, pixels.
    pub noise: f64,
    /// Fraction of observations moved far away (false matches).
    pub outliers: f64,
    /// Fraction of points that move during their window.
    pub moving: f64,
}

impl Default for Corruption {
    fn default() -> Self {
        Corruption { noise: 0.5, outliers: 0.02, moving: 0.03 }
    }
}

/// A synthetic shot and its truth.
pub struct Shot {
    pub case: Case,
    pub width: u32,
    pub height: u32,
    pub k: Intrinsics,
    /// Pose of each frame (frames 1..=n).
    pub poses: Vec<Pose>,
    pub points: Vec<V3>,
    /// The point moves.
    pub moving: Vec<bool>,
    pub tracks: Vec<SolveTrack>,
    /// For each track and observation: a false match.
    pub corrupted: Vec<Vec<bool>>,
}

impl Shot {
    pub fn first_frame(&self) -> i32 {
        1
    }
}

fn look(yaw_deg: f64, pitch_deg: f64, roll_deg: f64) -> M3 {
    // camera to world: yaw around −y (y down: a positive yaw turns right), then pitch, then roll
    exp_so3(&V3::new(0.0, yaw_deg.to_radians(), 0.0))
        * exp_so3(&V3::new(-pitch_deg.to_radians(), 0.0, 0.0))
        * exp_so3(&V3::new(0.0, 0.0, roll_deg.to_radians()))
}

/// Builds the shot `case` (seeded: the same every time).
pub fn shot(case: Case, c: Corruption, seed: u64) -> Shot {
    let mut rng = Rng::new(seed ^ ((case as u64 + 1) * 0x1234_5678));
    let (width, height) = (1920u32, 1080u32);
    let k = Intrinsics { f: 1600.0, cx: 960.0, cy: 540.0, k1: -0.04, k2: 0.0 };
    let n: i32 = match case {
        Case::Handheld => 120,
        Case::ShortBaseline => 60,
        _ => 100,
    };
    // camera path (centre, camera-to-world rotation) at t in [0, 1]
    let mut jitter = V3::zeros();
    let mut poses = Vec::new();
    for i in 0..n {
        let t = i as f64 / (n - 1) as f64;
        let (cen, rot) = match case {
            Case::Dolly => (V3::new(-1.5 + 3.0 * t, 0.0, 0.0), look(-4.0 * (t - 0.5) * 2.0, 0.0, 0.0)),
            Case::Handheld => {
                jitter += V3::new(rng.normal(), rng.normal(), rng.normal()) * 0.15;
                jitter *= 0.9;
                let ph = t * 8.0 * std::f64::consts::PI;
                (V3::new(0.05 * (ph / 2.0).sin(), 0.03 * ph.sin(), 4.0 * t), look(10.0 * t + jitter.x, jitter.y, jitter.z * 0.5))
            }
            Case::TripodPan => (V3::zeros(), look(40.0 * t - 5.0, 5.0 * t, 0.0)),
            Case::Ground => (V3::new(-1.0 + 2.0 * t, 0.0, 0.0), look(5.0 * t, 15.0, 0.0)),
            Case::ShortBaseline => (V3::new(0.25 * t, 0.0, 0.0), look(0.0, 0.0, 0.0)),
        };
        poses.push(Pose::from_centre(rot, cen));
    }
    // points
    let npts = 700;
    let mut points = Vec::new();
    while points.len() < npts {
        let p = match case {
            Case::Dolly | Case::Handheld => V3::new(rng.range(-9.0, 9.0), rng.range(-4.0, 2.0), rng.range(6.0, 22.0)),
            Case::TripodPan => {
                let (yaw, pitch, d) = (rng.range(-40.0f64, 60.0).to_radians(), rng.range(-25.0f64, 25.0).to_radians(), rng.range(5.0, 40.0));
                V3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos()) * d
            }
            Case::Ground => V3::new(rng.range(-8.0, 8.0), 1.6 + 0.01 * rng.normal(), rng.range(2.5, 25.0)),
            Case::ShortBaseline => V3::new(rng.range(-8.0, 8.0), rng.range(-4.0, 4.0), rng.range(8.0, 20.0)),
        };
        points.push(p);
    }
    let moving: Vec<bool> = (0..npts).map(|_| rng.f64() < c.moving).collect();
    let velocity: Vec<V3> = (0..npts).map(|_| V3::new(rng.normal(), 0.2 * rng.normal(), rng.normal()) * 0.02).collect();
    let mut tracks = Vec::new();
    let mut corrupted = Vec::new();
    for j in 0..npts {
        // the window the point is tracked over
        let len = (rng.range(0.15, 1.0) * n as f64) as i32;
        let start = rng.range(-(len as f64) * 0.5, n as f64 - len as f64 * 0.5) as i32;
        let mut obs = Vec::new();
        let mut bad = Vec::new();
        for i in start.max(0)..(start + len).min(n) {
            let x = if moving[j] { points[j] + velocity[j] * (i - start.max(0)) as f64 } else { points[j] };
            let Some(q) = poses[i as usize].project(&k, &x) else { continue };
            if poses[i as usize].apply(&x).z < 0.5 || q[0] < 0.0 || q[1] < 0.0 || q[0] >= width as f64 || q[1] >= height as f64 {
                continue;
            }
            let mut q = [q[0] + c.noise * rng.normal(), q[1] + c.noise * rng.normal()];
            let out = rng.f64() < c.outliers;
            if out {
                let (a, r) = (rng.range(0.0, std::f64::consts::TAU), rng.range(15.0, 120.0));
                q = [q[0] + r * a.cos(), q[1] + r * a.sin()];
            }
            obs.push((i + 1, q));
            bad.push(out);
        }
        if obs.len() >= 2 {
            tracks.push(SolveTrack { obs });
            corrupted.push(bad);
        } else {
            tracks.push(SolveTrack { obs: Vec::new() });
            corrupted.push(Vec::new());
        }
    }
    Shot { case, width, height, k, poses, points, moving, tracks, corrupted }
}

/// A solve measured against the truth.
#[derive(Clone, Copy, Debug, Default)]
pub struct Measure {
    pub frames_solved: usize,
    pub frames: usize,
    /// Reprojection RMS of the observations kept, pixels.
    pub rms: f64,
    /// Mean camera position error after the similarity alignment, in % of the path length
    /// (the scene's own unit is lost: a solve has no scale); 0 for a rotation-only truth.
    pub position_pct: f64,
    /// Same, in scene units (metres) after the alignment.
    pub position: f64,
    /// Mean rotation error, degrees.
    pub rotation_deg: f64,
    pub focal_pct: f64,
    pub moving_rejected: usize,
    pub moving_total: usize,
    pub rotation_only: bool,
}

pub fn measure(shot: &Shot, sol: &Solution) -> Measure {
    let mut m = Measure { frames: shot.poses.len(), rms: sol.rms, rotation_only: sol.rotation_only, ..Default::default() };
    let mut est_c = Vec::new();
    let mut gt_c = Vec::new();
    let mut est_r = Vec::new();
    let mut gt_r = Vec::new();
    for (i, gt) in shot.poses.iter().enumerate() {
        if let Some(p) = sol.poses.get(&(i as i32 + 1)) {
            est_c.push(p.centre());
            gt_c.push(gt.centre());
            est_r.push(p.r.transpose());
            gt_r.push(gt.r.transpose());
        }
    }
    m.frames_solved = est_c.len();
    if est_c.len() < 3 {
        m.position_pct = f64::NAN;
        m.rotation_deg = f64::NAN;
        return m;
    }
    let path: f64 = gt_c.windows(2).map(|w| (w[1] - w[0]).norm()).sum();
    // the rotation of the alignment from the orientations (a straight path leaves the rotation
    // around it free), then the scale and offset of the positions under it
    let q = rotation_between(&est_r, &gt_r);
    if path > 1e-6 && !sol.rotation_only {
        let a: Vec<V3> = est_c.iter().map(|c| q * c).collect();
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<V3>() / n, gt_c.iter().sum::<V3>() / n);
        let num: f64 = a.iter().zip(&gt_c).map(|(x, y)| (x - ma).dot(&(y - mb))).sum();
        let den: f64 = a.iter().map(|x| (x - ma).norm_squared()).sum();
        let s = num / den.max(1e-300);
        let err: f64 = a.iter().zip(&gt_c).map(|(x, y)| ((x - ma) * s + mb - y).norm()).sum::<f64>() / n;
        m.position = err;
        m.position_pct = 100.0 * err / path;
    } else {
        m.position_pct = if path > 1e-6 { f64::NAN } else { 0.0 };
    }
    m.rotation_deg = est_r.iter().zip(&gt_r).map(|(e, g)| rotation_angle_deg(&(q * e), g)).sum::<f64>() / est_r.len() as f64;
    m.focal_pct = 100.0 * (sol.k.f - shot.k.f).abs() / shot.k.f;
    for (j, mv) in shot.moving.iter().enumerate() {
        if *mv && !shot.tracks[j].obs.is_empty() {
            m.moving_total += 1;
            if sol.points[j].is_none() {
                m.moving_rejected += 1;
            }
        }
    }
    m
}
