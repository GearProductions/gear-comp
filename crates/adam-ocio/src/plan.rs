//! GPU form of an OCIO transform (the OCIO node): OCIO's exact CPU processor turned into at
//! most four stages a compute kernel runs per pixel, in this order:
//!
//! 1. `pre`: per-channel curves (the leading OCIO ops without channel crosstalk: log / gamma
//!    curves, 1D LUTs, ranges), sampled densely;
//! 2. `matrix`: an exact 3×3 matrix + offset (the affine ops that follow);
//! 3. `lut`: a 3D LUT for what remains with channel crosstalk and not affine (ACES output
//!    transforms, 3D LUT files: the data of a file's 3D LUT is used as is);
//! 4. `post`: per-channel curves (the trailing ops without crosstalk).
//!
//! A purely affine transform (colour space conversions between linear spaces) is one exact
//! matrix: it is probed on the unit vectors and verified on HDR samples, negatives included.
//!
//! Curves are indexed in a symmetric log domain, `slog(x) = sign(x) log2(1 + |x| K)`: dense
//! near 0, covering the whole half-float range (±65504) and negatives, so their interpolation
//! error stays far below the half-float precision of the tiles. Sampled 3D LUTs are indexed
//! and stored in that domain (scene-linear in, scene-linear or display out). The kernel
//! (`k_ocio`, kernels.wgsl) computes exactly what `Plan::apply` computes here.

use crate::ops::{self, run_parallel, Spec};
use anyhow::Result;
use gear_ocio::cpu::Processor;
use gear_ocio::ops::{Cdl, Interp, Op};

/// slog(x) = sign(x) log2(1 + |x| K).
pub const SLOG_K: f32 = 4096.0;
/// Curves: entries per channel (odd: 0 is a node), slog domain [-CURVE_S, CURVE_S] (±65536
/// in linear).
pub const CURVE_N: usize = 16385;
pub const CURVE_S: f32 = 28.0;
/// Sampled 3D LUTs: nodes per axis (like Digital Film's display tables), slog domain (−0.062
/// to 1024 in linear).
pub const LUT_N: usize = 97;
pub const LUT_LO: f32 = -8.0;
pub const LUT_HI: f32 = 22.0;
/// Tables whose results are display code values (a view baked whole): a narrower slog domain
/// (−0.0007 to 256 in linear, 0.23 stop between nodes around mid grey), since a view saturates
/// long before 256 and a finer grid is what matters there.
pub const LUT_DISPLAY_LO: f32 = -2.0;
pub const LUT_DISPLAY_HI: f32 = 20.0;

pub fn slog(x: f32) -> f32 {
    x.signum() * (1.0 + x.abs() * SLOG_K).log2()
}

pub fn sexp(s: f32) -> f32 {
    s.signum() * ((s.abs()).exp2() - 1.0) / SLOG_K
}

/// Three per-channel curves: `data[i * 3 + c]` = f_c(sexp(node i)), nodes evenly spaced over
/// [-CURVE_S, CURVE_S] (0.0034 stop apart: linear interpolation of a log, gamma or
/// exponential curve is exact to ~1e-4 relative; values are stored as they are, so a curve
/// crossing zero stays exact there too).
#[derive(Clone, Debug, PartialEq)]
pub struct Curves {
    pub n: usize,
    pub data: Vec<f32>,
}

impl Curves {
    pub fn eval(&self, x: f32, c: usize) -> f32 {
        let u = ((slog(x) + CURVE_S) / (2.0 * CURVE_S)).clamp(0.0, 1.0) * (self.n - 1) as f32;
        let i = (u as usize).min(self.n - 2);
        let f = u - i as f32;
        let a = self.data[i * 3 + c];
        let b = self.data[(i + 1) * 3 + c];
        a + (b - a) * f
    }
}

/// How the 3D LUT input is mapped onto [0, 1].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shaper {
    /// (x − lo) / (hi − lo): the domain of a LUT file.
    Uniform { lo: f32, hi: f32 },
    /// (slog(x) − lo) / (hi − lo): baked scene-linear data.
    Slog { lo: f32, hi: f32 },
}

impl Shaper {
    pub fn shape(&self, x: f32) -> f32 {
        let (v, lo, hi) = match *self {
            Shaper::Uniform { lo, hi } => (x, lo, hi),
            Shaper::Slog { lo, hi } => (slog(x), lo, hi),
        };
        ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
    }
}

/// 3D LUT, `data[((r * n + g) * n + b) * 3 + c]` (blue fastest, like Digital Film's tables).
#[derive(Clone, Debug, PartialEq)]
pub struct Lut3 {
    pub n: usize,
    pub shaper: Shaper,
    /// Values stored as slog (baked tables), else as they are (file data).
    pub slog_out: bool,
    /// Tetrahedral interpolation, else trilinear.
    pub tetra: bool,
    pub data: Vec<f32>,
}

impl Lut3 {
    pub fn eval(&self, x: [f32; 3]) -> [f32; 3] {
        let n = self.n;
        let s = x.map(|v| self.shaper.shape(v) * (n - 1) as f32);
        let i = s.map(|v| (v as usize).min(n - 2));
        let f = [s[0] - i[0] as f32, s[1] - i[1] as f32, s[2] - i[2] as f32];
        let at = |dr: usize, dg: usize, db: usize, c: usize| self.data[(((i[0] + dr) * n + i[1] + dg) * n + i[2] + db) * 3 + c];
        let out = [0, 1, 2].map(|c| {
            if self.tetra {
                let (fr, fg, fb) = (f[0], f[1], f[2]);
                let c000 = at(0, 0, 0, c);
                let c111 = at(1, 1, 1, c);
                if fr > fg {
                    if fg > fb {
                        (1.0 - fr) * c000 + (fr - fg) * at(1, 0, 0, c) + (fg - fb) * at(1, 1, 0, c) + fb * c111
                    } else if fr > fb {
                        (1.0 - fr) * c000 + (fr - fb) * at(1, 0, 0, c) + (fb - fg) * at(1, 0, 1, c) + fg * c111
                    } else {
                        (1.0 - fb) * c000 + (fb - fr) * at(0, 0, 1, c) + (fr - fg) * at(1, 0, 1, c) + fg * c111
                    }
                } else if fb > fg {
                    (1.0 - fb) * c000 + (fb - fg) * at(0, 0, 1, c) + (fg - fr) * at(0, 1, 1, c) + fr * c111
                } else if fb > fr {
                    (1.0 - fg) * c000 + (fg - fb) * at(0, 1, 0, c) + (fb - fr) * at(0, 1, 1, c) + fr * c111
                } else {
                    (1.0 - fg) * c000 + (fg - fr) * at(0, 1, 0, c) + (fr - fb) * at(1, 1, 0, c) + fb * c111
                }
            } else {
                let c00 = at(0, 0, 0, c) * (1.0 - f[0]) + at(1, 0, 0, c) * f[0];
                let c10 = at(0, 1, 0, c) * (1.0 - f[0]) + at(1, 1, 0, c) * f[0];
                let c01 = at(0, 0, 1, c) * (1.0 - f[0]) + at(1, 0, 1, c) * f[0];
                let c11 = at(0, 1, 1, c) * (1.0 - f[0]) + at(1, 1, 1, c) * f[0];
                let c0 = c00 * (1.0 - f[1]) + c10 * f[1];
                let c1 = c01 * (1.0 - f[1]) + c11 * f[1];
                c0 * (1.0 - f[2]) + c1 * f[2]
            }
        });
        if self.slog_out {
            out.map(sexp)
        } else {
            out
        }
    }
}

/// The stages of a transform on the GPU (none: identity).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub pre: Option<Curves>,
    /// Row-major 3×3, then the offset.
    pub matrix: Option<([f32; 9], [f32; 3])>,
    pub lut: Option<Lut3>,
    pub post: Option<Curves>,
}

impl Plan {
    pub fn is_identity(&self) -> bool {
        self.pre.is_none() && self.matrix.is_none() && self.lut.is_none() && self.post.is_none()
    }

    /// The transform of one colour, as the kernel computes it.
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut v = rgb;
        if let Some(c) = &self.pre {
            v = [c.eval(v[0], 0), c.eval(v[1], 1), c.eval(v[2], 2)];
        }
        if let Some((m, b)) = &self.matrix {
            v = [0, 1, 2].map(|r| m[r * 3] * v[0] + m[r * 3 + 1] * v[1] + m[r * 3 + 2] * v[2] + b[r]);
        }
        if let Some(l) = &self.lut {
            v = l.eval(v);
        }
        if let Some(c) = &self.post {
            v = [c.eval(v[0], 0), c.eval(v[1], 1), c.eval(v[2], 2)];
        }
        v
    }

    /// The stages, in words ("exact matrix", "curves + matrix + curves", "3D LUT 65³"…).
    pub fn describe(&self) -> String {
        if self.is_identity() {
            return "identity".into();
        }
        let mut s = Vec::new();
        if self.pre.is_some() {
            s.push("curves".to_string());
        }
        if self.matrix.is_some() {
            s.push("matrix".to_string());
        }
        if let Some(l) = &self.lut {
            // (a uniform grid: a file's own data, or display values in when its results are scene values)
            let what = match l.shaper {
                Shaper::Uniform { .. } if l.slog_out => " (display values in)",
                Shaper::Uniform { .. } => " (file data)",
                Shaper::Slog { .. } => "",
            };
            s.push(format!("3D LUT {}³{what}", l.n));
        }
        if self.post.is_some() {
            s.push("curves".to_string());
        }
        if s.len() == 1 && self.matrix.is_some() {
            return "exact matrix".into();
        }
        s.join(" + ")
    }
}

/// Small deterministic generator (xorshift) for the probes.
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    /// One HDR component: about 1/3 in [−2, 2], 1/3 positive over 2^−10…2^12, 1/3 negative.
    fn hdr(&mut self) -> f32 {
        let k = self.unit();
        let u = self.unit();
        if k < 0.34 {
            u * 4.0 - 2.0
        } else if k < 0.67 {
            (u * 22.0 - 10.0).exp2()
        } else {
            -(u * 16.0 - 10.0).exp2()
        }
    }
}

/// Probe samples: origin, the unit vectors, then 64 HDR colours (negatives included).
pub fn probe_samples() -> Vec<[f32; 3]> {
    let mut v = vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for _ in 0..64 {
        v.push([rng.hdr(), rng.hdr(), rng.hdr()]);
    }
    v
}

/// The matrix and offset of `p` if it is affine: probed on the origin and the unit vectors,
/// then verified on HDR samples (relative tolerance 2e-5).
pub fn affine_of(p: &Processor) -> Option<([f32; 9], [f32; 3])> {
    let px = probe_samples();
    let mut out = px.clone();
    p.apply(&mut out);
    let b = out[0];
    let mut m = [0f32; 9];
    for k in 0..3 {
        for r in 0..3 {
            m[r * 3 + k] = out[k + 1][r] - b[r];
        }
    }
    let ok = px.iter().zip(&out).all(|(x, y)| {
        (0..3).all(|r| {
            let terms = [m[r * 3] * x[0], m[r * 3 + 1] * x[1], m[r * 3 + 2] * x[2], b[r]];
            let pred: f32 = terms.iter().sum();
            let scale: f32 = 1.0 + terms.iter().map(|t| t.abs()).sum::<f32>();
            y[r].is_finite() && (y[r] - pred).abs() <= 2e-5 * scale
        })
    });
    ok.then_some((m, b))
}

/// Non-finite outputs (a log of a negative…) would poison the interpolation.
fn finite(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(-1e30, 1e30)
    }
}

fn bake_curves(ops: &[Op]) -> Result<Option<Curves>> {
    if ops.iter().all(Op::is_identity) {
        return Ok(None);
    }
    let n = CURVE_N;
    let mut px = Vec::with_capacity(n * 4);
    for i in 0..n {
        let x = sexp(-CURVE_S + 2.0 * CURVE_S * i as f32 / (n - 1) as f32);
        px.extend_from_slice(&[x, x, x, 1.0]);
    }
    run_parallel(&Processor::new(ops)?, &mut px);
    let data = px.as_chunks::<4>().0.iter().flat_map(|p| [finite(p[0]), finite(p[1]), finite(p[2])]).collect();
    Ok(Some(Curves { n, data }))
}

fn bake_lut(ops: &[Op]) -> Result<Lut3> {
    // a file's 3D LUT on its own: its data and interpolation as they are
    if let [Op::Lut3d(l)] = ops {
        let n = l.n;
        if !l.inverse && (2..=129).contains(&n) {
            // (red fastest there, blue fastest here)
            let data = (0..n * n * n).flat_map(|i| l.values[i / (n * n) + (i / n) % n * n + i % n * n * n]).collect();
            let tetra = matches!(l.interp, Interp::Tetrahedral | Interp::Best);
            return Ok(Lut3 { n, shaper: Shaper::Uniform { lo: 0.0, hi: 1.0 }, slog_out: false, tetra, data });
        }
    }
    Ok(bake_processor(&Processor::new(ops)?))
}

fn bake_processor(proc: &Processor) -> Lut3 {
    let lut = sample_lut(proc, Shaper::Slog { lo: LUT_LO, hi: LUT_HI });
    // display code values out: sampled again on the finer domain of a view
    if !lut.slog_out {
        return sample_lut(proc, Shaper::Slog { lo: LUT_DISPLAY_LO, hi: LUT_DISPLAY_HI });
    }
    lut
}

/// `proc` sampled on a LUT_N³ grid over `shaper`'s domain, tetrahedral (exact on the neutral
/// axis: only the two diagonal corners weigh there).
fn sample_lut(proc: &Processor, shaper: Shaper) -> Lut3 {
    let n = LUT_N;
    let node = |i: usize| match shaper {
        Shaper::Slog { lo, hi } => sexp(lo + (hi - lo) * i as f32 / (n - 1) as f32),
        Shaper::Uniform { lo, hi } => lo + (hi - lo) * i as f32 / (n - 1) as f32,
    };
    let mut px = vec![0f32; n * n * n * 4];
    for r in 0..n {
        for g in 0..n {
            for b in 0..n {
                px[((r * n + g) * n + b) * 4..][..4].copy_from_slice(&[node(r), node(g), node(b), 1.0]);
            }
        }
    }
    run_parallel(proc, &mut px);
    // bounded results (display code values): stored as they are; HDR results: as slog, where
    // interpolation follows their exposure
    let bounded = px.as_chunks::<4>().0.iter().all(|p| p[..3].iter().all(|v| v.abs() <= 64.0));
    let enc = |v: f32| if bounded { finite(v) } else { slog(finite(v)) };
    let data = px.as_chunks::<4>().0.iter().flat_map(|p| [enc(p[0]), enc(p[1]), enc(p[2])]).collect();
    Lut3 { n, shaper, slog_out: !bounded, tetra: true, data }
}

/// The 3D stage for `list[k..j]` followed by the curves `list[j..]`: one table holding both
/// when its results are bounded (a display transform: the table then holds code values, the
/// usual way to bake a view), otherwise the table and the curves apart.
fn lut_stage(list: &[Op], k: usize, j: usize) -> Result<(Lut3, Option<Curves>)> {
    let mid = &list[k..j];
    let file_lut = matches!(mid, [Op::Lut3d(l)] if !l.inverse);
    if !file_lut && j < list.len() {
        let whole = bake_lut(&list[k..])?;
        if !whole.slog_out {
            return Ok((whole, None));
        }
    }
    Ok((bake_lut(mid)?, bake_curves(&list[j..])?))
}

/// A CDL op split into its per-channel part (slope, offset, power) and its saturation (affine
/// without clamping), in the order of its direction; other ops unchanged.
fn expand_cdl(list: Vec<Op>) -> Vec<Op> {
    let split = |op| match op {
        Op::Cdl(c) if (c.sat - 1.0).abs() > 1e-12 => {
            let sat = Op::Cdl(Cdl { slope: [1.0; 3], offset: [0.0; 3], power: [1.0; 3], ..c });
            let inverse = c.inverse;
            let sop = Op::Cdl(Cdl { sat: 1.0, ..c });
            if inverse {
                vec![sat, sop]
            } else {
                vec![sop, sat]
            }
        }
        op => vec![op],
    };
    list.into_iter().flat_map(split).collect()
}

fn op_name(op: &Op) -> &'static str {
    match op {
        Op::Matrix(_) => "Matrix",
        Op::Range(_) => "Range",
        Op::Log(_) => "Log",
        Op::Gamma(_) => "Gamma",
        Op::Cdl(_) => "CDL",
        Op::Lut1d(_) => "Lut1D",
        Op::Lut3d(_) => "Lut3D",
        Op::Fixed(_) => "FixedFunction",
        Op::RgbCurve(_) => "GradingRGBCurve",
        Op::ExposureContrast(_) => "ExposureContrast",
        Op::Primary(_) => "GradingPrimary",
        Op::Tone(_) => "GradingTone",
        Op::HueCurve(_) => "GradingHueCurve",
    }
}

/// OCIO's ops for `spec`, with "×" after those that mix channels (diagnostics).
pub fn op_list(config: Option<&str>, spec: &Spec) -> Result<Vec<String>> {
    let list = expand_cdl(ops::op_list(config, spec)?);
    Ok(list.iter().map(|o| format!("{}{}", op_name(o), if o.mixes_channels() { " ×" } else { "" })).collect())
}

/// The GPU plan of `spec` (see the module notes). `force_lut`: one sampled 3D LUT for the
/// whole transform (tests, comparisons).
pub fn build(config: Option<&str>, spec: &Spec, force_lut: bool) -> Result<Plan> {
    let list = ops::op_list(config, spec)?;
    if force_lut {
        return Ok(Plan { lut: Some(bake_lut(&list)?), ..Default::default() });
    }
    if list.iter().all(Op::is_identity) {
        return Ok(Plan::default());
    }
    let proc = Processor::new(&list)?;
    if let Some(m) = affine_of(&proc) {
        return Ok(Plan { matrix: Some(m), ..Default::default() });
    }
    // the inverse of a view reads display code values: the whole transform in one table over
    // [0, 1] (a log domain spends most of its nodes below what a display encodes)
    if matches!(spec, Spec::DisplayView { inverse: true, .. }) && list.iter().any(Op::mixes_channels) {
        return Ok(Plan { lut: Some(sample_lut(&proc, Shaper::Uniform { lo: 0.0, hi: 1.0 })), ..Default::default() });
    }
    // A processor can be valid as a whole even when a stage cannot run on its own.
    stages(list).or_else(|_| Ok(Plan { lut: Some(bake_processor(&proc)), ..Default::default() }))
}

fn stages(list: Vec<Op>) -> Result<Plan> {
    let list = expand_cdl(list);
    let n = list.len();
    let i = list.iter().position(Op::mixes_channels).unwrap_or(n);
    let j = list.iter().rposition(Op::mixes_channels).map_or(n, |k| k + 1);
    let mut plan = Plan { pre: bake_curves(&list[..i])?, ..Default::default() };
    if i == n {
        return Ok(plan);
    }
    // longest affine run at the start of the middle, the rest in a 3D LUT
    let mut k = j;
    while k > i {
        if let Some(m) = affine_of(&Processor::new(&list[i..k])?) {
            // (an identity run, e.g. AP1 → AP0 → AP1, is no stage)
            let id = m.0 == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] && m.1 == [0.0; 3];
            plan.matrix = (!id).then_some(m);
            break;
        }
        k -= 1;
    }
    if k < j {
        let (lut, post) = lut_stage(&list, k, j)?;
        plan.lut = Some(lut);
        plan.post = post;
    } else {
        plan.post = bake_curves(&list[j..])?;
    }
    Ok(plan)
}
