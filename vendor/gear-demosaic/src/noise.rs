//! The noise of a mosaic, measured on the mosaic itself.
//!
//! A photosite counts photons: the variance of its value grows with the value (photon noise), on
//! top of a floor (read noise). So for each colour, `variance = gain · value + floor`
//! (A. Foi, M. Trimeche, V. Katkovnik, K. Egiazarian, "Practical Poissonian-Gaussian noise
//! modeling and fitting for single-image raw-data", IEEE Trans. Image Processing, 2008: the model,
//! and the idea of fitting it on local estimates taken where the image is smooth).
//!
//! The local estimate: on the photosites of one colour, the 3 × 3 mask
//! `1 −2 1 / −2 4 −2 / 1 −2 1` answers nothing to a flat area, a ramp or a straight edge, and
//! noise of variance σ² with a variance of 36 σ² (J. Immerkær, "Fast noise variance estimation",
//! Computer Vision and Image Understanding, 1996). It is averaged over blocks of 8 × 8 photosites
//! of the colour; the blocks are sorted by their mean value into bins, and in each bin the
//! estimate that only one block out of twenty is under is kept: texture only ever adds to an
//! estimate, the calmest blocks of a bin tell the noise (a quarter of them was not low enough: a
//! picture without a calm area, a test chart, had its texture taken for noise). A line is then
//! fitted through the bins, the bins far above it counting less.
//!
//! What it cannot tell: a picture whose every block holds fine texture gives too high a noise.

use crate::Bayer;
use rayon::prelude::*;

/// The noise of one colour of a mosaic: the variance of a photosite of value `v` is
/// `gain · v + floor` (values in the mosaic's own scale, as given to the demosaicing).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Noise {
    pub gain: f32,
    pub floor: f32,
}

impl Noise {
    /// The variance of a photosite of value `v`.
    #[inline]
    pub fn variance(&self, v: f32) -> f32 {
        self.gain * v.max(0.0) + self.floor
    }
}

/// The side of a block, in photosites of one colour.
const BLOCK: usize = 8;
/// The share of a bin's blocks under the estimate kept for the bin.
const QUANTILE: f64 = 0.05;
/// What the kept estimate of a bin of pure noise is of the true variance (the estimate of a block
/// is spread around it; measured on drawn noise, see the test `quantile_of_pure_noise`).
const QUANTILE_IS: f32 = 0.4727;

/// The noise of red, green and blue, measured on the mosaic. Blocks holding a photosite at or
/// over `clip` (a burnt area has no noise left) or at exactly 0 are left out. `Noise::default()`
/// (none) for a colour without enough calm blocks to tell.
pub fn measure_noise(cfa: &[f32], w: usize, h: usize, bayer: Bayer, clip: f32) -> [Noise; 3] {
    assert_eq!(cfa.len(), w * h, "mosaic size");
    let (bw, bh) = (w / 2 / BLOCK, h / 2 / BLOCK);
    // per place of the 2 × 2 pattern: (mean, variance estimate) of each usable block
    let blocks = |phase: usize| -> Vec<(f32, f32)> {
        let (ox, oy) = (phase & 1, phase >> 1);
        (0..bw * bh)
            .into_par_iter()
            .filter_map(|b| {
                let at = |i: usize, j: usize| cfa[(2 * ((b / bw) * BLOCK + j) + oy) * w + 2 * ((b % bw) * BLOCK + i) + ox];
                let mut sum = 0f64;
                for j in 0..BLOCK {
                    for i in 0..BLOCK {
                        let v = at(i, j);
                        if v >= clip || v == 0.0 {
                            return None;
                        }
                        sum += v as f64;
                    }
                }
                let mut e = 0f64;
                for j in 1..BLOCK - 1 {
                    for i in 1..BLOCK - 1 {
                        let r = at(i - 1, j - 1) + at(i + 1, j - 1) + at(i - 1, j + 1) + at(i + 1, j + 1) - 2.0 * (at(i, j - 1) + at(i - 1, j) + at(i + 1, j) + at(i, j + 1)) + 4.0 * at(i, j);
                        e += (r * r) as f64;
                    }
                }
                let n = ((BLOCK - 2) * (BLOCK - 2)) as f64;
                Some(((sum / (BLOCK * BLOCK) as f64) as f32, (e / (36.0 * n)) as f32))
            })
            .collect()
    };
    [0u8, 1, 2].map(|c| {
        let mut all: Vec<(f32, f32)> = (0..4).filter(|p| bayer.0[*p] == c).flat_map(blocks).collect();
        fit(&mut all)
    })
}

/// The noise of a mosaic whose pattern repeats every `period` photosites (6: X-Trans), one model
/// for all its colours (the sensor's own, as read before the white balance; `cfa` not balanced):
/// on each of the `period²` places of the cell, the photosites `period` apart are a regular grid
/// of one colour, measured as [`measure_noise`] measures the 2 × 2 mosaic's. On five files of a
/// camera with a calibrated model, the noise of a mid grey came within 2 % of it. Blocks holding a
/// photosite at or over `clip`, or at exactly 0, are left out.
pub fn measure_noise_cells(cfa: &[f32], w: usize, h: usize, period: usize, clip: f32) -> Noise {
    assert_eq!(cfa.len(), w * h, "mosaic size");
    let (bw, bh) = (w / period / BLOCK, h / period / BLOCK);
    let blocks = |phase: usize| -> Vec<(f32, f32)> {
        let (ox, oy) = (phase % period, phase / period);
        (0..bw * bh)
            .into_par_iter()
            .filter_map(|b| {
                let at = |i: usize, j: usize| cfa[(period * ((b / bw) * BLOCK + j) + oy) * w + period * ((b % bw) * BLOCK + i) + ox];
                let mut sum = 0f64;
                for j in 0..BLOCK {
                    for i in 0..BLOCK {
                        let v = at(i, j);
                        if v >= clip || v == 0.0 {
                            return None;
                        }
                        sum += v as f64;
                    }
                }
                let mut e = 0f64;
                for j in 1..BLOCK - 1 {
                    for i in 1..BLOCK - 1 {
                        let r = at(i - 1, j - 1) + at(i + 1, j - 1) + at(i - 1, j + 1) + at(i + 1, j + 1) - 2.0 * (at(i, j - 1) + at(i - 1, j) + at(i + 1, j) + at(i, j + 1)) + 4.0 * at(i, j);
                        e += (r * r) as f64;
                    }
                }
                let n = ((BLOCK - 2) * (BLOCK - 2)) as f64;
                Some(((sum / (BLOCK * BLOCK) as f64) as f32, (e / (36.0 * n)) as f32))
            })
            .collect()
    };
    let mut all: Vec<(f32, f32)> = (0..period * period).flat_map(blocks).collect();
    fit(&mut all)
}

/// The noise of one full plane (`w × h`), a luminance made from demosaiced colours say: measured
/// as on a mosaic of a single colour, the four places of the 2 × 2 together, each on its own grid
/// of every other pixel (a demosaiced picture's noise is spread over its neighbours, a pixel or
/// two: on that grid the neighbours of the 3 × 3 mask are mostly apart). A pixel at exactly 0
/// leaves its block out (the way to keep a burnt area out). `Noise::default()` (none) without
/// enough calm blocks to tell.
pub fn measure_noise_plane(plane: &[f32], w: usize, h: usize) -> Noise {
    measure_noise(plane, w, h, Bayer([0, 0, 0, 0]), f32::MAX)[0]
}

/// The number of scales of the à trous wavelets the noise reduction splits the luminance into
/// (B3 spline, J.-L. Starck, F. Murtagh, A. Bijaoui, "Image Processing and Data Analysis: The
/// Multiscale Approach", Cambridge University Press, 1998): scale k is the picture smoothed k − 1
/// times minus it smoothed k times, the smoothing's taps 2^(k−1) apart.
pub const SCALES: usize = 5;

/// What the noise of each scale is of the luminance's noise as [`measure_noise_plane`] tells it,
/// for this crate's 6 × 6 demosaicing: measured on pure noise put through it (see the test
/// `xtrans_scales_of_pure_noise`). White noise would give 0.89, 0.20, 0.087, 0.042, 0.021: the
/// demosaicing spreads the noise a little, its large scales are about 1.15 times stronger.
pub const XTRANS_SCALES: [f32; SCALES] = [0.867, 0.225, 0.099, 0.048, 0.024];

/// The same for white noise (the B3 spline's own figures): the share used for a picture already
/// demosaiced elsewhere (a linear DNG), whose spreading of the noise is not known.
pub const WHITE_SCALES: [f32; SCALES] = [0.890, 0.201, 0.0855, 0.0412, 0.0204];

/// The spread (root mean square) of each scale of the à trous wavelets of a plane, over its inside
/// (`margin` pixels left out on each side, the edges' reflection kept out).
pub fn scale_spread(plane: &[f32], w: usize, h: usize, margin: usize) -> [f32; SCALES] {
    const B3: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    assert_eq!(plane.len(), w * h, "plane size");
    let mut s = plane.to_vec();
    let mut out = [0f32; SCALES];
    for (k, o) in out.iter_mut().enumerate() {
        let st = 1i64 << k;
        let pass = |src: &[f32], vertical: bool| -> Vec<f32> {
            (0..w * h)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = ((i % w) as i64, (i / w) as i64);
                    (0..5)
                        .map(|t| {
                            let d = (t as i64 - 2) * st;
                            let (xx, yy) = if vertical { (x, (y + d).clamp(0, h as i64 - 1)) } else { ((x + d).clamp(0, w as i64 - 1), y) };
                            B3[t] * src[yy as usize * w + xx as usize]
                        })
                        .sum()
                })
                .collect()
        };
        let next = pass(&pass(&s, false), true);
        let (mut acc, mut n) = (0f64, 0f64);
        for y in margin..h.saturating_sub(margin) {
            for x in margin..w.saturating_sub(margin) {
                let d = (s[y * w + x] - next[y * w + x]) as f64;
                acc += d * d;
                n += 1.0;
            }
        }
        *o = (acc / n.max(1.0)).sqrt() as f32;
        s = next;
    }
    out
}

/// The noise of each scale of the luminance `k · rgb` of a mosaic demosaiced by
/// [`crate::bayer_with`] (residual interpolation, told the noise): pure noise as the mosaic's own
/// (`noise`, balanced values) drawn on three greys and put through the demosaicing, each scale's
/// spread fitted by `variance = gain · luminance + floor`. The demosaicing smooths the noise it
/// interpolates: on the luminance, the large scales hold far more noise than white noise's would,
/// and more than [`measure_noise_plane`] tells (it sees the finest scale); so the noise is
/// measured where it is still white, on the mosaic (A. Foi et al. 2008), and carried through the
/// demosaicing by drawing it, rather than guessed.
pub fn bayer_scale_noise(noise: [Noise; 3], bayer: Bayer, k: [f32; 3]) -> [Noise; SCALES] {
    let (w, h, margin) = (384usize, 384usize, 64usize);
    let mut points: Vec<[(f32, f32); SCALES]> = Vec::new();
    for (level, grey) in [0.03f32, 0.12, 0.4].into_iter().enumerate() {
        let cfa: Vec<f32> = (0..w * h).map(|i| grey + noise[bayer.color(i % w, i / w)].variance(grey).sqrt() * draw(i as u64 + 1_000_003 * level as u64)).collect();
        let rgb = crate::bayer_with(&cfa, w, h, bayer, crate::Method::Residual, Some(noise));
        let lum: Vec<f32> = rgb.iter().map(|p| k[0] * p[0] + k[1] * p[1] + k[2] * p[2]).collect();
        let l = grey * (k[0] + k[1] + k[2]);
        let sp = scale_spread(&lum, w, h, margin);
        points.push(sp.map(|v| (l, v * v)));
    }
    std::array::from_fn(|s| line_through(&points.iter().map(|p| p[s]).collect::<Vec<_>>()))
}

/// The least-squares line `variance = gain · x + floor` through a few points, never negative.
fn line_through(points: &[(f32, f32)]) -> Noise {
    let n = points.len() as f64;
    let (sx, sy) = points.iter().fold((0f64, 0f64), |a, p| (a.0 + p.0 as f64, a.1 + p.1 as f64));
    let (sxx, sxy) = points.iter().fold((0f64, 0f64), |a, p| (a.0 + (p.0 as f64).powi(2), a.1 + p.0 as f64 * p.1 as f64));
    let det = n * sxx - sx * sx;
    let (mut gain, mut floor) = if det.abs() > 1e-30 { ((n * sxy - sx * sy) / det, (sxx * sy - sx * sxy) / det) } else { (0.0, sy / n) };
    if floor < 0.0 {
        (gain, floor) = ((sxy / sxx.max(1e-30)).max(0.0), 0.0);
    } else if gain < 0.0 {
        (gain, floor) = (0.0, (sy / n).max(0.0));
    }
    Noise { gain: gain as f32, floor: floor as f32 }
}

/// A standard normal value, the same for the same `i` (a hash, no state: the same noise drawn at
/// every opening).
fn draw(i: u64) -> f32 {
    let mix = |mut z: u64| {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    };
    let (a, b) = (mix(2 * i + 1), mix(mix(2 * i + 1).wrapping_add(0x9e3779b97f4a7c15)));
    let (a, b) = ((a >> 11) as f64 / (1u64 << 53) as f64, (b >> 11) as f64 / (1u64 << 53) as f64);
    ((-2.0 * a.max(1e-300).ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
}

/// The line `variance = gain · mean + floor` through the blocks `(mean, variance estimate)`.
fn fit(blocks: &mut [(f32, f32)]) -> Noise {
    // bins of as many blocks each, along the mean
    let bins = (blocks.len() / 64).min(32);
    if bins < 2 {
        return Noise::default();
    }
    blocks.par_sort_by(|a, b| a.0.total_cmp(&b.0));
    let per = blocks.len() / bins;
    let points: Vec<(f64, f64)> = blocks
        .chunks_exact_mut(per)
        .map(|bin| {
            let mean = bin[per / 2].0 as f64;
            let k = (per as f64 * QUANTILE) as usize;
            let (_, v, _) = bin.select_nth_unstable_by(k, |a, b| a.1.total_cmp(&b.1));
            (mean, (v.1 / QUANTILE_IS) as f64)
        })
        .collect();
    // least squares, three times: the bins far above the line (texture in every block) count less
    let mut wgt = vec![1f64; points.len()];
    let (mut gain, mut floor) = (0f64, 0f64);
    for _ in 0..3 {
        let (mut s, mut sx, mut sy, mut sxx, mut sxy) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for ((x, y), w) in points.iter().zip(&wgt) {
            s += w;
            sx += w * x;
            sy += w * y;
            sxx += w * x * x;
            sxy += w * x * y;
        }
        let det = s * sxx - sx * sx;
        (gain, floor) = if det.abs() > 1e-30 { ((s * sxy - sx * sy) / det, (sxx * sy - sx * sxy) / det) } else { (0.0, sy / s) };
        // a variance is never negative: the line through the origin, or the flat one
        if floor < 0.0 {
            (gain, floor) = ((sxy / sxx.max(1e-30)).max(0.0), 0.0);
        } else if gain < 0.0 {
            (gain, floor) = (0.0, (sy / s).max(0.0));
        }
        for ((x, y), w) in points.iter().zip(wgt.iter_mut()) {
            let line = (gain * x + floor).max(1e-30);
            let over = ((y - line) / (0.5 * line)).max(0.0);
            *w = 1.0 / (1.0 + over * over);
        }
    }
    Noise { gain: gain as f32, floor: floor as f32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A standard normal value, the same at every run.
    fn gauss(i: u64) -> f32 {
        let mix = |mut z: u64| {
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        let (a, b) = (mix(2 * i + 1), mix(mix(2 * i + 1).wrapping_add(0x9e3779b97f4a7c15)));
        let (a, b) = ((a >> 11) as f64 / (1u64 << 53) as f64, (b >> 11) as f64 / (1u64 << 53) as f64);
        ((-2.0 * a.max(1e-300).ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
    }

    /// Noise of one variance on a ramp: the kept quantile, corrected, is that variance at every
    /// value.
    #[test]
    fn quantile_of_pure_noise() {
        let (w, h) = (1024, 1024);
        let cfa: Vec<f32> = (0..w * h).map(|i| 0.1 + 0.8 * (i % w) as f32 / w as f32 + 0.01 * gauss(i as u64)).collect();
        for n in measure_noise(&cfa, w, h, Bayer::RGGB, 1.0) {
            for at in [0.2f32, 0.5, 0.8] {
                let v = n.variance(at);
                assert!((v / 1e-4 - 1.0).abs() < 0.08, "variance {v} at {at}, 1e-4 expected ({n:?})");
            }
        }
    }

    /// The same on a 6 × 6 mosaic, one model for all its photosites: it comes back.
    #[test]
    fn gain_and_floor_come_back_on_a_6_by_6_mosaic() {
        let (w, h) = (1536, 1104);
        let truth = Noise { gain: 4.5e-4, floor: 2e-6 };
        let cfa: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                let clean = 0.02 + 0.8 * x / w as f32 + if (y as usize / 128) % 3 == 0 { 0.05 * (x * 0.9).sin() * (y * 0.7).cos() } else { 0.0 } + if y > 700.0 { 0.1 } else { 0.0 };
                clean + truth.variance(clean).sqrt() * gauss(i as u64)
            })
            .collect();
        let found = measure_noise_cells(&cfa, w, h, 6, 2.0);
        // the floor is told less well than the gain (the grids 6 apart see more texture): measured
        // 1.27 times the variance at 0.05 here; on real files the shadows' noise came within 25 %
        for (v, ok) in [(0.05f32, 0.75..1.35), (0.3, 0.8..1.25), (0.8, 0.8..1.25)] {
            let ratio = found.variance(v) / truth.variance(v);
            assert!(ok.contains(&ratio), "at {v}: variance {} for {} ({found:?})", found.variance(v), truth.variance(v));
        }
    }

    /// A picture with ramps and texture under a noise that grows with the value: the gain and the
    /// floor of each colour come back.
    #[test]
    fn gain_and_floor_come_back() {
        let (w, h) = (1536, 1024);
        let truth = [Noise { gain: 4e-4, floor: 1e-6 }, Noise { gain: 2e-4, floor: 5e-7 }, Noise { gain: 6e-4, floor: 2e-6 }];
        let b = Bayer::GRBG;
        let cfa: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                // a ramp along x, bands of texture, an edge
                let clean = 0.02 + 0.8 * x / w as f32 + if (y as usize / 128) % 3 == 0 { 0.05 * (x * 0.9).sin() * (y * 0.7).cos() } else { 0.0 } + if y > 700.0 { 0.1 } else { 0.0 };
                clean + truth[b.color(i % w, i / w)].variance(clean).sqrt() * gauss(i as u64)
            })
            .collect();
        let found = measure_noise(&cfa, w, h, b, 2.0);
        for (f, t) in found.iter().zip(&truth) {
            for v in [0.05f32, 0.3, 0.8] {
                let ratio = f.variance(v) / t.variance(v);
                assert!((0.8..1.25).contains(&ratio), "at {v}: variance {} for {} ({f:?} for {t:?})", f.variance(v), t.variance(v));
            }
        }
    }

    /// A plane: the same as a mosaic of one colour; the gain and the floor come back.
    #[test]
    fn a_plane_tells_its_noise() {
        let (w, h) = (1024, 1024);
        let truth = Noise { gain: 3e-4, floor: 2e-6 };
        let plane: Vec<f32> = (0..w * h)
            .map(|i| {
                let clean = 0.05 + 0.7 * (i % w) as f32 / w as f32;
                clean + truth.variance(clean).sqrt() * gauss(i as u64 + 7)
            })
            .collect();
        let found = measure_noise_plane(&plane, w, h);
        for v in [0.1f32, 0.4, 0.7] {
            let ratio = found.variance(v) / truth.variance(v);
            assert!((0.9..1.1).contains(&ratio), "at {v}: {} for {} ({found:?})", found.variance(v), truth.variance(v));
        }
        // a block holding a 0 is left out: all of them, nothing to tell
        let holes: Vec<f32> = plane.iter().enumerate().map(|(i, v)| if (i % w) % 16 < 2 && (i / w) % 16 < 2 { 0.0 } else { *v }).collect();
        assert_eq!(measure_noise_plane(&holes, w, h), Noise::default());
    }

    /// Pure noise through the 6 × 6 demosaicing: each scale's noise, against the luminance's as
    /// the plane measure tells it, is what [`XTRANS_SCALES`] says; white noise gives the
    /// textbook figures of the B3 spline's scales.
    #[test]
    fn xtrans_scales_of_pure_noise() {
        let (w, h) = (1024usize, 1024usize);
        let gain = 7.5e-4f32;
        let clean = |i: usize| 0.02 + 0.3 * (i % w) as f32 / w as f32;
        let cfa: Vec<f32> = (0..w * h).map(|i| clean(i) + (gain * clean(i)).sqrt() * gauss(i as u64 + 11)).collect();
        let pattern = crate::XTrans([1, 1, 0, 1, 1, 2, 1, 1, 2, 1, 1, 0, 2, 0, 1, 0, 2, 1, 1, 1, 2, 1, 1, 0, 1, 1, 0, 1, 1, 2, 0, 2, 1, 2, 0, 1]);
        let rgb = crate::xtrans(&cfa, w, h, pattern, None);
        let k = [0.30f32, 0.62, 0.08];
        let lum: Vec<f32> = rgb.iter().map(|p| k[0] * p[0] + k[1] * p[1] + k[2] * p[2]).collect();
        let model = measure_noise_plane(&lum, w, h);
        // the ramp's own scales are nil (a straight line): what is left is the noise, against the
        // model's at the ramp's middle
        let mid = model.variance(0.02 + 0.15).sqrt();
        let found = scale_spread(&lum, w, h, 64).map(|v| v / mid);
        for (f, want) in found.iter().zip(XTRANS_SCALES) {
            assert!((f / want - 1.0).abs() < 0.1, "{found:?} for {XTRANS_SCALES:?}");
        }
        let white: Vec<f32> = (0..w * h).map(|i| gauss(i as u64 + 5)).collect();
        let found = scale_spread(&white, w, h, 64);
        for (f, want) in found.iter().zip(WHITE_SCALES) {
            assert!((f / want - 1.0).abs() < 0.08, "{found:?}");
        }
    }

    /// The Bayer demosaicing's scales, drawn: every scale has some noise, growing with the light,
    /// the large ones far more than white noise of the same finest scale would have.
    #[test]
    fn bayer_scales_are_measured_through_the_demosaicing() {
        let noise = [Noise { gain: 4e-4, floor: 2e-6 }, Noise { gain: 2e-4, floor: 1e-6 }, Noise { gain: 5e-4, floor: 2e-6 }];
        let s = bayer_scale_noise(noise, Bayer::RGGB, [0.3, 0.6, 0.1]);
        let at = |n: &Noise| n.variance(0.1).sqrt();
        assert!(s.iter().all(|n| at(n) > 0.0 && n.variance(0.4) > n.variance(0.03)), "{s:?}");
        let white = [0.890f32, 0.201, 0.0855, 0.0412, 0.0204];
        for k in 2..SCALES {
            assert!(at(&s[k]) / at(&s[0]) > 1.5 * white[k] / white[0], "{k}: {s:?}");
        }
        println!("bayer scales: {:?}", s.map(|n| at(&n)));
    }

    /// No noise, none found; too small a mosaic, none either.
    #[test]
    fn clean_or_small_gives_none() {
        let (w, h) = (512, 512);
        let cfa: Vec<f32> = (0..w * h).map(|i| 0.1 + 0.5 * (i % w) as f32 / w as f32).collect();
        for n in measure_noise(&cfa, w, h, Bayer::RGGB, 1.0) {
            assert!(n.variance(0.5) < 1e-10, "{n:?}");
        }
        assert_eq!(measure_noise(&cfa[..64 * 64], 64, 64, Bayer::RGGB, 1.0), [Noise::default(); 3]);
    }
}
