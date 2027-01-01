//! GearFilm grain (`grain.py`), identical: same numpy draws (`nprand`), same Gaussian
//! blur as OpenCV (`getGaussianKernel` kernel, REFLECT border), same normalization, same
//! octaves and same correlation between layers. The fields (noise with standard deviation 1, per channel)
//! are computed here on the CPU, cached, then applied in density by the GPU.

use crate::nprand::Pcg64;
use rayon::prelude::*;

/// Long side of the image on the film (mm), per format.
pub const FORMATS: [(&str, f32); 15] = [
    ("super8", 5.8),
    ("16mm", 10.3),
    ("super16", 12.5),
    ("super35", 24.9),
    ("65mm", 52.5),
    ("110", 17.0),
    ("half", 24.0),
    ("24x36", 36.0),
    ("6x4.5", 56.0),
    ("6x6", 56.0),
    ("6x7", 70.0),
    ("6x9", 84.0),
    ("instant", 79.0),
    ("4x5", 121.0),
    ("8x10", 250.0),
];

pub const SELWYN_48: f64 = 1.772_453_850_905_516 * 24.0; // √π × 24

/// The grain's density deviation over one pixel of `pitch` µm, for a film of granularity `rms`
/// (density × 1000 at a 48 µm aperture, already / 1000) and grains of `clump` µm scaled by `size`.
/// Selwyn's law: the deviation over an area A is G / √A, and the granularity G grows with the
/// grain's mean area (G ∝ size). A pixel much bigger than the grain: the deviation ∝ size / pitch
/// (bigger grains, a stronger grain). Much smaller: it saturates (the grain resolved; the size then
/// shows as its scale). At size 1, the deviation it always had.
pub fn sigma_density(rms: f64, clump: f64, pitch: f64, size: f64) -> f64 {
    let grain = 2.0 * clump * size;
    rms * SELWYN_48 * size / (pitch * pitch + grain * grain).sqrt()
}

pub fn pitch_um(long_side_px: u32, fmt: &str, custom_mm: f32) -> f64 {
    let mm = FORMATS.iter().find(|(n, _)| *n == fmt).map(|f| f.1).unwrap_or(if fmt == "custom" { custom_mm } else { 36.0 });
    mm as f64 * 1000.0 / long_side_px.max(1) as f64
}

/// Grain profile of a film stock category, completed by the film's own (`grain_profile`).
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub model: u32,
    pub rms: f64,
    pub clump_um: f64,
    pub color: bool,
    pub rho: f64,
    pub layer: [f32; 3],
    pub peak: f64,
    pub width: f64,
    pub sharpen: f64,
}

pub fn profile(stock_grain: Option<&serde_json::Value>, category: &str) -> Profile {
    let d = |rms, clump, color, rho, layer: [f32; 3], peak, width| Profile {
        model: 0,
        rms,
        clump_um: clump,
        color,
        rho,
        layer,
        peak,
        width,
        sharpen: 0.6,
    };
    let mut p = match category {
        "color_negative" => d(11.0, 4.0, true, 0.45, [1.0, 0.9, 1.35], 0.55, 0.9),
        "color_slide" => d(9.0, 3.5, true, 0.5, [1.0, 0.9, 1.25], 0.9, 1.0),
        "instant_color" => d(8.0, 6.0, true, 0.6, [1.0, 1.0, 1.2], 0.6, 1.0),
        "instant_bw" => d(8.0, 6.0, false, 0.45, [1.0, 1.0, 1.2], 0.6, 1.0),
        "infrared_bw" => d(20.0, 7.0, false, 0.45, [1.0, 1.0, 1.2], 0.5, 1.0),
        "cinema" => d(8.0, 3.5, true, 0.45, [1.0, 0.9, 1.3], 0.55, 0.9),
        "cinema_bw" => d(12.0, 5.0, false, 0.45, [1.0, 1.0, 1.2], 0.5, 0.95),
        _ => d(12.0, 5.0, false, 0.45, [1.0, 1.0, 1.2], 0.5, 0.95),
    };
    if let Some(g) = stock_grain.and_then(|g| g.as_object()) {
        let f = |k: &str| g.get(k).and_then(|v| v.as_f64());
        if let Some(v) = f("rms") {
            p.rms = v;
        }
        if let Some(v) = f("clump_um") {
            p.clump_um = v;
        }
        if let Some(v) = g.get("color").and_then(|v| v.as_bool()) {
            p.color = v;
        }
        if let Some(v) = f("rho") {
            p.rho = v;
        }
        if let Some(v) = f("peak") {
            p.peak = v;
        }
        if let Some(v) = f("width") {
            p.width = v;
        }
        if let Some(v) = f("sharpen") {
            p.sharpen = v;
        }
        if let Some(a) = g.get("layer").and_then(|v| v.as_array()) {
            for (i, v) in a.iter().take(3).enumerate() {
                p.layer[i] = v.as_f64().unwrap_or(1.0) as f32;
            }
        }
    }
    p
}

/// OpenCV Gaussian kernel for a float image (`GaussianBlur`, `getGaussianKernel`):
/// size cvRound(8σ + 1) | 1, computed in double, normalized, then in float.
pub fn cv_gauss_kernel(sigma: f64) -> Vec<f32> {
    let ks = (((sigma * 8.0 + 1.0).round_ties_even()) as i64 | 1).max(1) as usize;
    let scale2x = -0.5 / (sigma * sigma);
    let c = (ks as f64 - 1.0) * 0.5;
    let t: Vec<f64> = (0..ks).map(|i| (scale2x * (i as f64 - c) * (i as f64 - c)).exp()).collect();
    let s: f64 = t.iter().sum();
    t.iter().map(|v| (v * (1.0 / s)) as f32).collect()
}

/// OpenCV border: REFLECT (fedcba|abcdefgh|hgfedcb) or REFLECT_101, OpenCV's default
/// when no border is given (gfedcb|abcdefgh|gfedcba).
#[derive(Clone, Copy, PartialEq)]
pub enum Border {
    Reflect,
    Reflect101,
}

#[inline]
pub(crate) fn border_index(i: isize, n: isize, b: Border) -> usize {
    if n == 1 {
        return 0;
    }
    let mut i = i;
    loop {
        if i < 0 {
            i = if b == Border::Reflect { -i - 1 } else { -i };
        } else if i >= n {
            i = if b == Border::Reflect { 2 * n - i - 1 } else { 2 * n - i - 2 };
        } else {
            return i as usize;
        }
    }
}

/// `cv2.GaussianBlur(img, (0, 0), sigma, borderType=…)` on a float32 plane (rows then
/// columns, like OpenCV's separable filter).
pub fn cv_gaussian_blur(src: &[f32], w: usize, h: usize, sigma: f64, border: Border) -> Vec<f32> {
    cv_gaussian_blur_xy(src, w, h, sigma, sigma, border)
}

/// `cv2.GaussianBlur(img, (0, 0), sigmaX=sx, sigmaY=sy)` (separate kernel per axis).
pub fn cv_gaussian_blur_xy(src: &[f32], w: usize, h: usize, sx: f64, sy: f64, border: Border) -> Vec<f32> {
    let k = cv_gauss_kernel(sx);
    let ky = cv_gauss_kernel(sy);
    let r = (k.len() / 2) as isize;
    let ry = (ky.len() / 2) as isize;
    // same per-pixel addition order as the direct version (taps in order): result
    // bit-identical, but the interior without border computation and the columns vectorized
    let mut tmp = vec![0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let s = &src[y * w..(y + 1) * w];
        let n = k.len();
        // row extended by its borders: s_ext[x + j] = s[border(x + j - r)]
        let ext: Vec<f32> = (0..w + n - 1).map(|i| s[border_index(i as isize - r, w as isize, border)]).collect();
        for (x, o) in row.iter_mut().enumerate() {
            let win = &ext[x..x + n];
            let mut acc = 0f32;
            for (kv, v) in k.iter().zip(win) {
                acc += kv * v;
            }
            *o = acc;
        }
    });
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        row.fill(0.0);
        for (j, kv) in ky.iter().enumerate() {
            let sy = border_index(y as isize + j as isize - ry, h as isize, border);
            let t = &tmp[sy * w..(sy + 1) * w];
            for (o, v) in row.iter_mut().zip(t) {
                *o += kv * v;
            }
        }
    });
    out
}

/// `_std`: standard deviation over a regular subsample (the field is stationary).
fn sub_std(a: &[f32], w: usize, h: usize) -> f64 {
    let step = ((((w * h) as f64 / 250_000.0).sqrt()) as usize).max(1);
    let vals: Vec<f64> = (0..h).step_by(step).flat_map(|y| (0..w).step_by(step).map(move |x| (y, x))).map(|(y, x)| a[y * w + x] as f64).collect();
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    var.sqrt().max(1e-6)
}

/// `_field`: grain field with standard deviation 1 (GearGrain fBm).
pub fn field(w: usize, h: usize, sigma_px: f64, rng: &mut Pcg64, sharpen: f64) -> Vec<f32> {
    let mut acc = vec![0f32; w * h];
    for i in 0..3 {
        let s = sigma_px / (1u32 << i) as f64;
        let mut n = vec![0f32; w * h];
        rng.fill_standard_normal_f32(&mut n);
        if s >= 0.35 {
            n = cv_gaussian_blur(&n, w, h, s, Border::Reflect);
            let sd = sub_std(&n, w, h) as f32;
            n.par_iter_mut().for_each(|v| *v /= sd);
        }
        let a = 0.55f32.powi(i);
        acc.par_iter_mut().zip(n.par_iter()).for_each(|(o, v)| *o += v * a);
        if s < 0.35 {
            break;
        }
    }
    if sharpen > 0.0 && sigma_px >= 0.5 {
        // like GearFilm: this blur is called without a border, hence REFLECT_101 (OpenCV default)
        let b = cv_gaussian_blur(&acc, w, h, 2.0 * sigma_px, Border::Reflect101);
        let k = sharpen as f32;
        acc.par_iter_mut().zip(b.par_iter()).for_each(|(o, v)| *o += k * (*o - v));
    }
    let sd = sub_std(&acc, w, h) as f32;
    acc.par_iter_mut().for_each(|v| *v /= sd);
    acc
}

/// Grain noise of a `w` × `h` image: one plane (B&W grain) or three (colour), plus
/// the amplitude in density. `None`: no grain.
pub struct Noise {
    pub planes: Vec<Vec<f32>>,
    pub sigma_d: f32,
    pub peak: f32,
    pub width: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn noise(w: usize, h: usize, prof: &Profile, pitch: f64, intensity: f64, size: f64, mono: bool, seed: u32) -> Option<Noise> {
    let intensity = intensity / 100.0;
    let rms = prof.rms / 1000.0;
    if intensity <= 0.0 || rms <= 0.0 {
        return None;
    }
    let clump = prof.clump_um;
    let sigma_d = sigma_density(rms, clump, pitch, if prof.model == 1 { size } else { 1.0 }) * intensity;
    let sigma_px = clump * size / pitch;
    let mut rng = Pcg64::default_rng(seed as u64 + 7919);
    let color = prof.color && !mono;
    let planes = if color {
        let rho = prof.rho;
        let common = field(w, h, sigma_px, &mut rng, prof.sharpen);
        let lmean = (prof.layer[0] + prof.layer[1] + prof.layer[2]) / 3.0;
        let (a, b) = (rho.sqrt() as f32, (1.0 - rho).sqrt() as f32);
        let mut out = Vec::with_capacity(3);
        for c in 0..3 {
            let own = field(w, h, sigma_px * (1.0 + 0.25 * (prof.layer[c] as f64 - 1.0)), &mut rng, prof.sharpen);
            let k = prof.layer[c] / lmean;
            out.push(common.par_iter().zip(own.par_iter()).map(|(cm, ow)| (a * cm + b * ow) * k).collect());
        }
        out
    } else {
        vec![field(w, h, sigma_px, &mut rng, prof.sharpen)]
    };
    Some(Noise { planes, sigma_d: sigma_d as f32, peak: prof.peak as f32, width: prof.width as f32 })
}


// ------------------------------------------------------------------ grain computed by the GPU --
// Same signature as `noise` (Gaussian octaves, sharpening, correlated colour layers,
// standard deviation 1), but tile by tile on the GPU: white noise drawn from a hash of the
// coordinates (same value wherever it is computed, no more sequential draw of a block), filtered by
// a Gaussian window. The field is a sum of "white noise stream × Gaussian" terms.
// At reduced levels, each term is replaced by the equivalent Gaussian at the level (averaged block
// width added) and the amplitude is that of the averaged full-resolution field.

/// Widest direct window: a term whose σ needs more draws its white noise on a coarser lattice
/// (every `q` pixels) filtered by σ/q (see `lattice`): a large grain on a large image (11 000
/// pixels on 24 × 36, Size above 1) stays computed tile by tile.
pub const GPU_MAX_RADIUS: u32 = 12;

/// σ (in lattice steps) aimed at by a term on a lattice: wide enough for the field to stay even
/// between the nodes (Gaussian of 1.25 to 2.5 steps), the window within GPU_MAX_RADIUS.
const LATTICE_SIGMA: f64 = 2.5;

/// A term too wide for the direct window: (lattice step q, σ in steps, weight factor). The
/// field of white noise per node filtered by σ/q has the covariance of the white noise per pixel
/// filtered by σ; its deviation per axis is Σk(σ/q)² against Σk(σ)²: the factor brings it back.
fn lattice(sigma: f64) -> (u32, f64, f64) {
    let q = (sigma / LATTICE_SIGMA).ceil().max(2.0);
    let s = sigma / q;
    let sq = |s: f64| kernel_1d(s).iter().map(|v| v * v).sum::<f64>();
    (q as u32, s, sq(sigma) / sq(s))
}

/// One term of the field: white noise stream, σ in pixels (0: no blur), per-channel weight.
#[derive(Clone, Copy, Debug)]
struct Term {
    stream: u32,
    sigma: f64,
    w: [f64; 3],
}

/// Radius of OpenCV's Gaussian kernel for σ (size cvRound(8σ + 1) | 1); 0: no blur.
pub fn gpu_radius(sigma: f64) -> u32 {
    if sigma < 0.2 {
        return 0;
    }
    ((((sigma * 8.0 + 1.0).round_ties_even()) as i64 | 1) / 2).max(0) as u32
}

/// 1D kernel of a term: normalized OpenCV Gaussian (or Dirac without blur).
fn kernel_1d(sigma: f64) -> Vec<f64> {
    if gpu_radius(sigma) == 0 {
        return vec![1.0];
    }
    cv_gauss_kernel(sigma).iter().map(|v| *v as f64).collect()
}

/// Dot product of two centred 1D kernels.
fn dot_centered(a: &[f64], b: &[f64]) -> f64 {
    let (ra, rb) = (a.len() as isize / 2, b.len() as isize / 2);
    let mut s = 0.0;
    for (i, va) in a.iter().enumerate() {
        let j = i as isize - ra + rb;
        if j >= 0 && (j as usize) < b.len() {
            s += va * b[j as usize];
        }
    }
    s
}

/// Convolution of a kernel with an `n`-pixel box (average of a reduced-level block).
fn box_conv(k: &[f64], n: usize) -> Vec<f64> {
    if n <= 1 {
        return k.to_vec();
    }
    let mut o = vec![0.0; k.len() + n - 1];
    for (i, v) in k.iter().enumerate() {
        for d in 0..n {
            o[i + d] += v / n as f64;
        }
    }
    o
}

/// Variance of a field (sum of terms, channel 0): terms of the same stream are correlated,
/// those of different streams are not. `ker`: 1D kernel of each term (separable field: squared).
fn variance(terms: &[Term], ker: &[Vec<f64>]) -> f64 {
    let mut v = 0.0;
    for (i, a) in terms.iter().enumerate() {
        for (j, b) in terms.iter().enumerate() {
            if a.stream == b.stream {
                let d = dot_centered(&ker[i], &ker[j]);
                v += a.w[0] * b.w[0] * d * d;
            }
        }
    }
    v
}

/// Terms of a field with standard deviation 1 over streams `stream0..`: octaves (`_field`), sharpening.
fn field_terms(sigma_px: f64, sharpen: f64, stream0: u32) -> Vec<Term> {
    let mut base: Vec<Term> = Vec::new();
    for i in 0..3u32 {
        let s = sigma_px / (1u32 << i) as f64;
        let a = 0.55f64.powi(i as i32);
        if s >= 0.35 {
            // octave blurred then brought back to standard deviation 1 (in 2D: Σk²)
            let sd = kernel_1d(s).iter().map(|v| v * v).sum::<f64>();
            base.push(Term { stream: stream0 + i, sigma: s, w: [a / sd; 3] });
        } else {
            base.push(Term { stream: stream0 + i, sigma: 0.0, w: [a; 3] });
            break;
        }
    }
    let mut terms = Vec::new();
    if sharpen > 0.0 && sigma_px >= 0.5 {
        // acc + k (acc − blur(acc, 2σ)): each term, plus its blurred version (composed Gaussians)
        let s2 = 2.0 * sigma_px;
        for t in &base {
            terms.push(Term { w: t.w.map(|v| v * (1.0 + sharpen)), ..*t });
            terms.push(Term { sigma: (t.sigma * t.sigma + s2 * s2).sqrt(), w: t.w.map(|v| -v * sharpen), ..*t });
        }
    } else {
        terms = base;
    }
    // standard deviation 1, computed exactly from the kernels
    let ker: Vec<Vec<f64>> = terms.iter().map(|t| kernel_1d(t.sigma)).collect();
    let sd = variance(&terms, &ker).sqrt().max(1e-9);
    for t in &mut terms {
        t.w = t.w.map(|v| v / sd);
    }
    terms
}

/// Grain for the GPU at level `level`: aux words (6 per term: stream, σ at the level, radius |
/// lattice step << 16, weights r, g, b), amplitude in density, peak, width. `None`: no grain.
/// A term wider than the direct window goes on a lattice (`lattice`); a sharpened field then
/// loses its sharpening (its two terms share their noise: one on the pixels, its blurred twin on
/// a lattice would no longer cancel it), decided at full resolution so every zoom shows the same
/// grain.
pub fn gpu_grain(prof: &Profile, pitch: f64, intensity: f64, size: f64, mono: bool, level: u32) -> Option<(Vec<u32>, f32, f32, f32)> {
    let intensity = intensity / 100.0;
    let rms = prof.rms / 1000.0;
    if intensity <= 0.0 || rms <= 0.0 {
        return None;
    }
    let clump = prof.clump_um;
    let sigma_d = sigma_density(rms, clump, pitch, if prof.model == 1 { size } else { 1.0 }) * intensity;
    let sigma_px = clump * size / pitch;
    // fields: (terms with standard deviation 1, per-channel weights), like `noise`
    let mut fields: Vec<(Vec<Term>, [f64; 3])> = Vec::new();
    // the sharpening's blurred terms (2.24 σ) too wide for the direct window: no sharpening
    let widest =
        if prof.color && !mono { prof.layer.iter().map(|&l| sigma_px * (1.0 + 0.25 * (l as f64 - 1.0))).fold(sigma_px, f64::max) } else { sigma_px };
    let sharpen = if prof.model == 1 && gpu_radius(5f64.sqrt() * widest) > GPU_MAX_RADIUS { 0.0 } else { prof.sharpen };
    if prof.color && !mono {
        let rho = prof.rho;
        let lmean = (prof.layer[0] + prof.layer[1] + prof.layer[2]) as f64 / 3.0;
        let (a, b) = (rho.sqrt(), (1.0 - rho).sqrt());
        let k: [f64; 3] = [0, 1, 2].map(|c| prof.layer[c] as f64 / lmean);
        fields.push((field_terms(sigma_px, sharpen, 0), k.map(|kc| a * kc)));
        for c in 0..3 {
            let s = sigma_px * (1.0 + 0.25 * (prof.layer[c] as f64 - 1.0));
            let mut w = [0.0; 3];
            w[c] = b * k[c];
            fields.push((field_terms(s, sharpen, 4 * (c as u32 + 1)), w));
        }
    } else {
        fields.push((field_terms(sigma_px, sharpen, 0), [1.0; 3]));
    }
    let step = 1usize << level;
    let b = step as f64;
    let mut words = Vec::new();
    for (terms, chw) in &fields {
        // reduced level: equivalent Gaussian (averaged block added), amplitude of the averaged field
        let lv: Vec<Term> = terms
            .iter()
            .map(|t| Term { sigma: if level == 0 { t.sigma } else { (t.sigma * t.sigma + (b * b - 1.0) / 12.0).sqrt() / b }, ..*t })
            .collect();
        let scale = if level == 0 {
            1.0
        } else {
            let full: Vec<Vec<f64>> = terms.iter().map(|t| box_conv(&kernel_1d(t.sigma), step)).collect();
            let lk: Vec<Vec<f64>> = lv.iter().map(|t| kernel_1d(t.sigma)).collect();
            (variance(terms, &full) / variance(&lv, &lk).max(1e-12)).sqrt()
        };
        for t in &lv {
            let (mut sigma, mut r, mut k) = (t.sigma, gpu_radius(t.sigma), 1.0);
            if r > GPU_MAX_RADIUS {
                if prof.model != 1 {
                    return None;
                }
                let (q, s, f) = lattice(t.sigma);
                sigma = s;
                r = gpu_radius(s) | (q << 16);
                k = f;
            }
            words.push(t.stream);
            words.push((sigma as f32).to_bits());
            words.push(r);
            for c in chw {
                words.push(((t.w[0] * scale * k * c) as f32).to_bits());
            }
        }
    }
    Some((words, sigma_d as f32, prof.peak as f32, prof.width as f32))
}

#[cfg(test)]
mod selwyn_tests {
    use super::*;

    /// A grain too wide for the direct window (11 000 pixels on 24 x 36, Size 3): still computed
    /// tile by tile, its wide terms on a lattice within the window, no more sharpening.
    #[test]
    fn a_wide_grain_goes_on_a_lattice() {
        let prof = Profile { model: 1, ..profile(None, "color_negative") };
        let pitch = 36_000.0 / 11_000.0;
        let (words, ..) = gpu_grain(&prof, pitch, 100.0, 3.0, false, 0).expect("grain on the GPU");
        let radii: Vec<u32> = words.chunks(6).map(|t| t[2]).collect();
        assert!(radii.iter().all(|r| r & 0xffff <= GPU_MAX_RADIUS), "{radii:?}");
        assert!(radii.iter().any(|r| r >> 16 > 1), "{radii:?}");
        // 3 octaves (the last one white or not) per field, 4 fields: no sharpening pairs
        assert!(words.len() / 6 <= 12, "{}", words.len() / 6);
        // the sharpening kept where the window holds it
        let (fine, ..) = gpu_grain(&prof, pitch, 100.0, 1.0, false, 0).unwrap();
        assert!(fine.chunks(6).all(|t| t[2] >> 16 == 0) && fine.len() / 6 > 12);
    }

    /// The lattice field, along one axis as the kernel computes it: the deviation and the
    /// correlation of the white noise per pixel filtered by σ (that of the direct window).
    #[test]
    fn the_lattice_has_the_statistics_of_the_direct_window() {
        for sigma in [4.0, 9.0, 30.0] {
            let (q, s, k) = lattice(sigma);
            let r = gpu_radius(s) as i32;
            let mut rng = Pcg64::default_rng(7);
            let nodes: Vec<f64> = (0..40_000).map(|_| rng.standard_normal()).collect();
            let n = (nodes.len() as i32 - 2 * r - 4) * q as i32;
            let f: Vec<f64> = (0..n)
                .map(|x| {
                    let u = (x as f64 + 0.5) / q as f64 - 0.5;
                    let c = u.floor() as i32;
                    let fr = u - c as f64;
                    let (mut v, mut norm) = (0.0, 0.0);
                    for d in -r..=r + 1 {
                        let g = (-0.5 * (d as f64 - fr).powi(2) / (s * s)).exp();
                        v += g * nodes[(c + d + r + 1) as usize];
                        norm += g;
                    }
                    v / norm
                })
                .collect();
            let var = |lag: usize| f.iter().zip(&f[lag..]).map(|(a, b)| a * b).sum::<f64>() / (f.len() - lag) as f64;
            // one axis: the variance times the factor (the factor is the ratio of the 2D deviations)
            let direct = kernel_1d(sigma).iter().map(|v| v * v).sum::<f64>();
            let got = var(0) * k;
            assert!((got / direct - 1.0).abs() < 0.06, "σ {sigma}: {got} against {direct}");
            // correlation at a lag of σ: exp(−1/4) for a Gaussian of σ convolved with itself
            let c = var(sigma.round() as usize) / var(0);
            let want = (-(sigma.round() * sigma.round()) / (4.0 * sigma * sigma)).exp();
            assert!((c - want).abs() < 0.04, "σ {sigma}: correlation {c} against {want}");
        }
    }

    /// Size 1 keeps the deviation of before; a grain finer than the pixel: the deviation follows
    /// the size (Size × acted on nothing there); coarser: it saturates.
    #[test]
    fn the_size_sets_the_strength_where_the_grain_is_finer_than_a_pixel() {
        let (rms, clump) = (0.011, 4.0);
        let before = |pitch: f64| rms * SELWYN_48 / (pitch * pitch + (2.0 * clump) * (2.0 * clump)).sqrt();
        for pitch in [4.5, 18.0, 60.0] {
            assert!((sigma_density(rms, clump, pitch, 1.0) - before(pitch)).abs() < 1e-12);
        }
        // 2000 px on 24 × 36: 18 µm a pixel
        let r = sigma_density(rms, clump, 18.0, 4.0) / sigma_density(rms, clump, 18.0, 1.0);
        // (× 2.15: the grain, 0.9 px at that size, nears the pixel and the strength starts to level off)
        assert!(r > 2.0, "{r}");
        let r = sigma_density(rms, clump, 18.0, 0.5) / sigma_density(rms, clump, 18.0, 1.0);
        assert!(r < 0.6, "{r}");
        // a pixel far finer than the grain: nearly the same strength whatever the size
        let r = sigma_density(rms, clump, 0.5, 4.0) / sigma_density(rms, clump, 0.5, 1.0);
        assert!((r - 1.0).abs() < 0.02, "{r}");
    }
}
