//! `k_cop`, `k_cgrade`: the Grade and its single-section nodes (Exposure, Tone, Contrast, White
//! Balance, Color Mixer, Vibrance, Color Grading, Color Balance, HDR Balance, Vignette), with the
//! colour operations of color_ops.wgsl they call; `k_saturation`, `k_hueshift`, `k_invert`,
//! `k_clamp`, `k_chromatic`.
//!
//! The settings in aux are decoded once per job, and what depends on them alone (powers of 2,
//! the white balance's ratio, the balances' attenuations) is computed then: the same values the
//! WGSL computes for every pixel. A section whose settings leave every value as it is (no
//! exposure, no tone) is skipped where the WGSL's result is then exactly its input.
//!
//! The Grade runs L pixels of a row at a time, each channel in an array of L (`Lanes`): every
//! step is a loop over the L pixels without a branch (the WGSL's branches are both computed and
//! one selected, the same values) nor a call (exp2, log2, pow, cos from `vmath`), which the
//! compiler turns into SIMD instructions, as lavapipe does with its 8 pixels.
use super::px::*;
use super::vmath;
use super::Cx;
use crate::Job;
use adam_core::TILE;

pub(super) type V3 = [f32; 3];

#[inline]
pub(super) fn dot3(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn max3(c: V3) -> f32 {
    c[0].max(c[1]).max(c[2])
}

#[inline]
fn min3(c: V3) -> f32 {
    c[0].min(c[1]).min(c[2])
}

/// WGSL `pow`: NaN for a negative x (lavapipe computes it as exp2(y × log2 x)).
#[inline]
pub(super) fn wpow(x: f32, y: f32) -> f32 {
    if x < 0.0 {
        f32::NAN
    } else {
        x.powf(y)
    }
}

/// WGSL constants written as a division of literals are computed at full precision before they
/// become f32 (an f32 division can be one bit off).
const THIRD: f32 = (1.0f64 / 3.0) as f32;
const TWO_THIRDS: f32 = (2.0f64 / 3.0) as f32;
const SIXTH: f32 = (1.0f64 / 6.0) as f32;

/// `op_saturation`: distance from the luminance × f.
#[inline]
pub(super) fn op_saturation(c: V3, f: f32, w: V3) -> V3 {
    let y = dot3(w, c);
    [y + (c[0] - y) * f, y + (c[1] - y) * f, y + (c[2] - y) * f]
}

/// `op_kelvin_rgb`: black-body colour at `kelvin` (Tanner Helland).
fn op_kelvin_rgb(kelvin: f32) -> V3 {
    let t = clampf(kelvin, 1000.0, 40000.0) / 100.0;
    let mut r = 1.0;
    let g;
    let b;
    if t > 66.0 {
        r = clampf(329.698727446 * wpow(t - 60.0, -0.1332047592) / 255.0, 0.0, 1.0);
    }
    if t <= 66.0 {
        g = clampf((99.4708025861 * t.ln() - 161.1195681661) / 255.0, 0.0, 1.0);
    } else {
        g = clampf(288.1221695283 * wpow(t - 60.0, -0.0755148492) / 255.0, 0.0, 1.0);
    }
    if t >= 66.0 {
        b = 1.0;
    } else if t <= 19.0 {
        b = 0.0;
    } else {
        b = clampf((138.5177312231 * (t - 10.0).ln() - 305.0447927307) / 255.0, 0.0, 1.0);
    }
    [r, g, b]
}

// The functions below compute every branch of the WGSL and select the one it takes: the same
// values, and no branch in the loops over the pixels (see the module's doc).

/// `if c { a } else { b }`, both computed.
#[inline(always)]
fn sel(c: bool, a: f32, b: f32) -> f32 {
    if c {
        a
    } else {
        b
    }
}

#[inline(always)]
fn sel3(c: bool, a: V3, b: V3) -> V3 {
    [sel(c, a[0], b[0]), sel(c, a[1], b[1]), sel(c, a[2], b[2])]
}

// `op_mixer_ok` and its helpers (color_ops.wgsl): OKLCh from ACEScg, the ranges' centres
// (radians, the first one again a turn later), the edge of the Rec.709 colours.
const OK_PI: f32 = std::f32::consts::PI;
const OK_CENTERS: [f32; 9] = [0.51022781, 0.92110973, 1.91583396, 2.48701215, 3.39935859, 4.60857680, 5.12732356, 5.73102247, 6.79341312];

#[inline(always)]
fn ok_cbrt(x: f32) -> f32 {
    let r = vmath::exp2(vmath::log2(x.abs().max(1e-30)) * THIRD);
    sel(x > 0.0, r, sel(x < 0.0, -r, 0.0))
}

#[inline(always)]
fn ok_from_acescg(c: V3) -> V3 {
    let l = ok_cbrt(0.63176084 * c[0] + 0.34889798 * c[1] + 0.019335819 * c[2]);
    let m = ok_cbrt(0.27006061 * c[0] + 0.63093158 * c[1] + 0.099001004 * c[2]);
    let s = ok_cbrt(0.098743928 * c[0] + 0.18523091 * c[1] + 0.71602235 * c[2]);
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

#[inline(always)]
fn ok_lms_cbrt(lab: V3) -> V3 {
    [
        lab[0] + 0.3963377774 * lab[1] + 0.2158037573 * lab[2],
        lab[0] - 0.1055613458 * lab[1] - 0.0638541728 * lab[2],
        lab[0] - 0.0894841775 * lab[1] - 1.2914855480 * lab[2],
    ]
}

#[inline(always)]
fn ok_to_acescg(lab: V3) -> V3 {
    let p = ok_lms_cbrt(lab).map(|q| q * q * q);
    [
        2.0685799 * p[0] - 1.1752057 * p[1] + 0.10662915 * p[2],
        -0.87622980 * p[0] + 2.1498226 * p[1] - 0.27358360 * p[2],
        -0.058594349 * p[0] - 0.39407871 * p[1] + 1.4526742 * p[2],
    ]
}

#[inline(always)]
fn ok_edge(ca: f32, sb: f32) -> f32 {
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..16 {
        let x = 0.5 * (lo + hi);
        let p = ok_lms_cbrt([1.0, x * ca, x * sb]).map(|q| q * q * q);
        let r = 4.0767416621 * p[0] - 3.3077115913 * p[1] + 0.2309699292 * p[2];
        let g = -1.2684380046 * p[0] + 2.6097574011 * p[1] - 0.3413193965 * p[2];
        let b = -0.0041960863 * p[0] - 0.7034186147 * p[1] + 1.7076147010 * p[2];
        let inside = r.min(g).min(b) >= 0.0;
        lo = sel(inside, x, lo);
        hi = sel(inside, hi, x);
    }
    lo
}

#[inline(always)]
fn ok_sat_gain(s: f32) -> f32 {
    sel(s > 0.0, vmath::exp2(s), (1.0 + s).max(0.0))
}

#[inline(always)]
fn ok_soft(u: f32) -> f32 {
    let k = 0.75f32;
    let e = vmath::exp2((u - k) / (1.0 - k) * 2.8853900817779268);
    sel(u > k, k + (1.0 - k) * (1.0 - 2.0 / (e + 1.0)), u)
}

/// `op_rgb_to_hls`: (h, l, s) like Python's colorsys.
#[inline(always)]
fn op_rgb_to_hls(c: V3) -> V3 {
    let mx = max3(c);
    let mn = min3(c);
    let l = (mx + mn) * 0.5;
    let d = mx - mn;
    let s = sel(l < 0.5, d / (mx + mn), d / (2.0 - mx - mn));
    let hr = (c[1] - c[2]) / d + sel(c[1] < c[2], 6.0, 0.0);
    let hg = (c[2] - c[0]) / d + 2.0;
    let hb = (c[0] - c[1]) / d + 4.0;
    let h = sel(c[0] == mx, hr, sel(c[1] == mx, hg, hb)) / 6.0;
    let on = d > 1e-6;
    [sel(on, h, 0.0), l, sel(on, s, 0.0)]
}

#[inline(always)]
fn op_hue_to_rgb(p: f32, q: f32, t_in: f32) -> f32 {
    let t = sel(t_in < 0.0, t_in + 1.0, t_in);
    let t = sel(t > 1.0, t - 1.0, t);
    let a = p + (q - p) * 6.0 * t;
    let c = p + (q - p) * (TWO_THIRDS - t) * 6.0;
    sel(t < SIXTH, a, sel(t < 0.5, q, sel(t < TWO_THIRDS, c, p)))
}

#[inline(always)]
fn op_hls_to_rgb(h: f32, l: f32, s: f32) -> V3 {
    let q = sel(l < 0.5, l * (1.0 + s), l + s - l * s);
    let p = 2.0 * l - q;
    let grey = s < 1e-6;
    [sel(grey, l, op_hue_to_rgb(p, q, h + THIRD)), sel(grey, l, op_hue_to_rgb(p, q, h)), sel(grey, l, op_hue_to_rgb(p, q, h - THIRD))]
}

/// `bell`: raised cosine around `center`, half width `hw`.
#[inline(always)]
fn bell(x: f32, center: f32, hw: f32) -> f32 {
    let d = (x - center) / hw;
    sel(d < -1.0 || d > 1.0, 0.0, 0.5 * (1.0 + vmath::cos(d * std::f32::consts::PI)))
}

#[inline(always)]
fn hue_weight(h: f32, center: f32, width: f32) -> f32 {
    let d = h - center;
    let d = sel(d > 0.5, d - 1.0, d);
    let d = sel(d < -0.5, d + 1.0, d).abs();
    let t = 1.0 - d / width;
    sel(d >= width, 0.0, t * t * (3.0 - 2.0 * t))
}

#[inline(always)]
fn log_zone(luma: f32, midgrey: f32, stops: f32) -> f32 {
    let z = vmath::log2(luma.max(1e-10) / midgrey.max(1e-10)) / (2.0 * stops) + 0.5;
    clampf(z, 0.0, 1.0)
}

/// `cb_att`: the Color Balance's attenuation of a positive (× pos) or negative (÷ 3) offset.
#[inline]
fn cb_att(v: f32, pos: f32) -> f32 {
    if v > 0.0 {
        v * pos
    } else {
        v * THIRD
    }
}

#[inline(always)]
fn scale3(c: V3, k: f32) -> V3 {
    [c[0] * k, c[1] * k, c[2] * k]
}

/// One Color Balance (`cg_balance` at `base`): its settings and attenuated offsets.
struct Balance {
    master: f32,
    amounts: V3,
    /// cb_att of the shadows, midtones and highlights offsets, per channel.
    s: V3,
    m: V3,
    h: V3,
    /// Every offset 0: the result is the input plus ±0.
    zero: bool,
}

impl Balance {
    fn new(g: &[f32], base: usize) -> Self {
        let v = |k: usize| -> V3 { [g[base + k], g[base + k + 1], g[base + k + 2]] };
        let (sha, mid, hig) = (v(4), v(7), v(10));
        let s = sha.map(|x| cb_att(x, 0.05));
        let m = mid.map(|x| cb_att(x, 0.2));
        let h = hig.map(|x| cb_att(x, 0.67));
        // (finite factors: inf × 0 would be NaN)
        let finite = g[base].is_finite() && v(1).iter().all(|a| a.is_finite());
        let zero = finite && [s, m, h].iter().all(|a| a.iter().all(|&x| x == 0.0));
        Balance { master: g[base], amounts: v(1), s, m, h, zero }
    }

    /// `op_color_balance`.
    #[inline(always)]
    fn apply(&self, rgb: V3, zone_w: V3) -> V3 {
        let ws = zone_w[0] * self.amounts[0];
        let wm = zone_w[1] * self.amounts[1];
        let wh = zone_w[2] * self.amounts[2];
        std::array::from_fn(|c| rgb[c] + self.master * (ws * self.s[c] + wm * self.m[c] + wh * self.h[c]))
    }

    /// Whether the balance leaves `c` exactly as it is: every offset 0 adds ±0, which changes
    /// only a zero (its sign).
    #[inline(always)]
    fn keeps(&self, c: V3) -> bool {
        self.zero && c.iter().all(|&v| v != 0.0)
    }
}

/// The Grade's settings (GradeParams::pack, aux from pad2), decoded once per job.
pub(super) struct Grade {
    g: [f32; 113],
    lw: V3,
    midgrey: f32,
    // 0 exposure
    exp_on: bool,
    exp_k: f32,
    exp_rgb: V3,
    // 1 tone
    tone_on: bool,
    tone_mg: f32,
    // 2 contrast (`op_contrast`: (v − pivot) × (1 + c × 2) + pivot): the factors (1 + c × 2) of
    // the global (÷ 10) and per-channel (÷ 3) contrasts
    con_g: f32,
    con_rgb: V3,
    // 3 white balance
    wb_m: V3,
    tint: f32,
    // 4 tone curve
    curve_on: bool,
    // 5 HSL + mixer
    hsl_on: bool,
    // perceptual mode (`op_mixer_ok`)
    mixer_ok: bool,
    mix_any: f32,
    hue_add: f32,
    sat_mult0: f32,
    lum_mult0: f32,
    mixer: [V3; 8],
    centers: [f32; 8],
    widths: [f32; 8],
    // 6, 7 balances
    cb: Balance,
    hdrb: Balance,
    // 8 wheels
    wheels_on: bool,
    wheels: [V3; 4],
    bal: f32,
    // detail
    detail_on: bool,
    // vignette
    vig: Option<Vignette>,
}

/// The post-crop vignette's settings (`cg_vignette`).
struct Vignette {
    amount: f32,
    wi: f32,
    hi: f32,
    round: f32,
    pn: f32,
    inv_pn: f32,
    fx: f32,
    fy: f32,
    mid: f32,
    feather: f32,
    prot: f32,
    center: [f32; 2],
}

const CENTERS: [f32; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 270.0, 300.0];
const WIDTHS: [f32; 8] = [30.0, 30.0, 30.0, 60.0, 30.0, 30.0, 30.0, 30.0];

impl Grade {
    pub(super) fn new(j: &Job, aux: &[u32]) -> Self {
        let g: [f32; 113] = std::array::from_fn(|i| axf(aux, j.pad2.wrapping_add(i as u32)));
        let v3 = |k: usize| -> V3 { [g[k], g[k + 1], g[k + 2]] };
        let neutral = op_kelvin_rgb(6500.0);
        let tgt = op_kelvin_rgb(g[13]);
        let wb_m = std::array::from_fn(|k| if neutral[k] > 1e-6 { tgt[k] / neutral[k].max(1e-6) } else { 1.0 });
        let mixer: [V3; 8] = std::array::from_fn(|m| v3(22 + 3 * m));
        let mut mix_any = 0.0f32;
        for m in &mixer {
            mix_any += m[0].abs();
            mix_any += m[1].abs();
            mix_any += m[2].abs();
        }
        let wheels: [V3; 4] = std::array::from_fn(|m| v3(72 + 3 * m));
        let mut any_w = 0.0f32;
        for w in &wheels {
            any_w += w[0].abs();
            any_w += w[1].abs();
            any_w += w[2].abs();
        }
        let vig = (g[94] != 0.0).then(|| {
            let (wi, hi) = (j.w as f32, j.h as f32);
            let round = g[96];
            let pn = 1f32.max(2.0 + 4.0 * round);
            let aspect = wi / hi;
            Vignette {
                amount: g[94],
                wi,
                hi,
                round,
                pn,
                inv_pn: 1.0 / pn,
                fx: (1.0 - round) + round * if aspect > 1.0 { 1.0 } else { 1.0 / aspect },
                fy: (1.0 - round) + round * if aspect > 1.0 { aspect } else { 1.0 },
                mid: g[95],
                feather: 0.001f32.max(g[97]),
                prot: g[98],
                center: [g[99], g[100]],
            }
        });
        Grade {
            lw: v3(87),
            midgrey: g[86],
            exp_on: g[0] != 0.0 || g[1] != 0.0 || g[2] != 0.0 || g[3] != 0.0,
            exp_k: g[0].exp2(),
            exp_rgb: v3(1).map(f32::exp2),
            tone_on: g[4] != 0.0 || g[5] != 0.0 || g[6] != 0.0 || g[7] != 0.0,
            tone_mg: g[86].max(1e-6),
            con_g: 1.0 + g[8] / 10.0 * 2.0,
            con_rgb: v3(9).map(|c| 1.0 + c / 3.0 * 2.0),
            wb_m,
            tint: g[14] * 0.1,
            curve_on: g[15] != 0.0 || g[16] != 0.0 || g[17] != 0.0 || g[18] != 0.0,
            hsl_on: g[19] != 0.0 || g[20] != 0.0 || g[21] != 0.0 || mix_any > 0.0,
            mixer_ok: g[104] > 0.5,
            mix_any,
            hue_add: g[19] / 5.0 / 360.0,
            sat_mult0: 1.0 + g[20] / 5.0,
            lum_mult0: 1.0 + g[21],
            mixer,
            centers: CENTERS.map(|c| c / 360.0),
            widths: WIDTHS.map(|w| w / 360.0),
            cb: Balance::new(&g, 46),
            hdrb: Balance::new(&g, 59),
            wheels_on: any_w > 0.0,
            wheels,
            bal: clampf(g[84], -1.0, 1.0),
            detail_on: !(g[101] == 0.0 && g[102] == 0.0 && g[103] == 0.0),
            vig,
            g,
        }
    }

    /// `op_tone`: gains in stops around middle grey, zones in log2 of the luminance.
    #[inline(always)]
    fn tone(&self, c: V3) -> V3 {
        let g = &self.g;
        let luma_t = dot3(self.lw, c);
        let l = vmath::log2(luma_t / self.tone_mg);
        let dl = g[7] * sstep(0.0, 5.0, -l) * 2.0 + g[6] * bell(l, -2.5, 2.5) + g[5] * bell(l, 0.0, 3.0) + g[4] * sstep(0.0, 5.0, l) * 3.0;
        sel3(luma_t > 1e-6, scale3(c, vmath::exp2(dl)), c)
    }

    /// `op_tone_curve` (when one of its settings is not 0).
    #[inline(always)]
    fn tone_curve(&self, c: V3) -> V3 {
        let g = &self.g;
        let lc = clampf(dot3(self.lw, c), 0.0, 1.0);
        let dl = g[15] * bell(lc, 0.0, 0.3) + g[16] * bell(lc, 0.3, 0.3) + g[17] * bell(lc, 0.7, 0.3) + g[18] * bell(lc, 1.0, 0.3);
        scale3(c, vmath::exp2(dl))
    }

    /// `op_hsl_mixer` (when one of its settings is not 0).
    #[inline(always)]
    fn hsl_mixer(&self, c: V3) -> V3 {
        let mx = max3(c);
        let n = [clampf(c[0] / mx, 0.0, 1.0), clampf(c[1] / mx, 0.0, 1.0), clampf(c[2] / mx, 0.0, 1.0)];
        let hls = op_rgb_to_hls(n);
        let mut h = hls[0] + self.hue_add;
        let mut sat_mult = self.sat_mult0;
        let mut lum_mult = self.lum_mult0;
        if self.mix_any > 0.0 {
            let (mut dh, mut ds, mut dl) = (0.0f32, 0.0f32, 0.0f32);
            for k in 0..8 {
                let wk = hue_weight(hls[0], self.centers[k], self.widths[k]);
                dh += self.mixer[k][0] * wk;
                ds += self.mixer[k][1] * wk;
                dl += self.mixer[k][2] * wk;
            }
            h += dh * (30.0f64 / 360.0) as f32;
            sat_mult *= 1.0 + ds;
            lum_mult *= 1.0 + dl;
        }
        h -= vmath::floor(h);
        let o = scale3(op_hls_to_rgb(h, hls[1], hls[2]), mx * lum_mult);
        let o = sel3(sat_mult != 1.0, op_saturation(o, sat_mult, self.lw), o);
        sel3(mx > 1e-6, o, c)
    }

    /// `op_mixer_ok`: the global HSL and the Color Mixer in OKLCh (perceptual mode).
    #[inline(always)]
    fn mixer_ok(&self, c: V3) -> V3 {
        let g = &self.g;
        let (hue, sat, lum) = (g[19], g[20], g[21]);
        let lab = ok_from_acescg(c);
        let chroma = (lab[1] * lab[1] + lab[2] * lab[2]).sqrt();
        let h = vmath::atan2(lab[2], lab[1]);
        let h = sel(h < 0.0, h + 2.0 * OK_PI, h);
        let m = &self.mixer;
        let (mut dh, mut ds, mut dl) = (0.0f32, 0.0f32, 0.0f32);
        for k in 0..8 {
            let span = OK_CENTERS[k + 1] - OK_CENTERS[k];
            let d = h - OK_CENTERS[k];
            let d = d - vmath::floor(d / (2.0 * OK_PI)) * (2.0 * OK_PI);
            let t = d / span;
            let f = 0.5 + 0.5 * vmath::cos(OK_PI * t.min(1.0));
            let n = (k + 1) % 8;
            let on = t < 1.0;
            dh += sel(on, m[k][0] * f + m[n][0] * (1.0 - f), 0.0);
            ds += sel(on, m[k][1] * f + m[n][1] * (1.0 - f), 0.0);
            dl += sel(on, m[k][2] * f + m[n][2] * (1.0 - f), 0.0);
        }
        let lp = lab[0].max(1e-9);
        let n0 = clampf(chroma / (lp * 0.03), 0.0, 1.0);
        let nf = n0 * n0 * (3.0 - 2.0 * n0);
        let h2 = h + (hue / 5.0 + dh * nf * 30.0) * (OK_PI / 180.0);
        let gain = ok_sat_gain(sat / 5.0) * ok_sat_gain(ds * nf);
        let (ca, sb) = (vmath::cos(h2), vmath::sin(h2));
        let e = ok_edge(ca, sb);
        let u = chroma / (lp * e);
        let u2 = u * gain;
        let up = sel(gain > 1.0, u.max(ok_soft(u2)), u2);
        let c2 = up * e * lp;
        let o = scale3(ok_to_acescg([lab[0], c2 * ca, c2 * sb]), vmath::exp2(dl * nf) * (1.0 + lum));
        let same = gain == 1.0 && h2 == h && dl * nf == 0.0 && lum == 0.0;
        sel3(same || lab[0] <= 1e-6, c, o)
    }

    /// `op_color_wheels` (when one of the wheels is not 0).
    #[inline(always)]
    fn wheels(&self, c: V3) -> V3 {
        let w = &self.wheels;
        let z = log_zone(dot3(self.lw, c), self.midgrey, 5.0);
        let bal = self.bal;
        let mut ws = (1.0 - z) * (1.0 - z);
        let mut wh = z * z;
        if bal > 0.0 {
            ws *= 1.0 - bal;
            wh *= 1.0 + bal * 0.5;
        } else {
            ws *= 1.0 - bal * 0.5;
            wh *= 1.0 + bal;
        }
        let wm = 0f32.max(1.0 - ws - wh);
        let h_shift = (w[0][0] * ws + w[1][0] * wm + w[2][0] * wh + w[3][0]) / 5.0 / 360.0;
        let sat_add = w[0][1] * ws + w[1][1] * wm + w[2][1] * wh + w[3][1];
        let lum_add = w[0][2] * ws + w[1][2] * wm + w[2][2] * wh + w[3][2];
        let mx = max3(c);
        let hls = op_rgb_to_hls([clampf(c[0] / mx, 0.0, 1.0), clampf(c[1] / mx, 0.0, 1.0), clampf(c[2] / mx, 0.0, 1.0)]);
        let h = hls[0] + h_shift;
        let h = h - vmath::floor(h);
        let c = sel3(h_shift != 0.0 && mx > 1e-6, scale3(op_hls_to_rgb(h, hls[1], hls[2]), mx), c);
        let c = sel3(sat_add != 0.0, op_saturation(c, 1.0 + sat_add, self.lw), c);
        sel3(lum_add != 0.0, scale3(c, 1.0 + lum_add), c)
    }

    /// `op_vibrance`.
    #[inline(always)]
    fn vibrance(&self, c: V3, vib: f32) -> V3 {
        let mx = max3(c);
        let mn = min3(c);
        let sat_cur = sel(mx > 1e-6, (mx - mn) / mx, 0.0);
        op_saturation(c, 1.0 + vib * (1.0 - clampf(sat_cur, 0.0, 1.0)), self.lw)
    }

    /// Color Balance (`cb`) or HDR Balance (`hdrb`, zones in log): `z` the zone of the luma.
    #[inline(always)]
    fn balance(b: &Balance, c: V3, z: f32) -> V3 {
        let ws = (1.0 - z) * (1.0 - z);
        let wh = z * z;
        sel3(b.keeps(c), c, b.apply(c, [ws, 0f32.max(1.0 - ws - wh), wh]))
    }

    /// `cg_section`: section `s` of the Grade on L pixels.
    #[inline(never)]
    pub(super) fn section(&self, s: u32, c: &mut Lanes) {
        let g = &self.g;
        match s {
            0 if self.exp_on => each(c, |c| std::array::from_fn(|k| c[k] * self.exp_k * self.exp_rgb[k])),
            1 if self.tone_on => each(c, |c| self.tone(c)),
            2 => {
                let p = g[12];
                each(c, |c| {
                    std::array::from_fn(|k| {
                        let v = (c[k] - p) * self.con_g + p;
                        (v - p) * self.con_rgb[k] + p
                    })
                })
            }
            3 => each(c, |c| [c[0] * self.wb_m[0], c[1] * self.wb_m[1] + self.tint, c[2] * self.wb_m[2]]),
            4 if self.curve_on => each(c, |c| self.tone_curve(c)),
            5 if self.hsl_on && self.mixer_ok => each(c, |c| self.mixer_ok(c)),
            5 if self.hsl_on => each(c, |c| self.hsl_mixer(c)),
            6 => each(c, |c| Self::balance(&self.cb, c, clampf(dot3(self.lw, c), 0.0, 1.0))),
            7 => each(c, |c| Self::balance(&self.hdrb, c, log_zone(dot3(self.lw, c), self.midgrey, 5.0))),
            8 if self.wheels_on => each(c, |c| self.wheels(c)),
            9 if g[85] != 0.0 => each(c, |c| self.vibrance(c, g[85])),
            _ => {}
        }
    }

    /// `cg_vignette` at pixels (x0 .. x0 + L, y) of job `j`'s tile.
    #[inline(never)]
    pub(super) fn vignette(&self, j: &Job, c: &mut Lanes, x0: u32, y: u32) {
        let Some(v) = &self.vig else { return };
        let py = v.hi - 1.0 - (j.ty * TILE + y) as f32;
        let cy = py / v.hi - v.center[1];
        let dy = (cy * 2.0).abs();
        let dy = if v.round > 0.0 { dy * v.fy } else { dy };
        let pdy = vmath::pow(dy, v.pn);
        let px0 = (j.tx * TILE + x0) as f32;
        for i in 0..L {
            let px = px0 + i as f32;
            let cx = px / v.wi - v.center[0];
            let dx = (cx * 2.0).abs();
            let dx = sel(v.round > 0.0, dx * v.fx, dx);
            let dist = vmath::pow(vmath::pow(dx, v.pn) + pdy, v.inv_pn);
            let t = clampf((dist - v.mid) / v.feather, 0.0, 1.0);
            let f = 1.0 - v.amount * t * t * (3.0 - 2.0 * t);
            let l = clampf(c[0][i] * self.lw[0] + c[1][i] * self.lw[1] + c[2][i] * self.lw[2], 0.0, 1.0);
            let f = sel(v.prot > 0.0, f + (1.0 - f) * l * l * v.prot, f);
            for ch in c.iter_mut() {
                ch[i] *= f;
            }
        }
    }

    /// `cg_rolloff`: the light above the threshold rounded towards 1, in Rec.709 primaries.
    fn rolloff(&self, c: V3) -> V3 {
        let [amount, start, firmness, whiten, hue] = [108, 109, 110, 111, 112].map(|k| self.g[k]);
        let roll = |x: f32| {
            if x <= start {
                return x;
            }
            let u = (x - start) / (1.0001 - start);
            start + (1.0 - start) * u.min(1.0) / wpow(1.0 + wpow(u.min(1.0 / u), firmness), 1.0 / firmness)
        };
        let to = |m: [V3; 3], v: V3| -> V3 { m.map(|r| dot3(r, v)) };
        let t = to([[1.705051, -0.621792, -0.083259], [-0.130256, 1.140805, -0.010548], [-0.024003, -0.128969, 1.152972]], c);
        let x = t[0].max(t[1].max(t[2]));
        if x <= start {
            return c;
        }
        let top = roll(x);
        // (outside Rec.709: into it as the light grows, not at once at the threshold)
        let l = t.map(|v| if v < 0.0 { v * (top / x) * (top / x) } else { v });
        let o: V3 = std::array::from_fn(|k| mix1(roll(l[k]), l[k] / x * top, hue));
        let (peak, k) = (o[0].max(o[1].max(o[2])), whiten * sstep(1.5, 16.0, x));
        let r = to([[0.613097, 0.339523, 0.047379], [0.070194, 0.916354, 0.013452], [0.020616, 0.109570, 0.869815]], o.map(|v| mix1(v, peak, k)));
        std::array::from_fn(|i| mix1(c[i], r[i], amount))
    }

    /// `cg_volumes`: the relief of the light against the input blurred small, then large.
    #[inline(never)]
    fn volumes(&self, c: &mut Lanes, bs: &Lanes, bl: &Lanes) {
        let (small, large, protect) = (self.g[105], self.g[106], self.g[107]);
        let lw = [self.g[87], self.g[88], self.g[89]];
        let ln = |v: f32| vmath::log2(v + 0.0041) * std::f32::consts::LN_2;
        for i in 0..L {
            let of = |l: &Lanes| [l[0][i], l[1][i], l[2][i]];
            let a = of(c).map(|v| v.max(0.0));
            let (la, ls, ll) = (ln(dot3(lw, a)), ln(dot3(lw, of(bs)).max(0.0)), ln(dot3(lw, of(bl)).max(0.0)));
            let d = small * clampf(la - ls, -1.2, 1.2) + large * clampf(ls - ll, -1.6, 1.6);
            let d = if d > 0.0 {
                let d = d * (1.0 - protect * sstep(0.35, 1.1, a[0].max(a[1].max(a[2]))));
                d / (1.0 + 0.45 * d)
            } else {
                d / (1.0 - 0.35 * d)
            };
            let k = vmath::exp2(d * std::f32::consts::LOG2_E);
            for l in c.iter_mut() {
                l[i] *= k;
            }
        }
    }

    /// `cg_detail`: texture, clarity and dehaze against the blurs of the input (`b`: small,
    /// medium and large).
    #[inline(never)]
    fn detail(&self, c: &mut Lanes, b: &[Lanes; 3]) {
        let (tx, cl, dh) = (self.g[101], self.g[102], self.g[103]);
        let e = 1e-6f32;
        for k in 0..3 {
            for i in 0..L {
                let v = c[k][i];
                let lc = vmath::log2(v.max(e));
                let d = (tx * (lc - vmath::log2(b[0][k][i].max(e)))
                    + cl * (lc - vmath::log2(b[1][k][i].max(e)))
                    + dh * 1.5 * (lc - vmath::log2(b[2][k][i].max(e))))
                    * (1.8f64 / 3.0) as f32;
                c[k][i] = sel(v > e, vmath::exp2(lc + d), v);
            }
        }
    }
}

#[inline]
fn rgb(v: V4) -> V3 {
    [v[0], v[1], v[2]]
}

/// Pixels computed together by the Grade (and the grain).
pub(super) const L: usize = 8;
/// L pixels, a channel per array.
type Lanes = [[f32; L]; 3];

/// `f` on each of the L pixels.
#[inline(always)]
fn each(c: &mut Lanes, f: impl Fn(V3) -> V3) {
    for i in 0..L {
        let v = f([c[0][i], c[1][i], c[2][i]]);
        c[0][i] = v[0];
        c[1][i] = v[1];
        c[2][i] = v[2];
    }
}

/// A row of a tile as f32, rgba per pixel.
pub(super) const ROW: usize = 4 * TILE as usize;
pub(super) type Row = [f32; ROW];

/// Row y of half tile `t` into `out` (the halves converted 8 at a time; `load` converts one).
#[inline]
fn row_f32(t: &[u32], y: u32, out: &mut Row) {
    use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
    let words = &t[(y * TILE * 2) as usize..][..(TILE * 2) as usize];
    let mut bits = [0u16; ROW];
    for (i, &w) in words.iter().enumerate() {
        bits[2 * i] = w as u16;
        bits[2 * i + 1] = (w >> 16) as u16;
    }
    bits.reinterpret_cast::<half::f16>().convert_to_f32_slice(out);
}

/// Pixel x of a row, `d` without one.
#[inline(always)]
pub(super) fn px_of(r: Option<&Row>, x: u32, d: V4) -> V4 {
    match r {
        Some(r) => {
            let i = (x * 4) as usize;
            [r[i], r[i + 1], r[i + 2], r[i + 3]]
        }
        None => d,
    }
}

/// `mask_at` on a row.
#[inline(always)]
pub(super) fn mask_of(r: Option<&Row>, x: u32, invert: f32) -> f32 {
    let Some(r) = r else { return 1.0 };
    let m = clampf(r[(x * 4 + 3) as usize], 0.0, 1.0);
    if invert > 0.5 {
        1.0 - m
    } else {
        m
    }
}

/// Every pixel of the tile, L pixels of a row at a time through `f(x0, y, rows)` (`rows`: row y
/// of each tile of `ins`, None for a missing one), bands of rows in parallel (`per_pixel` by L).
/// The rows are converted from halves, and the output's to halves, a row at a time.
pub(super) fn per_lanes<const N: usize>(out: &mut [u32], ins: [Option<&[u32]>; N], f: impl Fn(u32, u32, [Option<&Row>; N]) -> [V4; L] + Sync) {
    use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
    use rayon::prelude::*;
    out.par_chunks_mut((TILE * BAND * 2) as usize).enumerate().for_each(|(b, rows)| {
        let mut bufs = [[0f32; ROW]; N];
        let mut o = [0f32; ROW];
        let mut bits = [0u16; ROW];
        for r in 0..BAND {
            let y = b as u32 * BAND + r;
            for (t, buf) in ins.iter().zip(bufs.iter_mut()) {
                if let Some(t) = t {
                    row_f32(t, y, buf);
                }
            }
            let rs: [Option<&Row>; N] = std::array::from_fn(|k| ins[k].map(|_| &bufs[k]));
            for x0 in (0..TILE).step_by(L) {
                for (i, v) in f(x0, y, rs).into_iter().enumerate() {
                    o[(x0 as usize + i) * 4..][..4].copy_from_slice(&v);
                }
            }
            for c in o.iter_mut() {
                *c = super::px::half_sat(*c);
            }
            bits.reinterpret_cast_mut::<half::f16>().convert_from_f32_slice(&o);
            let words = &mut rows[(r * TILE * 2) as usize..][..(TILE * 2) as usize];
            for (i, w) in words.iter_mut().enumerate() {
                *w = bits[2 * i] as u32 | (bits[2 * i + 1] as u32) << 16;
            }
        }
    });
}

/// Every pixel of the tile through `f(x, rows)` (rows: as `per_lanes`).
#[inline]
pub(super) fn per_px<const N: usize>(out: &mut [u32], ins: [Option<&[u32]>; N], f: impl Fn(u32, [Option<&Row>; N]) -> V4 + Sync) {
    per_lanes(out, ins, |x0, _, rows| std::array::from_fn(|i| f(x0 + i as u32, rows)))
}

/// The L pixels of a row from x0 (`d(i)` without one), and their rgb.
#[inline]
fn load_lanes(r: Option<&Row>, x0: u32, d: impl Fn(usize) -> V4) -> ([V4; L], Lanes) {
    let src: [V4; L] = std::array::from_fn(|i| px_of(r, x0 + i as u32, d(i)));
    (src, std::array::from_fn(|k| std::array::from_fn(|i| src[i][k])))
}

/// The result blended with the input by mix × mask, alpha kept.
#[inline]
fn blend_lanes(src: &[V4; L], c: &Lanes, mix_: f32, m: Option<&Row>, invert: f32, x0: u32) -> [V4; L] {
    std::array::from_fn(|i| {
        let s = src[i];
        let k = mix_ * mask_of(m, x0 + i as u32, invert);
        [mix1(s[0], c[0][i], k), mix1(s[1], c[1][i], k), mix1(s[2], c[2][i], k), s[3]]
    })
}

/// `k_cgrade` (Grade): every section in GearGrading's order, the detail against the blurs of the
/// input (a[0..3]), Black & White and the vignette; input a[4], mask b[4], p[0] mix, p[1] invert
/// mask, settings in aux at pad2.
pub(super) fn cgrade_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let gr = Grade::new(j, cx.aux);
    // the blurs only with the detail, or the volumes
    let blur = |k: usize| if gr.detail_on { cx.tile(j.a[k]) } else { None };
    let volumes_on = gr.g[105] != 0.0 || gr.g[106] != 0.0;
    let vblur = |k: usize| if volumes_on { cx.tile(j.a[k]) } else { None };
    let ins = [cx.tile(j.a[4]), cx.tile(j.b[4]), blur(0), blur(1), blur(2), vblur(5), vblur(6)];
    let mix_ = clampf(j.p[0], 0.0, 1.0);
    let bw = gr.g[90] > 0.5;
    let bw_w = [gr.g[91], gr.g[92], gr.g[93]];
    per_lanes(out, ins, |x0, y, [st, mt, b0, b1, b2, v0, v1]| {
        let (src, mut c) = load_lanes(st, x0, |_| [0.0; 4]);
        if volumes_on {
            // a missing blur reads as what it is compared with
            let bs = load_lanes(v0, x0, |i| src[i]).1;
            let bl = load_lanes(v1, x0, |i| [bs[0][i], bs[1][i], bs[2][i], 1.0]).1;
            gr.volumes(&mut c, &bs, &bl);
        }
        for s in 0..3 {
            gr.section(s, &mut c);
        }
        if gr.detail_on {
            // a missing blur reads as the colour so far
            let cur = c;
            let b = [b0, b1, b2].map(|t| load_lanes(t, x0, |i| [cur[0][i], cur[1][i], cur[2][i], 1.0]).1);
            gr.detail(&mut c, &b);
        }
        for s in 3..10 {
            gr.section(s, &mut c);
        }
        if bw {
            each(&mut c, |c| [dot3(bw_w, c); 3]);
        }
        gr.vignette(j, &mut c, x0, y);
        if gr.g[108] != 0.0 {
            each(&mut c, |c| gr.rolloff(c));
        }
        blend_lanes(&src, &c, mix_, mt, j.p[1], x0)
    });
}

/// `k_cop`: one section of the Grade (p[2]; 10 the vignette alone), input a[4], mask b[4], p[0]
/// mix, p[1] invert mask, the Grade's settings in aux at pad2.
pub(super) fn cop_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let gr = Grade::new(j, cx.aux);
    let s = (j.p[2] + 0.5) as u32;
    let mix_ = clampf(j.p[0], 0.0, 1.0);
    per_lanes(out, [cx.tile(j.a[4]), cx.tile(j.b[4])], |x0, y, [st, mt]| {
        let (src, mut c) = load_lanes(st, x0, |_| [0.0; 4]);
        if s == 10 {
            gr.vignette(j, &mut c, x0, y);
        } else {
            gr.section(s, &mut c);
        }
        blend_lanes(&src, &c, mix_, mt, j.p[1], x0)
    });
}

/// `k_saturation`: luma + (rgb − luma) × p[2], luma weights p[3..6]; p[0] mix, p[1] invert mask,
/// input a[4], mask b[4].
pub(super) fn saturation_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (st, mt) = (cx.tile(j.a[4]), cx.tile(j.b[4]));
    let w = [j.p[3], j.p[4], j.p[5]];
    let mix_ = clampf(j.p[0], 0.0, 1.0);
    per_px(out, [st, mt], |x, [st, mt]| {
        let src = px_of(st, x, [0.0; 4]);
        let c = op_saturation(rgb(src), j.p[2], w);
        mix4(src, [c[0], c[1], c[2], src[3]], mix_ * mask_of(mt, x, j.p[1]))
    });
}

/// `k_hueshift`: the 3 × 3 matrix p[0..9] on rgb (divided by alpha with p[11]), on the channels
/// p[12..15]; p[9] mix, p[10] invert mask, input a[4], mask b[4]; alpha kept.
pub(super) fn hueshift_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (st, mt) = (cx.tile(j.a[4]), cx.tile(j.b[4]));
    let p = &j.p;
    let on = [p[12] > 0.5, p[13] > 0.5, p[14] > 0.5];
    let mix_ = clampf(p[9], 0.0, 1.0);
    per_px(out, [st, mt], |x, [st, mt]| {
        let src = px_of(st, x, [0.0; 4]);
        let unpremult = p[11] > 0.5 && src[3] > 0.0;
        let mut v = rgb(src);
        if unpremult {
            v = v.map(|c| c / src[3]);
        }
        let m = [p[0] * v[0] + p[1] * v[1] + p[2] * v[2], p[3] * v[0] + p[4] * v[1] + p[5] * v[2], p[6] * v[0] + p[7] * v[1] + p[8] * v[2]];
        let mut o: V3 = std::array::from_fn(|k| if on[k] { m[k] } else { v[k] });
        if unpremult {
            o = scale3(o, src[3]);
        }
        let k = mix_ * mask_of(mt, x, p[10]);
        [mix1(src[0], o[0], k), mix1(src[1], o[1], k), mix1(src[2], o[2], k), src[3]]
    });
}

/// `k_invert`: 1 − value on the channels p[3..7] (divided by alpha with p[2]); p[0] mix, p[1]
/// invert mask, input a[4], mask b[4].
pub(super) fn invert_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (st, mt) = (cx.tile(j.a[4]), cx.tile(j.b[4]));
    let p = &j.p;
    let on = [p[3] > 0.5, p[4] > 0.5, p[5] > 0.5, p[6] > 0.5];
    let mix_ = clampf(p[0], 0.0, 1.0);
    per_px(out, [st, mt], |x, [st, mt]| {
        let src = px_of(st, x, [0.0; 4]);
        let unpremult = p[2] > 0.5 && src[3] > 0.0;
        let mut xv = src;
        if unpremult {
            xv = [src[0] / src[3], src[1] / src[3], src[2] / src[3], src[3]];
        }
        let mut v: V4 = std::array::from_fn(|k| if on[k] { 1.0 - xv[k] } else { xv[k] });
        if unpremult {
            v = [v[0] * src[3], v[1] * src[3], v[2] * src[3], v[3]];
        }
        mix4(src, v, mix_ * mask_of(mt, x, p[1]))
    });
}

/// `cl_nan`: NaN, from the bits.
#[inline]
fn cl_nan(v: f32) -> bool {
    (v.to_bits() & 0x7fff_ffff) > 0x7f80_0000
}

/// `k_clamp` (ClampParams::words in aux at pad2: min, max, min clamp to, max clamp to (rgba
/// each), mix, flags); input a[4], mask b[4].
pub(super) fn clamp_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let w4 = |k: u32| -> V4 { std::array::from_fn(|c| axf(aux, o.wrapping_add(k + c as u32))) };
    let (mn, mx, mn_to, mx_to) = (w4(0), w4(4), w4(8), w4(12));
    let mix_ = clampf(axf(aux, o.wrapping_add(16)), 0.0, 1.0);
    let f = ax(aux, o.wrapping_add(17));
    let (min_on, max_on, min_to, max_to) = (f & 16 != 0, f & 32 != 0, f & 64 != 0, f & 128 != 0);
    let unp = f & 256 != 0;
    let (inv_unp, inv_mask, fringe) = (f & 512 != 0, if f & 1024 != 0 { 1.0 } else { 0.0 }, f & 2048 != 0);
    let (st, mt) = (cx.tile(j.a[4]), cx.tile(j.b[4]));
    // `cl_one`: one channel
    let one = |c: usize, v: f32| -> f32 {
        let nan = cl_nan(v);
        let lo = min_on && !nan && if max_on { v < mn[c] } else { v <= mn[c] };
        if lo {
            return if min_to { mn_to[c] } else { mn[c] };
        }
        if max_on && (nan || v > mx[c]) {
            return if max_to { mx_to[c] } else { mx[c] };
        }
        v
    };
    per_px(out, [st, mt], |x, [st, mt]| {
        let src = px_of(st, x, [0.0; 4]);
        let mut u = 1.0;
        let mut xv = src;
        if unp {
            u = clampf(if inv_unp { 1.0 - src[3] } else { src[3] }, 0.0, 1.0);
            if u > 0.0 {
                xv = [src[0] / u, src[1] / u, src[2] / u, src[3]];
            }
        }
        let mut res = src;
        for c in 0..4 {
            if f & (1 << c) == 0 || (unp && c == 3) {
                continue;
            }
            let v = one(c, xv[c]);
            res[c] = if unp { v * u } else { v };
        }
        let mut m = mask_of(mt, x, inv_mask);
        if fringe {
            m = 4.0 * m * (1.0 - m);
        }
        m *= mix_;
        if m <= 0.0 {
            src
        } else if m < 1.0 {
            std::array::from_fn(|c| src[c] * (1.0 - m) + res[c] * m)
        } else {
            res
        }
    });
}

/// `k_chromatic`: rgb taken from the shifted branches a[1..4] (alpha from the R one), Rec.709
/// saturation p[1], with p[0] (Enable); blended with the input a[0] by mix p[2] × the mask b[0]
/// (inverted by p[3]).
pub(super) fn chromatic_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let ins = [cx.tile(j.a[0]), cx.tile(j.a[1]), cx.tile(j.a[2]), cx.tile(j.a[3]), cx.tile(j.b[0])];
    let enable = j.p[0] > 0.5;
    let mix_ = clampf(j.p[2], 0.0, 1.0);
    per_px(out, ins, |x, [ot, b0, b1, b2, mt]| {
        let o = px_of(ot, x, [0.0; 4]);
        let mut s = o;
        if enable {
            let r = px_of(b0, x, [0.0; 4]);
            let g = px_of(b1, x, [0.0; 4]);
            let b = px_of(b2, x, [0.0; 4]);
            let c = op_saturation([r[0], g[1], b[2]], j.p[1], [0.2126, 0.7152, 0.0722]);
            s = [c[0], c[1], c[2], r[3]];
        }
        mix4(o, s, mix_ * mask_of(mt, x, j.p[3]))
    });
}
