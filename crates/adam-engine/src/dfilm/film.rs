//! GearFilm film stock model (`film.py`): characteristic density curve, neutral
//! reference render, colour (OkLab), dyes and casts; the film stock's 3D table
//! (65³, indexed on the neutral render) is computed here, on the CPU, then
//! applied by the GPU.

use super::color::{self, gamut_compress, oklab_to_work, work_to_oklab};
use serde::Deserialize;
use std::collections::HashMap;

pub const MID: f32 = 0.18;
pub const X_MIN: f64 = -5.5;
pub const X_MAX: f64 = 3.0;
pub const LUT_SIZE: usize = 65;
pub const LOG2: f32 = std::f32::consts::LOG10_2;

fn softplus32(u: f32, k: f32) -> f32 {
    let k = k.max(1e-4);
    // np.logaddexp(0, z) = max(z, 0) + log1p(exp(-|z|))
    let z = u / k;
    k * (z.max(0.0) + (-z.abs()).exp().ln_1p())
}

fn softplus64(u: f64, k: f64) -> f64 {
    let k = k.max(1e-4);
    let z = u / k;
    k * (z.max(0.0) + (-z.abs()).exp().ln_1p())
}

/// Positive characteristic curve D(x) (`FilmCurve`).
#[derive(Clone, Debug)]
pub struct FilmCurve {
    pub gamma: f64,
    pub dmax: f64,
    pub hl_soft: f64,
    pub sh_soft: f64,
    pub dmid: f64,
}

impl FilmCurve {
    pub fn new(gamma: f64, dmax: f64, hl_soft: f64, sh_soft: f64) -> Self {
        let mut c = FilmCurve { gamma, dmax, hl_soft, sh_soft, dmid: 0.0 };
        let target = (-(MID as f64).log10()).min(0.55 * dmax);
        let (mut lo, mut hi) = (target - 3.0, target + 3.0);
        for _ in 0..60 {
            c.dmid = 0.5 * (lo + hi);
            if c.density64(0.0) < target {
                lo = c.dmid;
            } else {
                hi = c.dmid;
            }
        }
        c
    }

    /// Density in double (numpy float64 arrays: bisection, tabulated neutral render).
    pub fn density64(&self, x: f64) -> f64 {
        let d = softplus64(self.dmid - self.gamma * x, self.hl_soft);
        self.dmax - softplus64(self.dmax - d, self.sh_soft)
    }

    /// Density in float32 (x float32: numpy keeps float32, the settings are Python
    /// scalars).
    pub fn density32(&self, x: f32) -> f32 {
        let d = softplus32(self.dmid as f32 - self.gamma as f32 * x, self.hl_soft as f32);
        self.dmax as f32 - softplus32(self.dmax as f32 - d, self.sh_soft as f32)
    }

    pub fn output64(&self, x: f64) -> f64 {
        10f64.powf(-self.density64(x))
    }
}

pub const NEUTRAL_PARAMS: [f64; 4] = [1.25, 4.0, 0.35, 0.3]; // gamma, dmax, hl_soft, sh_soft

pub fn neutral() -> &'static FilmCurve {
    static N: std::sync::OnceLock<FilmCurve> = std::sync::OnceLock::new();
    N.get_or_init(|| FilmCurve::new(NEUTRAL_PARAMS[0], NEUTRAL_PARAMS[1], NEUTRAL_PARAMS[2], NEUTRAL_PARAMS[3]))
}

/// Tabulated inverse of the neutral render (`_Inverse`, 8192 points): linear output → x.
pub struct Inverse {
    xs: Vec<f64>,
    ys: Vec<f64>,
}

impl Inverse {
    fn new(c: &FilmCurve, n: usize) -> Self {
        let xs: Vec<f64> = (0..n).map(|i| X_MIN + (X_MAX - X_MIN) * i as f64 / (n - 1) as f64).collect();
        let mut ys: Vec<f64> = xs.iter().map(|&x| c.output64(x)).collect();
        for i in 1..ys.len() {
            ys[i] = ys[i].max(ys[i - 1]);
        }
        Inverse { xs, ys }
    }

    /// `np.interp(v, ys, xs)` then float32.
    pub fn at(&self, v: f64) -> f32 {
        interp(v, &self.ys, &self.xs) as f32
    }
}

/// `np.interp` (increasing abscissae, bounds held).
pub fn interp(v: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if v <= xp[0] {
        return fp[0];
    }
    if v >= xp[n - 1] {
        return fp[n - 1];
    }
    // last i such that xp[i] <= v (like numpy: "right" binary search)
    let i = xp.partition_point(|&x| x <= v) - 1;
    let (x0, x1) = (xp[i], xp[i + 1]);
    if x1 == x0 {
        return fp[i];
    }
    let slope = (fp[i + 1] - fp[i]) / (x1 - x0);
    slope * (v - x0) + fp[i]
}

pub fn neutral_inv() -> &'static Inverse {
    static I: std::sync::OnceLock<Inverse> = std::sync::OnceLock::new();
    I.get_or_init(|| Inverse::new(neutral(), 8192))
}

pub const E_LOG_LO: f64 = -0.744_727_494_896_693_9 + X_MIN - 0.5; // log10(MID) + X_MIN − 0.5
pub const E_LOG_HI: f64 = -0.744_727_494_896_693_9 + X_MAX + 1.5;

/// 1D table of the neutral render v = NEUTRAL(E) (`_V_LUT`, 8192 points, log10 input).
pub fn v_lut() -> &'static Vec<f32> {
    static V: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let n = 8192;
        let lm = (MID as f64).log10();
        (0..n).map(|i| neutral().output64(E_LOG_LO + (E_LOG_HI - E_LOG_LO) * i as f64 / (n - 1) as f64 - lm) as f32).collect()
    })
}

// --------------------------------------------------------------------------- film stocks

#[derive(Clone, Debug, Deserialize, Default)]
#[serde(default)]
pub struct Stock {
    #[serde(skip)]
    pub id: String,
    pub name: String,
    pub category: String,
    pub maker: String,
    pub iso: Option<u32>,
    pub curve: HashMap<String, f64>,
    pub rgb: HashMap<String, Vec<f64>>,
    pub sensitivity: Option<Vec<Vec<f64>>>,
    #[serde(default = "one")]
    pub saturation: f64,
    #[serde(default = "hue_film_default")]
    pub hue_film: f64,
    pub per_channel: bool,
    pub dye: Option<Vec<Vec<f64>>>,
    pub tint_shadows: Vec<f64>,
    pub tint_highlights: Vec<f64>,
    pub hsl: serde_json::Value,
    pub grain: serde_json::Value,
    pub halation: serde_json::Value,
    pub softness: f64,
    pub bw: Option<serde_json::Value>,
    pub ir: Option<serde_json::Value>,
    pub is_reversal: bool,
    pub notes: String,
    /// The notes in English (`notes`: French).
    pub notes_en: String,
}

fn one() -> f64 {
    1.0
}
fn hue_film_default() -> f64 {
    0.3
}

impl Stock {
    /// Its notes in the interface language.
    pub fn notes_in(&self, french: bool) -> &str {
        if french || self.notes_en.is_empty() {
            &self.notes
        } else {
            &self.notes_en
        }
    }

    pub fn monochrome(&self) -> bool {
        self.bw.is_some()
    }

    /// The same film stock without its curve: GearFilm neutral curve, no own colours
    /// (per-channel densities, sensitivities, saturation, toning, dyes, HSL, infrared);
    /// grain, halo, blur and black and white kept.
    pub fn without_curve(&self) -> Stock {
        Stock {
            curve: HashMap::new(),
            rgb: HashMap::new(),
            sensitivity: None,
            saturation: 1.0,
            per_channel: false,
            dye: None,
            tint_shadows: vec![0.0; 3],
            tint_highlights: vec![0.0; 3],
            hsl: serde_json::Value::Null,
            ir: None,
            ..self.clone()
        }
    }

    pub fn reversal(&self) -> bool {
        self.category == "color_slide" || self.is_reversal
    }

    fn curve_param(&self, k: &str, i: usize) -> f64 {
        self.curve.get(k).copied().unwrap_or(NEUTRAL_PARAMS[i])
    }

    /// Base curve (film settings over the neutral one) developed with Push/Pull.
    pub fn base_curve(&self, push: f64) -> [f64; 4] {
        let c = [self.curve_param("gamma", 0), self.curve_param("dmax", 1), self.curve_param("hl_soft", 2), self.curve_param("sh_soft", 3)];
        pushed(c, push, self.reversal())
    }

    pub fn curves(&self, push: f64) -> Vec<FilmCurve> {
        let base = self.base_curve(push);
        let g = self.rgb.get("gamma").cloned().unwrap_or(vec![1.0; 3]);
        let dm = self.rgb.get("dmax").cloned().unwrap_or(vec![base[1]; 3]);
        let k = base[1] / self.curve.get("dmax").copied().unwrap_or(NEUTRAL_PARAMS[1]).max(1e-6);
        let n = if self.monochrome() { 1 } else { 3 };
        (0..n).map(|c| FilmCurve::new(base[0] * g[c], dm[c] * k, base[2], base[3])).collect()
    }
}

fn pushed(mut c: [f64; 4], push: f64, reversal: bool) -> [f64; 4] {
    if push == 0.0 {
        return c;
    }
    let p = push;
    c[0] *= 1.0 + (if reversal { 0.08 } else { 0.12 }) * p;
    c[3] = (c[3] * (1.0 - 0.15 * p)).max(0.08);
    c[2] = (c[2] * (1.0 - 0.08 * p)).max(0.08);
    if reversal && p > 0.0 {
        c[1] *= 1.0 - 0.07 * p;
    }
    c
}

pub fn push_exposure_shift(stock: &Stock, push: f64) -> f64 {
    if push == 0.0 {
        return 0.0;
    }
    (if stock.reversal() { 0.5 } else { -0.15 }) * push * LOG2 as f64
}

pub fn push_grain_factor(push: f64) -> f64 {
    1.0 + if push > 0.0 { 0.3 * push } else { 0.15 * push }
}

pub fn stocks() -> &'static HashMap<String, Stock> {
    static S: std::sync::OnceLock<HashMap<String, Stock>> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let raw: serde_json::Value = serde_json::from_str(include_str!("../../data/gearfilm/stocks.json")).unwrap_or_default();
        let mut out = HashMap::new();
        if let Some(obj) = raw.get("stocks").and_then(|s| s.as_object()) {
            for (id, v) in obj {
                if let Ok(mut s) = serde_json::from_value::<Stock>(v.clone()) {
                    s.id = id.clone();
                    out.insert(id.clone(), s);
                }
            }
        }
        out
    })
}

pub fn stock(id: &str) -> Option<&'static Stock> {
    stocks().get(id)
}

// --------------------------------------------------------------------------- colour (3D table)

/// `_color_density` for one pixel (per-channel log exposure, already offset).
fn color_density(x: [f32; 3], stock: &Stock, curves: &[FilmCurve], push: f64) -> [f32; 3] {
    let sp = color::spaces();
    let mut d = [0f32; 3];
    for c in 0..3 {
        d[c] = curves[c].density32(x[c]);
    }
    let mut dd = if stock.per_channel {
        let dn = d[0] * sp.luma[0] + d[1] * sp.luma[1] + d[2] * sp.luma[2];
        let s = stock.saturation as f32;
        d.map(|v| dn + if stock.saturation != 1.0 { (v - dn) * s } else { v - dn })
    } else {
        let out_pc = d.map(|v| 10f32.powf(-v));
        let r = x.map(|v| neutral().output64(v as f64) as f32);
        let lab = work_to_oklab(out_pc);
        let lab_ref = work_to_oklab(r);
        let c = lab[1].hypot(lab[2]);
        let c_ref = lab_ref[1].hypot(lab_ref[2]);
        let h = lab[2].atan2(lab[1]);
        let h_ref = lab_ref[2].atan2(lab_ref[1]);
        let pi = std::f32::consts::PI;
        let dh = (h - h_ref + pi).rem_euclid(2.0 * pi) - pi;
        let trust = (c_ref / 0.02).clamp(0.0, 1.0);
        let hf = stock.hue_film as f32;
        let h2 = h - (1.0 - hf) * dh * trust;
        let base_gamma = stock.base_curve(push)[0];
        let k = ((NEUTRAL_PARAMS[0] / base_gamma).powf(1.0 - stock.hue_film) * stock.saturation) as f32;
        let c2 = c * k;
        let out = gamut_compress(oklab_to_work([lab[0], c2 * h2.cos(), c2 * h2.sin()]));
        out.map(|v| -(v.max(1e-7)).log10())
    };
    if let Some(dye) = &stock.dye {
        let dn = dd[0] * sp.luma[0] + dd[1] * sp.luma[1] + dd[2] * sp.luma[2];
        let dev = dd.map(|v| v - dn);
        let m: [[f32; 3]; 3] = [0, 1, 2].map(|i| [0, 1, 2].map(|j| dye[i][j] as f32));
        let a = color::apply_f32(&m, dev);
        dd = a.map(|v| dn + v);
    }
    dd
}

fn vec3(v: Option<&Vec<f64>>) -> [f32; 3] {
    match v {
        Some(v) if v.len() >= 3 => [v[0] as f32, v[1] as f32, v[2] as f32],
        _ => [0.0; 3],
    }
}

/// `film_color` for one pixel of linear exposure E (without infrared or B&W mixer:
/// those cases go through `film_color_full`).
pub fn film_color(e: [f32; 3], stock: &Stock, curves: &[FilmCurve], bw_filter: [f32; 3], push: f64) -> [f32; 3] {
    let sp = color::spaces();
    let e1 = if stock.monochrome() {
        let w = stock.bw.as_ref().and_then(|b| b.get("weights")).and_then(|w| w.as_array()).map(|a| [0, 1, 2].map(|i| a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32)).unwrap_or([0.30, 0.45, 0.25]);
        let w = [w[0] * bw_filter[0], w[1] * bw_filter[1], w[2] * bw_filter[2]];
        let s = (w[0] + w[1] + w[2]).max(1e-6);
        let v = e[0] * (w[0] / s) + e[1] * (w[1] / s) + e[2] * (w[2] / s);
        [v; 3]
    } else {
        e
    };
    let shift = vec3(stock.rgb.get("x_shift")).map(|v| v * LOG2);
    let ps = push_exposure_shift(stock, push) as f32;
    let mut xl = e1.map(|v| (v.max(1e-7) / MID).log10() + ps);
    if !stock.monochrome() {
        if let Some(sens) = &stock.sensitivity {
            let mut s = [[0f32; 3]; 3];
            for i in 0..3 {
                let row: f64 = sens[i].iter().sum();
                for j in 0..3 {
                    s[i][j] = (sens[i][j] / row) as f32;
                }
            }
            xl = color::apply_f32(&s, xl);
        }
    }
    let mut d = if stock.monochrome() {
        [curves[0].density32(xl[0]); 3]
    } else {
        color_density([xl[0] + shift[0], xl[1] + shift[1], xl[2] + shift[2]], stock, curves, push)
    };
    let off = vec3(stock.rgb.get("offset"));
    let ts = vec3(Some(&stock.tint_shadows));
    let th = vec3(Some(&stock.tint_highlights));
    if off.iter().chain(ts.iter()).chain(th.iter()).any(|v| *v != 0.0) {
        let dmax = stock.curve.get("dmax").copied().unwrap_or(NEUTRAL_PARAMS[1]) as f32;
        let dm = (d[0] + d[1] + d[2]) / 3.0;
        let t = (dm / dmax).clamp(0.0, 1.0);
        let hw = (1.0 - t) * (dm * 4.0).min(1.0);
        for c in 0..3 {
            d[c] = d[c] + off[c] + ts[c] * t + th[c] * hw;
        }
    }
    let _ = sp;
    d.map(|v| 10f32.powf(-(v.max(-0.05))))
}

/// Start of `film_color`: infrared channel (B&W IR, Aerochrome), B&W mixers of the
/// film stock and of the user (B&W film stock only).
pub fn film_pre(e: [f32; 3], stock: &Stock, bw_mix: &[(String, f32)], norm: f32) -> [f32; 3] {
    use super::adjust;
    let mut e = e;
    if let Some(ir) = stock.ir.as_ref() {
        let f = |k: &str, d: f64| ir.get(k).and_then(|v| v.as_f64()).unwrap_or(d) as f32;
        let v = adjust::infrared_estimate(e, f("r", 0.75), f("g", 0.25), f("foliage", 3.0), norm);
        e = if stock.monochrome() { [v, e[1], e[2]] } else { [v, e[0], e[1]] };
    }
    if stock.monochrome() {
        if let Some(m) = stock.bw.as_ref().and_then(|b| b.get("mixer")) {
            e = adjust::bw_mixer(e, &adjust::mixer_of(m), norm);
        }
        if !bw_mix.is_empty() {
            e = adjust::bw_mixer(e, bw_mix, norm);
        }
    }
    e
}

/// "ENDS" shaping of the tables (`fastlut`, arcsine: nodes packed at the ends).
pub fn ends_node(i: usize, n: usize, hi: f64) -> f64 {
    let u = i as f64 / (n - 1) as f64;
    (1.0 - (std::f64::consts::PI * u).cos()) / 2.0 * hi
}

/// 3D table of the film stock (`render_film`, 65³ × 3, indexed [r][g][b]): grid on the
/// neutral render v, brought back to exposure by the neutral inverse, then `film_color`.
pub fn film_lut(stock: &Stock, bw_filter: [f32; 3], bw_mix: &[(String, f32)], norm: f32, push: f64) -> Vec<f32> {
    use rayon::prelude::*;
    let n = LUT_SIZE;
    let curves = stock.curves(push);
    let inv = neutral_inv();
    // float32 grid (fastlut.grid_3d), then _NEUTRAL_INV (interp in double → float32)
    let nodes: Vec<f32> = (0..n).map(|i| ends_node(i, n, 1.0) as f32).collect();
    let ex: Vec<f32> = nodes.iter().map(|&v| (MID as f64 * 10f64.powf(inv.at(v as f64) as f64)) as f32).collect();
    let mut lut = vec![0f32; n * n * n * 3];
    lut.par_chunks_mut(n * 3).enumerate().for_each(|(rg, row)| {
        let (r, g) = (rg / n, rg % n);
        for b in 0..n {
            let e = film_pre([ex[r], ex[g], ex[b]], stock, bw_mix, norm);
            let o = film_color(e, stock, &curves, bw_filter, push);
            row[b * 3..b * 3 + 3].copy_from_slice(&o);
        }
    });
    lut
}
