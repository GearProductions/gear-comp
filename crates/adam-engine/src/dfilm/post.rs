//! GearFilm point-wise end-of-chain settings (`printing.py`, `adjust.py`), in
//! `pipeline._post_color` order: compression, black / white points, print, colour
//! head, contrast, saturation, HSL (including the film stock's own), gamma curve,
//! toning, fade. Precomputed like GearFilm into a 65³ 3D table (square-root
//! shaping over [0, 1.25]), then applied by the GPU.

use super::color;
use super::film::{FilmCurve, Stock, LOG2, LUT_SIZE};
use super::DigitalFilmParams;
pub(crate) use crate::color_ops::gearfilm::*;
use std::collections::BTreeMap;

pub const POST_HI: f32 = 1.25;

/// Active steps and their settings (`_post_settings`); empty: no table.
#[derive(Clone, Debug, Default)]
pub struct Post {
    compression: Option<[f32; 4]>,
    expand: Option<(f32, f32, String)>,
    print: Option<PrintArgs>,
    head: Option<([f32; 3], bool, [f32; 3])>,
    contrast: Option<[f32; 4]>,
    color: Option<[f32; 2]>,
    hsl: Option<BTreeMap<String, [f32; 3]>>,
    tone: Option<[f32; 4]>,
    toning: Option<Toning>,
    fade: Option<f32>,
}

#[derive(Clone, Debug)]
struct PrintArgs {
    media: String,
    exposure: f32,
    contrast: f32,
    density: f32,
    saturation: f32,
    head: [f32; 3],
    preserve: bool,
    tone: [f32; 3],
    silver: f32,
}

#[derive(Clone, Debug)]
enum Toning {
    Split([f32; 6]),
    Single(String, f32),
}

impl Post {
    pub fn is_empty(&self) -> bool {
        self.compression.is_none()
            && self.expand.is_none()
            && self.print.is_none()
            && self.head.is_none()
            && self.contrast.is_none()
            && self.color.is_none()
            && self.hsl.is_none()
            && self.tone.is_none()
            && self.toning.is_none()
            && self.fade.is_none()
    }

    /// Cache key of the table.
    pub fn key(&self) -> String {
        format!("{self:?}")
    }

    pub fn new(p: &DigitalFilmParams, stock: Option<&Stock>) -> Post {
        let mut post = Post::default();
        let cp = &p.compression;
        if cp.enabled {
            post.compression = Some([cp.impact, cp.white_point, cp.range, cp.color_density]);
        }
        let ex = &p.expand;
        if ex.enabled && (ex.blacks != 0.0 || (ex.whites - 100.0).abs() > 1e-6) {
            post.expand = Some((ex.blacks, ex.whites, ex.mode.clone()));
        }
        let (pr, ch) = (&p.print, &p.color_head);
        let head = if ch.enabled { [ch.yellow, ch.magenta, ch.cyan] } else { [0.0; 3] };
        let tone = if ch.enabled { [ch.tone_shadows, ch.tone_midtones, ch.tone_highlights] } else { [0.0; 3] };
        if pr.enabled {
            post.print = Some(PrintArgs {
                media: pr.media.clone(),
                exposure: pr.exposure,
                contrast: pr.contrast,
                density: pr.density,
                saturation: pr.saturation,
                head,
                preserve: ch.preserve,
                tone,
                silver: pr.silver,
            });
        } else if ch.enabled && (head.iter().any(|v| *v != 0.0) || tone.iter().any(|v| *v != 0.0)) {
            post.head = Some((head, ch.preserve, tone));
        }
        let c = &p.contrast;
        if c.enabled && [c.global, c.highlights, c.midtones, c.shadows].iter().any(|v| *v != 0.0) {
            post.contrast = Some([c.global, c.highlights, c.midtones, c.shadows]);
        }
        if p.color.enabled && (p.color.saturation != 0.0 || p.color.vibrance != 0.0) {
            post.color = Some([p.color.saturation, p.color.vibrance]);
        }
        // HSL: the film stock's, plus the user's
        let mut hs: BTreeMap<String, [f32; 3]> = BTreeMap::new();
        if let Some(obj) = stock.and_then(|s| s.hsl.as_object()) {
            for (k, v) in obj {
                let f = |n: &str| v.get(n).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
                hs.insert(k.clone(), [f("h"), f("s"), f("l")]);
            }
        }
        if p.hsl.enabled {
            for (k, v) in &p.hsl.colors {
                let e = hs.entry(k.clone()).or_insert([0.0; 3]);
                e[0] += v.h;
                e[1] += v.s;
                e[2] += v.l;
            }
        }
        if hs.values().any(|v| v.iter().any(|x| *x != 0.0)) {
            post.hsl = Some(hs);
        }
        let tc = &p.tone_curve;
        if tc.enabled && [tc.master, tc.red, tc.green, tc.blue].iter().any(|v| (v - 1.0).abs() > 1e-6) {
            post.tone = Some([tc.master, tc.red, tc.green, tc.blue]);
        }
        if tc.enabled && tc.fade != 0.0 {
            post.fade = Some(tc.fade);
        }
        let t = &p.toning;
        if t.enabled {
            post.toning = Some(if t.mode == "split" {
                Toning::Split([t.hl_hue, t.hl_sat, t.sh_hue, t.sh_sat, t.balance, t.intensity])
            } else {
                Toning::Single(t.style.clone(), t.intensity)
            });
        }
        post
    }

    /// `_post_color` for one pixel.
    pub fn apply(&self, mut x: [f32; 3]) -> [f32; 3] {
        if let Some(c) = self.compression {
            x = film_compression(x, c);
        }
        if let Some((b, w, mode)) = &self.expand {
            x = expand(x, *b, *w, mode);
        }
        if let Some(pa) = &self.print {
            x = print_stage(x, pa);
        }
        if let Some((head, preserve, tone)) = &self.head {
            let off = head_offsets(*head, *preserve);
            let t = toning_offsets(x, *tone);
            x = [0, 1, 2].map(|c| x[c] * 10f32.powf(off[c] + t[c]));
        }
        if let Some(c) = self.contrast {
            x = contrast(x, c);
        }
        if let Some([s, v]) = self.color {
            x = saturation(x, s, v);
        }
        if let Some(hs) = &self.hsl {
            x = hsl(x, hs);
        }
        if let Some(t) = self.tone {
            x = tone_gamma(x, t);
        }
        match &self.toning {
            Some(Toning::Split(a)) => x = tone_split(x, *a),
            Some(Toning::Single(style, k)) => x = tone_single(x, style, *k),
            None => {}
        }
        if let Some(f) = self.fade {
            let b = (f / 100.0 * 0.16).powf(2.2);
            x = x.map(|v| b + v * (1.0 - b));
        }
        x
    }

    /// 3D table (65³ × 3, [r][g][b]): square-root grid over [0, POST_HI], clipped at 0.
    pub fn lut(&self) -> Vec<f32> {
        use rayon::prelude::*;
        let n = LUT_SIZE;
        let nodes: Vec<f32> = (0..n)
            .map(|i| {
                let u = i as f64 / (n - 1) as f64;
                (u * u * POST_HI as f64) as f32
            })
            .collect();
        let mut lut = vec![0f32; n * n * n * 3];
        lut.par_chunks_mut(n * 3).enumerate().for_each(|(rg, row)| {
            let (r, g) = (rg / n, rg % n);
            for b in 0..n {
                let o = self.apply([nodes[r], nodes[g], nodes[b]]);
                row[b * 3..b * 3 + 3].copy_from_slice(&o.map(|v| v.max(0.0)));
            }
        });
        lut
    }
}

// ---------------------------------------------------------------- printing.py

struct Media {
    gamma: f32,
    dmax: f32,
    hl_soft: f32,
    sh_soft: f32,
    white: [f32; 3],
    black: [f32; 3],
    sat: f32,
    hue_keep: f32,
    mono: bool,
    log: bool,
}

fn media(name: &str) -> Option<Media> {
    let m = |gamma, dmax, hl_soft, sh_soft, white, black, sat, hue_keep| Media { gamma, dmax, hl_soft, sh_soft, white, black, sat, hue_keep, mono: false, log: false };
    let bw = |gamma, dmax, hl_soft, sh_soft, white, black| Media { gamma, dmax, hl_soft, sh_soft, white, black, sat: 1.0, hue_keep: 0.5, mono: true, log: false };
    Some(match name {
        "paper_color" => m(1.12, 2.3, 0.22, 0.28, [0.0, 0.004, 0.018], [0.0, 0.0, -0.01], 1.05, 0.6),
        "cine_kodak" => m(1.32, 3.0, 0.3, 0.35, [0.0, 0.0, 0.01], [0.025, 0.0, -0.02], 1.12, 0.5),
        "cine_kodak_premier" => m(1.38, 3.6, 0.3, 0.26, [0.0, 0.0, 0.01], [0.02, 0.0, -0.025], 1.2, 0.5),
        "cine_fuji" => m(1.25, 2.9, 0.3, 0.33, [0.0, 0.0, 0.005], [0.015, -0.01, 0.0], 1.04, 0.6),
        "cine_fuji_3514" => m(1.32, 3.0, 0.3, 0.31, [0.0, 0.0, 0.005], [0.015, -0.008, 0.0], 1.12, 0.6),
        "paper_bw_neutral" => bw(1.18, 2.2, 0.22, 0.26, [0.002, 0.0, -0.004], [0.0, 0.0, 0.01]),
        "paper_bw_warm" => bw(1.12, 2.0, 0.25, 0.3, [0.0, 0.006, 0.025], [-0.01, 0.03, 0.09]),
        "cine_bw" => bw(1.35, 3.0, 0.28, 0.32, [0.0, 0.0, 0.0], [0.012, 0.0, -0.012]),
        "cineon_log" => Media { log: true, ..m(1.0, 1.0, 0.0, 0.0, [0.0; 3], [0.0; 3], 1.0, 0.5) },
        _ => return None,
    })
}

fn cineon_log(x: [f32; 3]) -> [f32; 3] {
    x.map(|v| {
        let lx = (v.max(1e-6) / 0.18).log10();
        let cv = clip(470.0 + lx * 0.6 / 0.002, 0.0, 1023.0);
        (cv / 1023.0).powf(2.2)
    })
}

fn print_stage(x: [f32; 3], a: &PrintArgs) -> [f32; 3] {
    let off = head_offsets(a.head, a.preserve);
    let tof = toning_offsets(x, a.tone);
    let xp: [f32; 3] = [0, 1, 2].map(|c| (x[c].max(1e-7) / 0.18).log10() + a.exposure * LOG2 + off[c] + tof[c]);
    let out = match media(&a.media) {
        None => xp.map(|v| 0.18 * 10f32.powf(v)),
        Some(m) if m.log => return chroma(cineon_log(xp.map(|v| 0.18 * 10f32.powf(v))), a.density, a.saturation),
        Some(m) => {
            let g = m.gamma * (1.0 + a.contrast / 100.0 * 0.8);
            let curve = FilmCurve::new(g as f64, m.dmax as f64, m.hl_soft as f64, m.sh_soft as f64);
            let mut d = if m.mono {
                let l = luma();
                [curve.density32(xp[0] * l[0] + xp[1] * l[1] + xp[2] * l[2]); 3]
            } else {
                xp.map(|v| curve.density32(v))
            };
            let t = clip((d[0] + d[1] + d[2]) / 3.0 / m.dmax, 0.0, 1.0);
            for c in 0..3 {
                d[c] += m.black[c] * t + m.white[c] * (1.0 - t);
            }
            let mut desat = 1.0;
            let k = a.silver / 100.0;
            if k > 0.0 {
                let dn = (d[0] + d[1] + d[2]) / 3.0;
                let extra = k * 0.22 * dn * dn;
                d = d.map(|v| v + extra);
                desat = 1.0 - 0.55 * k;
            }
            let out = d.map(|v| 10f32.powf(-v));
            if m.mono {
                out
            } else {
                hue_preserve(out, x, m.hue_keep, m.sat / g.max(1e-3).powf(0.5) * desat)
            }
        }
    };
    chroma(out, a.density, a.saturation).map(|v| v.max(0.0))
}

// ---------------------------------------------------------------- adjust.py

/// List of tonings (interface).
pub const TONING_STYLES: [&str; 19] = [
    "niepce", "daguerre", "salted", "ambrotype", "tintype", "albumen", "cyanotype", "platinum", "gum", "sepia", "sepia_light", "sepia_terra", "selenium",
    "gold", "warm_gold", "iron", "copper", "cool", "warm",
];

pub(crate) fn hex_to_work(hx: &str) -> [f32; 3] {
    let hx = hx.trim_start_matches('#');
    let rgb: [f64; 3] = [0, 2, 4].map(|i| u8::from_str_radix(&hx[i..i + 2], 16).unwrap_or(0) as f64 / 255.0);
    let lin = rgb.map(|v| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) });
    let srgb = color::rgb_to_xyz([(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)], (0.3127, 0.3290));
    let to_xyz = color::mul(&color::adaptation([0.95047, 1.0, 1.08883], [0.9642, 1.0, 0.8249]), &srgb);
    let m = color::mul(&color::inv(&color::spaces().work_to_xyz50), &to_xyz);
    color::apply(&m, lin).map(|v| v as f32)
}

