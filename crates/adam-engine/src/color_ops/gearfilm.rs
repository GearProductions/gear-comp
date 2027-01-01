//! "GearFilm" colour operations (ported from `adjust.py` / `printing.py`): those of the Digital
//! Film knobs (compression, black / white points, colour head, contrast, saturation, HSL,
//! gamma curve, toning). They work on the developed image (GearFilm working space,
//! perceptual OkLab), unlike those of Grade (scene linear). A single
//! implementation, reusable by any node. Non-regression: color_ops_check (bit for bit).

use crate::dfilm::adjust::{hue_center, hue_weight, lch};
use crate::dfilm::color::{self, gamut_compress, oklab_to_work, work_to_oklab};
use std::collections::BTreeMap;
use std::f32::consts::PI;
use crate::dfilm::post::hex_to_work;

pub fn luma() -> [f32; 3] {
    color::spaces().luma
}

pub fn lum(x: [f32; 3]) -> f32 {
    let l = luma();
    (x[0] * l[0] + x[1] * l[1] + x[2] * l[2]).max(1e-7)
}

pub fn clip(v: f32, a: f32, b: f32) -> f32 {
    v.max(a).min(b)
}

pub fn film_compression(x: [f32; 3], [impact, white_point, tonal_range, color_density]: [f32; 4]) -> [f32; 3] {
    let k = impact / 100.0;
    if k <= 0.0 && (white_point - 100.0).abs() < 1e-6 {
        return x;
    }
    let y = lum(x);
    let yn = y / (white_point / 100.0);
    let s = yn.log2();
    let sk = -(0.4 + 3.6 * tonal_range / 100.0);
    let dd = -sk;
    let d = (s - sk).max(0.0);
    let dc = dd * d / (d + dd);
    let d2 = d + k * (dc - d);
    let s2 = if s > sk { sk + d2 } else { s };
    let y2 = 2f32.powf(s2);
    let out = x.map(|v| v * (y2 / y));
    let w = if d > 1e-6 { clip(1.0 - d2 / d.max(1e-6), 0.0, 1.0) } else { 0.0 };
    let desat = (1.0 - color_density / 100.0) * clip(w * 3.0, 0.0, 1.0);
    out.map(|o| y2 + (o - y2) * (1.0 - desat))
}

pub fn expand(x: [f32; 3], blacks: f32, whites: f32, mode: &str) -> [f32; 3] {
    let (b, w) = (blacks / 100.0 * 0.5, whites / 100.0);
    if b.abs() < 1e-6 && (w - 1.0).abs() < 1e-6 {
        return x;
    }
    let remap = |v: f32| {
        let p = v.max(0.0).powf(1.0 / 2.2);
        let p = (p - b) / (w - b).max(1e-3);
        p.max(0.0).powf(2.2)
    };
    if mode == "luma" {
        let y = lum(x);
        let k = remap(y) / y;
        return x.map(|v| v * k);
    }
    x.map(remap)
}

pub fn head_offsets(head: [f32; 3], preserve: bool) -> [f32; 3] {
    const Y: [f32; 3] = [0.0, 0.12, 1.0];
    const M: [f32; 3] = [0.05, 1.0, 0.10];
    const C: [f32; 3] = [1.0, 0.10, 0.0];
    let mut off = [0, 1, 2].map(|i| -(head[0] * Y[i] + head[1] * M[i] + head[2] * C[i]) * 0.006);
    if preserve {
        let l = luma();
        let m = off[0] * l[0] + off[1] * l[1] + off[2] * l[2];
        off = off.map(|v| v - m);
    }
    off
}

pub fn toning_offsets(x: [f32; 3], [shadows, midtones, highlights]: [f32; 3]) -> [f32; 3] {
    if shadows == 0.0 && midtones == 0.0 && highlights == 0.0 {
        return [0.0; 3];
    }
    let l = lum(x).powf(1.0 / 2.2);
    let sh = clip(1.0 - l / 0.45, 0.0, 1.0).powf(1.5);
    let hl = clip((l - 0.55) / 0.45, 0.0, 1.0).powf(1.5);
    let mid = clip(1.0 - sh - hl, 0.0, 1.0);
    let t = (sh * shadows + mid * midtones + hl * highlights) / 100.0;
    [0.05, 0.008, -0.07].map(|w| t * w)
}

pub fn hue_preserve(out: [f32; 3], refx: [f32; 3], keep: f32, chroma_k: f32) -> [f32; 3] {
    let lab = work_to_oklab(out);
    let lr = work_to_oklab(refx.map(|v| v.max(0.0)));
    let h = lab[2].atan2(lab[1]);
    let hr = lr[2].atan2(lr[1]);
    let cr = lr[1].hypot(lr[2]);
    let dh = (h - hr + PI).rem_euclid(2.0 * PI) - PI;
    let h2 = h - keep * dh * clip(cr / 0.02, 0.0, 1.0);
    let c = lab[1].hypot(lab[2]) * chroma_k;
    gamut_compress(oklab_to_work([lab[0], c * h2.cos(), c * h2.sin()]))
}

pub fn chroma(x: [f32; 3], density: f32, saturation: f32) -> [f32; 3] {
    if density == 0.0 && saturation >= 100.0 {
        return x;
    }
    let mut lab = work_to_oklab(x.map(|v| v.max(0.0)));
    let c = lab[1].hypot(lab[2]);
    let z = (c - 0.09) / 0.06;
    let wgt = (-0.5 * z * z).exp();
    let k = (1.0 + density / 100.0 * 0.5 * wgt) * (saturation / 100.0);
    lab[1] *= k;
    lab[2] *= k;
    gamut_compress(oklab_to_work(lab))
}

pub fn hsl(x: [f32; 3], settings: &BTreeMap<String, [f32; 3]>) -> [f32; 3] {
    let lab = work_to_oklab(x);
    let (c, h) = lch(lab);
    let (mut dh, mut ds, mut dl) = (0f32, 0f32, 0f32);
    for (name, adj) in settings {
        let wgt = if name == "master" {
            1.0
        } else if let Some(cen) = hue_center(name) {
            hue_weight(h, cen, 50.0)
        } else {
            continue;
        };
        dh += wgt * adj[0];
        ds += wgt * adj[1] / 100.0;
        let chroma_w = if name != "master" { clip(c / 0.08, 0.0, 1.0) } else { 1.0 };
        dl += wgt * chroma_w * adj[2] / 100.0;
    }
    let h2 = (h + dh).to_radians();
    let c2 = c * (1.0 + ds).max(0.0);
    let l2 = lab[0] * 2f32.powf(dl * 0.5);
    oklab_to_work([l2, c2 * h2.cos(), c2 * h2.sin()])
}

pub fn saturation(x: [f32; 3], sat: f32, vib: f32) -> [f32; 3] {
    if sat == 0.0 && vib == 0.0 {
        return x;
    }
    let mut lab = work_to_oklab(x);
    let (c, h) = lch(lab);
    let mut k = 1.0 + sat / 100.0;
    if vib != 0.0 {
        let protect = 1.0 - 0.6 * hue_weight(h, 55.0, 35.0);
        k *= 1.0 + vib / 100.0 * protect * clip(1.0 - c / 0.2, 0.0, 1.0);
    }
    lab[1] *= k;
    lab[2] *= k;
    oklab_to_work(lab)
}

pub fn contrast(x: [f32; 3], [glob, highlights, midtones, shadows]: [f32; 4]) -> [f32; 3] {
    let mut lab = work_to_oklab(x);
    let l0 = lab[0];
    let mut l = l0;
    if glob != 0.0 {
        let k = glob / 100.0;
        let (p, m) = (0.5, 0.57);
        let t = clip(l, 0.0, 1.0);
        l = if t < m { m * (t / m).powf(1.0 + k * p) } else { 1.0 - (1.0 - m) * ((1.0 - t) / (1.0 - m)).powf(1.0 + k * p) };
    }
    for (amount, center, width) in [(shadows, 0.25, 0.22), (midtones, 0.57, 0.2), (highlights, 0.85, 0.15)] {
        if amount != 0.0 {
            let z = (l - center) / width;
            let band = (-0.5 * z * z).exp();
            l += amount / 100.0 * 0.6 * band * (l - center);
        }
    }
    l = clip(l, 0.0, 1.2);
    let ratio = if l0 > 1e-4 { l / l0.max(1e-4) } else { 1.0 };
    let r = clip(ratio, 0.5, 1.5).powf(0.3);
    lab[0] = l;
    lab[1] *= r;
    lab[2] *= r;
    oklab_to_work(lab)
}

pub fn tone_gamma(x: [f32; 3], [master, r, g, b]: [f32; 4]) -> [f32; 3] {
    let gam = [master * r, master * g, master * b];
    if gam.iter().all(|v| (v - 1.0).abs() <= 1e-8 + 1e-5) {
        return x;
    }
    [0, 1, 2].map(|c| x[c].max(0.0).powf(1.0 / 2.2).powf(1.0 / gam[c]).powf(2.2))
}

pub fn style_colors(style: &str) -> Option<[&'static str; 3]> {
    Some(match style {
        "niepce" => ["#222628", "#757b7e", "#d3d0c9"],
        "daguerre" => ["#252523", "#524c45", "#827666"],
        "salted" => ["#4a4039", "#968674", "#ddd1bb"],
        "ambrotype" => ["#15100c", "#504738", "#8b7c61"],
        "tintype" => ["#13110d", "#4f4a3b", "#8c836e"],
        "albumen" => ["#372019", "#846d5d", "#d0bea9"],
        "cyanotype" => ["#2a6186", "#5f8fa7", "#bccac5"],
        "platinum" => ["#4e4a46", "#8b8177", "#c9baa8"],
        "gum" => ["#494132", "#80745c", "#b7aa90"],
        "sepia" => ["#2a1a10", "#9a7350", "#f4e6cf"],
        "sepia_light" => ["#33241a", "#a8896a", "#f6ecdc"],
        "sepia_terra" => ["#2e140c", "#a05a3a", "#f3dcc8"],
        "selenium" => ["#1e1520", "#7d7078", "#f1ece9"],
        "gold" => ["#101824", "#6e7a88", "#efefe8"],
        "warm_gold" => ["#241a0c", "#9a8455", "#f6efd8"],
        "iron" => ["#0d1a2e", "#5a7088", "#eef0f0"],
        "copper" => ["#2a0f08", "#a5583a", "#f5e2d4"],
        "cool" => ["#141a22", "#6f7780", "#eef1f4"],
        "warm" => ["#221a14", "#857768", "#f4efe8"],
        _ => return None,
    })
}

pub fn tone_single(x: [f32; 3], style: &str, intensity: f32) -> [f32; 3] {
    let Some(cs) = style_colors(style) else { return x };
    if intensity == 0.0 {
        return x;
    }
    let cols = cs.map(|c| work_to_oklab(hex_to_work(c)));
    let lab = work_to_oklab(x);
    let l = lab[0];
    let (l0, l2) = (cols[0][0], cols[2][0]);
    let t = clip(l, 0.0, 1.0);
    let t_lo = clip(t / 0.57, 0.0, 1.0);
    let t_hi = clip((t - 0.57) / 0.43, 0.0, 1.0);
    let (a, b) = if t < 0.57 {
        (cols[0][1] + (cols[1][1] - cols[0][1]) * t_lo, cols[0][2] + (cols[1][2] - cols[0][2]) * t_lo)
    } else {
        (cols[1][1] + (cols[2][1] - cols[1][1]) * t_hi, cols[1][2] + (cols[2][2] - cols[1][2]) * t_hi)
    };
    let lm = l0 + (l2 - l0) * clip(l, 0.0, 1.0);
    let k = intensity / 100.0;
    let toned = [l + (lm - l) * 0.6, a, b];
    oklab_to_work([0, 1, 2].map(|i| lab[i] + (toned[i] - lab[i]) * k))
}

pub fn tone_split(x: [f32; 3], [hl_hue, hl_sat, sh_hue, sh_sat, balance, intensity]: [f32; 6]) -> [f32; 3] {
    let k = intensity / 100.0;
    if k == 0.0 || (hl_sat == 0.0 && sh_sat == 0.0) {
        return x;
    }
    let mut lab = work_to_oklab(x);
    let l = lab[0];
    let pivot = 0.57 + balance / 100.0 * 0.25;
    let w_hl = clip((l - pivot) / (1.0 - pivot) * 1.5 + 0.3, 0.0, 1.0) * clip((1.02 - l) * 8.0, 0.0, 1.0);
    let w_sh = clip((pivot - l) / pivot * 1.5 + 0.3, 0.0, 1.0) * clip(l * 12.0, 0.0, 1.0);
    for (wgt, hue, sat) in [(w_hl, hl_hue, hl_sat), (w_sh, sh_hue, sh_sat)] {
        let c = sat / 100.0 * 0.1 * k;
        lab[1] += wgt * c * hue.to_radians().cos();
        lab[2] += wgt * c * hue.to_radians().sin();
    }
    oklab_to_work(lab)
}
