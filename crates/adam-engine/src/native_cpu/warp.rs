//! `k_warp`: the Transform's resampling (warp.rs).
use super::px::*;
use super::Cx;
use crate::Job;
use adam_core::TILE;

pub(super) fn wp_sinc(x: f32) -> f32 {
    if x.abs() < 1e-6 {
        return 1.0;
    }
    let a = std::f32::consts::PI * x;
    a.sin() / a
}

/// `wp_kernel`: the resampling filter `f` at distance x0 (cubics by B and C, sinc windows).
pub(super) fn wp_kernel(f: u32, x0: f32) -> f32 {
    let x = x0.abs();
    if f >= 8 {
        return match f {
            8 if x < 2.0 => wp_sinc(x) * wp_sinc(x * 0.5),
            9 if x < 3.0 => wp_sinc(x) * wp_sinc(x / 3.0),
            8 | 9 => 0.0,
            _ if x < 2.0 => wp_sinc(x),
            _ => 0.0,
        };
    }
    let (b, c) = match f {
        2 => (0.0, 0.5),
        3 => (0.0, 0.75),
        4 => (0.0, 1.0),
        5 => (1.0 / 3.0, 1.0 / 3.0),
        6 => (1.0, 0.0),
        7 => (1.5, -0.25),
        _ => (0.0, 0.0),
    };
    if x < 1.0 {
        return ((12.0 - 9.0 * b - 6.0 * c) * x * x * x + (-18.0 + 12.0 * b + 6.0 * c) * x * x + (6.0 - 2.0 * b)) / 6.0;
    }
    if x < 2.0 {
        return ((-b - 6.0 * c) * x * x * x + (6.0 * b + 30.0 * c) * x * x + (-12.0 * b - 48.0 * c) * x + (8.0 * b + 24.0 * c)) / 6.0;
    }
    0.0
}

pub(super) fn wp_radius(f: u32) -> f32 {
    if f == 9 {
        3.0
    } else {
        2.0
    }
}

/// Position quantized to 1/64 pixel (centres at i + 0.5).
pub(super) fn wp_quant(u: f32) -> f32 {
    let b = (u - 0.5).floor();
    b + 0.5 + ((u - 0.5 - b) * 64.0 + 0.5).floor() / 64.0
}

/// Most taps of one pass: radius 3 × width 32 on each side.
const WP_TAPS: usize = 200;

/// The filter's weights at taps i0..=i1 around q (quantized), width s: normalized, or for the
/// sinc-like filters when not widened, the remainder of the sum given to the nearest tap.
fn wp_weights(f: u32, q: f32, s: f32, i0: i32, i1: i32, out: &mut [f32; WP_TAPS]) {
    let mut tot = 0.0f32;
    let mut near = i0;
    let mut nd = 1e9f32;
    for i in i0..=i1 {
        let d = i as f32 + 0.5 - q;
        tot += wp_kernel(f, d / s);
        if d.abs() < nd {
            nd = d.abs();
            near = i;
        }
    }
    let sinc_like = f >= 8 && s <= 1.0;
    for (k, i) in (i0..=i1).enumerate().take(WP_TAPS) {
        let mut w = wp_kernel(f, (i as f32 + 0.5 - q) / s);
        if sinc_like {
            if i == near {
                w = w + 1.0 - tot;
            }
        } else if tot != 0.0 {
            w /= tot;
        }
        out[k] = w;
    }
}

/// `wp_texel`: pixel (x, y) of the table, clamped to the image (`clampe`) or black outside it.
#[inline]
fn wp_texel(t: &TileTable, x: i32, y: i32, clampe: bool) -> V4 {
    if !clampe && (x < 0 || y < 0 || x >= t.w as i32 || y >= t.h as i32) {
        return [0.0; 4];
    }
    t.texel(x, y)
}

/// The weights of the last column (`wp_column`): the next column at the same quantized position
/// and taps reuses them (every column of a transform without rotation, the same values).
struct ColWeights {
    key: Option<(u32, i32, i32)>,
    wts: [f32; WP_TAPS],
}

impl ColWeights {
    fn new() -> Self {
        Self { key: None, wts: [0.0; WP_TAPS] }
    }
}

/// `wp_column`: one pass along source column i at position v, width s.
fn wp_column(t: &TileTable, clampe: bool, f: u32, i: i32, v: f32, s: f32, cw: &mut ColWeights) -> V4 {
    if f == 0 {
        return wp_texel(t, i, v.floor() as i32, clampe);
    }
    let vq = wp_quant(v);
    let r = wp_radius(f) * s;
    let j0 = (v - 0.5 - r).floor() as i32 + 1;
    let j1 = (v - 0.5 + r).floor() as i32;
    // s is the same for every column of a resample
    let key = Some((vq.to_bits(), j0, j1));
    if cw.key != key {
        wp_weights(f, vq, s, j0, j1, &mut cw.wts);
        cw.key = key;
    }
    let wts = &cw.wts;
    let mut acc = [0f32; 4];
    for (k, jj) in (j0..=j1).enumerate().take(WP_TAPS) {
        let wv = wts[k];
        if wv != 0.0 {
            let p = wp_texel(t, i, jj, clampe);
            for c in 0..4 {
                acc[c] += wv * p[c];
            }
        }
    }
    acc
}

/// `wp_resample`: the two passes through the local linear map (a = du/dx, b = du/dy, d = dv/dx,
/// e = dv/dy) at source position (u, v). `cut`: sharp edge with the edge columns extended.
#[allow(clippy::too_many_arguments)]
pub(super) fn wp_resample(t: &TileTable, f: u32, clampe: bool, cut: bool, u: f32, v: f32, a: f32, b: f32, d: f32, e: f32) -> V4 {
    let elim_x = a.abs() >= b.abs();
    let (ratio, sx, sy) = if elim_x {
        (if a.abs() > 1e-12 { d / a } else { 0.0 }, a.abs(), e.abs())
    } else {
        (if b.abs() > 1e-12 { e / b } else { 0.0 }, b.abs(), d.abs())
    };
    let sx = clampf(sx, 1.0, 32.0);
    let sy = clampf(sy, 1.0, 32.0);
    if f == 0 {
        let i = u.floor();
        let vi = v + ratio * (i + 0.5 - u);
        return wp_texel(t, i as i32, vi.floor() as i32, clampe);
    }
    let uq = wp_quant(u);
    let r = wp_radius(f) * sx;
    let i0 = (u - 0.5 - r).floor() as i32 + 1;
    let i1 = (u - 0.5 + r).floor() as i32;
    let mut wu = [0f32; WP_TAPS];
    wp_weights(f, uq, sx, i0, i1, &mut wu);
    let mut cw = ColWeights::new();
    let mut acc = [0f32; 4];
    for (k, i) in (i0..=i1).enumerate().take(WP_TAPS) {
        let w = wu[k];
        if w == 0.0 {
            continue;
        }
        if !clampe && !cut && (i < 0 || i >= t.w as i32) {
            continue;
        }
        let vi = v + ratio * (i as f32 + 0.5 - u);
        let ic = if cut { i.max(0).min(t.w as i32 - 1) } else { i };
        let col = wp_column(t, clampe && !cut, f, ic, vi, sy, &mut cw);
        for c in 0..4 {
            acc[c] += w * col[c];
        }
    }
    acc
}

/// `wp_inside`: is output point (x, y) inside a clip, its matrix at c then its area at c + 9?
fn wp_inside(aux: &[u32], c: u32, x: f32, y: f32) -> bool {
    let m = |k: u32| axf(aux, c + k);
    let wh = m(6) * x + m(7) * y + m(8);
    if wh <= 0.0 {
        return false;
    }
    let u = (m(0) * x + m(1) * y + m(2)) / wh;
    let v = (m(3) * x + m(4) * y + m(5)) / wh;
    !(u < m(9) || v < m(10) || u > m(11) || v > m(12))
}

/// `wp_instant`: one instant of the warp of block o, output pixel centre (x, y) through the
/// output → source matrix at aux[m].
fn wp_instant(aux: &[u32], t: &TileTable, o: u32, m: u32, x: f32, y: f32) -> V4 {
    let f = ax(aux, o + 1);
    let clampe = ax(aux, o + 2) == 1;
    let k = |i: u32| axf(aux, m + i);
    let wh = k(6) * x + k(7) * y + k(8);
    if wh <= 0.0 {
        return [0.0; 4];
    }
    let u = (k(0) * x + k(1) * y + k(2)) / wh;
    let v = (k(3) * x + k(4) * y + k(5)) / wh;
    let a = (k(0) - u * k(6)) / wh;
    let b = (k(1) - u * k(7)) / wh;
    let d = (k(3) - v * k(6)) / wh;
    let e = (k(4) - v * k(7)) / wh;
    let elim_x = a.abs() >= b.abs();
    let cut = ax(aux, o) == 1 && elim_x && (a.abs() - 1.0).abs() < 1e-6;
    if cut && (u < -1.0 || u > t.w as f32 + 1.0) {
        return [0.0; 4];
    }
    wp_resample(t, f, clampe, cut, u, v, a, b, d, e)
}

/// `k_warp` (Transform, warp.rs): aux block at pad2 [_, filter, extended edges, w, h, area,
/// matrix, tile table, instants and clips]; the instants averaged (motion blur), each black
/// outside its clips.
pub(super) fn warp_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let tab = o + 18;
    let t = TileTable::new(cx, tab, ax(aux, o + 3), ax(aux, o + 4));
    let area = [axf(aux, o + 5), axf(aux, o + 6), axf(aux, o + 7), axf(aux, o + 8)];
    let ext = tab + 4 + ax(aux, tab + 2).wrapping_mul(ax(aux, tab + 3));
    let ns = ax(aux, ext).clamp(1, 4096);
    let nc = ax(aux, ext + 1).min(4096);
    let cb = ext + 2 + ns * 9;
    per_pixel(out, |px, py| {
        let x = (j.tx * TILE + px) as f32 + 0.5;
        let y = (j.ty * TILE + py) as f32 + 0.5;
        if x < area[0] || y < area[1] || x > area[2] || y > area[3] {
            return [0.0; 4];
        }
        if ns == 1 && nc == 0 {
            return wp_instant(aux, &t, o, o + 9, x, y);
        }
        let mut acc = [0f32; 4];
        for s in 0..ns {
            if (0..nc).all(|c| wp_inside(aux, cb + (s * nc + c) * 13, x, y)) {
                let v = wp_instant(aux, &t, o, ext + 2 + s * 9, x, y);
                for c in 0..4 {
                    acc[c] += v[c];
                }
            }
        }
        acc.map(|v| v / ns as f32)
    });
}
