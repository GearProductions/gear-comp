//! `k_df_*`: the Digital Film node (dfilm_eval.rs): its blurs and resamplings, which read the
//! whole image through tile tables, and its per-pixel steps, which read tables of the aux data
//! (1D and 3D tables, low-definition fields).
use super::px::*;
use super::Cx;
use crate::{Job, NONE};
use adam_core::TILE;
use rayon::prelude::*;

/// Aux word `o + i` as f32 (the index wraps like the shader's u32 arithmetic).
#[inline]
fn fa(aux: &[u32], o: u32, i: u32) -> f32 {
    axf(aux, o.wrapping_add(i))
}

#[inline]
fn ua(aux: &[u32], o: u32, i: u32) -> u32 {
    ax(aux, o.wrapping_add(i))
}

/// `df_border`: OpenCV's REFLECT (fedcba|abcdefgh) or REFLECT_101 (gfedcb|abcdefgh) border.
fn df_border(i: i32, n: i32, r101: bool) -> i32 {
    if n <= 1 {
        return 0;
    }
    let mut k = i;
    loop {
        if k < 0 {
            k = if r101 { k.wrapping_neg() } else { k.wrapping_neg().wrapping_sub(1) };
        } else if k >= n {
            k = if r101 { (2 * n).wrapping_sub(k).wrapping_sub(2) } else { (2 * n).wrapping_sub(k).wrapping_sub(1) };
        } else {
            return k;
        }
    }
}

/// Rows of an output tile in bands, in parallel: `f(first row, band of output words)`.
fn bands(out: &mut [u32], f: impl Fn(u32, &mut [u32]) + Sync) {
    out.par_chunks_mut((TILE * BAND * 2) as usize).enumerate().for_each(|(b, rows)| f(b as u32 * BAND, rows));
}

/// `k_df_gauss`: one pass of OpenCV's Gaussian blur over the map of table pad2 (size pad0 ×
/// pad1), kernel at pad3 [size, weights…]; p[0] = 1 vertical, p[1] = 1 REFLECT_101. Each band of
/// rows first reads the line of samples its taps share, then sums the taps in the kernel's order.
pub(super) fn df_gauss_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let t = TileTable::new(cx, j.pad2, j.pad0, j.pad1);
    let (w, h) = (j.pad0 as i32, j.pad1 as i32);
    let ks = (ax(aux, j.pad3) as i32).min(1 << 16);
    let r = ks / 2;
    let vert = j.p[0] > 0.5;
    let r101 = j.p[1] > 0.5;
    let wts: Vec<f32> = (0..ks.max(0) as u32).map(|k| fa(aux, j.pad3, 1 + k)).collect();
    let (x0, y0) = ((j.tx * TILE) as i32, (j.ty * TILE) as i32);
    let n = wts.len();
    bands(out, |by, rows| {
        if vert {
            // per column: the samples of rows by - r .. by + BAND + r
            let mut line = vec![[0f32; 4]; BAND as usize + n.saturating_sub(1)];
            for x in 0..TILE {
                let gx = x0 + x as i32;
                for (i, s) in line.iter_mut().enumerate() {
                    *s = t.texel(gx, df_border(y0 + by as i32 + i as i32 - r, h, r101));
                }
                for yr in 0..BAND {
                    let mut acc = [0f32; 4];
                    for (k, &wk) in wts.iter().enumerate() {
                        let s = line[yr as usize + k];
                        for c in 0..4 {
                            acc[c] += wk * s[c];
                        }
                    }
                    store(rows, x, yr, acc);
                }
            }
        } else {
            let mut line = vec![[0f32; 4]; TILE as usize + n.saturating_sub(1)];
            for yr in 0..BAND {
                let gy = y0 + (by + yr) as i32;
                for (i, s) in line.iter_mut().enumerate() {
                    *s = t.texel(df_border(x0 + i as i32 - r, w, r101), gy);
                }
                for x in 0..TILE {
                    let mut acc = [0f32; 4];
                    for (k, &wk) in wts.iter().enumerate() {
                        let s = line[x as usize + k];
                        for c in 0..4 {
                            acc[c] += wk * s[c];
                        }
                    }
                    store(rows, x, yr, acc);
                }
            }
        }
    });
}

/// `df_area_w`: one weight of OpenCV's area table (INTER_AREA, computeResizeAreaTab).
fn df_area_w(d: i32, scale: f32, ssize: i32, s: i32) -> f32 {
    let fs1 = d as f32 * scale;
    let fs2 = fs1 + scale;
    let cell = scale.min(ssize as f32 - fs1);
    let s2 = (fs2.floor() as i32).min(ssize - 1);
    let s1 = (fs1.ceil() as i32).min(s2);
    let mut wgt = 0.0;
    if s1 as f32 - fs1 > 1e-3 && s == s1 - 1 {
        wgt += (s1 as f32 - fs1) / cell;
    }
    if s >= s1 && s < s2 {
        wgt += 1.0 / cell;
    }
    if fs2 - s2 as f32 > 1e-3 && s == s2 {
        wgt += (fs2 - s2 as f32).min(1.0).min(cell) / cell;
    }
    wgt
}

/// The source span and weights of output position d along one axis (k_df_area's loop bounds).
fn area_axis(d: i32, scale: f32, ssize: i32) -> (i32, Vec<f32>) {
    let lo = ((d as f32 * scale).floor() as i32 - 1).max(0);
    let hi = (((d + 1) as f32 * scale).ceil() as i32 + 1).min(ssize - 1);
    (lo, (lo..=hi).take(1 << 12).map(|s| df_area_w(d, scale, ssize, s)).collect())
}

/// `k_df_area`: area downscale (cv2.INTER_AREA) of the map of table pad2 (source size pad0 ×
/// pad1) to the job's size; the weights of each column and row are computed once per tile.
pub(super) fn df_area_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let t = TileTable::new(cx, j.pad2, j.pad0, j.pad1);
    let (sw, sh) = (j.pad0 as i32, j.pad1 as i32);
    let scx = sw as f32 / j.w as f32;
    let scy = sh as f32 / j.h as f32;
    let (x0, y0) = ((j.tx * TILE) as i32, (j.ty * TILE) as i32);
    let cols: Vec<(i32, Vec<f32>)> = (0..TILE as i32).map(|x| area_axis(x0 + x, scx, sw)).collect();
    let rows: Vec<(i32, Vec<f32>)> = (0..TILE as i32).map(|y| area_axis(y0 + y, scy, sh)).collect();
    per_pixel(out, |x, y| {
        let (cx0, wx) = &cols[x as usize];
        let (ry0, wy) = &rows[y as usize];
        let mut acc = [0f32; 4];
        for (ky, &wyv) in wy.iter().enumerate() {
            if wyv == 0.0 {
                continue;
            }
            let sy = ry0 + ky as i32;
            let mut row = [0f32; 4];
            for (kx, &wxv) in wx.iter().enumerate() {
                if wxv != 0.0 {
                    let s = t.texel(cx0 + kx as i32, sy);
                    for c in 0..4 {
                        row[c] += wxv * s[c];
                    }
                }
            }
            for c in 0..4 {
                acc[c] += wyv * row[c];
            }
        }
        acc
    });
}

/// `df_lin_axis`: source index and fraction of output position d (cv2.INTER_LINEAR).
fn df_lin_axis(d: i32, scale: f32, ssize: i32) -> (f32, f32) {
    let mut f = (d as f32 + 0.5) * scale - 0.5;
    let mut s = f.floor() as i32;
    f -= s as f32;
    if s < 0 {
        f = 0.0;
        s = 0;
    }
    if s >= ssize - 1 {
        f = 0.0;
        s = ssize - 1;
    }
    (s as f32, f)
}

/// `k_df_linup`: bilinear upscale (cv2.INTER_LINEAR) of the map of table pad2 (source size pad0
/// × pad1) to the job's size.
pub(super) fn df_linup_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let t = TileTable::new(cx, j.pad2, j.pad0, j.pad1);
    let (sw, sh) = (j.pad0 as i32, j.pad1 as i32);
    let (scx, scy) = (sw as f32 / j.w as f32, sh as f32 / j.h as f32);
    per_pixel(out, |x, y| {
        let ax_ = df_lin_axis((j.tx * TILE + x) as i32, scx, sw);
        let ay = df_lin_axis((j.ty * TILE + y) as i32, scy, sh);
        let (x0, y0) = (ax_.0 as i32, ay.0 as i32);
        let x1 = (x0 + 1).min(sw - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let (p00, p10, p01, p11) = (t.texel(x0, y0), t.texel(x1, y0), t.texel(x0, y1), t.texel(x1, y1));
        std::array::from_fn(|c| {
            let a = p00[c] * (1.0 - ax_.1) + p10[c] * ax_.1;
            let b = p01[c] * (1.0 - ax_.1) + p11[c] * ax_.1;
            a * (1.0 - ay.1) + b * ay.1
        })
    });
}

type V3 = [f32; 3];

/// `df_mat`: the 3 × 3 matrix p[0..9] times v.
#[inline]
fn df_mat(p: &[f32; 16], v: V3) -> V3 {
    [p[0] * v[0] + p[1] * v[1] + p[2] * v[2], p[3] * v[0] + p[4] * v[1] + p[5] * v[2], p[6] * v[0] + p[7] * v[1] + p[8] * v[2]]
}

/// `df_lut3d`: 3D table of n³ × 3 at aux[o] ([r][g][b][c]), trilinear; u already shaped, in [0, 1].
fn df_lut3d(aux: &[u32], o: u32, n: u32, u: V3) -> V3 {
    let top = (n - 1) as f32;
    let r = clampf(u[0] * top, 0.0, top);
    let gg = clampf(u[1] * top, 0.0, top);
    let b = clampf(u[2] * top, 0.0, top);
    let r0 = (r as u32).min(n - 2);
    let g0 = (gg as u32).min(n - 2);
    let b0 = (b as u32).min(n - 2);
    let fr = r - r0 as f32;
    let fg = gg - g0 as f32;
    let fb = b - b0 as f32;
    let f = |i: u32| axf(aux, i);
    let mut out = [0f32; 3];
    for (k, o_k) in out.iter_mut().enumerate() {
        let i000 = o.wrapping_add(((r0 * n + g0) * n + b0) * 3).wrapping_add(k as u32);
        let i100 = i000.wrapping_add(n * n * 3);
        let i010 = i000.wrapping_add(n * 3);
        let i110 = i100.wrapping_add(n * 3);
        let c00 = f(i000) * (1.0 - fr) + f(i100) * fr;
        let c10 = f(i010) * (1.0 - fr) + f(i110) * fr;
        let c01 = f(i000.wrapping_add(3)) * (1.0 - fr) + f(i100.wrapping_add(3)) * fr;
        let c11 = f(i010.wrapping_add(3)) * (1.0 - fr) + f(i110.wrapping_add(3)) * fr;
        let c0 = c00 * (1.0 - fg) + c10 * fg;
        let c1 = c01 * (1.0 - fg) + c11 * fg;
        *o_k = c0 * (1.0 - fb) + c1 * fb;
    }
    out
}

/// `df_disp_fwd`'s shaping of one channel: log2 over the display chain's range.
fn disp_shape(v: f32) -> f32 {
    let lo = -14.473931f32;
    let hi = 9.526069f32;
    let m = lo.exp2();
    clampf((v.max(m).log2() - lo) / (hi - lo), 0.0, 1.0)
}

/// `disp_shape` of every half value, by its bits: the inputs of `k_df_in` and `k_df_film` are
/// halves, so the table gives the same shaped values for the cost of a lookup. Computed by the
/// thread that asks first, alone: in parallel, that thread took another band of the image while it
/// waited for its share, and that band waited for this table, for ever.
fn disp_shapes() -> &'static [f32] {
    static T: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    T.get_or_init(|| (0..=u16::MAX).map(|b| disp_shape(half::f16::from_bits(b).to_f32())).collect())
}

/// `df_disp_fwd`: ACEScg → working space through the display chain's forward table, the input
/// given by its half bits.
fn df_disp_fwd_h(aux: &[u32], o: u32, c: [u16; 3]) -> V3 {
    let t = disp_shapes();
    df_lut3d(aux, o, 97, c.map(|b| t[b as usize]))
}

/// Pixel (x, y) of a half tile as the bits of its four halves; zeros without a tile.
#[inline]
fn load_bits(t: Option<&[u32]>, x: u32, y: u32) -> [u16; 4] {
    let Some(words) = t else { return [0; 4] };
    let i = ((y * TILE + x) * 2) as usize;
    let (rg, ba) = (words[i], words[i + 1]);
    [rg as u16, (rg >> 16) as u16, ba as u16, (ba >> 16) as u16]
}

/// Every half value as f32, by its bits (a lookup is faster than converting each one).
fn halves() -> &'static [f32] {
    static T: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    T.get_or_init(|| (0..=u16::MAX).map(|b| half::f16::from_bits(b).to_f32()).collect())
}

#[inline]
fn hf(b: u16) -> f32 {
    halves()[b as usize]
}

/// `df_disp_inv`: working space → ACEScg through the inverse table (square root over [0, 2]).
fn df_disp_inv(aux: &[u32], o: u32, w: V3) -> V3 {
    df_lut3d(aux, o, 97, w.map(|v| (clampf(v, 0.0, 2.0) / 2.0).sqrt().sqrt()))
}

/// `df_elut`: the neutral-render exposure table (4096 entries, square-root shaping).
fn df_elut(aux: &[u32], o: u32, v: f32) -> f32 {
    let n = 4096.0f32;
    let u = clampf(clampf(v, 0.0, 1.0).sqrt() * (n - 1.0), 0.0, n - 1.000001);
    let i = u as u32;
    let f = u - i as f32;
    fa(aux, o, i) * (1.0 - f) + fa(aux, o, i.wrapping_add(1)) * f
}

/// `df_lut1d`'s position in its table of n entries: fastlut's LOG shaping (bounds lo, hi in log10).
fn lut1d_pos(x: f32, n: u32, lo: f32, hi: f32) -> f32 {
    let m = 10f32.powf(lo);
    let u = (x.max(m).ln() / 10f32.ln() - lo) / (hi - lo) * (n - 1) as f32;
    clampf(u, 0.0, n as f32 - 1.000001)
}

/// `lut1d_pos` of every half value, by its bits, for these bounds (the last few kept).
fn lut1d_positions(n: u32, lo: f32, hi: f32) -> std::sync::Arc<Vec<f32>> {
    type Cache = std::sync::Mutex<Vec<((u32, u32, u32), std::sync::Arc<Vec<f32>>)>>;
    static C: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    let key = (n, lo.to_bits(), hi.to_bits());
    let cache = C.get_or_init(Default::default);
    if let Some((_, t)) = cache.lock().ok().and_then(|c| c.iter().find(|(k, _)| *k == key).cloned()) {
        return t;
    }
    let t = std::sync::Arc::new((0..=u16::MAX).into_par_iter().map(|b| lut1d_pos(hf(b), n, lo, hi)).collect::<Vec<f32>>());
    if let Ok(mut c) = cache.lock() {
        if c.len() >= 8 {
            c.remove(0);
        }
        c.push((key, t.clone()));
    }
    t
}

/// `df_lut1d` at position u (`lut1d_pos`) of the table at aux[o].
#[inline]
fn lut1d_at(aux: &[u32], o: u32, u: f32) -> f32 {
    let i0 = u as u32;
    let f = u - i0 as f32;
    fa(aux, o, i0) * (1.0 - f) + fa(aux, o, i0.wrapping_add(1)) * f
}

const DF_LUM: V3 = [0.30, 0.55, 0.15];

#[inline]
fn dot3(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn rgb(v: V4) -> V3 {
    [v[0], v[1], v[2]]
}

#[inline]
fn with_a(c: V3, a: f32) -> V4 {
    [c[0], c[1], c[2], a]
}

/// `k_df_in`: ACEScg → working space (matrix p[0..9]), exposure × p[9], clipped at 0 when p[10];
/// p[11]: through the display chain (table pad3) and the neutral-render exposure (pad2).
pub(super) fn df_in_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let src = cx.tile(j.a[4]);
    per_pixel(out, |x, y| {
        let cb = load_bits(src, x, y);
        let c = cb.map(hf);
        if j.p[11] > 0.5 {
            let wd = df_disp_fwd_h(aux, j.pad3, [cb[0], cb[1], cb[2]]);
            let mut e = wd;
            if j.p[10] > 0.5 {
                e = wd.map(|v| df_elut(aux, j.pad2, v));
            }
            return with_a(e.map(|v| v * j.p[9]), c[3]);
        }
        let wk = df_mat(&j.p, rgb(c));
        let mut e = wk;
        if j.p[10] > 0.5 {
            e = wk.map(|v| v.max(0.0));
        }
        with_a(e.map(|v| v * j.p[9]), c[3])
    });
}

/// `k_df_src`: the light sources of a[0] (E): p[0] 0 film halo (channel average, threshold p[1]),
/// 1 bloom / halation (luminance, knee 8×), 2 coloured bloom (neutral render: table pad3, bounds
/// p[2], p[3], saturation p[4]).
pub(super) fn df_src_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let et = cx.tile(j.a[0]);
    let thr = j.p[1];
    let pos = if j.p[0] < 1.5 { Default::default() } else { lut1d_positions(8192, j.p[2], j.p[3]) };
    per_pixel(out, |x, y| {
        let eb = load_bits(et, x, y);
        let e = [hf(eb[0]), hf(eb[1]), hf(eb[2])];
        if j.p[0] < 0.5 {
            let lum = (e[0] + e[1] + e[2]) / 3.0;
            let mut b = (lum - thr).max(0.0);
            b /= 1.0 + b / (4.0 * thr);
            return [b, b, b, 1.0];
        }
        let lum = dot3(e, DF_LUM);
        let over = (lum - thr).max(0.0);
        let s = over / (1.0 + over / (8.0 * thr));
        if j.p[0] < 1.5 {
            return [s, s, s, 1.0];
        }
        let v = [0, 1, 2].map(|k| lut1d_at(aux, j.pad3, pos[eb[k] as usize]));
        let d = dot3(v, DF_LUM).max(1e-6);
        let colored = v.map(|c| s * c / d);
        let light: V3 = std::array::from_fn(|k| s + (colored[k] - s) * j.p[4]);
        with_a(light, 1.0)
    });
}

/// `k_df_add`: E (a[0]) + (p[0]·A (a[1]) + p[1]·B (a[2])) × colour p[2..5]; p[5]: A and B
/// single-channel.
pub(super) fn df_add_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (et, at, bt) = (cx.tile(j.a[0]), cx.tile(j.a[1]), cx.tile(j.a[2]));
    per_pixel(out, |x, y| {
        let e = load_or(et, x, y, [0.0; 4]);
        let mut a = rgb(load_or(at, x, y, [0.0; 4]));
        let mut b = rgb(load_or(bt, x, y, [0.0; 4]));
        if j.p[5] > 0.5 {
            a = [a[0]; 3];
            b = [b[0]; 3];
        }
        let col = [j.p[2], j.p[3], j.p[4]];
        let glow: V3 = std::array::from_fn(|k| (j.p[0] * a[k] + j.p[1] * b[k]) * col[k]);
        [e[0] + glow[0], e[1] + glow[1], e[2] + glow[2], e[3]]
    });
}

/// `df_ends`: fastlut's ENDS shaping (arcsine over [0, hi]).
fn df_ends(x: f32, hi: f32) -> f32 {
    let c = clampf(x, 0.0, hi);
    ((2.0 * c / hi - 1.0).asin() + std::f32::consts::FRAC_PI_2) / std::f32::consts::PI
}

fn df_m3(aux: &[u32], o: u32, v: V3) -> V3 {
    let f = |i: u32| fa(aux, o, i);
    [f(0) * v[0] + f(1) * v[1] + f(2) * v[2], f(3) * v[0] + f(4) * v[1] + f(5) * v[2], f(6) * v[0] + f(7) * v[1] + f(8) * v[2]]
}

/// WGSL `sign`.
#[inline]
fn sign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn df_cbrt(x: f32) -> f32 {
    sign(x) * x.abs().powf(1.0 / 3.0)
}

fn df_hue_weight(h: f32, c: f32, width: f32) -> f32 {
    let d = (((h - c + 180.0) - 360.0 * ((h - c + 180.0) / 360.0).floor()) - 180.0).abs();
    let t = clampf(1.0 - d / width, 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `df_bw`: B&W conversion (adjust.bw_convert), aux block at o [weights ×3, n, working → LMS (9),
/// M2 (9), n × (centre, value)]; NONE: the colour as is.
fn df_bw(aux: &[u32], o: u32, c: V3) -> V3 {
    if o == NONE {
        return c;
    }
    let mut e = c;
    let n = ua(aux, o, 3);
    if n > 0 {
        let lms = df_m3(aux, o.wrapping_add(4), e.map(|v| v.max(0.0)));
        let lab = df_m3(aux, o.wrapping_add(13), lms.map(df_cbrt));
        let cc = (lab[1] * lab[1] + lab[2] * lab[2]).sqrt();
        let mut h = lab[2].atan2(lab[1]).to_degrees();
        h -= 360.0 * (h / 360.0).floor();
        let mut ev = 0.0f32;
        for i in 0..n.min(1 << 12) {
            ev += df_hue_weight(h, fa(aux, o, 22 + 2 * i), 50.0) * fa(aux, o, 23 + 2 * i) / 100.0 * 1.5;
        }
        ev *= clampf(cc / 0.12, 0.0, 1.0);
        e = op_exposure(e, ev);
    }
    let y = dot3(e.map(|v| v.max(0.0)), [fa(aux, o, 0), fa(aux, o, 1), fa(aux, o, 2)]);
    [y; 3]
}

/// `k_df_film`: the film stock: a[0] = E, a[4] = input; neutral render (1D table pad2, LOG
/// bounds p[11], p[12]), 3D table pad3, intensity p[9] (blend with the input in working space:
/// matrix p[0..9], or the display chain b[1]); p[10] = 0: no film stock. B&W block b[0].
pub(super) fn df_film_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let (et, st) = (cx.tile(j.a[0]), cx.tile(j.a[4]));
    // the neutral render then its arcsine shaping, a function of each channel's half value:
    // tabulated once per job (a tile has three times as many values)
    let shaped: Vec<f32> = if j.p[10] < 0.5 {
        Vec::new()
    } else {
        let pos = lut1d_positions(8192, j.p[11], j.p[12]);
        (0..=u16::MAX as usize).into_par_iter().map(|b| df_ends(lut1d_at(aux, j.pad2, pos[b]), 1.0)).collect()
    };
    per_pixel(out, |x, y| {
        let eb = load_bits(et, x, y);
        let e = eb.map(hf);
        let sb = load_bits(st, x, y);
        let src = sb.map(hf);
        if j.p[10] < 0.5 {
            return with_a(df_bw(aux, j.b[0], rgb(e)), src[3]);
        }
        let mut film = df_lut3d(aux, j.pad3, 65, [0, 1, 2].map(|k| shaped[eb[k] as usize]));
        let k = j.p[9];
        if (k - 1.0).abs() >= 1e-6 {
            let mut wk = df_mat(&j.p, rgb(src));
            if j.b[1] != NONE {
                wk = df_disp_fwd_h(aux, j.b[1], [sb[0], sb[1], sb[2]]);
            }
            film = std::array::from_fn(|c| (wk[c] + (film[c] - wk[c]) * k).max(0.0));
        }
        with_a(df_bw(aux, j.b[0], film), src[3])
    });
}

/// `k_df_out`'s grain terms of one value v: its density d and the grain response at d (peak,
/// width). None above white: no density there, and the term would grow without end.
fn grain_term(c: f32, peak: f32, width: f32) -> (f32, f32) {
    let v = c.max(1e-5);
    let d = -v.ln() / 10f32.ln();
    let z = (d - peak) / width;
    (d, (-0.5 * z * z).exp() * (1.0 - (-d.max(0.0) / 0.12).exp()))
}

/// `grain_term` of every half value, by its bits, for this peak and width (the last few kept):
/// the image `k_df_out` grains is half.
fn grain_terms(peak: f32, width: f32) -> std::sync::Arc<Vec<(f32, f32)>> {
    type Cache = std::sync::Mutex<Vec<((u32, u32), std::sync::Arc<Vec<(f32, f32)>>)>>;
    static C: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    let key = (peak.to_bits(), width.to_bits());
    let cache = C.get_or_init(Default::default);
    if let Some((_, t)) = cache.lock().ok().and_then(|c| c.iter().find(|(k, _)| *k == key).cloned()) {
        return t;
    }
    let t = std::sync::Arc::new((0..=u16::MAX).into_par_iter().map(|b| grain_term(hf(b), peak, width)).collect::<Vec<_>>());
    if let Ok(mut c) = cache.lock() {
        if c.len() >= 8 {
            c.remove(0);
        }
        c.push((key, t.clone()));
    }
    t
}

/// `k_df_out`: density grain (a[1] the noise, NONE: none; p[9] σ, p[10] peak, p[11] width, p[12]
/// one channel), micro-contrast (a[2] blurred log2 Y, a[3] log2 Y, p[13] amount), the
/// end-of-chain table (pad3, NONE: none), then working → ACEScg (p[0..9], or the inverse display
/// table b[0]). a[4], the node's input (Grain node; NONE: Digital Film): the output is this input
/// plus what the grain changed.
pub(super) fn df_out_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let (ct, nt) = (cx.tile(j.a[0]), cx.tile(j.a[1]));
    let (bt, lt) = (cx.tile(j.a[2]), cx.tile(j.a[3]));
    let st = cx.tile(j.a[4]);
    let ln10 = 10f32.ln();
    let grain = if j.a[1] != NONE { grain_terms(j.p[10], j.p[11]) } else { Default::default() };
    per_pixel(out, |x, y| {
        let cb = load_bits(ct, x, y);
        let c = cb.map(hf);
        let mut o = rgb(c);
        let mut plain = o;
        if j.a[1] != NONE {
            let mut n = rgb(load_or(nt, x, y, [0.0; 4]));
            if j.p[12] > 0.5 {
                n = [n[0]; 3];
            }
            for k in 0..3 {
                let (d, resp) = grain[cb[k] as usize];
                o[k] = (-(d + j.p[9] * resp * n[k]) * ln10).exp();
                plain[k] = (-d * ln10).exp();
            }
        }
        if j.a[2] != NONE {
            let ly = load_or(lt, x, y, [0.0; 4])[0];
            let base = load_or(bt, x, y, [0.0; 4])[0];
            o = op_exposure(o, j.p[13] * clampf(ly - base, -3.0, 3.0));
        }
        if j.pad3 != NONE {
            let hi = 1.25f32;
            o = df_lut3d(aux, j.pad3, 65, o.map(|v| (clampf(v, 0.0, hi) / hi).sqrt()));
        }
        let mut res = df_mat(&j.p, o);
        if j.b[0] != NONE {
            res = df_disp_inv(aux, j.b[0], o);
        }
        if j.a[4] != NONE {
            let src = rgb(load_or(st, x, y, [0.0; 4]));
            if o == plain {
                res = src;
            } else {
                let base = if j.b[0] != NONE { df_disp_inv(aux, j.b[0], plain) } else { df_mat(&j.p, plain) };
                // no value brought below zero by the grain
                res = std::array::from_fn(|k| (src[k] + (res[k] - base[k])).max(src[k].min(0.0)));
            }
        }
        with_a(res, c[3])
    });
}

/// `k_df_gather`: point samples of the map of table pad2 (size pad0 × pad1), one every p[0] pixels.
pub(super) fn df_gather_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let t = TileTable::new(cx, j.pad2, j.pad0, j.pad1);
    let st = j.p[0] as i32;
    per_pixel(out, |x, y| t.texel(((j.tx * TILE + x) as i32).wrapping_mul(st), ((j.ty * TILE + y) as i32).wrapping_mul(st)))
}

/// `k_df_logy`: log2 of the luminance (weights p[0..3]) of a[0], for the micro-contrast.
pub(super) fn df_logy_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let ct = cx.tile(j.a[0]);
    per_pixel(out, |x, y| {
        let c = load_or(ct, x, y, [0.0; 4]);
        let yv = dot3(rgb(c), [j.p[0], j.p[1], j.p[2]]).max(1e-5);
        [yv.log2(), 0.0, 0.0, 1.0]
    });
}

/// `df_radial_mask` (optics._mask), whole-image coordinates (the job's size).
#[allow(clippy::too_many_arguments)]
fn df_radial_mask(j: &Job, x: f32, y: f32, roundness: f32, transition: f32, midfield: f32, size: f32) -> f32 {
    let w = j.w as f32;
    let h = j.h as f32;
    let r = roundness / 100.0;
    let diag = (w * w + h * h).sqrt() / 2.0;
    let ax_ = (w / 2.0 * 2f32.sqrt()) * (1.0 - r) + diag * r;
    let ay = (h / 2.0 * 2f32.sqrt()) * (1.0 - r) + diag * r;
    let dx = (x - (w - 1.0) / 2.0) / ax_;
    let dy = (y - (h - 1.0) / 2.0) / ay;
    let d = (dx * dx + dy * dy).sqrt() / (size / 100.0);
    let start = 1.0 - (0.25 + 0.7 * transition / 100.0);
    let mut t = ((d - start) / (1.0 - start).max(1e-3)).max(0.0);
    t = t.min(1.6);
    t = t * t * (3.0 - 2.0 * t.min(1.0));
    let gam = ((50.0 - midfield) / 25.0).exp2();
    t.powf(gam)
}

/// `df_cubic`: OpenCV's cubic weights (A = −0.75) at fraction x.
fn df_cubic(x: f32) -> [f32; 4] {
    let a = -0.75f32;
    let c0 = ((a * (x + 1.0) - 5.0 * a) * (x + 1.0) + 8.0 * a) * (x + 1.0) - 4.0 * a;
    let c1 = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    let c2 = ((a + 2.0) * (1.0 - x) - (a + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
    [c0, c1, c2, 1.0 - c0 - c1 - c2]
}

/// `df_field`: channel c of the low-definition field at aux[o] ([w, h, ch, kx, ky, data…])
/// resampled at pixel (x, y) like cv2.remap (INTER_CUBIC, BORDER_REFLECT).
fn df_field(aux: &[u32], o: u32, x: f32, y: f32, c: u32) -> f32 {
    let fw = ua(aux, o, 0) as i32;
    let fh = ua(aux, o, 1) as i32;
    let ch = ua(aux, o, 2);
    let sx = (x + 0.5) * fa(aux, o, 3) - 0.5;
    let sy = (y + 0.5) * fa(aux, o, 4) - 0.5;
    let fx = sx.floor();
    let fy = sy.floor();
    let ix = (fx as i32).wrapping_sub(1);
    let iy = (fy as i32).wrapping_sub(1);
    let cx = df_cubic(sx - fx);
    let cy = df_cubic(sy - fy);
    let d = o.wrapping_add(5);
    let f = |i: u32| axf(aux, i);
    let mut sum = 0.0f32;
    if (ix as u32) < (fw.wrapping_sub(3).max(0) as u32) && (iy as u32) < (fh.wrapping_sub(3).max(0) as u32) {
        for r in 0..4i32 {
            let row = (iy + r).wrapping_mul(fw).wrapping_add(ix) as u32;
            let w0 = cy[r as usize] * cx[0];
            let w1 = cy[r as usize] * cx[1];
            let w2 = cy[r as usize] * cx[2];
            let w3 = cy[r as usize] * cx[3];
            let at = |k: u32| f(d.wrapping_add(row.wrapping_add(k).wrapping_mul(ch)).wrapping_add(c));
            let s = at(0) * w0 + at(1) * w1 + at(2) * w2 + at(3) * w3;
            if r == 0 {
                sum = s;
            } else {
                sum += s;
            }
        }
    } else {
        for r in 0..4i32 {
            let yy = df_border(iy.wrapping_add(r), fh, false);
            for k in 0..4i32 {
                let xx = df_border(ix.wrapping_add(k), fw, false);
                sum += f(d.wrapping_add((yy.wrapping_mul(fw).wrapping_add(xx) as u32).wrapping_mul(ch)).wrapping_add(c))
                    * (cy[r as usize] * cx[k as usize]);
            }
        }
    }
    sum
}

/// `k_df_stain`: the stain map clip((n·0.7 + n2·0.3 − 0.62) × 6, 0, 1) of the fields pad2, pad3.
pub(super) fn df_stain_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    per_pixel(out, |x, y| {
        let (fx, fy) = ((j.tx * TILE + x) as f32, (j.ty * TILE + y) as f32);
        let m = clampf((df_field(aux, j.pad2, fx, fy, 0) * 0.7 + df_field(aux, j.pad3, fx, fy, 0) * 0.3 - 0.62) * 6.0, 0.0, 1.0);
        [m, 0.0, 0.0, 1.0]
    });
}

/// `k_df_fin`: end of the optical chain (pipeline.finish), then working → ACEScg (p[0..9], or the
/// inverse display table b[0]). a[0] image, a[1] blurred image (NONE: none), a[2] blurred strokes
/// or stains, a[3] paper fibres; aux block at pad2 (blur, vignetting, light leak, texture).
pub(super) fn df_fin_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let b = j.pad2;
    let (ct, blt, tt, ft) = (cx.tile(j.a[0]), cx.tile(j.a[1]), cx.tile(j.a[2]), cx.tile(j.a[3]));
    let f = |i: u32| fa(aux, b, i);
    per_pixel(out, |px, py| {
        let c = load_or(ct, px, py, [0.0; 4]);
        let mut o = rgb(c);
        let x = (j.tx * TILE + px) as f32;
        let y = (j.ty * TILE + py) as f32;
        if j.a[1] != NONE {
            let bl = rgb(load_or(blt, px, py, [0.0; 4]));
            let k = f(1);
            if f(0) > 1.5 {
                o = std::array::from_fn(|i| o[i] + (bl[i] - o[i]) * k * 0.6);
            } else {
                let m = clampf(df_radial_mask(j, x, y, f(2), f(3), 50.0, f(4)), 0.0, 1.0);
                o = std::array::from_fn(|i| o[i] + (bl[i] - o[i]) * m * k);
            }
        }
        let amount = f(5);
        if amount != 0.0 {
            let m = df_radial_mask(j, x, y, f(7), f(8), f(6), 100.0);
            o = op_exposure(o, amount / 100.0 * 2.0 * m);
        }
        // light leak: the light is added, with a soft clip
        let lo = ua(aux, b, 9);
        if lo != NONE {
            let lk = [df_field(aux, lo, x, y, 0), df_field(aux, lo, x, y, 1), df_field(aux, lo, x, y, 2)].map(|v| v.max(0.0) * f(10));
            o = std::array::from_fn(|i| o[i] + lk[i] * (1.0 - 0.5 * clampf(o[i], 0.0, 1.0)));
        }
        let kind = ua(aux, b, 11);
        let k = f(12);
        if kind == 2 {
            let m = load_or(tt, px, py, [0.0; 4])[0];
            o = o.map(|v| v + (0.85 - v) * m * k * 0.7);
        } else if kind == 3 {
            let low = df_field(aux, ua(aux, b, 14), x, y, 0) - 0.5;
            let fib = load_or(ft, px, py, [0.0; 4])[0];
            o = o.map(|v| v * (1.0 + (0.035 * fib + 0.08 * low) * k));
        } else if kind == 4 {
            let m = load_or(tt, px, py, [0.0; 4])[0];
            let st = [f(16), f(17), f(18)];
            o = std::array::from_fn(|i| o[i] * (1.0 - m * k * (1.0 - st[i] * 0.85)));
        } else if kind == 5 {
            let w = j.w as f32;
            let h = j.h as f32;
            let l = w.max(h);
            let edge = x.min(w - 1.0 - x).min(y.min(h - 1.0 - y)) / l;
            let wob = df_field(aux, ua(aux, b, 14), x, y, 0);
            let border = clampf((edge - 0.01 - 0.035 * wob) / 0.025, 0.0, 1.0);
            let fog = df_field(aux, ua(aux, b, 15), x, y, 0);
            let g = (0.25 + 0.75 * border).powf(1.0 * k);
            o = o.map(|v| v * g);
            o = o.map(|v| v + 0.12 * clampf(fog - 0.55, 0.0, 1.0) * k);
        }
        if kind == 1 || kind == 5 {
            let d = load_or(tt, px, py, [0.0; 4]);
            let dk = f(13);
            o = o.map(|v| v + (0.95 - v) * d[0] * dk);
            o = o.map(|v| v * (1.0 - 0.85 * d[1] * dk));
        }
        let mut res = df_mat(&j.p, o);
        if j.b[0] != NONE {
            res = df_disp_inv(aux, j.b[0], o);
        }
        with_a(res, c[3])
    });
}

fn df_c3(aux: &[u32], o: u32, i: u32) -> V3 {
    [fa(aux, o, i), fa(aux, o, i + 1), fa(aux, o, i + 2)]
}

fn df_outside(x: f32, y: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
    x < x0 || x >= x1 || y < y0 || y >= y1
}

/// `k_df_frame`: the frames (effects.draw_frame) on the support (the job's size): the image of
/// table pad2 (size pad0 × pad1) in its place, frame aux block at pad3 (dfilm_eval.rs df_frame).
pub(super) fn df_frame_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let b = j.pad3;
    let t = TileTable::new(cx, j.pad2, j.pad0, j.pad1);
    let f = |i: u32| fa(aux, b, i);
    let u = |i: u32| ua(aux, b, i);
    let kind = u(0);
    let outside = u(1) == 1;
    let (x0, y0, x1, y1) = (f(2), f(3), f(4), f(5));
    let (ix, iy) = (u(6) as i32, u(7) as i32);
    let (iw, ih) = (j.pad0 as i32, j.pad1 as i32);
    let l = f(11);
    let w = j.w as f32;
    let h = j.h as f32;
    // the edge markings, decoded once: [x, y, w, h, data offset]
    let mut stamps: Vec<(i32, i32, i32, i32, u32)> = Vec::new();
    if kind == 1 {
        let mut so = u(14);
        for _ in 0..u(13).min(1 << 16) {
            let (sw, sh) = (ua(aux, so, 2) as i32, ua(aux, so, 3) as i32);
            stamps.push((ua(aux, so, 0) as i32, ua(aux, so, 1) as i32, sw, sh, so.wrapping_add(4)));
            so = so.wrapping_add(4).wrapping_add(sw.wrapping_mul(sh) as u32);
        }
    }
    per_pixel(out, |px, py| {
        let xi = (j.tx * TILE + px) as i32;
        let yi = (j.ty * TILE + py) as i32;
        let x = xi as f32;
        let y = yi as f32;
        // the support: black, the image in its place
        let mut c = [0f32; 4];
        let in_img = xi >= ix && yi >= iy && xi < ix.wrapping_add(iw) && yi < iy.wrapping_add(ih);
        if in_img {
            c = t.texel(xi.wrapping_sub(ix), yi.wrapping_sub(iy));
        }
        let mut o = rgb(c);
        let outr = df_outside(x, y, x0, y0, x1, y1);
        if kind == 1 {
            if outr {
                o = df_c3(aux, b, 17);
            }
            let (mut uu, mut v) = (x, y);
            if u(12) == 0 {
                uu = y;
                v = x;
            }
            let pitch = f(43);
            let rad = f(44);
            let a0 = uu - f(41);
            let ucell = a0 - pitch * (a0 / pitch).floor();
            let mut holes = 0.0f32;
            for k in 0..2u32 {
                let vc = f(45 + k);
                let du = (ucell - f(47)).abs() - f(48);
                let dv = (v + 0.5 - vc).abs() - f(49);
                let (mx, my) = (du.max(0.0), dv.max(0.0));
                let d = (mx * mx + my * my).sqrt() + du.max(dv).min(0.0) - rad;
                holes = holes.max(clampf(0.5 - d, 0.0, 1.0));
            }
            let hc = df_c3(aux, b, 20);
            o = std::array::from_fn(|i| o[i] * (1.0 - holes) + hc[i] * holes);
            let mc = df_c3(aux, b, 23);
            for &(sx, sy, sw, sh, data) in &stamps {
                if xi >= sx && yi >= sy && xi < sx.wrapping_add(sw) && yi < sy.wrapping_add(sh) {
                    let a = fa(aux, data, ((yi - sy).wrapping_mul(sw).wrapping_add(xi - sx)) as u32);
                    o = std::array::from_fn(|i| o[i] * (1.0 - a) + mc[i] * a);
                }
            }
        } else if kind == 2 {
            if outr {
                o = df_c3(aux, b, 26);
            }
            let dx = (x0 - (x + 0.5)).max((x + 0.5) - x1).max(0.0);
            let dy = (y0 - (y + 0.5)).max((y + 0.5) - y1).max(0.0);
            let d_out = (dx * dx + dy * dy).sqrt();
            let d_in = (x + 0.5 - x0).min(x1 - x - 0.5).min((y + 0.5 - y0).min(y1 - y - 0.5));
            let sig = f(41);
            let edge = if d_out <= 0.0 {
                let z = d_in.max(0.0) / sig;
                0.25 * (-0.5 * z * z).exp()
            } else {
                let z = d_out / sig;
                0.5 * (-0.5 * z * z).exp()
            };
            o = o.map(|v| v * (1.0 - 0.25 * edge));
        } else if kind == 3 {
            let tk = f(41);
            let edge = x.min(w - 1.0 - x).min(y.min(h - 1.0 - y));
            let wob = df_field(aux, u(15), x, y, 0) * 0.6 + df_field(aux, u(16), x, y, 0) * 0.4;
            let mut inner = tk * (0.5 + 0.6 * wob);
            if outside {
                inner = tk * (0.75 + 0.5 * wob);
            }
            let m = clampf((edge - inner) / 1f32.max(l * 0.0015), 0.0, 1.0);
            let bleed = clampf(1.0 - (edge - inner).abs() / (l * 0.004), 0.0, 1.0) * 0.15 * 0.18;
            let (c29, c50) = (df_c3(aux, b, 29), df_c3(aux, b, 50));
            o = std::array::from_fn(|i| o[i] * m + c29[i] * (1.0 - m) + c50[i] * bleed);
        } else if kind == 4 {
            if outr {
                o = df_c3(aux, b, 32);
            }
            let k = f(41);
            if outr && !df_outside(x, y, x0 - k, y0 - k, x1 + k, y1 + k) {
                o = df_c3(aux, b, 35);
            }
        } else if kind == 5 {
            let rr = f(41);
            let hx = w / 2.0 - rr;
            let hy = h / 2.0 - rr;
            let qx = (x + 0.5 - w / 2.0).abs() - hx;
            let qy = (y + 0.5 - h / 2.0).abs() - hy;
            let (mx, my) = (qx.max(0.0), qy.max(0.0));
            let d = (mx * mx + my * my).sqrt() + qx.max(qy).min(0.0) - rr;
            let a = clampf(0.5 - d, 0.0, 1.0);
            let c38 = df_c3(aux, b, 38);
            o = std::array::from_fn(|i| o[i] * a + c38[i] * (1.0 - a));
        }
        let alpha = if in_img { c[3] } else { 1.0 };
        with_a(o, alpha)
    });
}
