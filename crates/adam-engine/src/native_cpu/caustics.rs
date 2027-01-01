//! `k_caus_*`: the Caustics node's look (lib.rs caus_look, caustics.rs): band mix, threshold and
//! dispersion, ripple and ground transform in texture space (maps read through tile tables), then
//! the texture laid onto the render.
use super::px::*;
use super::Cx;
use crate::{Job, NONE};
use adam_core::TILE;

/// `std_cubic`: the Cubic filter (Hermite, B = 0, C = 0).
#[inline]
fn std_cubic(d: f32) -> f32 {
    let a = d.abs();
    if a >= 1.0 {
        return 0.0;
    }
    (2.0 * a - 3.0) * a * a + 1.0
}

/// `caus_contrast`: threshold / contrast relative to the bake's reference level; c = [threshold,
/// contrast, reference level, active].
#[inline]
fn caus_contrast(v: V4, c: [f32; 4]) -> V4 {
    if c[3] < 0.5 {
        return v;
    }
    let r = c[2];
    let t = |k: usize| (v[k] / r - c[0]).max(0.0) / (1.0 - c[0]).max(1e-3);
    [r * t(0).powf(c[1]), r * t(1).powf(c[1]), r * t(2).powf(c[1]), v[3]]
}

/// Pixel (x, y) of a tile table as the bits of its halves (`TileTable::texel`, clamped to the
/// image; zeros outside the table or where a tile is missing).
#[inline]
fn texel_bits(t: &TileTable, x: i32, y: i32) -> [u16; 4] {
    let cx = x.max(0).min(t.w as i32 - 1) as u32;
    let cy = y.max(0).min(t.h as i32 - 1) as u32;
    let (tx, ty) = (cx / TILE, cy / TILE);
    let (dx, dy) = (tx as i32 - t.x0, ty as i32 - t.y0);
    if dx < 0 || dy < 0 || dx >= t.nx || dy >= t.ny {
        return [0; 4];
    }
    let Some(words) = t.tiles[(dy * t.nx + dx) as usize] else { return [0; 4] };
    let i = (((cy - ty * TILE) * TILE + cx - tx * TILE) * 2) as usize;
    let (rg, ba) = (words[i], words[i + 1]);
    [rg as u16, (rg >> 16) as u16, ba as u16, (ba >> 16) as u16]
}

/// Every half value as f32, by its bits (a lookup is faster than converting each sample).
fn halves() -> &'static [f32] {
    static T: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    T.get_or_init(|| (0..=u16::MAX).map(|b| half::f16::from_bits(b).to_f32()).collect())
}

#[inline]
fn hf(b: u16) -> f32 {
    half::f16::from_bits(b).to_f32()
}

/// A map's samples as `tab_cubic` reads them: through `caus_contrast` when it is active, its
/// colour then a function of each half value, tabulated once for these settings (the last few
/// kept): the same values for a lookup instead of a `pow`.
struct Sampler<'a> {
    t: TileTable<'a>,
    tab: u32,
    contrast: Option<std::sync::Arc<Vec<f32>>>,
}

impl<'a> Sampler<'a> {
    fn new(cx: &Cx<'a>, tab: u32, w: u32, h: u32, c: [f32; 4]) -> Self {
        let contrast = (c[3] >= 0.5).then(|| contrast_table(c));
        Sampler { t: TileTable::new(cx, tab, w, h), tab, contrast }
    }

    #[inline]
    fn texel(&self, x: i32, y: i32) -> V4 {
        let b = texel_bits(&self.t, x, y);
        let h = halves();
        match &self.contrast {
            Some(k) => [k[b[0] as usize], k[b[1] as usize], k[b[2] as usize], h[b[3] as usize]],
            None => b.map(|v| h[v as usize]),
        }
    }
}

/// `caus_contrast` of every half value for settings c (active), by its bits.
fn contrast_table(c: [f32; 4]) -> std::sync::Arc<Vec<f32>> {
    use rayon::prelude::*;
    type Cache = std::sync::Mutex<Vec<([u32; 4], std::sync::Arc<Vec<f32>>)>>;
    static C: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    let key = c.map(f32::to_bits);
    let cache = C.get_or_init(Default::default);
    if let Some((_, t)) = cache.lock().ok().and_then(|l| l.iter().find(|(k, _)| *k == key).cloned()) {
        return t;
    }
    let t = std::sync::Arc::new((0..=u16::MAX).into_par_iter().map(|b| caus_contrast([hf(b), 0.0, 0.0, 0.0], c)[0]).collect::<Vec<f32>>());
    if let Ok(mut l) = cache.lock() {
        if l.len() >= 8 {
            l.remove(0);
        }
        l.push((key, t.clone()));
    }
    t
}

/// `tab_cubic`: cubic sample of a map at q (pixels, centres at +0.5), the filter widened by fs >= 1;
/// `black`: black outside the image, else its edge repeated; the sampler's contrast on each sample.
fn tab_cubic(s: &Sampler, q: [f32; 2], fs: f32, black: bool) -> V4 {
    if s.tab == NONE {
        return [0.0; 4];
    }
    let f = [q[0] - 0.5, q[1] - 0.5];
    let x0 = (f[0] - fs).floor() as i32 + 1;
    let x1 = ((f[0] + fs).ceil() as i32 - 1).min(x0.saturating_add(1 << 12));
    let y0 = (f[1] - fs).floor() as i32 + 1;
    let y1 = ((f[1] + fs).ceil() as i32 - 1).min(y0.saturating_add(1 << 12));
    let (w, h) = (s.t.w as i32, s.t.h as i32);
    // the column weights, the same for every row
    const NX: usize = 64;
    let mut wxs = [0f32; NX];
    for (k, xi) in (x0..=x1).take(NX).enumerate() {
        wxs[k] = std_cubic((xi as f32 - f[0]) / fs);
    }
    let mut acc = [0f32; 4];
    let mut ws = 0.0f32;
    for yi in y0..=y1 {
        let wy = std_cubic((yi as f32 - f[1]) / fs);
        if wy == 0.0 {
            continue;
        }
        for (k, xi) in (x0..=x1).enumerate() {
            let wx = if k < NX { wxs[k] } else { std_cubic((xi as f32 - f[0]) / fs) };
            let wgt = wx * wy;
            if wgt == 0.0 {
                continue;
            }
            if !black || (xi >= 0 && yi >= 0 && xi < w && yi < h) {
                let v = s.texel(xi, yi);
                for k in 0..4 {
                    acc[k] += v[k] * wgt;
                }
            }
            ws += wgt;
        }
    }
    if ws <= 0.0 {
        return [0.0; 4];
    }
    acc.map(|v| v / ws)
}

/// `k_caus_mix`: the band layers a[0..9], b[0..3] (group × 3 + band) weighted: p[0..12] gain ×
/// tint per group, p[12] fine, p[13] wide, p[14] 2^exposure.
pub(super) fn caus_mix_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let bands: [Option<&[u32]>; 12] = std::array::from_fn(|k| cx.tile(if k < 9 { j.a[k] } else { j.b[k - 9] }));
    let p = &j.p;
    per_pixel(out, |x, y| {
        let band = |k: usize| load_or(bands[k], x, y, [0.0; 4]);
        let mut acc = [0f32; 3];
        for gi in 0..4 {
            let (b0, b1, b2) = (band(gi * 3), band(gi * 3 + 1), band(gi * 3 + 2));
            for c in 0..3 {
                let bands = p[12] * b0[c] + b1[c] + p[13] * b2[c];
                acc[c] += p[gi * 3 + c] * bands;
            }
        }
        [acc[0] * p[14], acc[1] * p[14], acc[2] * p[14], 1.0]
    });
}

/// `in_scaled_box`: is q inside the box (whole pixels) of image [0, wh] scaled by s around c?
fn in_scaled_box(q: [f32; 2], c: [f32; 2], s: f32, wh: [f32; 2]) -> bool {
    let lo = [(c[0] + (0.0 - c[0]) * s).floor(), (c[1] + (0.0 - c[1]) * s).floor()];
    let hi = [(c[0] + (wh[0] - c[0]) * s).ceil(), (c[1] + (wh[1] - c[1]) * s).ceil()];
    q[0] > lo[0] && q[1] > lo[1] && q[0] < hi[0] && q[1] < hi[1]
}

/// `k_caus_disp`: threshold / contrast (p[0..4]) of the map of table pad2 (size pad0 × pad1), then
/// dispersion p[4] around the car p[5], p[6]: red scaled by 1 + d, blue by 1 − d (cubic, edge
/// repeated).
pub(super) fn caus_disp_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let c = [j.p[0], j.p[1], j.p[2], j.p[3]];
    let t = Sampler::new(cx, j.pad2, j.pad0, j.pad1, c);
    let d = j.p[4];
    let ctr = [j.p[5], j.p[6]];
    let wh = [j.pad0 as f32, j.pad1 as f32];
    let (sr, sb) = (1.0 + d, 1.0 - d);
    per_pixel(out, |x, y| {
        let (gx, gy) = (j.tx * TILE + x, j.ty * TILE + y);
        let mut v = t.texel(gx as i32, gy as i32);
        if d != 0.0 {
            let q = [gx as f32 + 0.5, gy as f32 + 0.5];
            v[0] = 0.0;
            v[2] = 0.0;
            if in_scaled_box(q, ctr, sr, wh) {
                let p = [ctr[0] + (q[0] - ctr[0]) / sr, ctr[1] + (q[1] - ctr[1]) / sr];
                v[0] = tab_cubic(&t, p, 1f32.max(1.0 / sr), false)[0];
            }
            if in_scaled_box(q, ctr, sb, wh) {
                let p = [ctr[0] + (q[0] - ctr[0]) / sb, ctr[1] + (q[1] - ctr[1]) / sb];
                v[2] = tab_cubic(&t, p, 1f32.max(1.0 / sb), false)[2];
            }
        }
        [v[0], v[1], v[2], 1.0]
    });
}

/// cos and sin of the angles of `caus_hash` (its low 10 bits), and the radius and height of its
/// next 10 bits, computed once.
type Grads = ([[f32; 2]; 1024], [[f32; 2]; 1024]);

fn gradients() -> &'static Grads {
    static G: std::sync::OnceLock<Grads> = std::sync::OnceLock::new();
    G.get_or_init(|| {
        let ang = std::array::from_fn(|k| {
            let a = k as f32 / 1023.0 * std::f32::consts::TAU;
            [a.cos(), a.sin()]
        });
        let hz = std::array::from_fn(|k| {
            let z = k as f32 / 1023.0 * 2.0 - 1.0;
            [(1.0 - z * z).max(0.0).sqrt(), z]
        });
        (ang, hz)
    })
}

/// `caus_hash`: a unit gradient per lattice point (integer hash).
#[inline]
fn caus_hash(g: &Grads, i: [i32; 3]) -> [f32; 3] {
    let mut h = (i[0] as u32).wrapping_mul(73856093) ^ (i[1] as u32).wrapping_mul(19349663) ^ (i[2] as u32).wrapping_mul(83492791);
    h = (h ^ (h >> 16)).wrapping_mul(0x45d9f3b);
    h = (h ^ (h >> 16)).wrapping_mul(0x45d9f3b);
    h ^= h >> 16;
    let [c, s] = g.0[(h & 1023) as usize];
    let [r, z] = g.1[((h >> 10) & 1023) as usize];
    [r * c, r * s, z]
}

/// The gradients of the 8 corners of the last lattice cell `caus_noise` sampled: neighbouring
/// pixels mostly fall in the same cell, whose hashes are then not computed again.
#[derive(Default)]
struct Cell {
    at: Option<[i32; 3]>,
    g: [[f32; 3]; 8],
}

/// `caus_noise`: 3D gradient noise, quintic interpolation.
fn caus_noise(gr: &Grads, p: [f32; 3], cell: &mut Cell) -> f32 {
    let fl = p.map(f32::floor);
    let i = fl.map(|v| v as i32);
    let f = [p[0] - fl[0], p[1] - fl[1], p[2] - fl[2]];
    let u = f.map(|f| f * f * f * (f * (f * 6.0 - 15.0) + 10.0));
    if cell.at != Some(i) {
        for k in 0..8u32 {
            let o = [(k & 1) as i32, ((k >> 1) & 1) as i32, ((k >> 2) & 1) as i32];
            cell.g[k as usize] = caus_hash(gr, [i[0].wrapping_add(o[0]), i[1].wrapping_add(o[1]), i[2].wrapping_add(o[2])]);
        }
        cell.at = Some(i);
    }
    let mut n = 0.0f32;
    for k in 0..8u32 {
        let o = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
        // mix(1 - u, u, o) for o = 0 or 1: exactly 1 - u or u (u is finite)
        let w: [f32; 3] = std::array::from_fn(|c| if o[c] == 0 { 1.0 - u[c] } else { u[c] });
        let g = cell.g[k as usize];
        let d = [f[0] - o[0] as f32, f[1] - o[1] as f32, f[2] - o[2] as f32];
        n += w[0] * w[1] * w[2] * (g[0] * d[0] + g[1] * d[1] + g[2] * d[2]);
    }
    n
}

fn caus_fbm(gr: &Grads, p: [f32; 3], cells: &mut [Cell; 3]) -> f32 {
    let mut s = 0.0f32;
    let mut a = 0.5f32;
    let mut q = p;
    for cell in cells.iter_mut() {
        s += a * caus_noise(gr, q, cell);
        q = q.map(|v| v * 2.0);
        a *= 0.5;
    }
    s
}

/// `k_caus_ripple`: noise displacement of the map of table pad2 (size pad0 x pad1): p[0]
/// amplitude, p[1] noise size, p[2] seed, p[3] level scale. Bands of rows in parallel, each pixel
/// in order along its row (the noise's cells shared by neighbours).
pub(super) fn caus_ripple_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    use rayon::prelude::*;
    let t = Sampler::new(cx, j.pad2, j.pad0, j.pad1, [0.0; 4]);
    let m = j.p[1].max(1e-3);
    let gr = gradients();
    out.par_chunks_mut((TILE * BAND * 2) as usize).enumerate().for_each(|(b, rows)| {
        let mut cells: [[Cell; 3]; 2] = Default::default();
        for r in 0..BAND {
            let y = b as u32 * BAND + r;
            for x in 0..TILE {
                let q = [(j.tx * TILE + x) as f32 + 0.5, (j.ty * TILE + y) as f32 + 0.5];
                let pn = [q[0] * j.p[3] / m, q[1] * j.p[3] / m];
                let [c0, c1] = &mut cells;
                let du = caus_fbm(gr, [pn[0], pn[1], j.p[2]], c0) * 2.0;
                let dv = caus_fbm(gr, [pn[0], pn[1], j.p[2] + 17.3], c1) * 2.0;
                let off = [du * j.p[0], dv * j.p[0]];
                let v = tab_cubic(&t, [q[0] + off[0], q[1] + off[1]], 1.0, false);
                store(rows, x, r, [v[0], v[1], v[2], 1.0]);
            }
        }
    });
}

/// `k_caus_xform`: the ground transform (cubic, edge repeated) of the texture of table pad2 plus
/// p[0] × the glow of table pad3 (NONE: none), size pad0 × pad1; p[1..7] the inverse matrix and
/// translation, p[7] filter widening, p[8..12] the transformed image's box (black beyond).
pub(super) fn caus_xform_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let td = Sampler::new(cx, j.pad2, j.pad0, j.pad1, [0.0; 4]);
    let tg = Sampler::new(cx, j.pad3, j.pad0, j.pad1, [0.0; 4]);
    let p = &j.p;
    per_pixel(out, |x, y| {
        let q = [(j.tx * TILE + x) as f32 + 0.5, (j.ty * TILE + y) as f32 + 0.5];
        if q[0] < p[8] || q[1] < p[9] || q[0] > p[10] || q[1] > p[11] {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let s = [p[1] * q[0] + p[2] * q[1] + p[5], p[3] * q[0] + p[4] * q[1] + p[6]];
        // source point outside the image: black (the edge is only repeated for filter samples)
        if s[0] < 0.0 || s[1] < 0.0 || s[0] > j.pad0 as f32 || s[1] > j.pad1 as f32 {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let mut v = tab_cubic(&td, s, p[7], false);
        if j.pad3 != NONE {
            let g = tab_cubic(&tg, s, p[7], false);
            v = std::array::from_fn(|k| v[k] + p[0] * g[k]);
        }
        [v[0], v[1], v[2], 1.0]
    });
}

/// `k_caus_final`: the texture laid onto the render: a[4] source, a[0] / a[1] P (float: two
/// slots), a[2] / a[3] diffuse / specular albedo, b[4] mask; aux block at pad2 [table A, table B,
/// width, height, P float, intensity of B]; p[0..15] mode, ground, view, mix (lib.rs).
pub(super) fn caus_final_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let h = |i: u32| ax(aux, o.wrapping_add(i));
    let (ta, tb, tw, th) = (h(0), h(1), h(2), h(3));
    let pfloat = h(4) == 1;
    let kb = f32::from_bits(h(5));
    let (tab_a, tab_b) = (Sampler::new(cx, ta, tw, th, [0.0; 4]), Sampler::new(cx, tb, tw, th, [0.0; 4]));
    let (src_t, p0, p1, dt, st, mt) = (cx.tile(j.a[4]), cx.tile(j.a[0]), cx.tile(j.a[1]), cx.tile(j.a[2]), cx.tile(j.a[3]), cx.tile(j.b[4]));
    let has_p = j.a[0] != NONE;
    let p = &j.p;
    let inv_pi = std::f32::consts::FRAC_1_PI;
    per_pixel(out, |x, y| {
        let src = load_or(src_t, x, y, [0.0; 4]);
        // position (P pass)
        let mut pos = [0f32; 3];
        if has_p {
            if pfloat {
                let v = load_f(p0, p1, x, y);
                pos = [v[0], v[1], v[2]];
            } else {
                let v = load_or(p0, x, y, [0.0; 4]);
                pos = [v[0], v[1], v[2]];
            }
        }
        // position in the texture
        let q = [(j.tx * TILE + x) as f32 + 0.5, (j.ty * TILE + y) as f32 + 0.5];
        let (qt, fs) = if p[0] > 0.5 {
            ([q[0] * p[1], q[1] * p[1]], 1f32.max(p[1]))
        } else {
            ([(pos[0] - p[8]) / (p[9] - p[8]) * tw as f32, (pos[2] - p[10]) / (p[11] - p[10]) * th as f32], 1.0)
        };
        let mut t = tab_cubic(&tab_a, qt, fs, true);
        if tb != NONE {
            let b = tab_cubic(&tab_b, qt, fs, true);
            t = std::array::from_fn(|k| t[k] + kb * b[k]);
        }
        // ground response
        let mut alb = [p[3] * inv_pi, p[4] * inv_pi, p[5] * inv_pi];
        if p[2] < 0.5 {
            let (d, s) = (load_or(dt, x, y, [0.0; 4]), load_or(st, x, y, [0.0; 4]));
            alb = std::array::from_fn(|k| (d[k] + s[k]) * inv_pi);
        } else if p[2] < 1.5 {
            let d = load_or(dt, x, y, [0.0; 4]);
            alb = std::array::from_fn(|k| d[k] * inv_pi);
        }
        // ground mask
        let fm = if has_p && (pos[1] - p[7]).abs() < p[6] && pos[0] > p[8] && pos[0] < p[9] && pos[2] > p[10] && pos[2] < p[11] { 1.0 } else { 0.0 };
        let caus: [f32; 3] = std::array::from_fn(|k| t[k] * alb[k] * fm);
        let mut res = [src[0] + caus[0], src[1] + caus[1], src[2] + caus[2], src[3]];
        if p[12] > 1.5 {
            // "Texture" view: the baked map itself (with the look), without albedo or ground mask
            res = [t[0], t[1], t[2], 1.0];
        } else if p[12] > 0.5 {
            res = [caus[0], caus[1], caus[2], fm];
        }
        let m = p[13] * mask_at(mt, x, y, p[14]);
        std::array::from_fn(|k| src[k] + (res[k] - src[k]) * m)
    });
}
