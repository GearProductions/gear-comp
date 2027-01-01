//! `k_stmap`, `k_lens`: the STMap and LensDistortion nodes (stmap.rs, lens.rs), and `gw_sample`,
//! the filtered read of the distortions (GridWarp's too).
use super::filters::{near_patch, one_tile, Patch};
use super::px::*;
use super::warp::wp_kernel;
use super::Cx;
use crate::{Job, NONE};
use adam_core::TILE;
use rayon::prelude::*;

/// `wp_texel` without clamping: black outside the image.
#[inline]
pub(super) fn texel0(t: &TileTable, x: i32, y: i32) -> V4 {
    if x < 0 || y < 0 || x >= t.w as i32 || y >= t.h as i32 {
        return [0.0; 4];
    }
    t.texel(x, y)
}

/// `gw_sample`: the image of table `t` at p (level pixels, centres at +0.5) through filter f
/// (0 nearest), normalized by the weights' sum, black outside the image.
pub(super) fn gw_sample(t: &TileTable, near: Option<&Patch<V4>>, f: u32, p: [f32; 2]) -> V4 {
    if f == 0 {
        return texel0(t, p[0].floor() as i32, p[1].floor() as i32);
    }
    let r = if f == 9 { 3.0 } else { 2.0 };
    let x0 = ((p[0] - 0.5 - r).floor() as i32).wrapping_add(1);
    let x1 = (p[0] - 0.5 + r).floor() as i32;
    let y0 = ((p[1] - 0.5 - r).floor() as i32).wrapping_add(1);
    let y1 = (p[1] - 0.5 + r).floor() as i32;
    // the window is at most 6 taps wide; beyond i32's range (a position far outside the image) the
    // conversions saturate and every tap is outside the image: black, as the kernel's sums give
    if x1 as i64 - x0 as i64 > 6 || y1 as i64 - y0 as i64 > 6 {
        return [0.0; 4];
    }
    let mut wx = [0f32; 8];
    for (k, xx) in (x0..=x1).enumerate() {
        wx[k] = wp_kernel(f, xx as f32 + 0.5 - p[0]);
    }
    // the window in the pixels decoded around the job's points, or in one tile inside the image:
    // read from them directly
    let near = near.filter(|n| n.contains(x0.max(0), y0.max(0)) && n.contains(x1.min(t.w as i32 - 1), y1.min(t.h as i32 - 1)));
    let fast = if near.is_some() { None } else { one_tile(t, x0, y0, x1, y1) };
    let read = |xx: i32, yy: i32| match (near, fast) {
        (Some(n), _) => n.at(xx, yy),
        (None, Some((Some(w), ox, oy))) => load(w, (xx - ox) as u32, (yy - oy) as u32),
        (None, Some((None, _, _))) => [0.0; 4],
        (None, None) => t.texel(xx, yy),
    };
    let mut acc = [0f32; 4];
    let mut ws = 0f32;
    for yy in y0..=y1 {
        let wy = wp_kernel(f, yy as f32 + 0.5 - p[1]);
        if wy == 0.0 {
            continue;
        }
        for (k, xx) in (x0..=x1).enumerate() {
            let wx = wx[k];
            if wx == 0.0 {
                continue;
            }
            ws += wx * wy;
            if xx >= 0 && yy >= 0 && xx < t.w as i32 && yy < t.h as i32 {
                let v = read(xx, yy);
                let w = wx * wy;
                for c in 0..4 {
                    acc[c] += w * v[c];
                }
            }
        }
    }
    if ws != 0.0 {
        acc.map(|v| v / ws)
    } else {
        acc
    }
}

/// `k_stmap` (STMap): each pixel reads the input (tile table at pad2 + header 11, its size at 12,
/// 13) where the STMap (a[0], a[1]; float when header 1) points; the input at the same place a[4]
/// for the mix, mask b[4].
pub(super) fn stmap_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let a = |k: u32| ax(aux, o + k);
    let f = |k: u32| axf(aux, o + k);
    let (sw, sh) = (a(12), a(13));
    let t = TileTable::new(cx, o.wrapping_add(a(11)), sw, sh);
    let base_t = cx.tile(j.a[4]);
    let mask_t = cx.tile(j.b[4]);
    let has_map = a(0) == 1;
    let float = a(1) == 1;
    let (ui, vi) = (a(2).min(3) as usize, a(3).min(3) as usize);
    let flip = a(4) == 1;
    let filter = a(5);
    let inv = if a(6) == 1 { 1.0 } else { 0.0 };
    let (mix_, su, sv, s) = (f(7), f(8), f(9), f(10));
    // each pixel's source position (None: black), then the input decoded around them
    let pos: Vec<Option<[f32; 2]>> = if has_map {
        (0..TILE * TILE)
            .into_par_iter()
            .map(|i| {
                let raw = ex_layer(cx, j.a[0], j.a[1], float, i % TILE, i / TILE);
                let u = raw[ui];
                let mut v = raw[vi];
                if flip {
                    v = 1.0 - v;
                }
                (u.abs() < 1e30 && v.abs() < 1e30 && j.a[0] != NONE).then(|| [u * su / s, v * sv / s])
            })
            .collect()
    } else {
        Vec::new()
    };
    let near = near_patch(&t, &pos, 4);
    per_pixel(out, |x, y| {
        let mut base = [0.0; 4];
        if j.tx * TILE + x < sw && j.ty * TILE + y < sh {
            base = load_or(base_t, x, y, [0.0; 4]);
        }
        let mut res = [0.0; 4];
        if has_map {
            if let Some(p) = pos[(y * TILE + x) as usize] {
                res = gw_sample(&t, near.as_ref(), filter, p);
            }
        } else {
            res = base;
        }
        let m = mix_ * mask_at(mask_t, x, y, inv);
        std::array::from_fn(|c| base[c] + (res[c] - base[c]) * m)
    });
}

/// The lens model of a LensDistortion block (`ln_forward`): 0 Brown-Conrady, 1 fisheye, 2 division.
struct Lens {
    model: u32,
    k: [f32; 4],
    p: [f32; 2],
}

impl Lens {
    /// `ln_forward`.
    fn forward(&self, v: [f32; 2]) -> [f32; 2] {
        let [k1, k2, k3, k4] = self.k;
        let (x, y) = (v[0], v[1]);
        let r2 = x * x + y * y;
        if self.model == 1 {
            let r = r2.sqrt();
            if r < 1e-8 {
                return v;
            }
            let t = r.atan();
            let t2 = t * t;
            let td = t * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))));
            let s = td / r;
            return [x * s, y * s];
        }
        if self.model == 2 {
            let s = 1.0 / (1.0 + r2 * (k1 + r2 * k2));
            return [x * s, y * s];
        }
        let [p1, p2] = self.p;
        let rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
        [x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x), y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y]
    }
}

/// Only the direct direction is computed here (header 1 = 0, no Newton steps) and not the fisheye
/// model: the 12 Newton steps are only arithmetic, where lavapipe's 8 lanes per instruction are
/// faster (0.7× in Rust with them); and lavapipe's `atan` is a polynomial (about 2e-5 off near
/// 0), which moves the fisheye's positions by up to 1e-2 pixel from Rust's.
pub(super) fn lens_accepts(jobs: &[Job], aux: &[u32]) -> bool {
    jobs.iter().all(|j| ax(aux, j.pad2) != 1 && ax(aux, j.pad2 + 1) == 0)
}

/// `k_lens` (LensDistortion): each pixel's normalized position through the model (header 1: its
/// inverse by 12 Newton steps), read from the input's table (header 18; size 19, 20; filter 2);
/// the input at the same place a[4] for the mix, mask b[4].
pub(super) fn lens_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let a = |k: u32| ax(aux, o + k);
    let f = |k: u32| axf(aux, o + k);
    let lens = Lens { model: a(0), k: [f(4), f(5), f(6), f(7)], p: [f(8), f(9)] };
    let inverse = a(1) != 0;
    let t = TileTable::new(cx, o.wrapping_add(a(18)), a(19), a(20));
    let filter = a(2);
    let s = f(16);
    let n = [f(10), f(11)];
    let c = [f(12), f(13)];
    let zoom = f(15);
    let base_t = cx.tile(j.a[4]);
    let mask_t = cx.tile(j.b[4]);
    let inv = if a(3) == 1 { 1.0 } else { 0.0 };
    let mix_ = f(17);
    // each pixel's source position (None: black), then the input decoded around them
    let pos: Vec<Option<[f32; 2]>> = (0..TILE * TILE)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % TILE, i / TILE);
            let p = [((j.tx * TILE + x) as f32 + 0.5) * s, ((j.ty * TILE + y) as f32 + 0.5) * s];
            let q = [(p[0] - c[0]) / n[0] / zoom, (p[1] - c[1]) / n[1] / zoom];
            let mut sn = q;
            let mut ok = true;
            if !inverse {
                sn = lens.forward(q);
            } else {
                let e = 1e-3f32;
                for _ in 0..12 {
                    let fq = lens.forward(sn);
                    let rr = [fq[0] - q[0], fq[1] - q[1]];
                    let fx1 = lens.forward([sn[0] + e, sn[1] + 0.0]);
                    let fx0 = lens.forward([sn[0] - e, sn[1] - 0.0]);
                    let fy1 = lens.forward([sn[0] + 0.0, sn[1] + e]);
                    let fy0 = lens.forward([sn[0] - 0.0, sn[1] - e]);
                    let a = (fx1[0] - fx0[0]) / (2.0 * e);
                    let cc = (fx1[1] - fx0[1]) / (2.0 * e);
                    let b = (fy1[0] - fy0[0]) / (2.0 * e);
                    let d = (fy1[1] - fy0[1]) / (2.0 * e);
                    let det = a * d - b * cc;
                    if det.abs() < 1e-12 || !(det.abs() < 1e30) {
                        ok = false;
                        break;
                    }
                    sn = [sn[0] - (d * rr[0] - b * rr[1]) / det, sn[1] - (-cc * rr[0] + a * rr[1]) / det];
                }
                if ok {
                    let fq = lens.forward(sn);
                    let (dx, dy) = (fq[0] - q[0], fq[1] - q[1]);
                    ok = (dx * dx + dy * dy).sqrt() < 1e-3;
                }
            }
            ok = ok && sn[0].abs() < 1e30 && sn[1].abs() < 1e30;
            ok.then(|| [(c[0] + sn[0] * n[0]) / s, (c[1] + sn[1] * n[1]) / s])
        })
        .collect();
    let near = near_patch(&t, &pos, 4);
    per_pixel(out, |x, y| {
        let res = pos[(y * TILE + x) as usize].map_or([0.0; 4], |p| gw_sample(&t, near.as_ref(), filter, p));
        let base = load_or(base_t, x, y, [0.0; 4]);
        let m = mix_ * mask_at(mask_t, x, y, inv);
        std::array::from_fn(|k| base[k] + (res[k] - base[k]) * m)
    });
}

/// One triangle of a GridWarp layer: destination vertex a, edges v0, v1, source vertices o0..o2.
#[derive(Clone, Copy)]
struct Tri {
    a: [f32; 2],
    v0: [f32; 2],
    v1: [f32; 2],
    o: [[f32; 2]; 3],
}

/// `gw_layer`: the source point of the last of the tile's triangles (a list of `count` indices at
/// pad2 + bin) that holds p, the layer's image read there; None when none holds it.
struct GwLayer<'a> {
    tris: Vec<Tri>,
    t: TileTable<'a>,
}

impl<'a> GwLayer<'a> {
    fn new(cx: &Cx<'a>, o: u32, l: u32, bin: u32, count: u32) -> Self {
        let aux = cx.aux;
        let base = o.wrapping_add(ax(aux, o + 7 + 4 * l));
        let t = TileTable::new(cx, o.wrapping_add(ax(aux, o + 8 + 4 * l)), ax(aux, o + 9 + 4 * l), ax(aux, o + 10 + 4 * l));
        // (a list longer than the aux data would read beyond it)
        let n = count.min(aux.len() as u32);
        let tris = (0..n)
            .map(|k| {
                let t = base.wrapping_add(ax(aux, o.wrapping_add(bin).wrapping_add(k)).wrapping_mul(12));
                let v = |i: u32| [axf(aux, t.wrapping_add(i)), axf(aux, t.wrapping_add(i + 1))];
                let a = v(0);
                let (p1, p2) = (v(2), v(4));
                Tri { a, v0: [p1[0] - a[0], p1[1] - a[1]], v1: [p2[0] - a[0], p2[1] - a[1]], o: [v(6), v(8), v(10)] }
            })
            .collect();
        Self { tris, t }
    }

    fn at(&self, f: u32, p: [f32; 2]) -> Option<V4> {
        // the last triangle holding p wins: the first from the end
        for tr in self.tris.iter().rev() {
            let (v0, v1) = (tr.v0, tr.v1);
            let den = v0[0] * v1[1] - v0[1] * v1[0];
            if den.abs() < 1e-12 {
                continue;
            }
            let q = [p[0] - tr.a[0], p[1] - tr.a[1]];
            let l1 = (q[0] * v1[1] - q[1] * v1[0]) / den;
            let l2 = (v0[0] * q[1] - v0[1] * q[0]) / den;
            if l1 >= -1e-6 && l2 >= -1e-6 && l1 + l2 <= 1.0 + 1e-6 {
                let [o0, o1, o2] = tr.o;
                let src = [o0[0] + l1 * (o1[0] - o0[0]) + l2 * (o2[0] - o0[0]), o0[1] + l1 * (o1[1] - o0[1]) + l2 * (o2[1] - o0[1])];
                return Some(gw_sample(&self.t, None, f, src));
            }
        }
        None
    }
}

/// `k_gridwarp` (GridWarp): one layer warped (or two morphed) by the triangles of the tile's bins
/// (a[0], a[1]: layer 0's list start and count; a[2], a[3]: layer 1's), over the background a[5],
/// mixed with the input a[4], mask b[4].
pub(super) fn gridwarp_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let f = ax(aux, o);
    let nl = ax(aux, o + 1);
    let bgmix = clampf(axf(aux, o + 3), 0.0, 1.0);
    let mm = clampf(axf(aux, o + 4), 0.0, 1.0);
    let mixv = clampf(axf(aux, o + 5), 0.0, 1.0);
    let minv = ax(aux, o + 6) as f32;
    let has_bg = ax(aux, o + 2) == 1;
    let (src_t, bg_t, mask_t) = (cx.tile(j.a[4]), cx.tile(j.a[5]), cx.tile(j.b[4]));
    let la = (nl == 1 || nl == 2).then(|| GwLayer::new(cx, o, 0, j.a[0], j.a[1]));
    let lb = (nl == 2).then(|| GwLayer::new(cx, o, 1, j.a[2], j.a[3]));
    per_pixel(out, |x, y| {
        let p = [(j.tx * TILE + x) as f32 + 0.5, (j.ty * TILE + y) as f32 + 0.5];
        let src = load_or(src_t, x, y, [0.0; 4]);
        let bg = if has_bg { load_or(bg_t, x, y, [0.0; 4]) } else { [0.0; 4] };
        let mut res = bg;
        if let Some(la) = &la {
            let a = la.at(f, p);
            match &lb {
                None => {
                    if let Some(a) = a {
                        res = mix4(a, bg, bgmix);
                    }
                }
                Some(lb) => {
                    let b = lb.at(f, p);
                    if a.is_some() || b.is_some() {
                        let c = match (a, b) {
                            (Some(a), Some(b)) => mix4(a, b, mm),
                            (None, Some(b)) => b,
                            (a, None) => a.unwrap_or([0.0; 4]),
                        };
                        res = mix4(c, bg, bgmix);
                    }
                }
            }
        }
        let m = mixv * mask_at(mask_t, x, y, minv);
        mix4(src, res, m)
    });
}
