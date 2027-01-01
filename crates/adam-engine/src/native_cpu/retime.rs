//! `k_retime`: the Retime node (retime.rs): the two frames around the time, each read where the
//! optical flow (in the mesh buffer) says the pixel comes from, blended by their trust.
use super::filters::{near_patch, one_tile, Patch};
use super::px::*;
use super::warp::{wp_kernel, wp_quant};
use super::Cx;
use crate::Job;
use adam_core::TILE;
use rayon::prelude::*;

/// The weights of `wp_resample` / `wp_column` at width 1 for taps i0..=i1 around q (quantized):
/// normalized, or for the sinc-like filters the remainder of the sum given to the nearest tap.
fn weights(f: u32, q: f32, i0: i32, i1: i32, out: &mut [f32; 8]) {
    let mut tot = 0f32;
    let mut near = i0;
    let mut nd = 1e9f32;
    for i in i0..=i1 {
        let d = i as f32 + 0.5 - q;
        tot += wp_kernel(f, d / 1.0);
        if d.abs() < nd {
            nd = d.abs();
            near = i;
        }
    }
    let sinc_like = f >= 8;
    for (k, i) in (i0..=i1).enumerate().take(8) {
        let mut w = wp_kernel(f, (i as f32 + 0.5 - q) / 1.0);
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

/// `wp_resample` as Retime calls it: the identity's derivatives (a = e = 1, b = d = 0, so no
/// widening and each column read at v itself), edges extended, filter f, at (u, v).
fn resample(t: &TileTable, near: Option<&Patch<V4>>, f: u32, u: f32, v: f32) -> V4 {
    // ratio = d / a = 0: the column position v + 0 × (i + 0.5 − u)
    if f == 0 {
        let i = u.floor();
        let vi = v + 0.0 * (i + 0.5 - u);
        return t.texel(i as i32, vi.floor() as i32);
    }
    let r = if f == 9 { 3.0 } else { 2.0 };
    let span = |p: f32| (((p - 0.5 - r).floor() as i32).wrapping_add(1), (p - 0.5 + r).floor() as i32);
    let ((i0, i1), (j0, j1)) = (span(u), span(v));
    // at most 6 taps (u, v are clamped to the image by the caller)
    if i1 as i64 - i0 as i64 > 7 || j1 as i64 - j0 as i64 > 7 {
        return [0.0; 4];
    }
    // every column is read at v + 0 × (i + 0.5 − u) = v: its weights are the same for all
    let (mut wu, mut wv) = ([0f32; 8], [0f32; 8]);
    weights(f, wp_quant(u), i0, i1, &mut wu);
    weights(f, wp_quant(v), j0, j1, &mut wv);
    // the window (clamped to the image, as `texel` clamps) in the pixels decoded around the job's
    // points, or in one tile inside the image: read from them directly
    let (cw, ch) = (t.w as i32 - 1, t.h as i32 - 1);
    let near = near.filter(|n| n.contains(i0.max(0).min(cw), j0.max(0).min(ch)) && n.contains(i1.max(0).min(cw), j1.max(0).min(ch)));
    let fast = if near.is_some() { None } else { one_tile(t, i0, j0, i1, j1) };
    let read = |x: i32, y: i32| match (near, fast) {
        (Some(n), _) => n.at(x.max(0).min(cw), y.max(0).min(ch)),
        (None, Some((Some(w), ox, oy))) => load(w, (x - ox) as u32, (y - oy) as u32),
        (None, Some((None, _, _))) => [0.0; 4],
        (None, None) => t.texel(x, y),
    };
    let mut acc = [0f32; 4];
    for (k, i) in (i0..=i1).enumerate() {
        let w = wu[k];
        if w == 0.0 {
            continue;
        }
        let mut col = [0f32; 4];
        for (m, jj) in (j0..=j1).enumerate() {
            let wvm = wv[m];
            if wvm != 0.0 {
                let p = read(i, jj);
                for c in 0..4 {
                    col[c] += wvm * p[c];
                }
            }
        }
        for c in 0..4 {
            acc[c] += w * col[c];
        }
    }
    acc
}

/// `rt_flow`: the flow field `field` (0: a → a + 1, 1: back) of the block at geo[fo], bilinear at
/// flow pixel q.
fn rt_flow(geo: &[u32], fo: u32, field: u32, q: [f32; 2]) -> [f32; 2] {
    let w = gx(geo, fo);
    let h = gx(geo, fo + 1);
    let base = fo.wrapping_add(3).wrapping_add(field.wrapping_mul(w).wrapping_mul(h).wrapping_mul(2));
    let x0 = q[0].floor();
    let y0 = q[1].floor();
    let fx = q[0] - x0;
    let fy = q[1] - y0;
    let mut r = [0f32; 2];
    for k in 0..4u32 {
        let xi = (x0 as i32).wrapping_add((k & 1) as i32).max(0).min(w as i32 - 1);
        let yi = (y0 as i32).wrapping_add((k >> 1) as i32).max(0).min(h as i32 - 1);
        let i = base.wrapping_add((yi as u32).wrapping_mul(w).wrapping_add(xi as u32).wrapping_mul(2));
        let wx = if k & 1 == 1 { fx } else { 1.0 - fx };
        let wy = if k >> 1 == 1 { fy } else { 1.0 - fy };
        r[0] += gxf(geo, i) * wx * wy;
        r[1] += gxf(geo, i.wrapping_add(1)) * wx * wy;
    }
    r
}

#[inline]
fn length(a: f32, b: f32) -> f32 {
    (a * a + b * b).sqrt()
}

/// `k_retime` (Retime): aux block at pad2 [motion, t, filter, width, height, pixels per pixel,
/// table A, table B, flow offset in geo]; frames a and a + 1 resampled at the points the flow
/// brings to the pixel (or at the pixel: a cross-fade), weighted by 1 − t and t (and by how well
/// the two flows agree).
pub(super) fn retime_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let geo = cx.geo;
    let o = j.pad2;
    let t = axf(aux, o + 1);
    let flt = ax(aux, o + 2);
    let (iw, ih) = (ax(aux, o + 3), ax(aux, o + 4));
    let s = axf(aux, o + 5);
    let motion = ax(aux, o) == 1;
    let fo = ax(aux, o + 8);
    let ta = TileTable::new(cx, o.wrapping_add(ax(aux, o + 6)), iw, ih);
    let tb = TileTable::new(cx, o.wrapping_add(ax(aux, o + 7)), iw, ih);
    let (fw, fh) = (iw as f32, ih as f32);
    // each pixel's two source points (clamped to the image) and weights, then the frames decoded
    // around the points
    let pts: Vec<([f32; 2], [f32; 2], f32, f32)> = (0..TILE * TILE)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % TILE, i / TILE);
            let p = [(j.tx * TILE + x) as f32 + 0.5, (j.ty * TILE + y) as f32 + 0.5];
            let (mut pa, mut pb) = (p, p);
            let mut wa = 1.0 - t;
            let mut wb = t;
            if motion {
                let k = gxf(geo, fo.wrapping_add(2)) / s;
                let fq = [p[0] / k - 0.5, p[1] / k - 0.5];
                let f0 = rt_flow(geo, fo, 0, fq);
                let f1 = rt_flow(geo, fo, 1, fq);
                pa = [p[0] - t * f0[0] * k, p[1] - t * f0[1] * k];
                pb = [p[0] - (1.0 - t) * f1[0] * k, p[1] - (1.0 - t) * f1[1] * k];
                let ga = rt_flow(geo, fo, 0, [pa[0] / k - 0.5, pa[1] / k - 0.5]);
                let ea = length(pa[0] + t * ga[0] * k - p[0], pa[1] + t * ga[1] * k - p[1]);
                let gb = rt_flow(geo, fo, 1, [pb[0] / k - 0.5, pb[1] / k - 0.5]);
                let eb = length(pb[0] + (1.0 - t) * gb[0] * k - p[0], pb[1] + (1.0 - t) * gb[1] * k - p[1]);
                wa = (1.0 - t) * (-0.5 * ea * ea).exp();
                wb = t * (-0.5 * eb * eb).exp();
                if wa + wb < 1e-4 {
                    wa = 1.0 - t;
                    wb = t;
                }
            }
            ([clampf(pa[0], 0.5, fw - 0.5), clampf(pa[1], 0.5, fh - 0.5)], [clampf(pb[0], 0.5, fw - 0.5), clampf(pb[1], 0.5, fh - 0.5)], wa, wb)
        })
        .collect();
    let near_a = near_patch(&ta, &pts.iter().map(|p| Some(p.0)).collect::<Vec<_>>(), 4);
    let near_b = near_patch(&tb, &pts.iter().map(|p| Some(p.1)).collect::<Vec<_>>(), 4);
    per_pixel(out, |x, y| {
        let (pa, pb, wa, wb) = pts[(y * TILE + x) as usize];
        let ca = resample(&ta, near_a.as_ref(), flt, pa[0], pa[1]);
        let cb = resample(&tb, near_b.as_ref(), flt, pb[0], pb[1]);
        std::array::from_fn(|c| (ca[c] * wa + cb[c] * wb) / (wa + wb))
    });
}
