//! `k_keyer`, `k_chromakey`: the Keyer and the Chroma Keyer.
use super::px::*;
use super::Cx;
use crate::chromakey::curve as ck_curve;
use crate::Job;

/// `ky_value`: what operation `op` keys on.
#[inline]
fn ky_value(op: u32, c: &V4) -> f32 {
    match op {
        1 => c[0],
        2 => c[1],
        3 => c[2],
        4 => c[3],
        5 => {
            let mx = c[0].max(c[1]).max(c[2]);
            let mn = c[0].min(c[1]).min(c[2]);
            if mx > 0.0 {
                (mx - mn) / mx
            } else {
                0.0
            }
        }
        6 => c[0].max(c[1]).max(c[2]),
        7 => c[0].min(c[1]).min(c[2]),
        8 => c[1] - c[0].max(c[2]),
        9 => c[2] - c[0].max(c[1]),
        _ => 0.2722287 * c[0] + 0.6740818 * c[1] + 0.0536895 * c[2],
    }
}

/// `k_keyer`: the key of operation p[0] over the range p[1..5] (inverted by p[5]) as alpha,
/// premultiplied or alone (p[6]); mix p[7], mask b[4] (inverted by p[8]).
pub(super) fn keyer_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (st, mt) = (cx.tile(j.a[4]), cx.tile(j.b[4]));
    let op = (j.p[0] + 0.5) as u32;
    let (ra, rb, rc, rd) = (j.p[1], j.p[2], j.p[3], j.p[4]);
    let omode = (j.p[6] + 0.5) as u32;
    let mix_ = clampf(j.p[7], 0.0, 1.0);
    per_pixel(out, |x, y| {
        let src = load_or(st, x, y, [0.0; 4]);
        let v = ky_value(op, &src);
        let mut k = 0.0;
        // (a NaN fails every comparison: no key)
        if !(v >= ra) {
            k = 0.0;
        } else if v < rb {
            k = (v - ra) / (rb - ra);
        } else if v <= rc || rd <= rc {
            k = 1.0;
        } else if v < rd {
            k = (rd - v) / (rd - rc);
        }
        if j.p[5] > 0.5 {
            k = 1.0 - k;
        }
        let o = match omode {
            1 => [src[0] * k, src[1] * k, src[2] * k, k],
            2 => [k; 4],
            _ => [src[0], src[1], src[2], k],
        };
        let m = mix_ * mask_at(mt, x, y, j.p[8]);
        if m >= 1.0 {
            o
        } else if m <= 0.0 {
            src
        } else {
            std::array::from_fn(|c| src[c] + (o[c] - src[c]) * m)
        }
    });
}

#[inline]
fn max3(v: [f32; 3]) -> f32 {
    v[0].max(v[1].max(v[2]))
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `k_chromakey`: the Chroma Keyer (ChromaKeyParams::pixel). Its settings at aux[pad2]
/// (ChromaKeyParams::words: 17 f32 then 10 flags); a[4] source, a[5] plate, a[6] inside mask,
/// a[7] exclusion.
pub(super) fn chromakey_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let f = |i: u32| axf(aux, o + i);
    let u = |i: u32| ax(aux, o + i);
    let (st, pt, it, gt) = (cx.tile(j.a[4]), cx.tile(j.a[5]), cx.tile(j.a[6]), cx.tile(j.a[7]));
    let screen = [f(0), f(1), f(2)];
    let plate = u(22) == 1;
    let gain = f(3);
    let wa = [f(4), f(5), f(6)];
    let chroma = f(7);
    let wd = [f(8), f(9), f(10)];
    let (wp, bp) = (f(11), f(16));
    let rep_col = [f(12), f(13), f(14)];
    let rep_amount = f(15);
    let (src_inside, rep, add_in, premult, view) = (u(17) == 1, u(18), u(19) == 1, u(20) == 1, u(21));
    let (has_in, has_gb, inv_in, inv_gb) = (u(23) == 1, u(24) == 1, u(25) == 1, u(26) == 1);
    per_pixel(out, |x, y| {
        let src = load_or(st, x, y, [0.0; 4]);
        let c = [src[0], src[1], src[2]];
        let mut s = screen;
        if plate {
            let p = load_or(pt, x, y, [s[0], s[1], s[2], 1.0]);
            s = [p[0], p[1], p[2]];
        }
        let m = 0.333 * (s[0] + s[1] + s[2]);
        let sg = s.map(|v| m + (v - m) / gain);
        let da = dot3(wa, sg);
        let dd = dot3(wd, sg);
        let ka = if da.abs() < 1e-12 { 0.0 } else { (gain * dot3(wa, c) / da).max(0.0) };
        let kd = if dd.abs() < 1e-12 { 0.0 } else { (gain * dot3(wd, c) / dd).max(0.0) };
        let fc: [f32; 3] = std::array::from_fn(|i| (c[i] - kd * s[i]).max(0.0));
        let sc = c[0] + c[1] + c[2];
        let ss = s[0] + s[1] + s[2];
        let mut e = 0.0;
        if sc > 1e-12 && ss > 1e-12 {
            e = 0.666 * max3(std::array::from_fn(|i| (c[i] / sc - s[i] / ss).abs()));
        }
        let k2 = (ka - chroma * e).max(0.0);
        let mut a0 = clampf((1.0 - k2).max(max3(std::array::from_fn(|i| (c[i] - k2 * s[i]).max(0.0)))), 0.0, 1.0);
        if src_inside {
            a0 = 1.0 - (1.0 - a0) * (1.0 - clampf(src[3], 0.0, 1.0));
        }
        let mut ins = 0.0;
        if has_in {
            ins = clampf(load_or(it, x, y, [0.0; 4])[3], 0.0, 1.0);
            if inv_in {
                ins = 1.0 - ins;
            }
            a0 = 1.0 - (1.0 - a0) * (1.0 - ins);
        }
        let mut a = a0;
        if wp < 1.0 || bp > 0.0 {
            let x = (a0 - bp) / (wp - bp).max(1e-6);
            a = if x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else {
                clampf(a0 - bp + (1.0 - wp + bp) * ck_curve(x), 0.0, 1.0)
            };
        }
        let mut gb = 0.0;
        if has_gb {
            gb = clampf(load_or(gt, x, y, [0.0; 4])[3], 0.0, 1.0);
            if inv_gb {
                gb = 1.0 - gb;
            }
        }
        a *= 1.0 - gb;
        if view == 1 {
            return [c[0], c[1], c[2], a];
        }
        if view == 2 {
            return [a; 4];
        }
        if view == 3 {
            // status: black transparent, white opaque, grey partial; blue inside, red excluded
            let mut stc = [0.5f32; 3];
            if a <= 0.002 {
                stc = [0.0; 3];
            } else if a >= 0.998 {
                stc = [1.0; 3];
            }
            if ins > 0.002 {
                let b = [0.15, 0.35, 1.0];
                stc = std::array::from_fn(|i| mix1(stc[i], b[i], 0.6 * ins));
            }
            if gb > 0.002 {
                let r = [0.6, 0.05, 0.05];
                stc = std::array::from_fn(|i| mix1(stc[i], r[i], gb));
            }
            return [stc[0], stc[1], stc[2], 1.0];
        }
        let mut outc = fc;
        if rep > 0 {
            let t = 1.0 - (1.0 - 2.0 * a).abs();
            let mut uu = 1.0 - (1.0 - t).max(0.0).sqrt();
            if rep == 1 {
                uu = 1.0 - (1.0 - t) * (1.0 - t);
            } else if rep == 2 {
                uu = t;
            }
            if add_in {
                uu += (1.0 - uu) * (a - a0).max(0.0);
            }
            outc = std::array::from_fn(|i| outc[i] + rep_amount * uu * rep_col[i]);
        }
        if premult {
            outc = outc.map(|v| v * a);
        }
        [outc[0], outc[1], outc[2], a]
    });
}
