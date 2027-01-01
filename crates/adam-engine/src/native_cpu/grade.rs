//! `k_grade`, `k_ngrade`: the Grade nodes.
use super::color::{mask_of, per_lanes, px_of, L};
use super::px::*;
use super::vmath;
use super::Cx;
use crate::Job;

/// `op_gamma` per value: power between 0 and 1 (`vmath::pow`: exp2(y × log2 x) as lavapipe
/// computes it), slope 1/gamma above 1, negatives unchanged.
#[inline]
pub(super) fn op_gamma(v: f32, inv: f32) -> f32 {
    if v > 1.0 {
        1.0 + (v - 1.0) * inv
    } else if v > 0.0 {
        vmath::pow(clampf(v, 0.0, 1.0), inv)
    } else {
        v
    }
}

/// `op_gamma` without a branch or a call (`vmath::pow`, as lavapipe computes it): in a loop over
/// a few pixels the compiler makes it SIMD.
#[inline(always)]
fn op_gamma_v(v: f32, inv: f32) -> f32 {
    let pw = vmath::pow(clampf(v, 0.0, 1.0), inv);
    let r = if v > 0.0 { pw } else { v };
    if v > 1.0 {
        1.0 + (v - 1.0) * inv
    } else {
        r
    }
}

/// `k_grade`: blackpoint, whitepoint, lift, gain, multiply, offset (p[0..6]), gamma p[6], mix
/// p[7], mask b[4] inverted by p[8]; alpha kept. L pixels at a time (`per_lanes`).
pub(super) fn grade_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let p = &j.p;
    let gamma = p[6].max(1e-4);
    let a = p[4] * (p[3] - p[2]) / (p[1] - p[0]).max(1e-6);
    let b = p[5] + p[2] - a * p[0];
    let inv = 1.0 / gamma;
    let mix_ = clampf(p[7], 0.0, 1.0);
    per_lanes(out, [cx.tile(j.a[4]), cx.tile(j.b[4])], |x0, _, [src, mask]| {
        let c: [V4; L] = std::array::from_fn(|i| px_of(src, x0 + i as u32, [0.0; 4]));
        let k: [f32; L] = std::array::from_fn(|i| mix_ * mask_of(mask, x0 + i as u32, p[8]));
        let mut o = c;
        for ch in 0..3 {
            let g: [f32; L] = std::array::from_fn(|i| op_gamma_v(a * c[i][ch] + b, inv));
            for i in 0..L {
                o[i][ch] = mix1(c[i][ch], g[i], k[i]);
            }
        }
        o
    });
}

/// `k_ngrade` (classic Grade): per channel settings in aux at pad2 (blackpoint, whitepoint,
/// lift, gain, multiply, offset, gamma; rgba each), p[0] mix, p[1] invert mask, p[2] flags
/// (1 reverse, 2 black clamp, 4 white clamp, 8 unpremult, 16 alpha too), mask b[4].
pub(super) fn ngrade_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let (st, mt) = (cx.tile(j.a[4]), cx.tile(j.b[4]));
    let ng = |k: u32| -> V4 { std::array::from_fn(|c| axf(aux, j.pad2 + 4 * k + c as u32)) };
    let (bp, wp, lift, gain, mult, off, gamma) = (ng(0), ng(1), ng(2), ng(3), ng(4), ng(5), ng(6));
    let flags = (j.p[2] + 0.5) as u32;
    let (reverse, black, white, unpremult, alpha) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0, flags & 8 != 0, flags & 16 != 0);
    let mut ca = [0f32; 4];
    let mut cb = [0f32; 4];
    let mut g = [0f32; 4];
    for c in 0..4 {
        let d = wp[c] - bp[c];
        ca[c] = mult[c] * (gain[c] - lift[c]) / if d.abs() < 1e-6 { 1e-6 } else { d };
        cb[c] = off[c] + lift[c] - ca[c] * bp[c];
        g[c] = gamma[c].max(1e-4);
    }
    let inv: V4 = std::array::from_fn(|c| 1.0 / g[c]);
    let mix_ = clampf(j.p[0], 0.0, 1.0);
    per_pixel(out, |x, y| {
        let src = load_or(st, x, y, [0.0; 4]);
        let a0 = src[3];
        let mut xv = src;
        if unpremult && a0 > 0.0 {
            xv = [src[0] / a0, src[1] / a0, src[2] / a0, src[3]];
        }
        let mut v: V4 = std::array::from_fn(|c| {
            if reverse {
                // op_gamma4_inv: the power by gamma, slope gamma above 1
                (op_gamma(xv[c], g[c]) - cb[c]) / ca[c]
            } else {
                op_gamma(ca[c] * xv[c] + cb[c], inv[c])
            }
        });
        if black {
            v = v.map(|e| e.max(0.0));
        }
        if white {
            v = v.map(|e| e.min(1.0));
        }
        if unpremult {
            v = [v[0] * a0, v[1] * a0, v[2] * a0, v[3]];
        }
        let o = [v[0], v[1], v[2], if alpha { v[3] } else { src[3] }];
        mix4(src, o, mix_ * mask_at(mt, x, y, j.p[1]))
    });
}
