//! `k_chan_mask`, `k_hshuffle`, `k_merge_layer`, `k_dissolve`: a mask's channel, the classic
//! Shuffle (and Remove), Merge's other layers, the Dissolve.
use super::merge::std_merge;
use super::px::*;
use super::Cx;
use crate::{Job, NONE};

/// The second output tile of the kernels whose output can be float (j.pad2 when p[`k`] > 0.5).
fn float_second(j: &Job, k: usize) -> u32 {
    if j.p[k] > 0.5 {
        j.pad2
    } else {
        NONE
    }
}

/// `k_chan_mask`: the channel p[0] of a mask (0-3, 4 Rec.709 luminance) in all four, from a[0]
/// (float: the pair a[0], a[1] when p[1]).
pub(super) fn chan_mask_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (s0, s1) = (cx.tile(j.a[0]), cx.tile(j.a[1]));
    let fl = j.p[1] > 0.5;
    let k = (j.p[0] + 0.5) as u32;
    per_pixel(out, |x, y| {
        let c = match s0 {
            None => [0.0; 4],
            Some(_) if fl => load_f(s0, s1, x, y),
            Some(t) => load(t, x, y),
        };
        let v = match k {
            0 => c[0],
            1 => c[1],
            2 => c[2],
            4 => c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722,
            _ => c[3],
        };
        [v; 4]
    });
}

/// `hs_pick`: channel `code` of in1 (0-3) or in2 (4-7), 1 for -2, 0 otherwise.
#[inline]
fn hs_pick(code: i32, i1: &V4, i2: &V4) -> f32 {
    match code {
        0..=3 => i1[code as usize],
        4..=7 => i2[code as usize - 4],
        -2 => 1.0,
        _ => 0.0,
    }
}

pub(super) fn hshuffle_second(j: &Job) -> u32 {
    float_second(j, 2)
}

/// `k_hshuffle`: each output channel from in1 (a[0], a[1]; float when p[0]) or in2 (b[0], b[1];
/// float when p[1]) by the codes p[4..8]; float output (out, pad2) when p[2].
pub(super) fn hshuffle_tile(j: &Job, cx: &Cx, out: &mut [u32], out2: Option<&mut [u32]>) {
    let codes: [i32; 4] = std::array::from_fn(|k| j.p[4 + k].round_ties_even() as i32);
    let px = |x: u32, y: u32| -> V4 {
        let i1 = hs_in(cx, j.a[0], j.a[1], j.p[0], x, y);
        let i2 = hs_in(cx, j.b[0], j.b[1], j.p[1], x, y);
        codes.map(|c| hs_pick(c, &i1, &i2))
    };
    if j.p[2] > 0.5 {
        per_pixel_f(out, out2, px)
    } else {
        per_pixel(out, px)
    }
}

pub(super) fn merge_layer_second(j: &Job) -> u32 {
    float_second(j, 6)
}

/// `k_merge_layer`: a layer of A (a[0], a[1]; float when p[4]) merged onto B's (b[0], b[1]; p[5])
/// by mode p[0], the alphas of A's and B's rgba (a[2], b[2]); mix p[1], mask a[3] (inverted by
/// p[2]); float output (out, pad2) when p[6].
pub(super) fn merge_layer_tile(j: &Job, cx: &Cx, out: &mut [u32], out2: Option<&mut [u32]>) {
    let (ra, rb, mt) = (cx.tile(j.a[2]), cx.tile(j.b[2]), cx.tile(j.a[3]));
    let op = j.p[0] as u32;
    let mix_ = clampf(j.p[1], 0.0, 1.0);
    let px = |x: u32, y: u32| -> V4 {
        let la = hs_in(cx, j.a[0], j.a[1], j.p[4], x, y);
        let lb = hs_in(cx, j.b[0], j.b[1], j.p[5], x, y);
        let aa = load_or(ra, x, y, [0.0; 4])[3];
        let ab = load_or(rb, x, y, [0.0; 4])[3];
        let r: V4 = if op != 6 { std::array::from_fn(|c| std_merge(op, la[c], lb[c], aa, ab)) } else { lb };
        let m = mix_ * mask_at(mt, x, y, j.p[2]);
        std::array::from_fn(|c| lb[c] + (r[c] - lb[c]) * m)
    };
    if j.p[6] > 0.5 {
        per_pixel_f(out, out2, px)
    } else {
        per_pixel(out, px)
    }
}

/// `k_dissolve`: input 0 (a[4]) to input 1 (a[5]) by p[0] × the mask b[4] (inverted by p[1]),
/// each input exactly at 0 and 1.
pub(super) fn dissolve_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (at, bt, mt) = (cx.tile(j.a[4]), cx.tile(j.a[5]), cx.tile(j.b[4]));
    let amount = clampf(j.p[0], 0.0, 1.0);
    per_pixel(out, |x, y| {
        let a = load_or(at, x, y, [0.0; 4]);
        let b = load_or(bt, x, y, [0.0; 4]);
        let t = amount * mask_at(mt, x, y, j.p[1]);
        if t <= 0.0 {
            a
        } else if t >= 1.0 {
            b
        } else {
            std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
        }
    });
}
