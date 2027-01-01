//! `k_premult`: Premult and Unpremult, half or float layers (a kernel with a second output tile).
use super::px::*;
use super::Cx;
use crate::{Job, NONE};

/// The second output tile: j.pad2 when the layer is float (p[1]), none otherwise.
pub(super) fn premult_second(j: &Job) -> u32 {
    if j.p[1] > 0.5 {
        j.pad2
    } else {
        NONE
    }
}

/// `k_premult`: the input (a[4], float: the pair a[4], a[5]) times the alpha of b[4] (1 − it
/// with p[3]), or divided by it (p[0], where it is not 0), on the first p[2] channels.
pub(super) fn premult_tile(j: &Job, cx: &Cx, out: &mut [u32], out2: Option<&mut [u32]>) {
    let fl = j.p[1] > 0.5;
    let (s0, s1, mt) = (cx.tile(j.a[4]), cx.tile(j.a[5]), cx.tile(j.b[4]));
    let px = |x: u32, y: u32| -> V4 {
        let v = match s0 {
            None => [0.0; 4],
            Some(t) if fl => load_f(Some(t), s1, x, y),
            Some(t) => load(t, x, y),
        };
        let mut a = load_or(mt, x, y, [0.0; 4])[3];
        if j.p[3] > 0.5 {
            a = 1.0 - a;
        }
        let mut r = v.map(|c| c * a);
        if j.p[0] > 0.5 {
            r = if a != 0.0 { v.map(|c| c / a) } else { v };
        }
        std::array::from_fn(|c| if (c as f32) < j.p[2] - 0.5 { r[c] } else { v[c] })
    };
    if fl {
        per_pixel_f(out, out2, px)
    } else {
        per_pixel(out, px)
    }
}
