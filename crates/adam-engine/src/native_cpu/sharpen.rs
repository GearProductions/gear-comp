//! `k_sharpen`.
use super::px::*;
use super::Cx;
use crate::Job;

/// `k_sharpen`: src (a[4]) + amount × (src − its blur a[5]) on the chosen channels, mask b[4].
pub(super) fn sharpen_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (st, bt, mt) = (cx.tile(j.a[4]), cx.tile(j.a[5]), cx.tile(j.b[4]));
    let on = [j.p[1] > 0.5, j.p[2] > 0.5, j.p[3] > 0.5, j.p[4] > 0.5];
    let mix_ = clampf(j.p[5], 0.0, 1.0);
    per_pixel(out, |x, y| {
        let src = load_or(st, x, y, [0.0; 4]);
        let bl = load_or(bt, x, y, src);
        let o: V4 = std::array::from_fn(|c| if on[c] { src[c] + j.p[0] * (src[c] - bl[c]) } else { src[c] });
        let m = mix_ * mask_at(mt, x, y, j.p[6]);
        if m >= 1.0 {
            o
        } else if m <= 0.0 {
            src
        } else {
            std::array::from_fn(|c| src[c] + (o[c] - src[c]) * m)
        }
    });
}
