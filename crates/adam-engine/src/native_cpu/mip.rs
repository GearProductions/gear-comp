//! `k_mip`: the mip levels.
use super::px::*;
use super::Cx;
use crate::Job;
use adam_core::TILE;

/// `k_mip`: 2 × 2 average of the four child tiles (a[0..4]), clamped to the child level w × h.
pub(super) fn mip_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let kids: [Option<&[u32]>; 4] = std::array::from_fn(|k| cx.tile(j.a[k]));
    let child = |sx: i32, sy: i32| -> V4 {
        let cx = sx.max(0).min(j.w as i32 - 1) as u32;
        let cy = sy.max(0).min(j.h as i32 - 1) as u32;
        let (ttx, tty) = (cx / TILE, cy / TILE);
        let (dx, dy) = (ttx.wrapping_sub(j.tx * 2), tty.wrapping_sub(j.ty * 2));
        if dx > 1 || dy > 1 {
            return [0.0; 4];
        }
        load_or(kids[(dy * 2 + dx) as usize], cx - ttx * TILE, cy - tty * TILE, [0.0; 4])
    };
    per_pixel(out, |x, y| {
        let sx = ((j.tx * TILE + x) * 2) as i32;
        let sy = ((j.ty * TILE + y) * 2) as i32;
        let (a, b, c, d) = (child(sx, sy), child(sx + 1, sy), child(sx, sy + 1), child(sx + 1, sy + 1));
        std::array::from_fn(|i| (a[i] + b[i] + c[i] + d[i]) * 0.25)
    });
}
