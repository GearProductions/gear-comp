//! `k_raw`: the development of a RAW (raw.rs) from its quads: one quad is one pixel, or at
//! full resolution the quad the pixel is in.
use super::px::*;
use super::Cx;
use crate::{Job, NONE};
use adam_core::TILE;

/// `rw_final`: clipped at 0, through the 3 × 3 matrix p[6..15] (gain included).
#[inline]
fn rw_final(p: &[f32; 16], rgb: [f32; 3]) -> V4 {
    let c = rgb.map(|v| v.max(0.0));
    [p[6] * c[0] + p[7] * c[1] + p[8] * c[2], p[9] * c[0] + p[10] * c[1] + p[11] * c[2], p[12] * c[0] + p[13] * c[1] + p[14] * c[2], 1.0]
}

/// `k_raw`: p [wb R, G, B, clip, -, mode, 3 × 3 matrix (× gain)]. The quads of a[0], b[0]: mode 0,
/// the quad at the pixel; mode 5 (full resolution), the quad the pixel is in.
pub(super) fn raw_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let up = (j.p[5] + 0.5) as u32 == 5;
    let (x0, y0) = ((j.tx * TILE) as i32, (j.ty * TILE) as i32);
    let (qa, qb) = (cx.tile(j.a[0]), cx.tile(j.b[0]));
    per_pixel(out, |x, y| {
        let (px, py) = (x0 + x as i32, y0 + y as i32);
        let (lx, ly) = if up { ((px / 2) as u32 - (j.tx / 2) * TILE, (py / 2) as u32 - (j.ty / 2) * TILE) } else { (x, y) };
        // the quads as float, or a full-resolution picture held as half (b[0] none)
        let q = match (qa, j.b[0] == NONE) {
            _ if lx >= TILE || ly >= TILE => [0.0; 4],
            (Some(t), true) => load(t, lx, ly),
            (None, true) => [0.0; 4],
            _ => load_f(qa, qb, lx, ly),
        };
        let mut cam = [q[0] * j.p[0], 0.5 * (q[1] + q[2]) * j.p[1], q[3] * j.p[2]];
        if j.p[3] > 0.5 {
            cam = cam.map(|v| v.min(1.0));
        }
        rw_final(&j.p, cam)
    });
}
