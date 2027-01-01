//! `k_crop`, `k_fill`, `k_tohalf`: the Crop, the Constant and the Shuffle of a float layer to half.
use super::px::*;
use super::Cx;
use crate::{Job, NONE};
use adam_core::TILE;
use rayon::prelude::*;

/// `crop_ramp`: the distance from the pixel's far edge to the box edge, smoothstep ramp.
#[inline]
fn crop_ramp(dist_far: f32, soft: f32) -> f32 {
    let t = clampf(dist_far / (soft + 1.0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `k_crop`: the input pixel at the integer offset p[0], p[1] (output → input), times its cover
/// by the box p[2..6] (x0, y0, x1, y1, y down; softness p[6]); black outside the box or the
/// input (p[7] × p[8]). The input's tiles: the table at aux[pad2].
pub(super) fn crop_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (iw, ih) = (j.p[7] as i32, j.p[8] as i32);
    let tab = TileTable::new(cx, j.pad2, j.p[7] as u32, j.p[8] as u32);
    let (ox, oy) = (j.p[0] as i32, j.p[1] as i32);
    let soft = j.p[6];
    let t = TILE as i32;
    per_row(out, |gy, row| {
        let y = ((j.ty * TILE + gy) as i32).wrapping_add(oy);
        let fy = y as f32;
        let x0 = (j.tx * TILE) as i32;
        // the input row under the output row (black where there is no tile), read a tile row at
        // a time: the same texels as `wp_texel` (x and y inside the input there)
        let mut src = [[0f32; 4]; TILE as usize];
        if y >= 0 && y < ih {
            let (first, last) = (x0.wrapping_add(ox).max(0), x0.wrapping_add(ox).wrapping_add(t - 1).min(iw - 1));
            let mut buf = [[0f32; 4]; TILE as usize];
            let mut tx = if first <= last { first / t } else { 1 };
            while first <= last && tx <= last / t {
                if let Some(words) = tab.tile_at(tx, y / t) {
                    load_row(words, (y % t) as u32, &mut buf);
                    for ix in (tx * t).max(first)..=((tx + 1) * t - 1).min(last) {
                        src[(ix - x0 - ox) as usize] = buf[(ix - tx * t) as usize];
                    }
                }
                tx += 1;
            }
        }
        // what the row shares: its y ramps, inside or not
        let (ry0, ry1) = (crop_ramp(fy + 1.0 - j.p[3], soft), crop_ramp(j.p[5] - fy, soft));
        let cy = fy + 0.5;
        let out_y = cy <= j.p[3] || cy >= j.p[5];
        for (gx, v) in row.iter_mut().enumerate() {
            let x = x0.wrapping_add(gx as i32).wrapping_add(ox);
            let fx = x as f32;
            let mut cov = 1.0;
            if soft <= 0.0 {
                let cx = fx + 0.5;
                if cx <= j.p[2] || cx >= j.p[4] || out_y {
                    cov = 0.0;
                }
            } else {
                cov = crop_ramp(fx + 1.0 - j.p[2], soft) * crop_ramp(j.p[4] - fx, soft) * ry0 * ry1;
            }
            // (cov NaN: not <= 0, multiplies the texel as on the card)
            *v = if cov <= 0.0 || x < 0 || y < 0 || x >= iw || y >= ih { [0.0; 4] } else { src[gx].map(|c| cov * c) };
        }
    });
}

/// `k_fill`: the colour p[0..4] everywhere (the Constant).
pub(super) fn fill_tile(j: &Job, _cx: &Cx, out: &mut [u32]) {
    let (a, b) = pack([j.p[0], j.p[1], j.p[2], j.p[3]]);
    out.par_chunks_mut((TILE * BAND * 2) as usize).for_each(|rows| {
        for px in rows.chunks_exact_mut(2) {
            px[0] = a;
            px[1] = b;
        }
    });
}

/// `k_tohalf`: the float tile (slot pair a[0], a[1]) to half; (0, 0, 0, 1) without one.
pub(super) fn tohalf_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (s0, s1) = (cx.tile(j.a[0]), cx.tile(j.a[1]));
    let some = j.a[0] != NONE;
    per_row(out, |y, row| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = if some { load_f(s0, s1, x as u32, y) } else { [0.0, 0.0, 0.0, 1.0] };
        }
    });
}
