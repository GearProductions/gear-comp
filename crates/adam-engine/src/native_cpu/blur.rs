//! `k_blur`: the Gaussian passes.
use super::px::*;
use super::Cx;
use crate::Job;
use adam_core::TILE;
use rayon::prelude::*;

/// `k_blur`: one pass (horizontal or vertical, `p[1]`) of a Gaussian of sigma `p[0]` over the
/// job's tile; `p[2] = 1`: black outside the image.
pub(super) fn blur_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let nb: [Option<&[u32]>; 9] = std::array::from_fn(|k| cx.tile(j.a[k]));
    let (x0, y0) = ((j.tx * TILE) as i32, (j.ty * TILE) as i32);
    let sigma = j.p[0];
    let t = TILE as i32;
    let style = (j.p[3] + 0.5) as u32;
    if style == 2 {
        // a round dilation of the alpha by radius p[0] (a layer style's spread): the row's
        // distance to the nearest pixel at alpha >= 0.5 (kept in .a, the alpha in .r), then the
        // column's; out: the alpha grown, in every channel
        let r = (sigma.ceil() as i32).min(255);
        let far = 1.0e4f32;
        let (w, h) = (j.w as i32, j.h as i32);
        if j.p[1] < 0.5 {
            per_pixel(out, |x, y| {
                let (gx, gy) = (x0 + x as i32, y0 + y as i32);
                let mut dh = far;
                for d in -r..=r {
                    let sx = gx + d;
                    if sx < 0 || sx >= w || gy < 0 || gy >= h {
                        continue;
                    }
                    if sample_nb(&nb, j.tx, j.ty, j.w, j.h, sx, gy)[3] >= 0.5 {
                        dh = dh.min((d as f32).abs());
                    }
                }
                let own = sample_nb(&nb, j.tx, j.ty, j.w, j.h, gx, gy)[3];
                [own, 0.0, 0.0, dh]
            });
            return;
        }
        per_pixel(out, |x, y| {
            let (gx, gy) = (x0 + x as i32, y0 + y as i32);
            let mut best = far * far;
            for d in -r..=r {
                let sy = gy + d;
                if sy < 0 || sy >= h {
                    continue;
                }
                let dh = sample_nb(&nb, j.tx, j.ty, j.w, j.h, gx, sy)[3];
                best = best.min(dh * dh + (d * d) as f32);
            }
            let own = sample_nb(&nb, j.tx, j.ty, j.w, j.h, gx, gy)[0];
            let a = own.max(if best <= sigma * sigma { 1.0 } else { 0.0 });
            [a; 4]
        });
        return;
    }
    // a triangle (box of boxes) of radius p[0] instead of the gaussian (a layer style's blur)
    let tri = style == 1;
    if (tri && sigma <= 1.0) || sigma < 0.05 {
        per_pixel(out, |x, y| sample_nb(&nb, j.tx, j.ty, j.w, j.h, x0 + x as i32, y0 + y as i32));
        return;
    }
    let r = if tri { (sigma.ceil() as i32 - 1).min(255) } else { ((3.6 * sigma).ceil() as i32).min(255) };
    let k = -0.5 / (sigma * sigma);
    let vertical = j.p[1] > 0.5;
    let zero_pad = j.p[2] > 0.5;
    // the weights, in the kernel's order (d from -r to r), and their sum accumulated the same way
    let wts: Vec<f32> = (-r..=r).map(|d| if tri { (sigma - (d as f32).abs()).max(0.0) } else { ((d * d) as f32 * k).exp() }).collect();
    let mut wsum = 0.0f32;
    for &w in &wts {
        wsum += w;
    }
    let inside = |sx: i32, sy: i32| sx >= 0 && sy >= 0 && sx < j.w as i32 && sy < j.h as i32;
    // one lane (a row of the horizontal pass, a column of the vertical one): a line of samples
    // along it (the tile's span plus r on each side), then the sums, packed into `px`
    let lane_px = |lane: i32, line: &mut [[f32; 4]], px: &mut [(u32, u32)]| {
        for (i, s) in line.iter_mut().enumerate() {
            let along = i as i32 - r;
            let (sx, sy) = if vertical { (x0 + lane, y0 + along) } else { (x0 + along, y0 + lane) };
            *s = if !zero_pad || inside(sx, sy) { sample_nb(&nb, j.tx, j.ty, j.w, j.h, sx, sy) } else { [0.0; 4] };
        }
        for (p, o) in px.iter_mut().enumerate() {
            let mut acc = [0f32; 4];
            for (i, &w) in wts.iter().enumerate() {
                let s = line[p + i];
                acc[0] += s[0] * w;
                acc[1] += s[1] * w;
                acc[2] += s[2] * w;
                acc[3] += s[3] * w;
            }
            *o = pack([acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, acc[3] / wsum]);
        }
    };
    // the lanes in parallel (a dispatch of a few tiles still keeps every core busy)
    let span = (t + 2 * r) as usize;
    let n = TILE as usize;
    if vertical {
        // columns are strided in the tile: computed apart, then written
        let cols: Vec<Vec<(u32, u32)>> = (0..t)
            .into_par_iter()
            .map_init(
                || vec![[0f32; 4]; span],
                |line, lane| {
                    let mut px = vec![(0, 0); n];
                    lane_px(lane, line, &mut px);
                    px
                },
            )
            .collect();
        for (x, col) in cols.iter().enumerate() {
            for (y, &(a, b)) in col.iter().enumerate() {
                out[(y * n + x) * 2] = a;
                out[(y * n + x) * 2 + 1] = b;
            }
        }
    } else {
        out.par_chunks_mut(n * 2).enumerate().for_each_init(
            || (vec![[0f32; 4]; span], vec![(0, 0); n]),
            |(line, px), (y, row)| {
                lane_px(y as i32, line, px);
                for (x, &(a, b)) in px.iter().enumerate() {
                    row[x * 2] = a;
                    row[x * 2 + 1] = b;
                }
            },
        );
    }
}
