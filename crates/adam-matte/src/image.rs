//! Pictures for the model: the frame turned to display colours and resized, the low-resolution
//! answer brought back up, and the edge refinement (guided filter on the frame).

use rayon::prelude::*;
use std::sync::{Arc, RwLock};

/// Side of the square picture the model looks at.
pub const SIDE: usize = 1024;
/// Side of the model's mask (logits).
pub const LOW: usize = 256;
/// Long side of the stored matte at most (the frame's own size when smaller).
pub const MATTE_LONG: usize = 2048;

/// ImageNet mean and deviation (the model's training).
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// The viewer's view (an ACES view of the OCIO config) as a table: the pictures the models look
/// at are the ones the artist sees. A display-referred file (JPEG, PNG, video) is read through the
/// inverse of that view, its whites then far above 1 (10 to 20 on a white wall); the plain sRGB
/// curve of `to_display` clips them all to 1 and the models no longer see a white shoulder against
/// a white wall, where the view gives the file's own values back.
pub struct ViewLut {
    n: usize,
    rgb: Vec<[f32; 3]>,
    lo: f32,
    hi: f32,
}

impl ViewLut {
    /// `rgba`: n³ samples, r fastest, at log2 steps from `lo` to `hi` (the viewer's table).
    pub fn new(n: usize, rgba: &[f32], lo: f32, hi: f32) -> Option<ViewLut> {
        (n >= 2 && rgba.len() == n * n * n * 4 && hi > lo).then(|| ViewLut {
            n,
            rgb: rgba.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect(),
            lo,
            hi,
        })
    }

    /// Display colour (0..1) of a linear ACEScg colour, trilinear as the viewer's sampler.
    pub fn eval(&self, c: [f32; 4]) -> [f32; 3] {
        let f = (self.n - 1) as f32;
        let pos = [c[0], c[1], c[2]].map(|v| {
            let t = if v > 0.0 { (v.log2() - self.lo) / (self.hi - self.lo) } else { 0.0 };
            if t.is_nan() {
                0.0
            } else {
                t.clamp(0.0, 1.0) * f
            }
        });
        let i = pos.map(|v| (v as usize).min(self.n - 2));
        let t = [pos[0] - i[0] as f32, pos[1] - i[1] as f32, pos[2] - i[2] as f32];
        let n = self.n;
        let at = |dr: usize, dg: usize, db: usize| self.rgb[((i[2] + db) * n + i[1] + dg) * n + i[0] + dr];
        let mut o = [0.0f32; 3];
        for (k, o) in o.iter_mut().enumerate() {
            let lerp = |a: f32, b: f32, w: f32| a + (b - a) * w;
            let x00 = lerp(at(0, 0, 0)[k], at(1, 0, 0)[k], t[0]);
            let x10 = lerp(at(0, 1, 0)[k], at(1, 1, 0)[k], t[0]);
            let x01 = lerp(at(0, 0, 1)[k], at(1, 0, 1)[k], t[0]);
            let x11 = lerp(at(0, 1, 1)[k], at(1, 1, 1)[k], t[0]);
            *o = lerp(lerp(x00, x10, t[1]), lerp(x01, x11, t[1]), t[2]).clamp(0.0, 1.0);
        }
        o
    }
}

static VIEW: RwLock<Option<Arc<ViewLut>>> = RwLock::new(None);

/// The viewer's view, set by the window whenever it changes (None: not an ACES view, or no
/// OCIO config; `to_display` then).
pub fn set_view(view: Option<ViewLut>) {
    *VIEW.write().unwrap_or_else(|e| e.into_inner()) = view.map(Arc::new);
}

/// The viewer's view, if set.
pub fn view() -> Option<Arc<ViewLut>> {
    VIEW.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Display colour of a linear ACEScg colour through `view` (`view()`), else `to_display`.
#[inline]
pub fn display(view: Option<&ViewLut>, c: [f32; 4]) -> [f32; 3] {
    match view {
        Some(v) => v.eval(c),
        None => to_display(c),
    }
}

/// A frame (linear ACEScg rgba) in display colours as the viewer shows it: rgb 0..1 interleaved.
pub fn display_frame(rgba: &[[f32; 4]]) -> Vec<f32> {
    let view = view();
    rgba.par_iter().flat_map_iter(|&c| display(view.as_deref(), c)).collect()
}

/// Linear ACEScg to display sRGB, 0..1 (the plain sRGB curve: see `ViewLut`).
pub fn to_display(c: [f32; 4]) -> [f32; 3] {
    let m = [[1.705_05, -0.621_79, -0.083_26], [-0.130_26, 1.140_80, -0.010_55], [-0.024_00, -0.128_97, 1.152_97]];
    let mut o = [0.0f32; 3];
    for k in 0..3 {
        let l = (m[k][0] * c[0] + m[k][1] * c[1] + m[k][2] * c[2]).clamp(0.0, 1.0);
        o[k] = if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
    }
    o
}

/// Cubic convolution kernel (a = −0.5, as the model's own preprocessing).
fn cubic(x: f32) -> f32 {
    let a = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// Weights of each output sample along one axis (antialiased when shrinking).
fn weights(n_in: usize, n_out: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = n_in as f32 / n_out as f32;
    let fs = scale.max(1.0);
    let support = 2.0 * fs;
    (0..n_out)
        .map(|i| {
            let c = (i as f32 + 0.5) * scale;
            let lo = ((c - support).floor().max(0.0)) as usize;
            let hi = ((c + support).ceil() as usize).min(n_in);
            let mut w: Vec<f32> = (lo..hi).map(|j| cubic((j as f32 + 0.5 - c) / fs)).collect();
            let s: f32 = w.iter().sum();
            if s != 0.0 {
                w.iter_mut().for_each(|v| *v /= s);
            }
            (lo, w)
        })
        .collect()
}

/// Resizes `src` (`c` channels interleaved, w × h) to ow × oh.
pub fn resize(src: &[f32], c: usize, w: usize, h: usize, ow: usize, oh: usize) -> Vec<f32> {
    let wx = weights(w, ow);
    let wy = weights(h, oh);
    // rows first
    let mut tmp = vec![0f32; ow * h * c];
    tmp.par_chunks_mut(ow * c).enumerate().for_each(|(y, row)| {
        let s = &src[y * w * c..(y + 1) * w * c];
        for (x, (lo, ws)) in wx.iter().enumerate() {
            for k in 0..c {
                let mut a = 0.0;
                for (d, wv) in ws.iter().enumerate() {
                    a += wv * s[(lo + d) * c + k];
                }
                row[x * c + k] = a;
            }
        }
    });
    let mut out = vec![0f32; ow * oh * c];
    out.par_chunks_mut(ow * c).enumerate().for_each(|(y, row)| {
        let (lo, ws) = &wy[y];
        for (d, wv) in ws.iter().enumerate() {
            let s = &tmp[(lo + d) * ow * c..(lo + d + 1) * ow * c];
            for (o, v) in row.iter_mut().zip(s) {
                *o += wv * v;
            }
        }
    });
    out
}

/// A frame ready for the model: the 1024² picture (planar, normalised) and the guide used to
/// refine the edges (luminance at the matte's size).
pub struct Prepared {
    pub model_in: Vec<f32>,
    /// Frame size (pixels).
    pub w: usize,
    pub h: usize,
    /// Matte size and its guide (display luminance 0..1).
    pub mw: usize,
    pub mh: usize,
    pub guide: Vec<f32>,
}

/// Matte size for a frame of w × h (long side at most MATTE_LONG).
pub fn matte_size(w: usize, h: usize) -> (usize, usize) {
    let long = w.max(h).max(1);
    if long <= MATTE_LONG {
        return (w.max(1), h.max(1));
    }
    let s = MATTE_LONG as f32 / long as f32;
    (((w as f32 * s).round() as usize).max(1), ((h as f32 * s).round() as usize).max(1))
}

/// `rgba`: the frame (engine colours, row by row, y down).
pub fn prepare(rgba: &[[f32; 4]], w: usize, h: usize) -> Prepared {
    prepare_display(display_frame(rgba), w, h)
}

/// `disp`: the frame in display colours (rgb 0..1 interleaved, row by row, y down).
pub fn prepare_display(disp: Vec<f32>, w: usize, h: usize) -> Prepared {
    let sq = resize(&disp, 3, w, h, SIDE, SIDE);
    let mut model_in = vec![0f32; 3 * SIDE * SIDE];
    for k in 0..3 {
        let plane = &mut model_in[k * SIDE * SIDE..(k + 1) * SIDE * SIDE];
        for (i, v) in plane.iter_mut().enumerate() {
            *v = (sq[i * 3 + k] - MEAN[k]) / STD[k];
        }
    }
    let (mw, mh) = matte_size(w, h);
    let small = if (mw, mh) == (w, h) { disp } else { resize(&disp, 3, w, h, mw, mh) };
    let guide = small.chunks_exact(3).map(|c| (0.2126f32 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).clamp(0.0, 1.0)).collect();
    Prepared { model_in, w, h, mw, mh, guide }
}

/// Bilinear resize of one channel (pixel centres aligned, edges held).
pub fn upsample(src: &[f32], w: usize, h: usize, ow: usize, oh: usize) -> Vec<f32> {
    let sx = w as f32 / ow as f32;
    let sy = h as f32 / oh as f32;
    let mut out = vec![0f32; ow * oh];
    out.par_chunks_mut(ow).enumerate().for_each(|(y, row)| {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let ty = fy - y0 as f32;
        for (x, o) in row.iter_mut().enumerate() {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let tx = fx - x0 as f32;
            let a = src[y0 * w + x0] + (src[y0 * w + x1] - src[y0 * w + x0]) * tx;
            let b = src[y1 * w + x0] + (src[y1 * w + x1] - src[y1 * w + x0]) * tx;
            *o = a + (b - a) * ty;
        }
    });
    out
}

/// Mean over the (2r + 1)² window around each pixel (clipped at the edges).
pub fn box_mean(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let s = &src[y * w..(y + 1) * w];
        let mut acc = 0f64;
        let mut lo = 0usize;
        let mut hi = 0usize;
        for (x, o) in row.iter_mut().enumerate() {
            let (a, b) = (x.saturating_sub(r), (x + r + 1).min(w));
            while hi < b {
                acc += s[hi] as f64;
                hi += 1;
            }
            while lo < a {
                acc -= s[lo] as f64;
                lo += 1;
            }
            *o = (acc / (b - a) as f64) as f32;
        }
    });
    let mut out = vec![0f32; w * h];
    // columns in strips (each thread keeps a running sum per column of its strip)
    const STRIP: usize = 64;
    let strips: Vec<(usize, Vec<f32>)> = (0..w.div_ceil(STRIP))
        .into_par_iter()
        .map(|si| {
            let x0 = si * STRIP;
            let sw = STRIP.min(w - x0);
            let mut col = vec![0f32; sw * h];
            let mut acc = vec![0f64; sw];
            let (mut lo, mut hi) = (0usize, 0usize);
            for y in 0..h {
                let (a, b) = (y.saturating_sub(r), (y + r + 1).min(h));
                while hi < b {
                    for k in 0..sw {
                        acc[k] += tmp[hi * w + x0 + k] as f64;
                    }
                    hi += 1;
                }
                while lo < a {
                    for k in 0..sw {
                        acc[k] -= tmp[lo * w + x0 + k] as f64;
                    }
                    lo += 1;
                }
                let n = (b - a) as f64;
                for k in 0..sw {
                    col[y * sw + k] = (acc[k] / n) as f32;
                }
            }
            (x0, col)
        })
        .collect();
    for (x0, col) in strips {
        let sw = STRIP.min(w - x0);
        for y in 0..h {
            out[y * w + x0..y * w + x0 + sw].copy_from_slice(&col[y * sw..(y + 1) * sw]);
        }
    }
    out
}

/// Guided filter (He et al.): `p` (0..1) follows the edges of `guide` within radius `r`.
pub fn guided(guide: &[f32], p: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let ip: Vec<f32> = guide.iter().zip(p).map(|(a, b)| a * b).collect();
    let ii: Vec<f32> = guide.iter().map(|a| a * a).collect();
    let (mi, mp, mip, mii) = (box_mean(guide, w, h, r), box_mean(p, w, h, r), box_mean(&ip, w, h, r), box_mean(&ii, w, h, r));
    let mut a = vec![0f32; w * h];
    let mut b = vec![0f32; w * h];
    a.par_iter_mut().zip(b.par_iter_mut()).enumerate().for_each(|(i, (av, bv))| {
        let var = mii[i] - mi[i] * mi[i];
        let cov = mip[i] - mi[i] * mp[i];
        *av = cov / (var + eps);
        *bv = mp[i] - *av * mi[i];
    });
    let (ma, mb) = (box_mean(&a, w, h, r), box_mean(&b, w, h, r));
    (0..w * h).into_par_iter().map(|i| (ma[i] * guide[i] + mb[i]).clamp(0.0, 1.0)).collect()
}

/// Side of a cell of the colour maps, in matte pixels.
pub const CELL: usize = 16;

/// Grid of the colour maps for a matte of w × h.
pub fn colour_grid(w: usize, h: usize) -> (usize, usize) {
    (w.div_ceil(CELL).max(1), h.div_ceil(CELL).max(1))
}

/// Grid value at matte pixel (x, y) (cell centres, bilinear, edges held).
fn grid_at(g: &[[f32; 3]], cw: usize, ch: usize, w: usize, h: usize, x: usize, y: usize) -> [f32; 3] {
    let gx = ((x as f32 + 0.5) * cw as f32 / w as f32 - 0.5).clamp(0.0, (cw - 1) as f32);
    let gy = ((y as f32 + 0.5) * ch as f32 / h as f32 - 0.5).clamp(0.0, (ch - 1) as f32);
    let (x0, y0) = (gx.floor() as usize, gy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(cw - 1), (y0 + 1).min(ch - 1));
    let (fx, fy) = (gx - x0 as f32, gy - y0 as f32);
    let (a, b, c, d) = (g[y0 * cw + x0], g[y0 * cw + x1], g[y1 * cw + x0], g[y1 * cw + x1]);
    [0, 1, 2].map(|k| {
        let top = a[k] + (b[k] - a[k]) * fx;
        let bot = c[k] + (d[k] - c[k]) * fx;
        top + (bot - top) * fy
    })
}

/// Mean colour of the weighted pixels around each cell, filled in from farther away where
/// there are none (pull-push over a pyramid of the cells).
fn fill(rgb: &[f32], wt: &[f32], w: usize, h: usize, cw: usize, ch: usize) -> Vec<[f32; 3]> {
    fill_wide(rgb, wt, w, h, cw, ch).0
}

/// Levels of the pull-push pyramid above the cells for the wide colours (4 × 4 cells).
const WIDE: usize = 2;

/// As `fill`, and the same seen over a wider neighbourhood (WIDE levels up), per cell.
fn fill_wide(rgb: &[f32], wt: &[f32], w: usize, h: usize, cw: usize, ch: usize) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let mut sums = vec![[0f32; 4]; cw * ch];
    for y in 0..h {
        let row = (y * ch / h) * cw;
        for x in 0..w {
            let i = y * w + x;
            if wt[i] > 0.0 {
                let s = &mut sums[row + x * cw / w];
                for k in 0..3 {
                    s[k] += rgb[i * 3 + k] * wt[i];
                }
                s[3] += wt[i];
            }
        }
    }
    let mut levels = vec![(cw, ch, sums)];
    while levels.last().is_some_and(|l| l.0 > 1 || l.1 > 1) {
        let (lw, lh, s) = levels.last().expect("a level");
        let (pw, ph) = (lw.div_ceil(2), lh.div_ceil(2));
        let mut p = vec![[0f32; 4]; pw * ph];
        for y in 0..*lh {
            for x in 0..*lw {
                let (c, q) = (s[y * lw + x], &mut p[(y / 2) * pw + x / 2]);
                for k in 0..4 {
                    q[k] += c[k];
                }
            }
        }
        levels.push((pw, ph, p));
    }
    // from the top down: a cell's own mean, leaning on its parent's where it has few pixels
    const K: f32 = 4.0;
    let mut mean: Vec<[f32; 3]> = Vec::new();
    let (mut mw, mut mh) = (0usize, 0usize);
    let mut wide = (Vec::new(), 0usize, 0usize);
    let top = levels.len() - 1;
    for (l, (lw, lh, s)) in levels.iter().enumerate().rev() {
        let parent = |x: usize, y: usize| if mean.is_empty() { [0.0; 3] } else { grid_at(&mean, mw, mh, *lw, *lh, x, y) };
        let next: Vec<[f32; 3]> = (0..lw * lh)
            .map(|i| {
                let (c, p) = (s[i], parent(i % lw, i / lw));
                [0, 1, 2].map(|k| (c[k] + p[k] * K) / (c[3] + K))
            })
            .collect();
        (mean, mw, mh) = (next, *lw, *lh);
        if l == WIDE.min(top) {
            wide = (mean.clone(), mw, mh);
        }
    }
    let wide = (0..cw * ch).map(|i| grid_at(&wide.0, wide.1, wide.2, cw, ch, i % cw, i / cw)).collect();
    (mean, wide)
}

/// How much of colour `c` is the object's `s` rather than the rest's `o` (projection, 0..1).
fn share(c: [f32; 3], s: [f32; 3], o: [f32; 3]) -> f32 {
    let d = [s[0] - o[0], s[1] - o[1], s[2] - o[2]];
    let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    (((c[0] - o[0]) * d[0] + (c[1] - o[1]) * d[1] + (c[2] - o[2]) * d[2]) / dd.max(1e-8)).clamp(0.0, 1.0)
}

/// Colours a side has in each cell of the colour maps: brighter and darker than its mean, around
/// the cell, then the same over a wider neighbourhood (clouds seen a little farther).
pub const SIDE_COLOURS: usize = 4;

/// Values per cell of the colour maps: the object's colours, then the rest's (rgb each).
pub const CELL_VALUES: usize = 6 * SIDE_COLOURS;

/// Distance from colour `c` to the segment between `a` and `b`.
fn to_segment(c: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let t = share(c, b, a);
    let r = [0, 1, 2].map(|k| c[k] - a[k] - t * (b[k] - a[k]));
    (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt()
}

/// How far past its ends a mix of the object's colour and the rest's still explains a colour, as
/// a share of the segment: a colour more of the object than the object's colour (a gap of sky
/// brighter than the sky learned around it) is still the object, and the same for the rest.
const BEYOND: f32 = 1.0;

/// Distance from colour `c` to the line through `a` and `b`, taken up to BEYOND past each end.
fn to_line(c: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let t = (((c[0] - a[0]) * d[0] + (c[1] - a[1]) * d[1] + (c[2] - a[2]) * d[2]) / dd.max(1e-8)).clamp(-BEYOND, 1.0 + BEYOND);
    let r = [0, 1, 2].map(|k| c[k] - a[k] - t * d[k]);
    (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt()
}

/// The share of the object in colour `c` from the colour maps around it (`m`, CELL_VALUES):
/// the mix of one of the object's colours and one of the rest's that explains `c` best (or a
/// colour past either end of that mix, BEYOND), and how far that can be trusted (0..1: sides that look alike, or a colour that is no such mix — the
/// model's matte then stays). A mix of two of the object's own colours (a veil of cloud on the
/// sky) is all object, of two of the rest's all rest. The Matte kernel does the same
/// (kernels.wgsl, k_matte).
pub fn colour_share(c: [f32; 3], m: &[f32]) -> (f32, f32) {
    let col = |k: usize| [m[k * 3], m[k * 3 + 1], m[k * 3 + 2]];
    let n = SIDE_COLOURS;
    let (mut best, mut best_res, mut span) = ((0.0, 0.0), f32::MAX, 0f32);
    for i in 0..n {
        for j in 0..n {
            let (s, o) = (col(i), col(n + j));
            let d = [s[0] - o[0], s[1] - o[1], s[2] - o[2]];
            let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            span = span.max(dd.sqrt());
            let res = to_line(c, o, s);
            if res < best_res {
                let rel = dd / (s.iter().map(|v| v * v).sum::<f32>() + o.iter().map(|v| v * v).sum::<f32>() + 1e-4);
                let contrast = smoothstep(CONTRAST.0, CONTRAST.1, rel);
                let fit = 1.0 - smoothstep(0.15, 0.4, res / dd.sqrt().max(1e-4));
                (best, best_res) = ((clip(share(c, s, o)), contrast * fit), res);
            }
        }
    }
    for (side, share) in [(0, 1.0), (n, 0.0)] {
        for a in 0..n {
            for b in a + 1..n {
                let res = to_segment(c, col(side + a), col(side + b));
                // all of one side unless a mix of both explains the colour clearly better
                if res < best_res * PURE {
                    (best, best_res) = ((share, 1.0 - smoothstep(0.15, 0.4, res / span.max(1e-4))), res);
                }
            }
        }
    }
    best
}

/// Two sides this far apart (squared distance over their squared sizes) are told apart by
/// colour: from not at all to fully (pale sky against light concrete is about 0.05).
pub const CONTRAST: (f32, f32) = (0.005, 0.03);

/// A colour is taken as all of one side (a mix of that side's own colours) unless a mix of
/// both sides explains it this many times better.
pub const PURE: f32 = 1.2;

/// Shares within 4 % of 0 or 1 are 0 or 1 (no faint speckles from the image's grain).
pub fn clip(a: f32) -> f32 {
    ((a - 0.04) / 0.92).clamp(0.0, 1.0)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Colour maps for the edge refinement: around each place, the colours of the object (the
/// matte's sure inside) and of the rest (its sure outside), two each (brighter and darker than
/// their mean: blue sky and white clouds, dark trees and light concrete), taken from farther
/// away where one is absent. `rgb`: the frame's colours at the matte's size (3 per pixel);
/// returns the grid's size and CELL_VALUES per cell.
pub fn colour_maps(rgb: &[f32], matte: &[f32], w: usize, h: usize) -> (usize, usize, Vec<f32>) {
    let (cw, ch) = colour_grid(w, h);
    let hard: Vec<f32> = matte.iter().map(|&a| (a > 0.5) as u32 as f32).collect();
    // sure: away from the model's edge
    let t = box_mean(&hard, w, h, (w.max(h) / 200).max(2));
    let sure_in: Vec<f32> = t.iter().map(|&v| (v > 0.999) as u32 as f32).collect();
    let sure_out: Vec<f32> = t.iter().map(|&v| (v < 0.001) as u32 as f32).collect();
    let s = fill(rgb, &sure_in, w, h, cw, ch);
    let o = fill(rgb, &sure_out, w, h, cw, ch);
    let px = |i: usize| [rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]];
    // once more, each pixel kept on its side only if it looks like it: bits of sky inside the
    // trees (the model's coarse edge) do not tint the trees' colours
    let side: Vec<i8> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            if sure_in[i] + sure_out[i] == 0.0 {
                return 0;
            }
            let (x, y) = (i % w, i / w);
            let a = share(px(i), grid_at(&s, cw, ch, w, h, x, y), grid_at(&o, cw, ch, w, h, x, y));
            if sure_in[i] > 0.0 && a > 0.5 {
                1
            } else if sure_out[i] > 0.0 && a < 0.5 {
                -1
            } else {
                0
            }
        })
        .collect();
    let s = fill(rgb, &side.iter().map(|&v| (v == 1) as u32 as f32).collect::<Vec<_>>(), w, h, cw, ch);
    let o = fill(rgb, &side.iter().map(|&v| (v == -1) as u32 as f32).collect::<Vec<_>>(), w, h, cw, ch);
    // then into the brighter or the darker of its side's two colours
    let mut ws = vec![vec![0f32; w * h]; 4];
    for (i, &v) in side.iter().enumerate() {
        if v == 0 {
            continue;
        }
        let (x, y) = (i % w, i / w);
        let m = grid_at(if v > 0 { &s } else { &o }, cw, ch, w, h, x, y);
        let k = if v > 0 { 0 } else { 2 } + (luma(px(i)) < luma(m)) as usize;
        ws[k][i] = 1.0;
    }
    // a colour absent from the whole frame: its side's mean
    let filled: Vec<(Vec<[f32; 3]>, Vec<[f32; 3]>)> = ws
        .iter()
        .enumerate()
        .map(|(k, wt)| {
            if wt.iter().any(|&v| v > 0.0) {
                fill_wide(rgb, wt, w, h, cw, ch)
            } else if k < 2 {
                (s.clone(), s.clone())
            } else {
                (o.clone(), o.clone())
            }
        })
        .collect();
    // per side: brighter, darker, then the same wide
    let maps = [&filled[0].0, &filled[1].0, &filled[0].1, &filled[1].1, &filled[2].0, &filled[3].0, &filled[2].1, &filled[3].1];
    let out = (0..cw * ch).flat_map(|c| maps.iter().flat_map(move |m| m[c])).collect();
    (cw, ch, out)
}

/// Where the colours decide: places where both the object's colours and the rest's are found
/// around (by colour alone, the model's matte aside), as among a tree's branches against the
/// sky; 0 in plain sky or plain wall. `rgb` and the maps (`cw` × `ch`, CELL_VALUES each) as
/// for `colour_maps`.
pub fn mix_map(rgb: &[f32], w: usize, h: usize, cw: usize, ch: usize, maps: &[f32]) -> Vec<f32> {
    let side: Vec<(f32, f32)> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let gx = ((x as f32 + 0.5) * cw as f32 / w as f32 - 0.5).clamp(0.0, (cw - 1) as f32);
            let gy = ((y as f32 + 0.5) * ch as f32 / h as f32 - 0.5).clamp(0.0, (ch - 1) as f32);
            let (x0, y0) = (gx.floor() as usize, gy.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(cw - 1), (y0 + 1).min(ch - 1));
            let (fx, fy) = (gx - x0 as f32, gy - y0 as f32);
            let at = |cx: usize, cy: usize, k: usize| maps[(cy * cw + cx) * CELL_VALUES + k];
            let cell: Vec<f32> = (0..CELL_VALUES)
                .map(|k| {
                    let top = at(x0, y0, k) + (at(x1, y0, k) - at(x0, y0, k)) * fx;
                    let bot = at(x0, y1, k) + (at(x1, y1, k) - at(x0, y1, k)) * fx;
                    top + (bot - top) * fy
                })
                .collect();
            let (a, trust) = colour_share([rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]], &cell);
            if trust < 0.3 {
                (0.0, 0.0)
            } else {
                (a, 1.0 - a)
            }
        })
        .collect();
    let r = CELL.max(w.max(h) / 128);
    let obj = box_mean(&side.iter().map(|s| s.0).collect::<Vec<_>>(), w, h, r);
    let rest = box_mean(&side.iter().map(|s| s.1).collect::<Vec<_>>(), w, h, r);
    // both found at 5 % or more of the window: fully mixed
    obj.iter().zip(&rest).map(|(a, b)| (a.min(*b) * 20.0).clamp(0.0, 1.0)).collect()
}

/// The stored matte from the model's low-resolution logits (256², over the squashed frame):
/// brought up to the matte's size, then its edges refined on the frame.
pub fn matte_from_logits(low: &[f32], img: &Prepared) -> Vec<f32> {
    let up = upsample(low, LOW, LOW, img.mw, img.mh);
    let p: Vec<f32> = up.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
    // radius: about one low-resolution cell (where the model's edge can be off)
    let r = (img.mw.max(img.mh) / LOW).clamp(2, 16);
    guided(&img.guide, &p, img.mw, img.mh, r, 1e-3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_table_reads_the_log_steps() {
        // a table giving back its own position (0..1) along the shaper, on each channel
        let (n, lo, hi) = (9usize, -8.0f32, 8.0f32);
        let mut t = Vec::new();
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    t.extend([r, g, b].map(|v| v as f32 / (n - 1) as f32));
                    t.push(1.0);
                }
            }
        }
        let v = ViewLut::new(n, &t, lo, hi).unwrap();
        let o = v.eval([1.0, 16.0, 1.0 / 16.0, 1.0]);
        // log2: 0, 4, -4 → 0.5, 0.75, 0.25 (whites far above 1 kept apart, not clipped)
        for (a, b) in o.iter().zip([0.5, 0.75, 0.25]) {
            assert!((a - b).abs() < 1e-5, "{o:?}");
        }
        let o = v.eval([f32::NAN, -1.0, 1e9, 1.0]);
        assert_eq!(o, [0.0, 0.0, 1.0]);
        assert!(ViewLut::new(n, &t[4..], lo, hi).is_none());
    }

    #[test]
    fn resize_keeps_flat_and_matches_size() {
        let src = vec![0.25f32; 3 * 300 * 200];
        let out = resize(&src, 3, 300, 200, 128, 64);
        assert_eq!(out.len(), 3 * 128 * 64);
        assert!(out.iter().all(|v| (v - 0.25).abs() < 1e-5));
        let up = resize(&src, 3, 300, 200, 1024, 1024);
        assert!(up.iter().all(|v| (v - 0.25).abs() < 1e-5));
    }

    #[test]
    fn guided_filter_snaps_to_edge() {
        // an image edge at x = 60, a soft mask crossing around x = 52..68
        let (w, h) = (120usize, 40usize);
        let guide: Vec<f32> = (0..w * h).map(|i| if i % w < 60 { 0.1 } else { 0.9 }).collect();
        let p: Vec<f32> = (0..w * h).map(|i| (((i % w) as f32 - 52.0) / 16.0).clamp(0.0, 1.0)).collect();
        let q = guided(&guide, &p, w, h, 6, 1e-4);
        let row = &q[20 * w..21 * w];
        assert!(row[56] < 0.25 && row[63] > 0.75, "{:?}", &row[50..70]);
        assert!(row[10] < 0.01 && row[110] > 0.99);
    }

    #[test]
    fn colour_maps_learn_each_side() {
        // blue sky on the left, dark trees on the right, the model's edge at x = 50 of 128;
        // the trees hold gaps of sky that the matte calls trees
        let (w, h) = (128usize, 64usize);
        let sky = [0.2f32, 0.35, 0.8];
        let tree = [0.02f32, 0.05, 0.02];
        let rgb: Vec<f32> = (0..w * h).flat_map(|i| if i % w < 50 || (i % w > 90 && i % 7 == 0) { sky } else { tree }).collect();
        let matte: Vec<f32> = (0..w * h).map(|i| (i % w < 50) as u32 as f32).collect();
        let (cw, ch, m) = colour_maps(&rgb, &matte, w, h);
        assert_eq!((cw, ch), (8, 4));
        let cell = |x: usize, y: usize| &m[(y * cw + x) * CELL_VALUES..(y * cw + x + 1) * CELL_VALUES];
        for (x, y) in [(0, 0), (3, 2), (7, 3)] {
            let c = cell(x, y);
            // each side's colours everywhere, the gaps of sky left out of the trees'
            for k in 0..3 {
                for n in 0..SIDE_COLOURS {
                    assert!((c[n * 3 + k] - sky[k]).abs() < 0.02, "object at {x},{y}: {c:?}");
                    assert!((c[(SIDE_COLOURS + n) * 3 + k] - tree[k]).abs() < 0.02, "rest at {x},{y}: {c:?}");
                }
            }
            // a gap of sky, a half-covered pixel, a branch
            let mix = [0, 1, 2].map(|k| 0.5 * sky[k] + 0.5 * tree[k]);
            for (col, want) in [(sky, 1.0), (mix, 0.5), (tree, 0.0)] {
                let (a, trust) = colour_share(col, c);
                assert!((a - want).abs() < 0.03 && trust > 0.9, "{col:?}: {a} {trust}");
            }
            // a colour that is no mix of the two (grey concrete): not trusted
            assert!(colour_share([0.5, 0.5, 0.5], c).1 < 0.1);
        }
    }

    #[test]
    fn wide_colours_keep_a_cloud_seen_farther() {
        // near the place, the sky is blue and the rest light concrete; white clouds only farther:
        // a cloud there is sky (local colours alone would call it concrete)
        let (sky, cloud, tree, concrete) = ([0.15f32, 0.25, 0.5], [0.8f32, 0.8, 0.85], [0.03f32, 0.04, 0.02], [0.6f32, 0.6, 0.6]);
        let m: Vec<f32> = [sky, sky, cloud, sky, concrete, tree, concrete, tree].iter().flatten().copied().collect();
        let (a, trust) = colour_share(cloud, &m);
        assert!(a > 0.95 && trust > 0.5, "{a} {trust}");
    }

    #[test]
    fn mix_map_finds_the_branches() {
        // sky on the left; on the right dark trees with gaps of sky, far from the model's edge
        let (w, h) = (256usize, 64usize);
        let sky = [0.2f32, 0.35, 0.8];
        let tree = [0.02f32, 0.05, 0.02];
        let rgb: Vec<f32> = (0..w * h).flat_map(|i| if i % w < 80 || (i % w > 160 && (i % w) % 6 == 0) { sky } else { tree }).collect();
        let matte: Vec<f32> = (0..w * h).map(|i| (i % w < 80) as u32 as f32).collect();
        let (cw, ch, maps) = colour_maps(&rgb, &matte, w, h);
        let mix = mix_map(&rgb, w, h, cw, ch, &maps);
        let row = &mix[32 * w..33 * w];
        assert!(row[20] == 0.0, "plain sky: {}", row[20]);
        assert!(row[80] > 0.9 && row[220] > 0.9, "edge {} and branches {}", row[80], row[220]);
        assert!(row[125] < 0.1, "plain trees: {}", row[125]);
    }

    #[test]
    fn a_colour_past_the_sky_is_still_sky() {
        // a gap of sky in a tree, brighter than the sky learned around it: sky; a colour off the
        // line (grey concrete) is not trusted
        let (sky, tree) = ([0.2f32, 0.28, 0.37], [0.023f32, 0.027, 0.021]);
        let m: Vec<f32> = [sky, sky, sky, sky, tree, tree, tree, tree].iter().flatten().copied().collect();
        let (a, trust) = colour_share([0.34, 0.39, 0.45], &m);
        assert!(a > 0.95 && trust > 0.8, "{a} {trust}");
        assert!(colour_share([0.5, 0.5, 0.5], &m).1 < 0.2);
    }

    #[test]
    fn colour_share_keeps_two_colours_a_side() {
        // the object blue sky and white clouds, the rest dark trees and light concrete
        let (sky, cloud, tree, concrete) = ([0.15f32, 0.25, 0.5], [0.8f32, 0.8, 0.85], [0.03f32, 0.04, 0.02], [0.45f32, 0.42, 0.4]);
        let m: Vec<f32> = [cloud, sky, cloud, sky, concrete, tree, concrete, tree].iter().flatten().copied().collect();
        let veil = [0, 1, 2].map(|k| 0.7 * sky[k] + 0.3 * cloud[k]);
        for (col, want) in [(sky, 1.0), (cloud, 1.0), (veil, 1.0), (tree, 0.0), (concrete, 0.0)] {
            let (a, trust) = colour_share(col, &m);
            assert!((a - want).abs() < 0.05 && trust > 0.5, "{col:?}: {a} {trust}");
        }
    }

    #[test]
    fn upsample_is_aligned() {
        let src = [0.0f32, 1.0];
        let up = upsample(&src, 2, 1, 4, 1);
        assert_eq!(up, vec![0.0, 0.25, 0.75, 1.0]);
    }
}
