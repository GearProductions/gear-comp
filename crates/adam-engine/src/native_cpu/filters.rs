//! `k_erode`, `k_mask_edge`, `k_median`: the Erode, MaskEdge and Median nodes (morph.rs,
//! mask_edge.rs, utility.rs), and the padded
//! neighbourhoods the filters of this family read.
use super::px::*;
use super::Cx;
use crate::{Job, MedianParams};
use adam_core::TILE;
use rayon::prelude::*;

/// The pixels a filter reads around the job's tile, decoded once: [x0 - mx, x0 + TILE + mx) ×
/// [y0 - my, y0 + TILE + my) of the level through `f(gx, gy)` (usually `sample_nb`), so that the
/// many reads of each pixel are plain array reads.
pub(super) struct Patch<T = V4> {
    x0: i32,
    y0: i32,
    w: usize,
    px: Vec<T>,
}

impl<T: Copy + Default + Send + Sync> Patch<T> {
    pub(super) fn new(j: &Job, mx: i32, my: i32, f: impl Fn(i32, i32) -> T + Sync) -> Self {
        let (x0, y0) = ((j.tx * TILE) as i32 - mx, (j.ty * TILE) as i32 - my);
        Self::area(x0, y0, TILE as i32 + 2 * mx, TILE as i32 + 2 * my, f)
    }

    /// Any area: [x0, x0 + w) × [y0, y0 + h) through `f`, rows in parallel.
    pub(super) fn area(x0: i32, y0: i32, w: i32, h: i32, f: impl Fn(i32, i32) -> T + Sync) -> Self {
        let (w, h) = (w.max(1) as usize, h.max(1) as usize);
        let mut px = vec![T::default(); w * h];
        px.par_chunks_mut(w).enumerate().for_each(|(r, row)| {
            for (c, v) in row.iter_mut().enumerate() {
                *v = f(x0 + c as i32, y0 + r as i32);
            }
        });
        Self { x0, y0, w, px }
    }

    /// The area: x0, y0, width, height.
    pub(super) fn bounds(&self) -> (i32, i32, i32, i32) {
        (self.x0, self.y0, self.w as i32, (self.px.len() / self.w) as i32)
    }

    /// Whether (gx, gy) is in the area.
    #[inline]
    pub(super) fn contains(&self, gx: i32, gy: i32) -> bool {
        let (x, y) = (gx.wrapping_sub(self.x0), gy.wrapping_sub(self.y0));
        x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.px.len() / self.w
    }

    /// Point (gx, gy), None outside the area.
    #[inline]
    pub(super) fn get(&self, gx: i32, gy: i32) -> Option<T> {
        let (x, y) = (gx.wrapping_sub(self.x0), gy.wrapping_sub(self.y0));
        if x < 0 || y < 0 || x as usize >= self.w {
            return None;
        }
        self.px.get(y as usize * self.w + x as usize).copied()
    }

    /// Point (gx, gy), inside the area (the caller stays within it).
    #[inline]
    pub(super) fn at(&self, gx: i32, gy: i32) -> T {
        self.px[(gy - self.y0) as usize * self.w + (gx - self.x0) as usize]
    }
}

/// The job's 3 × 3 input tiles (`j.a`).
pub(super) fn nb_a<'a>(j: &Job, cx: &Cx<'a>) -> [Option<&'a [u32]>; 9] {
    std::array::from_fn(|k| cx.tile(j.a[k]))
}

/// `er_weight`: the structuring element's weight at distance d0, size s, filter f.
fn er_weight(f: u32, d0: f32, s: f32) -> f32 {
    let d = d0.abs();
    let h = s + 0.5;
    if f == 4 {
        return if d <= s.round_ties_even() { 1.0 } else { 0.0 };
    }
    if f == 0 {
        return clampf(h + 0.5 - d, 0.0, 1.0);
    }
    let t = d / (2.0 * h);
    if f == 1 {
        return 0f32.max(1.0 - t);
    }
    if f == 2 {
        if t < 0.5 {
            return (0.75 - t * t) / 0.75;
        }
        if t < 1.5 {
            return 0.5 * (1.5 - t) * (1.5 - t) / 0.75;
        }
        return 0.0;
    }
    (-(d / h) * (d / h)).exp2()
}

/// `k_erode` (morph.rs): one pass, p[1] horizontal (0) or vertical (1), of size p[0], filter p[2]
/// (0 box, 1 triangle, 2 quadratic, 3 gaussian, 4 fast), channels p[3] (bits r g b a), p[4] 1:
/// erosion, 0: dilation; the input's tiles in a (only along the pass).
pub(super) fn erode_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let nb = nb_a(j, cx);
    let s = j.p[0];
    let vertical = j.p[1] > 0.5;
    let f = j.p[2] as u32;
    let bits = j.p[3] as u32;
    let erode = j.p[4] > 0.5;
    let r = if f == 4 {
        s.round_ties_even() as i32
    } else if f == 0 {
        (s + 1.0).ceil() as i32
    } else {
        (3.0 * (s + 0.5)).ceil() as i32 + 1
    };
    let r = r.min(255);
    // the taps of positive weight, in the kernel's order
    let taps: Vec<(i32, f32)> = (-r..=r).map(|d| (d, er_weight(f, d as f32, s))).filter(|&(_, w)| w > 0.0).collect();
    let (w, h) = (j.w as i32, j.h as i32);
    let sample = |gx: i32, gy: i32| sample_nb(&nb, j.tx, j.ty, j.w, j.h, gx, gy);
    // what each tap multiplies by its weight: the first pass reads 1 − a (erosion) or a (dilation),
    // black outside the image; the second pass the first's result, 1 (erosion) or 0 outside
    let rm = r.max(0);
    let (mx, my) = if vertical { (0, rm) } else { (rm, 0) };
    let patch = Patch::new(j, mx, my, |sx, sy| {
        let inside = sx >= 0 && sy >= 0 && sx < w && sy < h;
        if !vertical {
            let v = if inside { sample(sx, sy) } else { [0.0; 4] };
            if erode {
                v.map(|c| 1.0 - c)
            } else {
                v
            }
        } else if inside {
            sample(sx, sy)
        } else {
            [if erode { 1.0 } else { 0.0 }; 4]
        }
    });
    let (x0, y0) = ((j.tx * TILE) as i32, (j.ty * TILE) as i32);
    per_pixel(out, |x, y| {
        let (gx, gy) = (x0 + x as i32, y0 + y as i32);
        let center = sample(gx, gy);
        let mut m = [0f32; 4];
        for &(d, wgt) in &taps {
            let v = if vertical { patch.at(gx, gy + d) } else { patch.at(gx + d, gy) };
            for k in 0..4 {
                m[k] = m[k].max(v[k] * wgt);
            }
        }
        let mut o = center;
        for k in 0..4 {
            if bits & (1 << k) != 0 {
                o[k] = if vertical && erode { 1.0 - m[k] } else { m[k] };
            }
        }
        o
    });
}

/// `k_mask_edge` (mask_edge.rs): the average of one side of the mask, across (p[0] 0) then down (1),
/// and the edge mixed again from both sides (2).
pub(super) fn mask_edge_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let masks: [Option<&[u32]>; 9] = std::array::from_fn(|k| cx.tile(j.b[k]));
    let mask = |x: i32, y: i32| clampf(sample_nb(&masks, j.tx, j.ty, j.w, j.h, x, y)[3], 0.0, 1.0);
    let (x0, y0) = ((j.tx * TILE) as i32, (j.ty * TILE) as i32);
    if j.p[0] > 1.5 {
        let (image, object, behind) = (cx.tile(j.a[4]), cx.tile(j.a[0]), cx.tile(j.a[1]));
        let r = j.p[4] as i32;
        let d = (j.p[4] * 0.7071).round_ties_even() as i32;
        let ring = [(r, 0), (d, d), (0, r), (-d, d), (-r, 0), (-d, -d), (0, -r), (d, -d)];
        let patch = Patch::new(j, r, r, mask);
        per_pixel(out, |x, y| {
            let (gx, gy) = (x0 + x as i32, y0 + y as i32);
            let src = load_or(image, x, y, [0.0; 4]);
            let m = patch.at(gx, gy);
            let band = sstep(0.0, 0.02, m.min(1.0 - m));
            if band <= 0.0 {
                return src;
            }
            let (mut lo, mut hi) = (m, m);
            for (dx, dy) in ring {
                let q = patch.at(gx + dx, gy + dy);
                lo = lo.min(q);
                hi = hi.max(q);
            }
            let soft = 1.0 - sstep(0.45, 0.85, hi - lo);
            let (o, b) = (load_or(object, x, y, [0.0; 4]), load_or(behind, x, y, [0.0; 4]));
            let known = sstep(0.03, 0.1, o[3].min(b[3]));
            let t = j.p[3] * band * soft * known;
            if t <= 0.0 {
                return src;
            }
            std::array::from_fn(|c| if c < 3 { src[c] + (o[c] * m + b[c] * (1.0 - m) - src[c]) * t } else { src[c] })
        });
        return;
    }
    let nb = nb_a(j, cx);
    let down = j.p[0] > 0.5;
    let sigma = j.p[1];
    let r = ((3.0 * sigma).ceil() as i32).min(255);
    let taps: Vec<(i32, f32)> = (-r..=r)
        .map(|d| {
            let u = d as f32 / sigma;
            (d, (-0.5 * u * u).exp())
        })
        .collect();
    let (w, h) = (j.w as i32, j.h as i32);
    // the colour and its weight on this side; None outside the image
    let (mx, my) = if down { (0, r) } else { (r, 0) };
    let patch = Patch::new(j, mx, my, |sx, sy| {
        if sx < 0 || sy < 0 || sx >= w || sy >= h {
            return None;
        }
        let c = sample_nb(&nb, j.tx, j.ty, j.w, j.h, sx, sy);
        let s = if down {
            c[3] * c[3]
        } else {
            let m = mask(sx, sy);
            let s = if j.p[2] > 0.5 { 1.0 - m } else { m };
            let s = s * s * s;
            s * s
        };
        Some([c[0], c[1], c[2], s])
    });
    per_pixel(out, |x, y| {
        let (gx, gy) = (x0 + x as i32, y0 + y as i32);
        let (mut sum, mut weight, mut total) = ([0f32; 3], 0f32, 0f32);
        for &(d, wg) in &taps {
            let Some(c) = (if down { patch.at(gx, gy + d) } else { patch.at(gx + d, gy) }) else { continue };
            let w = wg * c[3] * c[3];
            for k in 0..3 {
                sum[k] += c[k] * w;
            }
            weight += w;
            total += wg;
        }
        if weight <= 1e-12 {
            return [0.0; 4];
        }
        [sum[0] / weight, sum[1] / weight, sum[2] / weight, (weight / total).sqrt().sqrt()]
    });
}

/// `k_median` (MedianParams): per chosen channel p[1..4], the median of the (2r + 1)² window, r =
/// p[0] (≤ 3), by selection of the smallest values up to the middle one; mix p[5], mask b[4]
/// (inverted by p[6]); the input's 3 × 3 tiles in a. p[7]: only the pixels that shine alone
/// (ratio p[8], margin p[9], neighbours p[10]).
pub(super) fn median_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let nb = nb_a(j, cx);
    let r = ((j.p[0] + 0.5) as i32).max(0).min(3);
    let mask_t = cx.tile(j.b[4]);
    let mix_ = clampf(j.p[5], 0.0, 1.0);
    let on: [bool; 4] = std::array::from_fn(|c| j.p[1 + c] > 0.5);
    let specks = j.p[7] > 0.5;
    let patch = Patch::new(j, r, r, |gx, gy| sample_nb(&nb, j.tx, j.ty, j.w, j.h, gx, gy));
    let (x0, y0) = ((j.tx * TILE) as i32, (j.ty * TILE) as i32);
    per_pixel(out, |x, y| {
        let (gx, gy) = (x0 + x as i32, y0 + y as i32);
        let src = patch.at(gx, gy);
        let mut o = src;
        if r > 0 {
            let mut win = [[0f32; 4]; 49];
            let mut n = 0;
            for dy in -r..=r {
                for dx in -r..=r {
                    win[n] = patch.at(gx + dx, gy + dy);
                    n += 1;
                }
            }
            let mid = n / 2;
            let mut med = src;
            for c in 0..4 {
                if !on[c] {
                    continue;
                }
                let mut s = [0f32; 49];
                for i in 0..n {
                    s[i] = win[i][c];
                }
                for k in 0..=mid {
                    let mut mi = k;
                    for i in k + 1..n {
                        if s[i] < s[mi] {
                            mi = i;
                        }
                    }
                    s.swap(k, mi);
                }
                med[c] = s[mid];
            }
            let mut take = true;
            if specks {
                let own = MedianParams::brightness(src);
                let mut b = [0f32; 49];
                let mut near = 0;
                for i in 0..n {
                    b[i] = MedianParams::brightness(win[i]);
                    if i != mid && b[i] > 0.5 * own {
                        near += 1;
                    }
                }
                let med_b = MedianParams::median(&mut b[..n]);
                take = own > j.p[8] * med_b + j.p[9] && near as f32 <= j.p[10];
            }
            if take {
                o = med;
            }
        }
        let m = mix_ * mask_at(mask_t, x, y, j.p[6]);
        if m >= 1.0 {
            o
        } else if m <= 0.0 {
            src
        } else {
            std::array::from_fn(|c| src[c] + (o[c] - src[c]) * m)
        }
    });
}

/// The one tile of table `t` that holds every pixel of [x0, x1] × [y0, y1] when that window lies
/// inside the image and inside one tile (Some(None): a missing tile, black), with the tile's
/// origin; None otherwise (the caller then reads pixel by pixel through `texel`). Inside the
/// image `texel` clamps nothing, so both read the same.
#[inline]
pub(super) fn one_tile<'a>(t: &TileTable<'a>, x0: i32, y0: i32, x1: i32, y1: i32) -> Option<(Option<&'a [u32]>, i32, i32)> {
    if x0 < 0 || y0 < 0 || x1 >= t.w as i32 || y1 >= t.h as i32 || x1 < x0 || y1 < y0 {
        return None;
    }
    let ti = TILE as i32;
    let (tx, ty) = (x0 / ti, y0 / ti);
    if x1 / ti != tx || y1 / ti != ty {
        return None;
    }
    let (dx, dy) = (tx - t.x0, ty - t.y0);
    let words = if dx < 0 || dy < 0 || dx >= t.nx || dy >= t.ny { None } else { t.tiles[(dy * t.nx + dx) as usize] };
    Some((words, tx * ti, ty * ti))
}

/// The pixels of table `t` that windows of ±`r` around the points `pts` read, decoded once: the
/// points' bounding box within the image, when it is no larger than 4 tiles (a distortion's
/// points stay near the job's tile); None otherwise, or without a point.
pub(super) fn near_patch(t: &TileTable, pts: &[Option<[f32; 2]>], r: i32) -> Option<Patch<V4>> {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for p in pts.iter().flatten() {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    if !(x0 <= x1 && y0 <= y1) || x0.abs() > 1e7 || y0.abs() > 1e7 || x1.abs() > 1e7 || y1.abs() > 1e7 {
        return None;
    }
    let bx0 = (x0.floor() as i32 - r).max(0);
    let by0 = (y0.floor() as i32 - r).max(0);
    let bx1 = (x1.floor() as i32 + r).min(t.w as i32 - 1);
    let by1 = (y1.floor() as i32 + r).min(t.h as i32 - 1);
    if bx1 < bx0 || by1 < by0 || (bx1 - bx0 + 1) as i64 * (by1 - by0 + 1) as i64 > 4 * (TILE * TILE) as i64 {
        return None;
    }
    Some(Patch::area(bx0, by0, bx1 - bx0 + 1, by1 - by0 + 1, |x, y| t.texel(x, y)))
}
