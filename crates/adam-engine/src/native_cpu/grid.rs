//! `k_grid`: the Grid node (grid.rs): lines over the image, or over the scene through a P pass.
use super::px::*;
use super::Cx;
use crate::Job;
use adam_core::TILE;

type V3 = [f32; 3];

/// `gr_axis`: the share of [x0, x1] covered by lines of width `size` every (len − size) / n from t.
fn gr_axis(x0: f32, x1: f32, n: f32, size_in: f32, t: f32, len: f32) -> f32 {
    let size = size_in.max(0.0);
    let s = ((len - size) / n.max(1e-4)).max(1e-4);
    let k0 = ((x0 - size - t) / s).floor();
    let k1 = ((x1 - t) / s).floor();
    let w = (x1 - x0).max(1e-6);
    if k1 - k0 > 64.0 {
        return (size / s).min(1.0);
    }
    let mut c = 0f32;
    let mut k = k0;
    // at most 65 lines, counted like the kernel's loop (which the count ends far from the origin, or on a NaN)
    for _ in 0..66 {
        if k > k1 || k.is_nan() {
            break;
        }
        let st = t + k * s;
        c += (x1.min(st + size) - x0.max(st)).max(0.0);
        k += 1.0;
    }
    (c / w).min(1.0)
}

/// The block's scene settings (`gr_coords`, `gr_spacing`).
struct Plane {
    origin: V3,
    c: f32,
    s: f32,
    plane: u32,
    step: V3,
}

impl Plane {
    /// `gr_coords`: the plotted scene coordinates of p (relative to the origin, rotated).
    fn coords(&self, p: V3) -> V3 {
        let d = [p[0] - self.origin[0], p[1] - self.origin[1], p[2] - self.origin[2]];
        let (c, s) = (self.c, self.s);
        match self.plane {
            1 => [c * d[0] - s * d[1], s * d[0] + c * d[1], 0.0],
            2 => [c * d[1] - s * d[2], s * d[1] + c * d[2], 0.0],
            3 => [c * d[0] - s * d[2], d[1], s * d[0] + c * d[2]],
            _ => [c * d[0] - s * d[2], s * d[0] + c * d[2], 0.0],
        }
    }

    fn spacing(&self, i: usize) -> f32 {
        let sp = self.step;
        match self.plane {
            1 => [sp[0], sp[1]][i.min(1)],
            2 => [sp[1], sp[2]][i.min(1)],
            3 => sp[i.min(2)],
            _ => [sp[0], sp[2]][i.min(1)],
        }
    }
}

/// `gr_line`: the coverage of the nearest line at coordinate q (footprint fw, spacing s, half width
/// hw; every `major`-th line `mscale` times wider).
fn gr_line(q: f32, fw: f32, s_in: f32, hw_in: f32, major: u32, mscale: f32) -> f32 {
    let s = s_in.max(1e-6);
    let k = (q / s).round_ties_even();
    let mut hw = hw_in.max(0.0);
    if major > 0 {
        let m = major as f32;
        if k - m * (k / m).floor() == 0.0 {
            hw *= mscale.max(0.0);
        }
    }
    if fw >= s {
        return (2.0 * hw / s).min(1.0);
    }
    let d = (q - k * s).abs();
    if fw < 1e-9 {
        return if d <= hw { 1.0 } else { 0.0 };
    }
    ((d + 0.5 * fw).min(hw) - (d - 0.5 * fw).max(-hw)).max(0.0) / fw
}

/// A pixel of the P pass: with a position (`gr_valid`), without NaN, its plotted coordinates.
#[derive(Clone, Copy, Default)]
struct Pp {
    valid: bool,
    finite: bool,
    q: V3,
}

/// `k_grid` (Grid): aux block at pad2 (grid.rs's layout: the image grid's settings, the colours
/// and gradient, the scene grid's), a[4] the input, b[4] the mask, a[5] / b[5] the P pass.
pub(super) fn grid_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let f = |k: u32| axf(aux, o + k);
    let a = |k: u32| ax(aux, o + k);
    let src_t = cx.tile(j.a[4]);
    let mask_t = cx.tile(j.b[4]);
    let sc = (1u32 << (j.level & 31)) as f32;
    let scene = a(38) == 1;
    let has_p = a(43) == 1;
    let plane = Plane { origin: [f(23), f(24), f(25)], c: f(26), s: f(27), plane: a(39), step: [f(20), f(21), f(22)] };
    // the P pass decoded once: each pixel's validity and coordinates (its neighbours read them too)
    let pp: Vec<Pp> = if scene && has_p {
        let (pa, pb) = (cx.tile(j.a[5]), cx.tile(j.b[5]));
        let pfloat = a(42) == 1;
        (0..TILE * TILE)
            .map(|i| {
                let (x, y) = (i % TILE, i / TILE);
                let v = if pfloat { load_f(pa, pb, x, y) } else { load_or(pa, x, y, [0.0; 4]) };
                let p = [v[0], v[1], v[2]];
                Pp { valid: !(p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0), finite: p.iter().all(|c| !c.is_nan()), q: plane.coords(p) }
            })
            .collect()
    } else {
        Vec::new()
    };
    let n = if a(39) == 3 { 3 } else { 2 };
    let hw0 = 0.5 * f(28);
    let hw_px = a(40) == 1;
    let (major, mscale) = (a(41), f(29));
    let colour = [f(8), f(9), f(10), f(11)];
    let colour0 = [f(12), f(13), f(14), f(15)];
    let ramp = a(36);
    let (p0, p1) = ([f(16), f(17)], [f(18), f(19)]);
    let invert = a(35) == 1;
    let opacity = f(6);
    let outsel = a(32);
    let pm = a(33);
    let rep = a(34) == 1;
    let mix_ = clampf(f(7), 0.0, 1.0);
    let minv = a(37) as f32;
    // `gr_diff`: the smallest difference of coordinate i with the neighbours (dx, dy) and (−dx,
    // −dy) in the tile and the image that have a position
    let diff = |x: u32, y: u32, dx: i32, dy: i32, q: f32, i: usize| -> f32 {
        let mut best = -1f32;
        for sgn in [-1, 1] {
            let nx = x as i32 + sgn * dx;
            let ny = y as i32 + sgn * dy;
            if nx < 0 || ny < 0 || nx >= TILE as i32 || ny >= TILE as i32 {
                continue;
            }
            if j.tx * TILE + nx as u32 >= j.w || j.ty * TILE + ny as u32 >= j.h {
                continue;
            }
            let pn = pp[(ny as u32 * TILE + nx as u32) as usize];
            if !pn.valid {
                continue;
            }
            let dq = (pn.q[i] - q).abs();
            if best < 0.0 || dq < best {
                best = dq;
            }
        }
        best.max(0.0)
    };
    per_pixel(out, |x, y| {
        let (px, py) = (j.tx * TILE + x, j.ty * TILE + y);
        if px >= j.w || py >= j.h {
            return [0.0; 4];
        }
        let src = load_or(src_t, x, y, [0.0; 4]);
        let mut shape = 0f32;
        if scene {
            if has_p {
                let c = pp[(y * TILE + x) as usize];
                if c.valid && c.finite {
                    let mut keep = 1f32;
                    for i in 0..n {
                        let fw = diff(x, y, 1, 0, c.q[i], i) + diff(x, y, 0, 1, c.q[i], i);
                        let mut hw = hw0;
                        if hw_px {
                            hw = hw * fw / sc.max(1.0);
                        }
                        keep *= 1.0 - gr_line(c.q[i], fw, plane.spacing(i), hw, major, mscale);
                    }
                    shape = 1.0 - keep;
                }
            }
        } else {
            let x0 = px as f32 * sc;
            let y0 = py as f32 * sc;
            let ax_ = gr_axis(x0, x0 + sc, f(0), f(2), f(4), f(30));
            let ay = gr_axis(y0, y0 + sc, f(1), f(3), f(5), f(31));
            shape = ax_ + ay - ax_ * ay;
        }
        let mut c = colour;
        if ramp > 0 {
            let rx = (px as f32 + 0.5) * sc - 0.5;
            let ry = (py as f32 + 0.5) * sc + 0.5;
            let d = [p1[0] - p0[0], p1[1] - p0[1]];
            let dd = d[0] * d[0] + d[1] * d[1];
            let mut t = 0f32;
            if dd > 0.0 {
                t = clampf(((rx - p0[0]) * d[0] + (ry - p0[1]) * d[1]) / dd, 0.0, 1.0);
            }
            let fr = match ramp {
                2 => t * t,
                3 => 1.0 - (1.0 - t) * (1.0 - t),
                4 => t * t * (3.0 - 2.0 * t),
                _ => t,
            };
            c = std::array::from_fn(|k| colour0[k] + (colour[k] - colour0[k]) * fr);
        }
        if invert {
            shape = 1.0 - shape;
        }
        let al = shape * opacity;
        let mut res = src;
        for ch in 0..4 {
            let is_out = outsel == 0 || (outsel == 1 && ch < 3) || (outsel == 2 && ch == 3);
            if !is_out {
                continue;
            }
            let is_pm = pm == 1 || (pm == 2 && ch < 3) || (pm == 3 && ch == 3);
            res[ch] = if rep || is_pm { c[ch] * al } else { c[ch] * al + src[ch] * (1.0 - al) };
        }
        let mk = mix_ * mask_at(mask_t, x, y, minv);
        mix4(src, res, mk)
    });
}
