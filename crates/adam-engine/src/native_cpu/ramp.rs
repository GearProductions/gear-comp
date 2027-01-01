//! `k_ramp`, `k_rampp`, `k_datamask`: the Ramp, the Ramp_P (a ramp along a position pass) and the
//! DataMask (a shape in a data pass).
use super::px::*;
use super::Cx;
use crate::{Job, NONE};
use adam_core::TILE;

/// `ramp_profile`, with log(0.5) / log(m) of the job's midpoint computed once (`mid_exp`).
struct Profile {
    m: f32,
    exp: f32,
    interp: u32,
}

impl Profile {
    fn new(mid: f32, interp: u32) -> Self {
        let m = clampf(mid, 0.01, 0.99);
        Self { m, exp: 0.5f32.ln() / m.ln(), interp }
    }

    #[inline]
    fn at(&self, t_in: f32) -> f32 {
        let mut t = clampf(t_in, 0.0, 1.0);
        if (self.m - 0.5).abs() > 1e-4 && t > 0.0 {
            t = t.powf(self.exp);
        }
        match self.interp {
            1 => t * t * (3.0 - 2.0 * t),
            2 => t * t,
            3 => 1.0 - (1.0 - t) * (1.0 - t),
            _ => t,
        }
    }
}

/// `RAMP_SPREAD_REF`: the reference size of the free-form points.
const RAMP_SPREAD_REF: f32 = 200.0;

const T: usize = TILE as usize;

/// A free-form vertex of the aux data: x, y, colour, size.
struct Vertex {
    p: [f32; 2],
    c: V4,
    r: f32,
}

/// The over of colour c onto src.
#[inline]
fn over(c: V4, src: V4) -> V4 {
    [c[0] * c[3] + src[0] * (1.0 - c[3]), c[1] * c[3] + src[1] * (1.0 - c[3]), c[2] * c[3] + src[2] * (1.0 - c[3]), c[3] + src[3] * (1.0 - c[3])]
}

/// The free form's sums over a row of pixels, one vertex at a time over the row's pixels (which
/// the compiler vectorises): per pixel the shader's operations in its order, what a vertex shares
/// along the row (its constants, its y distance) computed once.
struct FreeRow {
    c: [[f32; T]; 4],
    acc: [[f32; T]; 4],
    wsum: [f32; T],
    best: [f32; T],
    near: [f32; T],
}

impl FreeRow {
    /// The sums of the row, in the processor's widest vectors where it has them (AVX2: twice
    /// SSE2's lanes; the same operations, the compiler fuses no multiply-add either way).
    fn of(verts: &[Vertex], pts: bool, soft: bool, xs: &[f32; T], py: f32) -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2 (checked above)
            return unsafe { Self::new_avx2(verts, pts, soft, xs, py) };
        }
        Self::new(verts, pts, soft, xs, py)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn new_avx2(verts: &[Vertex], pts: bool, soft: bool, xs: &[f32; T], py: f32) -> Self {
        Self::new(verts, pts, soft, xs, py)
    }

    #[inline(always)]
    fn new(verts: &[Vertex], pts: bool, soft: bool, xs: &[f32; T], py: f32) -> Self {
        let mut f = FreeRow { c: [[0.0; T]; 4], acc: [[0.0; T]; 4], wsum: [0.0; T], best: [1e30; T], near: [1e30; T] };
        let n = verts.len();
        for k in 0..n {
            if pts || k + 1 == n {
                // (the weights of the lone points only: a line's end point adds none)
                if pts && soft {
                    f.point::<true>(&verts[k], xs, py);
                } else {
                    f.point::<false>(&verts[k], xs, py);
                }
                if pts {
                    continue;
                }
                break;
            }
            if soft {
                f.segment::<true>(&verts[k], &verts[k + 1], xs, py);
            } else {
                f.segment::<false>(&verts[k], &verts[k + 1], xs, py);
            }
        }
        f
    }

    /// A lone point (or a line's last one) over the row; `SOFT`: its weights summed.
    #[inline(always)]
    fn point<const SOFT: bool>(&mut self, va: &Vertex, xs: &[f32; T], py: f32) {
        let a = va.p;
        let wy = py - a[1];
        let wy2 = wy * wy;
        let sa = RAMP_SPREAD_REF / va.r;
        let rr = va.r * va.r;
        for x in 0..T {
            let wx = xs[x] - a[0];
            let dd = wx * wx + wy2;
            let de = dd * sa * sa;
            self.near[x] = self.near[x].min(dd / rr);
            if SOFT {
                let wt = 1.0 / (de * de + 1e-3);
                for i in 0..4 {
                    self.acc[i][x] += wt * va.c[i];
                }
                self.wsum[x] += wt;
            }
            let take = de < self.best[x];
            self.best[x] = if take { de } else { self.best[x] };
            for i in 0..4 {
                self.c[i][x] = if take { va.c[i] } else { self.c[i][x] };
            }
        }
    }

    /// The segment from va to vb over the row; `SOFT`: its weights summed.
    #[inline(always)]
    fn segment<const SOFT: bool>(&mut self, va: &Vertex, vb: &Vertex, xs: &[f32; T], py: f32) {
        let a = va.p;
        let wy = py - a[1];
        let ab = [vb.p[0] - a[0], vb.p[1] - a[1]];
        let abab = (ab[0] * ab[0] + ab[1] * ab[1]).max(1e-9);
        let len = (ab[0] * ab[0] + ab[1] * ab[1]).sqrt();
        for x in 0..T {
            let wx = xs[x] - a[0];
            let u = clampf((wx * ab[0] + wy * ab[1]) / abab, 0.0, 1.0);
            let hx = xs[x] - (a[0] + ab[0] * u);
            let hy = py - (a[1] + ab[1] * u);
            let dd = hx * hx + hy * hy;
            let r = mix1(va.r, vb.r, u);
            let sr = RAMP_SPREAD_REF / r;
            let de = dd * sr * sr;
            self.near[x] = self.near[x].min(dd / (r * r));
            let m: V4 = std::array::from_fn(|i| mix1(va.c[i], vb.c[i], u));
            if SOFT {
                let wt = len / (de * de + 1e-3);
                for i in 0..4 {
                    self.acc[i][x] += wt * m[i];
                }
                self.wsum[x] += wt;
            }
            let take = de < self.best[x];
            self.best[x] = if take { de } else { self.best[x] };
            for i in 0..4 {
                self.c[i][x] = if take { m[i] } else { self.c[i][x] };
            }
        }
    }
}

/// `k_ramp`: a linear or radial gradient from p[0..2] to p[2..4] (p[4]; profile p[5], midpoint
/// p[6], colours p[7..11], p[11..15]), or the free form (p[4] = 2: pad3 vertices at aux[pad2],
/// flags p[15]: soft, lone points, fade); over the input a[4] when there is one.
pub(super) fn ramp_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let st = cx.tile(j.a[4]);
    let has_input = j.a[4] != NONE;
    let pix = (1u32 << j.level) as f32;
    let p0 = [j.p[0], j.p[1]];
    let d = [j.p[2] - p0[0], j.p[3] - p0[1]];
    let free = j.p[4] > 1.5;
    let radial = j.p[4] > 0.5;
    let prof = Profile::new(j.p[6], (j.p[5] + 0.5) as u32);
    let (c0, c1) = ([j.p[7], j.p[8], j.p[9], j.p[10]], [j.p[11], j.p[12], j.p[13], j.p[14]]);
    let flags = (j.p[15] + 0.5) as u32;
    let (soft, pts, fade) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
    let verts: Vec<Vertex> = if free {
        (0..j.pad3.min(aux.len() as u32))
            .map(|k| {
                let b = j.pad2.wrapping_add(7 * k);
                let f = |i: u32| axf(aux, b.wrapping_add(i));
                Vertex { p: [f(0), f(1)], c: [f(2), f(3), f(4), f(5)], r: f(6) }
            })
            .collect()
    } else {
        Vec::new()
    };
    let len_d = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1e-6);
    let dd_d = (d[0] * d[0] + d[1] * d[1]).max(1e-9);
    per_row(out, |y, row| {
        let xs: [f32; T] = std::array::from_fn(|x| ((j.tx * TILE + x as u32) as f32 + 0.5) * pix);
        let py = ((j.ty * TILE + y) as f32 + 0.5) * pix;
        let mut src = [[0f32; 4]; T];
        if has_input {
            load_row_or(st, y, &mut src, [0.0; 4]);
        }
        if free {
            let f = FreeRow::of(&verts, pts, soft, &xs, py);
            for (x, v) in row.iter_mut().enumerate() {
                let mut c: V4 = std::array::from_fn(|i| f.c[i][x]);
                if soft && f.wsum[x] > 0.0 {
                    c = std::array::from_fn(|i| f.acc[i][x] / f.wsum[x]);
                }
                if fade {
                    // full at the centre, zero at the circle's edge (soft fade)
                    let k = 1.0 - smoothstep(0.0, 1.0, f.near[x].sqrt());
                    c[3] *= k;
                    if !has_input {
                        for v in &mut c[..3] {
                            *v *= k;
                        }
                    }
                }
                *v = if has_input { over(c, src[x]) } else { c };
            }
        } else {
            let wy = py - p0[1];
            let t: [f32; T] = std::array::from_fn(|x| {
                let wx = xs[x] - p0[0];
                if radial {
                    (wx * wx + wy * wy).sqrt() / len_d
                } else {
                    (wx * d[0] + wy * d[1]) / dd_d
                }
            });
            for (x, v) in row.iter_mut().enumerate() {
                let c = mix4(c0, c1, prof.at(t[x]));
                *v = if has_input { over(c, src[x]) } else { c };
            }
        }
    });
}

/// `k_rampp`: the ramp along the position pass a[1] (float: the pair a[1], b[1] when p[9]) from
/// p[0..3] along p[3..6] (radial when p[6]; profile p[7], midpoint p[8]), the value alone (p[10])
/// or its colours (aux[pad2..pad2 + 8]) over the image a[0]; the image as is without a pass.
pub(super) fn rampp_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let st = cx.tile(j.a[0]);
    let (pa, pb) = (cx.tile(j.a[1]), cx.tile(j.b[1]));
    let no_pass = j.a[1] == NONE;
    let fl = j.p[9] > 0.5;
    let p0 = [j.p[0], j.p[1], j.p[2]];
    let d = [j.p[3], j.p[4], j.p[5]];
    let radial = j.p[6] > 0.5;
    let len_d = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-9);
    let dd_d = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1e-12);
    let prof = Profile::new(j.p[8], (j.p[7] + 0.5) as u32);
    let o = j.pad2;
    let c0: V4 = std::array::from_fn(|k| axf(aux, o.wrapping_add(k as u32)));
    let c1: V4 = std::array::from_fn(|k| axf(aux, o.wrapping_add(4 + k as u32)));
    per_pixel(out, |x, y| {
        let src = load_or(st, x, y, [0.0; 4]);
        if no_pass {
            return src;
        }
        let pos = match pa {
            None => [0.0; 4],
            Some(_) if fl => load_f(pa, pb, x, y),
            Some(t) => load(t, x, y),
        };
        let w = [pos[0] - p0[0], pos[1] - p0[1], pos[2] - p0[2]];
        let t = if radial { (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt() / len_d } else { (w[0] * d[0] + w[1] * d[1] + w[2] * d[2]) / dd_d };
        let v = prof.at(t);
        if j.p[10] > 0.5 {
            return [v; 4];
        }
        over(mix4(c0, c1, v), src)
    });
}

/// `std_smooth`: smoothstep; equal bounds: a step.
#[inline]
fn std_smooth(e0: f32, e1: f32, x: f32) -> f32 {
    if e1 <= e0 {
        return if x >= e1 { 1.0 } else { 0.0 };
    }
    let t = clampf((x - e0) / (e1 - e0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `k_datamask`: the DataMask's shape (sphere, cube or gradient, settings at aux[pad0]) in the
/// data pass of the 3 × 3 tiles around the job's (a[k], b[k]: b the float pair's second slot),
/// times the gizmo mask (pad3 = 1: its 3 × 3 tiles at aux[pad2]); the filter (setting 6) blends
/// in its 3 × 3 dilation.
pub(super) fn datamask_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let dp: [f32; 27] = std::array::from_fn(|i| axf(aux, j.pad0.wrapping_add(i as u32)));
    // the data's tiles, resolved once: (rg or half, ba; NONE b: half)
    let data: [(Option<&[u32]>, Option<&[u32]>, bool); 9] = std::array::from_fn(|k| (cx.tile(j.a[k]), cx.tile(j.b[k]), j.b[k] != NONE));
    let masked = j.pad3 != 0;
    let masks: [Option<&[u32]>; 9] = std::array::from_fn(|k| if masked { cx.tile(ax(aux, j.pad2.wrapping_add(k as u32))) } else { None });
    let pos = [dp[7], dp[8], dp[9]];
    let gradient = dp[0] > 1.5;
    let cube = dp[0] > 0.5;
    let to_rgb = dp[5] > 0.5;
    let axis = [dp[22] - pos[0], dp[23] - pos[1], dp[24] - pos[2]];
    let axis_dd = dot3(axis, axis).max(1e-12);
    let prof = Profile::new(dp[26], (dp[25] + 0.5) as u32);
    let rows = [[dp[13], dp[14], dp[15]], [dp[16], dp[17], dp[18]], [dp[19], dp[20], dp[21]]];
    let sz = [dp[10], dp[11], dp[12]];
    let (rmin, rmax) = (dp[1], dp[2]);
    let (invert, thr) = (dp[4] > 0.5, dp[3]);
    let shape = |gx: i32, gy: i32| -> V4 {
        let (n, x, y) = nb_index(j, gx, gy);
        let v = if (0..=8).contains(&n) {
            match data[n as usize] {
                (None, _, _) => [0.0; 4],
                (Some(t), _, false) => load(t, x as u32, y as u32),
                (s0, s1, true) => load_f(s0, s1, x as u32, y as u32),
            }
        } else {
            [0.0; 4]
        };
        let d = [v[0] - pos[0], v[1] - pos[1], v[2] - pos[2]];
        if gradient {
            // from pos (0) to end (1), the Ramp's profile and midpoint
            let ga = prof.at(dot3(d, axis) / axis_dd);
            return if to_rgb { [ga; 4] } else { [d[0], d[1], d[2], ga] };
        }
        let l = [dot3(rows[0], d), dot3(rows[1], d), dot3(rows[2], d)];
        let a = if cube {
            let s = |i: usize| std_smooth(0.0, rmax - rmin, clampf(rmax * sz[i] - l[i].abs(), 0.0, rmax * sz[i]));
            s(0) * s(1) * s(2)
        } else {
            let ls = [l[0] * sz[0], l[1] * sz[1], l[2] * sz[2]];
            std_smooth(0.0, rmax - rmin, rmax - dot3(ls, ls).sqrt())
        };
        if to_rgb {
            [a; 4]
        } else {
            [l[0], l[1], l[2], a]
        }
    };
    let mask = |gx: i32, gy: i32| -> f32 {
        if !masked {
            return 1.0;
        }
        let (n, x, y) = nb_index(j, gx, gy);
        if !(0..=8).contains(&n) {
            return 0.0;
        }
        let Some(t) = masks[n as usize] else { return 0.0 };
        let mut m = load(t, x as u32, y as u32)[3];
        if invert {
            m = 1.0 - m;
        }
        if m < 0.0 {
            return 0.0;
        }
        if m > thr {
            return 1.0;
        }
        m
    };
    let filter = j.pad3 == 1 && dp[6] > 0.5;
    per_pixel(out, |x, y| {
        let (gx, gy) = ((j.tx * TILE + x) as i32, (j.ty * TILE + y) as i32);
        let mc = mask(gx, gy);
        let rc = shape(gx, gy).map(|v| v * mc);
        if !filter {
            return rc;
        }
        // gizmo filter: mask × mix(dilate(R), R, mask) with R = shape × mask
        let mut mx = [-1e30f32; 4];
        for dy in -1..=1 {
            for dx in -1..=1 {
                let m = mask(gx + dx, gy + dy);
                let s = shape(gx + dx, gy + dy);
                for c in 0..4 {
                    mx[c] = mx[c].max(s[c] * m);
                }
            }
        }
        mix4(mx, rc, mc).map(|v| v * mc)
    });
}
