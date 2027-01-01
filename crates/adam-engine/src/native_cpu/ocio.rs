//! `k_ocio`: the OCIO node's plan (curves before, matrix, 3D LUT, curves after), its header and
//! tables in aux.
use super::color::{mask_of, per_px, px_of};
use super::px::*;
use super::Cx;
use crate::Job;

const OC_K: f32 = 4096.0;

/// WGSL `sign`: 0 for 0 (Rust's `signum` gives ±1).
#[inline]
fn wsign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

#[inline]
fn oc_slog(x: f32) -> f32 {
    wsign(x) * (1.0 + x.abs() * OC_K).log2()
}

#[inline]
fn oc_sexp(s: f32) -> f32 {
    wsign(s) * (s.abs().exp2() - 1.0) / OC_K
}

/// One table of curves: aux offset, nodes, domain (slog).
#[derive(Clone, Copy)]
struct Curves {
    o: u32,
    n: u32,
    dom: f32,
}

impl Curves {
    /// `oc_curve`: channel `c` of x.
    #[inline]
    fn one(&self, aux: &[u32], x: f32, c: u32) -> f32 {
        let n1 = self.n.wrapping_sub(1);
        let u = clampf((oc_slog(x) + self.dom) / (2.0 * self.dom), 0.0, 1.0) * n1 as f32;
        let i = (u as u32).min(self.n.wrapping_sub(2));
        let f = u - i as f32;
        let k = self.o.wrapping_add(i.wrapping_mul(3)).wrapping_add(c);
        let a = axf(aux, k);
        let b = axf(aux, k.wrapping_add(3));
        a + (b - a) * f
    }

    #[inline]
    fn apply(&self, aux: &[u32], v: [f32; 3]) -> [f32; 3] {
        [self.one(aux, v[0], 0), self.one(aux, v[1], 1), self.one(aux, v[2], 2)]
    }
}

/// The 3D LUT: aux offset, size, shaper bounds, flags.
struct Lut {
    o: u32,
    n: u32,
    lo: f32,
    hi: f32,
    tetra: bool,
    slog_in: bool,
    slog_out: bool,
}

impl Lut {
    /// `oc_at`: the entry (r, g, b).
    #[inline]
    fn at(&self, aux: &[u32], r: u32, g: u32, b: u32) -> [f32; 3] {
        let n = self.n;
        let i = self.o.wrapping_add(r.wrapping_mul(n).wrapping_add(g).wrapping_mul(n).wrapping_add(b).wrapping_mul(3));
        [axf(aux, i), axf(aux, i.wrapping_add(1)), axf(aux, i.wrapping_add(2))]
    }

    /// `oc_lut`.
    fn apply(&self, aux: &[u32], v: [f32; 3]) -> [f32; 3] {
        let mut x = v;
        if self.slog_in {
            x = x.map(oc_slog);
        }
        let n1 = self.n.wrapping_sub(1) as f32;
        let n2 = self.n.wrapping_sub(2);
        let s: [f32; 3] = x.map(|c| clampf((c - self.lo) / (self.hi - self.lo), 0.0, 1.0) * n1);
        let i: [u32; 3] = s.map(|c| (c as u32).min(n2));
        let f: [f32; 3] = std::array::from_fn(|k| s[k] - i[k] as f32);
        let (ix, iy, iz) = (i[0], i[1], i[2]);
        let (x1, y1, z1) = (ix.wrapping_add(1), iy.wrapping_add(1), iz.wrapping_add(1));
        let c000 = self.at(aux, ix, iy, iz);
        let c111 = self.at(aux, x1, y1, z1);
        // a·p + b·q + c·r + d·s, vec3 by vec3 as the WGSL sums them
        let sum4 = |a: f32, p: [f32; 3], b: f32, q: [f32; 3], c: f32, r: [f32; 3], d: f32, t: [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|k| a * p[k] + b * q[k] + c * r[k] + d * t[k])
        };
        let (fx, fy, fz) = (f[0], f[1], f[2]);
        let mut r: [f32; 3] = if self.tetra {
            // the same six cases as Lut3::eval
            if fx > fy {
                if fy > fz {
                    sum4(1.0 - fx, c000, fx - fy, self.at(aux, x1, iy, iz), fy - fz, self.at(aux, x1, y1, iz), fz, c111)
                } else if fx > fz {
                    sum4(1.0 - fx, c000, fx - fz, self.at(aux, x1, iy, iz), fz - fy, self.at(aux, x1, iy, z1), fy, c111)
                } else {
                    sum4(1.0 - fz, c000, fz - fx, self.at(aux, ix, iy, z1), fx - fy, self.at(aux, x1, iy, z1), fy, c111)
                }
            } else if fz > fy {
                sum4(1.0 - fz, c000, fz - fy, self.at(aux, ix, iy, z1), fy - fx, self.at(aux, ix, y1, z1), fx, c111)
            } else if fz > fx {
                sum4(1.0 - fy, c000, fy - fz, self.at(aux, ix, y1, iz), fz - fx, self.at(aux, ix, y1, z1), fx, c111)
            } else {
                sum4(1.0 - fy, c000, fy - fx, self.at(aux, ix, y1, iz), fx - fz, self.at(aux, x1, y1, iz), fz, c111)
            }
        } else {
            let lerp = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] { std::array::from_fn(|k| a[k] * (1.0 - t) + b[k] * t) };
            let c00 = lerp(c000, self.at(aux, x1, iy, iz), fx);
            let c10 = lerp(self.at(aux, ix, y1, iz), self.at(aux, x1, y1, iz), fx);
            let c01 = lerp(self.at(aux, ix, iy, z1), self.at(aux, x1, iy, z1), fx);
            let c11 = lerp(self.at(aux, ix, y1, z1), c111, fx);
            let c0 = lerp(c00, c10, fy);
            let c1 = lerp(c01, c11, fy);
            lerp(c0, c1, fz)
        };
        if self.slog_out {
            r = r.map(oc_sexp);
        }
        r
    }
}

/// `k_ocio`: header at pad2 (ocio_node::header: flags, mix, matrix and offset, the tables'
/// offsets and sizes, the LUT's shaper bounds, the curves' domain); input a[4], mask b[4].
pub(super) fn ocio_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let h = j.pad2;
    let hw = |k: u32| ax(aux, h.wrapping_add(k));
    let hf = |k: u32| axf(aux, h.wrapping_add(k));
    let flags = hw(0);
    let dom = hf(22);
    let pre = Curves { o: hw(14), n: hw(15), dom };
    let post = Curves { o: hw(16), n: hw(17), dom };
    let m: [f32; 12] = std::array::from_fn(|k| hf(2 + k as u32));
    let lut = Lut { o: hw(18), n: hw(19), lo: hf(20), hi: hf(21), tetra: flags & 64 != 0, slog_in: flags & 128 != 0, slog_out: flags & 256 != 0 };
    let mix_ = clampf(hf(1), 0.0, 1.0);
    let inv = if flags & 32 != 0 { 1.0 } else { 0.0 };
    let (st, mt) = (cx.tile(j.a[4]), cx.tile(j.b[4]));
    per_px(out, [st, mt], |x, [st, mt]| {
        let src = px_of(st, x, [0.0; 4]);
        let a = src[3];
        let unp = flags & 16 != 0 && a > 0.0;
        let mut v = [src[0], src[1], src[2]];
        if unp {
            v = v.map(|c| c / a);
        }
        if flags & 1 != 0 {
            v = pre.apply(aux, v);
        }
        if flags & 2 != 0 {
            v = [
                m[0] * v[0] + m[1] * v[1] + m[2] * v[2] + m[9],
                m[3] * v[0] + m[4] * v[1] + m[5] * v[2] + m[10],
                m[6] * v[0] + m[7] * v[1] + m[8] * v[2] + m[11],
            ];
        }
        if flags & 4 != 0 {
            v = lut.apply(aux, v);
        }
        if flags & 8 != 0 {
            v = post.apply(aux, v);
        }
        if unp {
            v = v.map(|c| c * a);
        }
        let k = mask_of(mt, x, inv) * mix_;
        if k <= 0.0 {
            src
        } else if k < 1.0 {
            [src[0] + (v[0] - src[0]) * k, src[1] + (v[1] - src[1]) * k, src[2] + (v[2] - src[2]) * k, a]
        } else {
            [v[0], v[1], v[2], a]
        }
    });
}
