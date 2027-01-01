//! `k_expr`: the Expression node (expr.rs), its compiled program run as a stack machine per pixel.
use super::px::*;
use super::Cx;
use crate::Job;
use adam_core::TILE;

#[inline]
fn ex_b(v: bool) -> f32 {
    if v {
        1.0
    } else {
        0.0
    }
}

/// WGSL `sign`.
#[inline]
fn sign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// WGSL `pow` as the shader computes it, exp2(y · log2(x)), for its special values: NaN below 0,
/// and at 0 or infinity where y · log2(x) is 0 × ∞.
fn ex_pow(x: f32, y: f32) -> f32 {
    if x < 0.0 || x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    if x == 0.0 || x.is_infinite() || y.is_infinite() {
        return (y * x.log2()).exp2();
    }
    x.powf(y)
}

/// `ex_f1`: the one-argument functions; sinh and cosh by their exponential definitions, as the
/// shader compiler expands them.
fn ex_f1(i: u32, x: f32) -> f32 {
    match i {
        0 => x.abs(),
        1 => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                x * 0.0
            }
        }
        2 => x.floor(),
        3 => x.ceil(),
        4 => x - x.floor(),
        5 => sign(x) * (x.abs() + 0.5).floor(),
        6 => x.trunc(),
        7 => x.sqrt(),
        8 => x.exp(),
        9 => x.exp2(),
        10 => x.ln(),
        11 => x.log2(),
        12 => x.sin(),
        13 => x.cos(),
        14 => x.tan(),
        15 => x.asin(),
        16 => x.acos(),
        17 => x.atan(),
        18 => (x.exp() - (-x).exp()) * 0.5,
        19 => (x.exp() + (-x).exp()) * 0.5,
        20 => x.tanh(),
        21 => x * 0.017453292,
        22 => x * 57.29578,
        23 => 1.0 / x.sqrt(),
        24 => x.log2() * std::f32::consts::LOG10_2,
        _ => 0.0,
    }
}

fn ex_f2(i: u32, x: f32, y: f32) -> f32 {
    match i {
        0 => x - y * (x / y).floor(),
        1 => ex_pow(x, y),
        2 => x.atan2(y),
        3 => ex_b(y >= x),
        4 => (x * x + y * y).sqrt(),
        _ => 0.0,
    }
}

fn ex_f3(i: u32, x: f32, y: f32, z: f32) -> f32 {
    match i {
        0 => x.max(y).min(z),
        1 => x + (y - x) * z,
        2 => {
            let t = clampf((z - x) / (y - x), 0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        3 => 0.272229 * x + 0.674082 * y + 0.0536895 * z,
        _ => 0.0,
    }
}

const NST: usize = 34;
const NREG: usize = 36;

/// An index into a shader array of n elements: past the end it reads and writes the last
/// element, as the compiled shader clamps it.
#[inline]
fn at(i: u32, n: usize) -> usize {
    (i as usize).min(n - 1)
}

/// `k_expr`: the program of the aux block at pad2 (expr::EXPR_HDR header, then the code) on the
/// image a[8], layers k in a[2k], a[2k + 1] (two slots when float), mix and mask b[4].
pub(super) fn expr_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let h = |i: u32| ax(aux, o.wrapping_add(i));
    let hf = |i: u32| axf(aux, o.wrapping_add(i));
    let src_t = cx.tile(j.a[8]);
    let mask_t = cx.tile(j.b[4]);
    // the layers read: (slot, second slot, float); past the 4th, the shader's loop writes the
    // last layer again from a[8]
    let nl = h(4);
    let mut layers: Vec<(usize, u32, u32, bool)> =
        (0..nl.min(4)).map(|k| (k as usize, j.a[2 * k as usize], j.a[2 * k as usize + 1], h(k) == 1)).collect();
    if nl > 4 {
        layers.push((3, j.a[8], j.a[8], h(nl - 1) == 1));
    }
    let unpremult = h(5) == 1;
    let mix_ = clampf(hf(6), 0.0, 1.0);
    let invert = if h(7) == 1 { 1.0 } else { 0.0 };
    let frame = hf(8);
    let (width, height, sc) = (hf(9), hf(10), hf(11));
    let n = h(12);
    let c0 = o.wrapping_add(16);
    let code: Vec<u32> = (0..n.min(aux.len() as u32)).map(|i| ax(aux, c0.wrapping_add(i))).collect();
    per_pixel(out, |px, py| {
        let src = load_or(src_t, px, py, [0.0; 4]);
        let mut lay = [[0f32; 4]; 4];
        for &(k, s0, s1, fl) in &layers {
            lay[k] = ex_layer(cx, s0, s1, fl, px, py);
        }
        let un = unpremult && src[3] > 0.0;
        let mut reg = [0f32; NREG];
        reg[..4].copy_from_slice(&src);
        if un {
            for r in &mut reg[..3] {
                *r /= src[3];
            }
        }
        // x y: pixel centre at full resolution, origin at bottom left
        let fx = ((j.tx * TILE + px) as f32 + 0.5) * sc;
        let fy = height - ((j.ty * TILE + py) as f32 + 0.5) * sc;
        let mut st = [0f32; NST];
        let mut sp = 0u32;
        let mut i = 0usize;
        while i < code.len() {
            let w = code[i];
            let op = w & 255;
            let a = w >> 8;
            i += 1;
            let top = |sp: u32, k: u32| at(sp.wrapping_sub(k), NST);
            match op {
                0 => {
                    st[at(sp, NST)] = f32::from_bits(code.get(i).copied().unwrap_or_else(|| ax(aux, c0.wrapping_add(i as u32))));
                    i += 1;
                    sp = sp.wrapping_add(1);
                }
                1 => {
                    st[at(sp, NST)] = reg[at(a, NREG)];
                    sp = sp.wrapping_add(1);
                }
                2 => {
                    sp = sp.wrapping_sub(1);
                    reg[at(a, NREG)] = st[at(sp, NST)];
                }
                3 => {
                    st[at(sp, NST)] = lay[at(a / 4, 4)][(a % 4) as usize];
                    sp = sp.wrapping_add(1);
                }
                4 => {
                    st[at(sp, NST)] = match a {
                        0 => fx,
                        1 => fy,
                        2 => fx / width,
                        3 => fy / height,
                        4 => width,
                        5 => height,
                        _ => frame,
                    };
                    sp = sp.wrapping_add(1);
                }
                5 => {
                    let t = top(sp, 1);
                    st[t] = -st[t];
                }
                6 => {
                    let t = top(sp, 1);
                    st[t] = ex_b(st[t] == 0.0);
                }
                20 => {
                    let (c, x, y) = (st[top(sp, 3)], st[top(sp, 2)], st[top(sp, 1)]);
                    sp = sp.wrapping_sub(2);
                    st[top(sp, 1)] = if c != 0.0 { x } else { y };
                }
                21 => {
                    let t = top(sp, 1);
                    st[t] = ex_f1(a, st[t]);
                }
                23 => {
                    let (x, y, z) = (st[top(sp, 3)], st[top(sp, 2)], st[top(sp, 1)]);
                    sp = sp.wrapping_sub(2);
                    st[top(sp, 1)] = ex_f3(a, x, y, z);
                }
                24 | 25 => {
                    let mut v = st[top(sp, a)];
                    for k in 1..a.min(1 << 12) {
                        let q = st[at(sp.wrapping_sub(a).wrapping_add(k), NST)];
                        if op == 24 {
                            if q < v {
                                v = q;
                            }
                        } else if q > v {
                            v = q;
                        }
                    }
                    sp = sp.wrapping_sub(a.wrapping_sub(1));
                    st[top(sp, 1)] = v;
                }
                _ => {
                    // binary operations
                    let y = st[top(sp, 1)];
                    let x = st[top(sp, 2)];
                    sp = sp.wrapping_sub(1);
                    let r = match op {
                        7 => x + y,
                        8 => x - y,
                        9 => x * y,
                        10 => x / y,
                        11 => x - y * (x / y).trunc(),
                        12 => ex_b(x < y),
                        13 => ex_b(x <= y),
                        14 => ex_b(x > y),
                        15 => ex_b(x >= y),
                        16 => ex_b(x == y),
                        17 => ex_b(x != y),
                        18 => ex_b(x != 0.0 && y != 0.0),
                        19 => ex_b(x != 0.0 || y != 0.0),
                        22 => ex_f2(a, x, y),
                        _ => 0.0,
                    };
                    st[top(sp, 1)] = r;
                }
            }
        }
        let mut v = [reg[0], reg[1], reg[2], reg[3]];
        if un {
            for c in &mut v[..3] {
                *c *= reg[3];
            }
        }
        let m = mix_ * mask_at(mask_t, px, py, invert);
        std::array::from_fn(|c| src[c] + (v[c] - src[c]) * m)
    });
}
