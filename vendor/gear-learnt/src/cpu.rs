//! The network on the CPU, one tile at a time: plain loops, the reference the GPU path is checked
//! against (and the training's own forward pass, layer for layer).

use crate::{Inputs, Net};
use rayon::prelude::*;

/// Channels × height × width, channel-major.
pub(crate) struct T {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub d: Vec<f32>,
}

impl T {
    fn zeros(c: usize, h: usize, w: usize) -> T {
        T { c, h, w, d: vec![0.0; c * h * w] }
    }
    fn plane(&self) -> usize {
        self.h * self.w
    }
}

/// A convolution `k × k`, `stride`, zero padding `pad` (out = (in + 2 pad - k) / stride + 1).
fn conv(net: &Net, x: &T, name: &str, k: usize, stride: usize, pad: usize) -> T {
    let wt = net.w(&format!("{name}.weight"));
    let b = net.w(&format!("{name}.bias"));
    let cout = b.len();
    assert_eq!(wt.len(), cout * x.c * k * k, "{name}");
    let (h, w) = ((x.h + 2 * pad - k) / stride + 1, (x.w + 2 * pad - k) / stride + 1);
    let mut o = T::zeros(cout, h, w);
    let plane = h * w;
    o.d.par_chunks_mut(plane).enumerate().for_each(|(co, out)| {
        out.fill(b[co]);
        for ci in 0..x.c {
            let src = &x.d[ci * x.plane()..(ci + 1) * x.plane()];
            for ky in 0..k {
                for kx in 0..k {
                    let wv = wt[((co * x.c + ci) * k + ky) * k + kx];
                    if wv == 0.0 {
                        continue;
                    }
                    for y in 0..h {
                        let iy = (y * stride + ky) as isize - pad as isize;
                        if iy < 0 || iy >= x.h as isize {
                            continue;
                        }
                        let row = &src[iy as usize * x.w..(iy as usize + 1) * x.w];
                        let orow = &mut out[y * w..(y + 1) * w];
                        for (xo, ov) in orow.iter_mut().enumerate() {
                            let ix = (xo * stride + kx) as isize - pad as isize;
                            if ix >= 0 && ix < x.w as isize {
                                *ov += wv * row[ix as usize];
                            }
                        }
                    }
                }
            }
        }
    });
    o
}

/// A depthwise 3 × 3 convolution, zero padding 1.
fn dw(net: &Net, x: &T, name: &str) -> T {
    let wt = net.w(&format!("{name}.weight"));
    let b = net.w(&format!("{name}.bias"));
    let (h, w) = (x.h, x.w);
    let mut o = T::zeros(x.c, h, w);
    o.d.par_chunks_mut(h * w).enumerate().for_each(|(c, out)| {
        let src = &x.d[c * h * w..(c + 1) * h * w];
        for y in 0..h {
            for xo in 0..w {
                let mut s = b[c];
                for ky in 0..3 {
                    let iy = y as isize + ky as isize - 1;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    for kx in 0..3 {
                        let ix = xo as isize + kx as isize - 1;
                        if ix >= 0 && ix < w as isize {
                            s += wt[c * 9 + ky * 3 + kx] * src[iy as usize * w + ix as usize];
                        }
                    }
                }
                out[y * w + xo] = s;
            }
        }
    });
    o
}

/// Layer norm over the channels, per pixel (eps 1e-6, biased variance).
fn ln(net: &Net, x: &T, name: &str) -> T {
    let g = net.w(&format!("{name}.w"));
    let bb = net.w(&format!("{name}.b"));
    let plane = x.plane();
    let mut o = T::zeros(x.c, x.h, x.w);
    let cols: Vec<(usize, Vec<f32>)> = (0..plane)
        .into_par_iter()
        .map(|p| {
            let v: Vec<f32> = (0..x.c).map(|c| x.d[c * plane + p]).collect();
            let mu = v.iter().sum::<f32>() / x.c as f32;
            let var = v.iter().map(|a| (a - mu) * (a - mu)).sum::<f32>() / x.c as f32;
            let r = 1.0 / (var + 1e-6).sqrt();
            (p, v.iter().enumerate().map(|(c, a)| (a - mu) * r * g[c] + bb[c]).collect())
        })
        .collect();
    for (p, v) in cols {
        for (c, a) in v.into_iter().enumerate() {
            o.d[c * plane + p] = a;
        }
    }
    o
}

/// The first half of the channels times the second.
fn gate(x: &T) -> T {
    let c = x.c / 2;
    let plane = x.plane();
    T { c, h: x.h, w: x.w, d: (0..c * plane).map(|i| x.d[i] * x.d[i + c * plane]).collect() }
}

/// `x + y × s` (s per channel).
fn add_scaled(x: &T, y: &T, s: &[f32]) -> T {
    let plane = x.plane();
    T { c: x.c, h: x.h, w: x.w, d: x.d.iter().zip(&y.d).enumerate().map(|(i, (a, b))| a + b * s[i / plane]).collect() }
}

fn add(x: &T, y: &T) -> T {
    T { c: x.c, h: x.h, w: x.w, d: x.d.iter().zip(&y.d).map(|(a, b)| a + b).collect() }
}

/// A NAFNet block without its channel attention.
fn block(net: &Net, x: T, name: &str) -> T {
    let y = dw(net, &conv(net, &ln(net, &x, &format!("{name}.n1")), &format!("{name}.p1"), 1, 1, 0), &format!("{name}.dw"));
    let x = add_scaled(&x, &conv(net, &gate(&y), &format!("{name}.p2"), 1, 1, 0), net.w(&format!("{name}.beta")));
    let y = conv(net, &ln(net, &x, &format!("{name}.n2")), &format!("{name}.f1"), 1, 1, 0);
    add_scaled(&x, &conv(net, &gate(&y), &format!("{name}.f2"), 1, 1, 0), net.w(&format!("{name}.gamma")))
}

fn blocks(net: &Net, mut x: T, name: &str, n: usize) -> T {
    for i in 0..n {
        x = block(net, x, &format!("{name}.{i}"));
    }
    x
}

fn up2(x: &T) -> T {
    let (h, w) = (2 * x.h, 2 * x.w);
    let mut o = T::zeros(x.c, h, w);
    for c in 0..x.c {
        for y in 0..h {
            for xx in 0..w {
                o.d[(c * h + y) * w + xx] = x.d[(c * x.h + y / 2) * x.w + xx / 2];
            }
        }
    }
    o
}

/// What the network takes, from a mosaic tile (`side × side`, its (0, 0) on the trained pattern):
/// the signed square root of the balanced mosaic, and its noise in that domain.
pub(crate) fn prepare(net: &Net, mosaic: &[f32], side: usize, inp: Inputs) -> (Vec<f32>, Vec<f32>) {
    let mut s = vec![0f32; side * side];
    let mut sig = vec![0f32; side * side];
    for y in 0..side {
        for x in 0..side {
            let col = net.pattern[(y % 6) * 6 + x % 6] as usize;
            let g = inp.wb[col];
            let m = mosaic[y * side + x];
            let v = m * g;
            let var = (inp.a * m.max(0.0) + inp.b) * g * g;
            s[y * side + x] = v.signum() * (v.abs() + 1e-8).sqrt();
            // a photosite at 0 with no noise floor: 0, not 0 / 0 (a NaN would spread over the tile)
            sig[y * side + x] = var.sqrt() / (2.0 * v.abs().max(var.sqrt()).max(1e-12).sqrt()) * inp.strength;
        }
    }
    (s, sig)
}

/// One tile through the network: 3 planes `side × side`, balanced, square-root domain.
pub(crate) fn forward(net: &Net, mosaic: &[f32], side: usize, inp: Inputs) -> Vec<f32> {
    assert!(side.is_multiple_of(6) && (side / net.pack).is_multiple_of(4) && mosaic.len() == side * side, "tile side");
    let k = net.pack;
    let (s, sig) = prepare(net, mosaic, side, inp);
    let (h, w) = (side / k, side / k);
    // pixel unshuffle: channel (place in the k × k block) for s, then sig, then the one-hot colour, then the grain
    let n = 2 * k * k + 3 * k * k + 1;
    let mut p = T::zeros(n, h, w);
    let plane = h * w;
    for y in 0..side {
        for x in 0..side {
            let q = (y % k) * k + x % k;
            let o = (y / k) * w + x / k;
            p.d[q * plane + o] = s[y * side + x];
            p.d[(k * k + q) * plane + o] = sig[y * side + x];
            let col = net.pattern[(y % 6) * 6 + x % 6] as usize;
            p.d[(2 * k * k + col * k * k + q) * plane + o] = 1.0;
        }
    }
    p.d[(n - 1) * plane..].fill(inp.grain);
    let x1 = blocks(net, conv(net, &p, "head", 3, 1, 1), "e1", net.enc[0]);
    let x2 = blocks(net, conv(net, &x1, "d1", 2, 2, 0), "e2", net.enc[1]);
    let x3 = blocks(net, conv(net, &x2, "d2", 2, 2, 0), "mid", net.mid);
    let y2 = blocks(net, add(&conv(net, &up2(&x3), "u2", 3, 1, 1), &x2), "x2", net.enc[1]);
    let y1 = blocks(net, add(&conv(net, &up2(&y2), "u1", 3, 1, 1), &x1), "x1", net.enc[0]);
    let t = conv(net, &y1, "tail", 3, 1, 1);
    // pixel shuffle: 3 k² channels to 3 at full resolution
    let mut o = T::zeros(3, side, side);
    for c in 0..3 {
        for y in 0..side {
            for x in 0..side {
                o.d[(c * side + y) * side + x] = t.d[((c * k * k + (y % k) * k + x % k) * h + y / k) * w + x / k];
            }
        }
    }
    // the refinement at full resolution: the picture, the noise, the grain
    let mut r = T::zeros(5, side, side);
    r.d[..3 * side * side].copy_from_slice(&o.d);
    r.d[3 * side * side..4 * side * side].copy_from_slice(&sig);
    r.d[4 * side * side..].fill(inp.grain);
    let relu = |mut t: T| {
        t.d.iter_mut().for_each(|v| *v = v.max(0.0));
        t
    };
    let mut hh = relu(conv(net, &r, "r1", 3, 1, 1));
    hh = relu(conv(net, &hh, "r2", 3, 1, 1));
    for i in 0..net.refine_depth - 1 {
        let c = relu(conv(net, &hh, &format!("rx.{i}"), 3, 1, 1));
        hh = add(&hh, &c);
    }
    add(&o, &conv(net, &hh, "r3", 3, 1, 1)).d
}

/// Every tensor the forward pass reads, with the size it expects (panics otherwise).
pub(crate) fn check(net: &Net) {
    let k2 = net.pack * net.pack;
    let [c1, c2, c3] = net.widths;
    let need = |name: &str, len: usize| assert_eq!(net.tensor(name).1, len, "{name}");
    let conv = |name: &str, cin: usize, cout: usize, k: usize| {
        need(&format!("{name}.weight"), cout * cin * k * k);
        need(&format!("{name}.bias"), cout);
    };
    let block = |name: &str, c: usize| {
        for n in ["n1", "n2"] {
            need(&format!("{name}.{n}.w"), c);
            need(&format!("{name}.{n}.b"), c);
        }
        need(&format!("{name}.beta"), c);
        need(&format!("{name}.gamma"), c);
        conv(&format!("{name}.p1"), c, 2 * c, 1);
        need(&format!("{name}.dw.weight"), 2 * c * 9);
        need(&format!("{name}.dw.bias"), 2 * c);
        conv(&format!("{name}.p2"), c, c, 1);
        conv(&format!("{name}.f1"), c, 2 * c, 1);
        conv(&format!("{name}.f2"), c, c, 1);
    };
    conv("head", 5 * k2 + 1, c1, 3);
    for (lvl, n, c) in [("e1", net.enc[0], c1), ("e2", net.enc[1], c2), ("mid", net.mid, c3), ("x2", net.enc[1], c2), ("x1", net.enc[0], c1)] {
        for i in 0..n {
            block(&format!("{lvl}.{i}"), c);
        }
    }
    conv("d1", c1, c2, 2);
    conv("d2", c2, c3, 2);
    conv("u2", c3, c2, 3);
    conv("u1", c2, c1, 3);
    conv("tail", c1, 3 * k2, 3);
    conv("r1", 5, net.refine, 3);
    conv("r2", net.refine, net.refine, 3);
    for i in 0..net.refine_depth - 1 {
        conv(&format!("rx.{i}"), net.refine, net.refine, 3);
    }
    conv("r3", net.refine, 3, 3);
}
