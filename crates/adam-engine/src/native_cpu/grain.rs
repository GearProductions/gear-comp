//! `k_grain`: the Digital Film's procedural grain, tile by tile (dfilm::grain::gpu_grain).
//!
//! The WGSL draws the white noise of each tap of each pixel's window again (a hash, a log, a
//! cosine) and its Gaussian weight (an exp): here the noise of a term is drawn once per point of
//! the tile and its margin, the weights once per term, then each pixel sums the same products in
//! the same order. L pixels of a row at a time, without a branch nor a call (log and cosine from
//! `vmath`): SIMD, as lavapipe's.
use super::color::{per_lanes, L};
use super::px::*;
use super::vmath;
use super::Cx;
use crate::Job;
use adam_core::TILE;
use rayon::prelude::*;

#[inline(always)]
fn gr_hash(x: u32) -> u32 {
    let mut v = x;
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^= v >> 16;
    v
}

/// `gr_white`: the white noise (standard normal) of point (x, y) for `key`.
#[inline(always)]
fn gr_white(key: u32, x: i32, y: i32) -> f32 {
    let h1 = gr_hash(key ^ gr_hash(x as u32 ^ gr_hash(y as u32 ^ 0x85eb_ca6b)));
    let h2 = gr_hash(h1 ^ 0x68e3_1da4);
    // (below 2^24: as i32, the conversion SSE2 has)
    let u1 = (((h1 >> 8) as i32) as f32 + 0.5) / 16777216.0;
    let u2 = ((h2 >> 8) as i32) as f32 / 16777216.0;
    (-2.0 * vmath::ln(u1)).sqrt() * vmath::cos(std::f32::consts::TAU * u2)
}

/// Window radius beyond which a term is not computed here (the WGSL would loop for minutes).
const R_MAX: i32 = 512;

/// One term: its weights per channel and how its value is made.
struct Term {
    wgt: [f32; 3],
    kind: TermKind,
}

enum TermKind {
    /// Radius 0: the white noise of the pixel.
    White { key: u32 },
    /// The normalized Gaussian of radius r (weights `w`) over noise grid `g` (`Grid`).
    Gauss { r: i32, w: Vec<f32>, norm: f32, g: usize },
    /// The noise on a lattice (a node every q pixels): `Lattice`.
    Lattice(Box<Lattice>),
}

/// A term on a lattice: per column of the tile its first node and its 2r + 2 weights (and their
/// sum), the same per row, and the white noise of the nodes the tile reaches.
struct Lattice {
    n: usize,
    cols: Vec<(usize, Vec<f32>, f32)>,
    rows: Vec<(usize, Vec<f32>, f32)>,
    side: usize,
    v: Vec<f32>,
}

impl Lattice {
    fn new(key: u32, s: f32, r: i32, q: u32, x0: i32, y0: i32) -> Lattice {
        let k2 = -0.5 / (s * s);
        // per pixel of an axis from `o`: its node c, its weights over c − r ..= c + r + 1, their sum
        let axis = |o: i32| -> Vec<(i32, Vec<f32>, f32)> {
            (0..TILE as i32)
                .map(|i| {
                    let u = ((o + i) as f32 + 0.5) / q as f32 - 0.5;
                    let c = u.floor() as i32;
                    let f = u - c as f32;
                    let w: Vec<f32> = (-r..=r + 1).map(|d| (k2 * (d as f32 - f) * (d as f32 - f)).exp()).collect();
                    let mut sum = 0.0f32;
                    for &v in &w {
                        sum += v;
                    }
                    (c, w, sum)
                })
                .collect()
        };
        let (ax, ay) = (axis(x0), axis(y0));
        // the nodes reached: from the first pixel's c − r to the last's c + r + 1, the same both ways
        let (gx, gy) = (ax[0].0 - r, ay[0].0 - r);
        let side = (ax[TILE as usize - 1].0 - ax[0].0).max(ay[TILE as usize - 1].0 - ay[0].0) as usize + 2 * r as usize + 2;
        let mut v = vec![0.0f32; side * side];
        v.par_chunks_mut(side).enumerate().for_each(|(row, line)| {
            for (col, v) in line.iter_mut().enumerate() {
                *v = gr_white(key, gx + col as i32, gy + row as i32);
            }
        });
        let at = |a: Vec<(i32, Vec<f32>, f32)>, g: i32| a.into_iter().map(|(c, w, s)| ((c - r - g) as usize, w, s)).collect();
        Lattice { n: 2 * r as usize + 2, cols: at(ax, gx), rows: at(ay, gy), side, v }
    }

    /// The pixel (x, y) of the tile, the WGSL's sums in its order.
    #[inline(always)]
    fn at(&self, x: usize, y: usize) -> f32 {
        let (cx, wx, nx) = &self.cols[x];
        let (cy, wy, ny) = &self.rows[y];
        let mut v = 0.0f32;
        for (dy, &gy) in wy.iter().enumerate() {
            let line = &self.v[(cy + dy) * self.side + cx..][..self.n];
            let mut row = 0.0f32;
            for (dx, &w) in wx.iter().enumerate() {
                row += w * line[dx];
            }
            v += gy * row;
        }
        v / (nx * ny)
    }
}

/// The white noise of a key over the tile and `r` around it (r: the widest window of the terms
/// that use this key; the terms of a sharpened grain share their key).
struct Grid {
    key: u32,
    r: i32,
    side: usize,
    v: Vec<f32>,
}

/// `k_grain`: pad0 terms in aux at pad2 (flow, σ, radius, weights r, g, b), pad1 the seed;
/// output the noise rgb, alpha 1.
pub(super) fn grain_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let (x0, y0) = ((j.tx * TILE) as i32, (j.ty * TILE) as i32);
    let room = (aux.len() as u64).saturating_sub(j.pad2 as u64) / 6;
    let nterms = (j.pad0 as u64).min(room) as u32;
    let mut terms = Vec::with_capacity(nterms as usize);
    let mut grids: Vec<Grid> = Vec::new();
    for t in 0..nterms {
        let base = j.pad2 + t * 6;
        let key = gr_hash(j.pad1 ^ gr_hash(ax(aux, base).wrapping_add(64u32.wrapping_mul(j.level)).wrapping_add(0x9e37_79b9)));
        let s = axf(aux, base + 1);
        let word = ax(aux, base + 2);
        let (r, q) = ((word & 0xffff) as i32, word >> 16);
        let wgt = [axf(aux, base + 3), axf(aux, base + 4), axf(aux, base + 5)];
        let kind = if q > 1 {
            // (beyond R_MAX: never here, see `grain_accepts`)
            TermKind::Lattice(Box::new(Lattice::new(key, s, r.min(R_MAX), q, x0, y0)))
        } else if r == 0 {
            // (the term's noise is drawn per pixel)
            TermKind::White { key }
        } else {
            let r = r.min(R_MAX);
            let k2 = -0.5 / (s * s);
            let w: Vec<f32> = (-r..=r).map(|d| (k2 * (d * d) as f32).exp()).collect();
            // (the noise of the window: a grid computed below)
            let mut norm = 0.0f32;
            for &v in &w {
                norm += v;
            }
            let g = match grids.iter().position(|g| g.key == key) {
                Some(g) => {
                    grids[g].r = grids[g].r.max(r);
                    g
                }
                None => {
                    grids.push(Grid { key, r, side: 0, v: Vec::new() });
                    grids.len() - 1
                }
            };
            TermKind::Gauss { r, w, norm, g }
        };
        terms.push(Term { wgt, kind });
    }
    for g in &mut grids {
        // rows in parallel
        let (key, r) = (g.key, g.r);
        g.side = (TILE as i32 + 2 * r) as usize;
        g.v = vec![0.0f32; g.side * g.side];
        g.v.par_chunks_mut(g.side).enumerate().for_each(|(row, line)| {
            let y = y0 - r + row as i32;
            for (col, v) in line.iter_mut().enumerate() {
                *v = gr_white(key, x0 - r + col as i32, y);
            }
        });
    }
    per_lanes(out, [], |x, y, []| {
        let mut acc = [[0.0f32; L]; 3];
        for t in &terms {
            let mut v = [0.0f32; L];
            match &t.kind {
                TermKind::White { key } => {
                    for (i, v) in v.iter_mut().enumerate() {
                        *v = gr_white(*key, x0 + (x as usize + i) as i32, y0 + y as i32);
                    }
                }
                TermKind::Lattice(l) => {
                    for (i, v) in v.iter_mut().enumerate() {
                        *v = l.at(x as usize + i, y as usize);
                    }
                }
                TermKind::Gauss { r, w, norm, g } => {
                    let g = &grids[*g];
                    // the window's first point in the grid
                    let m = (g.r - r) as usize;
                    let n = w.len();
                    for (dy, &gy) in w.iter().enumerate() {
                        let row = &g.v[(m + y as usize + dy) * g.side + m + x as usize..][..n + L - 1];
                        // the L sums side by side, each in the WGSL's order
                        let mut sum = [0.0f32; L];
                        for (dx, &wx) in w.iter().enumerate() {
                            let taps = &row[dx..dx + L];
                            for i in 0..L {
                                sum[i] += wx * taps[i];
                            }
                        }
                        for i in 0..L {
                            v[i] += gy * sum[i];
                        }
                    }
                    for v in &mut v {
                        *v /= norm * norm;
                    }
                }
            }
            for c in 0..3 {
                for i in 0..L {
                    acc[c][i] += t.wgt[c] * v[i];
                }
            }
        }
        std::array::from_fn(|i| [acc[0][i], acc[1][i], acc[2][i], 1.0])
    });
}

/// The terms' radii are all within R_MAX (beyond, the WGSL kernel runs).
pub(super) fn grain_accepts(jobs: &[Job], aux: &[u32]) -> bool {
    jobs.iter().all(|j| (0..j.pad0.min(4096)).all(|t| (ax(aux, j.pad2.wrapping_add(t * 6 + 2)) & 0xffff) as i32 <= R_MAX))
}
