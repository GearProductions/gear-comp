//! The colour of an object alone in its soft edges (hair, leaves, fur, motion blur): where the
//! plate mixes the object with what is behind it, the plate's colour is the mix, so a matte
//! pulled with it keeps a rim of the background (the sky blue in the strands, the grass between
//! them). The object's own colour F and the background's B are estimated so that
//! plate = a F + (1 − a) B, both smooth where the coverage a is smooth: the multi-level method of
//! Germer, Uelwer, Conrad and Harmeling, "Fast Multi-Level Foreground Estimation" (ICPR 2020,
//! arXiv 2006.14970), solved coarse to fine, each level from the one before.
//!
//! For the Auto Cryptomatte, `edge_deltas` keeps, for the two strongest objects of each pixel, how
//! far their own colour is from the plate's (zero away from their soft edges): a Cryptomatte
//! node then gives a picked object its own colour in its edges.

use rayon::prelude::*;

/// Smoothness everywhere, and along the coverage's changes (the paper's ε and ω).
const REG: f32 = 1e-5;
const GRAD: f32 = 1.0;
/// Passes per level (Jacobi: every pixel from the previous pass, all at once), more on the small
/// levels where they are cheap.
const PASSES: usize = 20;
const PASSES_SMALL: usize = 10;
const SMALL: usize = 32;
/// Coverage counted as an edge (strictly between these).
const SOFT: (f32, f32) = (0.01, 0.99);
/// Plate around an object's edges given to the estimate (pixels): the colours near the edge on
/// both sides are what F and B are drawn from.
const MARGIN: usize = 64;

/// Nearest-neighbour resize of `c` channels.
fn nearest(src: &[f32], sw: usize, sh: usize, c: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0f32; dw * dh * c];
    out.par_chunks_mut(dw * c).enumerate().for_each(|(y, row)| {
        let sy = (y * sh / dh).min(sh - 1);
        for x in 0..dw {
            let sx = (x * sw / dw).min(sw - 1);
            row[x * c..(x + 1) * c].copy_from_slice(&src[(sy * sw + sx) * c..(sy * sw + sx + 1) * c]);
        }
    });
    out
}

/// The object's own colour F (rgb interleaved, w × h × 3) in a plate `img` (rgb interleaved,
/// linear) under its coverage `a` (w × h).
pub fn foreground(img: &[f32], a: &[f32], w: usize, h: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    // the plate's mean colour to start from (the 1 × 1 level)
    let n = (w * h) as f64;
    let mean: [f32; 3] = std::array::from_fn(|k| (img.par_chunks(3).map(|p| p[k] as f64).sum::<f64>() / n) as f32);
    let (mut f, mut b) = (mean.to_vec(), mean.to_vec());
    let (mut fw, mut fh) = (1usize, 1usize);
    let levels = (w.max(h) as f32).log2().ceil().max(0.0) as i32;
    for l in 0..=levels {
        let t = if levels == 0 { 1.0 } else { l as f32 / levels as f32 };
        let (lw, lh) = (((w as f32).powf(t).round() as usize).clamp(1, w), ((h as f32).powf(t).round() as usize).clamp(1, h));
        let im = if (lw, lh) == (w, h) { img.to_vec() } else { nearest(img, w, h, 3, lw, lh) };
        let al = if (lw, lh) == (w, h) { a.to_vec() } else { nearest(a, w, h, 1, lw, lh) };
        f = nearest(&f, fw, fh, 3, lw, lh);
        b = nearest(&b, fw, fh, 3, lw, lh);
        (fw, fh) = (lw, lh);
        let passes = if lw.min(lh) <= SMALL { PASSES_SMALL } else { PASSES };
        for _ in 0..passes {
            let mut nf = vec![0f32; lw * lh * 3];
            let mut nb = vec![0f32; lw * lh * 3];
            nf.par_chunks_mut(lw * 3).zip(nb.par_chunks_mut(lw * 3)).enumerate().for_each(|(y, (rf, rb))| {
                for x in 0..lw {
                    let i = y * lw + x;
                    let a0 = al[i].clamp(0.0, 1.0);
                    let a1 = 1.0 - a0;
                    let near = [(x, y.saturating_sub(1)), (x, (y + 1).min(lh - 1)), (x.saturating_sub(1), y), ((x + 1).min(lw - 1), y)];
                    let (mut a00, mut a11) = (a0 * a0, a1 * a1);
                    let a01 = a0 * a1;
                    let mut b0 = [0f32; 3];
                    let mut b1 = [0f32; 3];
                    for k in 0..3 {
                        b0[k] = a0 * im[i * 3 + k];
                        b1[k] = a1 * im[i * 3 + k];
                    }
                    for (nx, ny) in near {
                        let j = ny * lw + nx;
                        let d = REG + GRAD * (a0 - al[j].clamp(0.0, 1.0)).abs();
                        a00 += d;
                        a11 += d;
                        for k in 0..3 {
                            b0[k] += d * f[j * 3 + k];
                            b1[k] += d * b[j * 3 + k];
                        }
                    }
                    let inv = 1.0 / (a00 * a11 - a01 * a01);
                    for k in 0..3 {
                        rf[x * 3 + k] = (inv * (a11 * b0[k] - a01 * b1[k])).max(0.0);
                        rb[x * 3 + k] = (inv * (a00 * b1[k] - a01 * b0[k])).max(0.0);
                    }
                }
            });
            (f, b) = (nf, nb);
        }
    }
    f
}

/// For a Cryptomatte at w × h (`ranks`: 2 × RANKS planes, per rank its ID as float bits and its
/// coverage, strongest first) over a plate `lin` (rgb interleaved, linear): per pixel, how far
/// the own colour of the rank 0 and rank 1 objects is from the plate's in their soft edges, 0
/// elsewhere. Six planes: R, G, B of rank 0, then of rank 1.
pub fn edge_deltas(lin: &[f32], w: usize, h: usize, ranks: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut out: Vec<Vec<f32>> = (0..6).map(|_| vec![0f32; w * h]).collect();
    if w == 0 || h == 0 || ranks.len() < 4 || lin.len() != w * h * 3 {
        return out;
    }
    let pairs = ranks.len() / 2;
    // each object's soft edges: their box (x0, y0, x1, y1), rows in parallel
    type Boxes = std::collections::HashMap<u32, [usize; 4]>;
    let merge = |mut m: Boxes, o: Boxes| {
        for (id, b) in o {
            m.entry(id).and_modify(|e| *e = [e[0].min(b[0]), e[1].min(b[1]), e[2].max(b[2]), e[3].max(b[3])]).or_insert(b);
        }
        m
    };
    let boxes: Boxes = (0..h)
        .into_par_iter()
        .fold(Boxes::new, |mut m, y| {
            for x in 0..w {
                let i = y * w + x;
                for r in 0..pairs {
                    let c = ranks[2 * r + 1][i];
                    if c > SOFT.0 && c < SOFT.1 {
                        let id = ranks[2 * r][i].to_bits();
                        m.entry(id).and_modify(|e| *e = [e[0].min(x), e[1].min(y), e[2].max(x), e[3].max(y)]).or_insert([x, y, x, y]);
                    }
                }
            }
            m
        })
        .reduce(Boxes::new, merge);
    let mut ids: Vec<(u32, [usize; 4])> = boxes.into_iter().collect();
    ids.sort_by_key(|(id, _)| *id);
    for (id, [x0, y0, x1, y1]) in ids {
        let (x0, y0) = (x0.saturating_sub(MARGIN), y0.saturating_sub(MARGIN));
        let (x1, y1) = ((x1 + MARGIN).min(w - 1), (y1 + MARGIN).min(h - 1));
        let (cw, ch) = (x1 - x0 + 1, y1 - y0 + 1);
        // the object's coverage and the plate over its box
        let mut a = vec![0f32; cw * ch];
        let mut img = vec![0f32; cw * ch * 3];
        a.par_chunks_mut(cw).zip(img.par_chunks_mut(cw * 3)).enumerate().for_each(|(yy, (ra, ri))| {
            let row = (y0 + yy) * w;
            for xx in 0..cw {
                let i = row + x0 + xx;
                ra[xx] = (0..pairs).filter(|&r| ranks[2 * r][i].to_bits() == id).map(|r| ranks[2 * r + 1][i]).sum::<f32>().min(1.0);
                ri[xx * 3..xx * 3 + 3].copy_from_slice(&lin[i * 3..i * 3 + 3]);
            }
        });
        let f = foreground(&img, &a, cw, ch);
        // its colour kept where it is one of the two strongest of a pixel, in its soft edges
        let mut rows: Vec<Vec<&mut [f32]>> = (0..ch).map(|_| Vec::with_capacity(6)).collect();
        for p in out.iter_mut() {
            for (yy, r) in p[y0 * w..(y1 + 1) * w].chunks_mut(w).enumerate() {
                rows[yy].push(&mut r[x0..x0 + cw]);
            }
        }
        rows.into_par_iter().enumerate().for_each(|(yy, mut row)| {
            for xx in 0..cw {
                let i = (y0 + yy) * w + x0 + xx;
                let c = a[yy * cw + xx];
                if c <= SOFT.0 || c >= SOFT.1 {
                    continue;
                }
                for r in 0..2 {
                    if ranks[2 * r][i].to_bits() == id && ranks[2 * r + 1][i] > 0.0 {
                        for k in 0..3 {
                            row[r * 3 + k][xx] = f[(yy * cw + xx) * 3 + k] - lin[i * 3 + k];
                        }
                    }
                }
            }
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plate mixing `fg` over `bg` by coverage `a` (rgb interleaved).
    fn mix(a: &[f32], fg: [f32; 3], bg: [f32; 3]) -> Vec<f32> {
        a.iter().flat_map(|&c| [0, 1, 2].map(|k| c * fg[k] + (1.0 - c) * bg[k])).collect()
    }

    /// Red strands over a blue ground: the plate mixes them in the soft band, the own colour
    /// found there is the red.
    #[test]
    fn the_own_colour_comes_back_in_the_edge() {
        let (w, h) = (64, 32);
        let fg = [0.8f32, 0.1, 0.1];
        let bg = [0.1f32, 0.2, 0.9];
        let a: Vec<f32> = (0..w * h).map(|i| ((40.0 - (i % w) as f32) / 16.0).clamp(0.0, 1.0)).collect();
        let img = mix(&a, fg, bg);
        let f = foreground(&img, &a, w, h);
        // a pixel a quarter covered: the plate is mostly blue, the own colour red
        let i = 16 * w + 36;
        assert!((a[i] - 0.25).abs() < 1e-6);
        for k in 0..3 {
            assert!((f[i * 3 + k] - fg[k]).abs() < 0.05, "channel {k}: {} for {}", f[i * 3 + k], fg[k]);
        }
    }

    /// The deltas: the rank-0 object's own colour minus the plate in its soft edge, nothing in
    /// its solid inside nor where it is not among the two strongest.
    #[test]
    fn deltas_only_in_the_soft_edges() {
        let (w, h) = (64, 16);
        let fg = [0.8f32, 0.1, 0.1];
        let bg = [0.1f32, 0.2, 0.9];
        let a: Vec<f32> = (0..w * h).map(|i| ((40.0 - (i % w) as f32) / 16.0).clamp(0.0, 1.0)).collect();
        let lin = mix(&a, fg, bg);
        let (obj, back) = (f32::from_bits(7), f32::from_bits(9));
        // rank 0: the stronger of the two; rank 1: the other
        let mut ranks: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; w * h]).collect();
        for i in 0..w * h {
            let (s, t) = if a[i] >= 0.5 { ((obj, a[i]), (back, 1.0 - a[i])) } else { ((back, 1.0 - a[i]), (obj, a[i])) };
            ranks[0][i] = s.0;
            ranks[1][i] = s.1;
            ranks[2][i] = t.0;
            ranks[3][i] = t.1;
        }
        let d = edge_deltas(&lin, w, h, &ranks);
        // x = 36: a = 0.25, the object at rank 1, its delta brings the plate back to red
        let i = 8 * w + 36;
        for k in 0..3 {
            assert!((lin[i * 3 + k] + d[3 + k][i] - fg[k]).abs() < 0.05, "rank 1, channel {k}");
            assert!((lin[i * 3 + k] + d[k][i] - bg[k]).abs() < 0.05, "rank 0 (the ground), channel {k}");
        }
        // x = 10: solid object, nothing to change
        assert!((0..6).all(|p| d[p][8 * w + 10] == 0.0));
    }
}
