//! Optical flow: for each pixel of image A, where it went in image B (dense, in pixels).
//!
//! Coarse to fine on a pyramid (2 × 2 averages down to about 16 pixels): at each level the
//! flow of the level above, doubled, is refined by iterative Lucas–Kanade (image B warped by
//! the current flow, gradients of A, normal equations summed over a window), then cleaned by a
//! 3 × 3 median (outliers) and a light blur (holes in flat areas filled from around).
//! Intensities are compressed (log) so that highlights do not dominate.

use rayon::prelude::*;

#[derive(Clone)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}

impl Img {
    /// Luminance (scene-linear) → compressed intensities.
    pub fn from_luma(w: usize, h: usize, l: &[f32]) -> Img {
        Img { w, h, v: l.iter().map(|x| (1.0 + 8.0 * x.max(0.0)).ln()).collect() }
    }

    fn at(&self, x: i64, y: i64) -> f32 {
        let x = x.clamp(0, self.w as i64 - 1) as usize;
        let y = y.clamp(0, self.h as i64 - 1) as usize;
        self.v[y * self.w + x]
    }

    /// Bilinear sample at (x, y), pixel centres at integers, clamped at the edges.
    pub fn sample(&self, x: f32, y: f32) -> f32 {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let a = self.at(x0, y0) + (self.at(x0 + 1, y0) - self.at(x0, y0)) * fx;
        let b = self.at(x0, y0 + 1) + (self.at(x0 + 1, y0 + 1) - self.at(x0, y0 + 1)) * fx;
        a + (b - a) * fy
    }

    fn down(&self) -> Img {
        let (w, h) = ((self.w / 2).max(1), (self.h / 2).max(1));
        let v = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as i64 * 2, (i / w) as i64 * 2);
                0.25 * (self.at(x, y) + self.at(x + 1, y) + self.at(x, y + 1) + self.at(x + 1, y + 1))
            })
            .collect();
        Img { w, h, v }
    }

    /// [1 2 1] / 4 in both directions.
    fn soften(&self) -> Img {
        let (w, h) = (self.w, self.h);
        let tmp: Vec<f32> = (0..w * h).into_par_iter().map(|i| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            0.25 * self.at(x - 1, y) + 0.5 * self.at(x, y) + 0.25 * self.at(x + 1, y)
        }).collect();
        let t = Img { w, h, v: tmp };
        let v = (0..w * h).into_par_iter().map(|i| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            0.25 * t.at(x, y - 1) + 0.5 * t.at(x, y) + 0.25 * t.at(x, y + 1)
        }).collect();
        Img { w, h, v }
    }
}

/// Box sums over a (2r + 1)² window of 5 interleaved channels.
fn box_sum(src: &[[f32; 5]], w: usize, h: usize, r: usize) -> Vec<[f32; 5]> {
    let rows: Vec<[f32; 5]> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let row = &src[y * w..(y + 1) * w];
            let mut out = vec![[0.0f32; 5]; w];
            let mut acc = [0.0f32; 5];
            let at = |x: i64| row[x.clamp(0, w as i64 - 1) as usize];
            for x in -(r as i64)..=(r as i64) {
                let v = at(x);
                for k in 0..5 {
                    acc[k] += v[k];
                }
            }
            for (x, o) in out.iter_mut().enumerate() {
                *o = acc;
                let (add, sub) = (at(x as i64 + r as i64 + 1), at(x as i64 - r as i64));
                for k in 0..5 {
                    acc[k] += add[k] - sub[k];
                }
            }
            out
        })
        .collect();
    (0..w)
        .into_par_iter()
        .map(|x| {
            let at = |y: i64| rows[y.clamp(0, h as i64 - 1) as usize * w + x];
            let mut col = vec![[0.0f32; 5]; h];
            let mut acc = [0.0f32; 5];
            for y in -(r as i64)..=(r as i64) {
                let v = at(y);
                for k in 0..5 {
                    acc[k] += v[k];
                }
            }
            for (y, o) in col.iter_mut().enumerate() {
                *o = acc;
                let (add, sub) = (at(y as i64 + r as i64 + 1), at(y as i64 - r as i64));
                for k in 0..5 {
                    acc[k] += add[k] - sub[k];
                }
            }
            col
        })
        .collect::<Vec<_>>()
        .into_iter()
        .enumerate()
        .fold(vec![[0.0f32; 5]; w * h], |mut out, (x, col)| {
            for (y, v) in col.into_iter().enumerate() {
                out[y * w + x] = v;
            }
            out
        })
}

/// 3 × 3 median of each component, then a [1 2 1] blur.
fn clean(f: &[[f32; 2]], w: usize, h: usize) -> Vec<[f32; 2]> {
    let at = |x: i64, y: i64| f[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize];
    let med: Vec<[f32; 2]> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            let mut r = [0.0; 2];
            for (k, rk) in r.iter_mut().enumerate() {
                let mut v = [0.0f32; 9];
                let mut n = 0;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        v[n] = at(x + dx, y + dy)[k];
                        n += 1;
                    }
                }
                v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                *rk = v[4];
            }
            r
        })
        .collect();
    let at = |x: i64, y: i64| med[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize];
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            let mut r = [0.0f32; 2];
            for dy in -1..=1i64 {
                for dx in -1..=1i64 {
                    let wgt = [0.25, 0.5, 0.25][(dx + 1) as usize] * [0.25, 0.5, 0.25][(dy + 1) as usize];
                    let v = at(x + dx, y + dy);
                    r[0] += v[0] * wgt;
                    r[1] += v[1] * wgt;
                }
            }
            r
        })
        .collect()
}

/// Flow from `a` to `b` (same size): displacement of each pixel of `a`, in pixels.
pub fn flow(a: &Img, b: &Img) -> Vec<[f32; 2]> {
    estimate(a, b, false)
}

/// `flow` for noisy images: at each level, a pixel keeps what the refinement found only where it
/// brings the two images clearly closer (over the window) than what it started from and than no
/// motion at all. In noise or in a texture too fine for a coarse level the refinement follows
/// chance likenesses, and each level carried them on to the next, tens of pixels away in the end.
pub fn flow_checked(a: &Img, b: &Img) -> Vec<[f32; 2]> {
    estimate(a, b, true)
}

/// How much further apart (sum of squared differences) the images may be with the motion a level
/// started from, or with none, and have it kept instead of the refined one.
const KEEP_START: f32 = 1.2;

fn estimate(a: &Img, b: &Img, checked: bool) -> Vec<[f32; 2]> {
    // pyramids
    let mut pa = vec![a.soften()];
    let mut pb = vec![b.soften()];
    while pa.last().unwrap().w.min(pa.last().unwrap().h) > 32 {
        let (na, nb) = (pa.last().unwrap().down(), pb.last().unwrap().down());
        pa.push(na);
        pb.push(nb);
    }
    let mut f: Vec<[f32; 2]> = vec![[0.0; 2]; pa.last().unwrap().w * pa.last().unwrap().h];
    for lv in (0..pa.len()).rev() {
        let (ia, ib) = (&pa[lv], &pb[lv]);
        let (w, h) = (ia.w, ia.h);
        if lv + 1 < pa.len() {
            // the coarser flow, doubled
            let (cw, ch) = (pa[lv + 1].w, pa[lv + 1].h);
            let coarse = Img { w: cw, h: ch, v: f.iter().map(|v| v[0]).collect() };
            let coarse_y = Img { w: cw, h: ch, v: f.iter().map(|v| v[1]).collect() };
            f = (0..w * h)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = ((i % w) as f32, (i / w) as f32);
                    let (cx, cy) = ((x + 0.5) * cw as f32 / w as f32 - 0.5, (y + 0.5) * ch as f32 / h as f32 - 0.5);
                    [coarse.sample(cx, cy) * w as f32 / cw as f32, coarse_y.sample(cx, cy) * h as f32 / ch as f32]
                })
                .collect();
        }
        // gradients of A (central differences)
        let g: Vec<[f32; 2]> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as i64, (i / w) as i64);
                [0.5 * (ia.at(x + 1, y) - ia.at(x - 1, y)), 0.5 * (ia.at(x, y + 1) - ia.at(x, y - 1))]
            })
            .collect();
        let start = if checked { f.clone() } else { Vec::new() };
        let iters = if lv == 0 { 3 } else { 5 };
        for _ in 0..iters {
            let prod: Vec<[f32; 5]> = (0..w * h)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = ((i % w) as f32, (i / w) as f32);
                    let it = ib.sample(x + f[i][0], y + f[i][1]) - ia.v[i];
                    let (gx, gy) = (g[i][0], g[i][1]);
                    [gx * gx, gx * gy, gy * gy, gx * it, gy * it]
                })
                .collect();
            let s = box_sum(&prod, w, h, 3);
            f.par_iter_mut().zip(s.par_iter()).for_each(|(fv, s)| {
                let [a11, a12, a22, b1, b2] = *s;
                // a little damping keeps flat areas still
                let reg = 1e-4 + 0.01 * (a11 + a22);
                let (a11, a22) = (a11 + reg, a22 + reg);
                let det = a11 * a22 - a12 * a12;
                if det > 1e-12 {
                    let du = -(a22 * b1 - a12 * b2) / det;
                    let dv = -(a11 * b2 - a12 * b1) / det;
                    fv[0] += du.clamp(-2.0, 2.0);
                    fv[1] += dv.clamp(-2.0, 2.0);
                }
            });
            f = clean(&f, w, h);
        }
        if checked {
            let apart: Vec<[f32; 5]> = (0..w * h)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = ((i % w) as f32, (i / w) as f32);
                    let d = |m: [f32; 2]| (ib.sample(x + m[0], y + m[1]) - ia.v[i]).powi(2);
                    [d(f[i]), d(start[i]), d([0.0; 2]), 0.0, 0.0]
                })
                .collect();
            let s = box_sum(&apart, w, h, 3);
            f.par_iter_mut().zip(&s).zip(&start).for_each(|((fv, s), start)| {
                let mut least = s[0] * KEEP_START;
                for (apart, m) in [(s[1], *start), (s[2], [0.0; 2])] {
                    if apart < least {
                        (*fv, least) = (m, apart);
                    }
                }
            });
            f = clean(&f, w, h);
        }
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(w: usize, h: usize, dx: f32, dy: f32) -> Img {
        let v = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 - dx, (i / w) as f32 - dy);
                0.3 + 0.12 * (x * 0.21).sin() * (y * 0.17).cos() + 0.1 * ((x + y) * 0.043).sin() + 0.08 * (x * 0.071 - y * 0.113).cos() + 0.05 * ((x * 0.37).sin() * (y * 0.29).sin())
            })
            .collect();
        Img { w, h, v }
    }

    #[test]
    fn decalage_retrouve() {
        let (w, h) = (320, 200);
        for (dx, dy) in [(3.3f32, -1.7f32), (-14.6, 9.2), (0.4, 0.25)] {
            let a = pattern(w, h, 0.0, 0.0);
            let b = pattern(w, h, dx, dy);
            let f = flow(&a, &b);
            // interior (the edges see pixels coming in from outside)
            let mut s = [0.0f64; 2];
            let mut n = 0.0;
            for y in 40..h - 40 {
                for x in 50..w - 50 {
                    let v = f[y * w + x];
                    s[0] += v[0] as f64;
                    s[1] += v[1] as f64;
                    n += 1.0;
                }
            }
            let (mx, my) = (s[0] / n, s[1] / n);
            assert!((mx - dx as f64).abs() < 0.08 && (my - dy as f64).abs() < 0.08, "shift ({dx}, {dy}): found ({mx:.3}, {my:.3})");
        }
    }

    /// A still image under noise drawn anew: the checked flow stays about where it is; the plain one
    /// goes off by pixels where the pattern is finer than the coarse levels. On a clean shift it finds
    /// it as the plain one does.
    #[test]
    fn checked_flow_is_not_led_away_by_noise() {
        let (w, h) = (300usize, 280usize);
        let noise = |i: usize, seed: u32| {
            let mut v = (i as u32).wrapping_mul(0x9E37_79B1) ^ seed.wrapping_mul(0x85EB_CA77);
            for m in [0x2C1B_3C6Du32, 0x297A_2D39] {
                v = (v ^ (v >> 15)).wrapping_mul(m);
            }
            (v ^ (v >> 16)) as f32 / u32::MAX as f32 - 0.5
        };
        let still = |seed: u32| {
            let l: Vec<f32> = (0..w * h).map(|i| 0.35 + 0.15 * ((i % w) as f32 * 0.21).sin() * ((i / w) as f32 * 0.17).cos() + 0.06 * noise(i, seed)).collect();
            Img::from_luma(w, h, &l)
        };
        let far = |f: &[[f32; 2]]| f.iter().map(|v| v[0].hypot(v[1]) as f64).sum::<f64>() / f.len() as f64;
        let (a, b) = (still(1), still(2));
        let (plain, checked) = (far(&flow(&a, &b)), far(&flow_checked(&a, &b)));
        assert!(checked < 0.4 && checked < plain, "plain {plain:.2} px, checked {checked:.2} px");
        let (w, h) = (320, 200);
        let f = flow_checked(&pattern(w, h, 0.0, 0.0), &pattern(w, h, -14.6, 9.2));
        let inner: Vec<[f32; 2]> = (40..h - 40).flat_map(|y| f[y * w + 50..y * w + w - 50].to_vec()).map(|v| [v[0] + 14.6, v[1] - 9.2]).collect();
        assert!(far(&inner) < 0.15, "{}", far(&inner));
    }
}
