//! Demosaicing: the full colour image rebuilt from a sensor's mosaic, one colour per photosite.
//!
//! Written from the published descriptions of the methods (no code taken from other programs), so
//! the Gear applications depend on no one for it. No UI, no engine: a mosaic in, linear RGB out,
//! on every core (rayon).
//!
//! The mosaic: `w × h` linear values (black 0, white 1, white balance applied or not: the methods
//! work on ratios and differences of neighbours, a balanced mosaic gives cleaner edges), and the
//! colours of its 2 × 2 pattern ([`Bayer`]) or of its 6 × 6 one ([`XTrans`], demosaiced by
//! [`xtrans`]: see `xtrans.rs`).
//!
//! Methods ([`Method`]):
//! - `Bilinear`: each missing colour the mean of its nearest neighbours of that colour (the floor);
//! - `HamiltonAdams`: green interpolated along the edge (the direction of the smaller gradient,
//!   corrected by the second derivative of the colour of the site), red and blue as colour
//!   differences to green (J. F. Hamilton, J. E. Adams, 1997; the patent expired in 2014);
//! - `Gradient`: no hard choice of a direction. The difference green − colour is estimated along
//!   the rows and along the columns everywhere, then the four half-lines leaving a photosite
//!   (up, down, left, right) are mixed, each weighted by how little that difference varies on its
//!   side (I. Pekkucuksen, Y. Altunbasak, "Gradient based threshold free color filter array
//!   interpolation", ICIP 2010). Holds better in noise and on fine detail than one decision per
//!   photosite;
//! - `Residual`: the same mix, but the differences along the rows and the columns come from a
//!   residual interpolation: each colour is first predicted from the other one by a local linear
//!   fit (a guided filter), and only what the fit misses is interpolated (D. Kiku, Y. Monno,
//!   M. Tanaka, M. Okutomi, "Residual interpolation for color image demosaicking", ICIP 2013).
//!   Where colours are saturated, green and red no longer move together and the difference
//!   green − colour misleads; the local fit follows them. Red and blue are rebuilt the same way
//!   from the finished green, their residue interpolated along the edges. The half-lines average
//!   green − slope · colour, the slope being the local fit's, rather than green − colour: between
//!   two saturated colours green does not follow the colour (our own addition, explained in
//!   `residual.rs`). Computed by tiles that stay in the processor's cache.
//!
//! [`measure_noise`] measures the noise of a mosaic on the mosaic itself (variance = gain · value +
//! floor, for each colour); [`bayer_with`] hands it to `Residual`, which then keeps the noise of
//! one colour out of the others.
//!
//! [`measure_lateral`] measures the lens' lateral chromatic aberration on the mosaic (red and blue
//! not falling quite where green does, the coloured fringes of the edges away from the centre);
//! [`xtrans`] takes it out on the way.
//!
//! After any method, [`suppress_false_colour`] smooths the colour differences (R − G, B − G) by a
//! median, which removes most of the moiré colour on fine patterns at a small cost in colour detail.

use rayon::prelude::*;

mod fringe;
mod highlights;
mod lateral;
mod noise;
mod purple;
mod residual;
mod rim;
mod xtrans;

pub use highlights::{ceilings, rebuild_highlights};
pub use lateral::{measure_field, measure_lateral, take_out_field, Field, Lateral, Shift as FieldShift, SAMPLES as LATERAL_SAMPLES};
pub use fringe::defringe;
pub use purple::{take_out_purple, REACH as PURPLE_REACH};
pub use rim::{mend_rim, RIM};
pub use noise::{bayer_scale_noise, measure_noise, measure_noise_cells, measure_noise_plane, scale_spread, Noise, SCALES, WHITE_SCALES, XTRANS_SCALES};
pub use xtrans::{xtrans, XTrans};

/// A sensor's pattern of colours: what tells the colour of a photosite, whatever the pattern.
pub trait Pattern: Copy + Send + Sync {
    /// The colour of photosite (x, y): 0 red, 1 green, 2 blue.
    fn color(&self, x: usize, y: usize) -> usize;

    /// How many photosites of red, green and blue the pattern holds, out of how many.
    fn share(&self) -> ([usize; 3], usize);
}

/// The colours of a 2 × 2 Bayer pattern: of photosites (0, 0), (1, 0), (0, 1), (1, 1), 0 red,
/// 1 green, 2 blue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bayer(pub [u8; 4]);

impl Bayer {
    pub const RGGB: Bayer = Bayer([0, 1, 1, 2]);
    pub const BGGR: Bayer = Bayer([2, 1, 1, 0]);
    pub const GRBG: Bayer = Bayer([1, 0, 2, 1]);
    pub const GBRG: Bayer = Bayer([1, 2, 0, 1]);

    /// The colour of photosite (x, y).
    #[inline]
    pub fn color(&self, x: usize, y: usize) -> usize {
        self.0[(y & 1) * 2 + (x & 1)] as usize
    }

    /// A valid Bayer pattern: one red, one blue, two greens on a diagonal.
    pub fn is_valid(&self) -> bool {
        let n = |c| self.0.iter().filter(|&&k| k == c).count();
        n(0) == 1 && n(2) == 1 && n(1) == 2 && self.0[0] == self.0[3]
            || n(0) == 1 && n(2) == 1 && n(1) == 2 && self.0[1] == self.0[2]
    }
}

impl Pattern for Bayer {
    #[inline]
    fn color(&self, x: usize, y: usize) -> usize {
        Bayer::color(self, x, y)
    }

    fn share(&self) -> ([usize; 3], usize) {
        ([1, 2, 1], 4)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Bilinear,
    HamiltonAdams,
    Gradient,
    Residual,
}

/// The mosaic `cfa` (`w × h`, one value per photosite, pattern `bayer`) demosaiced by `method`:
/// `w × h` RGB pixels. Reads past the edges mirror the mosaic by two photosites, which keeps the
/// pattern's colours.
pub fn bayer(cfa: &[f32], w: usize, h: usize, bayer: Bayer, method: Method) -> Vec<[f32; 3]> {
    bayer_with(cfa, w, h, bayer, method, None)
}

/// [`bayer`], knowing the noise of the red, green and blue of the mosaic ([`measure_noise`]
/// measures it): `Residual` then tells what the noise explains from what the picture holds. The
/// other methods do not use it.
pub fn bayer_with(cfa: &[f32], w: usize, h: usize, bayer: Bayer, method: Method, noise: Option<[Noise; 3]>) -> Vec<[f32; 3]> {
    assert_eq!(cfa.len(), w * h, "mosaic size");
    assert!(w >= 4 && h >= 4, "mosaic smaller than 4 × 4");
    assert!(bayer.is_valid(), "not a Bayer pattern");
    let m = Mosaic { v: cfa, w, h, bayer };
    match method {
        Method::Bilinear => bilinear(&m),
        Method::HamiltonAdams => hamilton_adams(&m),
        Method::Gradient => mix_half_lines(&m, diff_second_derivative(&m), 5),
        Method::Residual => residual::residual(cfa, w, h, bayer, noise),
    }
}

struct Mosaic<'a> {
    v: &'a [f32],
    w: usize,
    h: usize,
    bayer: Bayer,
}

/// Mirrors coordinate `i` into 0..n by steps of 2 (the pattern kept).
#[inline]
fn mirror(i: i64, n: usize) -> usize {
    let n = n as i64;
    let mut i = i;
    while i < 0 {
        i += 2;
    }
    while i >= n {
        i -= 2;
    }
    i as usize
}

impl Mosaic<'_> {
    #[inline]
    fn at(&self, x: i64, y: i64) -> f32 {
        self.v[mirror(y, self.h) * self.w + mirror(x, self.w)]
    }

    #[inline]
    fn color(&self, x: i64, y: i64) -> usize {
        self.bayer.color(mirror(x, self.w), mirror(y, self.h))
    }
}

fn bilinear(m: &Mosaic) -> Vec<[f32; 3]> {
    let (w, h) = (m.w, m.h);
    let mut out = vec![[0f32; 3]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y = y as i64;
        for (x, px) in row.iter_mut().enumerate() {
            let x = x as i64;
            let mut s = [0f32; 3];
            let mut n = [0f32; 3];
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let c = m.color(x + dx, y + dy);
                    let wgt = [1.0, 2.0, 4.0][(dx == 0) as usize + (dy == 0) as usize];
                    s[c] += wgt * m.at(x + dx, y + dy);
                    n[c] += wgt;
                }
            }
            *px = [s[0] / n[0], s[1] / n[1], s[2] / n[2]];
        }
    });
    out
}

/// Hamilton-Adams: green first (directional, with the Laplacian of the site's own colour as a
/// correction), then red and blue as differences to that green, along the better direction too.
fn hamilton_adams(m: &Mosaic) -> Vec<[f32; 3]> {
    let (w, h) = (m.w, m.h);
    // 1. green everywhere
    let mut g = vec![0f32; w * h];
    g.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y = y as i64;
        for (x, o) in row.iter_mut().enumerate() {
            let x = x as i64;
            let c = m.at(x, y);
            if m.color(x, y) == 1 {
                *o = c;
                continue;
            }
            let lap_h = 2.0 * c - m.at(x - 2, y) - m.at(x + 2, y);
            let lap_v = 2.0 * c - m.at(x, y - 2) - m.at(x, y + 2);
            let dh = (m.at(x - 1, y) - m.at(x + 1, y)).abs() + lap_h.abs();
            let dv = (m.at(x, y - 1) - m.at(x, y + 1)).abs() + lap_v.abs();
            let gh = 0.5 * (m.at(x - 1, y) + m.at(x + 1, y)) + 0.25 * lap_h;
            let gv = 0.5 * (m.at(x, y - 1) + m.at(x, y + 1)) + 0.25 * lap_v;
            *o = if dh < dv {
                gh
            } else if dv < dh {
                gv
            } else {
                0.5 * (gh + gv)
            };
        }
    });
    let gat = |x: i64, y: i64| g[mirror(y, h) * w + mirror(x, w)];
    // the known red / blue minus green, at their own photosites
    let diff = |x: i64, y: i64| m.at(x, y) - gat(x, y);
    // 2. red and blue at the photosites of the other one: along the diagonal with the smaller
    // gradient (colour and green), as a colour difference
    let mut rb = vec![[0f32; 2]; w * h];
    rb.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y = y as i64;
        for (x, o) in row.iter_mut().enumerate() {
            let x = x as i64;
            let c = m.color(x, y);
            if c == 1 {
                continue;
            }
            // this site's own colour
            o[c / 2] = m.at(x, y);
            // the other colour, from the 4 diagonals
            let gc = gat(x, y);
            let d_p = (m.at(x - 1, y - 1) - m.at(x + 1, y + 1)).abs() + (2.0 * gc - gat(x - 1, y - 1) - gat(x + 1, y + 1)).abs();
            let d_q = (m.at(x + 1, y - 1) - m.at(x - 1, y + 1)).abs() + (2.0 * gc - gat(x + 1, y - 1) - gat(x - 1, y + 1)).abs();
            let e_p = 0.5 * (diff(x - 1, y - 1) + diff(x + 1, y + 1));
            let e_q = 0.5 * (diff(x + 1, y - 1) + diff(x - 1, y + 1));
            let e = if d_p < d_q {
                e_p
            } else if d_q < d_p {
                e_q
            } else {
                0.5 * (e_p + e_q)
            };
            o[1 - c / 2] = gc + e;
        }
    });
    // 3. red and blue at green photosites: the colour difference of the two neighbours that carry
    // it (left / right for one colour, above / below for the other)
    let mut out = vec![[0f32; 3]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i64;
        for (x, px) in row.iter_mut().enumerate() {
            let xi = x as i64;
            let gc = g[y * w + x];
            if m.color(xi, yi) != 1 {
                let v = rb[y * w + x];
                *px = [v[0], gc, v[1]];
                continue;
            }
            let rbat = |x: i64, y: i64, k: usize| rb[mirror(y, h) * w + mirror(x, w)][k] - gat(x, y);
            let mut o = [0f32; 2];
            for (k, ok) in o.iter_mut().enumerate() {
                // the neighbours left / right are of one colour, above / below of the other
                let horiz = m.color(xi - 1, yi) == 2 * k;
                *ok = gc + if horiz { 0.5 * (rbat(xi - 1, yi, k) + rbat(xi + 1, yi, k)) } else { 0.5 * (rbat(xi, yi - 1, k) + rbat(xi, yi + 1, k)) };
            }
            *px = [o[0], gc, o[1]];
        }
    });
    out
}

/// Green − colour along the row (0) and along the column (1), at every photosite: at a colour
/// site the green is interpolated (neighbours' mean, corrected by the site's second derivative),
/// at a green site the colour is.
fn diff_second_derivative(m: &Mosaic) -> Vec<[f32; 2]> {
    let w = m.w;
    let mut d = vec![[0f32; 2]; w * m.h];
    d.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y = y as i64;
        for (x, o) in row.iter_mut().enumerate() {
            let x = x as i64;
            let c = m.at(x, y);
            let eh = 0.5 * (m.at(x - 1, y) + m.at(x + 1, y)) + 0.25 * (2.0 * c - m.at(x - 2, y) - m.at(x + 2, y));
            let ev = 0.5 * (m.at(x, y - 1) + m.at(x, y + 1)) + 0.25 * (2.0 * c - m.at(x, y - 2) - m.at(x, y + 2));
            *o = if m.color(x, y) == 1 { [c - eh, c - ev] } else { [eh - c, ev - c] };
        }
    });
    d
}

/// From the differences green − colour along the rows and the columns (`d`), the image: the four
/// half-lines leaving a colour site mixed by how little the difference varies on their side
/// (gradient based, threshold free: Pekkucuksen and Altunbasak, 2010), then red and blue.
///
/// `reach`: how many photosites of a half-line are averaged (1 to 5). The article's 5 gives the
/// finest grey detail; where colours are saturated the difference is not constant that far and a
/// shorter reach is truer (measured on the bench: 3 is the best of both on photographs, the one
/// `Residual` takes).
fn mix_half_lines(m: &Mosaic, d: Vec<[f32; 2]>, reach: i64) -> Vec<[f32; 3]> {
    let (w, h) = (m.w, m.h);
    let idx = |x: i64, y: i64| mirror(y, h) * w + mirror(x, w);
    // 2. how much those differences vary: along the row, along the column
    let mut grad = vec![[0f32; 2]; w * h];
    grad.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y = y as i64;
        for (x, o) in row.iter_mut().enumerate() {
            let x = x as i64;
            *o = [(d[idx(x - 1, y)][0] - d[idx(x + 1, y)][0]).abs(), (d[idx(x, y - 1)][1] - d[idx(x, y + 1)][1]).abs()];
        }
    });
    // 3. at the colour sites: the four half-lines mixed. `delta`: green − the site's colour there
    // (nothing at green sites)
    let mut delta = vec![0f32; w * h];
    delta.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y = y as i64;
        for (x, o) in row.iter_mut().enumerate() {
            let x = x as i64;
            if m.color(x, y) == 1 {
                continue;
            }
            // up, down, left, right: the variation summed over the 5 × 5 on that side, the
            // difference averaged over the first `reach` photosites of the half-line
            let (mut sum, mut wsum) = (0f32, 0f32);
            for (sx, sy) in [(0i64, -1i64), (0, 1), (-1, 0), (1, 0)] {
                let k = (sx == 0) as usize;
                let (mut var, mut mean) = (0f32, 0f32);
                for a in 0..5i64 {
                    if a < reach {
                        mean += d[idx(x + sx * a, y + sy * a)][k];
                    }
                    for b in -2..=2i64 {
                        var += grad[idx(x + sx * a + sy * b, y + sy * a + sx * b)][k];
                    }
                }
                let wgt = 1.0 / (var * var + 1e-10);
                sum += wgt * mean / reach as f32;
                wsum += wgt;
            }
            *o = sum / wsum;
        }
    });
    // green everywhere
    let g: Vec<f32> = (0..w * h).into_par_iter().map(|i| if m.bayer.color(i % w, i / w) == 1 { m.v[i] } else { m.v[i] + delta[i] }).collect();
    // 4. red at blue sites and blue at red ones: green − colour from the diagonal neighbours (the
    // four nearest, sharpened by the eight next ones)
    let mut rb = vec![[0f32; 2]; w * h];
    rb.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y = y as i64;
        for (x, o) in row.iter_mut().enumerate() {
            let x = x as i64;
            let c = m.color(x, y);
            if c == 1 {
                continue;
            }
            o[c / 2] = m.at(x, y);
            let mut e = 0f32;
            for (dx, dy) in [(-1i64, -1i64), (1, -1), (-1, 1), (1, 1)] {
                e += 10.0 * delta[idx(x + dx, y + dy)] - delta[idx(x + dx, y + 3 * dy)] - delta[idx(x + 3 * dx, y + dy)];
            }
            o[1 - c / 2] = g[idx(x, y)] - e / 32.0;
        }
    });
    // 5. red and blue at green sites: green − colour of the four neighbours (two measured, two
    // from step 4)
    let mut out = vec![[0f32; 3]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as i64;
        for (x, px) in row.iter_mut().enumerate() {
            let xi = x as i64;
            let gc = g[y * w + x];
            if m.color(xi, yi) != 1 {
                let v = rb[y * w + x];
                *px = [v[0], gc, v[1]];
                continue;
            }
            let mut o = [0f32; 2];
            for (k, ok) in o.iter_mut().enumerate() {
                let e: f32 = [(0i64, -1i64), (0, 1), (-1, 0), (1, 0)].iter().map(|(dx, dy)| g[idx(xi + dx, yi + dy)] - rb[idx(xi + dx, yi + dy)][k]).sum();
                *ok = gc - 0.25 * e;
            }
            *px = [o[0], gc, o[1]];
        }
    });
    out
}

/// False colour suppression: R − G and B − G replaced by their 3 × 3 median, `passes` times (green
/// kept). Moiré colour on fine patterns mostly goes; real colour edges move by at most a pixel.
pub fn suppress_false_colour(img: &mut [[f32; 3]], w: usize, h: usize, passes: usize) {
    assert_eq!(img.len(), w * h, "image size");
    for _ in 0..passes {
        let src = img.to_vec();
        let at = |x: i64, y: i64| src[(y.clamp(0, h as i64 - 1) as usize) * w + x.clamp(0, w as i64 - 1) as usize];
        img.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let y = y as i64;
            for (x, px) in row.iter_mut().enumerate() {
                let x = x as i64;
                let g = px[1];
                for c in [0usize, 2] {
                    let mut d = [0f32; 9];
                    let mut k = 0;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let q = at(x + dx, y + dy);
                            d[k] = q[c] - q[1];
                            k += 1;
                        }
                    }
                    d.select_nth_unstable_by(4, |a, b| a.total_cmp(b));
                    px[c] = (g + d[4]).max(0.0);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mosaic_of(img: &[[f32; 3]], w: usize, b: Bayer) -> Vec<f32> {
        img.iter().enumerate().map(|(i, p)| p[b.color(i % w, i / w)]).collect()
    }

    #[test]
    fn flat_colour_is_exact() {
        let (w, h) = (16, 12);
        let img = vec![[0.3f32, 0.5, 0.2]; w * h];
        for b in [Bayer::RGGB, Bayer::BGGR, Bayer::GRBG, Bayer::GBRG] {
            for m in [Method::Bilinear, Method::HamiltonAdams, Method::Gradient, Method::Residual] {
                let out = bayer(&mosaic_of(&img, w, b), w, h, b, m);
                for p in &out {
                    for c in 0..3 {
                        assert!((p[c] - img[0][c]).abs() < 1e-6, "{b:?} {m:?}: {p:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn linear_ramp_is_exact_inside() {
        // a ramp in x with a constant colour offset: Hamilton-Adams and colour differences are exact
        let (w, h) = (56, 48);
        let img: Vec<[f32; 3]> = (0..w * h).map(|i| {
            let t = (i % w) as f32 / w as f32;
            [0.1 + t, 0.2 + t, 0.05 + t]
        }).collect();
        for b in [Bayer::RGGB, Bayer::GBRG] {
            for m in [Method::HamiltonAdams, Method::Gradient, Method::Residual] {
                let out = bayer(&mosaic_of(&img, w, b), w, h, b, m);
                // Residual: its local fits reach 10 photosites (the edges, mirrored, are not a ramp)
                let (edge, tol) = if m == Method::Residual { (16, 1e-4) } else { (6, 1e-5) };
                for y in edge..h - edge {
                    for x in edge..w - edge {
                        for c in 0..3 {
                            assert!((out[y * w + x][c] - img[y * w + x][c]).abs() < tol, "{b:?} {m:?} ({x}, {y}) c{c}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn suppression_keeps_grey_grey() {
        let (w, h) = (8, 8);
        let mut img: Vec<[f32; 3]> = (0..w * h).map(|i| { let v = (i % 3) as f32 * 0.2; [v, v, v] }).collect();
        img[27] = [0.9, 0.1, 0.1];
        suppress_false_colour(&mut img, w, h, 1);
        assert!((img[27][0] - img[27][1]).abs() < 1e-6, "an isolated colour pixel goes");
    }

    #[test]
    fn patterns_valid() {
        for b in [Bayer::RGGB, Bayer::BGGR, Bayer::GRBG, Bayer::GBRG] {
            assert!(b.is_valid());
        }
        assert!(!Bayer([0, 0, 1, 2]).is_valid());
    }
}
