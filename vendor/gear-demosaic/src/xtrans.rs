//! The 6 × 6 pattern (X-Trans) demosaiced.
//!
//! The pattern: 20 greens, 8 reds, 8 blues. Every 3 × 3 block has green at its corners and its
//! centre, red and blue on the middles of its sides, swapped from one block to the next. So a red
//! or blue photosite never has its own colour two photosites away along both axes, which is what
//! the methods made for the 2 × 2 pattern lean on. Around it:
//! - along one axis, green on both sides, twice (`g g C g g`);
//! - along the other, green 1 photosite away on one side with the site's own colour again behind
//!   it (`C g C`), and on the other side the other colour, then green 2 photosites away
//!   (`g C' C`).
//!
//! The values worked on: the square root of the mosaic (plus a small toe), not the mosaic itself.
//! A photosite counts photons, so its noise grows as the square root of its value; in square-root
//! values the noise is the same from the shadows to the highlights (F. J. Anscombe, "The
//! transformation of Poisson, binomial and negative-binomial data", Biometrika 35, 1948; with the
//! floor of the read noise, the toe: A. Foi et al., IEEE Trans. Image Processing, 2008, the model
//! `noise.rs` fits), and "how little the picture varies" compares like with like. They are also
//! close to the values the published methods are made and scored on (pictures encoded for
//! display, as the thesis below states). Measured on the bench with the pictures made linear
//! first, as a sensor reads them (the study's prototype, before the ratio below): 32.7 dB
//! demosaiced in the linear values, 38.3 dB in their square root (38.5 dB in a display gamma of
//! 2.2).
//!
//! Three steps, the principles of our 2 × 2 method carried to this pattern:
//! 1. green at the red and blue photosites, from the greens around: one estimate per half-line
//!    leaving the photosite (the nearest green, carried to the photosite by the slope read on that
//!    half-line: of green itself where there are two greens, of a colour otherwise, colours
//!    sharing their slopes: J. F. Hamilton, J. E. Adams, 1997), the four mixed by how little the
//!    picture varies on each side, without any threshold (I. Pekkucuksen, Y. Altunbasak, "Gradient
//!    based threshold free color filter array interpolation", ICIP 2010);
//! 2. the fine detail given back by the colour itself. The colours of a picture share their fine
//!    detail, so colour − green varies slowly (B. K. Gunturk, J. Glotzbach, Y. Altunbasak,
//!    R. W. Schafer, R. M. Mersereau, "Demosaicking: color filter array interpolation", IEEE Signal
//!    Processing Magazine, 2005): it is averaged over the photosites of the same colour around,
//!    and green = colour − that mean. The green of step 1 only has to be right on average over a
//!    few photosites; the detail of each photosite is the one its own colour read;
//! 3. red and blue everywhere: the finished green + colour − green averaged around.
//!
//! On a strongly coloured surface the difference is not what stays put: its red, green and blue
//! rise and fall together, in proportion (the "constant hue" of D. R. Cok, 1987; R. Kimmel,
//! "Demosaicing: image reconstruction from color CCD samples", IEEE Trans. Image Processing,
//! 1999), and the detail of red copied as it is into a green four times lower is four times too
//! strong. So in steps 2 and 3 the detail passes from one colour to the other scaled by the ratio
//! of their means around, a little softened towards 1 ([`SOFT`]: in the shadows, where noise and
//! stray light are what is left, the plain difference is the truer). Ours, set on the bench (the
//! study's prototype, 8 of the pictures): with red multiplied by 3 and blue divided by 3, 28.1 dB
//! with the plain difference, 35.5 dB so; by 1.6: 33.2 dB, 37.4 dB so; left as they are: 37.4 dB
//! either way.
//!
//! What is ours, set on the bench (the 24 images of the Kodak set, the mosaic sampled from each):
//! the estimates of each kind of half-line, the lower trust in the far green, the reading of the
//! variation on photosites of mixed colours, the widths of the two means. The bench, this code,
//! the pictures made linear first as a sensor reads them: 38.1 dB over the three colours (green
//! alone 40.8 dB); 38.1 dB with red multiplied and blue divided by 1.6, 36.4 dB by 3. The
//! published method for this pattern scores 36.5 dB on the same images (M. RafiNazari, "Denoising
//! and Demosaicking of Color Images", PhD thesis, University of Ottawa, 2017, table 3.1: 34.8 dB
//! with fixed filters, 36.5 dB adaptive; scored on the pictures as they are, where the steps
//! below score 38.6 dB). Tried and left out, for no gain: diagonal half-lines (+0.06 dB), a second pass reading the
//! directions on the first green (+0.15 dB for twice the time), judging each direction by the
//! colour difference it gives (−0.1 dB), counting each neighbour by how much its estimates agree
//! (−0.6 dB) or by how much its colour looks like the site's (−1.5 dB: the neighbours picked
//! share the site's detail, which is then taken out of it).
//!
//! The lens ([`Lateral`], measured by [`crate::measure_lateral`]): where red and blue do not fall
//! where green does, colour − green is no longer slow across an edge and every demosaicing draws
//! coloured fringes there. The mosaic is realigned between steps 1 and 2 ([`realign`]).

use crate::{Lateral, Pattern};
use rayon::prelude::*;

/// The colours of a 6 × 6 pattern: of photosite (x, y), `0[(y % 6) * 6 + x % 6]`; 0 red, 1 green,
/// 2 blue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XTrans(pub [u8; 36]);

/// What a half-line leaving a red or blue photosite holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Half {
    /// A green photosite: nothing to estimate.
    None,
    /// Green, green.
    Full,
    /// Green, then the site's own colour again.
    Near,
    /// The other colour, green, the other colour again.
    Far,
}

/// Right, left, down, up.
const DIRS: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

impl XTrans {
    /// The colour of photosite (x, y).
    #[inline]
    pub fn color(&self, x: usize, y: usize) -> usize {
        self.0[(y % 6) * 6 + x % 6] as usize
    }

    fn at(&self, x: isize, y: isize) -> usize {
        self.color(x.rem_euclid(6) as usize, y.rem_euclid(6) as usize)
    }

    fn half(&self, x: isize, y: isize, (dx, dy): (isize, isize)) -> Option<Half> {
        let own = self.at(x, y);
        if own == 1 {
            return Some(Half::None);
        }
        let c = |n: isize| self.at(x + n * dx, y + n * dy);
        match (c(1), c(2), c(3)) {
            (1, 1, _) => Some(Half::Full),
            (1, b, _) if b == own => Some(Half::Near),
            (a, 1, d) if a != 1 && a != own && d == a => Some(Half::Far),
            _ => None,
        }
    }

    /// A pattern this demosaicing knows: 20 greens, 8 reds and 8 blues, and around every red or
    /// blue photosite the half-lines described at the top of this file (the X-Trans pattern, from
    /// any of its photosites, turned or mirrored).
    pub fn is_valid(&self) -> bool {
        let n = |c| self.0.iter().filter(|&&k| k == c).count();
        if self.0.iter().any(|&k| k > 2) || (n(0), n(1), n(2)) != (8, 20, 8) {
            return false;
        }
        (0..6).all(|y| (0..6).all(|x| DIRS.iter().all(|&d| self.half(x, y, d).is_some())))
    }
}

impl Pattern for XTrans {
    #[inline]
    fn color(&self, x: usize, y: usize) -> usize {
        XTrans::color(self, x, y)
    }

    fn share(&self) -> ([usize; 3], usize) {
        ([8, 20, 8], 36)
    }
}

/// How far the same-colour photosites are looked for around one (steps 2 and 3).
const REACH: isize = 3;
/// The width (standard deviation, in photosites) of the mean of colour − green that gives green
/// its detail back (step 2), and of the one that carries red and blue everywhere (step 3).
const DETAIL: f32 = 1.5;
const CARRY: f32 = 1.0;
/// The trust in the estimate of a half-line whose green is 2 photosites away, against 1 for the
/// others.
const FAR: f32 = 0.5;
/// The variation of the picture is read over this many photosites along a half-line (from the
/// site), and this many on each side of it.
const ALONG: isize = 2;
const ACROSS: isize = 2;
/// The toe of the square root: 1 / 1024 of the white, about the floor of the read noise of a
/// sensor at its base sensitivity. Values under −toe (noise under the black) are held there.
const TOE: f32 = 1.0 / 1024.0;
/// How much the ratio of two colours' means is softened towards 1 (in square-root values, white
/// 1): (mean of one + `SOFT`) / (mean of the other + `SOFT`).
const SOFT: f32 = 0.2;
/// The width of the window that takes colour − green back at a photosite, when the lens is
/// corrected: narrow, a sample that looked exactly at the photosite gives it its own detail.
const WINDOW: f32 = 0.6;

/// What depends on the place in the pattern only.
struct Tables {
    pattern: XTrans,
    col: [usize; 36],
    /// Per place and axis (0 the row, 1 the column): the pairs of nearest photosites of one colour
    /// that span the place: (offset of the first, offset of the second, 1 / their distance).
    span: [[Vec<(isize, isize, f32)>; 2]; 36],
    half: [[Half; 4]; 36],
    /// Per place: the places of the same colour within `REACH` (dx, dy, weight), itself included.
    same: [Vec<(isize, isize, f32)>; 36],
    /// Per place, for red and for blue: the places of that colour within `REACH`.
    of: [[Vec<(isize, isize, f32)>; 2]; 36],
}

impl Tables {
    fn new(pattern: XTrans) -> Self {
        let around = |x: isize, y: isize, colour: usize, width: f32| -> Vec<(isize, isize, f32)> {
            let mut v = Vec::new();
            for dy in -REACH..=REACH {
                for dx in -REACH..=REACH {
                    if pattern.at(x + dx, y + dy) == colour {
                        v.push((dx, dy, (-((dx * dx + dy * dy) as f32) / (2.0 * width * width)).exp()));
                    }
                }
            }
            v
        };
        let place = |p: usize| ((p % 6) as isize, (p / 6) as isize);
        let span = std::array::from_fn(|p| {
            let (x, y) = place(p);
            std::array::from_fn(|axis| {
                let (ux, uy) = if axis == 0 { (1, 0) } else { (0, 1) };
                let mut v = Vec::new();
                // a photosite `t` before the place, and its nearest fellow at most 3 further
                for t in 0..=3isize {
                    let (sx, sy) = (x - t * ux, y - t * uy);
                    let d = (1..=3isize).find(|&d| pattern.at(sx + d * ux, sy + d * uy) == pattern.at(sx, sy));
                    if let Some(d) = d.filter(|&d| d >= t) {
                        v.push((-t, d - t, 1.0 / d as f32));
                    }
                }
                v
            })
        });
        Tables {
            pattern,
            col: std::array::from_fn(|p| pattern.0[p] as usize),
            span,
            half: std::array::from_fn(|p| {
                let (x, y) = place(p);
                std::array::from_fn(|k| pattern.half(x, y, DIRS[k]).unwrap_or(Half::None))
            }),
            same: std::array::from_fn(|p| {
                let (x, y) = place(p);
                around(x, y, pattern.0[p] as usize, DETAIL)
            }),
            of: std::array::from_fn(|p| {
                let (x, y) = place(p);
                [around(x, y, 0, CARRY), around(x, y, 2, CARRY)]
            }),
        }
    }

    #[inline]
    fn place(&self, x: usize, y: usize) -> usize {
        (y % 6) * 6 + x % 6
    }
}

/// Coordinate `i` brought into 0..n by steps of 6 (the pattern kept).
#[inline]
fn wrap(i: isize, n: usize) -> usize {
    let n = n as isize;
    let mut i = i;
    while i < 0 {
        i += 6;
    }
    while i >= n {
        i -= 6;
    }
    i as usize
}

/// The mosaic `cfa` (`w × h`, one value per photosite, black 0, white balance applied: the
/// directions are chosen on values where a grey is the same on the three colours) demosaiced:
/// `w × h` RGB pixels. `lens`: its lateral chromatic aberration when it is known
/// ([`crate::measure_lateral`]), taken out on the way.
pub fn xtrans(cfa: &[f32], w: usize, h: usize, pattern: XTrans, lens: Option<Lateral>) -> Vec<[f32; 3]> {
    assert_eq!(cfa.len(), w * h, "mosaic size");
    assert!(w >= 12 && h >= 12, "mosaic smaller than 12 × 12");
    assert!(pattern.is_valid(), "not an X-Trans pattern");
    let t = Tables::new(pattern);
    // a lens that displaces nothing is no lens: the photosites then keep exactly what they read
    let lens = lens.filter(|l| !l.is_none());
    // square-root values (see the top of this file)
    let mut m: Vec<f32> = cfa.par_iter().map(|&v| (v.max(-TOE) + TOE).sqrt()).collect();
    let mut g = green(&m, w, h, &t);
    if let Some(lens) = lens {
        m = realign(&m, &g, w, h, &t, &lens);
        // the slopes of red and blue are now where green's are
        g = green(&m, w, h, &t);
    }
    let g = detail(&m, &g, w, h, &t);
    let mut out = colours(&m, &g, w, h, &t);
    drop((m, g));
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, px) in row.iter_mut().enumerate() {
            *px = px.map(|v| v * v - TOE);
            // a photosite keeps what it read (red and blue realigned are no longer what was read)
            let c = pattern.color(x, y);
            if c == 1 || lens.is_none() {
                px[c] = cfa[y * w + x];
            }
        }
    });
    out
}

/// What the detail of one colour is multiplied by to pass into another: the ratio of their means
/// around (`to` over `from`), softened towards 1, and held within a factor of 4.
#[inline]
fn ratio(to: f32, from: f32) -> f32 {
    ((to + SOFT) / (from + SOFT)).clamp(0.25, 4.0)
}

/// Step 1: green at every photosite, from the greens around.
fn green(m: &[f32], w: usize, h: usize, t: &Tables) -> Vec<f32> {
    // how much the picture varies along the rows and along the columns, at each photosite: each
    // photosite against its nearest fellow of the same colour further along the axis, per
    // photosite of distance, the pairs that span the photosite averaged
    let mut act = vec![[0f32; 2]; w * h];
    act.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let p = t.place(x, y);
            for (axis, oa) in o.iter_mut().enumerate() {
                let (at, lim) = if axis == 0 { (x as isize, w as isize) } else { (y as isize, h as isize) };
                let (mut sum, mut n) = (0f32, 0u32);
                for &(a, b, per) in &t.span[p][axis] {
                    let (ia, ib) = (at + a, at + b);
                    if ia < 0 || ib >= lim {
                        continue;
                    }
                    let (va, vb) = if axis == 0 { (m[y * w + ia as usize], m[y * w + ib as usize]) } else { (m[ia as usize * w + x], m[ib as usize * w + x]) };
                    sum += (va - vb).abs() * per;
                    n += 1;
                }
                *oa = if n > 0 { sum / n as f32 } else { 0.0 };
            }
        }
    });
    let mut g = vec![0f32; w * h];
    g.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let yi = y as isize;
        for (x, o) in row.iter_mut().enumerate() {
            let v = m[y * w + x];
            let p = t.place(x, y);
            if t.col[p] == 1 {
                *o = v;
                continue;
            }
            let xi = x as isize;
            let (mut sum, mut wsum) = (0f32, 0f32);
            for (k, &(dx, dy)) in DIRS.iter().enumerate() {
                let s = |n: isize| m[wrap(yi + n * dy, h) * w + wrap(xi + n * dx, w)];
                let (e, trust) = match t.half[p][k] {
                    // two greens: the nearer one, carried on by a third of their slope (the two
                    // sides of the axis together are the cubic through its four greens)
                    Half::Full => (s(1) + (s(1) - s(2)) / 3.0, 1.0),
                    // green, then the site's colour again: green carried by half the slope of
                    // that colour
                    Half::Near => (s(1) + 0.5 * (v - s(2)), 1.0),
                    // the other colour on both sides of a green 2 away: that green carried by the
                    // slope of the other colour around it
                    Half::Far => (s(2) + (s(1) - s(3)), FAR),
                    Half::None => continue,
                };
                // the variation along that axis, on that side of the photosite
                let axis = (dx == 0) as usize;
                let mut var = 0f32;
                for a in 0..=ALONG {
                    for b in -ACROSS..=ACROSS {
                        let cx = (xi + a * dx + b * dy).clamp(0, w as isize - 1) as usize;
                        let cy = (yi + a * dy + b * dx).clamp(0, h as isize - 1) as usize;
                        var += act[cy * w + cx][axis];
                    }
                }
                let var = var / (ALONG + 1) as f32;
                let wgt = trust / (var * var + 1e-10);
                sum += wgt * e;
                wsum += wgt;
            }
            *o = sum / wsum;
        }
    });
    g
}

/// Step 2: at the red and blue photosites, green = the mean of green over the photosites of that
/// colour around (`g0`: the green of step 1) + what the photosite's colour reads above the mean
/// of that colour there, scaled from one to the other ([`ratio`]).
fn detail(m: &[f32], g0: &[f32], w: usize, h: usize, t: &Tables) -> Vec<f32> {
    let mut g = vec![0f32; w * h];
    g.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let v = m[y * w + x];
            let p = t.place(x, y);
            if t.col[p] == 1 {
                *o = v;
                continue;
            }
            let (mut colour, mut green, mut n) = (0f32, 0f32, 0f32);
            for &(dx, dy, wgt) in &t.same[p] {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let i = ny as usize * w + nx as usize;
                colour += wgt * m[i];
                green += wgt * g0[i];
                n += wgt;
            }
            // the photosite itself is always counted. With a ratio of 1 this is colour − the mean
            // of (colour − green)
            let (colour, green) = (colour / n, green / n);
            *o = green + ratio(green, colour) * (v - colour);
        }
    });
    g
}

/// Step 3: red and blue everywhere: the mean of the colour over its photosites around + what
/// green reads here above its mean over those same photosites, scaled from one to the other.
fn colours(m: &[f32], g: &[f32], w: usize, h: usize, t: &Tables) -> Vec<[f32; 3]> {
    let mut out = vec![[0f32; 3]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, px) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let p = t.place(x, y);
            *px = [0.0, g[i], 0.0];
            for (k, c) in [0usize, 2].into_iter().enumerate() {
                if t.col[p] == c {
                    px[c] = m[i];
                    continue;
                }
                let (mut colour, mut green, mut n) = (0f32, 0f32, 0f32);
                for &(dx, dy, wgt) in &t.of[p][k] {
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    colour += wgt * m[j];
                    green += wgt * g[j];
                    n += wgt;
                }
                // a window always holds photosites of each colour (any 3 × 3 does)
                let (colour, green) = (colour / n, green / n);
                px[c] = colour + ratio(colour, green) * (g[i] - green);
            }
        }
    });
    out
}

/// `g` at (x, y), any place between the photosites: the cubic through the 4 × 4 around
/// (Catmull-Rom), the edges held.
fn cubic(g: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    let (tx, ty) = (x - fx, y - fy);
    let k = |t: f32| [-0.5 * t + t * t - 0.5 * t * t * t, 1.0 - 2.5 * t * t + 1.5 * t * t * t, 0.5 * t + 2.0 * t * t - 1.5 * t * t * t, -0.5 * t * t + 0.5 * t * t * t];
    let (kx, ky) = (k(tx), k(ty));
    let mut sum = 0f32;
    for (j, wy) in ky.iter().enumerate() {
        let yy = (fy as isize + j as isize - 1).clamp(0, h as isize - 1) as usize;
        for (i, wx) in kx.iter().enumerate() {
            let xx = (fx as isize + i as isize - 1).clamp(0, w as isize - 1) as usize;
            sum += wy * wx * g[yy * w + xx];
        }
    }
    sum
}

/// The lens' lateral chromatic aberration taken out of the mosaic: at each red or blue photosite,
/// the colour as it would read if it fell where green does.
///
/// A sample of a displaced colour looked at the place green shows a little further (or nearer).
/// Colour − green, with green read at that place (`g`, the green of step 1, between its
/// photosites), is the slow difference again. It is laid where the sample looked, and taken back
/// at each photosite through a narrow window: green + that difference is the realigned colour. A
/// sample that looked exactly at a photosite hands it its own detail; between two, the detail is
/// green's. Without displacement the mosaic comes back untouched.
///
/// Why here and not on the finished image: once demosaiced, the fine detail of red and blue is
/// green's (steps 2 and 3), already at the right place, and only their slow part is displaced;
/// moving the whole colour back then moves its detail away (measured on the bench with a lens of
/// 3 photosites at the corner: 27.1 dB corrected after, 27.9 dB left as it is, 34.3 dB realigned
/// here; 38.5 dB without any lens). That the aberration must be dealt with in the demosaicing:
/// J. T. Korneliussen, K. Hirakawa, "Camera processing with chromatic aberration", IEEE Trans.
/// Image Processing 23 (10), 2014. The way it is done here is ours.
fn realign(m: &[f32], g: &[f32], w: usize, h: usize, t: &Tables, lens: &Lateral) -> Vec<f32> {
    // colour − green, green read where each sample looked
    let mut diff = vec![0f32; w * h];
    diff.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let c = t.col[t.place(x, y)];
            if c != 1 {
                let [dx, dy] = lens.shift(c, x as f32, y as f32);
                *o = m[y * w + x] - cubic(g, w, h, x as f32 - dx, y as f32 - dy);
            }
        }
    });
    let mut out = m.to_vec();
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let c = t.col[t.place(x, y)];
            if c == 1 {
                continue;
            }
            let [dx, dy] = lens.shift(c, x as f32, y as f32);
            if dx * dx + dy * dy < 1e-6 {
                continue;
            }
            // the samples of that colour that looked near this photosite sit around x + d
            let (cx, cy) = ((x as f32 + dx).round() as isize, (y as f32 + dy).round() as isize);
            let (mut sum, mut n) = (0f32, 0f32);
            for ny in cy - 2..=cy + 2 {
                for nx in cx - 2..=cx + 2 {
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize || t.pattern.at(nx, ny) != c {
                        continue;
                    }
                    let [sx, sy] = lens.shift(c, nx as f32, ny as f32);
                    let (ex, ey) = (nx as f32 - sx - x as f32, ny as f32 - sy - y as f32);
                    let wgt = (-(ex * ex + ey * ey) / (2.0 * WINDOW * WINDOW)).exp();
                    sum += wgt * diff[ny as usize * w + nx as usize];
                    n += wgt;
                }
            }
            if n > 1e-12 {
                *o = g[y * w + x] + sum / n;
            }
        }
    });
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The pattern of an X-T3.
    pub(crate) const XT3: XTrans = XTrans([1, 1, 0, 1, 1, 2, 1, 1, 2, 1, 1, 0, 2, 0, 1, 0, 2, 1, 1, 1, 2, 1, 1, 0, 1, 1, 0, 1, 1, 2, 0, 2, 1, 2, 0, 1]);

    pub(crate) fn mosaic(w: usize, h: usize, p: XTrans, f: impl Fn(f32, f32) -> [f32; 3]) -> Vec<f32> {
        (0..w * h).map(|i| f((i % w) as f32, (i / w) as f32)[p.color(i % w, i / w)]).collect()
    }

    /// A picture with edges at every angle, fine lines and slow colours.
    pub(crate) fn scene(x: f32, y: f32) -> [f32; 3] {
        let rings = (0.5 + 0.5 * (0.0009 * (x * x + y * y)).sin()) * 0.5;
        let bars = 0.15 * (8.0 * (0.17 * x + 0.05 * y).sin()).tanh();
        let l = 0.25 + rings + bars;
        [l * (0.9 + 0.3 * (0.011 * y).sin()), l, l * (0.7 + 0.25 * (0.009 * x).cos())]
    }

    fn psnr(a: &[[f32; 3]], b: impl Fn(usize, usize) -> [f32; 3], w: usize, h: usize) -> f32 {
        let (mut e, mut n) = (0f64, 0u32);
        for y in 12..h - 12 {
            for x in 12..w - 12 {
                let t = b(x, y);
                for c in 0..3 {
                    e += ((a[y * w + x][c] - t[c]) as f64).powi(2);
                    n += 1;
                }
            }
        }
        (10.0 * (1.0 / (e / n as f64)).log10()) as f32
    }

    #[test]
    fn the_pattern_is_known_from_any_photosite_turned_or_mirrored() {
        assert!(XT3.is_valid());
        for oy in 0..6 {
            for ox in 0..6 {
                let shifted = XTrans(std::array::from_fn(|i| XT3.0[((i / 6 + oy) % 6) * 6 + (i % 6 + ox) % 6]));
                assert!(shifted.is_valid(), "from ({ox}, {oy})");
                let turned = XTrans(std::array::from_fn(|i| shifted.0[(i % 6) * 6 + 5 - i / 6]));
                let mirrored = XTrans(std::array::from_fn(|i| shifted.0[(i / 6) * 6 + 5 - i % 6]));
                assert!(turned.is_valid() && mirrored.is_valid(), "from ({ox}, {oy}), turned or mirrored");
            }
        }
        // a 2 × 2 pattern repeated, a pattern of one colour, a colour that does not exist
        assert!(!XTrans(std::array::from_fn(|i| [0, 1, 1, 2][(i / 6 % 2) * 2 + i % 6 % 2])).is_valid());
        assert!(!XTrans([1; 36]).is_valid());
        let mut bad = XT3;
        bad.0[0] = 3;
        assert!(!bad.is_valid());
        // red and blue swapped at one place
        let mut bad = XT3;
        bad.0[2] = 2;
        bad.0[5] = 0;
        assert!(!bad.is_valid());
    }

    #[test]
    fn flat_colours_and_ramps_come_back() {
        let (w, h) = (60, 48);
        // a flat colour: exact. A slow ramp of one hue (the three colours in proportion): within a
        // thousandth of the white
        let ramp = |x: f32, y: f32| {
            let l = 0.2 + 0.004 * x + 0.002 * y;
            [1.4 * l, l, 0.6 * l]
        };
        for (f, within) in [((|_, _| [0.3, 0.5, 0.2]) as fn(f32, f32) -> [f32; 3], 2e-6), (ramp, 1e-3)] {
            let out = xtrans(&mosaic(w, h, XT3, f), w, h, XT3, None);
            for y in 8..h - 8 {
                for x in 8..w - 8 {
                    let want = f(x as f32, y as f32);
                    for c in 0..3 {
                        assert!((out[y * w + x][c] - want[c]).abs() < within, "({x}, {y}) colour {c}: {} for {}", out[y * w + x][c], want[c]);
                    }
                }
            }
        }
    }

    #[test]
    fn photosites_keep_what_they_read() {
        let (w, h) = (96, 72);
        let cfa = mosaic(w, h, XT3, scene);
        let out = xtrans(&cfa, w, h, XT3, None);
        for (i, px) in out.iter().enumerate() {
            assert_eq!(px[XT3.color(i % w, i / w)], cfa[i], "photosite {i}");
        }
    }

    /// The detail given back by the colour: far better than each colour interpolated from its own
    /// photosites, and than green alone carried by its slopes (step 1 without step 2).
    #[test]
    fn the_detail_of_a_picture_is_found_again() {
        let (w, h) = (240, 180);
        let cfa = mosaic(w, h, XT3, scene);
        let truth = |x: usize, y: usize| scene(x as f32, y as f32);
        let ours = psnr(&xtrans(&cfa, w, h, XT3, None), truth, w, h);
        // each colour from its own photosites: the mean of those within 1 photosite, or 2
        let own: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as isize, (i / w) as isize);
                let mut px = [0f32; 3];
                for (c, o) in px.iter_mut().enumerate() {
                    for reach in 1..=2 {
                        let (mut s, mut n) = (0f32, 0f32);
                        for ny in (y - reach).max(0)..=(y + reach).min(h as isize - 1) {
                            for nx in (x - reach).max(0)..=(x + reach).min(w as isize - 1) {
                                if XT3.color(nx as usize, ny as usize) == c {
                                    s += cfa[ny as usize * w + nx as usize];
                                    n += 1.0;
                                }
                            }
                        }
                        if n > 0.0 {
                            *o = s / n;
                            break;
                        }
                    }
                }
                px
            })
            .collect();
        let floor = psnr(&own, truth, w, h);
        let t = Tables::new(XT3);
        let root: Vec<f32> = cfa.iter().map(|v| (v + TOE).sqrt()).collect();
        let g0 = green(&root, w, h, &t);
        let without: Vec<[f32; 3]> = colours(&root, &g0, w, h, &t).iter().map(|px| px.map(|v| v * v - TOE)).collect();
        let first = psnr(&without, truth, w, h);
        assert!(ours > floor + 8.0, "{ours} dB against {floor} dB for each colour on its own");
        assert!(ours > first + 2.0, "{ours} dB against {first} dB without the detail of step 2");
    }

    /// A lens that displaces red and blue along the radius: realigned in the mosaic, the picture
    /// is much nearer the true one than left as it is, and a lens that displaces nothing changes
    /// nothing.
    #[test]
    fn a_displaced_colour_is_brought_back() {
        let (w, h) = (240, 180);
        let lens = Lateral::cubic([w as f32 / 2.0, h as f32 / 2.0], 150.0, [-2.0, 0.0], [2.0, 0.3]);
        // a red or blue photosite shows what green shows a displacement before it
        let seen = |x: f32, y: f32| {
            let mut px = scene(x, y);
            for c in [0, 2] {
                let [dx, dy] = lens.shift(c, x, y);
                px[c] = scene(x - dx, y - dy)[c];
            }
            px
        };
        let cfa = mosaic(w, h, XT3, seen);
        let truth = |x: usize, y: usize| scene(x as f32, y as f32);
        let left = psnr(&xtrans(&cfa, w, h, XT3, None), truth, w, h);
        let fixed = psnr(&xtrans(&cfa, w, h, XT3, Some(lens)), truth, w, h);
        assert!(fixed > left + 4.0, "{fixed} dB realigned against {left} dB left as it is");
        let none = Lateral::cubic(lens.centre, lens.radius, [0.0; 2], [0.0; 2]);
        let clean = mosaic(w, h, XT3, scene);
        assert!(xtrans(&clean, w, h, XT3, Some(none)) == xtrans(&clean, w, h, XT3, None), "a lens that displaces nothing");
    }
}
