//! The lens' lateral chromatic aberration, measured on the mosaic itself.
//!
//! A lens does not magnify every colour by quite the same amount: red and blue fall on the sensor
//! a little nearer to, or further from, the centre than green, more and more towards the corners.
//! Every edge away from the centre then wears a coloured fringe on each side, whatever the
//! demosaicing. Realigning the colours takes it out (T. E. Boult, G. Wolberg, "Correcting
//! chromatic aberrations using image warping", CVPR 1992), and the displacement is well told by a
//! polynomial of the distance to the centre, of odd powers (J. Mallon, P. F. Whelan, "Calibration
//! and removal of lateral chromatic aberration in images", Pattern Recognition Letters 28 (1),
//! 2007, who calibrate it on a chart).
//!
//! Here it is measured on the picture, with no chart (ours):
//! - each colour is rebuilt from its own photosites only (a Gaussian mean of the samples around:
//!   normalised convolution, H. Knutsson, C.-F. Westin, CVPR 1993): blurred, but no colour
//!   borrows from another, so nothing a demosaicing would add is measured;
//! - tile by tile, the displacement that lays the edges of red, then of blue, on those of green
//!   (least squares on the picture's slopes: B. D. Lucas, T. Kanade, 1981, with a gain and an
//!   offset since the colours are not equal), where green has real edges;
//! - the displacements along the radius are fitted by `k₁ r + k₃ r³`, the tiles that disagree
//!   counting less (P. J. Huber's weights). A tile counts only if its edges really go together
//!   once laid on each other, and if it is not displaced across the radius (a lens does not do
//!   that; a tile out of focus, or one that locked on noise, does). Nothing is returned unless
//!   enough tiles agree: a picture without sharp edges away from its centre is left as it is.
//!   Beyond the furthest tile nothing was measured: the polynomial is not followed there, the
//!   colour keeps the magnification it has at that tile (the first-order form of this
//!   aberration: a difference of magnification between the colours).
//!
//! Some cameras write in the file the curve their maker knows for the lens. On five real files
//! of two cameras (ours, measured the same way, tiles of 160 photosites):
//! - that curve has the right SHAPE where a polynomial fitted on the picture has not: on a lens
//!   whose red stops growing at 0.85 of the way to the corner, `k₁ r + k₃ r³` was 0.8 to 1.1
//!   photosite off in the corners, the maker's curve 0.1;
//! - but it left 0.6 to 0.8 photosite of blue, and 0.2 to 0.4 of red, over most of the frame, on
//!   both cameras: a gap that grows slowly and smoothly with the distance to the centre.
//!
//! So when a curve is known, only the gap to it is fitted on the picture (the same `k₁ r + k₃ r³`
//! and the same tiles), and held beyond the furthest tile: 0.0 to 0.3 photosite left everywhere,
//! corners included. When the picture cannot tell (too few tiles) the known curve is used as it
//! is; only when plenty of tiles do not follow it at all (a curve read wrong, another lens) and
//! tell one of their own, theirs is used.

use crate::Pattern;
use rayon::prelude::*;

/// How many values tell the displacement of a colour along the radius: at as many distances to
/// the centre, evenly spread from 0 to [`FAR`].
pub const SAMPLES: usize = 28;
/// The last distance told (1 = the lens' `radius`): a little past the corner.
const FAR: f32 = 1.125;

/// The lateral chromatic aberration of a lens on a mosaic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lateral {
    /// Where the lens' axis meets the mosaic, in photosites.
    pub centre: [f32; 2],
    /// The distance to the centre that counts as 1 (the frame's half diagonal).
    pub radius: f32,
    /// Red, then blue, against green: the displacement along the radius, in photosites (away from
    /// the centre when positive), at the distances [`Lateral::distance`]`(0..SAMPLES)`; a straight
    /// line between two of them. A curve of any shape fits: a fit of ours, a maker's own numbers.
    pub red: [f32; SAMPLES],
    pub blue: [f32; SAMPLES],
}

impl Lateral {
    /// The distance to the centre (1 = `radius`) of sample `i`.
    pub fn distance(i: usize) -> f32 {
        i as f32 * FAR / (SAMPLES - 1) as f32
    }

    /// From the displacement (photosites) of red and of blue at any distance to the centre.
    pub fn new(centre: [f32; 2], radius: f32, red: impl Fn(f32) -> f32, blue: impl Fn(f32) -> f32) -> Self {
        Lateral { centre, radius, red: std::array::from_fn(|i| red(Self::distance(i))), blue: std::array::from_fn(|i| blue(Self::distance(i))) }
    }

    /// From `k[0] r + k[1] r³` for red and for blue.
    pub fn cubic(centre: [f32; 2], radius: f32, red: [f32; 2], blue: [f32; 2]) -> Self {
        Self::new(centre, radius, |r| red[0] * r + red[1] * r * r * r, |r| blue[0] * r + blue[1] * r * r * r)
    }

    /// The displacement along the radius of colour `c` (0 red, 2 blue; none for green) at the
    /// distance `r` from the centre.
    #[inline]
    pub fn along(&self, c: usize, r: f32) -> f32 {
        let k = match c {
            0 => &self.red,
            2 => &self.blue,
            _ => return 0.0,
        };
        let at = (r.max(0.0) * (SAMPLES - 1) as f32 / FAR).min((SAMPLES - 1) as f32);
        let i = (at as usize).min(SAMPLES - 2);
        k[i] + (k[i + 1] - k[i]) * (at - i as f32)
    }

    /// The displacement of colour `c` at photosite (x, y): the photosite shows what green shows
    /// at (x, y) − that.
    #[inline]
    pub fn shift(&self, c: usize, x: f32, y: f32) -> [f32; 2] {
        let (ux, uy) = (x - self.centre[0], y - self.centre[1]);
        let far = ux.hypot(uy);
        if c == 1 || far < 1e-6 {
            return [0.0; 2];
        }
        let d = self.along(c, far / self.radius) / far;
        [d * ux, d * uy]
    }

    /// The largest displacement of red or blue inside the frame, in photosites.
    pub fn largest(&self) -> f32 {
        (0..SAMPLES).filter(|&i| Self::distance(i) <= 1.0).map(|i| self.red[i].abs().max(self.blue[i].abs())).fold(0.0, f32::max)
    }

    /// A lens that displaces nothing.
    pub fn is_none(&self) -> bool {
        self.red.iter().chain(&self.blue).all(|&d| d == 0.0)
    }
}

/// The side of a tile, in photosites. Small tiles are more often all in focus and free of burnt
/// photosites, and reach nearer the corners: on real files 5 to 10 times as many of them agree
/// at 160 as at 256, as closely.
const TILE: usize = 160;
/// The width of the Gaussian mean that rebuilds each colour (standard deviation, photosites), and
/// how far it reads.
const BLUR: f32 = 1.6;
const BLUR_REACH: usize = 5;
/// The photosites left out along the sides of a tile (the mean reads past them, the edges are
/// compared inside).
const SKIRT: usize = 8;
/// A displacement larger than this is not a lens' (a tile that locked on something else).
const MOST: f64 = 6.0;
/// Under this at the corner, nothing to correct.
const LEAST: f32 = 0.15;
/// Laid on each other, the edges of a colour and of green must go together this well (the
/// correlation of the strengths of their slopes): a tile out of focus, or of noise, does not.
const AGREE: f64 = 0.9;
/// A lens displaces along the radius: a tile displaced across it by more than this measured
/// something else.
const ACROSS: f32 = 0.35;
/// The least mean slope of green over a tile (per photosite, as a share of the burnt level) for
/// it to hold edges worth laying the others on. Measured on real files: tiles under it (soft
/// skies, deep shadows) pass every other test and yet tell displacements 0.5 to 2 photosites
/// away from what the tiles with real edges tell at the same distance, all the same way.
const STEEP: f64 = 0.0025;

/// The lateral chromatic aberration of the lens that made the mosaic `cfa` (`w × h`, balanced or
/// not), or `None` when nothing tells it surely, or when there is none worth correcting (under
/// 0.15 photosite). `ceiling`: the value the burnt photosites of each colour read (a burnt edge
/// is not where the edge was). `known`: the curve the maker tells for this lens, when the file
/// holds one: the picture then only tells its gap to that curve (see the top of this file).
pub fn measure_lateral<P: Pattern>(cfa: &[f32], w: usize, h: usize, pattern: P, ceiling: [f32; 3], known: Option<&Lateral>) -> Option<Lateral> {
    measure(cfa, w, h, pattern, ceiling, known, TILE)
}

fn measure<P: Pattern>(cfa: &[f32], w: usize, h: usize, pattern: P, ceiling: [f32; 3], known: Option<&Lateral>, tile: usize) -> Option<Lateral> {
    assert_eq!(cfa.len(), w * h, "mosaic size");
    let (centre, radius) = known.map_or_else(
        || {
            let centre = [w as f32 / 2.0, h as f32 / 2.0];
            (centre, centre[0].hypot(centre[1]))
        },
        |k| (k.centre, k.radius),
    );
    let (nx, ny) = (w / tile, h / tile);
    // per tile: its distance to the centre, and for red and blue the displacement along the
    // radius and across it (a picture too small for a dozen tiles tells nothing)
    let found: Vec<(f32, [Option<[f32; 2]>; 2])> = if nx * ny < 12 {
        Vec::new()
    } else {
        let (ox, oy) = ((w - nx * tile) / 2, (h - ny * tile) / 2);
        (0..nx * ny)
            .into_par_iter()
            .filter_map(|k| {
                let (x0, y0) = (ox + (k % nx) * tile, oy + (k / nx) * tile);
                let planes = rebuilt(cfa, w, pattern, x0, y0, tile, ceiling)?;
                let (ux, uy) = (x0 as f32 + tile as f32 / 2.0 - centre[0], y0 as f32 + tile as f32 / 2.0 - centre[1]);
                let r = ux.hypot(uy);
                if r < 1.0 {
                    return None;
                }
                let (ux, uy) = (ux / r, uy / r);
                let along = |c: usize| displacement(&planes[c], &planes[1], tile).map(|[dx, dy]| [dx * ux + dy * uy, -dx * uy + dy * ux]);
                Some((r / radius, [along(0), along(2)]))
            })
            .collect()
    };
    // red, then blue
    let curve = |k: usize| -> Option<[f32; SAMPLES]> {
        let c = [0, 2][k];
        let tiles: Vec<(f32, [f32; 2])> = found.iter().filter_map(|(r, d)| d[k].map(|d| (*r, d))).collect();
        // the picture alone: beyond the furthest tile, the magnification the colour has there
        let own = fit(&tiles);
        let alone = |(k, far): ([f32; 2], f32)| -> [f32; SAMPLES] {
            let at = |r: f32| k[0] * r + k[1] * r * r * r;
            std::array::from_fn(|i| {
                let r = Lateral::distance(i);
                if r <= far { at(r) } else { at(far) * r / far }
            })
        };
        let Some(known) = known else { return own.map(alone) };
        // the gap of the picture to the known curve, held beyond the furthest tile
        let gap: Vec<(f32, [f32; 2])> = tiles.iter().map(|&(r, d)| (r, [d[0] - known.along(c, r), d[1]])).collect();
        if let Some((k, far)) = fit(&gap) {
            return Some(std::array::from_fn(|i| {
                let r = Lateral::distance(i);
                let near = r.min(far);
                known.along(c, r) + k[0] * near + k[1] * near * near * near
            }));
        }
        // the tiles do not sit around the known curve and a slow gap. Too few of them, or
        // scattered: the picture cannot tell, the known curve stays as it is. Their own curve
        // replaces it only when plenty of tiles sit twice closer to it (a curve read wrong,
        // another lens than the file says)
        let off = |f: &dyn Fn(f32) -> f32| {
            let mut e: Vec<f32> = tiles.iter().filter(|t| t.1[1].abs() <= ACROSS).map(|&(r, d)| (d[0] - f(r)).abs()).collect();
            e.sort_by(f32::total_cmp);
            e.get(e.len() / 2).copied().unwrap_or(0.0)
        };
        match own {
            Some((k, far)) if tiles.len() >= 24 && 2.0 * off(&|r| k[0] * r + k[1] * r * r * r) < off(&|r| known.along(c, r)) => Some(alone((k, far))),
            _ => Some(if c == 0 { known.red } else { known.blue }),
        }
    };
    let lens = Lateral { centre, radius, red: curve(0)?, blue: curve(1)? };
    (lens.largest() >= LEAST).then_some(lens)
}

/// The three colours of a tile, each rebuilt from its own photosites (`tile × tile` values each),
/// or `None` where there is nothing to compare: a colour burnt, a tile without relief.
fn rebuilt<P: Pattern>(cfa: &[f32], w: usize, pattern: P, x0: usize, y0: usize, tile: usize, ceiling: [f32; 3]) -> Option<[Vec<f32>; 3]> {
    let kernel: Vec<f32> = (0..=2 * BLUR_REACH).map(|i| (-((i as f32 - BLUR_REACH as f32).powi(2)) / (2.0 * BLUR * BLUR)).exp()).collect();
    let mut planes: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0f32; tile * tile]);
    // along the rows (value and presence of each colour), then along the columns
    let mut rows = vec![[0f32; 6]; tile * tile];
    for y in 0..tile {
        for x in 0..tile {
            let mut acc = [0f32; 6];
            for (i, k) in kernel.iter().enumerate() {
                let sx = (x + i).saturating_sub(BLUR_REACH).min(tile - 1);
                let c = pattern.color(x0 + sx, y0 + y);
                acc[c] += k * cfa[(y0 + y) * w + x0 + sx];
                acc[3 + c] += k;
            }
            rows[y * tile + x] = acc;
        }
    }
    for y in 0..tile {
        for x in 0..tile {
            let mut acc = [0f32; 6];
            for (i, k) in kernel.iter().enumerate() {
                let sy = (y + i).saturating_sub(BLUR_REACH).min(tile - 1);
                for (a, r) in acc.iter_mut().zip(&rows[sy * tile + x]) {
                    *a += k * r;
                }
            }
            for c in 0..3 {
                planes[c][y * tile + x] = if acc[3 + c] > 0.0 { acc[c] / acc[3 + c] } else { 0.0 };
            }
        }
    }
    for c in 0..3 {
        if planes[c].iter().any(|&v| v >= 0.9 * ceiling[c]) {
            return None;
        }
    }
    // some relief in green, and real edges to lay the others on
    let n = (tile * tile) as f64;
    let mean = planes[1].iter().map(|&v| v as f64).sum::<f64>() / n;
    let spread = (planes[1].iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
    if spread < 0.004 * ceiling[1] as f64 {
        return None;
    }
    let g = &planes[1];
    let (mut slope, mut count) = (0f64, 0f64);
    for y in SKIRT..tile - SKIRT {
        for x in SKIRT..tile - SKIRT {
            slope += ((g[y * tile + x + 1] - g[y * tile + x - 1]) as f64).hypot((g[(y + 1) * tile + x] - g[(y - 1) * tile + x]) as f64) / 2.0;
            count += 1.0;
        }
    }
    (slope / count >= STEEP * ceiling[1] as f64).then_some(planes)
}

/// `a` at (x, y) between its values (bilinear), the edges held.
#[inline]
fn at(a: &[f32], n: usize, x: f64, y: f64) -> f64 {
    let (x, y) = (x.clamp(0.0, (n - 1) as f64), y.clamp(0.0, (n - 1) as f64));
    let (x0, y0) = ((x as usize).min(n - 2), (y as usize).min(n - 2));
    let (tx, ty) = (x - x0 as f64, y - y0 as f64);
    let v = |i: usize, j: usize| a[j * n + i] as f64;
    (v(x0, y0) * (1.0 - tx) + v(x0 + 1, y0) * tx) * (1.0 - ty) + (v(x0, y0 + 1) * (1.0 - tx) + v(x0 + 1, y0 + 1) * tx) * ty
}

/// The (dx, dy) such that `a(x + d)` is `gain · g(x) + offset` at best over a tile of side `n`:
/// colour `a` shows at x + d what green shows at x. `None` when the two do not agree once laid
/// on each other.
fn displacement(a: &[f32], g: &[f32], n: usize) -> Option<[f32; 2]> {
    let mut d = [0f64; 2];
    for _ in 0..12 {
        // a(x + d) + ∂a/∂x δx + ∂a/∂y δy − gain g(x) − offset = 0, in the least squares sense
        let (mut m, mut v) = ([[0f64; 4]; 4], [0f64; 4]);
        for y in SKIRT..n - SKIRT {
            for x in SKIRT..n - SKIRT {
                let (fx, fy) = (x as f64 + d[0], y as f64 + d[1]);
                let here = at(a, n, fx, fy);
                let row = [(at(a, n, fx + 1.0, fy) - at(a, n, fx - 1.0, fy)) / 2.0, (at(a, n, fx, fy + 1.0) - at(a, n, fx, fy - 1.0)) / 2.0, -(g[y * n + x] as f64), -1.0];
                for i in 0..4 {
                    for j in 0..4 {
                        m[i][j] += row[i] * row[j];
                    }
                    v[i] -= row[i] * here;
                }
            }
        }
        let step = solve(m, v)?;
        d = [d[0] + step[0], d[1] + step[1]];
        if d[0].abs() > MOST || d[1].abs() > MOST {
            return None;
        }
        if step[0].abs() < 0.003 && step[1].abs() < 0.003 {
            break;
        }
    }
    // laid on each other, the edges must be the same ones: the strengths of their slopes go
    // together
    let (mut sa, mut sg, mut saa, mut sgg, mut sag, mut count) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for y in SKIRT..n - SKIRT {
        for x in SKIRT..n - SKIRT {
            let (fx, fy) = (x as f64 + d[0], y as f64 + d[1]);
            let ea = (at(a, n, fx + 1.0, fy) - at(a, n, fx - 1.0, fy)).hypot(at(a, n, fx, fy + 1.0) - at(a, n, fx, fy - 1.0));
            let eg = ((g[y * n + x + 1] - g[y * n + x - 1]) as f64).hypot((g[(y + 1) * n + x] - g[(y - 1) * n + x]) as f64);
            (sa, sg, saa, sgg, sag, count) = (sa + ea, sg + eg, saa + ea * ea, sgg + eg * eg, sag + ea * eg, count + 1.0);
        }
    }
    let (va, vg, cov) = (saa / count - (sa / count).powi(2), sgg / count - (sg / count).powi(2), sag / count - sa * sg / (count * count));
    (va > 0.0 && vg > 0.0 && cov / (va * vg).sqrt() >= AGREE).then_some([d[0] as f32, d[1] as f32])
}

/// The solution of the 4 × 4 system `m x = v` (Gauss, with pivoting), `None` if it has none.
fn solve(mut m: [[f64; 4]; 4], mut v: [f64; 4]) -> Option<[f64; 4]> {
    for i in 0..4 {
        let p = (i..4).max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()))?;
        if m[p][i].abs() < 1e-18 {
            return None;
        }
        m.swap(i, p);
        v.swap(i, p);
        let pivot = m[i];
        for r in i + 1..4 {
            let f = m[r][i] / pivot[i];
            for (a, b) in m[r].iter_mut().zip(&pivot).skip(i) {
                *a -= f * b;
            }
            v[r] -= f * v[i];
        }
    }
    let mut x = [0f64; 4];
    for i in (0..4).rev() {
        x[i] = (v[i] - (i + 1..4).map(|c| m[i][c] * x[c]).sum::<f64>()) / m[i][i];
    }
    Some(x)
}

/// `[k₁, k₃]` of the displacement along the radius `k₁ r + k₃ r³` through the tiles `(r, [along
/// the radius, across it])`, and the distance of the furthest tile that agrees with it; `None`
/// when the tiles do not tell a curve surely: too few, or too scattered.
fn fit(tiles: &[(f32, [f32; 2])]) -> Option<([f32; 2], f32)> {
    let tiles: Vec<(f64, f64)> = tiles.iter().filter(|t| t.1[1].abs() <= ACROSS).map(|t| (t.0 as f64, t.1[0] as f64)).collect();
    if tiles.len() < 10 {
        return None;
    }
    // the cubic term only when enough tiles far from the centre can tell it
    let cubic = tiles.len() >= 24 && tiles.iter().filter(|t| t.0 >= 0.7).count() >= 8;
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    // from the median of the tiles' own answers (displacement / distance), then least squares
    // where the tiles that disagree count less and less
    let mut k = [median(&mut tiles.iter().map(|t| t.1 / t.0).collect()), 0.0];
    let residue = |k: &[f64; 2], t: &(f64, f64)| t.1 - (k[0] * t.0 + k[1] * t.0.powi(3));
    let mut scale = 0.05f64;
    for _ in 0..8 {
        scale = (1.4826 * median(&mut tiles.iter().map(|t| residue(&k, t).abs()).collect())).max(0.05);
        let (mut a, mut b, mut c, mut p, mut q) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for t in &tiles {
            let e = residue(&k, t).abs();
            let w = if e <= 1.5 * scale { 1.0 } else { 1.5 * scale / e };
            let (r, r3) = (t.0, t.0.powi(3));
            (a, b, c, p, q) = (a + w * r * r, b + w * r * r3, c + w * r3 * r3, p + w * r * t.1, q + w * r3 * t.1);
        }
        let det = a * c - b * b;
        k = if cubic && det.abs() > 1e-12 { [(p * c - q * b) / det, (a * q - b * p) / det] } else { [p / a, 0.0] };
    }
    // the tiles that agree: enough of them, and close to the curve
    let agree: Vec<(f64, f64)> = tiles.iter().map(|t| (t.0, residue(&k, t))).filter(|t| t.1.abs() <= 3.0 * scale).collect();
    if agree.len() < 10 || 2 * agree.len() < tiles.len() {
        return None;
    }
    let rms = (agree.iter().map(|t| t.1 * t.1).sum::<f64>() / agree.len() as f64).sqrt();
    // how far the tiles go: the third furthest (one stray tile does not stretch the curve)
    let mut far: Vec<f64> = agree.iter().map(|t| t.0).collect();
    far.sort_by(|a, b| b.total_cmp(a));
    (rms <= 0.4).then_some(([k[0] as f32, k[1] as f32], far[2] as f32))
}

/// The lateral chromatic aberration of a 2 × 2 mosaic as a field over the frame, for the files whose
/// maker tells nothing: for red and for blue, where the colour lies against green at (x, y),
///
/// `d(p) = (a₀ + a₁ r² + a₂ r⁴ + a₃ r⁶) (p − o) + t`,
///
/// `o` the frame's centre, `r = |p − o| / radius` (radius: the half diagonal), `t` a constant shift: a
/// lens a little off the sensor's centre moves the whole field (first order), which a pure radial
/// curve about the frame's centre cannot follow (seen on a Z 9: red 0.9 photosite out on the left,
/// 0.35 on the right). The odd polynomial is the radial model of the distortion of each colour
/// (D. C. Brown, "Decentering distortion of lenses", Photogrammetric Engineering 32 (3), 1966; per
/// colour: J. Mallon, P. F. Whelan, Pattern Recognition Letters 28 (1), 2007).
///
/// Measured as [`measure_lateral`] does (each colour rebuilt from its own photosites, the shift that
/// lays it on green by least squares, tile by tile), but every tile counts by what it can tell: an
/// edge in one direction only tells the shift across it (the aperture problem of B. D. Lucas,
/// T. Kanade, 1981), so each tile's misfit is weighed by the information matrix of its own least
/// squares, `JᵀJ / σ²` (the gain and offset taken out), rather than kept or thrown whole. The six
/// numbers of each colour are fitted over all the tiles at once, iteratively reweighted (P. J.
/// Huber's weights on the weighed misfit). On a mosaic made with a known aberration (synthetic, from
/// a real picture, no low-pass filter): within 0.05 photosite.
///
/// A real lens is not quite symmetric about an axis (its elements a little tilted or off centre,
/// beyond the first order the constant shift follows): what the radial curve leaves is a smooth field
/// of its own, up to 0.2 or 0.3 photosite in places (a thin magenta line along a burnt edge in the
/// corner of a Z 9). M. Rudakova and P. Monasse ("Precise correction of lateral chromatic aberration
/// in images", PSIVT 2013) follow it with a bivariate polynomial, and find 0.1 pixel the least
/// misalignment an eye sees, 0.3 plainly; but theirs is fitted on a calibration chart, which covers
/// the frame. Told blind by the edges of one picture, a polynomial runs away where no tile has an edge
/// (a whole quarter of a Z 9: a photosite of red made up there). What is kept instead is local: the
/// frame cut in [`GRID_X`] × [`GRID_Y`] cells, each holding what its tiles tell once the radial
/// curve has been taken out (their median, weighed by the information along each direction), pulled
/// towards nothing when few tiles tell it (`n / (n + CELL_TILES)`), nothing where none does, and
/// read between the cells' centres bilinearly. Held out of the fit, the tiles of a Z 9, an IQ4, a
/// 645Z and an X1D II are all told better with the cells (by 1 to 17 %), none worse.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Field {
    pub centre: [f64; 2],
    pub radius: f64,
    /// How far from the centre (over `radius`) the picture told the field: beyond, the curve is held
    /// at its value there (the polynomial, untold in the corners, would run away: 4 photosites in
    /// the corner of a Z 9 where no tile had an edge).
    pub reach: f64,
    pub red: Shift,
    pub blue: Shift,
}

/// How many radial terms: `r`, `r³`, `r⁵`, `r⁷`.
pub const RADIAL: usize = 4;

/// The cells across and down the frame for what the radial curve leaves.
pub const GRID_X: usize = 8;
pub const GRID_Y: usize = 6;
const CELLS: usize = GRID_X * GRID_Y;
/// A cell told by `n` tiles keeps `n / (n + CELL_TILES)` of what they tell.
const CELL_TILES: f64 = 50.0;
/// A cell's shift above this (photosites) is not believed: it stays nil.
const CELL_MOST: f64 = 1.0;

/// One colour's field: the radial terms, the constant shift, and what the cells add (each `(dx,
/// dy)`, row by row from the top left), photosites.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shift {
    pub radial: [f64; RADIAL],
    pub offset: [f64; 2],
    pub cells: [[f64; 2]; CELLS],
}

impl Default for Shift {
    fn default() -> Self {
        Shift { radial: [0.0; RADIAL], offset: [0.0; 2], cells: [[0.0; 2]; CELLS] }
    }
}

impl Shift {
    fn plus(self, o: Shift) -> Shift {
        Shift {
            radial: std::array::from_fn(|k| self.radial[k] + o.radial[k]),
            offset: [self.offset[0] + o.offset[0], self.offset[1] + o.offset[1]],
            cells: std::array::from_fn(|k| [self.cells[k][0] + o.cells[k][0], self.cells[k][1] + o.cells[k][1]]),
        }
    }

    /// What the cells add at (fx, fy), in cells (`x / w × GRID_X`), bilinearly between their
    /// centres, held beyond the outer ones.
    fn cell_shift(&self, fx: f64, fy: f64) -> [f64; 2] {
        let (fx, fy) = ((fx - 0.5).clamp(0.0, (GRID_X - 1) as f64), (fy - 0.5).clamp(0.0, (GRID_Y - 1) as f64));
        let (x0, y0) = ((fx as usize).min(GRID_X - 2), (fy as usize).min(GRID_Y - 2));
        let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
        let c = |i: usize, j: usize, a: usize| self.cells[j * GRID_X + i][a];
        std::array::from_fn(|a| (c(x0, y0, a) * (1.0 - tx) + c(x0 + 1, y0, a) * tx) * (1.0 - ty) + (c(x0, y0 + 1, a) * (1.0 - tx) + c(x0 + 1, y0 + 1, a) * tx) * ty)
    }
}

impl Field {
    /// Where colour `c` (0 red, 2 blue; green none) lies against green at photosite (x, y).
    #[inline]
    pub fn shift(&self, c: usize, x: f64, y: f64) -> [f64; 2] {
        let s = match c {
            0 => &self.red,
            2 => &self.blue,
            _ => return [0.0; 2],
        };
        let (vx, vy) = ((x - self.centre[0]) / self.radius, (y - self.centre[1]) / self.radius);
        let r2 = (vx * vx + vy * vy).min(self.reach * self.reach);
        let mut f = 0.0;
        for k in (0..RADIAL).rev() {
            f = f * r2 + s.radial[k];
        }
        // the frame is 2 centre + 1 wide and high
        let cell = s.cell_shift((x + 0.5) / (2.0 * self.centre[0] + 1.0) * GRID_X as f64, (y + 0.5) / (2.0 * self.centre[1] + 1.0) * GRID_Y as f64);
        [f * vx * self.radius + s.offset[0] + cell[0], f * vy * self.radius + s.offset[1] + cell[1]]
    }

    /// The largest shift of red or blue inside a `w × h` frame (on a grid of points), photosites.
    pub fn largest(&self, w: usize, h: usize) -> f64 {
        let mut most = 0f64;
        for j in 0..=16 {
            for i in 0..=16 {
                let (x, y) = (i as f64 * (w - 1) as f64 / 16.0, j as f64 * (h - 1) as f64 / 16.0);
                for c in [0, 2] {
                    let [dx, dy] = self.shift(c, x, y);
                    most = most.max(dx.hypot(dy));
                }
            }
        }
        most
    }

    fn plus(self, o: Field) -> Field {
        Field { red: self.red.plus(o.red), blue: self.blue.plus(o.blue), reach: self.reach.min(o.reach), ..self }
    }
}

/// The side of a tile for the field, and the step between two (they overlap by half).
const FIELD_TILE: usize = 128;
const FIELD_STEP: usize = 64;
/// The least tiles a colour's field is told by.
const FIELD_TILES: usize = 60;

/// The lateral chromatic aberration of the lens that made the 2 × 2 mosaic `cfa` (`w × h`, black 0),
/// measured twice: once, then once more on the mosaic with the first measure taken out (what the
/// first fit could not follow), the two added; the cells from what the second curve leaves on the
/// second measure's tiles (see [`Field`]). `None` when the picture cannot tell it surely (too
/// few tiles with edges) or when there is none worth correcting (under 0.15 photosite anywhere), or
/// none a lens makes (over 6). `ceiling`: the value burnt photosites of each colour read.
pub fn measure_field(cfa: &[f32], w: usize, h: usize, pattern: crate::Bayer, ceiling: [f32; 3]) -> Option<Field> {
    let (first, _) = measure_field_once(cfa, w, h, pattern, ceiling)?;
    let mut fixed = cfa.to_vec();
    take_out_field(&mut fixed, w, h, pattern, &first);
    let field = match measure_field_once(&fixed, w, h, pattern, ceiling) {
        Some((more, found)) => {
            // what the second curve leaves on the second measure's tiles, cell by cell (the shifts
            // are small: taking the curve out of what the tiles tell is as taking it out of the mosaic)
            let left: Vec<Told> = found
                .iter()
                .map(|(p, d)| {
                    let less = |k: usize, c: usize| d[k].map(|(d, s)| {
                        let m = more.shift(c, p[0], p[1]);
                        ([d[0] - m[0], d[1] - m[1]], s)
                    });
                    (*p, [less(0, 0), less(1, 2)])
                })
                .collect();
            let mut field = first.plus(more);
            field.red.cells = cells_of(&left, 0, w, h);
            field.blue.cells = cells_of(&left, 1, w, h);
            field
        }
        None => first,
    };
    let most = field.largest(w, h);
    (most >= LEAST as f64 && most <= MOST).then_some(field)
}

/// A tile's centre, and for red and blue the shift and the information on it.
/// A tile for the fit: its centre, the shift measured there, the information on it.
type Tile = ([f64; 2], [f64; 2], [[f64; 2]; 2]);

type Told = ([f64; 2], [Option<([f64; 2], [[f64; 2]; 2])>; 2]);

/// Every tile of the mosaic that tells something: its centre, and for red and blue the shift and
/// the information on it.
fn field_tiles(cfa: &[f32], w: usize, h: usize, pattern: crate::Bayer, ceiling: [f32; 3]) -> Vec<Told> {
    let (nx, ny) = ((w - FIELD_TILE) / FIELD_STEP, (h - FIELD_TILE) / FIELD_STEP);
    (0..nx * ny)
        .into_par_iter()
        .filter_map(|k| {
            let (x0, y0) = ((k % nx) * FIELD_STEP, (k / nx) * FIELD_STEP);
            let planes = rebuilt(cfa, w, pattern, x0, y0, FIELD_TILE, ceiling)?;
            let p = [x0 as f64 + FIELD_TILE as f64 / 2.0, y0 as f64 + FIELD_TILE as f64 / 2.0];
            Some((p, [informed(&planes[0], &planes[1], FIELD_TILE), informed(&planes[2], &planes[1], FIELD_TILE)]))
        })
        .collect()
}

/// The cells of colour `k` (0 red, 1 blue) told by the tiles `found` of a `w × h` frame: in each,
/// the median of the tiles' shifts along x weighed by their information along x, and the same
/// along y, kept `n / (n + CELL_TILES)`; nil where no tile tells, or where they tell more than
/// [`CELL_MOST`].
fn cells_of(found: &[Told], k: usize, w: usize, h: usize) -> [[f64; 2]; CELLS] {
    let mut each: Vec<Vec<([f64; 2], [f64; 2])>> = vec![Vec::new(); CELLS];
    for (p, d) in found {
        if let Some((d, s)) = d[k] {
            let (i, j) = (((p[0] / w as f64 * GRID_X as f64) as usize).min(GRID_X - 1), ((p[1] / h as f64 * GRID_Y as f64) as usize).min(GRID_Y - 1));
            each[j * GRID_X + i].push((d, [s[0][0], s[1][1]]));
        }
    }
    std::array::from_fn(|c| {
        let tiles = &each[c];
        if tiles.is_empty() {
            return [0.0; 2];
        }
        let told: [f64; 2] = std::array::from_fn(|a| weighted_median(tiles.iter().map(|(d, s)| (d[a], s[a]))));
        if told[0].hypot(told[1]) > CELL_MOST {
            return [0.0; 2];
        }
        let keep = tiles.len() as f64 / (tiles.len() as f64 + CELL_TILES);
        [told[0] * keep, told[1] * keep]
    })
}

/// The median of `(value, weight)` pairs, each counting by its weight.
fn weighted_median(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let mut v: Vec<(f64, f64)> = pairs.filter(|(x, s)| x.is_finite() && *s > 0.0).collect();
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = v.iter().map(|p| p.1).sum::<f64>() / 2.0;
    let mut acc = 0.0;
    for (x, s) in &v {
        acc += s;
        if acc >= half {
            return *x;
        }
    }
    v[v.len() - 1].0
}

/// The radial curve the mosaic tells, and the tiles that told it.
fn measure_field_once(cfa: &[f32], w: usize, h: usize, pattern: crate::Bayer, ceiling: [f32; 3]) -> Option<(Field, Vec<Told>)> {
    assert_eq!(cfa.len(), w * h, "mosaic size");
    if w < 4 * FIELD_TILE || h < 4 * FIELD_TILE {
        return None;
    }
    let centre = [(w - 1) as f64 / 2.0, (h - 1) as f64 / 2.0];
    let radius = centre[0].hypot(centre[1]);
    let found = field_tiles(cfa, w, h, pattern, ceiling);
    // the farthest tiles that told something (the 99th percentile of their distances to the centre)
    let mut far: Vec<f64> = found.iter().filter(|(_, d)| d[0].is_some() || d[1].is_some()).map(|(p, _)| (p[0] - centre[0]).hypot(p[1] - centre[1]) / radius).collect();
    if far.is_empty() {
        return None;
    }
    far.sort_by(f64::total_cmp);
    let reach = far[(far.len() - 1) * 99 / 100];
    let shift = |k: usize| -> Option<Shift> {
        let tiles: Vec<Tile> = found.iter().filter_map(|(p, d)| d[k].map(|(d, s)| (*p, d, s))).collect();
        if tiles.len() < FIELD_TILES {
            return None;
        }
        fit_field(&tiles, centre, radius)
    };
    let field = Field { centre, radius, reach, red: shift(0)?, blue: shift(1)? };
    Some((field, found))
}

/// The shift that lays `a` on green `g` over a tile of side `n` (as [`displacement`]), and the
/// information the tile holds on it: `JᵀJ / σ²`, `J` the slopes of `a`, the gain and the offset
/// fitted with it taken out (the Schur complement of their block), `σ²` what the fit leaves.
fn informed(a: &[f32], g: &[f32], n: usize) -> Option<([f64; 2], [[f64; 2]; 2])> {
    let d = displacement(a, g, n)?;
    let (dx, dy) = (d[0] as f64, d[1] as f64);
    let mut m = [[0f64; 4]; 4];
    let mut v = [0f64; 4];
    let mut rows = Vec::with_capacity((n - 2 * SKIRT) * (n - 2 * SKIRT));
    for y in SKIRT..n - SKIRT {
        for x in SKIRT..n - SKIRT {
            let (fx, fy) = (x as f64 + dx, y as f64 + dy);
            let here = at(a, n, fx, fy);
            let row = [(at(a, n, fx + 1.0, fy) - at(a, n, fx - 1.0, fy)) / 2.0, (at(a, n, fx, fy + 1.0) - at(a, n, fx, fy - 1.0)) / 2.0, g[y * n + x] as f64, 1.0];
            for i in 0..4 {
                for j in 0..4 {
                    m[i][j] += row[i] * row[j];
                }
                v[i] += row[i] * here;
            }
            rows.push((row[2], here));
        }
    }
    // the residue of a(x + d) ≈ gain g + offset (the slopes' part is nil at the solution)
    let det = m[2][2] * m[3][3] - m[2][3] * m[3][2];
    if det.abs() < 1e-18 {
        return None;
    }
    let gain = (v[2] * m[3][3] - v[3] * m[2][3]) / det;
    let offset = (m[2][2] * v[3] - m[3][2] * v[2]) / det;
    let s2 = rows.iter().map(|(gv, here)| (here - gain * gv - offset).powi(2)).sum::<f64>() / rows.len() as f64;
    if s2 <= 0.0 {
        return None;
    }
    // Schur complement: m_dd − m_dk m_kk⁻¹ m_kd
    let inv = [[m[3][3] / det, -m[2][3] / det], [-m[3][2] / det, m[2][2] / det]];
    let mut info = [[0f64; 2]; 2];
    for (i, row) in info.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let mut c = m[i][j];
            for p in 0..2 {
                for q in 0..2 {
                    c -= m[i][2 + p] * inv[p][q] * m[2 + q][j];
                }
            }
            *cell = c / s2;
        }
    }
    Some(([dx, dy], info))
}

/// One colour's [`Shift`] through the tiles `(centre, shift, information)`: weighted least squares
/// on `Σ eᵀ S e`, `e` the misfit, Huber's weights on `√(eᵀ S e)`.
fn fit_field(tiles: &[Tile], centre: [f64; 2], radius: f64) -> Option<Shift> {
    const N: usize = RADIAL + 2;
    // the model's rows for a tile: d = M θ
    let rows = |p: [f64; 2]| -> [[f64; N]; 2] {
        let (vx, vy) = ((p[0] - centre[0]) / radius, (p[1] - centre[1]) / radius);
        let r2 = vx * vx + vy * vy;
        let mut m = [[0f64; N]; 2];
        let [mx, my] = &mut m;
        let mut pw = 1.0;
        for (a, b) in mx.iter_mut().zip(my.iter_mut()).take(RADIAL) {
            *a = vx * pw * radius;
            *b = vy * pw * radius;
            pw *= r2;
        }
        m[0][RADIAL] = 1.0;
        m[1][RADIAL + 1] = 1.0;
        m
    };
    let misfit = |t: &Tile, theta: &[f64; N]| -> f64 {
        let m = rows(t.0);
        let e = [t.1[0] - (0..N).map(|k| m[0][k] * theta[k]).sum::<f64>(), t.1[1] - (0..N).map(|k| m[1][k] * theta[k]).sum::<f64>()];
        (e[0] * (t.2[0][0] * e[0] + t.2[0][1] * e[1]) + e[1] * (t.2[1][0] * e[0] + t.2[1][1] * e[1])).max(0.0).sqrt()
    };
    let mut weight = vec![1f64; tiles.len()];
    let mut theta = [0f64; N];
    for _ in 0..10 {
        let mut a = [[0f64; N]; N];
        let mut b = [0f64; N];
        for (t, &wt) in tiles.iter().zip(&weight) {
            let m = rows(t.0);
            // Mᵀ S M and Mᵀ S d
            for i in 0..N {
                let si = [t.2[0][0] * m[0][i] + t.2[0][1] * m[1][i], t.2[1][0] * m[0][i] + t.2[1][1] * m[1][i]];
                for j in 0..N {
                    a[i][j] += wt * (si[0] * m[0][j] + si[1] * m[1][j]);
                }
                b[i] += wt * (si[0] * t.1[0] + si[1] * t.1[1]);
            }
        }
        for (i, row) in a.iter_mut().enumerate() {
            row[i] += 1e-9;
        }
        theta = solve_n(a, b)?;
        // Huber's weights on the weighed misfits
        let q: Vec<f64> = tiles.iter().map(|t| misfit(t, &theta)).collect();
        let mut sorted = q.clone();
        sorted.sort_by(f64::total_cmp);
        let k = 1.345 * 1.4826 * sorted[sorted.len() / 2] + 1e-12;
        for (w, q) in weight.iter_mut().zip(&q) {
            *w = if *q <= k { 1.0 } else { k / q };
        }
    }
    Some(Shift { radial: std::array::from_fn(|k| theta[k]), offset: [theta[RADIAL], theta[RADIAL + 1]], ..Shift::default() })
}

/// The solution of `m x = v` (Gauss, with pivoting), `None` if it has none.
fn solve_n<const N: usize>(mut m: [[f64; N]; N], mut v: [f64; N]) -> Option<[f64; N]> {
    for i in 0..N {
        let p = (i..N).max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()))?;
        if m[p][i].abs() < 1e-30 {
            return None;
        }
        m.swap(i, p);
        v.swap(i, p);
        let pivot = m[i];
        for r in i + 1..N {
            let f = m[r][i] / pivot[i];
            for (a, b) in m[r].iter_mut().zip(&pivot).skip(i) {
                *a -= f * b;
            }
            v[r] -= f * v[i];
        }
    }
    let mut x = [0f64; N];
    for i in (0..N).rev() {
        x[i] = (v[i] - (i + 1..N).map(|c| m[i][c] * x[c]).sum::<f64>()) / m[i][i];
    }
    Some(x)
}

/// `field` taken out of the 2 × 2 mosaic `cfa`: each red and blue photosite takes the value its
/// colour shows where its picture lies (`site + shift`), read on that colour's own photosites
/// (cubic, Catmull–Rom, on the colour's half-resolution lattice). Green stays.
pub fn take_out_field(cfa: &mut [f32], w: usize, h: usize, pattern: crate::Bayer, field: &Field) {
    assert_eq!(cfa.len(), w * h, "mosaic size");
    let (qw, qh) = (w / 2, h / 2);
    for c in [0usize, 2] {
        // where colour c sits in the 2 × 2 pattern
        let Some(k) = (0..4).find(|&k| pattern.0[k] as usize == c) else { continue };
        let (px, py) = (k % 2, k / 2);
        let plane: Vec<f32> = (0..qw * qh).map(|i| cfa[(2 * (i / qw) + py) * w + 2 * (i % qw) + px]).collect();
        let fresh: Vec<f32> = (0..qw * qh)
            .into_par_iter()
            .map(|i| {
                let (qx, qy) = (i % qw, i / qw);
                let [dx, dy] = field.shift(c, (2 * qx + px) as f64, (2 * qy + py) as f64);
                // on the colour's lattice: (x − px) / 2
                cubic(&plane, qw, qh, qx as f64 + dx / 2.0, qy as f64 + dy / 2.0)
            })
            .collect();
        for (i, v) in fresh.into_iter().enumerate() {
            cfa[(2 * (i / qw) + py) * w + 2 * (i % qw) + px] = v;
        }
    }
}

/// `p` (`w × h`) at (x, y), Catmull–Rom across 4 × 4 values, the edges held, and held between the
/// four nearest values: the cubic's overshoot on a hard edge (a burnt highlight against the sky)
/// would put a colour above the sensor's white, or under its black, where it is not.
fn cubic(p: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    let (x0, y0) = (x.floor(), y.floor());
    let (tx, ty) = (x - x0, y - y0);
    let k = |t: f64| [((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0, ((-1.5 * t + 2.0) * t + 0.5) * t, (0.5 * t - 0.5) * t * t];
    let (kx, ky) = (k(tx), k(ty));
    let mut s = 0f64;
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for (j, wy) in ky.iter().enumerate() {
        let yy = (y0 as isize + j as isize - 1).clamp(0, h as isize - 1) as usize;
        let mut r = 0f64;
        for (i, wx) in kx.iter().enumerate() {
            let xx = (x0 as isize + i as isize - 1).clamp(0, w as isize - 1) as usize;
            let v = p[yy * w + xx];
            r += wx * v as f64;
            if (1..3).contains(&i) && (1..3).contains(&j) {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        s += wy * r;
    }
    (s as f32).clamp(lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtrans::tests::{mosaic, XT3};
    use crate::Bayer;

    /// A wall of tiles: edges along both axes all over the frame.
    fn wall(x: f32, y: f32) -> [f32; 3] {
        let l = 0.35 + 0.25 * (6.0 * (x * 0.17).sin()).tanh() * (6.0 * (y * 0.153).sin()).tanh();
        [0.8 * l, l, 0.6 * l + 0.05]
    }

    fn through(lens: &Lateral, f: fn(f32, f32) -> [f32; 3]) -> impl Fn(f32, f32) -> [f32; 3] {
        let lens = *lens;
        move |x, y| {
            let mut px = f(x, y);
            for c in [0, 2] {
                let [dx, dy] = lens.shift(c, x, y);
                px[c] = f(x - dx, y - dy)[c];
            }
            px
        }
    }

    #[test]
    fn a_lens_is_measured_on_the_mosaic() {
        let (w, h) = (768, 576);
        let lens = Lateral::cubic([384.0, 288.0], 480.0, [-2.4, -0.5], [3.0, 0.4]);
        let cfa = mosaic(w, h, XT3, through(&lens, wall));
        let found = measure(&cfa, w, h, XT3, [10.0; 3], None, 96).expect("a lens to be found");
        assert_eq!((found.centre, found.radius), (lens.centre, lens.radius));
        // within a tenth of a photosite as far as the tiles go (0.86), within two tenths at the
        // corner, where nothing was measured
        for (r, close) in [(0.5f32, 0.1), (0.85, 0.1), (1.0, 0.2)] {
            for c in [0, 2] {
                let (got, want) = (found.along(c, r), lens.along(c, r));
                assert!((got - want).abs() < close, "colour {c} at {r}: {got} for {want}");
            }
        }
        // the same on a 2 × 2 pattern
        let cfa: Vec<f32> = (0..w * h).map(|i| through(&lens, wall)((i % w) as f32, (i / w) as f32)[Bayer::RGGB.color(i % w, i / w)]).collect();
        let found = measure(&cfa, w, h, Bayer::RGGB, [10.0; 3], None, 96).expect("a lens to be found");
        assert!((found.along(0, 0.85) - lens.along(0, 0.85)).abs() < 0.1 && (found.along(2, 0.85) - lens.along(2, 0.85)).abs() < 0.1, "{found:?}");
    }

    /// The curve is told by its samples: a straight line between two, the last one held beyond,
    /// along the radius, nothing for green nor at the centre.
    #[test]
    fn a_lens_is_a_curve_along_the_radius() {
        let lens = Lateral::new([100.0, 50.0], 200.0, |r| 4.0 * r, |r| -2.0 * r * r);
        assert_eq!(Lateral::distance(0), 0.0);
        assert!((Lateral::distance(SAMPLES - 1) - 1.125).abs() < 1e-6 && (Lateral::distance(24) - 1.0).abs() < 1e-6);
        assert!((lens.along(0, 0.5) - 2.0).abs() < 1e-5 && (lens.along(0, 1.0) - 4.0).abs() < 1e-5);
        // between two samples of a curved one: within what a straight line misses
        assert!((lens.along(2, 0.51) + 2.0 * 0.51 * 0.51).abs() < 2e-3);
        assert_eq!(lens.along(0, 3.0), lens.along(0, 1.125));
        assert_eq!((lens.along(1, 0.7), lens.shift(1, 180.0, 90.0), lens.shift(0, 100.0, 50.0)), (0.0, [0.0; 2], [0.0; 2]));
        // 100 photosites right of the centre, half the radius: red 2 photosites further right, blue half a one back
        let (red, blue) = (lens.shift(0, 200.0, 50.0), lens.shift(2, 200.0, 50.0));
        assert!((red[0] - 2.0).abs() < 1e-5 && red[1] == 0.0 && (blue[0] + 0.5).abs() < 1e-5, "{red:?} {blue:?}");
        assert!((lens.largest() - 4.0).abs() < 1e-5 && !lens.is_none());
        assert!(Lateral::cubic([0.0; 2], 1.0, [0.0; 2], [0.0; 2]).is_none());
    }

    /// A lens whose curve bends (red stops growing before the corner, blue comes back), and the
    /// curve its maker tells: the right shape, but a slow gap to what the picture shows.
    fn bent() -> (Lateral, Lateral) {
        let (red, blue) = (|r: f32| 3.0 * (1.6 * r).sin(), |r: f32| 1.2 * r * (1.0 - 1.5 * r * r + 1.3 * r.powi(4)));
        let lens = Lateral::new([384.0, 288.0], 480.0, red, blue);
        let told = Lateral::new([384.0, 288.0], 480.0, move |r| red(r) - 0.4 * r, move |r| blue(r) + 1.1 * r - 0.5 * r * r * r);
        (lens, told)
    }

    #[test]
    fn a_known_curve_is_adjusted_to_the_picture() {
        let (w, h) = (768, 576);
        let (lens, told) = bent();
        let cfa = mosaic(w, h, XT3, through(&lens, wall));
        let worst = |found: &Lateral| [0.25f32, 0.5, 0.75, 0.9, 1.0].iter().flat_map(|&r| [0, 2].map(|c| (found.along(c, r) - lens.along(c, r)).abs())).fold(0.0, f32::max);
        // the maker's curve as it is: over a photosite off; adjusted to the picture: within 0.15
        // everywhere, the corner included
        assert!(worst(&told) > 0.6);
        let found = measure(&cfa, w, h, XT3, [10.0; 3], Some(&told), 96).expect("a lens to be found");
        assert!(worst(&found) < 0.15, "{}", worst(&found));
        // the picture alone cannot tell such a shape in the corner
        let alone = measure(&cfa, w, h, XT3, [10.0; 3], None, 96).map_or(f32::MAX, |l| worst(&l));
        assert!(alone > 2.0 * worst(&found), "{alone}");
    }

    #[test]
    fn a_known_curve_is_kept_or_dropped() {
        let (w, h) = (768, 576);
        let (lens, told) = bent();
        // a picture that cannot tell (no edge): the known curve as it is
        let flat = mosaic(w, h, XT3, |x, y| [0.3 + 0.0002 * x, 0.4, 0.2 + 0.0001 * y]);
        let found = measure(&flat, w, h, XT3, [10.0; 3], Some(&told), 96).expect("the known curve");
        for c in [0, 2] {
            for r in [0.3f32, 0.7, 1.0] {
                assert!((found.along(c, r) - told.along(c, r)).abs() < 1e-5);
            }
        }
        // too small a picture for a dozen tiles: the same
        assert!(measure(&flat[..w * 200], w, 200, XT3, [10.0; 3], Some(&told), 96).is_some());
        // a known curve that displaces nothing, on a perfect lens: nothing to correct
        let nothing = Lateral::cubic(lens.centre, lens.radius, [0.0; 2], [0.0; 2]);
        assert_eq!(measure(&mosaic(w, h, XT3, wall), w, h, XT3, [10.0; 3], Some(&nothing), 96), None);
        // a known curve the picture does not follow at all (read wrong, another lens): the tiles
        // tell their own
        let real = Lateral::cubic(lens.centre, lens.radius, [-2.4, -0.5], [3.0, 0.4]);
        let wrong = Lateral::new(lens.centre, lens.radius, |r| 3.0 * (9.0 * r).sin(), |r| -3.0 * (7.0 * r).sin());
        let found = measure(&mosaic(w, h, XT3, through(&real, wall)), w, h, XT3, [10.0; 3], Some(&wrong), 96).expect("a lens to be found");
        for c in [0, 2] {
            assert!((found.along(c, 0.5) - real.along(c, 0.5)).abs() < 0.1 && (found.along(c, 0.85) - real.along(c, 0.85)).abs() < 0.1, "{found:?}");
        }
        // the same on a picture of 20 tiles: they tell a curve of their own, but are too few to
        // overrule the known one
        let (w, h) = (480, 384);
        let (real, wrong) = (Lateral { centre: [240.0, 192.0], ..real }, Lateral { centre: [240.0, 192.0], ..wrong });
        let cfa = mosaic(w, h, XT3, through(&real, wall));
        assert!(measure(&cfa, w, h, XT3, [10.0; 3], None, 96).is_some());
        assert_eq!(measure(&cfa, w, h, XT3, [10.0; 3], Some(&wrong), 96), Some(wrong));
    }

    #[test]
    fn no_lens_is_made_up() {
        let (w, h) = (768, 576);
        // a perfect lens: nothing worth correcting
        assert_eq!(measure(&mosaic(w, h, XT3, wall), w, h, XT3, [10.0; 3], None, 96), None);
        // a picture without an edge
        assert_eq!(measure(&mosaic(w, h, XT3, |x, y| [0.3 + 0.0002 * x, 0.4, 0.2 + 0.0001 * y]), w, h, XT3, [10.0; 3], None, 96), None);
        // colours displaced sideways, the same everywhere: not a lens
        let slid = |x: f32, y: f32| [wall(x - 1.5, y)[0], wall(x, y)[1], wall(x + 1.5, y)[2]];
        assert_eq!(measure(&mosaic(w, h, XT3, slid), w, h, XT3, [10.0; 3], None, 96), None);
        // burnt all over
        assert_eq!(measure(&mosaic(w, h, XT3, wall), w, h, XT3, [0.3; 3], None, 96), None);
        // too small to hold enough tiles
        assert_eq!(measure_lateral(&mosaic(w, h, XT3, wall), w, h, XT3, [10.0; 3], None), None);
    }

    /// A 2 × 2 mosaic through a lens with a field of its own (a magnification difference that
    /// grows, and the whole field shifted as by a lens off centre): told within a tenth of a
    /// photosite over the frame, and taken out.
    #[test]
    fn a_field_is_measured_and_taken_out() {
        let (w, h) = (1024, 768);
        let centre = [(w - 1) as f64 / 2.0, (h - 1) as f64 / 2.0];
        let radius = centre[0].hypot(centre[1]);
        let red = Shift { radial: [1.2 / radius, 0.8 / radius, 0.0, 0.0], offset: [0.3, -0.2], ..Shift::default() };
        let blue = Shift { radial: [-0.9 / radius, 0.0, 0.6 / radius, 0.0], offset: [-0.25, 0.1], ..Shift::default() };
        let lens = Field { centre, radius, reach: 2.0, red, blue };
        let through = |x: f32, y: f32| {
            let mut px = wall(x, y);
            for c in [0, 2] {
                let [dx, dy] = lens.shift(c, x as f64, y as f64);
                px[c] = wall(x - dx as f32, y - dy as f32)[c];
            }
            px
        };
        let cfa: Vec<f32> = (0..w * h).map(|i| through((i % w) as f32, (i / w) as f32)[Bayer::RGGB.color(i % w, i / w)]).collect();
        let found = measure_field(&cfa, w, h, Bayer::RGGB, [10.0; 3]).expect("a field to be found");
        let mut worst = 0f64;
        for (x, y) in [(100.0, 100.0), (900.0, 650.0), (512.0, 100.0), (150.0, 600.0), (700.0, 380.0)] {
            for c in [0, 2] {
                let (a, b) = (found.shift(c, x, y), lens.shift(c, x, y));
                worst = worst.max((a[0] - b[0]).hypot(a[1] - b[1]));
            }
        }
        assert!(worst < 0.1, "{worst} {found:?}");
        // taken out: what is left is under 0.15 photosite
        let mut fixed = cfa.clone();
        take_out_field(&mut fixed, w, h, Bayer::RGGB, &found);
        assert!(measure_field(&fixed, w, h, Bayer::RGGB, [10.0; 3]).is_none_or(|f| f.largest(w, h) < 0.15));
    }

    /// The cells: the weighed median of their tiles, kept by how many tell it, nil where none does or
    /// beyond the most a cell may move; read bilinearly between their centres, held beyond.
    #[test]
    fn the_cells_keep_what_their_tiles_tell() {
        let (w, h) = (800, 600);
        let s = [[4.0, 0.0], [0.0, 1.0]];
        let mut found: Vec<Told> = Vec::new();
        // top left cell: 50 tiles at 0.2 along x and two strays with little information
        for i in 0..50 {
            found.push(([10.0 + i as f64, 10.0], [Some(([0.2, -0.1], s)), None]));
        }
        found.push(([20.0, 20.0], [Some(([3.0, 3.0], [[0.1, 0.0], [0.0, 0.1]])), None]));
        found.push(([30.0, 20.0], [Some(([-3.0, -3.0], [[0.1, 0.0], [0.0, 0.1]])), None]));
        // the cell right of it: one tile only, kept 1 / 51
        found.push(([150.0, 10.0], [Some(([0.51, 0.0], s)), None]));
        // bottom right: told far too much to be believed
        found.push(([790.0, 590.0], [Some(([2.0, 0.0], s)), None]));
        let cells = cells_of(&found, 0, w, h);
        let kept = 52.0 / 102.0;
        assert!((cells[0][0] - 0.2 * kept).abs() < 1e-9 && (cells[0][1] + 0.1 * kept).abs() < 1e-9, "{:?}", cells[0]);
        assert!((cells[1][0] - 0.01).abs() < 1e-9);
        assert_eq!(cells[CELLS - 1], [0.0; 2]);
        assert_eq!(cells[5], [0.0; 2]);
        // blue told nothing
        assert!(cells_of(&found, 1, w, h).iter().all(|c| *c == [0.0; 2]));
        // between the centres of the first two cells, half of each; held before the first centre
        let shift = Shift { cells: std::array::from_fn(|k| if k == 0 { [1.0, 0.0] } else { [0.0; 2] }), ..Shift::default() };
        assert!((shift.cell_shift(1.0, 0.5)[0] - 0.5).abs() < 1e-12);
        assert_eq!(shift.cell_shift(0.1, 0.1), [1.0, 0.0]);
        assert_eq!(shift.cell_shift(2.5, 0.5), [0.0, 0.0]);
    }

    /// A perfect lens, a picture without edges, a picture too small: no field.
    #[test]
    fn no_field_is_made_up() {
        let (w, h) = (1024, 768);
        let cfa: Vec<f32> = (0..w * h).map(|i| wall((i % w) as f32, (i / w) as f32)[Bayer::RGGB.color(i % w, i / w)]).collect();
        assert_eq!(measure_field(&cfa, w, h, Bayer::RGGB, [10.0; 3]), None);
        let flat: Vec<f32> = (0..w * h).map(|i| [0.3, 0.4, 0.2][Bayer::RGGB.color(i % w, i / w)]).collect();
        assert_eq!(measure_field(&flat, w, h, Bayer::RGGB, [10.0; 3]), None);
        assert_eq!(measure_field(&cfa[..w * 300], w, 300, Bayer::RGGB, [10.0; 3]), None);
    }
}
