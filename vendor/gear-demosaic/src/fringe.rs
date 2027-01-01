//! Coloured fringes taken off the strong edges of a demosaiced picture: the purple (or green)
//! a lens leaves along a bright edge, whether its colours fall beside each other (lateral
//! aberration) or are focused before or behind the sensor (axial aberration: the purple around
//! highlights out of the plane of focus), which no realignment of the colours removes.
//!
//! The method of S.-W. Chung, B.-K. Kim, W.-J. Song, "Detecting and eliminating chromatic
//! aberration in digital images", IEEE TIP 19 (6), 2010, along the rows then the columns: across an
//! edge, where green goes from one level to another, the colour differences R − G and B − G of a
//! true edge stay between those of its two sides; a fringe takes them out of that range. So,
//! within each transition (green rising or falling steadily, widened by a few pixels), each
//! difference is brought back within the range of the two sides, only ever towards grey. Only strong edges
//! next to bright light are looked at (the fringes are seen there), and no colour is ever added.

use rayon::prelude::*;

/// The widest transition looked at, in pixels (a fringe is a few pixels wide).
const WIDEST: usize = 24;
/// How far a transition is widened on each side: a fringe goes on past the end of green's step.
const WIDEN: usize = 4;
/// The bright side of an edge must reach this (balanced, the sensor's white at 1)...
const BRIGHT: f32 = 0.05;
/// ...and be this many times the dark side.
const CONTRAST: f32 = 1.6;

/// A band of columns done apart: its first column, its columns, how many pixels changed.
type Band = (usize, Vec<Vec<[f32; 3]>>, usize);

/// `rgb` (`w × h`, camera RGB not balanced) with its fringes taken off; `wb` the white balance
/// (green 1) under which a grey is grey. Returns how many pixels changed.
pub fn defringe(rgb: &mut [[f32; 3]], w: usize, h: usize, wb: [f32; 3]) -> usize {
    assert_eq!(rgb.len(), w * h, "picture size");
    let wb = wb.map(|v| if v.is_finite() && v > 0.0 { v } else { 1.0 });
    rgb.par_iter_mut().for_each(|p| {
        for c in 0..3 {
            p[c] *= wb[c];
        }
    });
    let mut changed: usize = rgb.par_chunks_mut(w).map(line).sum();
    // the columns, a band of them at a time
    const BAND: usize = 64;
    for x0 in (0..w).step_by(BAND * 64) {
        let bands: Vec<Band> = (x0..(x0 + BAND * 64).min(w))
            .step_by(BAND)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|b0| {
                let mut n = 0;
                let cols: Vec<Vec<[f32; 3]>> = (b0..(b0 + BAND).min(w))
                    .map(|x| {
                        let mut col: Vec<[f32; 3]> = (0..h).map(|y| rgb[y * w + x]).collect();
                        n += line(&mut col);
                        col
                    })
                    .collect();
                (b0, cols, n)
            })
            .collect();
        for (b0, cols, n) in bands {
            for (i, col) in cols.into_iter().enumerate() {
                for (y, p) in col.into_iter().enumerate() {
                    rgb[y * w + b0 + i] = p;
                }
            }
            changed += n;
        }
    }
    rgb.par_iter_mut().for_each(|p| {
        for c in 0..3 {
            p[c] /= wb[c];
        }
    });
    changed
}

/// One row or column (balanced): its fringes taken off, in place. Returns how many pixels changed.
fn line(px: &mut [[f32; 3]]) -> usize {
    let n = px.len();
    if n < 4 {
        return 0;
    }
    let g = |p: &[[f32; 3]], i: usize| p[i][1];
    let k = |p: &[[f32; 3]], i: usize| [p[i][0] - p[i][1], p[i][2] - p[i][1]];
    let mut changed = 0;
    let mut i = 0;
    while i + 1 < n {
        let d = g(px, i + 1) - g(px, i);
        if d == 0.0 {
            i += 1;
            continue;
        }
        // the run where green goes steadily one way
        let s = d.signum();
        let mut j = i + 1;
        while j + 1 < n && (g(px, j + 1) - g(px, j)) * s > 0.0 {
            j += 1;
        }
        let (lo, hi) = (g(px, i).min(g(px, j)), g(px, i).max(g(px, j)));
        if j - i > WIDEST || hi < BRIGHT || hi < CONTRAST * lo.max(0.0) {
            i = j;
            continue;
        }
        // widened (a fringe goes on past the end of green's step) while green stays level or goes
        // on the same way: never past a turn (the middle of a thin line is its own side); the
        // two sides: a pixel beyond
        let level = 0.02 * hi;
        let mut a = i;
        while a > 0 && i - a < WIDEN && (g(px, a) - g(px, a - 1)) * s > -level {
            a -= 1;
        }
        let mut b = j;
        while b + 1 < n && b - j < WIDEN && (g(px, b + 1) - g(px, b)) * s > -level {
            b += 1;
        }
        let (kl, kr) = (k(px, a.saturating_sub(1)), k(px, (b + 1).min(n - 1)));
        for p in px.iter_mut().take(b + 1).skip(a) {
            let mut moved = false;
            for (c, ch) in [(0usize, 0usize), (1, 2)] {
                let (lo, hi) = (kl[c].min(kr[c]), kl[c].max(kr[c]));
                let kc = p[ch] - p[1];
                let kept = kc.clamp(lo, hi);
                if kept.abs() < kc.abs() {
                    // never more colour than there was: the difference only shrinks towards the range
                    p[ch] = (p[1] + kept).max(0.0);
                    moved = true;
                }
            }
            changed += moved as usize;
        }
        i = j.max(i + 1);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bright white bar on a dark green ground, a purple fringe two pixels wide on each side of
    /// it: gone; the bar and the ground as they were.
    #[test]
    fn a_purple_fringe_goes() {
        let (w, h) = (64, 16);
        let ground = [0.02f32, 0.05, 0.03];
        let mut rgb = vec![ground; w * h];
        for y in 0..h {
            for x in 0..w {
                let p = &mut rgb[y * w + x];
                if (28..36).contains(&x) {
                    *p = [0.9; 3];
                } else if (26..28).contains(&x) || (36..38).contains(&x) {
                    // purple: red and blue well over green
                    *p = [0.25, 0.08, 0.3];
                }
            }
        }
        let changed = defringe(&mut rgb, w, h, [1.0; 3]);
        assert!(changed > 0);
        for x in [26, 27, 36, 37] {
            let p = rgb[8 * w + x];
            // no longer purple: red and blue at most green's, or at most the ground's excess over it
            assert!(p[0] - p[1] <= 1e-6 && p[2] - p[1] <= 1e-6, "x {x}: {p:?}");
        }
        assert_eq!(rgb[8 * w + 32], [0.9; 3]);
        assert_eq!(rgb[8 * w + 5], ground);
    }

    /// A true coloured edge (a red object against white) keeps its colours; so does a flat or a
    /// dim picture.
    #[test]
    fn true_colours_stay() {
        let (w, h) = (64, 8);
        let mut rgb: Vec<[f32; 3]> = (0..w * h).map(|i| if i % w < 30 { [0.8, 0.1, 0.08] } else if i % w < 33 { [0.85, 0.45, 0.45] } else { [0.9, 0.9, 0.9] }).collect();
        let before = rgb.clone();
        defringe(&mut rgb, w, h, [1.0; 3]);
        for (a, b) in rgb.iter().zip(&before) {
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() < 1e-6, "{a:?} for {b:?}");
            }
        }
        let mut dim: Vec<[f32; 3]> = (0..w * h).map(|i| if i % w < 32 { [0.01, 0.02, 0.05] } else { [0.08, 0.03, 0.1] }).collect();
        let before = dim.clone();
        assert_eq!(defringe(&mut dim, w, h, [1.0; 3]), 0);
        assert!(dim == before);
    }
}
