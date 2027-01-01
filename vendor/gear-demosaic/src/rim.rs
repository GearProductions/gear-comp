//! The rim of burnt highlights: the one to three pixels along their edge, their colour mended after
//! the purple pass ([`crate::take_out_purple`]), which it does not replace.
//!
//! Where a picture burns, the pixels along the edge mix the burnt highlight and the object beside
//! it, and their colour is the least reliable of the picture: one photosite of the 2 × 2 sits in the
//! highlight (clipped) while its neighbour of another colour already sits on the object, and
//! demosaicing turns that into a thin magenta, yellow or green line. The purple pass only judges blue
//! against the surroundings, and leaves such a line where the surroundings are themselves tinted
//! (the blue veil of a sky spreads farther than its reach).
//!
//! Here each pixel of the rim (city-block distance 1 to [`RIM`] from a burnt pixel) is taken as a
//! mix of the highlight and the object it borders, the two-colour model of edge pixels (I. Omer,
//! M. Werman, "Color lines: image specific color representation", CVPR 2004):
//! - the object's colour is read on its own pixels a little farther from the highlight (distance
//!   [`REF_FROM`] to [`REF_TO`]), as the colour of a clipped region's border is taken from its
//!   unclipped side (S. Z. Masood, J. Zhu, M. F. Tappen, "Automatic correction of saturated regions
//!   in photographs using cross-channel correlation", Pacific Graphics 2009; A. Rouf, C. Lau,
//!   W. Heidrich, "Gradient domain color restoration of clipped highlights", CVPR workshops 2012);
//! - the highlight's colour is the one it shows (a leaf can burn its green only), red and blue held
//!   at most to green: its green is clipped, so truly at least what it shows (a small glint, its
//!   green burnt while red and blue still rise, shows magenta, which is not its colour);
//! - the share of highlight comes from the pixel's green, kept as it is.
//!
//! Where red or blue stray from that mix they are pulled to it. A rim with no object pixel within
//! reach (a wire thinner than the rim) has nothing to be judged against: it is left alone.

use rayon::prelude::*;

use crate::purple::{boxed, distance, NEAR};

/// How far from a burnt pixel the rim goes (pixels, city-block).
pub const RIM: usize = 3;
/// The object's own pixels: this far from the highlight, within [`REF_R`] of the rim's pixel.
const REF_FROM: u16 = 4;
const REF_TO: u16 = 6;
const REF_R: usize = 5;
/// The picture is worked in tiles of this side, each read with a margin wide enough for the
/// windows above.
const TILE: usize = 256;
const MARGIN: usize = REF_TO as usize + REF_R + 2;

/// The rims of the burnt highlights of `rgb` (`w × h`, camera RGB, not balanced) mended: the
/// highlights are the pixels whose green reaches `green_white` (the sensor's white for green, in the
/// picture's units); `wb` is the white balance the colours are judged in. Returns how many pixels
/// were changed.
pub fn mend_rim(rgb: &mut [[f32; 3]], w: usize, h: usize, wb: [f32; 3], green_white: f32) -> usize {
    assert_eq!(rgb.len(), w * h, "picture size");
    let wb = wb.map(|v| if v.is_finite() && v > 0.0 { v } else { 1.0 });
    let limit = NEAR * green_white;
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
    // the tiles with a burnt pixel within the rim's reach
    let busy: Vec<usize> = (0..tw * th)
        .into_par_iter()
        .filter(|&t| {
            let (x0, y0) = ((t % tw) * TILE, (t / tw) * TILE);
            let (ax, ay) = (x0.saturating_sub(RIM), y0.saturating_sub(RIM));
            let (bx, by) = ((x0 + TILE + RIM).min(w), (y0 + TILE + RIM).min(h));
            (ay..by).any(|y| (ax..bx).any(|x| rgb[y * w + x][1] >= limit))
        })
        .collect();
    let picture: &[[f32; 3]] = rgb;
    let done: Vec<Vec<(usize, [f32; 3])>> = busy.par_iter().map(|&t| tile(picture, w, h, t % tw * TILE, t / tw * TILE, wb, limit)).collect();
    let mut changed = 0;
    for px in done {
        changed += px.len();
        for (i, v) in px {
            rgb[i] = v;
        }
    }
    changed
}

/// The changes in the tile at (`x0`, `y0`): (index in the picture, new colour).
fn tile(rgb: &[[f32; 3]], w: usize, h: usize, x0: usize, y0: usize, wb: [f32; 3], limit: f32) -> Vec<(usize, [f32; 3])> {
    let (ax, ay) = (x0.saturating_sub(MARGIN), y0.saturating_sub(MARGIN));
    let (bx, by) = ((x0 + TILE + MARGIN).min(w), (y0 + TILE + MARGIN).min(h));
    let (cw, ch) = (bx - ax, by - ay);
    let n = cw * ch;
    let at = |i: usize| rgb[(ay + i / cw) * w + ax + i % cw];
    let burnt: Vec<bool> = (0..n).map(|i| at(i)[1] >= limit).collect();
    let d = distance(&burnt, cw, ch, REF_TO);
    // balanced green, and red and blue as log ratios to it
    let mut g = vec![0f32; n];
    let mut lr = vec![0f32; n];
    let mut lb = vec![0f32; n];
    for i in 0..n {
        let p = at(i);
        g[i] = (p[1] * wb[1]).max(1e-6);
        lr[i] = ((p[0] * wb[0]).max(1e-6) / g[i]).ln();
        lb[i] = ((p[2] * wb[2]).max(1e-6) / g[i]).ln();
    }
    // the object's pixels, and the highlight's (balanced, as it shows)
    let obj: Vec<f32> = (0..n).map(|i| if (REF_FROM..=REF_TO).contains(&d[i]) { 1.0 } else { 0.0 }).collect();
    let hot: Vec<f32> = burnt.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let product = |m: &[f32], f: &dyn Fn(usize) -> f32| -> Vec<f32> { (0..n).map(|i| m[i] * f(i)).collect() };
    let mean = |a: &[f32]| boxed(a, cw, ch, REF_R);
    let s_obj = mean(&obj);
    let (o_r, o_b, o_g) = (mean(&product(&obj, &|i| lr[i])), mean(&product(&obj, &|i| lb[i])), mean(&product(&obj, &|i| g[i])));
    let s_hot = mean(&hot);
    let (h_r, h_g, h_b) = (mean(&product(&hot, &|i| at(i)[0] * wb[0])), mean(&product(&hot, &|i| g[i])), mean(&product(&hot, &|i| at(i)[2] * wb[2])));
    let side = (2 * REF_R + 1) as f32;
    let mut out = Vec::new();
    for y in y0..(y0 + TILE).min(h) {
        for x in x0..(x0 + TILE).min(w) {
            let i = (y - ay) * cw + (x - ax);
            let di = d[i] as usize;
            if di == 0 || di > RIM {
                continue;
            }
            // how many of the object's pixels are within reach: none, nothing to judge by
            let count = s_obj[i] * side * side;
            if count < 0.5 {
                continue;
            }
            let so = s_obj[i] + 1e-9;
            let (rr, rb, rg) = (o_r[i] / so, o_b[i] / so, o_g[i] / so);
            let sh = s_hot[i] + 1e-9;
            let hg = h_g[i] / sh;
            let (hr, hb) = ((h_r[i] / sh).min(hg), (h_b[i] / sh).min(hg));
            // the share of highlight, from green; the rest of green is the object's
            let a = ((g[i] - rg) / (hg - rg).max(1e-6)).clamp(0.0, 1.0);
            let rest = (g[i] - a * hg).max(0.0);
            let mr = a * hr + rest * rr.exp();
            let mb = a * hb + rest * rb.exp();
            let p = at(i);
            let dr = ((p[0] * wb[0]).max(1e-6) / mr.max(1e-6)).ln();
            let db = ((p[2] * wb[2]).max(1e-6) / mb.max(1e-6)).ln();
            let stray = ((dr.abs().max(db.abs()) - 0.04) / 0.08).clamp(0.0, 1.0);
            let falloff = if di <= 2 { 1.0 } else { 0.5 };
            let k = stray * falloff * (count / 6.0).clamp(0.0, 1.0);
            if k <= 0.0 {
                continue;
            }
            out.push((y * w + x, [p[0] * (-k * dr).exp(), p[1], p[2] * (-k * db).exp()]));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ground of colour `ground`, a bar far above white across rows 90 to 109, and the one row
    /// along its edge on each side `edge`.
    fn scene(ground: [f32; 3], edge: [f32; 3]) -> (Vec<[f32; 3]>, usize, usize) {
        let (w, h) = (120, 200);
        let rgb = (0..w * h)
            .map(|i| match i / w {
                90..=109 => [1.0, 1.0, 1.0],
                89 | 110 => edge,
                _ => ground,
            })
            .collect();
        (rgb, w, h)
    }

    /// A magenta line along a white highlight on grey goes back to the mix of white and grey.
    #[test]
    fn a_magenta_line_goes() {
        let (mut rgb, w, h) = scene([0.2; 3], [0.85, 0.6, 0.85]);
        assert!(mend_rim(&mut rgb, w, h, [1.0; 3], 1.0) > 0);
        let p = rgb[89 * w + 60];
        assert!((p[0] / p[1] - 1.0).abs() < 0.02 && (p[2] / p[1] - 1.0).abs() < 0.02, "{p:?}");
        assert_eq!(p[1], 0.6);
        // the ground beyond the rim is left as it was
        assert_eq!(rgb[80 * w + 60], [0.2; 3]);
    }

    /// A red object along the highlight, its edge the true mix of the two: nothing moves.
    #[test]
    fn a_true_edge_stays() {
        let (rgb, w, h) = scene([0.6, 0.2, 0.2], [0.8, 0.6, 0.6]);
        let mut out = rgb.clone();
        assert_eq!(mend_rim(&mut out, w, h, [1.0; 3], 1.0), 0);
        assert_eq!(out, rgb);
    }

    /// A wire thinner than the rim across a burnt sky: no object pixel to judge it by, left alone.
    /// And nothing burnt: nothing changes.
    #[test]
    fn a_wire_and_no_highlight_stay() {
        let (w, h) = (100, 100);
        let rgb: Vec<[f32; 3]> = (0..w * h).map(|i| if (49..51).contains(&(i / w)) { [0.5, 0.3, 0.5] } else { [1.0; 3] }).collect();
        let mut out = rgb.clone();
        assert_eq!(mend_rim(&mut out, w, h, [1.0; 3], 1.0), 0);
        let dull = vec![[0.5, 0.3, 0.5]; w * h];
        let mut out = dull.clone();
        assert_eq!(mend_rim(&mut out, w, h, [1.0; 3], 1.0), 0);
        assert_eq!(out, dull);
    }

    /// A small glint burning its green, its red and blue still above: taken as no redder nor bluer
    /// than its green, so a grey edge around it is not pulled to magenta.
    #[test]
    fn a_magenta_glint_does_not_spread() {
        let (w, h) = (60, 60);
        let rgb: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as i32 - 30, (i / w) as i32 - 30);
                match x.abs() + y.abs() {
                    0..=1 => [1.3, 1.0, 1.3],
                    2 => [0.6, 0.6, 0.6],
                    _ => [0.2; 3],
                }
            })
            .collect();
        let mut out = rgb.clone();
        mend_rim(&mut out, w, h, [1.0; 3], 1.0);
        let p = out[30 * w + 32];
        assert!(p[0] <= p[1] * 1.001 && p[2] <= p[1] * 1.001, "{p:?}");
    }
}
