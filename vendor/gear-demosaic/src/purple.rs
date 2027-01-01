//! The lens' axial chromatic aberration next to burnt highlights (purple fringing), taken out of a
//! demosaiced picture.
//!
//! Where red and blue come to focus behind green, a highlight far above the sensor's white spills
//! a violet or blue rim over its dark side, a few pixels wide: the blurred tails of red and blue
//! carry light the sharp green does not (S. B. Kang, "Automatic removal of chromatic aberration
//! from a single image", CVPR 2007, sec. 5; B.-K. Kim, R.-H. Park, "Detection and correction of
//! purple fringing using color desaturation in the xy chromaticity diagram and the gradient
//! information", Image and Vision Computing 28 (6), 2010). Those works desaturate the rim towards
//! grey, which also greys a true colour lying there. Here the rim's colour is pulled towards the
//! colour of its own surroundings (what the place would show without the spill), its luminance
//! (green) kept, and only:
//! - within [`REACH`] pixels of a source: a pixel whose green is burnt (a saturated flower can burn
//!   its red or its blue while its green is far from white: a colour, not a source);
//! - on the spill's colours: blue above what the surroundings show, red not falling under them by
//!   as much (violet or blue; a yellow, a red, a cyan rim is not this);
//! - against surroundings taken beyond the spill's reach where they must be: a violet flower or a
//!   blue sky around a glint is its own surroundings, left alone.

use rayon::prelude::*;

/// How far from a source the spill is looked for (pixels).
pub const REACH: usize = 8;
/// The half side of the window the surroundings' colour is taken over, and of the wider one used
/// where the first holds no clean pixel (a gap between two close highlights, spilled over from
/// side to side).
const AROUND: usize = 12;
const WIDE: usize = 40;
/// Of green's ceiling: burnt.
pub(crate) const NEAR: f32 = 0.985;
/// The picture is worked in tiles of this side, each read with a margin wide enough for the
/// windows above.
const TILE: usize = 256;
const MARGIN: usize = WIDE + REACH + 2;

/// The purple fringes taken out of `rgb` (`w × h`, camera RGB, not balanced), next to the pixels
/// whose green reaches `green_white` (the sensor's white for green, in the picture's units). `wb`:
/// the white balance the colours are judged in. Returns how many pixels were changed.
pub fn take_out_purple(rgb: &mut [[f32; 3]], w: usize, h: usize, wb: [f32; 3], green_white: f32) -> usize {
    assert_eq!(rgb.len(), w * h, "picture size");
    let wb = wb.map(|v| if v.is_finite() && v > 0.0 { v } else { 1.0 });
    let limit = NEAR * green_white;
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
    // the tiles with a source within their margin
    let busy: Vec<usize> = (0..tw * th)
        .into_par_iter()
        .filter(|&t| {
            let (x0, y0) = ((t % tw) * TILE, (t / tw) * TILE);
            let (ax, ay) = (x0.saturating_sub(REACH), y0.saturating_sub(REACH));
            let (bx, by) = ((x0 + TILE + REACH).min(w), (y0 + TILE + REACH).min(h));
            (ay..by).any(|y| (ax..bx).any(|x| rgb[y * w + x][1] >= limit))
        })
        .collect();
    let picture: &[[f32; 3]] = rgb;
    let done: Vec<Changes> = busy.par_iter().map(|&t| tile(picture, w, h, t % tw * TILE, t / tw * TILE, wb, limit)).collect();
    let mut changed = 0;
    for px in done {
        changed += px.len();
        for (i, v) in px {
            rgb[i] = v;
        }
    }
    changed
}

/// A tile's changes: (index in the picture, new colour).
type Changes = Vec<(usize, [f32; 3])>;

/// The changes in the tile at (`x0`, `y0`).
fn tile(rgb: &[[f32; 3]], w: usize, h: usize, x0: usize, y0: usize, wb: [f32; 3], limit: f32) -> Changes {
    // the window: the tile and its margin
    let (ax, ay) = (x0.saturating_sub(MARGIN), y0.saturating_sub(MARGIN));
    let (bx, by) = ((x0 + TILE + MARGIN).min(w), (y0 + TILE + MARGIN).min(h));
    let (cw, ch) = (bx - ax, by - ay);
    let n = cw * ch;
    let at = |i: usize| rgb[(ay + i / cw) * w + ax + i % cw];
    let burnt: Vec<bool> = (0..n).map(|i| at(i)[1] >= limit).collect();
    let d = distance(&burnt, cw, ch, REACH as u16);
    // colours as log ratios to green, balanced
    let mut lr = vec![0f32; n];
    let mut lb = vec![0f32; n];
    for i in 0..n {
        let p = at(i);
        let g = (p[1] * wb[1]).max(1e-6);
        lr[i] = ((p[0] * wb[0]).max(1e-6) / g).ln();
        lb[i] = ((p[2] * wb[2]).max(1e-6) / g).ln();
    }
    // the surroundings: the burnt pixels left out, the spill-coloured ones within the reach weighed
    // down (beyond the reach there is no spill: a violet there is the place's own colour)
    let wgt: Vec<f32> = (0..n)
        .map(|i| {
            if burnt[i] {
                return 0.0;
            }
            if d[i] as usize > REACH {
                return 1.0;
            }
            let spill = lb[i].max(0.0) * ((lr[i] + 0.15) / 0.15).clamp(0.0, 1.0);
            (-spill / 0.04).exp()
        })
        .collect();
    let wr: Vec<f32> = (0..n).map(|i| wgt[i] * lr[i]).collect();
    let wbl: Vec<f32> = (0..n).map(|i| wgt[i] * lb[i]).collect();
    let (s1, r1, b1) = (boxed(&wgt, cw, ch, AROUND), boxed(&wr, cw, ch, AROUND), boxed(&wbl, cw, ch, AROUND));
    let (s2, r2, b2) = (boxed(&wgt, cw, ch, WIDE), boxed(&wr, cw, ch, WIDE), boxed(&wbl, cw, ch, WIDE));
    // how much of the correction each pixel takes
    let mut k = vec![0f32; n];
    let mut refs = vec![(0f32, 0f32); n];
    for i in 0..n {
        let di = d[i] as usize;
        if di == 0 || di > REACH {
            continue;
        }
        let t = (s1[i] / 0.05).clamp(0.0, 1.0);
        let rr = t * r1[i] / (s1[i] + 1e-6) + (1.0 - t) * r2[i] / (s2[i] + 1e-6);
        let rb = t * b1[i] / (s1[i] + 1e-6) + (1.0 - t) * b2[i] / (s2[i] + 1e-6);
        let sw = s1[i].max(s2[i]);
        let (ex_b, ex_r) = (lb[i] - rb, lr[i] - rr);
        let strength = ((ex_b - 0.03) / 0.12).clamp(0.0, 1.0) * ((ex_b + 2.0 * ex_r.min(0.0)) / 0.05).clamp(0.0, 1.0) * if lb[i] > -0.05 { 1.0 } else { 0.0 };
        let falloff = ((REACH + 1 - di) as f32 / 3.0).clamp(0.0, 1.0);
        k[i] = strength * falloff * (sw / 0.05).clamp(0.0, 1.0);
        refs[i] = (rr, rb);
    }
    // softened over 3 × 3, so that the correction has no hard edge of its own
    let soft = boxed(&k, cw, ch, 1);
    let mut out = Vec::new();
    for y in y0..(y0 + TILE).min(h) {
        for x in x0..(x0 + TILE).min(w) {
            let i = (y - ay) * cw + (x - ax);
            let kk = k[i].min(soft[i] * 1.5);
            if kk <= 0.0 {
                continue;
            }
            let p = at(i);
            let g = (p[1] * wb[1]).max(1e-6);
            let (rr, rb) = refs[i];
            let nr = lr[i] + kk * (rr - lr[i]);
            let nb = lb[i] + kk * (rb - lb[i]);
            out.push((y * w + x, [nr.exp() * g / wb[0], p[1], nb.exp() * g / wb[2]]));
        }
    }
    out
}

/// The city-block distance of each pixel to the nearest `true` one, up to `most` (`most + 1`
/// beyond), by the two passes of A. Rosenfeld, J. L. Pfaltz, "Sequential operations in digital
/// picture processing", J. ACM 13 (4), 1966.
pub(crate) fn distance(src: &[bool], w: usize, h: usize, most: u16) -> Vec<u16> {
    let far = most + 1;
    let mut d: Vec<u16> = src.iter().map(|&b| if b { 0 } else { far }).collect();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut v = d[i];
            if x > 0 {
                v = v.min(d[i - 1] + 1);
            }
            if y > 0 {
                v = v.min(d[i - w] + 1);
            }
            d[i] = v.min(far);
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            let mut v = d[i];
            if x + 1 < w {
                v = v.min(d[i + 1] + 1);
            }
            if y + 1 < h {
                v = v.min(d[i + w] + 1);
            }
            d[i] = v.min(far);
        }
    }
    d
}

/// The mean of `a` (`w × h`) over the (2r + 1)² square around each pixel, the edges held.
pub(crate) fn boxed(a: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let n = (2 * r + 1) as f64;
    // along the rows, then along the columns, each a running sum over the edge-held row
    let mut rows = vec![0f32; w * h];
    let held = |v: &dyn Fn(isize) -> f32, len: usize, out: &mut dyn FnMut(usize, f32)| {
        let r = r as isize;
        let mut s: f64 = (-r..=r).map(|j| v(j.clamp(0, len as isize - 1)) as f64).sum();
        for i in 0..len as isize {
            out(i as usize, (s / n) as f32);
            s += v((i + r + 1).clamp(0, len as isize - 1)) as f64 - v((i - r).clamp(0, len as isize - 1)) as f64;
        }
    };
    for y in 0..h {
        let row = &a[y * w..(y + 1) * w];
        held(&|j| row[j as usize], w, &mut |x, v| rows[y * w + x] = v);
    }
    let mut out = vec![0f32; w * h];
    for x in 0..w {
        held(&|j| rows[j as usize * w + x], h, &mut |y, v| out[y * w + x] = v);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dark ground (grey), a bar far above white, and the lens' blue (and some red) spilled over
    /// the ground next to it: the rim's colour goes back to the ground's.
    fn scene(spill: f32) -> (Vec<[f32; 3]>, usize, usize) {
        let (w, h) = (300, 200);
        let rgb = (0..w * h)
            .map(|i| {
                let y = (i / w) as f32;
                if (90.0..110.0).contains(&y) {
                    return [1.0, 1.0, 1.0];
                }
                let dist = if y < 90.0 { 90.0 - y } else { y - 109.0 };
                let tail = spill * (-dist / 2.5).exp();
                [0.2 + 0.4 * tail, 0.2, 0.2 + tail]
            })
            .collect();
        (rgb, w, h)
    }

    fn blueness(p: [f32; 3]) -> f32 {
        (p[2] / p[1]).ln()
    }

    #[test]
    fn a_violet_rim_goes() {
        let (mut rgb, w, h) = scene(0.3);
        let before = blueness(rgb[87 * w + 150]);
        let n = take_out_purple(&mut rgb, w, h, [1.0; 3], 1.0);
        assert!(n > 0);
        let after = blueness(rgb[87 * w + 150]);
        assert!(before > 0.3 && after.abs() < 0.05, "{before} -> {after}");
        // the ground far away is left as it was
        assert_eq!(rgb[20 * w + 150], [0.2, 0.2, 0.2]);
    }

    /// A magenta flower burning its red and blue around a glint, its green far from white: no
    /// source, nothing changes. And a picture with nothing burnt: nothing changes.
    #[test]
    fn a_true_colour_stays() {
        let (w, h) = (200, 200);
        let flower: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 - 100.0, (i / w) as f32 - 100.0);
                if x.hypot(y) < 10.0 {
                    [1.0, 0.6, 1.0]
                } else if x.hypot(y) < 60.0 {
                    [0.8, 0.3, 0.7]
                } else {
                    [0.3, 0.35, 0.3]
                }
            })
            .collect();
        let mut out = flower.clone();
        assert_eq!(take_out_purple(&mut out, w, h, [1.0; 3], 1.0), 0);
        assert_eq!(out, flower);
        // a burnt glint in a violet flower: the flower is its own surroundings
        let glint: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 - 100.0, (i / w) as f32 - 100.0);
                if x.hypot(y) < 6.0 {
                    [1.0, 1.0, 1.0]
                } else if x.hypot(y) < 70.0 {
                    [0.7, 0.3, 0.8]
                } else {
                    [0.3, 0.35, 0.3]
                }
            })
            .collect();
        let mut out = glint.clone();
        take_out_purple(&mut out, w, h, [1.0; 3], 1.0);
        let worst = out.iter().zip(&glint).map(|(a, b)| (blueness(*a) - blueness(*b)).abs()).fold(0f32, f32::max);
        assert!(worst < 0.02, "{worst}");
    }

    #[test]
    fn the_distance_is_city_block() {
        let src: Vec<bool> = (0..25).map(|i| i == 12).collect();
        let d = distance(&src, 5, 5, 8);
        assert_eq!(d[12], 0);
        assert_eq!(d[0], 4);
        assert_eq!(d[7], 1);
    }

    #[test]
    fn the_box_holds_its_edges() {
        let a: Vec<f32> = (0..20).map(|i| (i % 5) as f32).collect();
        let b = boxed(&a, 5, 4, 1);
        assert!((b[0] - (0.0 + 0.0 + 1.0) / 3.0).abs() < 1e-6);
        assert!((b[2] - 2.0).abs() < 1e-6);
    }
}
