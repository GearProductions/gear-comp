//! Burnt highlights rebuilt on the mosaic, before the demosaicing.
//!
//! A sensor cuts each colour at its own white. Once the mosaic is white balanced those whites are
//! no longer one value: green, the least amplified, is cut first, red and blue go on above it. A
//! bright cloud then reads green at its ceiling under a red and a blue that kept rising: it is
//! known to be brighter than its green says, and by how much. Cutting the three colours at the
//! lowest ceiling throws that away (the cloud becomes a flat white, and stays flat when the
//! exposure is lowered); leaving the mosaic as it is turns the cloud magenta.
//!
//! What is done here: a burnt photosite is raised to the mean of the two other colours around it
//! (a highlight is taken as lying between its other two colours where nothing says otherwise:
//! clouds, snow, a lamp, a reflection). When one of those two is burnt as well, it counts for the
//! higher of what it reads (the least it can be) and what the colour still read says: a neutral
//! highlight comes back neutral, a blue sky whose blue burns before its red keeps a green between
//! the two instead of dropping to the red, and nothing steps as the colours burn in turn. Where
//! every colour around is burnt nothing is known any more: the photosite goes to the highest
//! ceiling, a plain, neutral white (the same on the three colours: one that reads over it, on a
//! sensor that goes past the ceiling found for it, is brought down to it). A burnt photosite
//! brighter than its neighbours' reading (a saturated colour: a red light) stays as it is:
//! nothing else is lowered.
//!
//! The neighbours that count are those of the highlight itself: a photosite under half the
//! brightest of its colour around belongs to something else (a branch in front of a burnt sky),
//! and is left out. The sky then stays a plain white right up to the branch; counted in, the dark
//! branch would keep the burnt photosites beside it at their own ceilings, far apart once
//! balanced, and the branch would come out fringed with blue.
//!
//! The passage to the plain white has no step. The last colour still read is rarely the one with
//! the highest ceiling: a blue sky ends on its red, well under the white, and the picture would
//! step from that last reading to the white the moment the red burns. Decided photosite by
//! photosite, by the noise of the red, that step is a speckled border around the white. So over
//! the last few hundredths under its ceiling the least burnt of the three colours brings the
//! three to the white together, photosites still read included; and how near its ceiling a colour
//! is there is read over the photosites around (the noise taken out), not on each alone. The
//! border of the white stays where it is, clean.
//!
//! And the tint goes out before the white, as on film. A burnt highlight rebuilt up to its last
//! reading keeps its full tint right up to the white: a blue sky stays blue, then stops dead on a
//! neutral white, and the border reads as a drawn line however clean it is. A film has no such
//! line: each of its layers answers the light by an S curve whose shoulder flattens long before
//! the layer is spent (Hurter and Driffield's characteristic curve, 1890; one sigmoid per layer
//! in Jang, Karaimer and Brown, "Emulating Emulsion", SIGGRAPH Posters 2025), so the tint of a
//! highlight fades over more than a stop before the white. Here the same is done on the mosaic:
//! from two fifths of its ceiling the least burnt colour brings the three, slowly at first (a
//! cube), towards the brightest of them as it reads around. Each colour is raised by one gain over the
//! photosites around: its relief stays (a wire, a thin cloud under the white), its level goes to
//! the brightest colour's. Nothing is lowered, and the brightest colour, like a neutral
//! highlight, is left exactly as it reads. (A clipped colour estimated from the ones still read,
//! and no visible border where regions clipped differently meet: Zhang and Brainard, "Estimation
//! of saturated pixel values in digital color imaging", JOSA A 2004; Xu, Doutre and Nasiopoulos,
//! "Saturated-pixel enhancement for color images", ISCAS 2010.)
//!
//! Any pattern: the 2 × 2 one and the 6 × 6 one alike. Nothing here counts on where a colour
//! sits, only on which photosites around are of which colour; on the 6 × 6 pattern every 3 × 3
//! square holds the three colours, so a burnt green always has a red and a blue right beside it.

use crate::Pattern;
use rayon::prelude::*;

/// A photosite this close under its colour's ceiling counts as burnt already.
const NEAR: f32 = 0.985;
/// A neighbour under this share of the brightest of its colour is not of the same highlight.
const SAME: f32 = 0.5;
/// The three colours come to the plain white together as the least burnt of them goes from this
/// share of its ceiling to [`NEAR`]. Narrow: the border of the white stays where it is.
const EDGE: f32 = 0.96;
/// Under it the tint goes out gradually: from this share of its ceiling to [`NEAR`], the least
/// burnt colour brings the three towards the brightest of them (see [`fade`]). Wide: more than a
/// stop, a film's shoulder.
const FADE: f32 = 0.4;
/// How near its ceiling a colour is around a photosite: read over the photosites within this many
/// of it (7 x 7: the noise of one photosite must not decide).
const REACH: usize = 3;
/// A photosite this far under what the colours read around it (as shares of their ceilings) is a
/// detail of its own, not noise: it comes to the white by its own reading.
const DETAIL: f32 = 0.03;
/// And only where a colour is burnt, or about to be (from this share of its ceiling): where
/// nothing burns the sensor's readings are left as they are.
const BURNING: f32 = 0.95;

/// How far the tint has gone out, for a colour at the share `x` of its ceiling: 0 under [`FADE`],
/// 1 at [`NEAR`], a cube between (slow at first, as a shoulder sets in).
fn fade(x: f32) -> f32 {
    let t = ((x - FADE) / (NEAR - FADE)).clamp(0.0, 1.0);
    t * t * t
}

/// 0 under `from`, 1 over `to`, smooth between (no kink at either end).
fn smooth(x: f32, from: f32, to: f32) -> f32 {
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Rebuilds the burnt photosites of a white-balanced mosaic, lets the tint of a highlight go out
/// as its last colour comes up to its ceiling, and brings to the plain white the photosites
/// around which that colour is burning. `ceiling[c]`: the value a burnt photosite
/// of colour `c` (0 red, 1 green, 2 blue) reads, once balanced (see [`ceilings`]). Returns how
/// many photosites were changed.
pub fn rebuild_highlights<P: Pattern>(cfa: &mut [f32], w: usize, h: usize, bayer: P, ceiling: [f32; 3]) -> usize {
    assert_eq!(cfa.len(), w * h, "mosaic size");
    let burnt = ceiling.map(|c| c * NEAR);
    // a place where every colour is burnt: the plain white, the same on the three colours
    let white = ceiling.iter().copied().fold(0f32, f32::max);
    let src: &[f32] = cfa;
    // what changes, row by row (few photosites: the burnt ones and those close under them)
    let raised: Vec<(usize, f32)> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let mut out = Vec::new();
            let row = &src[y * w..(y + 1) * w];
            for (x, &v) in row.iter().enumerate() {
                let k = bayer.color(x, y);
                // far under its ceiling: nothing to rebuild, and no white to come to
                if v < ceiling[k] * (FADE - DETAIL) {
                    continue;
                }
                // nor where nothing burns, here or right around: left as it reads
                if v < ceiling[k] * BURNING {
                    let mut burns = false;
                    'around: for ny in y.saturating_sub(1)..(y + 2).min(h) {
                        for nx in x.saturating_sub(1)..(x + 2).min(w) {
                            if src[ny * w + nx] >= ceiling[bayer.color(nx, ny)] * BURNING {
                                burns = true;
                                break 'around;
                            }
                        }
                    }
                    if !burns {
                        continue;
                    }
                }
                let own_burnt = v >= burnt[k];
                // the photosites of the other two colours within `reach` (1 or 2: at most the
                // 25 of the square; a 6 × 6 pattern has up to 15 greens in it)
                let around = |reach: usize| {
                    let (mut near, mut count) = ([[0f32; 25]; 3], [0usize; 3]);
                    for ny in y.saturating_sub(reach)..(y + reach + 1).min(h) {
                        for nx in x.saturating_sub(reach)..(x + reach + 1).min(w) {
                            let c = bayer.color(nx, ny);
                            if c != k {
                                near[c][count[c]] = src[ny * w + nx];
                                count[c] += 1;
                            }
                        }
                    }
                    (near, count)
                };
                let brightest = |all: &[f32]| all.iter().copied().fold(f32::MIN, f32::max);
                let (mut near, mut count) = around(1);
                // what each reads over the highlight (its photosites of the same surface as its
                // brightest), and whether it is burnt there
                let (mut mean, mut is_burnt) = ([0f32; 3], [false; 3]);
                let (mut n_known, mut n_seen) = (0u32, 0u32);
                let mut wider = None;
                for c in 0..3 {
                    if count[c] == 0 {
                        // none of this colour right around (at the edge of a 6 × 6 mosaic): one
                        // photosite further, for a burnt one
                        if c == k || !own_burnt {
                            continue;
                        }
                        let (near2, count2) = *wider.get_or_insert_with(|| around(2));
                        if count2[c] == 0 {
                            continue;
                        }
                        (near[c], count[c]) = (near2[c], count2[c]);
                    }
                    let mut top = brightest(&near[c][..count[c]]);
                    // nothing of the highlight in this colour right around (all its photosites on
                    // a branch, at a tip or where two cross): looked for one photosite further. A
                    // highlight of a saturated colour has it low there as well: kept as it reads
                    let of_the_highlight = SAME * v.min(ceiling[c]);
                    if own_burnt && top < of_the_highlight {
                        let (near2, count2) = *wider.get_or_insert_with(|| around(2));
                        let top2 = brightest(&near2[c][..count2[c]]);
                        if top2 >= of_the_highlight {
                            (near[c], count[c], top) = (near2[c], count2[c], top2);
                        }
                    }
                    let (mut sum, mut n) = (0f32, 0u32);
                    for &m in near[c][..count[c]].iter().filter(|&&m| m >= top * SAME) {
                        sum += m;
                        n += 1;
                    }
                    mean[c] = sum / n as f32;
                    is_burnt[c] = top >= burnt[c];
                    n_seen += 1;
                    if !is_burnt[c] {
                        n_known += 1;
                    }
                }
                if n_seen == 0 {
                    continue;
                }
                // how near its ceiling each colour is right here (1: burnt): the least burnt says
                // how far the white is, the most burnt whether anything burns at all
                let own = if own_burnt { 1.0 } else { v / ceiling[k] };
                let (mut least, mut most) = (own, own);
                for c in 0..3 {
                    if count[c] > 0 {
                        let q = if is_burnt[c] { 1.0 } else { (mean[c] / ceiling[c]).min(1.0) };
                        (least, most) = (least.min(q), most.max(q));
                    }
                }
                let burning = smooth(most, BURNING, NEAR);
                // the same with the noise taken out: each colour over its photosites within
                // `REACH` that are coming to their ceiling (the others are something else: a
                // branch and its edge, a darker detail), a burnt one counting for 1. `last`: the
                // least burnt of the three there, the last one still read. `calm`: nothing else
                // within `REACH`, the highlight is flat there. And `wide`: what each colour reads
                // there over all its photosites of the highlight's last stop (0: none)
                let (mut level, mut last, mut calm) = ([1f32; 3], k, true);
                let mut wide = [0f32; 3];
                if burning > 0.0 {
                    let (mut sum, mut n) = ([0f32; 3], [0u32; 3]);
                    let (mut wide_sum, mut wide_n) = ([0f32; 3], [0u32; 3]);
                    for ny in y.saturating_sub(REACH)..(y + REACH + 1).min(h) {
                        for nx in x.saturating_sub(REACH)..(x + REACH + 1).min(w) {
                            let c = bayer.color(nx, ny);
                            let a = src[ny * w + nx];
                            let q = if a >= burnt[c] { 1.0 } else { a / ceiling[c] };
                            if a >= ceiling[c] * (EDGE - DETAIL) {
                                sum[c] += q;
                                n[c] += 1;
                            } else {
                                calm = false;
                            }
                            if a >= ceiling[c] * (FADE - DETAIL) {
                                wide_sum[c] += q;
                                wide_n[c] += 1;
                            }
                        }
                    }
                    for c in 0..3 {
                        if n[c] > 0 {
                            level[c] = sum[c] / n[c] as f32;
                        }
                        if level[c] < level[last] {
                            last = c;
                        }
                        if wide_n[c] > 0 {
                            wide[c] = wide_sum[c] / wide_n[c] as f32 * ceiling[c];
                        }
                    }
                }
                // (a photosite well under the level around is a detail: by its own reading)
                let to_white = smooth(level[last].min(least + DETAIL), EDGE, NEAR) * burning;
                // the tint goes out first. `top`: the brightest of the three colours as they read
                // around; the least burnt says how far the others have come to it. Each colour
                // is raised by one gain, the same for all its photosites around (its relief
                // stays, its level goes to the brightest one): never lowered, and the brightest
                // colour, like a neutral highlight, is left as it reads
                let mut gain = [1f32; 3];
                if burning > 0.0 {
                    let (mut lowest, mut top) = (1f32, 0f32);
                    for c in 0..3 {
                        if wide[c] > 0.0 {
                            (lowest, top) = (lowest.min(wide[c] / ceiling[c]), top.max(wide[c]));
                        }
                    }
                    let faded = fade(lowest.min(least + DETAIL)) * burning;
                    for c in 0..3 {
                        if wide[c] > 0.0 {
                            gain[c] = 1.0 + faded * (top / wide[c] - 1.0);
                        }
                    }
                }
                // (nor over the white: the relief of a colour ends there)
                let v_up = (v * gain[k]).min(white.max(v));
                // what the photosite is taken for
                let rebuilt = if !own_burnt {
                    v_up
                } else if n_known == 0 && (to_white >= 1.0 || !calm) {
                    // every colour is burnt right here: the plain white (beside an edge as well:
                    // the core of a small reflection, the sky against a branch)
                    white
                } else if n_known == 0 && last == k {
                    // every colour reads burnt right here, in a flat highlight whose level says
                    // one is not: burnt by its noise only. Its own: as it reads
                    v_up
                } else {
                    // (or one of the other two: that one is still read, at its level around)
                    let known = if n_known == 0 {
                        level[last] * ceiling[last] * gain[last]
                    } else {
                        (0..3).filter(|&c| count[c] > 0 && !is_burnt[c]).map(|c| mean[c] * gain[c]).sum::<f32>() / n_known as f32
                    };
                    // a burnt colour: at least what it reads, at least what the colours still
                    // read say
                    let mut reading = 0f32;
                    for c in 0..3 {
                        if count[c] > 0 {
                            reading += if n_known == 0 && c == last {
                                known
                            } else if is_burnt[c] {
                                (mean[c] * gain[c]).max(known)
                            } else {
                                mean[c] * gain[c]
                            };
                        }
                    }
                    // never lowered: a burnt photosite is at least what it reads
                    (reading / n_seen as f32).min(white).max(v_up)
                };
                // (the white is the white: a photosite that reads over it, on a sensor that goes
                // past the ceiling found for it, comes down to it with the others)
                let value = rebuilt + to_white * (white - rebuilt);
                if value != v {
                    out.push((y * w + x, value));
                }
            }
            out
        })
        .collect();
    for &(i, v) in &raised {
        cfa[i] = v;
    }
    raised.len()
}

/// The ceiling of each colour of a mosaic (not balanced; the sensor's declared white is 1): the
/// value its burnt photosites read. A sensor's real ceiling is not always the white its file
/// declares: it is looked for between 0.8 and 1.6 as the highest value where photosites pile up
/// (at least one in ten thousand of the colour within a quarter of a percent, and as many as half
/// of all those in the 3 % under it: a ceiling gathers everything brighter, a bright surface
/// spreads). Without such a pile the declared white is the ceiling.
pub fn ceilings<P: crate::Pattern>(cfa: &[f32], w: usize, h: usize, bayer: P) -> [f32; 3] {
    assert_eq!(cfa.len(), w * h, "mosaic size");
    const LOW: f32 = 0.8;
    const STEP: f32 = 0.0025;
    const BINS: usize = 320;
    let hist = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut n = vec![[0u32; BINS]; 3];
            for (x, &v) in cfa[y * w..(y + 1) * w].iter().enumerate() {
                if v >= LOW {
                    n[bayer.color(x, y)][(((v - LOW) / STEP) as usize).min(BINS - 1)] += 1;
                }
            }
            n
        })
        .reduce(
            || vec![[0u32; BINS]; 3],
            |mut a, b| {
                for c in 0..3 {
                    for (x, y) in a[c].iter_mut().zip(&b[c]) {
                        *x += y;
                    }
                }
                a
            },
        );
    let (share, of) = bayer.share();
    let per_colour = share.map(|n| w * h * n / of);
    let mut out = [1f32; 3];
    for c in 0..3 {
        let enough = (per_colour[c] / 10_000).max(8) as u32;
        for b in (0..BINS).rev() {
            let under: u32 = hist[c][b.saturating_sub(12)..b].iter().sum();
            // the highest value that is not a few stray photosites: a pile there, or no ceiling
            if hist[c][b] >= enough {
                if 2 * hist[c][b] >= under {
                    out[c] = LOW + b as f32 * STEP;
                }
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtrans::tests::XT3;
    use crate::Bayer;

    fn mosaic<P: Pattern>(w: usize, h: usize, bayer: P, f: impl Fn(usize, usize) -> [f32; 3]) -> Vec<f32> {
        (0..w * h).map(|i| f(i % w, i / w)[bayer.color(i % w, i / w)]).collect()
    }

    /// A neutral ramp brighter and brighter, green cut at 1, blue at 1.5, red at 2 (as a balanced
    /// mosaic is): rebuilt, it is the ramp again up to the last hundredths under red's ceiling, the
    /// highest; there it comes to the plain white, still neutral, and stays there.
    #[test]
    fn a_neutral_ramp_comes_back() {
        let (w, h) = (240usize, 16usize);
        let burnt = [2.0f32, 1.0, 1.5];
        let step = 2.3 / (w / 8) as f32;
        for bayer in [Bayer::RGGB, Bayer::BGGR, Bayer::GRBG, Bayer::GBRG] {
            // constant along the columns: the value of column x
            let value = |x: usize| 0.2 + step * (x / 8) as f32;
            let mut cfa = mosaic(w, h, bayer, |x, _| [value(x).min(burnt[0]), value(x).min(burnt[1]), value(x).min(burnt[2])]);
            let n = rebuild_highlights(&mut cfa, w, h, bayer, burnt);
            assert!(n > 0);
            let mut before = value(0);
            for x in 0..w {
                // away from the steps of the ramp, where the photosites around are the next value
                if !(REACH..8 - REACH).contains(&(x % 8)) {
                    continue;
                }
                // neutral: one value down the column, whatever the colour of the photosite
                let got = cfa[2 * w + x];
                for y in 2..h - 2 {
                    assert!((cfa[y * w + x] - got).abs() < 1e-4, "{bayer:?} ({x}, {y}): {} beside {got}", cfa[y * w + x]);
                }
                let v = value(x);
                if v < 2.0 * EDGE {
                    assert!((got - v).abs() < 1e-5, "{bayer:?} column {x}: {got} for {v}");
                } else if v >= 2.0 * NEAR {
                    assert!((got - 2.0).abs() < 1e-5, "{bayer:?} column {x}: {got} for the white");
                } else {
                    assert!(got >= v - 1e-5 && got <= 2.0 + 1e-5, "{bayer:?} column {x}: {got} for {v}, on its way to the white");
                }
                // never back down
                assert!(got >= before - 1e-5, "{bayer:?} column {x}: {got} after {before}");
                before = got;
            }
        }
    }

    /// The same ramp on the 6 × 6 pattern: the same neutral ramp back, the same plain white.
    #[test]
    fn a_neutral_ramp_comes_back_on_the_6x6_pattern() {
        let (w, h) = (240usize, 24usize);
        let burnt = [2.0f32, 1.0, 1.5];
        let step = 2.3 / (w / 8) as f32;
        let value = |x: usize| 0.2 + step * (x / 8) as f32;
        let mut cfa = mosaic(w, h, XT3, |x, _| [value(x).min(burnt[0]), value(x).min(burnt[1]), value(x).min(burnt[2])]);
        assert!(rebuild_highlights(&mut cfa, w, h, XT3, burnt) > 0);
        let mut before = value(0);
        for x in (0..w).filter(|x| (REACH..8 - REACH).contains(&(x % 8))) {
            let got = cfa[3 * w + x];
            for y in 3..h - 3 {
                assert!((cfa[y * w + x] - got).abs() < 1e-4, "({x}, {y}): {} beside {got}", cfa[y * w + x]);
            }
            let v = value(x);
            if v < 2.0 * EDGE {
                assert!((got - v).abs() < 1e-5, "column {x}: {got} for {v}");
            } else if v >= 2.0 * NEAR {
                assert!((got - 2.0).abs() < 1e-5, "column {x}: {got} for the white");
            }
            assert!(got >= before - 1e-5, "column {x}: {got} after {before}");
            before = got;
        }
        // green burnt under a red and a blue that differ: their mean, on every green
        let (w, h) = (36usize, 36usize);
        let mut cfa = mosaic(w, h, XT3, |_, _| [0.7, 1.0, 1.4]);
        rebuild_highlights(&mut cfa, w, h, XT3, [2.0, 1.0, 1.5]);
        for y in 0..h {
            for x in 0..w {
                let want = [0.7, 1.05, 1.4][XT3.color(x, y)];
                assert!((cfa[y * w + x] - want).abs() < 1e-5, "({x}, {y}): {}", cfa[y * w + x]);
            }
        }
    }

    /// A saturated colour that burns (a red light: red at its ceiling, green and blue low) is
    /// left alone, and so is everything under the ceilings.
    #[test]
    fn a_burnt_colour_and_the_rest_stay() {
        let (w, h) = (32usize, 32usize);
        let burnt = [2.0f32, 1.0, 1.5];
        let cfa0 = mosaic(w, h, Bayer::RGGB, |x, _| if x < 16 { [2.0, 0.3, 0.1] } else { [0.4, 0.5, 0.6] });
        let mut cfa = cfa0.clone();
        assert_eq!(rebuild_highlights(&mut cfa, w, h, Bayer::RGGB, burnt), 0);
        assert_eq!(cfa, cfa0);
    }

    /// Green burnt under a blue and a red that differ: raised to their mean, never lowered.
    #[test]
    fn burnt_green_takes_the_mean_of_the_others() {
        let (w, h) = (32usize, 32usize);
        // (red under two fifths of its ceiling: the tint is whole)
        let mut cfa = mosaic(w, h, Bayer::RGGB, |_, _| [0.7, 1.0, 1.4]);
        rebuild_highlights(&mut cfa, w, h, Bayer::RGGB, [2.0, 1.0, 1.5]);
        for y in 0..h {
            for x in 0..w {
                let want = [0.7, 1.05, 1.4][Bayer::RGGB.color(x, y)];
                assert!((cfa[y * w + x] - want).abs() < 1e-5);
            }
        }
        // green burnt over darker neighbours: as it was
        let mut cfa = mosaic(w, h, Bayer::RGGB, |_, _| [0.6, 1.0, 0.7]);
        assert_eq!(rebuild_highlights(&mut cfa, w, h, Bayer::RGGB, [2.0, 1.0, 1.5]), 0);
    }

    /// A bright blue sky, blue burning before red, and red's ceiling well under blue's (as on a
    /// real sensor): green stays between red and blue, with no step where blue reaches its
    /// ceiling. Under two fifths of red's ceiling the sky is left as it was rebuilt; from there its
    /// tint goes out as red comes up, slowly at first, and the three colours come to the plain
    /// white together, with no step where red burns.
    #[test]
    fn a_coloured_highlight_comes_to_white_without_a_step() {
        let (w, h) = (32usize, 32usize);
        let ceiling = [1.6f32, 1.0, 1.8];
        // (red, green, blue) once rebuilt
        let rebuilt = |r: f32, b: f32| {
            let mut cfa = mosaic(w, h, Bayer::RGGB, |_, _| [r.min(1.6), 1.0, b.min(1.8)]);
            rebuild_highlights(&mut cfa, w, h, Bayer::RGGB, ceiling);
            [cfa[16 * w + 16], cfa[16 * w + 17], cfa[17 * w + 17]]
        };
        let close = |got: [f32; 3], want: [f32; 3]| assert!((0..3).all(|c| (got[c] - want[c]).abs() < 1e-4), "{got:?} for {want:?}");
        // blue just under its ceiling, then on it: the same green within the step of blue, and
        // blue is not lowered to the red
        close(rebuilt(0.56, 1.76), [0.56, 1.16, 1.76]);
        close(rebuilt(0.56, 1.9), [0.56, 1.18, 1.8]);
        // red coming up under a burnt blue: raised towards the blue by the share the fade gives
        // (a cube from two fifths of its ceiling), green between the two
        for q in [0.5f32, 0.7, 0.9] {
            let r = 1.6 * q;
            let up = r + ((q - FADE) / (NEAR - FADE)).powi(3) * (1.8 - r);
            close(rebuilt(r, 1.9), [up, (up + 1.8) / 2.0, 1.8]);
        }
        // (slow at first: a tenth of the tint gone at two thirds of the ceiling, half at 86 %)
        let kept = |q: f32| (1.8 - rebuilt(1.6 * q, 1.9)[0]) / (1.8 - 1.6 * q);
        assert!(kept(0.67) > 0.9 && kept(0.86) > 0.5 && kept(0.87) < 0.5, "{} {} {}", kept(0.67), kept(0.86), kept(0.87));
        // then all the way by thousandths, to past red's ceiling
        let mut r = 1.6 * FADE;
        let mut before = rebuilt(r, 1.9);
        while r < 1.61 {
            r += 0.001;
            let now = rebuilt(r, 1.9);
            // red under green under blue, none under what was read, none over the white
            assert!(now[0] <= now[1] + 1e-5 && now[1] <= now[2] + 1e-5 && now[2] <= 1.8 + 1e-5 && now[0] >= r.min(1.6) - 1e-5, "red {r}: {now:?}");
            // never back down, and no step (the last band is narrow: steep, not broken)
            assert!((0..3).all(|c| now[c] >= before[c] - 1e-5 && now[c] - before[c] < 0.012), "red {r}: {now:?} after {before:?}");
            before = now;
        }
        close(before, [1.8, 1.8, 1.8]);
    }

    /// The fade takes the tint, not the relief, and nothing but the tint: a neutral highlight is
    /// left exactly as it reads; a relief carried by the last colour still read (red stripes a
    /// tenth apart under a burnt green and blue) keeps its ratio; nothing is lowered.
    #[test]
    fn the_fade_keeps_the_relief_and_the_neutral() {
        let (w, h) = (48usize, 48usize);
        let ceiling = [1.6f32, 1.0, 1.8];
        for bayer in [Bayer::RGGB, Bayer::BGGR, Bayer::GRBG, Bayer::GBRG] {
            // neutral, green burnt, red and blue at 81 and 72 % of their ceilings
            let cfa0 = mosaic(w, h, bayer, |_, _| [1.3, 1.0, 1.3]);
            let mut cfa = cfa0.clone();
            rebuild_highlights(&mut cfa, w, h, bayer, ceiling);
            for (i, (&now, &was)) in cfa.iter().zip(&cfa0).enumerate() {
                let want = if bayer.color(i % w, i / w) == 1 { 1.3 } else { was };
                assert!((now - want).abs() < 1e-5, "{bayer:?} photosite {i}: {now} for {want}");
            }
            // stripes four photosites wide on the red, 80 and 72 % of its ceiling
            let red = |x: usize| if (x / 4) % 2 == 0 { 1.6 * 0.8 } else { 1.6 * 0.72 };
            let cfa0 = mosaic(w, h, bayer, |x, _| [red(x), 1.0, 1.8]);
            let mut cfa = cfa0.clone();
            rebuild_highlights(&mut cfa, w, h, bayer, ceiling);
            let (mut bright, mut dark) = ((0f32, 0u32), (0f32, 0u32));
            for y in 8..h - 8 {
                for x in 8..w - 8 {
                    assert!(cfa[y * w + x] >= cfa0[y * w + x] && cfa[y * w + x] <= 1.8 + 1e-5, "{bayer:?} ({x}, {y})");
                    if bayer.color(x, y) == 0 {
                        // raised (the tint is going out), and still a stripe
                        assert!(cfa[y * w + x] > cfa0[y * w + x] + 0.03, "{bayer:?} ({x}, {y}): {}", cfa[y * w + x]);
                        let side = if red(x) > 1.2 { &mut bright } else { &mut dark };
                        *side = (side.0 + cfa[y * w + x], side.1 + 1);
                    }
                }
            }
            let ratio = (dark.0 / dark.1 as f32) / (bright.0 / bright.1 as f32);
            assert!((ratio - 0.9).abs() < 0.02, "{bayer:?}: dark stripes at {ratio} of the bright ones, for 0.9");
        }
    }

    /// The border of a burnt sky: green and blue burnt, red hovering at its ceiling, burnt on one
    /// photosite and not on the next by its noise alone. No photosite jumps to the white beside
    /// one left at its reading (the speckled border): each colour stays within half that jump.
    #[test]
    fn a_noisy_border_is_not_speckled() {
        let (w, h) = (64usize, 64usize);
        let ceiling = [1.6f32, 1.0, 1.8];
        for bayer in [Bayer::RGGB, Bayer::BGGR, Bayer::GRBG, Bayer::GBRG] {
            // red between 96.8 and 99.2 % of its ceiling (burnt from 98.5 %), photosite by photosite
            let noise = |x: usize, y: usize| ((x * 7919 + y * 104_729 + x * y * 31) % 241) as f32 / 240.0 - 0.5;
            let mut cfa = mosaic(w, h, bayer, |x, y| [1.6 * (0.98 + 0.024 * noise(x, y)), 1.0, 1.8]);
            let before = cfa.clone();
            rebuild_highlights(&mut cfa, w, h, bayer, ceiling);
            let mut spread = [(f32::MAX, f32::MIN); 3];
            let mut read = (f32::MAX, f32::MIN);
            for y in 8..h - 8 {
                for x in 8..w - 8 {
                    let c = bayer.color(x, y);
                    spread[c] = (spread[c].0.min(cfa[y * w + x]), spread[c].1.max(cfa[y * w + x]));
                    if c == 0 {
                        read = (read.0.min(before[y * w + x]), read.1.max(before[y * w + x]));
                    }
                }
            }
            // (red was read over 0.038: the passage may steepen its noise, not break it; left to
            // each photosite, red would go from 1.55 to the white, 1.8: a jump of 0.25)
            assert!(read.1 - read.0 > 0.035);
            for (c, (low, high)) in spread.into_iter().enumerate() {
                assert!(high - low < 0.125, "{bayer:?} colour {c}: from {low} to {high}");
                assert!(low > 1.6 && high <= 1.8 + 1e-5, "{bayer:?} colour {c}: from {low} to {high}");
            }
        }
    }

    /// A small burnt reflection with a soft edge (every colour burnt at its core, falling to the
    /// dark within a few photosites): its core is the plain white, on the three colours.
    #[test]
    fn the_core_of_a_small_reflection_is_white() {
        let (w, h) = (40usize, 40usize);
        let ceiling = [2.0f32, 1.0, 1.5];
        for bayer in [Bayer::RGGB, Bayer::BGGR, Bayer::GRBG, Bayer::GBRG] {
            // 2.6 at the centre, down by 0.15 a photosite (as the sensor reads it: cut at the ceilings)
            let light = |x: usize, y: usize| (2.6 - 0.15 * (x as f32 - 20.0).abs().max((y as f32 - 20.0).abs())).max(0.05);
            let mut cfa = mosaic(w, h, bayer, |x, y| ceiling.map(|c| light(x, y).min(c)));
            rebuild_highlights(&mut cfa, w, h, bayer, ceiling);
            for y in 18..=22 {
                for x in 18..=22 {
                    assert_eq!(cfa[y * w + x], 2.0, "{bayer:?} ({x}, {y})");
                }
            }
        }
    }

    /// A sensor that reads past the ceiling found for it (few burnt photosites: the declared white
    /// was kept): where every colour is burnt the three come to the same plain white all the
    /// same, the one that reads over it brought down to it (left up, the reflection turns pink).
    #[test]
    fn the_white_is_the_same_on_a_sensor_that_reads_past_its_ceiling() {
        let (w, h) = (32usize, 32usize);
        let ceiling = [2.0f32, 1.0, 1.5];
        for bayer in [Bayer::RGGB, Bayer::BGGR, Bayer::GRBG, Bayer::GBRG] {
            let mut cfa = mosaic(w, h, bayer, |_, _| ceiling.map(|c| c * 1.18));
            rebuild_highlights(&mut cfa, w, h, bayer, ceiling);
            assert!(cfa.iter().all(|&v| v == 2.0), "{bayer:?}");
        }
    }

    /// A darker detail in a sky about to burn (a wire, a thin cloud: red a tenth under the sky's)
    /// stays a detail while the sky around it goes to the white: never under what it reads, raised
    /// with the sky as the tint goes out, and still as far under it as it was.
    #[test]
    fn a_detail_under_the_white_is_kept() {
        let (w, h) = (48usize, 48usize);
        let ceiling = [1.6f32, 1.0, 1.8];
        for bayer in [Bayer::RGGB, Bayer::BGGR, Bayer::GRBG, Bayer::GBRG] {
            let wire = |x: usize| (22..24).contains(&x);
            let mut cfa = mosaic(w, h, bayer, |x, _| [if wire(x) { 1.6 * 0.88 } else { 1.6 * 0.98 }, 1.0, 1.8]);
            rebuild_highlights(&mut cfa, w, h, bayer, ceiling);
            for y in 8..h - 8 {
                for x in 8..w - 8 {
                    if bayer.color(x, y) == 0 && wire(x) {
                        // (the wire was at 0.898 of the sky's red: 0.16 under it; it still is)
                        assert!(cfa[y * w + x] >= 1.6 * 0.88 && cfa[y * w + x] < 1.8 - 0.16, "{bayer:?} ({x}, {y}): {}", cfa[y * w + x]);
                    }
                    if !(18..28).contains(&x) {
                        assert!(cfa[y * w + x] > 1.75, "{bayer:?} ({x}, {y}): {}", cfa[y * w + x]);
                    }
                }
            }
        }
    }

    /// A burnt sky behind dark branches (one photosite wide, two, three; upright and slanted): the
    /// sky is the plain white right up to the branch, on the three colours, and the branch is as
    /// it was.
    #[test]
    fn a_burnt_sky_stays_white_against_a_branch() {
        let (w, h) = (48usize, 48usize);
        let ceiling = [2.0f32, 1.0, 1.5];
        for bayer in [Bayer::RGGB, Bayer::BGGR, Bayer::GRBG, Bayer::GBRG] {
            for (width, slant) in [(1usize, 0usize), (2, 0), (3, 0), (2, 1), (3, 2)] {
                // a branch `width` wide, leaning by one photosite every `slant` rows
                let branch = |x: usize, y: usize| {
                    let left = 20 + y.checked_div(slant).unwrap_or(0);
                    (left..left + width).contains(&x)
                };
                let cfa0 = mosaic(w, h, bayer, |x, y| if branch(x, y) { [0.06, 0.05, 0.04] } else { ceiling });
                let mut cfa = cfa0.clone();
                rebuild_highlights(&mut cfa, w, h, bayer, ceiling);
                for y in 0..h {
                    for x in 0..w {
                        let want = if branch(x, y) { cfa0[y * w + x] } else { 2.0 };
                        assert_eq!(cfa[y * w + x], want, "{bayer:?}, branch {width} wide, slant {slant}: ({x}, {y})");
                    }
                }
            }
        }
    }

    /// The ceilings: where the brightest values pile up, else the declared white.
    #[test]
    fn ceilings_are_found() {
        let (w, h) = (64usize, 64usize);
        // green piles up at 1.08 (a sensor whose ceiling is above its declared white); red and
        // blue stay low
        let cfa = mosaic(w, h, Bayer::RGGB, |x, y| [0.3, if (x + y) % 5 == 0 { 1.08 } else { 0.6 }, 0.2]);
        let l = ceilings(&cfa, w, h, Bayer::RGGB);
        assert!((l[1] - 1.08).abs() < 0.004, "{l:?}");
        // a colour that never comes near its white: the declared white
        assert!(l[0] == 1.0 && l[2] == 1.0, "{l:?}");
        // a bright surface that is not burnt (its values spread, here 0.86 to 0.96): no ceiling
        let cfa = mosaic(w, h, Bayer::RGGB, |x, y| [0.3, 0.86 + 0.1 * ((x * 7 + y * 13) % 97) as f32 / 97.0, 0.2]);
        assert_eq!(ceilings(&cfa, w, h, Bayer::RGGB)[1], 1.0);
    }
}
