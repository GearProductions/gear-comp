//! Sky through branches: the model fills the sky between a tree's branches (its matte is a
//! solid crown). Around the model's object, each pixel is split again between the sky's colour
//! and the object's, both local (estimated near each pixel, so a cloud is sky where it is):
//!   the sky: the pixels away from the object, then every pixel close to that local sky (the
//!            gaps the model filled in between the branches),
//!   the object: the pixels inside the model's matte far from the local sky,
//! the share of the pixel along sky -> object, near-full range (the fine branches stay soft).
//! Only where the surroundings look like a sky (smooth and bright): over a city or at night the
//! model's matte stays. On trees against real skies (exact alphas) it went from 0.49 (the model's)
//! to 0.70 (0.66 with a few colours learned for the whole frame); over cities it changes nothing.

use crate::image::{box_mean, upsample};

/// Samples on a grid of this many pixels.
const STEP: usize = 4;
/// A pixel this close to the local sky (largest channel gap, display values) is the sky.
const SKY: f32 = 0.08;
/// An object pixel is this far from it.
const FAR: f32 = 0.15;
/// Below this share of the object's pixels left once the sky's are taken out, the model missed
/// the object (the outside is more of it): the matte stays as it is.
const MIN_KEPT: f32 = 0.15;
/// The surroundings are a sky: at least this share of them is close to their local mean (a city,
/// a street or foliage is not), and their median brightness is at least SKY_LUMA (night is not).
const SKY_SMOOTH: f32 = 0.3;
const SKY_LUMA: f32 = 0.2;
/// Clean points of the split.
const BLACK: f32 = 0.04;
const WHITE: f32 = 0.96;

/// About a gaussian of `sigma` (three box means).
fn blur(v: &[f32], w: usize, h: usize, sigma: usize) -> Vec<f32> {
    let r = sigma.max(1);
    box_mean(&box_mean(&box_mean(v, w, h, r), w, h, r), w, h, r)
}

/// The mean colour of `rgb` over `mask` near each pixel (within about `near`); where the mask
/// is sparse, over a wider area (`wide`).
fn local_mean(rgb: &[[f32; 3]], mask: &[bool], w: usize, h: usize, near: usize, wide: usize) -> Vec<[f32; 3]> {
    let m: Vec<f32> = mask.iter().map(|&b| b as u32 as f32).collect();
    let at = |r: usize| -> (Vec<f32>, [Vec<f32>; 3]) {
        let c = [0, 1, 2].map(|k| blur(&rgb.iter().zip(&m).map(|(p, m)| p[k] * m).collect::<Vec<_>>(), w, h, r));
        (blur(&m, w, h, r), c)
    };
    let (wn, cn) = at(near);
    let (ww, cw) = at(wide);
    (0..w * h)
        .map(|i| {
            let t = (wn[i] / 0.05).min(1.0);
            [0, 1, 2].map(|k| cn[k][i] / wn[i].max(1e-5) * t + cw[k][i] / ww[i].max(1e-5) * (1.0 - t))
        })
        .collect()
}

fn gap(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs())
}

/// The pixels `away` from the object look like a sky (`sky`: their local mean).
fn is_sky(rgb: &[[f32; 3]], sky: &[[f32; 3]], away: &[bool]) -> bool {
    let idx: Vec<usize> = (0..rgb.len()).filter(|&i| away[i]).collect();
    let smooth = idx.iter().filter(|&&i| gap(rgb[i], sky[i]) < SKY).count() as f32 / idx.len().max(1) as f32;
    let mut luma: Vec<f32> = idx.iter().map(|&i| 0.2126 * rgb[i][0] + 0.7152 * rgb[i][1] + 0.0722 * rgb[i][2]).collect();
    let mid = luma.len() / 2;
    let median = if luma.is_empty() { 0.0 } else { *luma.select_nth_unstable_by(mid, f32::total_cmp).1 };
    smooth >= SKY_SMOOTH && median >= SKY_LUMA
}

/// The matte `matte` (w × h) of an object against the sky, split again by colour; `rgb`: the
/// frame's display colours (0..1, three per pixel) at the same size. None: the surroundings are
/// no sky, or the colours cannot tell the object from them (the matte stays as it is).
pub fn key(rgb: &[f32], matte: &[f32], w: usize, h: usize) -> Option<Vec<f32>> {
    let n = w * h;
    if rgb.len() != n * 3 || matte.len() != n || w < STEP * 4 || h < STEP * 4 {
        return None;
    }
    // the samples: means of STEP × STEP blocks
    let (ws, hs) = (w / STEP, h / STEP);
    let mut small = vec![[0f32; 3]; ws * hs];
    let mut inside = vec![false; ws * hs];
    for y in 0..hs {
        for x in 0..ws {
            let (mut c, mut a) = ([0f32; 3], 0f32);
            for dy in 0..STEP {
                for dx in 0..STEP {
                    let i = (y * STEP + dy) * w + x * STEP + dx;
                    for k in 0..3 {
                        c[k] += rgb[i * 3 + k];
                    }
                    a += matte[i];
                }
            }
            let nn = (STEP * STEP) as f32;
            small[y * ws + x] = c.map(|v| v / nn);
            inside[y * ws + x] = a / nn > 0.5;
        }
    }
    // the zone: the object and its surroundings (1/80 of the long side)
    let grow = (w.max(h) / 80).max(2);
    let inf: Vec<f32> = inside.iter().map(|&b| b as u32 as f32).collect();
    let zone: Vec<bool> = box_mean(&inf, ws, hs, (grow / STEP).max(1)).iter().map(|&v| v > 0.0).collect();
    let away: Vec<bool> = zone.iter().map(|z| !z).collect();
    if away.iter().filter(|b| **b).count() < 50 {
        return None;
    }
    let (near, wide) = ((ws / 40).max(2), (ws / 4).max(4));
    // the local sky: first from the pixels away from the object, then from every pixel close to it
    let mut sky_mask = away.clone();
    let mut sky = Vec::new();
    for it in 0..3 {
        sky = local_mean(&small, &sky_mask, ws, hs, near, wide);
        if it == 0 && !is_sky(&small, &sky, &away) {
            return None;
        }
        sky_mask = (0..ws * hs).map(|i| away[i] || gap(small[i], sky[i]) < SKY).collect();
    }
    let obj_mask: Vec<bool> = (0..ws * hs).map(|i| inside[i] && gap(small[i], sky[i]) > FAR).collect();
    let kept = obj_mask.iter().filter(|b| **b).count();
    if (kept as f32) < MIN_KEPT * inside.iter().filter(|b| **b).count().max(1) as f32 {
        return None;
    }
    let obj = local_mean(&small, &obj_mask, ws, hs, (ws / 20).max(2), wide);
    // full size
    let up = |c: &[[f32; 3]], k: usize| upsample(&c.iter().map(|p| p[k]).collect::<Vec<_>>(), ws, hs, w, h);
    let (s, o) = ([0, 1, 2].map(|k| up(&sky, k)), [0, 1, 2].map(|k| up(&obj, k)));
    let zf: Vec<f32> = zone.iter().map(|&z| z as u32 as f32).collect();
    let fade = upsample(&blur(&zf, ws, hs, (grow / STEP / 3).max(1)), ws, hs, w, h);
    Some(
        (0..n)
            .map(|i| {
                let d = [o[0][i] - s[0][i], o[1][i] - s[1][i], o[2][i] - s[2][i]];
                let v = [rgb[i * 3] - s[0][i], rgb[i * 3 + 1] - s[1][i], rgb[i * 3 + 2] - s[2][i]];
                let a = (v[0] * d[0] + v[1] * d[1] + v[2] * d[2]) / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1e-4);
                ((a - BLACK) / (WHITE - BLACK)).clamp(0.0, 1.0) * (fade[i] * 2.0).min(1.0)
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Green branches over a blue sky, the model's matte a solid block over them: the sky
    /// between the branches is opened again, the branches kept, the sky far away untouched.
    #[test]
    fn opens_the_sky_between_the_branches() {
        let (w, h) = (320, 160);
        let branch = |x: usize, y: usize| (x / 6) % 3 == 0 || (y / 6) % 4 == 0;
        let tree = |x: usize, y: usize| (40..200).contains(&x) && (30..130).contains(&y) && branch(x, y);
        let rgb: Vec<f32> = (0..w * h).flat_map(|i| if tree(i % w, i / w) { [0.15, 0.35, 0.1] } else { [0.35, 0.6, 0.95] }).collect();
        let matte: Vec<f32> = (0..w * h).map(|i| ((40..200).contains(&(i % w)) && (30..130).contains(&(i / w))) as u32 as f32).collect();
        let a = key(&rgb, &matte, w, h).expect("keyed");
        let (sky_hole, leaf) = (80 * w + 116, 80 * w + 110);
        assert!(!tree(116, 80) && tree(110, 80));
        assert!(a[sky_hole] < 0.05, "sky between branches {}", a[sky_hole]);
        assert!(a[leaf] > 0.95, "branch {}", a[leaf]);
        assert_eq!(a[10 * w + 300], 0.0, "far sky");
    }

    /// The model took only part of the tree (the rest outside looks the same): the matte stays.
    #[test]
    fn leaves_the_matte_when_the_object_looks_like_its_surroundings() {
        let (w, h) = (200, 100);
        let rgb = vec![0.2f32; w * h * 3];
        let matte: Vec<f32> = (0..w * h).map(|i| ((80..120).contains(&(i % w))) as u32 as f32).collect();
        assert!(key(&rgb, &matte, w, h).is_none());
    }

    /// Branches over a busy dark street (no sky): the matte stays.
    #[test]
    fn leaves_the_matte_when_the_surroundings_are_no_sky() {
        let (w, h) = (320, 160);
        let rgb: Vec<f32> = (0..w * h)
            .flat_map(|i| {
                let v = if (i % w / 3 + i / w / 5) % 2 == 0 { 0.05 } else { 0.45 };
                [v, v * 0.9, v * 0.8]
            })
            .collect();
        let matte: Vec<f32> = (0..w * h).map(|i| ((40..200).contains(&(i % w)) && (30..130).contains(&(i / w))) as u32 as f32).collect();
        assert!(key(&rgb, &matte, w, h).is_none());
    }
}
