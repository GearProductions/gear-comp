//! HD edges of the Auto Cryptomatte: the objects found on the model's 288² masks (crate::crypto)
//! cut again at the plate's own size, so an edge follows the picture to the pixel instead of
//! stepping along the coarse mask (the Crypto IA project's zoom_photos.py and
//! crypto_photo_hd.py, "v4"):
//! 1. zoom: the frame in squares of TILE pixels (overlapping), each seen by the model at its full
//!    1008² picture; on each square, the click decoder redraws every object crossing it, guided
//!    by the coarse mask (a point inside, a point outside, the mask as a hint); the squares are
//!    blended with tent weights;
//! 2. matting: a band of doubt along each redrawn edge (trimap) is solved by the matting model
//!    (ViTMatte) in squares of MATTE_TILE pixels, so soft edges get their real coverage; the band
//!    is wider where the edge is ragged (foliage, hair, fur…), as read on the mask itself, never
//!    on the objects' names;
//! 3. the objects are stacked front to back in the Cryptomatte's order, so the coverages of a
//!    pixel add up to 1 as a render's (where two edges meet, what the front one leaves goes back
//!    to the one behind, and a seam between neighbours goes back to them; an edge against nothing
//!    found stays soft against the background).
//!
//! An object with parts (`/tree_1/leaves`, `/tree_1/rest`) is cut as a whole, its parts sharing
//! the result in the proportions of the coarse masks.

use crate::crypto::{Analysis, Model, MASK, SIDE};
use crate::image::{box_mean, upsample};
use anyhow::Result;
use rayon::prelude::*;

/// Side of the zoom's squares (plate pixels) and their step.
pub const TILE: usize = 512;
const STEP: usize = 384;
/// Side of the matting model's squares (its export takes this size only) and their step.
pub const MATTE_TILE: usize = 1024;
const MATTE_STEP: usize = 896;
/// Band of doubt around an edge (pixels), and how far from the edge a soft transition of the
/// redrawn mask stays in doubt.
const BAND: f32 = 3.0;
const LIMIT: f32 = 12.0;
/// The band where the edge is ragged (foliage, hair, fur, smoke…): wider, as such an edge is
/// spread over more pixels (not a wider reach: inside a forest, doubt far from the edge carves
/// holes).
const SOFT_BAND: f32 = 6.0;
/// How ragged an edge is: its pixels in a window of side 2 RAG_R + 1 around a pixel, per pixel of
/// that side (a straight or round edge ≈ 1, a diagonal one up to 2, foliage or hair several
/// times that); the band widens from RAG_LO to RAG_HI.
const RAG_R: usize = 16;
const RAG_LO: f32 = 2.0;
const RAG_HI: f32 = 3.5;
/// Least coarse coverage of an object for it to be at a pixel (fill_seams).
const PRESENT: f32 = 0.05;

/// Origins of squares of `t` covering `n` pixels, `step` apart, the last flush with the end.
pub fn origins(n: usize, t: usize, step: usize) -> Vec<usize> {
    if n <= t {
        return vec![0];
    }
    let mut o: Vec<usize> = (0..=n - t).step_by(step).collect();
    if o.last().is_some_and(|&l| l + t < n) {
        o.push(n - t);
    }
    o
}

/// Tent weights of a square of side `t` (1 at the centre, near 0 at the borders).
fn tent(t: usize) -> Vec<f32> {
    let v: Vec<f32> = (0..t).map(|i| ((i as f32 + 0.5).min(t as f32 - 0.5 - i as f32)) / (t as f32 / 2.0)).collect();
    (0..t * t).map(|i| v[i / t] * v[i % t]).collect()
}

/// Bilinear samples of `src` (w × h) over the rectangle [x0, x1) × [y0, y1) (in its pixels), on
/// an n × n grid.
fn sample(src: &[f32], w: usize, h: usize, (x0, y0, x1, y1): (f32, f32, f32, f32), n: usize) -> Vec<f32> {
    let at = |x: f32, y: f32| -> f32 {
        let x = x.clamp(0.0, (w - 1) as f32);
        let y = y.clamp(0.0, (h - 1) as f32);
        let (xa, ya) = (x.floor() as usize, y.floor() as usize);
        let (xb, yb) = ((xa + 1).min(w - 1), (ya + 1).min(h - 1));
        let (tx, ty) = (x - xa as f32, y - ya as f32);
        let a = src[ya * w + xa] + (src[ya * w + xb] - src[ya * w + xa]) * tx;
        let b = src[yb * w + xa] + (src[yb * w + xb] - src[yb * w + xa]) * tx;
        a + (b - a) * ty
    };
    (0..n * n)
        .map(|i| {
            let x = x0 + ((i % n) as f32 + 0.5) * (x1 - x0) / n as f32 - 0.5;
            let y = y0 + ((i / n) as f32 + 0.5) * (y1 - y0) / n as f32 - 0.5;
            at(x, y)
        })
        .collect()
}

/// Squared distance to the nearest pixel of `set` (w × h), exact (Felzenszwalb and Huttenlocher);
/// f32::MAX far from an empty set.
pub(crate) fn distance2(set: &[bool], w: usize, h: usize) -> Vec<f32> {
    const FAR: f32 = 1e20;
    // the 1-D lower envelope of parabolas
    fn pass(f: &[f32], out: &mut [f32]) {
        let n = f.len();
        let mut v = vec![0usize; n];
        let mut z = vec![0f32; n + 1];
        let mut k = 0usize;
        z[0] = f32::NEG_INFINITY;
        z[1] = f32::INFINITY;
        let cross = |q: usize, p: usize| ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * (q as f32 - p as f32));
        for q in 1..n {
            let mut s = cross(q, v[k]);
            while s <= z[k] {
                k -= 1;
                s = cross(q, v[k]);
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f32::INFINITY;
        }
        k = 0;
        for (q, o) in out.iter_mut().enumerate() {
            while z[k + 1] < q as f32 {
                k += 1;
            }
            let d = q as f32 - v[k] as f32;
            *o = d * d + f[v[k]];
        }
    }
    let mut cols = vec![FAR; w * h];
    // columns (transposed so each is contiguous)
    cols.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
        let f: Vec<f32> = (0..h).map(|y| if set[y * w + x] { 0.0 } else { FAR }).collect();
        pass(&f, col);
    });
    let mut out = vec![FAR; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let f: Vec<f32> = (0..w).map(|x| cols[x * h + y]).collect();
        pass(&f, row);
    });
    out
}

/// The trimap of a redrawn mask `p` (w × h, 0..1): 1 inside, 0 outside, 0.5 in doubt along its
/// edge (the edge at 0.5 and its 5..95 % transition within LIMIT pixels of it, widened by BAND,
/// up to SOFT_BAND where the edge is ragged).
pub fn trimap(p: &[f32], w: usize, h: usize) -> Vec<f32> {
    let inside: Vec<bool> = p.iter().map(|&v| v >= 0.5).collect();
    // the edge: inside pixels with an outside one among their 8 neighbours (the frame's border
    // counts as inside, as a 3 × 3 erosion holds it)
    let edge: Vec<bool> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            if !inside[i] {
                return false;
            }
            let (x, y) = (i % w, i / w);
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                    if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h && !inside[yy as usize * w + xx as usize] {
                        return true;
                    }
                }
            }
            false
        })
        .collect();
    if !edge.iter().any(|&e| e) {
        return inside.iter().map(|&i| if i { 1.0 } else { 0.0 }).collect();
    }
    let near = distance2(&edge, w, h);
    let doubt: Vec<bool> = (0..w * h).map(|i| edge[i] || (p[i] > 0.05 && p[i] < 0.95 && near[i] <= LIMIT * LIMIT)).collect();
    let d = distance2(&doubt, w, h);
    // how ragged the edge is around each pixel (RAG_R), and the band there
    let e: Vec<f32> = edge.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let rag = box_mean(&e, w, h, RAG_R);
    let side = (2 * RAG_R + 1) as f32;
    (0..w * h)
        .map(|i| {
            let k = ((rag[i] * side - RAG_LO) / (RAG_HI - RAG_LO)).clamp(0.0, 1.0);
            let band = BAND + (SOFT_BAND - BAND) * k;
            if d[i] <= band * band {
                0.5
            } else if inside[i] {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

/// The groups of the Cryptomatte's mattes: an object and its parts (`/tree_1/leaves`,
/// `/tree_1/rest`) are one group; indices into `mattes`, in their order.
fn groups(names: &[&str]) -> Vec<Vec<usize>> {
    let key = |n: &str| -> String {
        let t = n.trim_start_matches('/');
        format!("/{}", t.split('/').next().unwrap_or(t))
    };
    let mut out: Vec<(String, Vec<usize>)> = Vec::new();
    for (i, n) in names.iter().enumerate() {
        let k = key(n);
        match out.iter_mut().find(|(g, _)| *g == k) {
            Some((_, v)) => v.push(i),
            None => out.push((k, vec![i])),
        }
    }
    out.into_iter().map(|(_, v)| v).collect()
}

/// Two points for the click decoder on a coarse mask (MASK², 0..1) of one square: the most inside
/// pixel of the object and the most outside one (deepest in a 25-pixel window), in SIDE
/// coordinates, labels 1 and 0.
fn points(pt: &[f32]) -> ([[f32; 2]; 2], [f32; 2]) {
    let mut out = [[0f32; 2]; 2];
    for (k, inside) in [true, false].into_iter().enumerate() {
        let zone: Vec<f32> = pt.iter().map(|&v| if (v > 0.5) == inside && v != 0.5 { 1.0 } else { 0.0 }).collect();
        let deep = box_mean(&zone, MASK, MASK, 12);
        let best = (0..MASK * MASK).filter(|&i| zone[i] > 0.0).max_by(|&a, &b| deep[a].total_cmp(&deep[b])).unwrap_or(0);
        out[k] = [((best % MASK) as f32 + 0.5) * SIDE as f32 / MASK as f32, ((best / MASK) as f32 + 0.5) * SIDE as f32 / MASK as f32];
    }
    (out, [1.0, 0.0])
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// Cuts the objects of `an` (on its work grid) again at the frame's size (`disp`: display
/// colours, rgb 0..1 interleaved, w × h, row by row): `an` then holds w × h mattes. The model must
/// have the HD edges (Model::has_hd). `progress(done, total)` after each square and each object.
pub fn refine(model: &mut Model, disp: &[f32], w: usize, h: usize, an: &mut Analysis, progress: &mut dyn FnMut(usize, usize)) -> Result<()> {
    if an.mattes.is_empty() || w == 0 || h == 0 {
        return Ok(());
    }
    let (gw, gh) = (an.w, an.h);
    let names: Vec<&str> = an.mattes.iter().map(|(n, _)| n.as_str()).collect();
    let groups = groups(&names);
    // each group's coarse coverage on the work grid (an object: the sum of its parts)
    let coarse: Vec<Vec<f32>> = groups
        .iter()
        .map(|g| {
            let mut c = vec![0f32; gw * gh];
            for &k in g {
                for (a, b) in c.iter_mut().zip(&an.mattes[k].1) {
                    *a = (*a + b).min(1.0);
                }
            }
            c
        })
        .collect();

    // 1. zoom: per square, per group crossing it, the redrawn mask (logits, MASK²)
    let side = TILE.min(w).min(h);
    let tiles: Vec<(usize, usize)> =
        origins(h, side, STEP).into_iter().flat_map(|y| origins(w, side, STEP).into_iter().map(move |x| (x, y))).collect();
    let total = tiles.len() + groups.len();
    let mut zoomed: Vec<Vec<(usize, Vec<f32>)>> = vec![Vec::new(); groups.len()];
    for (t, &(x, y)) in tiles.iter().enumerate() {
        let ext = (
            x as f32 * gw as f32 / w as f32,
            y as f32 * gh as f32 / h as f32,
            (x + side) as f32 * gw as f32 / w as f32,
            (y + side) as f32 * gh as f32 / h as f32,
        );
        let mut feats = None;
        for (g, c) in coarse.iter().enumerate() {
            let pt = sample(c, gw, gh, ext, MASK);
            let inside = pt.iter().filter(|&&v| v > 0.5).count() as f32 / pt.len() as f32;
            let outside = pt.iter().filter(|&&v| v < 0.5).count() as f32 / pt.len() as f32;
            if inside < 0.01 || outside < 0.01 {
                continue;
            }
            if feats.is_none() {
                let square: Vec<f32> = (0..side).flat_map(|r| disp[((y + r) * w + x) * 3..((y + r) * w + x + side) * 3].iter().copied()).collect();
                feats = Some(model.encode_clic(&square, side)?);
            }
            let (pts, labels) = points(&pt);
            let hint: Vec<f32> = pt
                .iter()
                .map(|&v| {
                    let c = v.clamp(1e-4, 1.0 - 1e-4);
                    (c / (1.0 - c)).ln().clamp(-10.0, 10.0)
                })
                .collect();
            let logits = model.decode_clic(feats.as_ref().expect("encoded"), &pts, &labels, hint)?;
            zoomed[g].push((t, logits));
        }
        progress(t + 1, total);
    }

    // 2. per group: the squares blended over the coarse mask, then matted along the edges
    let weight = tent(side);
    let mweight = tent(MATTE_TILE);
    let mut refined: Vec<Vec<f32>> = Vec::with_capacity(groups.len());
    for (g, c) in coarse.iter().enumerate() {
        let up = upsample(c, gw, gh, w, h);
        let mut acc: Vec<f32> = up.iter().map(|v| v * 1e-3).collect();
        let mut tot = vec![1e-3f32; w * h];
        for (t, logits) in std::mem::take(&mut zoomed[g]) {
            let (x, y) = tiles[t];
            let p = upsample(&logits, MASK, MASK, side, side);
            for r in 0..side {
                let row = (y + r) * w + x;
                for k in 0..side {
                    let wv = weight[r * side + k];
                    acc[row + k] += sigmoid(p[r * side + k]) * wv;
                    tot[row + k] += wv;
                }
            }
        }
        let zs: Vec<f32> = acc.iter().zip(&tot).map(|(a, t)| a / t).collect();
        let tri = trimap(&zs, w, h);
        drop((acc, tot, up, zs));
        refined.push(matte_squares(model, disp, w, h, &tri, &mweight)?);
        progress(tiles.len() + g + 1, total);
    }

    // 3. stacked front to back in the Cryptomatte's order, the seams between neighbours filled
    stack(&mut refined, w * h);
    fill_seams(&mut refined, &|g| upsample(&coarse[g], gw, gh, w, h));

    // the parts share their object's coverage as their coarse masks do
    let mut mattes: Vec<Option<Vec<f32>>> = vec![None; an.mattes.len()];
    for (g, members) in groups.iter().enumerate() {
        if members.len() == 1 {
            mattes[members[0]] = Some(std::mem::take(&mut refined[g]));
            continue;
        }
        let parts: Vec<Vec<f32>> = members.iter().map(|&k| upsample(&an.mattes[k].1, gw, gh, w, h)).collect();
        let mut shares: Vec<Vec<f32>> = vec![vec![0f32; w * h]; members.len()];
        for i in 0..w * h {
            let s: f32 = parts.iter().map(|p| p[i]).sum();
            for (j, sh) in shares.iter_mut().enumerate() {
                // nothing coarse here: all to the last part (the rest)
                sh[i] = refined[g][i]
                    * if s > 1e-4 {
                        parts[j][i] / s
                    } else if j + 1 == members.len() {
                        1.0
                    } else {
                        0.0
                    };
            }
        }
        for (&k, sh) in members.iter().zip(shares) {
            mattes[k] = Some(sh);
        }
    }
    for ((_, m), r) in an.mattes.iter_mut().zip(mattes) {
        *m = r.expect("every matte in a group");
    }
    an.w = w;
    an.h = h;
    Ok(())
}

/// Stacks the objects' coverages (n pixels each) front to back in their order: each takes what
/// those before it left. Where that cut an object short (two edges meeting), what the pixel still
/// has left goes back to the objects cut, in proportion to what each lost and never more; the
/// rest is the background, so an edge against nothing found stays soft against it.
fn stack(refined: &mut [Vec<f32>], n: usize) {
    let mut left = vec![1f32; n];
    let mut lost: Vec<Vec<f32>> = Vec::with_capacity(refined.len());
    for r in refined.iter_mut() {
        let mut l_g = vec![0f32; n];
        r.par_iter_mut().zip(left.par_iter_mut()).zip(l_g.par_iter_mut()).for_each(|((v, l), lg)| {
            *lg = *v * (1.0 - *l);
            *v *= *l;
            *l -= *v;
        });
        lost.push(l_g);
    }
    let total: Vec<f32> = (0..n).into_par_iter().map(|i| lost.iter().map(|l| l[i]).sum()).collect();
    for (r, l_g) in refined.iter_mut().zip(&lost) {
        r.par_iter_mut().enumerate().for_each(|(i, v)| {
            if l_g[i] > 0.0 && left[i] > 0.0 {
                *v += l_g[i] * (left[i] / total[i]).min(1.0);
            }
        });
    }
}

/// Fills the seams between neighbouring objects, as a render's Cryptomatte has none: where two
/// edges cut separately do not quite meet, what the pixel has left would go to the background, a
/// dark line. Where at least two objects are present in the coarse masks (`coarse_at(g)`: object
/// g's coarse coverage at the frame's size) and the background is not, that leftover (beyond the
/// coarse background) goes back to the objects present that already have some of the pixel, in
/// proportion to their coarse coverage times their own (so mostly to the nearer edge). An edge against nothing found keeps its
/// soft background.
fn fill_seams(refined: &mut [Vec<f32>], coarse_at: &dyn Fn(usize) -> Vec<f32>) {
    let Some(n) = refined.first().map(Vec::len) else { return };
    if refined.len() < 2 {
        return;
    }
    let mut csum = vec![0f32; n];
    let mut count = vec![0u8; n];
    for g in 0..refined.len() {
        let c = coarse_at(g);
        csum.par_iter_mut().zip(count.par_iter_mut()).zip(c.par_iter()).for_each(|((s, k), &v)| {
            *s += v;
            *k = k.saturating_add((v >= PRESENT) as u8);
        });
    }
    let mut excess: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let bg = (1.0 - csum[i]).max(0.0);
            if count[i] < 2 || bg >= 0.5 {
                return 0.0;
            }
            let have: f32 = refined.iter().map(|r| r[i]).sum();
            (1.0 - have - bg).max(0.0)
        })
        .collect();
    drop(csum);
    if !excess.iter().any(|&e| e > 0.0) {
        return;
    }
    // to the objects already there (the nearer edges); an object absent here gets none (no rims)
    let weight = |c: f32, r: f32| if c >= PRESENT && r > 0.01 { c * r } else { 0.0 };
    let mut wsum = vec![0f32; n];
    for (g, r) in refined.iter().enumerate() {
        let c = coarse_at(g);
        wsum.par_iter_mut().enumerate().for_each(|(i, s)| {
            if excess[i] > 0.0 {
                *s += weight(c[i], r[i]);
            }
        });
    }
    excess.par_iter_mut().zip(wsum.par_iter()).for_each(|(e, &s)| {
        if s <= 0.0 {
            *e = 0.0;
        }
    });
    for (g, r) in refined.iter_mut().enumerate() {
        let c = coarse_at(g);
        r.par_iter_mut().enumerate().for_each(|(i, v)| {
            if excess[i] > 0.0 {
                *v += excess[i] * weight(c[i], *v) / wsum[i];
            }
        });
    }
}

/// The trimap `tri` (w × h) solved by the matting model in squares of MATTE_TILE (where it has
/// doubt), blended with tent weights `mweight`; outside the doubt, the trimap itself.
fn matte_squares(model: &mut Model, disp: &[f32], w: usize, h: usize, tri: &[f32], mweight: &[f32]) -> Result<Vec<f32>> {
    let s = MATTE_TILE;
    let mut acc = vec![0f32; w * h];
    let mut tot = vec![0f32; w * h];
    for y in origins(h, s, MATTE_STEP) {
        for x in origins(w, s, MATTE_STEP) {
            let (tw, th) = (s.min(w - x), s.min(h - y));
            if !(0..th).any(|r| tri[(y + r) * w + x..(y + r) * w + x + tw].contains(&0.5)) {
                continue;
            }
            // the square, mirrored past the frame's edge when the frame is smaller
            let mirror = |i: usize, n: usize| -> usize {
                let period = 2 * n.max(1) - 1;
                let k = i % period.max(1);
                if k < n {
                    k
                } else {
                    period - k - 1
                }
            };
            let mut input = vec![0f32; 4 * s * s];
            for r in 0..s {
                let yy = y + mirror(r, th);
                for k in 0..s {
                    let xx = x + mirror(k, tw);
                    let p = yy * w + xx;
                    for c in 0..3 {
                        input[c * s * s + r * s + k] = (disp[p * 3 + c].clamp(0.0, 1.0) - 0.5) / 0.5;
                    }
                    input[3 * s * s + r * s + k] = tri[p];
                }
            }
            let a = model.matte(input)?;
            for r in 0..th {
                for k in 0..tw {
                    let wv = mweight[r * s + k];
                    acc[(y + r) * w + x + k] += a[r * s + k] * wv;
                    tot[(y + r) * w + x + k] += wv;
                }
            }
        }
    }
    Ok((0..w * h).map(|i| if tri[i] == 0.5 && tot[i] > 0.0 { acc[i] / tot[i] } else { tri[i] }).collect())
}

/// Whether the frame is worth the HD edges: larger than the work grid (else the coarse masks
/// are already at its size).
pub fn worth(w: usize, h: usize) -> bool {
    w.max(h) > crate::crypto::WORK_LONG
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origins_cover_the_frame() {
        assert_eq!(origins(400, 512, 384), [0]);
        assert_eq!(origins(512, 512, 384), [0]);
        assert_eq!(origins(1000, 512, 384), [0, 384, 488]);
        assert_eq!(origins(896, 512, 384), [0, 384]);
    }

    #[test]
    fn distance_is_exact() {
        let (w, h) = (9, 7);
        let mut set = vec![false; w * h];
        set[3 * w + 4] = true;
        let d = distance2(&set, w, h);
        for y in 0..h {
            for x in 0..w {
                let e = (x as f32 - 4.0).powi(2) + (y as f32 - 3.0).powi(2);
                assert_eq!(d[y * w + x], e, "({x}, {y})");
            }
        }
    }

    #[test]
    fn trimap_band_along_the_edge() {
        let (w, h) = (40, 30);
        // a hard edge at x = 20: inside to the left
        let p: Vec<f32> = (0..w * h).map(|i| if i % w < 20 { 1.0 } else { 0.0 }).collect();
        let t = trimap(&p, w, h);
        let row = &t[15 * w..16 * w];
        assert_eq!(row[10], 1.0);
        assert_eq!(row[19], 0.5);
        assert_eq!(row[22], 0.5);
        assert_eq!(row[23], 0.0);
        assert_eq!(row[16], 0.5);
        assert_eq!(row[15], 1.0);
        // a soft transition far from the edge stays out of doubt
        let soft: Vec<f32> = (0..w * h)
            .map(|i| {
                if i % w < 20 {
                    1.0
                } else if i % w > 35 {
                    0.3
                } else {
                    0.0
                }
            })
            .collect();
        assert_eq!(trimap(&soft, w, h)[15 * w + 37], 0.0);
    }

    #[test]
    fn stacking_adds_up_and_keeps_edges_soft() {
        // pixel 0: front edge 0.5 over a back object wanting 1 -> the back fills the rest
        // pixel 1: an edge 0.5 against nothing -> 0.5 background
        // pixel 2: two edges 0.5 and 0.5 -> 0.5 and 0.5
        let mut r = vec![vec![0.5, 0.5, 0.5], vec![1.0, 0.0, 0.5]];
        stack(&mut r, 3);
        assert_eq!((r[0][0], r[1][0]), (0.5, 0.5));
        assert_eq!((r[0][1], r[1][1]), (0.5, 0.0));
        assert_eq!((r[0][2], r[1][2]), (0.5, 0.5));
    }

    #[test]
    fn ragged_edges_get_a_wider_band() {
        let (w, h) = (60, 40);
        // a straight edge at x = 30 (inside to the left), and a comb: teeth of one row every two
        // rows from x = 20 to 30, as strands of hair or leaves
        let straight: Vec<f32> = (0..w * h).map(|i| if i % w < 30 { 1.0 } else { 0.0 }).collect();
        let comb: Vec<f32> = (0..w * h).map(|i| if i % w < 20 || (i % w < 30 && (i / w) % 2 == 0) { 1.0 } else { 0.0 }).collect();
        let (s, c) = (trimap(&straight, w, h), trimap(&comb, w, h));
        // 5 pixels past the edge: out of the band of a straight edge, in that of a ragged one
        assert_eq!(s[20 * w + 34], 0.0);
        assert_eq!(c[20 * w + 34], 0.5);
        // the straight edge keeps its narrow band
        assert_eq!(s[20 * w + 32], 0.5);
        assert_eq!(s[20 * w + 33], 0.0);
    }

    #[test]
    fn seams_between_neighbours_are_filled() {
        // pixel 0: two objects meet (coarse 0.5 / 0.5), their edges leave 0.4 -> filled, mostly to the nearer
        // pixel 1: one object against nothing found (coarse 0.5, background 0.5) -> stays soft
        // pixel 2: two objects but the coarse background is there -> stays
        let mut r = vec![vec![0.4, 0.5, 0.2], vec![0.2, 0.0, 0.2]];
        let coarse = [vec![0.5, 0.5, 0.3], vec![0.5, 0.0, 0.1]];
        fill_seams(&mut r, &|g| coarse[g].clone());
        assert!((r[0][0] + r[1][0] - 1.0).abs() < 1e-5, "{r:?}");
        assert!(r[0][0] - 0.4 > r[1][0] - 0.2, "the nearer edge gets more: {r:?}");
        assert_eq!((r[0][1], r[1][1]), (0.5, 0.0));
        assert_eq!((r[0][2], r[1][2]), (0.2, 0.2));
    }

    #[test]
    fn groups_keep_parts_together() {
        let g = groups(&["/house_1/rest", "/tree_1/leaves", "/tree_1/rest", "/sky", "/object_1"]);
        assert_eq!(g, vec![vec![0], vec![1, 2], vec![3], vec![4]]);
    }

    #[test]
    fn points_inside_and_outside() {
        // the left half inside
        let pt: Vec<f32> = (0..MASK * MASK).map(|i| if i % MASK < MASK / 2 { 1.0 } else { 0.0 }).collect();
        let ([a, b], l) = points(&pt);
        assert!(a[0] < SIDE as f32 / 2.0 && b[0] > SIDE as f32 / 2.0, "{a:?} {b:?}");
        assert_eq!(l, [1.0, 0.0]);
    }
}
