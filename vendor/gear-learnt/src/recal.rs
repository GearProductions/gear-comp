//! The colours of the network's picture set back on the mosaic's, locally: in the square-root
//! domain the network learns, the mean of a noisy value comes out a little low (the root is
//! concave: J. Jensen's inequality; M. Mäkitalo, A. Foi, "Optimal inversion of the Anscombe
//! transformation", IEEE TIP 20 (1), 2011), and more on red and blue, read by fewer photosites
//! than green: in the dark of a high ISO the picture turned green by a few percent.
//!
//! Each colour is set back by a gain, its local mean over the mosaic's photosites of that colour
//! divided by the network's mean at the same photosites (the sampling cancels out). The means are
//! taken only over the pixels of about the same light (a bilateral filter, C. Tomasi, R. Manduchi,
//! ICCV 1998), so that an edge does not lend its colour across; computed on a coarse grid, the
//! bilateral grid of J. Chen, S. Paris, F. Durand (SIGGRAPH 2007): a cell of [`CELL`] pixels, a
//! layer of [`RANGE`] in the log of the light.
//!
//! The mosaic's mean over one cell is itself noisy: in the dark of a high ISO its noise passed
//! into the gain and left coloured blotches of the cell's size. So the means are taken over cells
//! of [`SCALES`] widths, each twice the one before (a pyramid, P. Burt, E. Adelson, IEEE Trans.
//! Commun. 31 (4), 1983), and the gain goes from the widest to the finest: each scale moves it to
//! its own measure by `p² / (p² + s²)` (N. Wiener's factor), `s` the noise of that measure and `p`
//! what is expected of it: at the widest scale the cast itself ([`CAST`]), at the finer ones only
//! what a cast changes from one scale to the next ([`TOLERANCE`]: it varies slowly). Where the
//! light is clean the finest cell decides, as before; in the dark the wide ones do, and the cast
//! goes without the blotches. The gain stays within [[`LEAST`], [`MOST`]].
//!
//! The network can also come out too bright in the deepest dark of a high ISO, and the more so on
//! the colours read by fewer photosites: measured on two 24 MP full-frame bodies at ISO 12 800 in
//! low light, in the darkest 5 % of the picture, green 1.4, red 1.6 and blue 1.8 times the mosaic's
//! mean. The gain must be able to take that back down: a bound at 0.7 left blue 25 % too strong,
//! and the dark turned navy blue.

use rayon::prelude::*;

/// The spatial reach of the finest means (a Gaussian's sigma), in pixels; the finest grid's cell.
pub const CELL: usize = 16;
/// The reach of the light levels (sigma, in the natural log of the green: 0.35 = a factor 1.4).
pub const RANGE: f32 = 0.35;
/// The widths of cell the means are taken over: [`CELL`], then twice, ... (16 to 256 pixels).
pub const SCALES: usize = 5;
/// What a cast changes from one scale to the next finer (0.5 %): a measure this noisy weighs a half.
pub const TOLERANCE: f32 = 0.005;
/// The size of a cast (10 %; measured: up to 26 % of red and blue in the dark of a Z 9 at ISO 6400):
/// what the widest scale's measure is weighed against.
pub const CAST: f32 = 0.1;
/// The gain's bounds (the cast above asks for 1.35; a network too bright in the deep dark, down to
/// 1 / 1.8 = 0.56).
pub const LEAST: f32 = 0.4;
pub const MOST: f32 = 1.45;

/// `rgb` (camera RGB, not balanced, `w × h`, the network's picture of the mosaic `values`: black 0,
/// white 1, not balanced, its colours `color(x, y)`) set back on the mosaic's colours, in place.
/// `a`, `b`: the noise of the photosites (`variance = a v + b`). A photosite at or above `clip`
/// is burnt: those within 2 photosites of it are left out of the means (the network's picture
/// there is not the mosaic's). Returns the mean gain's distance
/// to 1 over the picture, per colour (how much was changed).
#[allow(clippy::too_many_arguments)]
pub fn recalibrate(rgb: &mut [[f32; 3]], values: &[f32], w: usize, h: usize, color: impl Fn(usize, usize) -> usize + Sync, a: f32, b: f32, clip: f32) -> [f32; 3] {
    assert_eq!(rgb.len(), w * h, "picture size");
    assert_eq!(values.len(), w * h, "mosaic size");
    if w < 8 || h < 8 {
        return [0.0; 3];
    }
    // the guide: the log of the network's green, lightly smoothed (sigma 1)
    let green: Vec<f32> = rgb.par_iter().map(|p| p[1]).collect();
    let guide: Vec<f32> = blur1(&green, w, h).into_par_iter().map(|v| v.max(1e-5).ln()).collect();
    let lo = guide.par_iter().copied().reduce(|| f32::MAX, f32::min);
    let hi = guide.par_iter().copied().reduce(|| f32::MIN, f32::max);
    let layers = ((hi - lo) / RANGE).floor() as usize + 2;
    // the photosites near a burnt one, left out
    let burnt: Vec<bool> = values.par_iter().map(|&v| v >= clip).collect();
    let near = grow(&burnt, w, h, 2);
    let (gw, gh) = (w / CELL + 2, h / CELL + 2);
    let mut changed = [0f32; 3];
    for (c, changed) in changed.iter_mut().enumerate() {
        // the grid: per node (row j, column i, layer l) the sums W, W v, W o, W (a v + b)
        let mut grid: Vec<Vec<[f32; 4]>> = (0..gh)
            .into_par_iter()
            .map(|j| {
                let mut row = vec![[0f32; 4]; gw * layers];
                let y0 = (j * CELL).saturating_sub(CELL);
                let y1 = ((j + 1) * CELL).min(h);
                for y in y0..y1 {
                    let fy = y as f32 / CELL as f32;
                    let wy = 1.0 - (fy - j as f32).abs();
                    if wy <= 0.0 {
                        continue;
                    }
                    for x in 0..w {
                        let k = y * w + x;
                        if color(x, y) != c || near[k] {
                            continue;
                        }
                        let fx = x as f32 / CELL as f32;
                        let ix = fx.floor() as usize;
                        let tx = fx - ix as f32;
                        let fl = (guide[k] - lo) / RANGE;
                        let il = (fl.floor() as usize).min(layers - 2);
                        let tl = fl - il as f32;
                        let v = values[k];
                        let s = [1.0, v, rgb[k][c], a * v.max(0.0) + b];
                        for (di, wx) in [(0, 1.0 - tx), (1, tx)] {
                            for (dl, wl) in [(0, 1.0 - tl), (1, tl)] {
                                let wt = wy * wx * wl;
                                let n = &mut row[(ix + di) * layers + il + dl];
                                for q in 0..4 {
                                    n[q] += wt * s[q];
                                }
                            }
                        }
                    }
                }
                row
            })
            .collect();
        // the same sums over wider and wider cells (2 x 2 nodes into one, SCALES - 1 times)
        let mut scales: Vec<(Vec<Vec<[f32; 4]>>, usize, usize)> = Vec::with_capacity(SCALES);
        let (mut gwk, mut ghk) = (gw, gh);
        loop {
            let mut smooth = grid.clone();
            blur_grid(&mut smooth, gwk, ghk, layers);
            scales.push((smooth, gwk, ghk));
            if scales.len() == SCALES || (gwk <= 2 && ghk <= 2) {
                break;
            }
            grid = pool(&grid, gwk, ghk, layers);
            (gwk, ghk) = (gwk.div_ceil(2), ghk.div_ceil(2));
        }
        // per node of the finest grid: the gain, from the widest cell to the finest, each scale
        // moving it to its own measure by what that measure is worth (its noise against what is
        // expected of it: the cast at the widest scale, the cast's slow change at the finer ones)
        let area = (CELL * CELL) as f32;
        let gains: Vec<Vec<(f32, bool)>> = (0..gh)
            .into_par_iter()
            .map(|j| {
                let mut row = vec![(0f32, false); gw * layers];
                for i in 0..gw {
                    for l in 0..layers {
                        let (mut g, mut any) = (0f32, false);
                        for (k, (grid, gwk, ghk)) in scales.iter().enumerate().rev() {
                            let side = (1usize << k) as f32;
                            let s = at(grid, *gwk, *ghk, layers, (j as f32 + 0.5) / side - 0.5, (i as f32 + 0.5) / side - 0.5, l);
                            // the share of the cell's area that weighs here (den), and the means
                            let cell = area * side * side;
                            let den = s[0] / cell;
                            if den <= 1e-3 {
                                continue;
                            }
                            let (raw, net) = (s[1] / s[0], s[2] / s[0]);
                            if net <= 1e-6 {
                                continue;
                            }
                            let var = s[3] / s[0] / (4.0 * std::f32::consts::PI * cell * den);
                            let expected = if k + 1 == scales.len() { CAST } else { TOLERANCE };
                            let trust = expected * expected / (expected * expected + var / (net * net));
                            g += trust * ((raw - net) / net - g);
                            any = true;
                        }
                        row[i * layers + l] = ((1.0 + g).clamp(LEAST, MOST) - 1.0, any);
                    }
                }
                row
            })
            .collect();
        // per pixel: the gain at its place and light
        let sum: f64 = rgb
            .par_chunks_mut(w)
            .enumerate()
            .map(|(y, row)| {
                let fy = y as f32 / CELL as f32;
                let iy = fy.floor() as usize;
                let ty = fy - iy as f32;
                let mut sum = 0f64;
                for (x, px) in row.iter_mut().enumerate() {
                    let fx = x as f32 / CELL as f32;
                    let ix = fx.floor() as usize;
                    let tx = fx - ix as f32;
                    let fl = (guide[y * w + x] - lo) / RANGE;
                    let il = (fl.floor() as usize).min(layers - 2);
                    let tl = fl - il as f32;
                    let (mut g, mut weight) = (0f32, 0f32);
                    for (dj, wj) in [(0, 1.0 - ty), (1, ty)] {
                        for (di, wi) in [(0, 1.0 - tx), (1, tx)] {
                            for (dl, wl) in [(0, 1.0 - tl), (1, tl)] {
                                let (n, known) = gains[iy + dj][(ix + di) * layers + il + dl];
                                if known {
                                    let wt = wj * wi * wl;
                                    g += wt * n;
                                    weight += wt;
                                }
                            }
                        }
                    }
                    if weight <= 1e-3 {
                        continue;
                    }
                    let gain = 1.0 + g / weight;
                    px[c] *= gain;
                    sum += (gain - 1.0).abs() as f64;
                }
                sum
            })
            .sum();
        *changed = (sum / (w * h) as f64) as f32;
    }
    changed
}

/// A Gaussian of sigma 1 (5 taps), the borders repeated.
fn blur1(m: &[f32], w: usize, h: usize) -> Vec<f32> {
    const K: [f32; 5] = [0.054_488_685, 0.244_201_34, 0.402_619_95, 0.244_201_34, 0.054_488_685];
    let mut t = vec![0f32; w * h];
    t.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            *o = (0..5).map(|i| K[i] * m[y * w + (x as isize + i as isize - 2).clamp(0, w as isize - 1) as usize]).sum();
        }
    });
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            *o = (0..5).map(|i| K[i] * t[(y as isize + i as isize - 2).clamp(0, h as isize - 1) as usize * w + x]).sum();
        }
    });
    out
}

/// `m` grown by `r` (a square).
fn grow(m: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let mut row = vec![false; w * h];
    row.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        for (x, v) in o.iter_mut().enumerate() {
            *v = (x.saturating_sub(r)..(x + r + 1).min(w)).any(|i| m[y * w + i]);
        }
    });
    let mut out = vec![false; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        for (x, v) in o.iter_mut().enumerate() {
            *v = (y.saturating_sub(r)..(y + r + 1).min(h)).any(|j| row[j * w + x]);
        }
    });
    out
}

/// The grid's sums over cells twice as wide: 2 x 2 nodes into one (the last one alone on an odd side).
fn pool(grid: &[Vec<[f32; 4]>], gw: usize, gh: usize, layers: usize) -> Vec<Vec<[f32; 4]>> {
    let (pw, ph) = (gw.div_ceil(2), gh.div_ceil(2));
    (0..ph)
        .into_par_iter()
        .map(|j| {
            let mut row = vec![[0f32; 4]; pw * layers];
            for jj in 2 * j..(2 * j + 2).min(gh) {
                for ii in 0..gw {
                    for l in 0..layers {
                        let n = grid[jj][ii * layers + l];
                        let o = &mut row[(ii / 2) * layers + l];
                        for q in 0..4 {
                            o[q] += n[q];
                        }
                    }
                }
            }
            row
        })
        .collect()
}

/// The grid's sums at row `v`, column `u` (in nodes, between two: the linear mix; outside: the
/// border's), layer `l`.
fn at(grid: &[Vec<[f32; 4]>], gw: usize, gh: usize, layers: usize, v: f32, u: f32, l: usize) -> [f32; 4] {
    let (v, u) = (v.clamp(0.0, (gh - 1) as f32), u.clamp(0.0, (gw - 1) as f32));
    let (j, i) = (v.floor() as usize, u.floor() as usize);
    let (tv, tu) = (v - j as f32, u - i as f32);
    let mut s = [0f32; 4];
    for (jj, wj) in [(j, 1.0 - tv), ((j + 1).min(gh - 1), tv)] {
        for (ii, wi) in [(i, 1.0 - tu), ((i + 1).min(gw - 1), tu)] {
            let n = grid[jj][ii * layers + l];
            for q in 0..4 {
                s[q] += wj * wi * n[q];
            }
        }
    }
    s
}

/// The grid blurred: in space by a normalised Gaussian whose sigma, with the linear splat and the
/// linear slice (a variance of 1/6 cell² each), makes one cell; in light by a Gaussian of peak 1
/// (each pixel weighs 1 at its own level, as in the layered filter) whose sigma, with the linear
/// splat, makes one layer.
fn blur_grid(grid: &mut [Vec<[f32; 4]>], gw: usize, gh: usize, layers: usize) {
    let kernel = |sigma: f32, peak: bool| -> Vec<f32> {
        let k: Vec<f32> = (-3i32..=3).map(|d| (-((d * d) as f32) / (2.0 * sigma * sigma)).exp()).collect();
        let s: f32 = k.iter().sum();
        if peak {
            k
        } else {
            k.iter().map(|v| v / s).collect()
        }
    };
    let ks = kernel((1.0f32 - 2.0 / 6.0).sqrt(), false);
    let kl = kernel((1.0f32 - 1.0 / 6.0).sqrt(), true);
    // along the light and along x, within each row
    grid.par_iter_mut().for_each(|row| {
        let mut t = vec![[0f32; 4]; gw * layers];
        for i in 0..gw {
            for l in 0..layers {
                let mut s = [0f32; 4];
                for (d, kv) in kl.iter().enumerate() {
                    let ll = l as isize + d as isize - 3;
                    if ll < 0 || ll >= layers as isize {
                        continue;
                    }
                    let n = row[i * layers + ll as usize];
                    for q in 0..4 {
                        s[q] += kv * n[q];
                    }
                }
                t[i * layers + l] = s;
            }
        }
        for i in 0..gw {
            for l in 0..layers {
                let mut s = [0f32; 4];
                for (d, kv) in ks.iter().enumerate() {
                    let ii = (i as isize + d as isize - 3).clamp(0, gw as isize - 1) as usize;
                    let n = t[ii * layers + l];
                    for q in 0..4 {
                        s[q] += kv * n[q];
                    }
                }
                row[i * layers + l] = s;
            }
        }
    });
    // along y
    let src: Vec<Vec<[f32; 4]>> = grid.to_vec();
    grid.par_iter_mut().enumerate().for_each(|(j, row)| {
        for (k, o) in row.iter_mut().enumerate() {
            let mut s = [0f32; 4];
            for (d, kv) in ks.iter().enumerate() {
                let jj = (j as isize + d as isize - 3).clamp(0, gh as isize - 1) as usize;
                let n = src[jj][k];
                for q in 0..4 {
                    s[q] += kv * n[q];
                }
            }
            *o = s;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(i: u64) -> f32 {
        let mix = |mut z: u64| {
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        let (a, b) = ((mix(2 * i + 1) >> 11) as f64 / (1u64 << 53) as f64, (mix(2 * i + 2) >> 11) as f64 / (1u64 << 53) as f64);
        ((-2.0 * a.max(1e-300).ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
    }

    /// A dark grey field on the left, a bright one on the right; the "network" gave the dark one
    /// 6 % too little red and blue (its green cast), the bright one right. After: the dark one's
    /// colours back within 1.5 % (the noise of the means), the bright one's untouched, also next to the edge.
    #[test]
    fn a_cast_in_the_dark_goes_without_crossing_the_edge() {
        let (w, h) = (256, 192);
        let rggb = |x: usize, y: usize| [[0, 1], [1, 2]][y & 1][x & 1];
        let truth = |x: usize| if x < w / 2 { [0.030f32, 0.036, 0.024] } else { [0.40f32, 0.45, 0.35] };
        let (a, b) = (2e-4f32, 4e-6f32);
        let values: Vec<f32> = (0..w * h)
            .map(|k| {
                let (x, y) = (k % w, k / w);
                let v = truth(x)[rggb(x, y)];
                v + (a * v + b).sqrt() * noise(k as u64)
            })
            .collect();
        let cast = |x: usize| if x < w / 2 { [0.94f32, 1.0, 0.94] } else { [1.0; 3] };
        let mut rgb: Vec<[f32; 3]> = (0..w * h).map(|k| std::array::from_fn(|c| truth(k % w)[c] * cast(k % w)[c])).collect();
        recalibrate(&mut rgb, &values, w, h, rggb, a, b, 0.98);
        for (x, want) in [(40, truth(0)), (w / 2 - 6, truth(0)), (w / 2 + 4, truth(w - 1)), (w - 40, truth(w - 1))] {
            let p = rgb[(h / 2) * w + x];
            for c in 0..3 {
                let e = (p[c] / want[c] - 1.0).abs();
                assert!(e < 0.015, "x {x} colour {c}: {} for {} ({:.1} %)", p[c], want[c], 100.0 * e);
            }
        }
    }

    /// A field so dark that a photosite's noise is as large as its light, the "network" 8 % short
    /// of red and blue: the cast goes (within 2 %) and the gain is even over the field (its
    /// deviation under 1 %: no blotch of the finest cell's noise, which alone would make 3 %).
    #[test]
    fn a_cast_in_the_deep_dark_goes_without_blotches() {
        let (w, h) = (512, 512);
        let rggb = |x: usize, y: usize| [[0, 1], [1, 2]][y & 1][x & 1];
        let truth = [0.0030f32, 0.0040, 0.0025];
        let (a, b) = (2e-4f32, 1e-5f32);
        let values: Vec<f32> = (0..w * h)
            .map(|k| {
                let v = truth[rggb(k % w, k / w)];
                v + (a * v + b).sqrt() * noise(k as u64 + 3)
            })
            .collect();
        let cast = [0.92f32, 1.0, 0.92];
        let mut rgb: Vec<[f32; 3]> = (0..w * h).map(|_| std::array::from_fn(|c| truth[c] * cast[c])).collect();
        recalibrate(&mut rgb, &values, w, h, rggb, a, b, 0.98);
        for c in [0, 2] {
            let r: Vec<f64> = rgb.iter().map(|p| (p[c] / truth[c]) as f64).collect();
            let mean = r.iter().sum::<f64>() / r.len() as f64;
            let dev = (r.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / r.len() as f64).sqrt();
            assert!((mean - 1.0).abs() < 0.02, "colour {c}: mean {mean:.4}");
            assert!(dev < 0.01, "colour {c}: deviation {:.2} %", 100.0 * dev);
        }
    }

    /// A field so dark that a photosite's noise is as large as its light, the "network" too bright
    /// as measured at ISO 12 800 (green 1.4, red 1.6, blue 1.8 times the light): every colour comes
    /// back to the mosaic's within 3 %, and the colour between them within 3 % (no blue left).
    #[test]
    fn a_network_too_bright_in_the_deep_dark_comes_back() {
        let (w, h) = (512, 512);
        let rggb = |x: usize, y: usize| [[0, 1], [1, 2]][y & 1][x & 1];
        let truth = [0.0030f32, 0.0040, 0.0025];
        let (a, b) = (2e-4f32, 1e-5f32);
        let values: Vec<f32> = (0..w * h)
            .map(|k| {
                let v = truth[rggb(k % w, k / w)];
                v + (a * v + b).sqrt() * noise(k as u64 + 11)
            })
            .collect();
        let lift = [1.6f32, 1.4, 1.8];
        let mut rgb: Vec<[f32; 3]> = (0..w * h).map(|_| std::array::from_fn(|c| truth[c] * lift[c])).collect();
        recalibrate(&mut rgb, &values, w, h, rggb, a, b, 0.98);
        let mean = |c: usize| rgb.iter().map(|p| (p[c] / truth[c]) as f64).sum::<f64>() / rgb.len() as f64;
        let m = [mean(0), mean(1), mean(2)];
        for (c, v) in m.iter().enumerate() {
            assert!((v - 1.0).abs() < 0.03, "colour {c}: {v:.4} of the light");
        }
        for c in [0, 2] {
            assert!((m[c] / m[1] - 1.0).abs() < 0.03, "colour {c} against green: {:.4}", m[c] / m[1]);
        }
    }

    /// A picture already right stays as it is (up to the noise of the means).
    #[test]
    fn a_right_picture_stays() {
        let (w, h) = (128, 128);
        let rggb = |x: usize, y: usize| [[0, 1], [1, 2]][y & 1][x & 1];
        let truth = |x: usize, y: usize| [0.02 + 0.3 * x as f32 / w as f32, 0.03 + 0.3 * y as f32 / h as f32, 0.05f32];
        let (a, b) = (1e-4f32, 1e-6f32);
        let values: Vec<f32> = (0..w * h)
            .map(|k| {
                let (x, y) = (k % w, k / w);
                let v = truth(x, y)[rggb(x, y)];
                v + (a * v + b).sqrt() * noise(k as u64 + 7)
            })
            .collect();
        let mut rgb: Vec<[f32; 3]> = (0..w * h).map(|k| truth(k % w, k / w)).collect();
        let changed = recalibrate(&mut rgb, &values, w, h, rggb, a, b, 0.98);
        assert!(changed.iter().all(|&c| c < 0.01), "{changed:?}");
    }
}
