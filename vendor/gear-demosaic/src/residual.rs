//! The `Residual` method, computed by tiles.
//!
//! Its base is published (the crate's documentation gives the sources): green − colour estimated
//! along the rows and along the columns by residual interpolation, the four half-lines leaving a
//! photosite mixed by how little that difference varies on their side, red and blue rebuilt from
//! the finished green by residual interpolation too.
//!
//! One thing is ours. Averaging green − colour along a half-line supposes that green and the
//! colour move together. Between two saturated colours they do not (from a red to a blue, red and
//! blue swing from one end to the other and green hardly moves), and at a photosite on such an
//! edge the average of its neighbours' differences is far from its own: dots along the edge. What
//! stays the same along a half-line, when a patch holds one or two materials, is green − slope ·
//! colour, the slope being that of green on the colour there, which the local fit of the residual
//! interpolation already measures. So that is what is averaged, with the slope of the photosite;
//! where the slope is 1 it is the published method. The fit cannot be believed everywhere (see
//! `fit_lines`): on a pattern too fine for the photosites of one colour, the slope goes back to 1.
//!
//! The noise, when it is known (`measure_noise`): a local fit divides by the variance of its
//! guide, and a guide that moves no more than its noise makes a slope out of that noise, which
//! then copies the noise of one colour into another. The variance of the noise is added under
//! the division (the fit of a ridge regression): where the picture holds nothing more than noise
//! the slope falls to 0, and each colour is interpolated from its own photosites.
//!
//! The tiles: a result depends on the mosaic 29 photosites around it at most (the two local fits
//! of the green, the mix of the half-lines, the two local fits of red and blue). So the mosaic is
//! cut in tiles of [`CORE`] photosites, each computed with [`PAD`] more around it and on its own
//! core: every plane of a tile stays in the processor's cache, the tiles share nothing and take
//! every core. Where a tile touches the mosaic's edge nothing is added: the windows are cut there
//! and the reads past the edge mirror by two photosites, exactly as on the whole mosaic.

use crate::{mirror, Bayer, Noise};
use rayon::prelude::*;

/// The side of a tile's core (photosites, even).
const CORE: usize = 256;
/// What is computed around a core and dropped (even, at least the 29 photosites a result depends on).
const PAD: usize = 30;

/// How far the half-lines are averaged (see `mix_half_lines` in the crate).
const REACH: usize = 3;

/// The mosaic demosaiced, tile by tile. `noise`: of red, green and blue, when it is known.
pub(crate) fn residual(cfa: &[f32], w: usize, h: usize, bayer: Bayer, noise: Option<[Noise; 3]>) -> Vec<[f32; 3]> {
    tiled(cfa, w, h, bayer, noise.unwrap_or_default(), CORE)
}

/// `core`: the side of a tile's core (the whole mosaic in one tile when it is larger).
fn tiled(cfa: &[f32], w: usize, h: usize, bayer: Bayer, noise: [Noise; 3], core: usize) -> Vec<[f32; 3]> {
    let (nx, ny) = (w.div_ceil(core), h.div_ceil(core));
    let done: Vec<Vec<[f32; 3]>> = (0..nx * ny)
        .into_par_iter()
        .map_init(Work::default, |s, t| {
            let (x0, y0) = ((t % nx) * core, (t / nx) * core);
            tile(cfa, w, h, bayer, noise, [x0, y0, core.min(w - x0), core.min(h - y0)], s)
        })
        .collect();
    let mut out = vec![[0f32; 3]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let ty = y / core;
        for tx in 0..nx {
            let cw = core.min(w - tx * core);
            row[tx * core..tx * core + cw].copy_from_slice(&done[ty * nx + tx][(y - ty * core) * cw..][..cw]);
        }
    });
    out
}

/// A thread's buffers, kept from one tile to the next.
#[derive(Default)]
struct Work {
    pool: Pool,
    win: Win,
}

/// Planes of a tile, handed out and taken back.
#[derive(Default)]
struct Pool(Vec<Vec<f32>>);

impl Pool {
    fn get(&mut self, n: usize) -> Vec<f32> {
        let mut v = self.0.pop().unwrap_or_default();
        v.clear();
        v.resize(n, 0.0);
        v
    }

    fn put(&mut self, v: Vec<f32>) {
        self.0.push(v);
    }
}

/// The buffers of [`windows`].
#[derive(Default)]
struct Win {
    ring: Vec<f64>,
    vals: Vec<f64>,
    acc: Vec<f64>,
    col: Vec<f64>,
    sum: Vec<f64>,
}

/// Sums over windows of 11 photosites along the line × the lines around (`all`: the 11 lines
/// j − 5..=j + 5; else the three lines j − 2, j, j + 2, those that carry the same colours), cut at
/// the edges, of `nq` quantities at once, line after line: only a few lines are held at a time.
///
/// `line(j, vals)` writes the `nq` quantities of line j (`u` values each, one quantity after the
/// other) and answers false when they are all zero; `emit(j, sums)` receives their sums around
/// each photosite of line j, laid out the same way.
fn windows(u: usize, v: usize, nq: usize, all: bool, w: &mut Win, mut line: impl FnMut(usize, &mut [f64]) -> bool, mut emit: impl FnMut(usize, &[f64])) {
    let ahead = if all { 5 } else { 2 };
    let (r, n) = (2 * ahead + 1, nq * u);
    for b in [&mut w.ring, &mut w.vals, &mut w.acc, &mut w.col, &mut w.sum] {
        b.clear();
    }
    w.ring.resize(r * n, 0.0);
    w.vals.resize(n, 0.0);
    w.acc.resize(u + 1, 0.0);
    w.col.resize(n, 0.0);
    w.sum.resize(n, 0.0);
    for jj in 0..v + ahead {
        // line jj enters (nothing past the last one), in the place of line jj − r
        let slot = (jj % r) * n;
        if all && jj >= r {
            for (c, s) in w.col.iter_mut().zip(&w.ring[slot..slot + n]) {
                *c -= s;
            }
        }
        if jj < v && line(jj, &mut w.vals) {
            for q in 0..nq {
                let s = &w.vals[q * u..(q + 1) * u];
                let mut a = 0f64;
                for (x, acc) in s.iter().zip(&mut w.acc[1..]) {
                    a += x;
                    *acc = a;
                }
                let o = &mut w.ring[slot + q * u..slot + (q + 1) * u];
                for (i, o) in o.iter_mut().enumerate() {
                    *o = w.acc[(i + 6).min(u)] - w.acc[i.saturating_sub(5)];
                }
            }
            if all {
                for (c, s) in w.col.iter_mut().zip(&w.ring[slot..slot + n]) {
                    *c += s;
                }
            }
        } else {
            w.ring[slot..slot + n].fill(0.0);
        }
        if jj < ahead {
            continue;
        }
        let j = jj - ahead;
        if all {
            emit(j, &w.col);
        } else {
            // lines j − 2, j, j + 2 (the last one just entered, zero past the edge)
            let at = |line: usize| (line % r) * n;
            w.sum.copy_from_slice(&w.ring[at(j)..at(j) + n]);
            for other in [j.checked_sub(2), Some(j + 2)].into_iter().flatten() {
                for (o, s) in w.sum.iter_mut().zip(&w.ring[at(other)..at(other) + n]) {
                    *o += s;
                }
            }
            emit(j, &w.sum);
        }
    }
}

/// How many of `lo..=hi` have parity `par`.
fn count(lo: usize, hi: usize, par: usize) -> usize {
    (hi + 2 - par) / 2 - (lo + 1 - par) / 2
}

/// Added to a variance under a division.
const TINY: f64 = 1e-9;

/// The product of the slopes of the two fits of a window (green on the colour, the colour on
/// green) from which the fit's slope is less and less believed, and from which it is not at all.
/// For a true relation the product is the squared correlation, 1 at most; a pattern too fine for
/// the photosites of one colour to follow gives more (1 / cos² of its frequency for a wave: 2 at a
/// period of 8 photosites).
const FOLD: (f64, f64) = (1.2, 2.0);

/// How many times the variance of the noise of green is added to the variance of green under the
/// division of the fit of red and blue on green (the bench's best: under it noise passes from
/// green into red and blue, over it the fine detail of colours goes).
const PLANE_NOISE: f64 = 4.0;

/// How much of the guide's variance its interpolation between its own photosites must keep for
/// the fit's slope to be believed: under the first value not at all, over the second fully. Near a
/// period of 4 photosites the interpolated guide is flat and the fit has nothing to hold on to.
const BAND: (f64, f64) = (0.05, 0.2);

/// The two local fits of the lines (`v` lines of `u`), green and the line's colour alternating
/// along each (green where (i + j) & 1 == `gp`): green as `a · colour + b` and the colour as
/// `a · green + b`, in every window of 11 photosites of the lines j − 2, j, j + 2, the fits of
/// the windows covering a photosite averaged. A fit sees its guide where the other colour is
/// measured, so interpolated there (`gf`, `cf`: green and the colour at every photosite, the
/// missing one the mean of its two neighbours on the line).
///
/// Out: `qg`, green predicted at every photosite, `qc`, the colour, and `slope`, the slope of
/// green on the colour that the mix of the half-lines may rely on: the fit's where the fit can be
/// believed, 1 (green and the colour move together: the usual assumption) where it cannot.
/// `nz`: the noise of green, of the colour of the even lines and of the odd ones.
/// Across an edge between two colours the fit is exact, and a slope far from 1 is the truth
/// (between a red and a blue, green hardly moves). On a pattern finer than the photosites of one
/// colour can follow, the interpolated guide is not the guide any more and the fit's slope means
/// nothing (too steep, or of the wrong sign): [`FOLD`] and [`BAND`] tell the two cases apart.
#[allow(clippy::too_many_arguments)]
fn fit_lines(raw: &[f32], gf: &[f32], cf: &[f32], u: usize, v: usize, gp: usize, nz: [Noise; 3], qg: &mut [f32], qc: &mut [f32], slope: &mut [f32], s: &mut Work) {
    let mut pl: [Vec<f32>; 5] = std::array::from_fn(|_| s.pool.get(u * v));
    let lines = |j: usize| 1 + (j >= 2) as usize + (j + 2 < v) as usize;
    windows(
        u,
        v,
        9,
        false,
        &mut s.win,
        |j, vals| {
            vals.fill(0.0);
            let (fg, row) = ((gp + j) & 1, j * u);
            // at the green photosites: the colour (interpolated) and green
            for i in (fg..u).step_by(2) {
                let (c, g) = (cf[row + i] as f64, raw[row + i] as f64);
                (vals[i], vals[u + i], vals[2 * u + i], vals[3 * u + i]) = (c, g, c * c, c * g);
            }
            // at the colour's: green (interpolated) and the colour
            for i in ((1 - fg)..u).step_by(2) {
                let (g, c) = (gf[row + i] as f64, raw[row + i] as f64);
                (vals[4 * u + i], vals[5 * u + i], vals[6 * u + i], vals[7 * u + i], vals[8 * u + i]) = (g, c, g * g, g * c, c * c);
            }
            true
        },
        |j, sums| {
            let (nl, fg) = (lines(j), (gp + j) & 1);
            for i in 0..u {
                let (lo, hi) = (i.saturating_sub(5), (i + 5).min(u - 1));
                let (ng, nc) = ((nl * count(lo, hi, fg)).max(1) as f64, (nl * count(lo, hi, 1 - fg)).max(1) as f64);
                let q = |k: usize| sums[k * u + i];
                // green on the colour: the means, the variance of the guide, the covariance
                let (mc, mg) = (q(0) / ng, q(1) / ng);
                let (vc_between, cov_g) = ((q(2) / ng - mc * mc).max(0.0), q(3) / ng - mc * mg);
                // the colour on green, and the variance of the colour where it is measured
                let (mg2, mc2) = (q(4) / nc, q(5) / nc);
                let (vg_between, cov_c, vc) = ((q(6) / nc - mg2 * mg2).max(0.0), q(7) / nc - mg2 * mc2, (q(8) / nc - mc2 * mc2).max(0.0));
                // a guide that moves no more than its noise tells nothing: the variance of its
                // noise added under the division, the slope falls to 0 there and the fit to the
                // mean (`nz`: the noise of green, of the colour of the even lines, of the odd ones)
                let (n_g, n_c) = (nz[0].variance(mg as f32) as f64, nz[1 + (j & 1)].variance(mc2 as f32) as f64);
                let (ag, ac) = (cov_g / (vc_between + n_c + TINY), cov_c / (vg_between + n_g + TINY));
                // how far the slope of green on the colour can be believed, and that slope: a
                // product above 1 is the fit too steep by its square root
                let product = (ag * ac).abs();
                let believed = (1.0 - ((product - FOLD.0) / (FOLD.1 - FOLD.0)).clamp(0.0, 1.0)) * (((vc_between + TINY) / (vc + TINY) - BAND.0) / (BAND.1 - BAND.0)).clamp(0.0, 1.0);
                let k = j * u + i;
                pl[0][k] = ag as f32;
                pl[1][k] = (mg - ag * mc) as f32;
                pl[2][k] = ac as f32;
                pl[3][k] = (mc2 - ac * mg2) as f32;
                pl[4][k] = (believed * ag / product.max(1.0).sqrt() + 1.0 - believed) as f32;
            }
        },
    );
    windows(
        u,
        v,
        5,
        false,
        &mut s.win,
        |j, vals| {
            for (q, p) in pl.iter().enumerate() {
                for (o, x) in vals[q * u..(q + 1) * u].iter_mut().zip(&p[j * u..(j + 1) * u]) {
                    *o = *x as f64;
                }
            }
            true
        },
        |j, sums| {
            let nl = lines(j);
            for i in 0..u {
                let (n, k) = ((nl * ((i + 5).min(u - 1) - i.saturating_sub(5) + 1)) as f64, j * u + i);
                qg[k] = ((sums[i] * cf[k] as f64 + sums[u + i]) / n) as f32;
                qc[k] = ((sums[2 * u + i] * gf[k] as f64 + sums[3 * u + i]) / n) as f32;
                slope[k] = (sums[4 * u + i] / n) as f32;
            }
        },
    );
    for p in pl {
        s.pool.put(p);
    }
}

/// The local fit of a colour measured at one photosite out of four (those of parities `at`) on
/// the green `g`, known everywhere: `a · green + b` in every window of 11 × 11, the fits of the
/// windows covering a photosite averaged. `q`: the colour predicted at every photosite. Where the
/// green moves no more than its noise `n_green` (times [`PLANE_NOISE`]), the slope falls to 0: the
/// colour is then interpolated from its own photosites, and the noise of green stays out of it.
#[allow(clippy::too_many_arguments)]
fn fit_plane(g: &[f32], raw: &[f32], u: usize, v: usize, at: (usize, usize), n_green: Noise, q: &mut [f32], s: &mut Work) {
    let (px, py) = at;
    let (mut a, mut b) = (s.pool.get(u * v), s.pool.get(u * v));
    let lines = |j: usize| (j.saturating_sub(5), (j + 5).min(v - 1));
    windows(
        u,
        v,
        4,
        true,
        &mut s.win,
        |j, vals| {
            if j & 1 != py {
                return false;
            }
            vals.fill(0.0);
            for i in (px..u).step_by(2) {
                let (gi, c) = (g[j * u + i] as f64, raw[j * u + i] as f64);
                (vals[i], vals[u + i], vals[2 * u + i], vals[3 * u + i]) = (gi, c, gi * gi, gi * c);
            }
            true
        },
        |j, sums| {
            let nl = count(lines(j).0, lines(j).1, py);
            for i in 0..u {
                let n = (nl * count(i.saturating_sub(5), (i + 5).min(u - 1), px)).max(1) as f64;
                let (mg, mc) = (sums[i] / n, sums[u + i] / n);
                let slope = (sums[3 * u + i] / n - mg * mc) / ((sums[2 * u + i] / n - mg * mg).max(0.0) + PLANE_NOISE * n_green.variance(mg as f32) as f64 + TINY);
                a[j * u + i] = slope as f32;
                b[j * u + i] = (mc - slope * mg) as f32;
            }
        },
    );
    windows(
        u,
        v,
        2,
        true,
        &mut s.win,
        |j, vals| {
            for i in 0..u {
                vals[i] = a[j * u + i] as f64;
                vals[u + i] = b[j * u + i] as f64;
            }
            true
        },
        |j, sums| {
            let nl = lines(j).1 - lines(j).0 + 1;
            for i in 0..u {
                let n = (nl * ((i + 5).min(u - 1) - i.saturating_sub(5) + 1)) as f64;
                q[j * u + i] = ((sums[i] * g[j * u + i] as f64 + sums[u + i]) / n) as f32;
            }
        },
    );
    s.pool.put(a);
    s.pool.put(b);
}

/// Green − colour along each line, at every photosite, by residual interpolation: along a line,
/// green and the line's colour alternate; each is predicted at the other's sites by a local fit
/// whose guide is the other one ([`fit_lines`]), and the residue of that prediction (measured −
/// predicted, at the measured sites) is interpolated. Green where (i + j) & 1 == `gp`. `slope`:
/// see [`fit_lines`].
#[allow(clippy::too_many_arguments)]
fn diff_lines(raw: &[f32], u: usize, v: usize, gp: usize, nz: [Noise; 3], out: &mut [f32], slope: &mut [f32], s: &mut Work) {
    // the mean of the two neighbours on the line (of the other colour than the site's)
    let between = |a: &[f32], i: usize| 0.5 * (a[if i == 0 { 1 } else { i - 1 }] + a[if i + 1 == u { i - 1 } else { i + 1 }]);
    // both colours of the line everywhere, the missing one as the neighbours' mean
    let (mut gf, mut cf) = (s.pool.get(u * v), s.pool.get(u * v));
    for j in 0..v {
        let r = &raw[j * u..(j + 1) * u];
        for i in 0..u {
            let (own, other) = (r[i], between(r, i));
            (gf[j * u + i], cf[j * u + i]) = if (i + j) & 1 == gp { (own, other) } else { (other, own) };
        }
    }
    // green predicted from the colour, the colour from green
    let (mut qg, mut qc) = (s.pool.get(u * v), s.pool.get(u * v));
    fit_lines(raw, &gf, &cf, u, v, gp, nz, &mut qg, &mut qc, slope, s);
    // what the predictions miss, where it is measured
    let mut res = gf;
    for j in 0..v {
        for i in 0..u {
            let k = j * u + i;
            res[k] = raw[k] - if (i + j) & 1 == gp { qg[k] } else { qc[k] };
        }
    }
    for j in 0..v {
        let r = &res[j * u..(j + 1) * u];
        for i in 0..u {
            let k = j * u + i;
            // the other colour here: its prediction + its residue from the two neighbours
            out[k] = if (i + j) & 1 == gp { raw[k] - (qc[k] + between(r, i)) } else { qg[k] + between(r, i) - raw[k] };
        }
    }
    for p in [res, cf, qg, qc] {
        s.pool.put(p);
    }
}

/// The core `[x0, y0, width, height]` of the mosaic demosaiced: `width × height` RGB pixels.
fn tile(cfa: &[f32], w: usize, h: usize, bayer: Bayer, noise: [Noise; 3], core: [usize; 4], s: &mut Work) -> Vec<[f32; 3]> {
    let [x0, y0, cw, ch] = core;
    // the tile: the core and what its results depend on, inside the mosaic (its origin stays even:
    // the pattern is the mosaic's)
    let (tx0, ty0) = (x0.saturating_sub(PAD), y0.saturating_sub(PAD));
    let (tw, th) = ((x0 + cw + PAD).min(w) - tx0, (y0 + ch + PAD).min(h) - ty0);
    let n = tw * th;
    let mut raw = s.pool.get(n);
    for (y, row) in raw.chunks_exact_mut(tw).enumerate() {
        row.copy_from_slice(&cfa[(ty0 + y) * w + tx0..][..tw]);
    }
    let gp = (bayer.0[0] != 1) as usize;
    let green = |x: usize, y: usize| (x + y) & 1 == gp;
    let idx = |x: i64, y: i64| mirror(y, th) * tw + mirror(x, tw);

    // 1. green − colour along the rows, then along the columns (the tile turned), and the slope of
    // green on the colour along each
    let (mut dh, mut ah) = (s.pool.get(n), s.pool.get(n));
    // the noise of green, and of the colour of the even and odd rows, then columns
    let line_colour = |x: usize, y: usize, dx: usize, dy: usize| if bayer.color(x, y) == 1 { bayer.color(x + dx, y + dy) } else { bayer.color(x, y) };
    let nz_rows = [noise[1], noise[line_colour(0, 0, 1, 0)], noise[line_colour(0, 1, 1, 0)]];
    let nz_cols = [noise[1], noise[line_colour(0, 0, 0, 1)], noise[line_colour(1, 0, 0, 1)]];
    diff_lines(&raw, tw, th, gp, nz_rows, &mut dh, &mut ah, s);
    let (mut turned, mut dt, mut at, mut av) = (s.pool.get(n), s.pool.get(n), s.pool.get(n), s.pool.get(n));
    for y in 0..th {
        for x in 0..tw {
            turned[x * th + y] = raw[y * tw + x];
        }
    }
    diff_lines(&turned, th, tw, gp, nz_cols, &mut dt, &mut at, s);
    let mut dv = turned;
    for y in 0..th {
        for x in 0..tw {
            dv[y * tw + x] = dt[x * th + y];
            av[y * tw + x] = at[x * th + y];
        }
    }
    s.pool.put(at);

    // 2. how much those differences vary along their line, and its sums over 5 × 5
    let (mut gh, mut gv) = (dt, s.pool.get(n));
    for y in 0..th as i64 {
        for x in 0..tw as i64 {
            gh[idx(x, y)] = (dh[idx(x - 1, y)] - dh[idx(x + 1, y)]).abs();
            gv[idx(x, y)] = (dv[idx(x, y - 1)] - dv[idx(x, y + 1)]).abs();
        }
    }
    let (mut bh, mut bv, mut tmp) = (s.pool.get(n), s.pool.get(n), s.pool.get(n));
    for (src, dst) in [(&gh, &mut bh), (&gv, &mut bv)] {
        if tw < 5 || th < 5 {
            continue;
        }
        for y in 0..th {
            let (r, t) = (&src[y * tw..(y + 1) * tw], &mut tmp[y * tw..(y + 1) * tw]);
            for x in 2..tw - 2 {
                t[x] = r[x - 2] + r[x - 1] + r[x] + r[x + 1] + r[x + 2];
            }
        }
        for y in 2..th - 2 {
            for x in 2..tw - 2 {
                let k = y * tw + x;
                dst[k] = tmp[k - 2 * tw] + tmp[k - tw] + tmp[k] + tmp[k + tw] + tmp[k + 2 * tw];
            }
        }
    }

    // 3. green at the colour sites. Along a half-line, what stays the same is green − slope ·
    // colour (the difference green − colour where the slope is 1): it is averaged over the first
    // photosites of each of the four half-lines, with the slope of the site, and the four are
    // mixed, each by how little the difference varies on its side (summed over the 5 × 5 there)
    let mut g = tmp;
    for y in 0..th {
        for x in 0..tw {
            let k = y * tw + x;
            if green(x, y) {
                g[k] = raw[k];
                continue;
            }
            // of the half-line's photosite `a` steps away (at `at`): green − slope · colour there,
            // + slope · the colour here − the colour here (the site's own difference when a is 0)
            let term = |d: &[f32], sl: f32, at: usize, a: usize| (1.0 - sl) * (raw[at] - raw[k]) + if a & 1 == 1 { sl * d[at] } else { d[at] };
            // up, down, left, right: (variation, green − colour here as that half-line gives it)
            let sides: [(f32, f32); 4] = if x >= 4 && y >= 4 && x + 4 < tw && y + 4 < th {
                let mean = |d: &[f32], sl: f32, step: isize| (0..REACH).map(|a| term(d, sl, (k as isize + a as isize * step) as usize, a)).sum::<f32>() / REACH as f32;
                let t = tw as isize;
                [(bv[k - 2 * tw], mean(&dv, av[k], -t)), (bv[k + 2 * tw], mean(&dv, av[k], t)), (bh[k - 2], mean(&dh, ah[k], -1)), (bh[k + 2], mean(&dh, ah[k], 1))]
            } else {
                // near the mosaic's edge: the same, read through the mirror
                let (x, y) = (x as i64, y as i64);
                [(0i64, -1i64), (0, 1), (-1, 0), (1, 0)].map(|(sx, sy)| {
                    let (d, sl, grad) = if sx == 0 { (&dv, av[k], &gv) } else { (&dh, ah[k], &gh) };
                    let (mut var, mut mean) = (0f32, 0f32);
                    for a in 0..5i64 {
                        if a < REACH as i64 {
                            mean += term(d, sl, idx(x + sx * a, y + sy * a), a as usize);
                        }
                        for b in -2..=2i64 {
                            var += grad[idx(x + sx * a + sy * b, y + sy * a + sx * b)];
                        }
                    }
                    (var, mean / REACH as f32)
                })
            };
            let (mut sum, mut wsum) = (0f32, 0f32);
            for (var, mean) in sides {
                let wgt = 1.0 / (var * var + 1e-10);
                sum += wgt * mean;
                wsum += wgt;
            }
            g[k] = raw[k] + sum / wsum;
        }
    }
    for p in [dh, dv, gh, gv, bh, bv, ah, av] {
        s.pool.put(p);
    }

    // 4. red and blue from the green: each predicted everywhere from the green by a local fit, the
    // residue of that prediction at its own sites interpolated between them along the edges (of
    // two opposite pairs of neighbours, the pair across which the residue and the green change
    // less counts more)
    let (cx0, cy0) = (x0 - tx0, y0 - ty0);
    let mut out = vec![[0f32; 3]; cw * ch];
    for (o, row) in out.chunks_exact_mut(cw).zip(g.chunks_exact(tw).skip(cy0)) {
        for (o, g) in o.iter_mut().zip(&row[cx0..]) {
            o[1] = *g;
        }
    }
    let (mut q, mut res) = (s.pool.get(n), s.pool.get(n));
    // the core and the two photosites around it that its residues are mixed from
    let (xs, ys) = (cx0.saturating_sub(2)..(cx0 + cw + 2).min(tw), cy0.saturating_sub(2)..(cy0 + ch + 2).min(th));
    for c in [0usize, 2] {
        let at = bayer.0.iter().position(|k| *k as usize == c).unwrap();
        let (px, py) = (at & 1, at >> 1);
        fit_plane(&g, &raw, tw, th, (px, py), noise[1], &mut q, s);
        let pair_mix = |res: &[f32], x: usize, y: usize, a: [(i64, i64); 2], b: [(i64, i64); 2]| {
            let (x, y) = (x as i64, y as i64);
            let gc = g[idx(x, y)];
            let side = |p: [(i64, i64); 2]| {
                let (k0, k1) = (idx(x + p[0].0, y + p[0].1), idx(x + p[1].0, y + p[1].1));
                let d = (res[k0] - res[k1]).abs() + (2.0 * gc - g[k0] - g[k1]).abs();
                (0.5 * (res[k0] + res[k1]), 1.0 / (d * d + 1e-10))
            };
            let ((ea, wa), (eb, wb)) = (side(a), side(b));
            (wa * ea + wb * eb) / (wa + wb)
        };
        // the residue where the colour is measured (every site the mirror can reach)
        for y in (py..th).step_by(2) {
            for x in (px..tw).step_by(2) {
                res[y * tw + x] = raw[y * tw + x] - q[y * tw + x];
            }
        }
        // at the sites of the other colour: the two diagonals. Wider than the core by what the
        // green sites of the core read
        for y in ys.clone().filter(|y| y & 1 != py) {
            for x in xs.clone().filter(|x| x & 1 != px) {
                res[y * tw + x] = pair_mix(&res, x, y, [(-1, -1), (1, 1)], [(1, -1), (-1, 1)]);
            }
        }
        // at the green sites: left / right against above / below (one pair measured, the other
        // from the diagonals)
        for y in cy0..cy0 + ch {
            for x in cx0..cx0 + cw {
                let k = y * tw + x;
                let r = if green(x, y) { pair_mix(&res, x, y, [(-1, 0), (1, 0)], [(0, -1), (0, 1)]) } else { res[k] };
                out[(y - cy0) * cw + x - cx0][c] = q[k] + r;
            }
        }
    }
    for p in [raw, g, q, res] {
        s.pool.put(p);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture with edges, textures and flat areas, the same at every run.
    fn picture(w: usize, h: usize) -> Vec<f32> {
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                let wave = 0.5 + 0.5 * ((x * 0.31).sin() * (y * 0.17).cos());
                let step = if (x as usize / 37 + y as usize / 29) % 2 == 0 { 0.15 } else { 0.7 };
                let grain = ((i as u32).wrapping_mul(2654435761) >> 20) as f32 / 4096.0;
                (0.5 * wave + 0.4 * step + 0.1 * grain) * [0.9, 1.0, 0.6][Bayer::RGGB.color(i % w, i / w)]
            })
            .collect()
    }

    fn mosaic_of(img: &[[f32; 3]], w: usize, b: Bayer) -> Vec<f32> {
        img.iter().enumerate().map(|(i, p)| p[b.color(i % w, i / w)]).collect()
    }

    /// Speed on 24 megapixels, for several sizes of tile (cargo test --release speed -- --ignored --nocapture).
    #[test]
    #[ignore = "a measure, not a check"]
    fn speed() {
        let (w, h) = (6000, 4000);
        let cfa = picture(w, h);
        for core in [128, 192, 256, 384, 512] {
            let t = std::time::Instant::now();
            let out = tiled(&cfa, w, h, Bayer::RGGB, [Noise::default(); 3], core);
            let dt = t.elapsed().as_secs_f64();
            eprintln!("core {core}: {:.2} s, {:.1} Mpx/s ({})", dt, (w * h) as f64 / 1e6 / dt, out[w * h / 2][1]);
        }
    }

    /// Cut in tiles or computed in one piece, the same image: no seam between the tiles.
    #[test]
    fn tiles_leave_no_seam() {
        let (w, h) = (150, 134);
        let cfa = picture(w, h);
        for b in [Bayer::RGGB, Bayer::GRBG] {
            let whole = tiled(&cfa, w, h, b, [Noise::default(); 3], usize::MAX / 4);
            for core in [32, 64] {
                let cut = tiled(&cfa, w, h, b, [Noise::default(); 3], core);
                for (k, (p, q)) in whole.iter().zip(&cut).enumerate() {
                    for c in 0..3 {
                        assert!((p[c] - q[c]).abs() < 2e-5, "{b:?} core {core} ({}, {}) c{c}: {} / {}", k % w, k / w, p[c], q[c]);
                    }
                }
            }
        }
    }

    /// Across a slanted edge between a red and a blue, green hardly moves while red and blue swing
    /// from one end to the other: the green found must stay between the two greens (the difference
    /// green − colour averaged along the half-lines put it far outside, as dots along the edge).
    #[test]
    fn green_holds_between_saturated_colours() {
        let (w, h) = (64usize, 64usize);
        let (red, blue) = ([0.79f32, 0.015, 0.006], [0.006f32, 0.029, 0.79]);
        for angle in [20f32, 30.0, 45.0, 70.0] {
            let (nx, ny) = (angle.to_radians().cos(), angle.to_radians().sin());
            // each pixel: the share of its 4 × 4 samples past the edge
            let truth: Vec<[f32; 3]> = (0..w * h)
                .map(|i| {
                    let past = (0..16).filter(|k| ((i % w) as f32 + (k % 4) as f32 * 0.25 - 31.875) * nx + ((i / w) as f32 + (k / 4) as f32 * 0.25 - 31.875) * ny > 0.0).count() as f32 / 16.0;
                    [0, 1, 2].map(|c| red[c] + (blue[c] - red[c]) * past)
                })
                .collect();
            for b in [Bayer::RGGB, Bayer::GBRG] {
                let out = residual(&mosaic_of(&truth, w, b), w, h, b, None);
                for y in 12..h - 12 {
                    for x in 12..w - 12 {
                        let (found, true_g) = (out[y * w + x][1], truth[y * w + x][1]);
                        assert!((found - true_g).abs() < 0.008, "{angle}° {b:?} ({x}, {y}): green {found}, {true_g} expected");
                    }
                }
            }
        }
    }

    /// A flat grey under noise: with the noise known, red and blue where they are not measured
    /// take much less of it (the noise of green is not copied into them), and a clean picture is
    /// left as it is.
    #[test]
    fn known_noise_is_not_copied() {
        let (w, h) = (128usize, 128usize);
        // a standard normal value, the same at every run
        let gauss = |i: u64| {
            let mix = |mut z: u64| {
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^ (z >> 31)
            };
            let (a, b) = (mix(2 * i + 1), mix(mix(2 * i + 1).wrapping_add(0x9e3779b97f4a7c15)));
            let (a, b) = ((a >> 11) as f64 / (1u64 << 53) as f64, (b >> 11) as f64 / (1u64 << 53) as f64);
            ((-2.0 * a.max(1e-300).ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
        };
        let noise = [Noise { gain: 0.0, floor: 4e-4 }; 3];
        let cfa: Vec<f32> = (0..w * h).map(|i| 0.4 + 0.02 * gauss(i as u64)).collect();
        // the variance of red where it is not measured
        let red_spread = |out: &[[f32; 3]]| {
            let v: Vec<f64> = (16..h - 16).flat_map(|y| (16..w - 16).map(move |x| (x, y))).filter(|(x, y)| Bayer::RGGB.color(*x, *y) != 0).map(|(x, y)| out[y * w + x][0] as f64).collect();
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64
        };
        let (blind, knowing) = (red_spread(&residual(&cfa, w, h, Bayer::RGGB, None)), red_spread(&residual(&cfa, w, h, Bayer::RGGB, Some(noise))));
        assert!(knowing < 0.75 * blind, "variance of the red found: {knowing} knowing the noise, {blind} without");
        let clean = picture(w, h);
        let (a, b) = (residual(&clean, w, h, Bayer::RGGB, None), residual(&clean, w, h, Bayer::RGGB, Some([Noise::default(); 3])));
        assert!(a == b, "no noise given and a noise of 0 must give the same image");
    }

    /// A grey wave finer than what the photosites of one colour can follow along the rows, and
    /// close to it along the columns: there the local fits are wrong (too steep), and green must
    /// still come out as the wave, from the difference green − colour.
    #[test]
    fn fine_grey_detail_holds() {
        let (w, h) = (96usize, 96usize);
        let pi = std::f32::consts::PI;
        for (fx, fy) in [(0.3f32, 0.1f32), (0.6, 0.1), (0.45, 0.3), (0.1, 0.45)] {
            let truth: Vec<f32> = (0..w * h).map(|i| 0.4 + 0.3 * ((i % w) as f32 * fx * pi + (i / w) as f32 * fy * pi).cos()).collect();
            let out = residual(&truth, w, h, Bayer::RGGB, None);
            let (mut sum, mut n) = (0f64, 0f64);
            for y in 30..66 {
                for x in 30..66 {
                    if Bayer::RGGB.color(x, y) != 1 {
                        sum += ((out[y * w + x][1] - truth[y * w + x]) as f64).powi(2);
                        n += 1.0;
                    }
                }
            }
            let rms = (sum / n).sqrt();
            assert!(rms < 0.01, "wave {fx} π, {fy} π: green off by {rms} (rms) at the colour sites");
        }
    }
}
