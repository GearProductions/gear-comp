//! Development of a camera mosaic handed over by a format plugin: sensor samples → linear
//! RGBA float, in one pass.
//!
//! The same pass as the viewer's (its `raw/develop.rs`, ported: same arithmetic, same order),
//! so a clip looks the same in both applications. The image is cut in bands of rows on the
//! rayon pool; each band puts the samples it needs (black level, scale) into a small float
//! scratch that stays in the processor's cache, demosaics from there, applies the colour
//! matrix and writes its rows of the picture. Nothing image-sized is allocated but the picture.
//!
//! - One red, two greens, one blue per 2x2 (red and blue on a diagonal): gradient-corrected
//!   bilinear interpolation over 5x5 samples (Malvar, He and Cutler, 2004), computed on the four
//!   sub-planes so every stencil reads contiguous memory; or the plugin's own linear 5x5 filters
//!   per site ([`Job::kernels`]), the same way.
//! - Any other 2x2 arrangement: a distance-weighted average of each colour over 5x5 (soft, but
//!   right).
//!
//! Highlights: see [`Job::to_rgb3`].
//!
//! A reduced picture (the engine's levels 1 and up) needs no demosaic: every block of samples
//! holds each colour ([`Job::run_reduced`]).

use rayon::prelude::*;
use std::cell::RefCell;

/// A rectangle of sensor samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Area {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

/// A kind of sensor sample (integers, floats, or codes read through a table).
pub trait Sample: Copy + Send + Sync + 'static {
    /// What turning a sample into a value needs (`()` for plain numbers).
    type Ctx: Sync + ?Sized;
    fn f(self, ctx: &Self::Ctx) -> f32;
}
impl Sample for u16 {
    type Ctx = ();
    #[inline(always)]
    fn f(self, _: &()) -> f32 {
        self as f32
    }
}
impl Sample for f32 {
    type Ctx = ();
    #[inline(always)]
    fn f(self, _: &()) -> f32 {
        self
    }
}
/// A 16-bit code whose value is looked up (log or companded sensor codes).
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Coded(pub u16);
impl Sample for Coded {
    type Ctx = [f32; 65536];
    #[inline(always)]
    fn f(self, lut: &[f32; 65536]) -> f32 {
        lut[self.0 as usize]
    }
}

/// Linear 5x5 filters: per 2x2 site (`(y % 2) * 2 + x % 2`, absolute position), per output
/// plane (R, G, B), 25 taps row-major around the site.
pub type Kernels = [[[f32; 25]; 3]; 4];

/// Everything the pass needs.
pub struct Job<'a, T: Sample> {
    pub data: &'a [T],
    /// Sample → value context (`&()` for plain numbers, the table for [`Coded`]).
    pub ctx: &'a T::Ctx,
    /// Samples per row.
    pub row_len: usize,
    /// Colour plane (0 red, 1 green, 2 blue) of each 2x2 site, `plane[(y % 2) * 2 + x % 2]`.
    pub plane: [u8; 4],
    /// Samples holding picture (demosaic neighbours are taken from here only).
    pub active: Area,
    /// Samples to output (inside `active`).
    pub crop: Area,
    /// Black level and multiplier per 2x2 site: value = (sample - black) x scale.
    pub black: [f32; 4],
    pub scale: [f32; 4],
    /// Value each plane reaches when the sensor clips, for the highlights.
    pub sat: [f32; 3],
    /// Planes → the output's primaries.
    pub matrix: [[f32; 3]; 3],
    /// The plugin's filters instead of the built-in interpolation.
    pub kernels: Option<&'a Kernels>,
    /// Factor on values below zero after the demosaic and the highlight blend (1 keeps them).
    pub below_black: f32,
}

/// How a reduced picture is made without a demosaic ([`Job::run_reduced`]). A block is
/// `1 << level` samples a side, aligned on the mosaic's origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduce {
    /// `data` is the full mosaic: each plane of a block is the mean of its sites' samples there.
    Bin { level: u32 },
    /// `data` is what a plugin gives at a reduced size: `width` x `height` cells of four samples
    /// (the 2x2 sites, in `plane` order), one cell per block.
    Sites { width: usize, height: usize, level: u32 },
}

/// `v` brought into `lo .. lo + n` by an even distance, so the sample has the same colour.
#[inline(always)]
fn into_even(v: usize, lo: usize, n: usize) -> usize {
    let hi = lo + n;
    let v = if v < lo { v + 2 * (lo - v).div_ceil(2) } else { v };
    let v = if v >= hi { v - 2 * ((v - hi) / 2 + 1).min(v / 2) } else { v };
    v.clamp(lo, hi.max(lo + 1) - 1)
}

/// One tap of a site's filter on the quad planes (R, Gr, Gb, B): plane, quad offsets, weight per
/// output plane.
#[derive(Clone, Copy)]
struct Tap {
    plane: usize,
    qy: isize,
    qx: isize,
    w: [f32; 3],
}

/// The non-zero taps of each site of a quad grid starting on a red site at absolute (gy0, gx0).
fn quad_taps(k: &Kernels, gy0: usize, gx0: usize) -> [Vec<Tap>; 4] {
    std::array::from_fn(|s| {
        let (sy, sx) = ((s / 2) as isize, (s % 2) as isize);
        let f = &k[((gy0 + s / 2) % 2) * 2 + (gx0 + s % 2) % 2];
        let mut v = Vec::new();
        for dy in -2..=2isize {
            for dx in -2..=2isize {
                let i = ((dy + 2) * 5 + dx + 2) as usize;
                let w = [f[0][i], f[1][i], f[2][i]];
                if w.iter().all(|&x| x == 0.0) {
                    continue;
                }
                let (my, mx) = (sy + dy, sx + dx);
                v.push(Tap { plane: (my.rem_euclid(2) * 2 + mx.rem_euclid(2)) as usize, qy: my.div_euclid(2), qx: mx.div_euclid(2), w });
            }
        }
        v
    })
}

/// Developed pixels: RGBA float, rows packed, alpha 1.
pub struct Developed {
    pub rgba: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

/// The picture's memory, shared by the bands: each writes its own rows only.
#[derive(Clone, Copy)]
struct Rows(*mut f32);
// SAFETY: the bands write disjoint rows of a buffer that outlives them (`par_iter` returns
// before the buffer is used again).
unsafe impl Send for Rows {}
unsafe impl Sync for Rows {}
impl Rows {
    /// Row `y` of a picture `w` pixels wide.
    ///
    /// # Safety
    /// `y` is inside the picture, and no other thread writes this row.
    #[inline]
    unsafe fn row<'a>(self, y: usize, w: usize) -> &'a mut [f32] {
        // SAFETY: the caller's guarantee; the buffer holds `w * 4` floats per row.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(y * w * 4), w * 4) }
    }
}

/// RGB triples → one RGBA row (alpha 1).
#[inline(always)]
fn put_row(out: &mut [f32], rgb: &[f32]) {
    for (o, p) in out.chunks_exact_mut(4).zip(rgb.chunks_exact(3)) {
        o[0] = p[0];
        o[1] = p[1];
        o[2] = p[2];
        o[3] = 1.0;
    }
}

thread_local! {
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Runs `f` with a thread-local float scratch of at least `len` (contents unspecified).
fn with_scratch<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() < len {
            s.resize(len, 0.0);
        }
        f(&mut s[..len])
    })
}

/// Mirror index into 0..n (a sample at -k is the one at +k).
#[inline(always)]
fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    let i = if i < 0 { -i } else { i };
    let i = if i >= n { 2 * (n - 1) - i } else { i };
    i.clamp(0, n - 1) as usize
}

impl<T: Sample> Job<'_, T> {
    /// Planes → output colour, with the highlights: as green nears its clip point (the first
    /// channel to clip once balanced), the pixel is blended to neutral at the level of its
    /// brightest channel, so blown highlights turn white instead of green, yellow or magenta.
    /// Values above 1 are kept; nothing below 90 % of green's clip is touched.
    #[inline(always)]
    fn to_rgb3(&self, mut r: f32, mut g: f32, mut b: f32) -> [f32; 3] {
        let k = ((g / self.sat[1] - 0.9) * 10.0).clamp(0.0, 1.0);
        if k > 0.0 {
            let m = r.max(g).max(b);
            r += k * (m - r);
            g += k * (m - g);
            b += k * (m - b);
        }
        if self.below_black != 1.0 {
            let nb = self.below_black;
            r = r.max(0.0) + r.min(0.0) * nb;
            g = g.max(0.0) + g.min(0.0) * nb;
            b = b.max(0.0) + b.min(0.0) * nb;
        }
        let m = &self.matrix;
        [m[0][0] * r + m[0][1] * g + m[0][2] * b, m[1][0] * r + m[1][1] * g + m[1][2] * b, m[2][0] * r + m[2][1] * g + m[2][2] * b]
    }

    fn alloc(w: usize, h: usize) -> Developed {
        Developed { rgba: vec![0.0; w * h * 4], width: w, height: h }
    }

    pub fn run(&self) -> Developed {
        if is_bayer(&self.plane) {
            self.bayer()
        } else {
            self.generic_cfa()
        }
    }

    /// A reduced picture, one pixel per block of the mosaic, over the blocks that cover `crop`:
    /// levels per site, the sites of a plane averaged, then highlights and matrix as the full
    /// picture has them. No demosaic: a block holds every colour. (`kernels` is not used.)
    pub fn run_reduced(&self, how: Reduce) -> Developed {
        let level = match how {
            Reduce::Bin { level } | Reduce::Sites { level, .. } => level.clamp(1, 15),
        };
        let block = 1usize << level;
        // the grid of blocks
        let (gw, gh) = match how {
            Reduce::Bin { .. } => (self.row_len.div_ceil(block), (self.data.len() / self.row_len.max(1)).div_ceil(block)),
            Reduce::Sites { width, height, .. } => (width, height.min(self.data.len() / (width.max(1) * 4))),
        };
        let c = self.crop;
        let (x0, y0) = ((c.x >> level).min(gw), (c.y >> level).min(gh));
        let (x1, y1) = ((c.x + c.w).div_ceil(block).min(gw), (c.y + c.h).div_ceil(block).min(gh));
        let (w, h) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        let mut out = Self::alloc(w, h);
        if w == 0 || h == 0 {
            return out;
        }
        // one over the number of sites of each plane in a block
        let mut count = [0f32; 3];
        for &p in &self.plane {
            count[p as usize] += 1.0;
        }
        let inv = count.map(|n| if n > 0.0 { 1.0 / n } else { 0.0 });
        let a = self.active;
        // a site's samples along one side of a block
        let side = block / 2;
        let norm = 1.0 / (side * side) as f32;
        let rows = self.data.len() / self.row_len.max(1);
        out.rgba.par_chunks_mut(w * 4).enumerate().for_each(|(oy, row)| {
            let cy = y0 + oy;
            for (ox, px) in row.chunks_exact_mut(4).enumerate() {
                let cx = x0 + ox;
                let mut acc = [0f32; 3];
                for s in 0..4 {
                    let v = match how {
                        Reduce::Sites { width, .. } => self.data[(cy * width + cx) * 4 + s].f(self.ctx),
                        Reduce::Bin { .. } => {
                            // samples outside the active area are taken from inside it
                            let mut sum = 0f32;
                            for j in 0..side {
                                let y = into_even(cy * block + s / 2 + 2 * j, a.y, a.h).min(rows - 1);
                                let r = &self.data[y * self.row_len..(y + 1) * self.row_len];
                                for i in 0..side {
                                    sum += r[into_even(cx * block + s % 2 + 2 * i, a.x, a.w).min(self.row_len - 1)].f(self.ctx);
                                }
                            }
                            sum * norm
                        }
                    };
                    acc[self.plane[s] as usize] += (v - self.black[s]) * self.scale[s];
                }
                let p = self.to_rgb3(acc[0] * inv[0], acc[1] * inv[1], acc[2] * inv[2]);
                px[..3].copy_from_slice(&p);
                px[3] = 1.0;
            }
        });
        out
    }

    // ------------------------------------------------- red and blue on a diagonal, 5x5 filters

    fn bayer(&self) -> Developed {
        let (a, c) = (self.active, self.crop);
        let mut out = Self::alloc(c.w, c.h);
        if c.w == 0 || c.h == 0 || a.w < 3 || a.h < 3 {
            return out;
        }
        // a grid of 2x2 quads that starts on a red site, so every quad is R Gr / Gb B, and
        // covers the output (it may start one sample before it)
        let ri = self.plane.iter().position(|&p| p == 0).unwrap();
        let (ry, rx) = (ri / 2, ri % 2);
        let gx0 = c.x as isize - ((c.x + 2 - rx) % 2) as isize;
        let gy0 = c.y as isize - ((c.y + 2 - ry) % 2) as isize;
        let qw = (((c.x + c.w) as isize - gx0) as usize).div_ceil(2);
        let qh = (((c.y + c.h) as isize - gy0) as usize).div_ceil(2);
        let ox = (c.x as isize - gx0) as usize;
        // (the grid's parity, taken where it cannot be negative)
        let taps = self.kernels.map(|k| quad_taps(k, (gy0 + 2) as usize, (gx0 + 2) as usize));
        // samples outside the active area are mirrored back into it (an even distance, so
        // the colour is the same)
        let px = |v: isize, lo: usize, n: usize| lo + reflect(v - lo as isize, n);
        // levels at the four quad positions
        let lv = |dy: usize, dx: usize| {
            let i = (((gy0 + 2) as usize + dy) % 2) * 2 + ((gx0 + 2) as usize + dx) % 2;
            (self.black[i], self.scale[i])
        };
        let lv = [lv(0, 0), lv(0, 1), lv(1, 0), lv(1, 1)];
        // plane columns -1 ..= qw; those whose two samples are inside the active area are
        // copied in a straight run
        let n = qw + 2;
        let k_in0 = (1..n).find(|&k| gx0 + 2 * (k as isize - 1) >= a.x as isize).unwrap_or(n);
        let k_in1 = (k_in0..n).take_while(|&k| gx0 + 2 * (k as isize - 1) + 1 < (a.x + a.w) as isize).last().map_or(k_in0, |k| k + 1);
        const BAND: usize = 8;
        let bands: Vec<usize> = (0..qh).step_by(BAND).collect();
        let dst = Rows(out.rgba.as_mut_ptr());
        let src = self.data;
        let ctx = self.ctx;
        let row_len = self.row_len;

        bands.par_iter().for_each(|&qa| {
            let qb = (qa + BAND).min(qh);
            let rows = qb - qa + 2;
            let plane_len = rows * n;
            with_scratch(4 * plane_len + 12 * n + 2 * n * 6, |s| {
                let (planes, rest) = s.split_at_mut(4 * plane_len);
                let (sites, rgb) = rest.split_at_mut(12 * n);
                // the samples of quad rows qa-1 ..= qb, levelled, into the four planes
                {
                    let (p0, rest) = planes.split_at_mut(plane_len);
                    let (p1, rest) = rest.split_at_mut(plane_len);
                    let (p2, p3) = rest.split_at_mut(plane_len);
                    for lr in 0..rows {
                        let y = gy0 + 2 * (qa as isize - 1 + lr as isize);
                        let (y0, y1) = (px(y, a.y, a.h), px(y + 1, a.y, a.h));
                        let r0 = &src[y0 * row_len..(y0 + 1) * row_len];
                        let r1 = &src[y1 * row_len..(y1 + 1) * row_len];
                        let o = lr * n;
                        let (d0, d1, d2, d3) = (&mut p0[o..o + n], &mut p1[o..o + n], &mut p2[o..o + n], &mut p3[o..o + n]);
                        for k in (0..k_in0).chain(k_in1..n) {
                            let x = gx0 + 2 * (k as isize - 1);
                            let (x0, x1) = (px(x, a.x, a.w), px(x + 1, a.x, a.w));
                            d0[k] = (r0[x0].f(ctx) - lv[0].0) * lv[0].1;
                            d1[k] = (r0[x1].f(ctx) - lv[1].0) * lv[1].1;
                            d2[k] = (r1[x0].f(ctx) - lv[2].0) * lv[2].1;
                            d3[k] = (r1[x1].f(ctx) - lv[3].0) * lv[3].1;
                        }
                        let m = k_in1 - k_in0;
                        if m == 0 {
                            continue;
                        }
                        let x0 = (gx0 + 2 * (k_in0 as isize - 1)) as usize;
                        let (a0, a1) = (&r0[x0..x0 + 2 * m], &r1[x0..x0 + 2 * m]);
                        let (d0, d1, d2, d3) = (&mut d0[k_in0..k_in1], &mut d1[k_in0..k_in1], &mut d2[k_in0..k_in1], &mut d3[k_in0..k_in1]);
                        for (((s0, s1), (e0, e1)), (e2, e3)) in
                            a0.chunks_exact(2).zip(a1.chunks_exact(2)).zip(d0.iter_mut().zip(d1.iter_mut())).zip(d2.iter_mut().zip(d3.iter_mut()))
                        {
                            *e0 = (s0[0].f(ctx) - lv[0].0) * lv[0].1;
                            *e1 = (s0[1].f(ctx) - lv[1].0) * lv[1].1;
                            *e2 = (s1[0].f(ctx) - lv[2].0) * lv[2].1;
                            *e3 = (s1[1].f(ctx) - lv[3].0) * lv[3].1;
                        }
                    }
                }
                let (pr, rest) = planes.split_at(plane_len);
                let (pgr, rest) = rest.split_at(plane_len);
                let (pgb, pb) = rest.split_at(plane_len);
                let (rgb0, rgb1) = rgb.split_at_mut(n * 6);
                for qi in qa..qb {
                    match &taps {
                        Some(t) => kernel_row([pr, pgr, pgb, pb], t, qi - qa + 1, n, sites),
                        None => mhc_row(pr, pgr, pgb, pb, qi - qa + 1, n, sites),
                    }
                    // colour, then the two pixel rows of this quad row
                    let st = |i: usize| &sites[i * n..(i + 1) * n];
                    let (s0, s1, s2, s3, s4, s5) = (st(0), st(1), st(2), st(3), st(4), st(5));
                    let (s6, s7, s8, s9, s10, s11) = (st(6), st(7), st(8), st(9), st(10), st(11));
                    for k in 1..n - 1 {
                        let o = (k - 1) * 6;
                        let p = self.to_rgb3(s0[k], s1[k], s2[k]);
                        rgb0[o..o + 3].copy_from_slice(&p);
                        let p = self.to_rgb3(s3[k], s4[k], s5[k]);
                        rgb0[o + 3..o + 6].copy_from_slice(&p);
                        let p = self.to_rgb3(s6[k], s7[k], s8[k]);
                        rgb1[o..o + 3].copy_from_slice(&p);
                        let p = self.to_rgb3(s9[k], s10[k], s11[k]);
                        rgb1[o + 3..o + 6].copy_from_slice(&p);
                    }
                    for (s, row) in [&*rgb0, &*rgb1].into_iter().enumerate() {
                        let y = gy0 + 2 * qi as isize + s as isize;
                        if y < c.y as isize || y >= (c.y + c.h) as isize {
                            continue;
                        }
                        let oy = y as usize - c.y;
                        // SAFETY: inside the picture, and each of its rows is written by one band only.
                        let out_row = unsafe { dst.row(oy, c.w) };
                        put_row(out_row, &row[ox * 3..(ox + c.w) * 3]);
                    }
                }
            })
        });
        out
    }

    // ---------------------------------------------------------------- any other 2x2 arrangement

    fn generic_cfa(&self) -> Developed {
        let (ph, pw) = (2usize, 2usize);
        let plane = &self.plane;
        // per pattern phase: for every plane, the taps (dy, dx, weight) of that colour within
        // +-2 samples, weighted by inverse distance; the site's own colour is just itself
        let mut taps: Vec<[Vec<(isize, isize, f32)>; 3]> = Vec::with_capacity(ph * pw);
        for py in 0..ph {
            for px in 0..pw {
                let own = plane[py * pw + px] as usize;
                let mut t: [Vec<(isize, isize, f32)>; 3] = Default::default();
                for (p, tp) in t.iter_mut().enumerate() {
                    if p == own {
                        tp.push((0, 0, 1.0));
                        continue;
                    }
                    for r in 1..=2isize {
                        for dy in -r..=r {
                            for dx in -r..=r {
                                if dy.abs().max(dx.abs()) != r {
                                    continue;
                                }
                                let (yy, xx) = ((py as isize + dy).rem_euclid(ph as isize), (px as isize + dx).rem_euclid(pw as isize));
                                if plane[yy as usize * pw + xx as usize] as usize == p {
                                    tp.push((dy, dx, 1.0 / ((dy * dy + dx * dx) as f32).sqrt()));
                                }
                            }
                        }
                        if !tp.is_empty() {
                            break; // nearest ring that has this colour
                        }
                    }
                }
                taps.push(t);
            }
        }
        let a = self.active;
        let c = self.crop;
        let mut out = Self::alloc(c.w, c.h);
        let dst = Rows(out.rgba.as_mut_ptr());
        const BAND: usize = 16;
        let w = a.w + 4;
        let bands: Vec<usize> = (0..c.h).step_by(BAND).collect();
        bands.par_iter().for_each(|&b0| {
            let b1 = (b0 + BAND).min(c.h);
            let rows = b1 - b0 + 4;
            with_scratch(rows * w + c.w * 3, |s| {
                let (norm, rgb) = s.split_at_mut(rows * w);
                // levelled samples of the active width, rows y-2 ..= y+2 around the band, with
                // NaN where outside the active area (taps there are skipped)
                for lr in 0..rows {
                    let y = (c.y + b0) as isize - 2 + lr as isize;
                    let row = &mut norm[lr * w..(lr + 1) * w];
                    if y < a.y as isize || y >= (a.y + a.h) as isize {
                        row.fill(f32::NAN);
                        continue;
                    }
                    let y = y as usize;
                    row[..2].fill(f32::NAN);
                    row[w - 2..].fill(f32::NAN);
                    let src = &self.data[y * self.row_len + a.x..y * self.row_len + a.x + a.w];
                    for (i, (d, s)) in row[2..w - 2].iter_mut().zip(src).enumerate() {
                        let li = (y % 2) * 2 + (a.x + i) % 2;
                        *d = (s.f(self.ctx) - self.black[li]) * self.scale[li];
                    }
                }
                for oy in b0..b1 {
                    let y = c.y + oy;
                    let lr = oy - b0 + 2;
                    for ox in 0..c.w {
                        let x = c.x + ox;
                        let t = &taps[(y % ph) * pw + x % pw];
                        let mut v = [0f32; 3];
                        for p in 0..3 {
                            let (mut acc, mut wsum) = (0.0, 0.0);
                            for &(dy, dx, wt) in &t[p] {
                                let s = norm[((lr as isize + dy) as usize) * w + ((x - a.x + 2) as isize + dx) as usize];
                                if !s.is_nan() {
                                    acc += s * wt;
                                    wsum += wt;
                                }
                            }
                            v[p] = if wsum > 0.0 { acc / wsum } else { 0.0 };
                        }
                        rgb[ox * 3..ox * 3 + 3].copy_from_slice(&self.to_rgb3(v[0], v[1], v[2]));
                    }
                    // SAFETY: inside the picture, and each of its rows is written by one band only.
                    let out_row = unsafe { dst.row(oy, c.w) };
                    put_row(out_row, rgb);
                }
            })
        });
        out
    }
}

/// A 2x2 pattern with one red (plane 0), two greens (1) and one blue (2), red and blue diagonal.
fn is_bayer(plane: &[u8; 4]) -> bool {
    let mut n = [0; 3];
    for &p in plane {
        if p > 2 {
            return false;
        }
        n[p as usize] += 1;
    }
    let ri = plane.iter().position(|&p| p == 0).unwrap_or(0);
    n == [1, 2, 1] && plane[3 - ri] == 2
}

/// A plugin's 5x5 filters for one quad row ([`mhc_row`]'s inputs and output): each site's taps
/// summed over the quad planes, a column run at a time (contiguous, vectorised).
#[inline(never)]
fn kernel_row(planes: [&[f32]; 4], taps: &[Vec<Tap>; 4], li: usize, n: usize, sites: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: the processor has the features the function is compiled for.
            unsafe { kernel_row_avx2(planes, taps, li, n, sites) };
            return;
        }
    }
    kernel_row_impl(planes, taps, li, n, sites)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_row_avx2(planes: [&[f32]; 4], taps: &[Vec<Tap>; 4], li: usize, n: usize, sites: &mut [f32]) {
    kernel_row_impl(planes, taps, li, n, sites)
}

#[inline(always)]
fn kernel_row_impl(planes: [&[f32]; 4], taps: &[Vec<Tap>; 4], li: usize, n: usize, sites: &mut [f32]) {
    // blocks of 16 columns: the three sums stay in registers across all of a site's taps
    const B: usize = 16;
    let m = n - 2;
    for (s, t) in taps.iter().enumerate() {
        let (a, rest) = sites[s * 3 * n..(s * 3 + 3) * n].split_at_mut(n);
        let (b, c) = rest.split_at_mut(n);
        let mut x = 0;
        while x < m {
            let len = B.min(m - x);
            let (mut s0, mut s1, mut s2) = ([0f32; B], [0f32; B], [0f32; B]);
            for tap in t {
                let o = (li as isize + tap.qy) as usize * n + (1 + tap.qx) as usize + x;
                let [w0, w1, w2] = tap.w;
                if len == B {
                    let src: &[f32; B] = planes[tap.plane][o..o + B].try_into().unwrap();
                    for i in 0..B {
                        s0[i] += w0 * src[i];
                        s1[i] += w1 * src[i];
                        s2[i] += w2 * src[i];
                    }
                } else {
                    for i in 0..len {
                        let v = planes[tap.plane][o + i];
                        s0[i] += w0 * v;
                        s1[i] += w1 * v;
                        s2[i] += w2 * v;
                    }
                }
            }
            a[1 + x..1 + x + len].copy_from_slice(&s0[..len]);
            b[1 + x..1 + x + len].copy_from_slice(&s1[..len]);
            c[1 + x..1 + x + len].copy_from_slice(&s2[..len]);
            x += B;
        }
    }
}

/// The built-in interpolation for one quad row: from the R / Gr / Gb / B planes (rows
/// `li-1 ..= li+1` of `n` quads each, one quad of margin at both ends), the 12 values of every
/// quad: (R G B) at the R, Gr, Gb and B sites, into `sites` as 12 arrays of `n`.
#[inline(never)]
fn mhc_row(pr: &[f32], pgr: &[f32], pgb: &[f32], pb: &[f32], li: usize, n: usize, sites: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: the processor has the features the function is compiled for.
            unsafe { mhc_row_avx2(pr, pgr, pgb, pb, li, n, sites) };
            return;
        }
    }
    mhc_row_impl(pr, pgr, pgb, pb, li, n, sites)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mhc_row_avx2(pr: &[f32], pgr: &[f32], pgb: &[f32], pb: &[f32], li: usize, n: usize, sites: &mut [f32]) {
    mhc_row_impl(pr, pgr, pgb, pb, li, n, sites)
}

#[inline(always)]
fn mhc_row_impl(pr: &[f32], pgr: &[f32], pgb: &[f32], pb: &[f32], li: usize, n: usize, sites: &mut [f32]) {
    fn rows(p: &[f32], li: usize, n: usize) -> [&[f32]; 3] {
        [&p[(li - 1) * n..li * n], &p[li * n..(li + 1) * n], &p[(li + 1) * n..(li + 2) * n]]
    }
    let [rm, r0, rp] = rows(pr, li, n);
    let [grm, gr0, grp] = rows(pgr, li, n);
    let [gbm, gb0, gbp] = rows(pgb, li, n);
    let [bm, b0, bp] = rows(pb, li, n);
    let (s, _) = sites.split_at_mut(12 * n);
    let mut it = s.chunks_exact_mut(n);
    let mut nx = || it.next().unwrap();
    let (r_r, g_r, b_r) = (nx(), nx(), nx());
    let (r_gr, g_gr, b_gr) = (nx(), nx(), nx());
    let (r_gb, g_gb, b_gb) = (nx(), nx(), nx());
    let (r_b, g_b, b_b) = (nx(), nx(), nx());
    for k in 1..n - 1 {
        let r = r0[k];
        let gr = gr0[k];
        let gb = gb0[k];
        let b = b0[k];
        // red site (2i, 2j)
        let r_ax = rm[k] + rp[k] + r0[k - 1] + r0[k + 1];
        r_r[k] = r;
        g_r[k] = (4.0 * r + 2.0 * (gr0[k] + gr0[k - 1] + gb0[k] + gbm[k]) - r_ax) * 0.125;
        b_r[k] = (6.0 * r + 2.0 * (b0[k] + bm[k] + b0[k - 1] + bm[k - 1]) - 1.5 * r_ax) * 0.125;
        // green site in a red row (2i, 2j+1): red left and right, blue above and below
        let gr_diag = gbm[k] + gbm[k + 1] + gb0[k] + gb0[k + 1];
        let gr_h2 = gr0[k - 1] + gr0[k + 1];
        let gr_v2 = grm[k] + grp[k];
        r_gr[k] = (5.0 * gr + 4.0 * (r0[k] + r0[k + 1]) - gr_h2 - gr_diag + 0.5 * gr_v2) * 0.125;
        g_gr[k] = gr;
        b_gr[k] = (5.0 * gr + 4.0 * (bm[k] + b0[k]) - gr_v2 - gr_diag + 0.5 * gr_h2) * 0.125;
        // green site in a blue row (2i+1, 2j): blue left and right, red above and below
        let gb_diag = gr0[k - 1] + gr0[k] + grp[k - 1] + grp[k];
        let gb_h2 = gb0[k - 1] + gb0[k + 1];
        let gb_v2 = gbm[k] + gbp[k];
        r_gb[k] = (5.0 * gb + 4.0 * (r0[k] + rp[k]) - gb_v2 - gb_diag + 0.5 * gb_h2) * 0.125;
        g_gb[k] = gb;
        b_gb[k] = (5.0 * gb + 4.0 * (b0[k - 1] + b0[k]) - gb_h2 - gb_diag + 0.5 * gb_v2) * 0.125;
        // blue site (2i+1, 2j+1)
        let b_ax = bm[k] + bp[k] + b0[k - 1] + b0[k + 1];
        r_b[k] = (6.0 * b + 2.0 * (r0[k] + rp[k] + r0[k + 1] + rp[k + 1]) - 1.5 * b_ax) * 0.125;
        g_b[k] = (4.0 * b + 2.0 * (gb0[k + 1] + gb0[k] + grp[k] + gr0[k]) - b_ax) * 0.125;
        b_b[k] = b;
    }
}

/// Rotates / flips a picture (EXIF orientation 2..8) into a new buffer; `None` for 1 or a value
/// that is not an orientation.
pub fn orient(src: &Developed, orientation: u16) -> Option<Developed> {
    if !(2..=8).contains(&orientation) {
        return None;
    }
    let (sw, sh) = (src.width, src.height);
    let (dw, dh) = if orientation >= 5 { (sh, sw) } else { (sw, sh) };
    // destination pixel (x, y) → source pixel, per EXIF orientation
    let map = move |x: usize, y: usize| -> (usize, usize) {
        match orientation {
            2 => (sw - 1 - x, y),
            3 => (sw - 1 - x, sh - 1 - y),
            4 => (x, sh - 1 - y),
            5 => (y, x),
            6 => (y, sh - 1 - x),
            7 => (sw - 1 - y, sh - 1 - x),
            _ => (sw - 1 - y, x),
        }
    };
    let s = &src.rgba;
    let mut rgba = vec![0f32; dw * dh * 4];
    if dw == 0 || dh == 0 {
        return Some(Developed { rgba, width: dw, height: dh });
    }
    const B: usize = 16;
    rgba.par_chunks_mut(dw * 4 * B).enumerate().for_each(|(bi, rows)| {
        let y0 = bi * B;
        let nrows = rows.len() / (dw * 4);
        // column blocks so a transposed read touches a few cache lines per source row
        for xb in (0..dw).step_by(64) {
            for ry in 0..nrows {
                let y = y0 + ry;
                let drow = &mut rows[ry * dw * 4..(ry + 1) * dw * 4];
                for x in xb..(xb + 64).min(dw) {
                    let (sx, sy) = map(x, y);
                    let o = (sy * sw + sx) * 4;
                    drow[x * 4..x * 4 + 4].copy_from_slice(&s[o..o + 4]);
                }
            }
        }
    });
    Some(Developed { rgba, width: dw, height: dh })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const ID: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    fn px(d: &Developed, x: usize, y: usize) -> [f32; 3] {
        let o = (y * d.width + x) * 4;
        assert_eq!(d.rgba[o + 3], 1.0, "alpha at ({x},{y})");
        [d.rgba[o], d.rgba[o + 1], d.rgba[o + 2]]
    }

    fn job(data: &[u16], w: usize, h: usize, plane: [u8; 4], crop: Area) -> Job<'_, u16> {
        Job {
            data,
            ctx: &(),
            row_len: w,
            plane,
            active: Area { x: 0, y: 0, w, h },
            crop,
            black: [0.0; 4],
            scale: [1.0; 4],
            sat: [f32::INFINITY; 3],
            matrix: ID,
            kernels: None,
            below_black: 1.0,
        }
    }

    /// The built-in interpolation written as 5x5 filters for the pattern `plane` (what a plugin
    /// would hand over to get exactly the built-in result).
    pub(crate) fn mhc_kernels(plane: &[u8; 4]) -> Kernels {
        let mut k: Kernels = [[[0.0; 25]; 3]; 4];
        let at = |dy: isize, dx: isize| ((dy + 2) * 5 + dx + 2) as usize;
        let cross = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        let diag = [(-1, -1), (-1, 1), (1, -1), (1, 1)];
        let far = [(-2, 0), (2, 0), (0, -2), (0, 2)];
        for s in 0..4 {
            let own = plane[s] as usize;
            k[s][own][at(0, 0)] = 1.0;
            if own == 1 {
                // green site: the colour of its row neighbours, and of its column neighbours
                let row_plane = plane[s ^ 1] as usize;
                let col_plane = plane[s ^ 2] as usize;
                for (p, along_x) in [(row_plane, true), (col_plane, false)] {
                    let f = &mut k[s][p];
                    f[at(0, 0)] = 5.0 / 8.0;
                    let (near, far_along, far_across): ([(isize, isize); 2], [(isize, isize); 2], [(isize, isize); 2]) = if along_x {
                        ([(0, -1), (0, 1)], [(0, -2), (0, 2)], [(-2, 0), (2, 0)])
                    } else {
                        ([(-1, 0), (1, 0)], [(-2, 0), (2, 0)], [(0, -2), (0, 2)])
                    };
                    for (dy, dx) in near {
                        f[at(dy, dx)] = 4.0 / 8.0;
                    }
                    for (dy, dx) in far_along {
                        f[at(dy, dx)] = -1.0 / 8.0;
                    }
                    for (dy, dx) in diag {
                        f[at(dy, dx)] = -1.0 / 8.0;
                    }
                    for (dy, dx) in far_across {
                        f[at(dy, dx)] = 0.5 / 8.0;
                    }
                }
            } else {
                // red or blue site: green from the cross, the other colour from the diagonals
                let g = &mut k[s][1];
                g[at(0, 0)] = 4.0 / 8.0;
                for (dy, dx) in cross {
                    g[at(dy, dx)] = 2.0 / 8.0;
                }
                for (dy, dx) in far {
                    g[at(dy, dx)] = -1.0 / 8.0;
                }
                let o = &mut k[s][2 - own];
                o[at(0, 0)] = 6.0 / 8.0;
                for (dy, dx) in diag {
                    o[at(dy, dx)] = 2.0 / 8.0;
                }
                for (dy, dx) in far {
                    o[at(dy, dx)] = -1.5 / 8.0;
                }
            }
        }
        k
    }

    /// A flat field comes out flat, for every position of the red site and every crop parity.
    #[test]
    fn a_flat_mosaic_develops_flat() {
        let (w, h) = (12usize, 10usize);
        for plane in [[0u8, 1, 1, 2], [1, 0, 2, 1], [1, 2, 0, 1], [2, 1, 1, 0]] {
            let value = [200u16, 300, 100];
            let data: Vec<u16> = (0..w * h).map(|i| value[plane[(i / w % 2) * 2 + i % w % 2] as usize]).collect();
            for crop in [Area { x: 0, y: 0, w, h }, Area { x: 1, y: 1, w: 9, h: 7 }, Area { x: 3, y: 2, w: 4, h: 5 }] {
                let d = job(&data, w, h, plane, crop).run();
                assert_eq!((d.width, d.height), (crop.w, crop.h));
                for y in 0..crop.h {
                    for x in 0..crop.w {
                        assert_eq!(px(&d, x, y), [200.0, 300.0, 100.0], "{plane:?} {crop:?} ({x},{y})");
                    }
                }
            }
        }
    }

    /// Levels, scale and the matrix are applied per site and per plane.
    #[test]
    fn levels_scale_and_matrix_apply() {
        let (w, h) = (8usize, 8usize);
        let plane = [0u8, 1, 1, 2];
        let data: Vec<u16> = (0..w * h).map(|i| [1100u16, 2100, 2100, 4100][(i / w % 2) * 2 + i % w % 2]).collect();
        let mut j = job(&data, w, h, plane, Area { x: 0, y: 0, w, h });
        j.black = [100.0; 4];
        j.scale = [1.0 / 1000.0, 1.0 / 2000.0, 1.0 / 2000.0, 1.0 / 4000.0];
        j.matrix = [[2.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.5, 0.0, 0.0]];
        let d = j.run();
        // planes are all 1 after levels: R = 2, G = 1 + 1, B = 0.5
        for (x, y) in [(0, 0), (3, 4), (7, 7)] {
            let v = px(&d, x, y);
            for (a, b) in v.iter().zip([2.0, 2.0, 0.5]) {
                assert!((a - b).abs() < 1e-5, "({x},{y}) {v:?}");
            }
        }
    }

    /// A plugin's filters that spell the built-in interpolation give the built-in picture.
    #[test]
    fn filters_spelling_the_built_in_interpolation_match_it() {
        let (w, h) = (23usize, 17usize);
        let mut seed = 12345u32;
        let data: Vec<u16> = (0..w * h)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 20) as u16
            })
            .collect();
        for plane in [[0u8, 1, 1, 2], [1, 0, 2, 1], [1, 2, 0, 1], [2, 1, 1, 0]] {
            let k = mhc_kernels(&plane);
            for crop in [Area { x: 0, y: 0, w, h }, Area { x: 3, y: 2, w: 15, h: 11 }] {
                let a = job(&data, w, h, plane, crop).run();
                let mut j = job(&data, w, h, plane, crop);
                j.kernels = Some(&k);
                let b = j.run();
                for (i, (x, y)) in a.rgba.iter().zip(&b.rgba).enumerate() {
                    assert!((x - y).abs() <= 1e-3 * x.abs().max(1.0), "{plane:?} {crop:?} value {i}: {x} / {y}");
                }
            }
        }
    }

    /// A highlight at green's clip turns neutral; values below black take the factor asked.
    #[test]
    fn clipped_highlights_turn_neutral_and_values_below_black_are_scaled() {
        let (w, h) = (8usize, 8usize);
        let plane = [0u8, 1, 1, 2];
        let data: Vec<u16> = (0..w * h).map(|i| [500u16, 1000, 1000, 300][(i / w % 2) * 2 + i % w % 2]).collect();
        let mut j = job(&data, w, h, plane, Area { x: 0, y: 0, w, h });
        j.sat = [1000.0; 3];
        let v = px(&j.run(), 4, 4);
        assert_eq!(v, [1000.0, 1000.0, 1000.0]);
        let mut j = job(&data, w, h, plane, Area { x: 0, y: 0, w, h });
        j.black = [600.0; 4];
        j.below_black = 0.5;
        let v = px(&j.run(), 4, 4);
        assert_eq!(v, [-50.0, 400.0, -150.0]);
    }

    /// A 2x2 arrangement that is not the usual one still gives each plane its value.
    #[test]
    fn an_unusual_arrangement_develops_by_plain_averages() {
        let (w, h) = (8usize, 6usize);
        // red and blue side by side, not on a diagonal
        let plane = [0u8, 2, 1, 1];
        let value = [200u16, 300, 100];
        let data: Vec<u16> = (0..w * h).map(|i| value[plane[(i / w % 2) * 2 + i % w % 2] as usize]).collect();
        let d = job(&data, w, h, plane, Area { x: 1, y: 1, w: 6, h: 4 }).run();
        for y in 0..4 {
            for x in 0..6 {
                let v = px(&d, x, y);
                for (a, b) in v.iter().zip([200.0, 300.0, 100.0]) {
                    assert!((a - b).abs() < 1e-3, "({x},{y}) {v:?}");
                }
            }
        }
    }

    /// Each EXIF orientation puts the pixels where it says.
    /// A mosaic reduced from its samples: each block's planes are the means of its sites, a
    /// crop that starts inside a block takes that block, and the same blocks handed over as
    /// cells (what a plugin gives) develop to the same picture.
    #[test]
    fn a_reduced_picture_is_the_mean_of_each_block() {
        // 8 x 4, RGGB: red is 10 x column, green 100 + row, blue 7
        let (w, h) = (8usize, 4usize);
        let data: Vec<u16> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                match (y % 2, x % 2) {
                    (0, 0) => 10 * x as u16,
                    (1, 1) => 7,
                    _ => 100 + y as u16,
                }
            })
            .collect();
        let mut j = job(&data, w, h, [0, 1, 1, 2], Area { x: 0, y: 0, w, h });
        j.scale = [1.0; 4];
        j.sat = [f32::INFINITY; 3];
        let d = j.run_reduced(Reduce::Bin { level: 1 });
        assert_eq!((d.width, d.height), (4, 2));
        // block (1, 0): red at (2, 0) = 20, greens at (3, 0) and (2, 1) = 100 and 101, blue 7
        assert_eq!(px(&d, 1, 0), [20.0, 100.5, 7.0]);
        assert_eq!(px(&d, 3, 1), [60.0, 102.5, 7.0]);
        let d2 = j.run_reduced(Reduce::Bin { level: 2 });
        assert_eq!((d2.width, d2.height), (2, 1));
        // block (1, 0) of 4 x 4: reds at columns 4 and 6 on rows 0 and 2 = 50, greens 101.5
        assert_eq!(px(&d2, 1, 0), [50.0, 101.5, 7.0]);
        // a crop starting at an odd column takes the block it starts in
        j.crop = Area { x: 3, y: 1, w: 4, h: 2 };
        let dc = j.run_reduced(Reduce::Bin { level: 1 });
        assert_eq!((dc.width, dc.height), (3, 2));
        assert_eq!(px(&dc, 0, 0), px(&d, 1, 0));
        // the same blocks as cells of four sites
        let cells: Vec<u16> = (0..2 * 4)
            .flat_map(|b| {
                let (bx, by) = (b % 4, b / 4);
                [data[by * 2 * w + bx * 2], data[by * 2 * w + bx * 2 + 1], data[(by * 2 + 1) * w + bx * 2], data[(by * 2 + 1) * w + bx * 2 + 1]]
            })
            .collect();
        let mut js = job(&cells, w, h, [0, 1, 1, 2], Area { x: 0, y: 0, w, h });
        js.scale = [1.0; 4];
        js.sat = [f32::INFINITY; 3];
        let ds = js.run_reduced(Reduce::Sites { width: 4, height: 2, level: 1 });
        assert_eq!((ds.width, ds.height, &ds.rgba), (d.width, d.height, &d.rgba));
        // samples outside the active area are not read: the first column is masked here
        let mut masked = data.clone();
        for y in 0..h {
            masked[y * w] = 60000;
        }
        let mut jm = job(&masked, w, h, [0, 1, 1, 2], Area { x: 1, y: 0, w: 7, h });
        jm.scale = [1.0; 4];
        jm.sat = [f32::INFINITY; 3];
        jm.active = Area { x: 1, y: 0, w: 7, h };
        let dm = jm.run_reduced(Reduce::Bin { level: 1 });
        // block (0, 0): its red and second green sites are in the masked column, taken two columns on
        assert_eq!(px(&dm, 0, 0), [20.0, 100.5, 7.0]);
    }

    #[test]
    fn orientations_move_the_pixels() {
        let (w, h) = (3usize, 2usize);
        let rgba: Vec<f32> = (0..w * h).flat_map(|i| [i as f32, 0.0, 0.0, 1.0]).collect();
        let src = Developed { rgba, width: w, height: h };
        assert!(orient(&src, 1).is_none());
        let first_row = |o: u16| {
            let d = orient(&src, o).unwrap();
            (d.width, d.height, (0..d.width).map(|x| d.rgba[x * 4]).collect::<Vec<f32>>())
        };
        assert_eq!(first_row(2), (3, 2, vec![2.0, 1.0, 0.0]));
        assert_eq!(first_row(3), (3, 2, vec![5.0, 4.0, 3.0]));
        assert_eq!(first_row(4), (3, 2, vec![3.0, 4.0, 5.0]));
        assert_eq!(first_row(5), (2, 3, vec![0.0, 3.0]));
        assert_eq!(first_row(6), (2, 3, vec![3.0, 0.0]));
        assert_eq!(first_row(7), (2, 3, vec![5.0, 2.0]));
        assert_eq!(first_row(8), (2, 3, vec![2.0, 5.0]));
    }
}
