//! `k_bokeh`, `k_bokeh_depth`: the Bokeh node (bokeh.rs). Its aux block at pad2: a 40-word header
//! (sizes, the circle of confusion's settings, the shape's, the output), the normalizations, then
//! the tile tables of the image and the depth, and of their reduced versions for large blurs.
//! Each pixel's circle of confusion and texel are decoded once per job (Patch), not once per
//! pixel that reads them.
use super::filters::Patch;
use super::px::*;
use super::Cx;
use crate::{Job, NONE};
use adam_core::TILE;

/// A depth tile table (`bk_depth_t`): R of half tiles, or the first word of float ones.
struct DepthTable<'a> {
    x0: i32,
    y0: i32,
    nx: i32,
    ny: i32,
    float: bool,
    /// Each tile's slot (NONE: none) and its words.
    tiles: Vec<(u32, Option<&'a [u32]>)>,
}

impl<'a> DepthTable<'a> {
    fn new(cx: &Cx<'a>, tab: u32, float: bool) -> Self {
        let aux = cx.aux;
        let (nx, ny) = (ax(aux, tab + 2).min(4096) as i32, ax(aux, tab + 3).min(4096) as i32);
        let tiles = (0..(nx * ny) as u32)
            .map(|k| {
                let s = ax(aux, tab + 4 + k);
                (s, cx.tile(s))
            })
            .collect();
        Self { x0: ax(aux, tab) as i32, y0: ax(aux, tab + 1) as i32, nx, ny, float, tiles }
    }

    /// The table's entry for pixel (x, y) (x, y ≥ 0), None outside the table.
    #[inline]
    fn entry(&self, x: i32, y: i32) -> Option<(u32, Option<&'a [u32]>)> {
        let (tx, ty) = (x as u32 / TILE, y as u32 / TILE);
        let (dx, dy) = (tx as i32 - self.x0, ty as i32 - self.y0);
        if dx < 0 || dy < 0 || dx >= self.nx || dy >= self.ny {
            return None;
        }
        Some(self.tiles[(dy * self.nx + dx) as usize])
    }

    /// `bk_depth_t`: the depth at (x, y), 0 outside the table or without a tile.
    #[inline]
    fn depth(&self, x: i32, y: i32) -> f32 {
        let Some((_, Some(t))) = self.entry(x, y) else { return 0.0 };
        let (lx, ly) = (x as u32 % TILE, y as u32 % TILE);
        if self.float {
            return f32::from_bits(t[((ly * TILE + lx) * 2) as usize]);
        }
        load(t, lx, ly)[0]
    }

    /// `bk_depth_here`: is (x, y) in a tile of the table?
    #[inline]
    fn here(&self, x: i32, y: i32) -> bool {
        self.entry(x, y).is_some_and(|(s, _)| s != NONE)
    }
}

/// The header's settings, read once per job.
struct Bk {
    inv: bool,
    real_lens: bool,
    w0: f32,
    h0: f32,
    scale: f32,
    fp: f32,
    unit: f32,
    focal: f32,
    fstop: f32,
    mult: f32,
    front: f32,
    back: f32,
    region: f32,
    quadratic: bool,
    max_r: f32,
    blades: bool,
    soft: f32,
    aspect: f32,
    ang_sin: f32,
    ang_cos: f32,
    blade: Blade,
    norms: Vec<f32>,
    norm_area: f32,
}

/// The bladed aperture's constants (`bk_blade_rb`), with each edge direction's cos and sin.
struct Blade {
    seg: f32,
    curv: f32,
    k: f32,
    cos_ph: f32,
    rb: f32,
    m: f32,
    /// cos, sin of (i - 0.5) × seg for i from `first`.
    dirs: Vec<(f32, f32)>,
    first: i32,
}

impl Blade {
    fn new(aux: &[u32], o: u32, on: bool) -> Self {
        let f = |k: u32| axf(aux, o + k);
        let n = f(20);
        let seg = std::f32::consts::TAU / n;
        let ph = seg * 0.5;
        let curv = f(21);
        let s = f(23);
        let mut wd = 1.0;
        if s < 1.0 {
            wd = 1.0 - (1.0 - s).max(0.0).sqrt();
        }
        let k = (0.5 * wd).max(0.003);
        let rb = 1.0 / curv;
        let m = ph.cos() + rb - (rb * rb - ph.sin() * ph.sin()).sqrt();
        // i = floor(atan2 / seg) stays within ±(n / 2 + 1); the directions of i + j, j < 3
        let half = if on && n.is_finite() && n <= 4096.0 { (n * 0.5).ceil() as i32 + 2 } else { -1 };
        let first = -half - 1;
        let dirs = (first..=half + 3).map(|t| Self::dir_of(t as f32, seg)).collect();
        Self { seg, curv, k, cos_ph: ph.cos(), rb, m, dirs, first }
    }

    #[inline]
    fn dir_of(t: f32, seg: f32) -> (f32, f32) {
        let th = (t - 0.5) * seg;
        (th.cos(), th.sin())
    }

    /// `bk_blade_rb`: 1 + the smooth maximum of the signed distances to the three nearest edges.
    fn rb_at(&self, u: f32, v: f32) -> f32 {
        let i = (v.atan2(u) / self.seg).floor();
        let mut d = [0f32; 3];
        for (jj, dj) in d.iter_mut().enumerate() {
            // (i + j - 0.5) × seg: i + j is a whole number, its direction from the table
            let t = i + jj as f32;
            let (nx, ny) = match self.dirs.get((t as i32).wrapping_sub(self.first) as usize) {
                Some(&d) if t.abs() < 1e6 => d,
                _ => Self::dir_of(t, self.seg),
            };
            *dj = if self.curv < 1e-3 {
                u * nx + v * ny - self.cos_ph
            } else {
                let cx = -nx * (self.rb - self.m);
                let cy = -ny * (self.rb - self.m);
                let (a, b) = (u - cx, v - cy);
                (a * a + b * b).sqrt() - self.rb
            };
        }
        let mx = d[0].max(d[1].max(d[2]));
        let k = self.k;
        1.0 + mx + k * (((d[0] - mx) / k).exp() + ((d[1] - mx) / k).exp() + ((d[2] - mx) / k).exp()).ln()
    }
}

impl Bk {
    fn new(aux: &[u32], o: u32) -> Self {
        let f = |k: u32| axf(aux, o + k);
        let a = |k: u32| ax(aux, o + k);
        let blades = a(19) == 1;
        let ang = f(22);
        let base = o.wrapping_add(a(32));
        Bk {
            inv: a(8) == 1,
            real_lens: a(7) == 1,
            w0: a(3) as f32,
            h0: a(4) as f32,
            scale: f(6),
            fp: f(9),
            unit: f(10),
            focal: f(11),
            fstop: f(12),
            mult: f(13),
            front: f(14),
            back: f(15),
            region: f(16),
            quadratic: a(17) == 1,
            max_r: f(18),
            blades,
            soft: f(23),
            aspect: f(24),
            ang_sin: ang.sin(),
            ang_cos: ang.cos(),
            blade: Blade::new(aux, o, blades),
            norms: (0..=256).map(|i| axf(aux, base.wrapping_add(i))).collect(),
            norm_area: axf(aux, base.wrapping_add(257)),
        }
    }

    /// `bk_coc`: the signed blur radius (level pixels) for a read depth d.
    fn coc(&self, d: f32) -> f32 {
        let mut z = d;
        if self.inv {
            z = if d.abs() > 1e-12 { 1.0 / d } else { 1e30 };
        }
        if !(z > 0.0) {
            z = 1e30;
        }
        let fp = self.fp;
        let mut r;
        if self.real_lens {
            let u = self.unit;
            let zf = z * u;
            let ff = fp * u;
            let f = self.focal;
            let n = self.fstop;
            let mut k = 1.0;
            if z < 1e29 {
                k = (zf - ff).abs() / zf;
            }
            let c = f * f / (n * (ff - f).max(1e-6)) * k;
            r = c * 0.5 * (self.w0 * self.h0).sqrt() / 18.672;
        } else {
            let half_r = (self.region * 0.5).max(0.0);
            let mut t = 1.0;
            if z < 1e29 {
                t = ((z - fp).abs() - half_r).max(0.0) / z;
            }
            if self.quadratic {
                t = t * t;
            }
            r = self.mult * 0.5 * t;
        }
        let front = z < fp;
        r *= if front { self.front } else { self.back };
        r = r.min(self.max_r) / self.scale;
        if front {
            -r
        } else {
            r
        }
    }

    /// The rotated, stretched position (u, v) of (x, y) and its normalized radius.
    #[inline]
    fn rb(&self, x: f32, y: f32) -> f32 {
        let (s, c) = (self.ang_sin, self.ang_cos);
        let u = x * c - y * s;
        let v = (x * s + y * c) / self.aspect;
        if self.blades {
            return self.blade.rb_at(u, v);
        }
        (u * u + v * v).sqrt()
    }

    /// `bk_shape` from the normalized radius.
    #[inline]
    fn shape_of(&self, rb: f32) -> f32 {
        let mut val = if rb <= 1.0 { 1.0 } else { 0.0 };
        if self.soft > 0.0 {
            val = clampf((1.0 - rb * rb) / self.soft, 0.0, 1.0);
        }
        val
    }

    /// `bk_shape_aa`: the shape antialiased for a kernel of radius r pixels.
    #[inline]
    fn shape_aa(&self, x: f32, y: f32, r: f32) -> f32 {
        let rb = self.rb(x, y);
        let s0 = self.soft;
        if s0 > 0.0 {
            if r * s0 * 0.5 < 1.0 {
                let re = (1.0 - s0 * 0.5).max(0.0).sqrt();
                return clampf(r * (re - rb) + 0.5, 0.0, 1.0);
            }
            return self.shape_of(rb);
        }
        clampf(r * (1.0 - rb) + 0.5, 0.0, 1.0)
    }

    /// `bk_norm`: 1 / the kernel's sum, from the table up to r = 16, from the shape's area beyond.
    #[inline]
    fn norm(&self, r: f32) -> f32 {
        if r <= 16.0 {
            let i = (r.max(0.25) * 16.0).round_ties_even() as u32;
            return self.norms.get(i as usize).copied().unwrap_or(0.0);
        }
        1.0 / (self.norm_area * r * r)
    }
}

/// `bk_far`: the depth as a distance (no geometry or 1/z = 0: infinity).
fn bk_far(d: f32, inv: bool) -> f32 {
    let mut z = d;
    if inv {
        z = if d.abs() > 1e-12 { 1.0 / d } else { 1e30 };
    }
    if !(z > 0.0) {
        z = 1e30;
    }
    z
}

/// The largest search radius `k_bokeh_depth` is computed here for (the engine's is at most 8).
const DEPTH_R_MAX: f32 = 64.0;

/// Whether the jobs' loops stay as bounded here as in the engine's blocks (otherwise lavapipe);
/// the filter shape's view (output 2) stays on lavapipe too: per pixel only a bladed shape's
/// transcendentals, where lavapipe is faster, and its own approximations of them, which a soft
/// edge amplifies beyond a half's bit.
pub(super) fn bokeh_accepts(jobs: &[Job], aux: &[u32]) -> bool {
    jobs.iter().all(|j| {
        let o = j.pad2;
        ax(aux, o + 28) != 2 && ax(aux, o + 35) < 16 && ax(aux, o + 36) <= 255 && ax(aux, o + 30) <= 255 && ax(aux, o + 25) <= 16
    })
}

pub(super) fn bokeh_depth_accepts(jobs: &[Job], _: &[u32]) -> bool {
    jobs.iter().all(|j| j.p[0] <= DEPTH_R_MAX)
}

/// `k_bokeh_depth` (Bokeh's depth edges): each pixel the farthest depth within p[0] pixels, from
/// the depth table of the block at pad2 (its header: table offset 1, float 2, 1/z 8).
pub(super) fn bokeh_depth_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let dt = DepthTable::new(cx, o.wrapping_add(ax(aux, o + 1)), ax(aux, o + 2) == 1);
    let inv = ax(aux, o + 8) == 1;
    let r = j.p[0] as i32;
    let (w, h) = (j.w as i32, j.h as i32);
    // each pixel within r of the tile, clamped to the image: whether the table holds it, its depth
    let m = r.max(0);
    let patch: Patch<(bool, f32)> = Patch::new(j, m, m, |x, y| {
        let (qx, qy) = (x.max(0).min(w - 1), y.max(0).min(h - 1));
        (dt.here(qx, qy), dt.depth(qx, qy))
    });
    let (x0, y0) = ((j.tx * TILE) as i32, (j.ty * TILE) as i32);
    per_pixel(out, |x, y| {
        let (px, py) = (x0 + x as i32, y0 + y as i32);
        if px >= w || py >= h {
            return [0.0; 4];
        }
        let mut best = dt.depth(px, py);
        let mut far = bk_far(best, inv);
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy > r * r {
                    continue;
                }
                let (here, d) = patch.at(px + dx, py + dy);
                if !here {
                    continue;
                }
                let f = bk_far(d, inv);
                if f > far {
                    far = f;
                    best = d;
                }
            }
        }
        [best, 0.0, 0.0, 1.0]
    });
}

/// `k_bokeh` (Bokeh): the output of header word 28 (0 defocused, 1 focal plane, 3 matte); defocused: each source within the fine radius spreads its energy over its disk into
/// depth slices (and beyond it, the reduced version's cells), composited back to front.
pub(super) fn bokeh_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let a = |k: u32| ax(aux, o + k);
    let (w, h) = (j.w, j.h);
    let (wi, hi) = (w as i32, h as i32);
    let (x0, y0) = ((j.tx * TILE) as i32, (j.ty * TILE) as i32);
    let mode = a(28);
    let bk = Bk::new(aux, o);
    // (output 2, the filter shape, is left to lavapipe: bokeh_accepts)
    let has_depth = a(31) == 1;
    let it = TileTable::new(cx, o.wrapping_add(a(0)), w, h);
    // `wp_texel` without clamping: black outside the image
    let texel = |t: &TileTable, x: i32, y: i32| if x < 0 || y < 0 || x >= t.w as i32 || y >= t.h as i32 { [0.0; 4] } else { t.texel(x, y) };
    if !has_depth {
        per_pixel(out, |x, y| texel(&it, x0 + x as i32, y0 + y as i32));
        return;
    }
    let float = a(2) == 1;
    let dt = DepthTable::new(cx, o.wrapping_add(a(1)), float);
    if mode == 1 || mode == 3 {
        let rm = axf(aux, o + 26).abs().max(axf(aux, o + 27).abs()).max(1e-6);
        per_pixel(out, |x, y| {
            let c0 = bk.coc(dt.depth(x0 + x as i32, y0 + y as i32));
            if mode == 1 {
                let a = c0.abs() / rm;
                [if c0 < 0.0 { a } else { 0.0 }, 0f32.max(1.0 - c0.abs()), if c0 > 0.0 { a } else { 0.0 }, 1.0]
            } else {
                [clampf(1.0 - c0.abs() * bk.scale * 0.5, 0.0, 1.0); 4]
            }
        });
        return;
    }
    let n = a(25);
    let cmin = axf(aux, o + 26);
    let cmax = axf(aux, o + 27);
    let span = (cmax - cmin).max(1e-6);
    let fo = a(29);
    let cm = a(35);
    let mut rm = (a(30) as i32).min(64);
    if cm > 0 {
        rm = a(36) as i32;
    }
    let nf = n as f32;
    let skip = |cq: f32| (fo == 1 && cq > 0.0) || (fo == 2 && cq < 0.0);
    // what a source contributes, from its circle of confusion alone (computed once per source)
    let source = |cq: f32, t: V4| -> Src {
        let r = cq.abs().max(0.5);
        // a skipped source passes no distance test
        let lim = if skip(cq) { f32::NEG_INFINITY } else { (r + 1.5) * (r + 1.5) };
        let sk = (clampf((cq - cmin) / span * nf, 0.0, nf - 0.001) as u32).min(15) as u8;
        Src { lim, r, norm: bk.norm(r), sk, t }
    };
    // the fine area: each source pixel, edge pixels extended
    let m = rm.max(0);
    let fine: Patch<Src> = Patch::new(j, m, m, |x, y| {
        let (qx, qy) = (x.max(0).min(wi - 1), y.max(0).min(hi - 1));
        source(bk.coc(dt.depth(qx, qy)), texel(&it, qx, qy))
    });
    let fine_max = SegMax::new(&fine);
    // the reduced version's cells around the tile
    let coarse = (cm > 0).then(|| {
        let s = 1i32 << cm;
        let rc = a(30) as i32 / s + 1;
        let (cw, ch) = (a(37) as i32, a(38) as i32);
        let it2 = TileTable::new(cx, o.wrapping_add(a(33)), cw as u32, ch as u32);
        let dt2 = DepthTable::new(cx, o.wrapping_add(a(34)), float);
        let (cx0, cy0) = (x0 / s - rc, y0 / s - rc);
        let (cx1, cy1) = ((x0 + TILE as i32 - 1) / s + rc, (y0 + TILE as i32 - 1) / s + rc);
        let cells: Patch<Src> = Patch::area(cx0, cy0, cx1 - cx0 + 1, cy1 - cy0 + 1, |x, y| {
            let (qx, qy) = (x.max(0).min(cw - 1), y.max(0).min(ch - 1));
            source(bk.coc(dt2.depth(qx, qy)), texel(&it2, qx, qy))
        });
        (s, rc, cells)
    });
    per_pixel(out, |x, y| {
        let (px, py) = (x0 + x as i32, y0 + y as i32);
        let mut acc = [[0f32; 4]; 16];
        let mut cov = [0f32; 16];
        for dy in -rm..=rm {
            let fy = -dy as f32;
            let fy2 = fy * fy;
            let qy = py + dy;
            // the row's sources in segments, in the kernel's order; a segment none of whose
            // sources reaches this far is skipped whole (its taps all fail the distance test)
            let mut dx = -rm;
            while dx <= rm {
                let qx = px + dx;
                let (seg_end, seg_lim) = fine_max.at(&fine, qx, qy);
                let end = (seg_end - px).min(rm);
                if fy2 > seg_lim {
                    dx = end + 1;
                    continue;
                }
                for dx in dx..=end {
                    let q = fine.at(px + dx, qy);
                    let fx = -dx as f32;
                    if fx * fx + fy2 > q.lim {
                        continue;
                    }
                    let r = q.r;
                    let wgt = bk.shape_aa(fx / r, -fy / r, r) * q.norm;
                    if wgt <= 0.0 {
                        continue;
                    }
                    let sk = q.sk as usize;
                    for c in 0..4 {
                        acc[sk][c] += wgt * q.t[c];
                    }
                    cov[sk] += wgt;
                }
                dx = end + 1;
            }
        }
        if let Some((s, rc, cells)) = &coarse {
            let fs = *s as f32;
            let (pcx, pcy) = (px / s, py / s);
            let lim = rm as f32 + 0.5;
            for cy in pcy - rc..=pcy + rc {
                for cx in pcx - rc..=pcx + rc {
                    let ddx = (cx as f32 + 0.5) * fs - (px as f32 + 0.5);
                    let ddy = (cy as f32 + 0.5) * fs - (py as f32 + 0.5);
                    if ddx.abs() <= lim && ddy.abs() <= lim {
                        continue;
                    }
                    let q = cells.at(cx, cy);
                    if ddx * ddx + ddy * ddy > q.lim {
                        continue;
                    }
                    let r = q.r;
                    let wgt = bk.shape_aa(-ddx / r, ddy / r, r / fs) * q.norm * fs * fs;
                    if wgt <= 0.0 {
                        continue;
                    }
                    let sk = q.sk as usize;
                    for c in 0..4 {
                        acc[sk][c] += wgt * q.t[c];
                    }
                    cov[sk] += wgt;
                }
            }
        }
        // back (positive blur) to front, each slice normalized by its coverage, the farthest full
        let mut res = [0f32; 4];
        let mut first = true;
        for k in 0..n.min(16) {
            let i = (n - 1 - k) as usize;
            if cov[i] <= 1e-6 {
                continue;
            }
            let mut al = cov[i].min(1.0);
            if first {
                al = 1.0;
                first = false;
            }
            for c in 0..4 {
                res[c] = acc[i][c] / cov[i] * al + res[c] * (1.0 - al);
            }
        }
        res
    });
}

/// A source of the defocus: its distance limit ((r + 1.5)², −∞ when the focus output skips it),
/// radius, normalization, depth slice and texel.
#[derive(Clone, Copy, Default)]
struct Src {
    lim: f32,
    r: f32,
    norm: f32,
    sk: u8,
    t: V4,
}

/// Columns of the fine area per segment of `SegMax`.
const SEG: i32 = 16;

/// The largest distance limit of each segment of SEG sources of each row of the fine area.
struct SegMax {
    x0: i32,
    y0: i32,
    n: usize,
    lim: Vec<f32>,
}

impl SegMax {
    fn new(p: &Patch<Src>) -> Self {
        let (x0, y0, w, h) = p.bounds();
        let n = (w + SEG - 1) / SEG;
        let mut lim = vec![f32::NEG_INFINITY; (n * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let l = &mut lim[(y * n + x / SEG) as usize];
                *l = l.max(p.at(x0 + x, y0 + y).lim);
            }
        }
        Self { x0, y0, n: n as usize, lim }
    }

    /// For source (x, y): the last x of its segment and the segment's largest limit.
    #[inline]
    fn at(&self, _: &Patch<Src>, x: i32, y: i32) -> (i32, f32) {
        let s = (x - self.x0) / SEG;
        (self.x0 + s * SEG + SEG - 1, self.lim[(y - self.y0) as usize * self.n + s as usize])
    }
}
