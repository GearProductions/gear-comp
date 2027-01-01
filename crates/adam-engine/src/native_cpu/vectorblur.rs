//! `k_vectorblur`: the VectorBlur node (vectorblur.rs). Its aux block at pad2 (VB_HDR): the
//! tables of the image and of the vectors' two slots, the vectors' decoding, the samples and their
//! weights. The kernel's workgroup searches its 16 × 16 block's dominant motion in shared memory;
//! here each block's search is a scan in the same order (the longest vector, ties to the first),
//! over the search grid's vectors decoded once per tile.
use super::filters::Patch;
use super::px::*;
use super::Cx;
use crate::Job;
use adam_core::TILE;
use rayon::prelude::*;

type V2 = [f32; 2];

/// A tile table of the aux data (`vb_slot`): the tile of pixel (x, y), None outside the table or
/// without one.
pub(super) struct SlotTable<'a> {
    x0: i32,
    y0: i32,
    nx: i32,
    ny: i32,
    tiles: Vec<Option<&'a [u32]>>,
}

impl<'a> SlotTable<'a> {
    pub(super) fn new(cx: &Cx<'a>, tab: u32) -> Self {
        let aux = cx.aux;
        let (nx, ny) = (ax(aux, tab + 2).min(4096) as i32, ax(aux, tab + 3).min(4096) as i32);
        let tiles = (0..(nx * ny) as u32).map(|k| cx.tile(ax(aux, tab + 4 + k))).collect();
        Self { x0: ax(aux, tab) as i32, y0: ax(aux, tab + 1) as i32, nx, ny, tiles }
    }

    /// The tile of pixel (x, y), x, y ≥ 0.
    #[inline]
    pub(super) fn get(&self, x: i32, y: i32) -> Option<&'a [u32]> {
        let (dx, dy) = ((x as u32 / TILE) as i32 - self.x0, (y as u32 / TILE) as i32 - self.y0);
        if dx < 0 || dy < 0 || dx >= self.nx || dy >= self.ny {
            return None;
        }
        self.tiles[(dy * self.nx + dx) as usize]
    }
}

/// The block's settings and tables, read once per job.
struct Vb<'a> {
    w: i32,
    h: i32,
    has_vec: bool,
    float: bool,
    ui: usize,
    vi: usize,
    off: V2,
    mult: f32,
    y_up: bool,
    reverse: bool,
    amount: f32,
    scale: f32,
    lim: f32,
    t0: SlotTable<'a>,
    t1: SlotTable<'a>,
}

impl Vb<'_> {
    /// `vb_vec`: the decoded vector at (x, y) clamped to the image (level pixels, y down), its
    /// length clamped to the radius.
    #[inline]
    fn vec(&self, x: i32, y: i32) -> V2 {
        if !self.has_vec {
            return [0.0; 2];
        }
        let cx = x.max(0).min(self.w - 1);
        let cy = y.max(0).min(self.h - 1);
        let (lx, ly) = (cx as u32 % TILE, cy as u32 % TILE);
        let i = ((ly * TILE + lx) * 2) as usize;
        let mut raw = [0f32; 4];
        if self.float {
            if let Some(t) = self.t0.get(cx, cy) {
                raw[0] = f32::from_bits(t[i]);
                raw[1] = f32::from_bits(t[i + 1]);
            }
            if let Some(t) = self.t1.get(cx, cy) {
                raw[2] = f32::from_bits(t[i]);
                raw[3] = f32::from_bits(t[i + 1]);
            }
        } else if let Some(t) = self.t0.get(cx, cy) {
            raw = load(t, lx, ly);
        }
        let u = (raw[self.ui] + self.off[0]) * self.mult;
        let mut v = (raw[self.vi] + self.off[1]) * self.mult;
        if self.y_up {
            v = -v;
        }
        let mut r = [u * self.scale, v * self.scale];
        if self.reverse {
            r = [-r[0], -r[1]];
        }
        let l = length(r) * self.amount.abs();
        if l > self.lim && l > 0.0 {
            let s = self.lim / l;
            r = [r[0] * s, r[1] * s];
        }
        r
    }
}

#[inline]
fn length(v: V2) -> f32 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

#[inline]
fn dot(a: V2, b: V2) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

/// `vb_slower`.
#[inline]
fn slower(a: V2, b: V2) -> bool {
    4.0 * dot(a, a) < dot(b, b)
}

/// The engine's blocks have at most 64 samples: the WGSL's loop is bounded only by the block.
pub(super) fn vectorblur_accepts(jobs: &[Job], aux: &[u32]) -> bool {
    jobs.iter().all(|j| ax(aux, j.pad2 + 13) <= 64)
}

/// `k_vectorblur` (VectorBlur): per 16 × 16 block the dominant motion of its neighbourhood (a 4
/// px grid), then per pixel the samples along it and along the pixel's own vector, weighted by
/// the profile; mask b[4], mix (header 19).
pub(super) fn vectorblur_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let a = |k: u32| ax(aux, o + k);
    let f = |k: u32| axf(aux, o + k);
    let (w, h) = (j.w as i32, j.h as i32);
    let img = TileTable::new(cx, o.wrapping_add(a(0)), j.w, j.h);
    let vb = Vb {
        w,
        h,
        has_vec: a(21) != 0,
        float: a(3) == 1,
        ui: a(4).min(3) as usize,
        vi: a(5).min(3) as usize,
        off: [f(6), f(7)],
        mult: f(8),
        y_up: a(9) == 1,
        reverse: a(10) == 1,
        amount: f(11),
        scale: f(17),
        lim: f(16).max(0.0),
        t0: SlotTable::new(cx, o.wrapping_add(a(1))),
        t1: SlotTable::new(cx, o.wrapping_add(a(2))),
    };
    let (x0, y0) = ((j.tx * TILE) as i32, (j.ty * TILE) as i32);
    let radius = f(16);
    let k = ((radius / 4.0).ceil() as i32).wrapping_add(1).max(1).min(64);
    let side = 2 * k + 4;
    // the search grid's points of the whole tile: x0 + 2 + 4 m (m from -k), None outside the image
    let gn = (TILE as i32 / 4 + 2 * k) as usize;
    let mut grid: Vec<Option<V2>> = vec![None; gn * gn];
    grid.par_chunks_mut(gn).enumerate().for_each(|(my, row)| {
        let gy = y0 + 2 + (my as i32 - k) * 4;
        for (mx, g) in row.iter_mut().enumerate() {
            let gx = x0 + 2 + (mx as i32 - k) * 4;
            if gx >= 0 && gy >= 0 && gx < w && gy < h {
                *g = Some(vb.vec(gx, gy));
            }
        }
    });
    // each block's dominant motion: the longest vector, the first of equal ones in scan order
    // (the workgroup's reduction keeps the lowest index among the longest)
    let nbk = (TILE / 16) as usize;
    let vmax: Vec<V2> = (0..nbk * nbk)
        .into_par_iter()
        .map(|b| {
            let (bx, by) = ((b % nbk) as i32, (b / nbk) as i32);
            let mut best = [0f32; 2];
            let mut best_l = -1f32;
            for idx in 0..side * side {
                let (gi, gj) = (idx % side, idx / side);
                let Some(v) = grid[(4 * by + gj) as usize * gn + (4 * bx + gi) as usize] else { continue };
                let l = dot(v, v);
                if l > best_l {
                    best = v;
                    best_l = l;
                }
            }
            best
        })
        .collect();
    let vector_out = a(18) == 1;
    let n = a(13);
    let wt = o.wrapping_add(a(22));
    let wk: Vec<f32> = (0..n).map(|s| axf(aux, wt.wrapping_add(s))).collect();
    let (f11, f12) = (f(11), f(12));
    // the vectors and the image around the tile, as far as the samples reach (the vectors'
    // length is clamped to lim / |amount|), decoded once; beyond, read one by one
    let tmax = (0..n).map(|s| (f12 + f11 * (s as f32 + 0.5) / n as f32).abs()).fold(0f32, f32::max);
    let reach = if vb.amount != 0.0 { vb.lim / vb.amount.abs() * tmax } else { f32::INFINITY };
    let near = (reach.is_finite() && reach <= 192.0 && !vector_out).then(|| {
        let m = reach.ceil() as i32 + 2;
        (Patch::<V2>::new(j, m, m, |x, y| vb.vec(x, y)), Patch::<V4>::new(j, m, m, |x, y| img.texel(x, y)))
    });
    let vat = |x: i32, y: i32| near.as_ref().and_then(|(v, _)| v.get(x, y)).unwrap_or_else(|| vb.vec(x, y));
    let cat = |x: i32, y: i32| near.as_ref().and_then(|(_, c)| c.get(x, y)).unwrap_or_else(|| img.texel(x, y));
    let mask_t = cx.tile(j.b[4]);
    let inv = if a(20) == 1 { 1.0 } else { 0.0 };
    let mix_ = f(19);
    per_pixel(out, |x, y| {
        let (px, py) = (x0 + x as i32, y0 + y as i32);
        if px >= w || py >= h {
            return [0.0; 4];
        }
        let vmax = vmax[(y / 16 * (TILE / 16) + x / 16) as usize];
        let src = img.texel(px, py);
        let mut res = src;
        if vector_out {
            let v = vb.vec(px, py);
            res = [v[0], v[1], 0.0, 1.0];
        } else if vmax[0] != 0.0 || vmax[1] != 0.0 {
            let vp = vat(px, py);
            let same = (vp[0] - vmax[0]).abs() < 1e-6 && (vp[1] - vmax[1]).abs() < 1e-6;
            let mut acc = [0f32; 4];
            let mut wsum = 0f32;
            for (s, &wk) in wk.iter().enumerate() {
                let t = f12 + f11 * (s as f32 + 0.5) / n as f32;
                let q1x = (px as f32 - vmax[0] * t + 0.5).floor() as i32;
                let q1y = (py as f32 - vmax[1] * t + 0.5).floor() as i32;
                let v1 = vat(q1x, q1y);
                let w1 = clampf(1.0 - length([(v1[0] - vmax[0]) * t, (v1[1] - vmax[1]) * t]), 0.0, 1.0);
                let c1 = cat(q1x, q1y);
                let f1 = if slower(v1, vmax) { c1 } else { src };
                let c: V4 = if same {
                    std::array::from_fn(|i| w1 * c1[i] + (1.0 - w1) * f1[i])
                } else {
                    let q2x = (px as f32 - vp[0] * t + 0.5).floor() as i32;
                    let q2y = (py as f32 - vp[1] * t + 0.5).floor() as i32;
                    let v2 = vat(q2x, q2y);
                    let w2 = clampf(1.0 - length([(v2[0] - vp[0]) * t, (v2[1] - vp[1]) * t]), 0.0, 1.0);
                    let c2 = cat(q2x, q2y);
                    let f2 = if slower(v2, vp) { c2 } else { src };
                    std::array::from_fn(|i| w1 * c1[i] + (1.0 - w1) * (w2 * c2[i] + (1.0 - w2) * f2[i]))
                };
                for i in 0..4 {
                    acc[i] += c[i] * wk;
                }
                wsum += wk;
            }
            let d = wsum.max(1e-12);
            res = acc.map(|v| v / d);
        }
        let m = mask_at(mask_t, x, y, inv) * mix_;
        if m <= 0.0 {
            src
        } else if m < 1.0 {
            std::array::from_fn(|i| src[i] * (1.0 - m) + res[i] * m)
        } else {
            res
        }
    });
}
