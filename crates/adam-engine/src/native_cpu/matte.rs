//! `k_matte`: the Matte node's mattes (its objects' stored mattes, their edges refined by the
//! colours) and its brush strokes.
use super::px::*;
use super::roto::{apply_strokes, centres, row_dabs, strokes};
use super::Cx;
use crate::{Job, NONE};
use adam_core::TILE;

type V3 = [f32; 3];

/// `aux_half`: half i of the halves two per word at aux[base].
#[inline]
fn aux_half(aux: &[u32], base: u32, i: u32) -> f32 {
    let w = ax(aux, base.wrapping_add(i / 2));
    half::f16::from_bits(if i & 1 == 1 { (w >> 16) as u16 } else { w as u16 }).to_f32()
}

/// `matte_bilinear`: a plane of w × h halves at aux[base], bilinear at the normalised position n.
#[inline]
fn matte_bilinear(aux: &[u32], base: u32, w: i32, h: i32, n: [f32; 2]) -> f32 {
    let u = n[0] * w as f32 - 0.5;
    let t = n[1] * h as f32 - 0.5;
    let x0 = u.floor() as i32;
    let y0 = t.floor() as i32;
    let fx = u - x0 as f32;
    let fy = t - y0 as f32;
    let cl = |v: i32, hi: i32| v.max(0).min(hi);
    let xa = cl(x0, w.wrapping_sub(1));
    let xb = cl(x0.wrapping_add(1), w.wrapping_sub(1));
    let ya = cl(y0, h.wrapping_sub(1));
    let yb = cl(y0.wrapping_add(1), h.wrapping_sub(1));
    let at = |y: i32, x: i32| aux_half(aux, base, y.wrapping_mul(w).wrapping_add(x) as u32);
    let top = mix1(at(ya, xa), at(ya, xb), fx);
    let bot = mix1(at(yb, xa), at(yb, xb), fx);
    mix1(top, bot, fy)
}

/// An object's colour maps (cw × ch cells of 8 rgb, `matte_cell`), decoded once per job.
struct Grid {
    cw: i32,
    ch: i32,
    cells: Vec<[V3; 8]>,
}

impl Grid {
    fn new(aux: &[u32], base: u32, cw: i32, ch: i32) -> Self {
        let n = (cw.max(0) as u64 * ch.max(0) as u64).min(aux.len() as u64) as u32;
        let cells = (0..n)
            .map(|c| std::array::from_fn(|k| std::array::from_fn(|i| aux_half(aux, base, c.wrapping_mul(24).wrapping_add(k as u32 * 3 + i as u32)))))
            .collect();
        Self { cw, ch, cells }
    }

    /// `matte_cell`, all 8 colours (0 beyond the data, as aux reads there).
    #[inline]
    fn cell(&self, x: i32, y: i32) -> [V3; 8] {
        let c = y.max(0).min(self.ch.wrapping_sub(1)).wrapping_mul(self.cw).wrapping_add(x.max(0).min(self.cw.wrapping_sub(1)));
        self.cells.get(c as u32 as usize).copied().unwrap_or([[0.0; 3]; 8])
    }

    /// `matte_colour` for the 8 colours at the normalised position n.
    fn colours(&self, n: [f32; 2]) -> [V3; 8] {
        let u = n[0] * self.cw as f32 - 0.5;
        let t = n[1] * self.ch as f32 - 0.5;
        let x0 = u.floor() as i32;
        let y0 = t.floor() as i32;
        let fx = u - x0 as f32;
        let fy = t - y0 as f32;
        let (a, b) = (self.cell(x0, y0), self.cell(x0.wrapping_add(1), y0));
        let (c, d) = (self.cell(x0, y0.wrapping_add(1)), self.cell(x0.wrapping_add(1), y0.wrapping_add(1)));
        std::array::from_fn(|k| {
            std::array::from_fn(|i| {
                let top = mix1(a[k][i], b[k][i], fx);
                let bot = mix1(c[k][i], d[k][i], fx);
                mix1(top, bot, fy)
            })
        })
    }
}

#[inline]
fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn length3(a: V3) -> f32 {
    dot3(a, a).sqrt()
}

/// `matte_share`: the share of b rather than a in c.
#[inline]
fn matte_share(c: V3, b: V3, a: V3) -> f32 {
    let d = sub3(b, a);
    clampf(dot3(sub3(c, a), d) / dot3(d, d).max(1e-8), 0.0, 1.0)
}

#[inline]
fn matte_to_segment(c: V3, a: V3, b: V3) -> f32 {
    let s = matte_share(c, b, a);
    length3(sub3(c, std::array::from_fn(|i| mix1(a[i], b[i], s))))
}

/// `matte_to_line`: the distance from c to the line through a and b, up to a segment past each end.
#[inline]
fn matte_to_line(c: V3, a: V3, b: V3) -> f32 {
    let d = sub3(b, a);
    let t = clampf(dot3(sub3(c, a), d) / dot3(d, d).max(1e-8), -1.0, 2.0);
    let ca = sub3(c, a);
    length3([ca[0] - t * d[0], ca[1] - t * d[1], ca[2] - t * d[2]])
}

/// `matte_pair`: the object's colour and the rest's whose line is nearest c.
fn matte_pair(c: V3, col: &[V3; 8]) -> [V3; 2] {
    let mut best = [col[0], col[4]];
    let mut best_res = 3.0e38f32;
    for i in 0..4 {
        for k in 4..8 {
            let res = matte_to_line(c, col[k], col[i]);
            if res < best_res {
                best = [col[i], col[k]];
                best_res = res;
            }
        }
    }
    best
}

#[inline]
fn matte_clip(a: f32) -> f32 {
    clampf((a - 0.04) / 0.92, 0.0, 1.0)
}

/// `matte_colour_share`: the object's share in c and how far it can be trusted.
fn matte_colour_share(c: V3, col: &[V3; 8]) -> [f32; 2] {
    let mut best = [0f32; 2];
    let mut best_res = 3.0e38f32;
    let mut span = 0f32;
    for i in 0..4 {
        for k in 4..8 {
            let (s, o) = (col[i], col[k]);
            let so = sub3(s, o);
            let dd = dot3(so, so);
            span = span.max(dd.sqrt());
            let res = matte_to_line(c, o, s);
            if res < best_res {
                let contrast = smoothstep(0.005, 0.03, dd / (dot3(s, s) + dot3(o, o) + 1e-4));
                let fit = 1.0 - smoothstep(0.15, 0.4, res / dd.sqrt().max(1e-4));
                best = [matte_clip(matte_share(c, s, o)), contrast * fit];
                best_res = res;
            }
        }
    }
    for side in [0usize, 4] {
        for a in 0..4 {
            for b in a + 1..4 {
                let res = matte_to_segment(c, col[side + a], col[side + b]);
                if res < best_res * 1.2 {
                    best = [if side == 0 { 1.0 } else { 0.0 }, 1.0 - smoothstep(0.15, 0.4, res / span.max(1e-4))];
                    best_res = res;
                }
            }
        }
    }
    best
}

/// An object of the job's table (aux[pad2 + 8k]: data offset, matte w, h, colour grid w, h, alpha
/// range low, high, refinement amount).
struct Object {
    base: u32,
    mw: i32,
    mh: i32,
    lo: f32,
    hi: f32,
    amount: f32,
    /// the colour maps (cw > 0) and the plane offset of the zone
    grid: Option<Grid>,
    plane: u32,
}

/// `k_matte`: the Matte node over the input a[4] (see the WGSL for the outputs p[0], invert p[1],
/// decontamination p[2]); its objects: pad3 lines at aux[pad2]; brush strokes: b[1] at aux[b[0]]
/// where the colours decide, b[3] at aux[b[2]] added to / removed from the matte.
pub(super) fn matte_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let st = cx.tile(j.a[4]);
    let has_input = j.a[4] != NONE;
    let pix = (1u32 << j.level) as f32;
    let objects: Vec<Object> = (0..j.pad3.min(aux.len() as u32))
        .map(|k| {
            let o = j.pad2.wrapping_add(k.wrapping_mul(8));
            let base = ax(aux, o);
            let (mw, mh, cw, ch) = (ax(aux, o + 1) as i32, ax(aux, o + 2) as i32, ax(aux, o + 3) as i32, ax(aux, o + 4) as i32);
            let plane = (mw as u32).wrapping_mul(mh as u32).wrapping_add(1) / 2;
            let grid = (cw > 0).then(|| Grid::new(aux, base.wrapping_add(plane.wrapping_mul(2)), cw, ch));
            Object { base, mw, mh, lo: axf(aux, o + 5), hi: axf(aux, o + 6), amount: axf(aux, o + 7), grid, plane }
        })
        .collect();
    let refine = if j.b[1] > 0 && j.b[1] != NONE { strokes(aux, j.b[0], j.b[1], pix, false) } else { Vec::new() };
    let paint = if j.b[3] > 0 && j.b[3] != NONE { strokes(aux, j.b[2], j.b[3], pix, false) } else { Vec::new() };
    let decontaminate = j.p[0] < 1.5 && j.p[2] > 0.0;
    let wx = TILE.min(j.w.wrapping_sub(j.tx * TILE)).wrapping_sub(1) as i32;
    let wy = TILE.min(j.h.wrapping_sub(j.ty * TILE)).wrapping_sub(1) as i32;
    per_row(out, |y, row| {
        let (xs, py) = centres(j, y, pix);
        let (rd, pd) = (row_dabs(&refine, py), row_dabs(&paint, py));
        for (x, res) in row.iter_mut().enumerate() {
            let v = load_or(st, x as u32, y, [0.0; 4]);
            let n = [((j.tx * TILE + x as u32) as f32 + 0.5) / j.w as f32, ((j.ty * TILE + y) as f32 + 0.5) / j.h as f32];
            let px = [xs[x], py];
            // the refining brush: where the colours decide, for every object
            let painted = if refine.is_empty() { 0.0 } else { apply_strokes(&refine, &rd, px, pix, 0.0) };
            // the colour averaged over 3 × 3 pixels (the image's grain), within the tile
            let mut avg = [v[0], v[1], v[2]];
            if has_input {
                avg = [0.0; 3];
                for q in 0..9i32 {
                    let sx = (x as i32 + q % 3 - 1).max(0).min(wx) as u32;
                    let sy = (y as i32 + q / 3 - 1).max(0).min(wy) as u32;
                    let c = load_or(st, sx, sy, [0.0; 4]);
                    for i in 0..3 {
                        avg[i] += c[i] / 9.0;
                    }
                }
            }
            let mut m = 0f32;
            let (mut kept, mut spill, mut share) = ([0f32; 3], [0f32; 3], 0f32);
            for ob in &objects {
                let mut mk = clampf((matte_bilinear(aux, ob.base, ob.mw, ob.mh, n) - ob.lo) / (ob.hi - ob.lo).max(1e-6), 0.0, 1.0);
                if let Some(grid) = &ob.grid {
                    // outside the zone the model's matte firmed up
                    mk = mix1(mk, smoothstep(0.3, 0.7, mk), ob.amount);
                    let edge = (matte_bilinear(aux, ob.base.wrapping_add(ob.plane), ob.mw, ob.mh, n) * ob.amount).max(painted);
                    if edge > 0.0 || decontaminate {
                        let col = grid.colours(n);
                        let a = matte_colour_share(avg, &col);
                        if edge > 0.0 {
                            mk = mix1(mk, a[0], edge * a[1]);
                        }
                        if decontaminate && mk > m {
                            let pair = matte_pair(avg, &col);
                            kept = pair[0];
                            spill = sub3(pair[0], pair[1]);
                            share = mix1(mk, a[0], a[1]);
                        }
                    }
                }
                m = m.max(mk);
            }
            if !paint.is_empty() {
                m = apply_strokes(&paint, &pd, px, pix, m);
            }
            if j.p[1] > 0.5 {
                m = 1.0 - m;
                kept = sub3(kept, spill);
                spill = spill.map(|s| -s);
                share = 1.0 - share;
            }
            let mut rgb = [v[0], v[1], v[2]];
            if decontaminate {
                let amount = j.p[2] * clampf(m * 20.0, 0.0, 1.0);
                rgb = std::array::from_fn(|i| clampf(v[i] + (1.0 - share) * spill[i] * amount, v[i].min(kept[i]), v[i].max(kept[i])));
            }
            *res = if j.p[0] > 2.5 {
                // outside darkened, inside tinted red
                let tint = [1.0, 0.2, 0.15];
                let c: V3 = std::array::from_fn(|i| mix1(v[i] * 0.3, mix1(v[i], tint[i], 0.35), m));
                [c[0], c[1], c[2], v[3]]
            } else if j.p[0] > 1.5 {
                [m; 4]
            } else if j.p[0] > 0.5 {
                [rgb[0] * m, rgb[1] * m, rgb[2] * m, m]
            } else {
                [rgb[0], rgb[1], rgb[2], m]
            };
        }
    });
}
