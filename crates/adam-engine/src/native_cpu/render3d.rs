//! `k_render3d`: the Render3D node (geo3d.rs) for scenes of cards: textured or plain cards,
//! projections (cropped, occluded by other cards), lights and their shadows, the data passes
//! (depth, P, N, motion) and motion blur. Meshes are ray traced in the mesh buffer: a job whose
//! scene has one stays on the WGSL kernel (`render3d_accepts`), as does a job with points
//! (Position to Points: their fragment in a[5], b[5], a[6]), which this file does not draw.
//!
//! Aux from pad2: [instants, offset of each instant's block]; a block: [cards, antialiasing,
//! filter, near, far, meshes, mesh records offset, mesh antialiasing, camera position (3 f32),
//! pass, depth inverse, light offset, light count, ambient], then 72 words per card from 16 (see
//! the comment of the WGSL kernel and geo3d.rs).
use super::px::*;
use super::warp::wp_resample;
use super::Cx;
use crate::Job;
use adam_core::TILE;

type V3 = [f32; 3];

#[inline]
fn add3(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `v * k`, the vector by a scalar.
#[inline]
fn mul3(a: V3, k: f32) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

#[inline]
fn dot3(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn length3(a: V3) -> f32 {
    dot3(a, a).sqrt()
}

/// The blocks of the instants of the table at `tab`.
fn instants(aux: &[u32], tab: u32) -> impl Iterator<Item = u32> + '_ {
    let ns = ax(aux, tab).clamp(1, 64);
    (0..ns).map(move |k| tab.wrapping_add(ax(aux, tab + 1 + k)))
}

/// Computed here when no instant of any job has a mesh, and no job has points.
pub(super) fn render3d_accepts(jobs: &[Job], aux: &[u32]) -> bool {
    jobs.iter().all(|j| j.a[6] == crate::NONE && instants(aux, j.pad2).all(|o| ax(aux, o + 5) == 0))
}

/// The second output tile: a data pass writes float (rg in j.out, ba in pad3, which the engine
/// sets to NONE for a colour pass).
pub(super) fn render3d_second(j: &Job) -> u32 {
    j.pad3
}

/// One instant's block: its offset and each card's texture table, resolved once per job.
struct Block<'a> {
    o: u32,
    tex: Vec<TileTable<'a>>,
}

impl<'a> Block<'a> {
    fn new(cx: &Cx<'a>, o: u32, textures: bool) -> Self {
        let aux = cx.aux;
        let n = ax(aux, o).min(16);
        let tex = (0..n)
            .map(|c| {
                let b = o + 16 + c * 72;
                // a plain card or a data pass reads no texture
                let tab = if textures && ax(aux, b + 24) & 1 == 0 { o.wrapping_add(ax(aux, b + 23)) } else { crate::NONE };
                TileTable::new(cx, tab, ax(aux, b + 21), ax(aux, b + 22))
            })
            .collect();
        Self { o, tex }
    }
}

struct R3<'a> {
    aux: &'a [u32],
}

impl R3<'_> {
    #[inline]
    fn f(&self, i: u32) -> f32 {
        axf(self.aux, i)
    }

    #[inline]
    fn u(&self, i: u32) -> u32 {
        ax(self.aux, i)
    }

    #[inline]
    fn v3(&self, i: u32) -> V3 {
        [self.f(i), self.f(i + 1), self.f(i + 2)]
    }

    /// `r3_h`: the homography at aux[m] applied to p: (x, y, w).
    #[inline]
    fn h(&self, m: u32, p: [f32; 2]) -> V3 {
        [
            self.f(m) * p[0] + self.f(m + 1) * p[1] + self.f(m + 2),
            self.f(m + 3) * p[0] + self.f(m + 4) * p[1] + self.f(m + 5),
            self.f(m + 6) * p[0] + self.f(m + 7) * p[1] + self.f(m + 8),
        ]
    }

    /// `r3_occluded`: the projection does not reach this projector pixel, another card is
    /// nearer the projector.
    fn occluded(&self, o: u32, b: u32, uv: [f32; 2]) -> bool {
        let lst = o.wrapping_add(self.u(b + 25));
        // never more occluders than the aux data holds
        let n = self.u(b + 26).min((self.aux.len() / 12) as u32);
        let q0 = self.h(lst, uv);
        if q0[2] <= 0.0 {
            return false;
        }
        let st0 = [q0[0] / q0[2], q0[1] / q0[2]];
        let d0 = self.f(lst + 9) * st0[0] + self.f(lst + 10) * st0[1] + self.f(lst + 11);
        for k in 1..n {
            let e = lst.wrapping_add(k * 12);
            let q = self.h(e, uv);
            if q[2] <= 0.0 {
                continue;
            }
            let st = [q[0] / q[2], q[1] / q[2]];
            if st[0] < 0.0 || st[1] < 0.0 || st[0] > 1.0 || st[1] > 1.0 {
                continue;
            }
            let d = self.f(e + 9) * st[0] + self.f(e + 10) * st[1] + self.f(e + 11);
            if d > 0.0 && d < d0 * (1.0 - 1e-4) {
                return true;
            }
        }
        false
    }

    /// `r3_cards_block`: a card of the block between world points a and b (ends excluded).
    fn cards_block(&self, o: u32, a: V3, b: V3) -> bool {
        let n = self.u(o).min(16);
        let d = sub3(b, a);
        for c in 0..n {
            let cb = o + 16 + c * 72;
            let co = self.v3(cb + 27);
            let u = self.v3(cb + 30);
            let v = self.v3(cb + 33);
            let nr = cross3(u, v);
            let den = dot3(d, nr);
            if den.abs() < 1e-20 {
                continue;
            }
            let t = dot3(sub3(co, a), nr) / den;
            if t <= 1e-4 || t >= 0.9999 {
                continue;
            }
            let h = sub3(add3(a, mul3(d, t)), co);
            let s = dot3(h, u) / dot3(u, u);
            let w = dot3(h, v) / dot3(v, v);
            if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&w) {
                return true;
            }
        }
        false
    }

    /// `r3_lit`: the light received at world point p of normal n0 (turned towards the camera):
    /// the ambient light plus each light of the block, Lambert, shadowed by the block's cards
    /// (no meshes here); 1 when the scene is not lit.
    fn lit(&self, o: u32, p: V3, n0: V3) -> V3 {
        let nl = self.u(o + 14).min(8);
        if nl == 0 {
            return [1.0; 3];
        }
        let len = length3(n0);
        if len <= 0.0 {
            return [self.f(o + 15); 3];
        }
        let mut n = [n0[0] / len, n0[1] / len, n0[2] / len];
        if dot3(n, sub3(self.v3(o + 8), p)) < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        let mut acc = [self.f(o + 15); 3];
        for k in 0..nl {
            let b = o.wrapping_add(self.u(o + 13)).wrapping_add(k * 16);
            let kind = self.u(b);
            let lp = self.v3(b + 4);
            let ld = self.v3(b + 7);
            let mut l = ld;
            let mut atten = 1.0f32;
            let mut far_end = add3(p, mul3(ld, 50.0 * length3(sub3(p, self.v3(o + 8))).max(1e-3)));
            if kind != 0 {
                let v = sub3(lp, p);
                let dist = length3(v);
                let dm = dist.max(1e-9);
                l = [v[0] / dm, v[1] / dm, v[2] / dm];
                far_end = lp;
                let fref = self.f(b + 12);
                if fref > 0.0 {
                    let dd = dist.max(fref * 0.05);
                    atten = (fref * fref) / (dd * dd);
                }
                if kind == 2 {
                    atten *= sstep(self.f(b + 10), self.f(b + 11), dot3([-l[0], -l[1], -l[2]], ld));
                }
            }
            let ndl = dot3(n, l);
            if ndl <= 0.0 || atten <= 0.0 {
                continue;
            }
            // shadow: something between the point (lifted off its surface) and the light
            if self.u(b + 13) > 0 {
                let a = add3(p, mul3(n, 1e-4 * length3(sub3(p, self.v3(o + 8))).max(1e-3)));
                if self.cards_block(o, a, far_end) {
                    continue;
                }
            }
            acc = add3(acc, mul3(self.v3(b + 1), ndl * atten));
        }
        acc
    }

    /// `r3_pass_value`: a data pass for a surface at depth d, world point p, world normal n.
    fn pass_value(&self, o: u32, pid: u32, d: f32, p: V3, n: V3) -> V4 {
        if pid == 1 {
            // depth: distance, or its inverse (header word 12)
            return [if self.u(o + 12) == 1 { 1.0 / d.max(1e-20) } else { d }, 0.0, 0.0, 1.0];
        }
        if pid == 2 {
            return [p[0], p[1], p[2], 1.0];
        }
        let l = length3(n);
        if l <= 0.0 {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let mut nn = [n[0] / l, n[1] / l, n[2] / l];
        if dot3(nn, sub3(self.v3(o + 8), p)) < 0.0 {
            nn = [-nn[0], -nn[1], -nn[2]];
        }
        [nn[0], nn[1], nn[2], 1.0]
    }

    /// `r3_shade`: one instant's block at output pixel (x, y): the composited cards
    /// (premultiplied, without the background), or the pass value.
    fn shade(&self, blk: &Block, x: f32, y: f32) -> V4 {
        let o = blk.o;
        let aa = self.u(o + 1).max(1);
        let aa2 = aa.wrapping_mul(aa) as f32;
        let flt = self.u(o + 2);
        let pid = self.u(o + 11);
        let mut bd = 3.4e38f32;
        let mut bv = [0.0f32; 4];
        let near = self.f(o + 3);
        let far = self.f(o + 4);
        let mut cols = [[0.0f32; 4]; 24];
        let mut deps = [0.0f32; 24];
        let mut m = 0usize;
        for (c, tex) in blk.tex.iter().enumerate() {
            let b = o + 16 + c as u32 * 72;
            let fw = self.u(b + 21) as f32;
            let fh = self.u(b + 22) as f32;
            let flags = self.u(b + 24);
            // coverage: sub-pixel samples on the card, between the clipping planes (and inside
            // the projected frame when cropped)
            let mut cov = 0u32;
            let mut dsum = 0.0f32;
            for sy in 0..aa {
                for sx in 0..aa {
                    let p = [x - 0.5 + (sx as f32 + 0.5) / aa as f32, y - 0.5 + (sy as f32 + 0.5) / aa as f32];
                    let q = self.h(b + 9, p);
                    if q[2] <= 0.0 {
                        continue;
                    }
                    let st = [q[0] / q[2], q[1] / q[2]];
                    if st[0] < 0.0 || st[1] < 0.0 || st[0] > 1.0 || st[1] > 1.0 {
                        continue;
                    }
                    let d = self.f(b + 18) * st[0] + self.f(b + 19) * st[1] + self.f(b + 20);
                    if d < near || d > far {
                        continue;
                    }
                    if flags & 10 != 0 {
                        let tq = self.h(b, p);
                        if tq[2] <= 0.0 {
                            continue;
                        }
                        let uv = [tq[0] / tq[2], tq[1] / tq[2]];
                        if flags & 2 != 0 && (uv[0] < 0.0 || uv[1] < 0.0 || uv[0] > fw || uv[1] > fh) {
                            continue;
                        }
                    }
                    cov += 1;
                    dsum += d;
                }
            }
            if cov == 0 {
                continue;
            }
            // the card's unit square at the pixel centre, clamped onto it
            let st_at = || {
                let q = self.h(b + 9, [x, y]);
                let w = if q[2].abs() < 1e-20 { 1e-20 } else { q[2] };
                [clampf(q[0] / w, 0.0, 1.0), clampf(q[1] / w, 0.0, 1.0)]
            };
            let world = |st: [f32; 2]| add3(add3(self.v3(b + 27), mul3(self.v3(b + 30), st[0])), mul3(self.v3(b + 33), st[1]));
            if pid > 0 {
                let st = st_at();
                let dc = self.f(b + 18) * st[0] + self.f(b + 19) * st[1] + self.f(b + 20);
                if dc < bd {
                    bd = dc;
                    bv = self.pass_value(o, pid, dc, world(st), cross3(self.v3(b + 33), self.v3(b + 30)));
                    if pid == 4 {
                        bv = r3_mv(self.h(b + 54, st), self.h(b + 36, st), self.h(b + 45, st));
                    }
                }
                continue;
            }
            // colour at the pixel centre (kept inside the texture), filtered like a warp
            let mut col = [1.0f32; 4];
            if flags & 1 == 0 {
                let tq = self.h(b, [x, y]);
                if tq[2] <= 0.0 {
                    col = [0.0; 4];
                } else {
                    let wh = tq[2];
                    let u = tq[0] / wh;
                    let v = tq[1] / wh;
                    let ja = (self.f(b) - u * self.f(b + 6)) / wh;
                    let jb = (self.f(b + 1) - u * self.f(b + 7)) / wh;
                    let jd = (self.f(b + 3) - v * self.f(b + 6)) / wh;
                    let je = (self.f(b + 4) - v * self.f(b + 7)) / wh;
                    // occluded from the projector by a card (in projector space)
                    let hidden = flags & 4 != 0 && self.occluded(o, b, [u, v]);
                    col = if hidden {
                        [0.0; 4]
                    } else {
                        wp_resample(tex, flt, true, false, clampf(u, 0.5, fw - 0.5), clampf(v, 0.5, fh - 0.5), ja, jb, jd, je)
                    };
                }
            }
            if self.u(o + 14) > 0 {
                let l = self.lit(o, world(st_at()), cross3(self.v3(b + 33), self.v3(b + 30)));
                col = [col[0] * l[0], col[1] * l[1], col[2] * l[2], col[3]];
            }
            // sorted by depth (nearest first)
            let dd = dsum / cov as f32;
            let mut k = m;
            while k > 0 && deps[k - 1] > dd {
                deps[k] = deps[k - 1];
                cols[k] = cols[k - 1];
                k -= 1;
            }
            deps[k] = dd;
            let cv = cov as f32 / aa2;
            cols[k] = col.map(|v| v * cv);
            m += 1;
        }
        let mut acc = [0.0f32; 4];
        for col in &cols[..m] {
            let w = 1.0 - acc[3];
            acc = std::array::from_fn(|c| acc[c] + w * col[c]);
        }
        if pid > 0 {
            return bv;
        }
        acc
    }
}

/// `r3_mv`: the motion pass from full-resolution pixel positions (homogeneous) now, next and
/// previous frames: (forward x, forward y, backward x, backward y), Y up.
fn r3_mv(c: V3, n: V3, p: V3) -> V4 {
    if c[2] <= 0.0 {
        return [0.0; 4];
    }
    let cc = [c[0] / c[2], c[1] / c[2]];
    let f = if n[2] > 0.0 { [n[0] / n[2] - cc[0], n[1] / n[2] - cc[1]] } else { [0.0; 2] };
    let b = if p[2] > 0.0 { [p[0] / p[2] - cc[0], p[1] / p[2] - cc[1]] } else { [0.0; 2] };
    [f[0], -f[1], b[0], -b[1]]
}

/// `k_render3d`: a data pass (the first instant, float) or the instants averaged over the
/// background a[4].
pub(super) fn render3d_tile(j: &Job, cx: &Cx, out: &mut [u32], out2: Option<&mut [u32]>) {
    let aux = cx.aux;
    let r3 = R3 { aux };
    let tab = j.pad2;
    let o0 = tab.wrapping_add(ax(aux, tab + 1));
    let pos = |px: u32, py: u32| ((j.tx * TILE + px) as f32 + 0.5, (j.ty * TILE + py) as f32 + 0.5);
    if ax(aux, o0 + 11) > 0 {
        let blk = Block::new(cx, o0, false);
        per_pixel_f(out, out2, |px, py| {
            let (x, y) = pos(px, py);
            r3.shade(&blk, x, y)
        });
        return;
    }
    let blocks: Vec<Block> = instants(aux, tab).map(|o| Block::new(cx, o, true)).collect();
    let ns = blocks.len() as f32;
    let bg = cx.tile(j.a[4]);
    per_pixel(out, |px, py| {
        let (x, y) = pos(px, py);
        let mut acc = [0.0f32; 4];
        for blk in &blocks {
            let s = r3.shade(blk, x, y);
            acc = std::array::from_fn(|c| acc[c] + s[c]);
        }
        acc = acc.map(|v| v / ns);
        let bgc = load_or(bg, px, py, [0.0; 4]);
        let w = 1.0 - acc[3];
        std::array::from_fn(|c| acc[c] + w * bgc[c])
    });
}
