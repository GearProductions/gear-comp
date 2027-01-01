//! `k_roto`, `k_rpaint`, `k_mask`, `k_mask_combine`, `k_crypto`: the Roto shapes, the RotoPaint
//! strokes, the Mask node (its brush strokes and its combination with a connected mask) and the
//! Cryptomatte matte (and its paint strokes).
use super::px::*;
use super::Cx;
use crate::{Job, NONE};
use adam_core::TILE;

const T: usize = TILE as usize;

/// A brush stroke of the aux data, decoded once per job (`apply_stroke_list`: [ndabs, add,
/// opacity, hardness, flow, radius, 1/k] then the dabs; RotoPaint's: [ndabs, tool, opacity,
/// hardness, flow, radius, 1/k, r, g, b, a, dx, dy, e] then the dabs, with the smear's pick-up
/// offsets), with what its pixels share.
pub(super) struct Stroke {
    /// add (1) or remove; RotoPaint: the tool (0 brush, 1 clone, 2 eraser, 3 dodge, 4 burn,
    /// 5 blur, 6 sharpen, 7 smear)
    kind: u32,
    op: f32,
    hard: f32,
    ik: f32,
    /// the radius widened to a pixel, its dose gain, the reach (rr + pix)
    rr: f32,
    gain: f32,
    reach: f32,
    col: V4,
    off: [f32; 2],
    /// dodge / burn: the gain; blur / sharpen: the blur radius (level-0 pixels)
    e: f32,
    dabs: Vec<[f32; 2]>,
    /// smear: where each dab picks the image up from (offsets, level-0 pixels)
    picks: Vec<[f32; 2]>,
}

/// The `count` strokes at aux[base], `paint`: RotoPaint's layout; `pix`: 2^level.
pub(super) fn strokes(aux: &[u32], base: u32, count: u32, pix: f32, paint: bool) -> Vec<Stroke> {
    let mut o = base;
    // (a count beyond the data reads zeros on and on: bounded by the data)
    let count = count.min(aux.len() as u32);
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let nd = ax(aux, o).min(aux.len() as u32);
        let r = axf(aux, o.wrapping_add(5));
        let rr = r.max(pix);
        let mut s = Stroke {
            kind: ax(aux, o.wrapping_add(1)),
            op: axf(aux, o.wrapping_add(2)),
            hard: axf(aux, o.wrapping_add(3)),
            ik: axf(aux, o.wrapping_add(6)),
            rr,
            gain: (r * r) / (rr * rr) * axf(aux, o.wrapping_add(4)),
            reach: rr + pix,
            col: [0.0; 4],
            off: [0.0; 2],
            e: 0.0,
            dabs: Vec::with_capacity(nd as usize),
            picks: Vec::new(),
        };
        if paint {
            s.col = std::array::from_fn(|k| axf(aux, o.wrapping_add(7 + k as u32)));
            s.off = [axf(aux, o.wrapping_add(11)), axf(aux, o.wrapping_add(12))];
            s.e = axf(aux, o.wrapping_add(13));
            o = o.wrapping_add(14);
        } else {
            o = o.wrapping_add(7);
        }
        let smear = paint && s.kind == 7;
        for _ in 0..nd {
            s.dabs.push([axf(aux, o), axf(aux, o.wrapping_add(1))]);
            if smear {
                s.picks.push([axf(aux, o.wrapping_add(2)), axf(aux, o.wrapping_add(3))]);
                o = o.wrapping_add(4);
            } else {
                o = o.wrapping_add(2);
            }
        }
        out.push(s);
    }
    out
}

/// `dab_profile`.
#[inline]
fn dab_profile(t: f32, h: f32) -> f32 {
    if t >= 1.0 {
        return 0.0;
    }
    let u = clampf((t - h) / (1.0 - h).max(1e-4), 0.0, 1.0);
    (1.0 - u * u).powf(1.5)
}

/// The dabs of each stroke that can reach row `py` (level-0 y of its pixel centres): a dab
/// farther than its reach in y is farther in distance too (the length of a vector is never
/// below its |y|, in f32 too), and the shader skips it.
pub(super) fn row_dabs(strokes: &[Stroke], py: f32) -> Vec<Vec<[f32; 2]>> {
    strokes.iter().map(|s| s.dabs.iter().copied().filter(|c| !((py - c[1]).abs() >= s.reach)).collect()).collect()
}

/// The smear's pick-up offsets of the dabs `row_dabs` kept (same order).
fn row_picks(s: &Stroke, py: f32) -> Vec<[f32; 2]> {
    s.dabs.iter().zip(&s.picks).filter(|(c, _)| !((py - c[1]).abs() >= s.reach)).map(|(_, o)| *o).collect()
}

/// `RP_DIR`: the brush blur's sample directions (two turns of eight).
const RP_DIR: [[f32; 2]; 16] = [
    [1.0, 0.0],
    [0.70710677, 0.70710677],
    [0.0, 1.0],
    [-0.70710677, 0.70710677],
    [-1.0, 0.0],
    [-0.70710677, -0.70710677],
    [0.0, -1.0],
    [0.70710677, -0.70710677],
    [0.9238795, 0.38268343],
    [0.38268343, 0.9238795],
    [-0.38268343, 0.9238795],
    [-0.9238795, 0.38268343],
    [-0.9238795, -0.38268343],
    [-0.38268343, -0.9238795],
    [0.38268343, -0.9238795],
    [0.9238795, -0.38268343],
];
/// `RP_RING_W`.
const RP_RING_W: [f32; 3] = [0.8007374, 0.41111228, 0.13533528];

/// `src_blur`: q pixel centre at the level, `rad` in pixels of the level.
fn src_blur(src: &TileTable, q: [f32; 2], rad: f32) -> V4 {
    let mut acc = src.bilinear(q);
    let mut wsum = 1.0f32;
    if rad < 0.5 {
        return acc;
    }
    for ring in 0..3u32 {
        let r = rad * (ring + 1) as f32 / 3.0;
        let wt = RP_RING_W[ring as usize];
        let turn = ((ring % 2) * 8) as usize;
        for k in 0..8 {
            let d = RP_DIR[turn + k];
            let v = src.bilinear([q[0] + d[0] * r, q[1] + d[1] * r]);
            acc = std::array::from_fn(|i| acc[i] + v[i] * wt);
            wsum += wt;
        }
    }
    acc.map(|v| v / wsum)
}

/// A stroke's alpha at px (from its dabs that reach the row, in order), before its opacity.
#[inline]
fn stroke_alpha(s: &Stroke, dabs: &[[f32; 2]], px: [f32; 2], pix: f32) -> f32 {
    stroke_alpha_with(s, dabs, px, pix, |_, _| {})
}

/// `stroke_alpha`, telling `each(k, dose)` the dose of every dab k that reaches px.
#[inline]
fn stroke_alpha_with(s: &Stroke, dabs: &[[f32; 2]], px: [f32; 2], pix: f32, mut each: impl FnMut(usize, f32)) -> f32 {
    let mut a = 0.0f32;
    for (k, c) in dabs.iter().enumerate() {
        let (dx, dy) = (px[0] - c[0], px[1] - c[1]);
        let d = (dx * dx + dy * dy).sqrt();
        if d >= s.reach {
            continue;
        }
        let edge = clampf((s.rr - d) / pix + 0.5, 0.0, 1.0);
        let f = dab_profile(d / s.rr, s.hard) * edge * s.gain;
        let rest = 1.0 - f;
        let dose = if rest <= 0.0 { 1.0 } else { 1.0 - rest.powf(s.ik) };
        a += (1.0 - a) * dose;
        each(k, dose);
    }
    a
}

/// `apply_stroke_list`: the strokes added to / removed from m.
#[inline]
pub(super) fn apply_strokes(strokes: &[Stroke], dabs: &[Vec<[f32; 2]>], px: [f32; 2], pix: f32, m_in: f32) -> f32 {
    let mut m = m_in;
    for (s, d) in strokes.iter().zip(dabs) {
        let a = stroke_alpha(s, d, px, pix) * s.op;
        m = if s.kind == 1 { m + (1.0 - m) * a } else { m * (1.0 - a) };
    }
    m
}

/// The level-0 x of the pixel centres of a tile row, and its y.
pub(super) fn centres(j: &Job, y: u32, pix: f32) -> ([f32; T], f32) {
    (std::array::from_fn(|x| ((j.tx * TILE + x as u32) as f32 + 0.5) * pix), ((j.ty * TILE + y) as f32 + 0.5) * pix)
}

/// A Roto shape of the aux data: [nvertices, subtract, opacity, uniform feather, nfeather] then
/// the outline's vertices, then the feather curve's (level-0 pixels, closed).
struct Shape {
    sub: bool,
    op: f32,
    fe: f32,
    outline: Vec<[f32; 2]>,
    feather: Vec<[f32; 2]>,
}

fn shapes(aux: &[u32], base: u32, count: u32) -> Vec<Shape> {
    let mut o = base;
    let pts = |o: &mut u32, n: u32| -> Vec<[f32; 2]> {
        let v = (0..n).map(|i| [axf(aux, o.wrapping_add(2 * i)), axf(aux, o.wrapping_add(2 * i + 1))]).collect();
        *o = o.wrapping_add(n.wrapping_mul(2));
        v
    };
    (0..count.min(aux.len() as u32))
        .map(|_| {
            let (nv, nf) = (ax(aux, o).min(aux.len() as u32), ax(aux, o.wrapping_add(4)).min(aux.len() as u32));
            let (sub, op, fe) = (ax(aux, o.wrapping_add(1)) == 1, axf(aux, o.wrapping_add(2)), axf(aux, o.wrapping_add(3)));
            o = o.wrapping_add(5);
            let outline = pts(&mut o, nv);
            let feather = pts(&mut o, nf);
            Shape { sub, op, fe, outline, feather }
        })
        .collect()
}

/// `poly_inside_dist` over a row of pixels (x of their centres `xs`, all at y `py`): even-odd
/// inside, and the distance to the outline. Per pixel the same operations on the same values as
/// the shader; what an edge shares along a row (its crossing at py) computed once.
fn poly_row(pts: &[[f32; 2]], xs: &[f32; T], py: f32, inside: &mut [bool; T], dmin: &mut [f32; T]) {
    inside.fill(false);
    dmin.fill(1e30);
    let nv = pts.len();
    for i in 0..nv {
        let p0 = pts[i];
        let p1 = pts[(i + 1) % nv];
        // an edge the row does not cross toggles nothing (x < -inf is false)
        let xi = if (p0[1] > py) != (p1[1] > py) { p0[0] + (py - p0[1]) * (p1[0] - p0[0]) / (p1[1] - p0[1]) } else { f32::NEG_INFINITY };
        let e = [p1[0] - p0[0], p1[1] - p0[1]];
        let ee = (e[0] * e[0] + e[1] * e[1]).max(1e-9);
        let wy = py - p0[1];
        for x in 0..T {
            let wx = xs[x] - p0[0];
            let h = clampf((wx * e[0] + wy * e[1]) / ee, 0.0, 1.0);
            let (qx, qy) = (wx - e[0] * h, wy - e[1] * h);
            dmin[x] = dmin[x].min((qx * qx + qy * qy).sqrt());
            inside[x] ^= xs[x] < xi;
        }
    }
}

/// `k_roto`: the shapes of the tile (pad3 of them at aux[pad2]) added to / subtracted from the
/// alpha of the input a[4]; without an input, the mask in rgb too. p[0] > 0.5: the shapes' mask
/// inverted, then added to the input's alpha.
pub(super) fn roto_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let st = cx.tile(j.a[4]);
    let no_input = j.a[4] == NONE;
    let pix = (1u32 << j.level) as f32;
    let shapes = shapes(cx.aux, j.pad2, j.pad3);
    let inv = j.p[0] > 0.5;
    per_row(out, |y, row| {
        let (xs, py) = centres(j, y, pix);
        let mut src = [[0f32; 4]; T];
        load_row_or(st, y, &mut src, [0.0; 4]);
        let mut alpha: [f32; T] = std::array::from_fn(|x| if inv { 0.0 } else { src[x][3] });
        let (mut si, mut sd) = ([false; T], [0f32; T]);
        let (mut fi, mut fd) = ([false; T], [0f32; T]);
        for s in &shapes {
            poly_row(&s.outline, &xs, py, &mut si, &mut sd);
            let feathered = !s.feather.is_empty();
            if feathered {
                poly_row(&s.feather, &xs, py, &mut fi, &mut fd);
            }
            for x in 0..T {
                let cov = if feathered {
                    let (in_s, in_f) = (si[x], fi[x]);
                    if in_s && in_f {
                        clampf(0.5 + sd[x].max(fd[x]) / pix, 0.0, 1.0)
                    } else if in_s || in_f {
                        // inside the band: 1 on the inner curve, 0 on the outer curve
                        let d_out = if in_s { sd[x] } else { fd[x] };
                        let d_in = if in_s { fd[x] } else { sd[x] };
                        let t = clampf(d_out / (d_out + d_in).max(1e-6), 0.0, 1.0);
                        t * t * (3.0 - 2.0 * t)
                    } else {
                        // outside both curves: the band already reached 0 on the outer one
                        0.0
                    }
                } else {
                    let d = if si[x] { sd[x] } else { -sd[x] };
                    if s.fe > pix {
                        sstep(-s.fe, 0.0, d)
                    } else {
                        clampf(d / pix + 0.5, 0.0, 1.0)
                    }
                };
                let cov = cov * s.op;
                let a = alpha[x];
                alpha[x] = if s.sub { a * (1.0 - cov) } else { a + (1.0 - a) * cov };
            }
        }
        if inv {
            for x in 0..T {
                alpha[x] = src[x][3] + (1.0 - src[x][3]) * (1.0 - alpha[x]);
            }
        }
        for (x, v) in row.iter_mut().enumerate() {
            let a = alpha[x];
            *v = if no_input { [a; 4] } else { [src[x][0], src[x][1], src[x][2], a] };
        }
    });
}

/// `k_rpaint`: the RotoPaint strokes of the tile (pad3 of them at aux[pad2]) over the input
/// a[4]: brush (its colour), clone (the input shifted, bilinear, from the tile table at
/// aux[pad0]), eraser (the input back), dodge / burn (a gain), blur / sharpen / smear (from the
/// tile table); p[0]: the paint alone.
pub(super) fn rpaint_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let st = cx.tile(j.a[4]);
    let pix = (1u32 << j.level) as f32;
    let strokes = strokes(cx.aux, j.pad2, j.pad3, pix, true);
    let src = TileTable::new(cx, j.pad0, j.w, j.h);
    let clone_src = TileTable::new(cx, j.pad1, j.w, j.h);
    let paint_only = j.p[0] > 0.5;
    per_row(out, |y, row| {
        let (xs, py) = centres(j, y, pix);
        let dabs = row_dabs(&strokes, py);
        let picks: Vec<Vec<[f32; 2]>> = strokes.iter().map(|s| if s.kind == 7 { row_picks(s, py) } else { Vec::new() }).collect();
        for (x, v) in row.iter_mut().enumerate() {
            let orig = load_or(st, x as u32, y, [0.0; 4]);
            let px = [xs[x], py];
            let mut c = orig;
            let mut cov = 0.0f32;
            for ((s, d), pk) in strokes.iter().zip(&dabs).zip(&picks) {
                // smear: what the dabs picked up, weighted by their dose
                let mut pick = [0.0f32; 4];
                let mut pw = 0.0f32;
                let a = if s.kind == 7 {
                    stroke_alpha_with(s, d, px, pix, |k, dose| {
                        if dose > 0.0 {
                            let so = pk.get(k).copied().unwrap_or([0.0; 2]);
                            let v = src.bilinear([(px[0] + so[0]) / pix, (px[1] + so[1]) / pix]);
                            pick = std::array::from_fn(|i| pick[i] + v[i] * dose);
                            pw += dose;
                        }
                    })
                } else {
                    stroke_alpha(s, d, px, pix)
                } * s.op;
                if a <= 0.0 {
                    continue;
                }
                cov += (1.0 - cov) * a;
                c = match s.kind {
                    0 => mix4(c, s.col, a),
                    1 => mix4(c, clone_src.bilinear([(px[0] + s.off[0]) / pix, (px[1] + s.off[1]) / pix]), a),
                    3 | 4 => {
                        let g = [c[0] * s.e, c[1] * s.e, c[2] * s.e, c[3]];
                        let m = mix4(c, g, a);
                        [m[0], m[1], m[2], c[3]]
                    }
                    5 => mix4(c, src_blur(&src, [px[0] / pix, px[1] / pix], s.e / pix), a),
                    6 => {
                        let q = [px[0] / pix, px[1] / pix];
                        let sv = src.bilinear(q);
                        let bl = src_blur(&src, q, s.e / pix);
                        mix4(c, std::array::from_fn(|i| sv[i] + (sv[i] - bl[i])), a)
                    }
                    7 if pw > 0.0 => mix4(c, pick.map(|v| v / pw), a),
                    7 => c,
                    _ => mix4(c, orig, a),
                };
            }
            *v = if paint_only { [c[0] * cov, c[1] * cov, c[2] * cov, cov] } else { c };
        }
    });
}

/// `k_mask`: the Mask node's output: the received mask a[1] (its alpha; wand, then shapes), its
/// brush strokes (pad3 at aux[pad2]), inverted by p[2]; p[0]: 0 in the alpha of the input a[0],
/// 1 the mask alone, 2 a red overlay (p[3]: the input's alpha kept, for the viewer).
pub(super) fn mask_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (it, mt) = (cx.tile(j.a[0]), cx.tile(j.a[1]));
    let pix = (1u32 << j.level) as f32;
    let strokes = if j.pad3 > 0 { strokes(cx.aux, j.pad2, j.pad3, pix, false) } else { Vec::new() };
    let mode = (j.p[0] + 0.5) as u32;
    per_row(out, |y, row| {
        let (xs, py) = centres(j, y, pix);
        let dabs = row_dabs(&strokes, py);
        for (x, v) in row.iter_mut().enumerate() {
            let c = load_or(it, x as u32, y, [0.0; 4]);
            let mut m = load_or(mt, x as u32, y, [0.0; 4])[3];
            if j.pad3 > 0 {
                m = apply_strokes(&strokes, &dabs, [xs[x], py], pix, m);
            }
            if j.p[2] > 0.5 {
                m = 1.0 - m;
            }
            *v = match mode {
                1 => [m; 4],
                2 => {
                    let red = [(c[0] * 0.3 + c[1] * 0.6 + c[2] * 0.1).max(0.05) * 0.6 + 0.25, 0.02, 0.02];
                    let k = 0.55 * m;
                    [mix1(c[0], red[0], k), mix1(c[1], red[1], k), mix1(c[2], red[2], k), if j.p[3] > 0.5 { c[3] } else { m }]
                }
                _ => [c[0], c[1], c[2], m],
            };
        }
    });
}

/// `k_mask_combine`: a mask node's own result (a[4]) combined with the connected mask's alpha
/// (b[4]) by mode p[0] (0 add, 1 subtract, 2 intersect); an rgb that showed the mask follows.
pub(super) fn mask_combine_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (ot, mt) = (cx.tile(j.a[4]), cx.tile(j.b[4]));
    let mode = (j.p[0] + 0.5) as u32;
    per_row(out, |y, row| {
        let mut mask = [[0f32; 4]; T];
        load_row_or(ot, y, row, [0.0; 4]);
        load_row_or(mt, y, &mut mask, [0.0; 4]);
        for (own, mk) in row.iter_mut().zip(&mask) {
            let m = clampf(mk[3], 0.0, 1.0);
            let o = clampf(own[3], 0.0, 1.0);
            let a = match mode {
                1 => clampf(m - o, 0.0, 1.0),
                2 => o * m,
                _ => clampf(o + m, 0.0, 1.0),
            };
            let shows_mask = (0..3).all(|c| (own[c] - own[3]).abs() < 1e-4);
            *own = if shows_mask { [a; 4] } else { [own[0], own[1], own[2], a] };
        }
    });
}

/// `id_color`: the preview colour of a Cryptomatte ID.
#[inline]
fn id_color(id: u32) -> [f32; 3] {
    let h = id.wrapping_mul(2654435761);
    [((h >> 8) & 255) as f32, ((h >> 16) & 255) as f32, ((h >> 24) & 255) as f32].map(|v| v / 255.0 * 0.85 + 0.08)
}

/// `k_crypto`: the matte of the selected IDs (p[0] of them, sorted, at aux[bits of p[2]]) from
/// the ranks' float pairs (b[2r], b[2r + 1]: id0, cov0, id1, cov1), with the paint strokes (pad3
/// at aux[pad2]); output: the input a[4] with the matte as alpha (plus, a[5] and a[6], the edge
/// colours of ranks 0 and 1 of the selection), the matte alone (p[1]) or the preview (p[15]: the
/// IDs' colours, the selection in yellow).
pub(super) fn crypto_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let n = j.p[0] as u32;
    let o = j.p[2].to_bits();
    // the selection decoded once, searched as the shader searches it
    let ids: Vec<u32> = (0..n.min(aux.len() as u32)).map(|k| ax(aux, o.wrapping_add(k))).collect();
    let selected = |id: u32| -> bool {
        let (mut lo, mut hi) = (0usize, ids.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            let v = ids[mid];
            if v == id {
                return true;
            }
            if v < id {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        false
    };
    let ranks: Vec<(usize, Option<&[u32]>, Option<&[u32]>)> =
        (0..3).filter(|&r| j.b[2 * r] != NONE).map(|r| (r, cx.tile(j.b[2 * r]), cx.tile(j.b[2 * r + 1]))).collect();
    let pix = (1u32 << j.level) as f32;
    let strokes = if j.pad3 > 0 { strokes(aux, j.pad2, j.pad3, pix, false) } else { Vec::new() };
    let it = cx.tile(j.a[4]);
    let has_input = j.a[4] != NONE;
    let edge_tiles = [j.a[5], j.a[6]].map(|s| (s != NONE).then(|| cx.tile(s)).flatten());
    let yellow = [1.0, 0.85, 0.15];
    per_row(out, |y, row| {
        let (xs, py) = centres(j, y, pix);
        let dabs = row_dabs(&strokes, py);
        for (x, v) in row.iter_mut().enumerate() {
            let i = ((y * TILE + x as u32) * 2) as usize;
            let mut matte = 0.0f32;
            let mut prev = [0f32; 3];
            let mut edge = [0f32; 3];
            for &(r, s0, s1) in &ranks {
                let w = |t: Option<&[u32]>, k: usize| t.map_or(0, |t| t[i + k]);
                let ids = [w(s0, 0), w(s1, 0)];
                let covs = [f32::from_bits(w(s0, 1)), f32::from_bits(w(s1, 1))];
                for q in 0..2 {
                    if selected(ids[q]) {
                        matte += covs[q];
                        // ranks 0 and 1: their own colour in their edges, weighted by their coverage
                        if let (0, Some(t)) = (r, edge_tiles[q]) {
                            let d = load_or(Some(t), x as u32, y, [0.0; 4]);
                            for k in 0..3 {
                                edge[k] += d[k] * covs[q];
                            }
                        }
                    }
                    let c = id_color(ids[q]);
                    for k in 0..3 {
                        prev[k] += c[k] * 0.45 * covs[q];
                    }
                }
            }
            let own = edge.map(|e| e / matte.max(1e-4));
            matte = clampf(matte, 0.0, 1.0);
            if j.pad3 > 0 {
                matte = apply_strokes(&strokes, &dabs, [xs[x], py], pix, matte);
            }
            let prev: [f32; 3] = std::array::from_fn(|k| mix1(prev[k], yellow[k], matte));
            let c = if has_input { load_or(it, x as u32, y, [0.0; 4]) } else { [0.0, 0.0, 0.0, 1.0] };
            *v = if j.p[15] > 0.5 {
                [prev[0], prev[1], prev[2], matte]
            } else if j.p[1] > 0.5 {
                [matte; 4]
            } else {
                [c[0] + own[0], c[1] + own[1], c[2] + own[2], matte]
            };
        }
    });
}
