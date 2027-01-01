//! GridWarp (measured against the reference: error ≤ 0.22 px): two grids of points
//! joined by Bézier curves (source, destination). Each cell is a bicubic Bézier
//! patch (interior points from the parallelogram rule on the tangents), split into
//! `render_res` × `render_res` quads, each in two triangles (diagonal from the image's
//! bottom-left to top-right); in each triangle, interpolation is linear. The image is
//! read at the point of the source grid that matches the pixel in the destination grid.
//!
//! Coordinates: full-resolution image pixels, y down; grid rows from top
//! to bottom. Tangents of a point: 0 towards the next row, 1 towards the previous row,
//! 2 towards the next column, 3 towards the previous column (offsets from the point).

use crate::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GridPoint {
    pub pos: [f32; 2],
    pub tan: [[f32; 2]; 4],
}

/// Outputs (reference order).
pub const GRIDWARP_OUTPUTS: [&str; 5] = ["source", "source warped", "destination", "destination warped", "morph"];
/// Backgrounds (reference order).
pub const GRIDWARP_BACKGROUNDS: [&str; 4] = ["on black", "on src", "on dst", "on bg"];

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GridWarpParams {
    /// Points per side (3 to 20).
    pub divisions: u32,
    /// Grids (divisions × divisions, row by row); empty: regular grid over the image.
    pub src: Vec<GridPoint>,
    pub dst: Vec<GridPoint>,
    /// Subdivisions of each cell (submesh resolution).
    pub render_res: u32,
    /// Index into `GRIDWARP_OUTPUTS`.
    pub output: u32,
    /// Morph: position of the intermediate grid (0 source … 1 destination) and image dissolve.
    pub warp: f32,
    pub morph_mix: f32,
    /// Index into `GRIDWARP_BACKGROUNDS`; mix of the background over the warped image.
    pub background: u32,
    pub background_mix: f32,
    pub filter: String,
    /// Viewer: displayed grids.
    pub show_src: bool,
    pub show_dst: bool,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for GridWarpParams {
    fn default() -> Self {
        GridWarpParams {
            divisions: 5,
            src: Vec::new(),
            dst: Vec::new(),
            render_res: 10,
            output: 1,
            warp: 1.0,
            morph_mix: 0.0,
            background: 1,
            background_mix: 0.0,
            filter: "Cubic".into(),
            show_src: false,
            show_dst: true,
            mix: 1.0,
            mask_invert: false,
        }
    }
}

/// Regular n × n grid covering the image, tangents at a third of the cells.
pub fn regular_grid(n: u32, w: u32, h: u32) -> Vec<GridPoint> {
    let n = n.clamp(3, 20);
    let (cw, ch) = (w as f32 / (n - 1) as f32, h as f32 / (n - 1) as f32);
    let mut g = Vec::with_capacity((n * n) as usize);
    for r in 0..n {
        for c in 0..n {
            g.push(GridPoint { pos: [c as f32 * cw, r as f32 * ch], tan: [[0.0, ch / 3.0], [0.0, -ch / 3.0], [cw / 3.0, 0.0], [-cw / 3.0, 0.0]] });
        }
    }
    g
}

impl GridWarpParams {
    pub fn n(&self) -> u32 {
        self.divisions.clamp(3, 20)
    }

    /// Grids in use (regular if missing or of a size other than `divisions`).
    pub fn grids(&self, w: u32, h: u32) -> (Vec<GridPoint>, Vec<GridPoint>) {
        let n = self.n() as usize;
        let ok = |g: &Vec<GridPoint>| g.len() == n * n;
        let reg = regular_grid(n as u32, w, h);
        (if ok(&self.src) { self.src.clone() } else { reg.clone() }, if ok(&self.dst) { self.dst.clone() } else { reg })
    }

    /// Creates the regular grids if needed (node creation, `divisions` change).
    pub fn ensure(&mut self, w: u32, h: u32) {
        let (s, d) = self.grids(w, h);
        self.src = s;
        self.dst = d;
    }
}

/// Intermediate grid (morph): interpolated positions and tangents.
pub fn lerp_grid(a: &[GridPoint], b: &[GridPoint], t: f32) -> Vec<GridPoint> {
    let l = |x: [f32; 2], y: [f32; 2]| [x[0] + (y[0] - x[0]) * t, x[1] + (y[1] - x[1]) * t];
    a.iter().zip(b).map(|(p, q)| GridPoint { pos: l(p.pos, q.pos), tan: [0, 1, 2, 3].map(|k| l(p.tan[k], q.tan[k])) }).collect()
}

fn bern(t: f64) -> [f64; 4] {
    let s = 1.0 - t;
    [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t]
}

/// The 16 control points of the cell's patch (row r, column c).
fn controls(g: &[GridPoint], n: usize, r: usize, c: usize) -> [[[f64; 2]; 4]; 4] {
    let p = |rr: usize, cc: usize| g[rr * n + cc].pos.map(|v| v as f64);
    let t = |rr: usize, cc: usize, k: usize| g[rr * n + cc].tan[k].map(|v| v as f64);
    let add = |a: [f64; 2], b: [f64; 2]| [a[0] + b[0], a[1] + b[1]];
    let (p00, p10, p01, p11) = (p(r, c), p(r, c + 1), p(r + 1, c), p(r + 1, c + 1));
    let mut k = [[[0.0; 2]; 4]; 4];
    k[0][0] = p00;
    k[0][3] = p10;
    k[3][0] = p01;
    k[3][3] = p11;
    k[0][1] = add(p00, t(r, c, 2));
    k[0][2] = add(p10, t(r, c + 1, 3));
    k[3][1] = add(p01, t(r + 1, c, 2));
    k[3][2] = add(p11, t(r + 1, c + 1, 3));
    k[1][0] = add(p00, t(r, c, 0));
    k[2][0] = add(p01, t(r + 1, c, 1));
    k[1][3] = add(p10, t(r, c + 1, 0));
    k[2][3] = add(p11, t(r + 1, c + 1, 1));
    let par = |a: [f64; 2], b: [f64; 2], o: [f64; 2]| [a[0] + b[0] - o[0], a[1] + b[1] - o[1]];
    k[1][1] = par(k[0][1], k[1][0], k[0][0]);
    k[1][2] = par(k[0][2], k[1][3], k[0][3]);
    k[2][1] = par(k[3][1], k[2][0], k[3][0]);
    k[2][2] = par(k[3][2], k[2][3], k[3][3]);
    k
}

/// Mesh of a grid: for each cell, (R + 1)² vertices (v then u).
pub fn mesh(g: &[GridPoint], n: usize, res: usize) -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity((n - 1) * (n - 1) * (res + 1) * (res + 1));
    for r in 0..n - 1 {
        for c in 0..n - 1 {
            let k = controls(g, n, r, c);
            for iv in 0..=res {
                let bv = bern(iv as f64 / res as f64);
                for iu in 0..=res {
                    let bu = bern(iu as f64 / res as f64);
                    let mut p = [0.0; 2];
                    for a in 0..4 {
                        for b in 0..4 {
                            p[0] += bv[a] * bu[b] * k[a][b][0];
                            p[1] += bv[a] * bu[b] * k[a][b][1];
                        }
                    }
                    out.push(p);
                }
            }
        }
    }
    out
}

/// Triangles (destination, source): 3 destination vertices then 3 source ones.
pub fn triangles(arrive: &[GridPoint], origin: &[GridPoint], n: usize, res: usize) -> Vec<[[f64; 2]; 6]> {
    let (ma, mo) = (mesh(arrive, n, res), mesh(origin, n, res));
    let side = res + 1;
    let mut out = Vec::with_capacity((n - 1) * (n - 1) * res * res * 2);
    for cell in 0..(n - 1) * (n - 1) {
        let base = cell * side * side;
        for iv in 0..res {
            for iu in 0..res {
                let a = base + iv * side + iu;
                let (b, c, e) = (a + 1, a + side, a + side + 1);
                // reference diagonal (bottom-left → top-right of the image): rows go top to
                // bottom in Gear Comp, so it runs from corner (u1, v0) to corner (u0, v1)
                for [i, j, k] in [[a, b, c], [b, e, c]] {
                    out.push([ma[i], ma[j], ma[k], mo[i], mo[j], mo[k]]);
                }
            }
        }
    }
    out
}

/// Source point of pixel `p` (the last triangle containing it, like drawing in order).
pub fn map_point(tris: &[[[f64; 2]; 6]], p: [f64; 2]) -> Option<[f64; 2]> {
    let mut hit = None;
    for t in tris {
        let (a, b, c) = (t[0], t[1], t[2]);
        let (v0, v1) = ([b[0] - a[0], b[1] - a[1]], [c[0] - a[0], c[1] - a[1]]);
        let den = v0[0] * v1[1] - v0[1] * v1[0];
        if den.abs() < 1e-12 {
            continue;
        }
        let q = [p[0] - a[0], p[1] - a[1]];
        let l1 = (q[0] * v1[1] - q[1] * v1[0]) / den;
        let l2 = (v0[0] * q[1] - v0[1] * q[0]) / den;
        if l1 >= -1e-6 && l2 >= -1e-6 && l1 + l2 <= 1.0 + 1e-6 {
            let (o0, o1, o2) = (t[3], t[4], t[5]);
            hit = Some([o0[0] + l1 * (o1[0] - o0[0]) + l2 * (o2[0] - o0[0]), o0[1] + l1 * (o1[1] - o0[1]) + l2 * (o2[1] - o0[1])]);
        }
    }
    hit
}

/// A warped layer: triangles (at the level) and image read.
struct Layer {
    tris: Vec<[[f64; 2]; 6]>,
    input: Option<usize>,
}

impl Engine {
    /// Tiles of a GridWarp node (inputs: source, destination, background, mask).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gridwarp_eval(&mut self, gp: &GridWarpParams, node_inputs: &[Option<usize>], mask_ch: &MaskChannel, hash: u64, level: u32, missing: &[(usize, TileCoord)], key_of: &dyn Fn(TileCoord) -> TileKey, out: &mut [TileRef]) {
        let _ = hash;
        let inputs: Vec<Option<usize>> = (0..4).map(|k| node_inputs.get(k).copied().flatten()).collect();
        let Some(src_in) = inputs[0] else { return };
        let (w, h) = self.graph.size(src_in, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let n = gp.n() as usize;
        let res = gp.render_res.clamp(1, 64) as usize;
        let (gs, gd) = gp.grids(w, h);
        let k = (1u32 << level) as f64;
        let scaled = |t: Vec<[[f64; 2]; 6]>| -> Vec<[[f64; 2]; 6]> { t.into_iter().map(|tr| tr.map(|p| [p[0] / k, p[1] / k])).collect() };
        // layers depending on the output
        let mut layers: Vec<Layer> = Vec::new();
        match gp.output {
            1 => layers.push(Layer { tris: scaled(triangles(&gd, &gs, n, res)), input: Some(src_in) }),
            3 => layers.push(Layer { tris: scaled(triangles(&gs, &gd, n, res)), input: inputs[1] }),
            4 => {
                let gm = lerp_grid(&gs, &gd, gp.warp);
                layers.push(Layer { tris: scaled(triangles(&gm, &gs, n, res)), input: Some(src_in) });
                layers.push(Layer { tris: scaled(triangles(&gm, &gd, n, res)), input: inputs[1] });
            }
            _ => {}
        }
        let miss_tiles: Vec<TileCoord> = missing.iter().map(|m| m.1).collect();
        // unwarped input (mask mix), background, mask
        let srcs = self.eval(src_in, RGBA, level, &miss_tiles);
        let bg_in = match gp.output {
            0 => Some(src_in),
            2 => inputs[1],
            _ => match gp.background {
                1 => Some(src_in),
                2 => inputs[1],
                3 => inputs[2],
                _ => None,
            },
        };
        let bgs = match bg_in {
            Some(b) => self.eval(b, RGBA, level, &miss_tiles),
            None => vec![NO_TILE; miss_tiles.len()],
        };
        let masks = match inputs[3] {
            Some(m) => self.eval_mask(mask_ch, m, level, &miss_tiles),
            None => vec![NO_TILE; miss_tiles.len()],
        };
        let filter = crate::warp::filter_id(&gp.filter);
        let marg = if filter == 0 { 1.0 } else { 4.0 };
        // per layer: triangles binned by output tile, input tiles read, table
        let index: HashMap<TileCoord, usize> = miss_tiles.iter().enumerate().map(|(i, t)| (*t, i)).collect();
        let mut words: Vec<u32> = Vec::new();
        let mut layer_info: Vec<(u32, u32, u32, u32, u32)> = Vec::new(); // (tris, table, bins, w, h)
        let mut bins_of: Vec<Vec<Vec<u32>>> = Vec::new();
        for ly in &layers {
            let mut bins: Vec<Vec<u32>> = vec![Vec::new(); miss_tiles.len()];
            let mut need: std::collections::BTreeSet<(u32, u32)> = std::collections::BTreeSet::new();
            let (iw, ih) = ly.input.map(|i| self.graph.size(i, &self.sources)).unwrap_or((w, h));
            let (liw, lih) = level_size(iw, ih, level);
            let (igx, igy) = tile_grid(liw, lih);
            for (ti, tr) in ly.tris.iter().enumerate() {
                let xs = [tr[0][0], tr[1][0], tr[2][0]];
                let ys = [tr[0][1], tr[1][1], tr[2][1]];
                let (x0, x1) = (xs.iter().cloned().fold(f64::MAX, f64::min), xs.iter().cloned().fold(f64::MIN, f64::max));
                let (y0, y1) = (ys.iter().cloned().fold(f64::MAX, f64::min), ys.iter().cloned().fold(f64::MIN, f64::max));
                if x1 < 0.0 || y1 < 0.0 || x0 > lw as f64 || y0 > lh as f64 {
                    continue;
                }
                let t = TILE as f64;
                let (tx0, tx1) = ((x0 / t).floor().max(0.0) as u32, (x1 / t).floor().max(0.0) as u32);
                let (ty0, ty1) = ((y0 / t).floor().max(0.0) as u32, (y1 / t).floor().max(0.0) as u32);
                let mut used = false;
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        if let Some(&i) = index.get(&TileCoord { tx, ty }) {
                            bins[i].push(ti as u32);
                            used = true;
                        }
                    }
                }
                if used {
                    // input tiles read by this triangle (source + filter support)
                    let ox = [tr[3][0], tr[4][0], tr[5][0]];
                    let oy = [tr[3][1], tr[4][1], tr[5][1]];
                    let ax0 = ox.iter().cloned().fold(f64::MAX, f64::min) - marg;
                    let ax1 = ox.iter().cloned().fold(f64::MIN, f64::max) + marg;
                    let ay0 = oy.iter().cloned().fold(f64::MAX, f64::min) - marg;
                    let ay1 = oy.iter().cloned().fold(f64::MIN, f64::max) + marg;
                    let cl = |v: f64, m: u32| ((v / t).floor() as i64).clamp(0, m as i64 - 1) as u32;
                    if ax1 >= 0.0 && ay1 >= 0.0 && ax0 < liw as f64 && ay0 < lih as f64 {
                        for ty in cl(ay0, igy)..=cl(ay1, igy) {
                            for tx in cl(ax0, igx)..=cl(ax1, igx) {
                                need.insert((tx, ty));
                            }
                        }
                    }
                }
            }
            let need: Vec<TileCoord> = need.into_iter().map(|(tx, ty)| TileCoord { tx, ty }).collect();
            let table_words: Vec<u32> = match ly.input {
                Some(inp) if !need.is_empty() => {
                    let ins = self.eval(inp, RGBA, level, &need);
                    let map: HashMap<TileCoord, TileRef> = need.iter().copied().zip(ins).collect();
                    let (ox, oy) = (need.iter().map(|t| t.tx).min().unwrap(), need.iter().map(|t| t.ty).min().unwrap());
                    let (ex, ey) = (need.iter().map(|t| t.tx).max().unwrap() + 1, need.iter().map(|t| t.ty).max().unwrap() + 1);
                    let mut tw = vec![ox, oy, ex - ox, ey - oy];
                    for ty in oy..ey {
                        for tx in ox..ex {
                            tw.push(map.get(&TileCoord { tx, ty }).map_or(NONE, |r| r[0]));
                        }
                    }
                    tw
                }
                _ => vec![0, 0, 0, 0],
            };
            let tris_words: Vec<u32> = ly.tris.iter().flat_map(|t| t.iter().flat_map(|p| [(p[0] as f32).to_bits(), (p[1] as f32).to_bits()])).collect();
            layer_info.push((tris_words.len() as u32, table_words.len() as u32, 0, liw, lih));
            words.extend(tris_words);
            words.extend(table_words);
            bins_of.push(bins);
        }
        // header of HEAD words: [0] filter, [1] layers, [2] background present, [3] background mix, [4] morph
        // mix, [5] mix, [6] invert mask, then per layer (2 at most): start of the triangles,
        // start of the table, w, h (positions relative to the start of the block)
        const HEAD: u32 = 16;
        let mut head: Vec<u32> = vec![filter, layers.len() as u32, bg_in.is_some() as u32, gp.background_mix.to_bits(), gp.morph_mix.to_bits(), gp.mix.to_bits(), gp.mask_invert as u32];
        let mut cur = HEAD;
        for li in &layer_info {
            head.extend([cur, cur + li.0, li.3, li.4]);
            cur += li.0 + li.1;
        }
        head.resize(HEAD as usize, 0);
        // bins: right after, per layer and per tile (start relative to the block, count)
        let mut bin_pos: Vec<Vec<(u32, u32)>> = Vec::new();
        for bins in &bins_of {
            let mut pos = Vec::with_capacity(bins.len());
            for b in bins {
                pos.push((HEAD + words.len() as u32, b.len() as u32));
                words.extend(b);
            }
            bin_pos.push(pos);
        }
        let mut blk = head;
        blk.extend(words);
        let Some(off) = self.push_aux(&blk) else { return };
        let mut jobs = Vec::with_capacity(missing.len());
        for (k2, (((i, t), s), (b, m))) in missing.iter().zip(srcs).zip(bgs.into_iter().zip(masks)).enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
            j.pad2 = off;
            j.a[4] = s[0];
            j.a[5] = b[0];
            j.b[4] = m[0];
            for (l, pos) in bin_pos.iter().enumerate() {
                j.a[l * 2] = pos[k2].0;
                j.a[l * 2 + 1] = pos[k2].1;
            }
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::GridWarp, &jobs);
    }
}
