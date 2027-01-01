//! Decal: an image (map) laid onto a part of the render picked by Cryptomatte, in 3D
//! from the P pass (world position), lit by the part's diffuse passes.
//!
//! The map is projected onto a world plane (centre, u and v axes, size) fitted
//! automatically to the part: principal component analysis of the P positions of the
//! selection, axes oriented like the screen (u to the right, v up), map
//! inscribed in the part at its width / height ratio. The decal therefore sticks to the part
//! when the camera moves.

use crate::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct DecalParams {
    /// Cryptomatte: base layer name (e.g. `crypto_obj`) and selected objects.
    pub layer: String,
    pub selection: Vec<String>,
    pub p_layer: String,
    pub n_layer: String,
    /// Decal frame (world): centre, unit axes, size (scene units).
    pub center: [f32; 3],
    pub axis_u: [f32; 3],
    pub axis_v: [f32; 3],
    pub size: [f32; 2],
    /// Frame computed for the current selection (otherwise: to be recomputed).
    pub fitted: bool,
    /// Pixels (full resolution) per scene unit along u: map level.
    pub px_per_unit: f32,
    /// Fine placement: offset (fraction of the size), rotation (degrees), scale.
    pub offset: [f32; 2],
    pub rotate: f32,
    pub scale: f32,
    pub flip_u: bool,
    pub flip_v: bool,
    /// Repeat the map (pattern) instead of a single image.
    pub tile: bool,
    /// 0 lit surface (diffuse light of the part; also covers its emission),
    /// 1 emissive (replaces the emission: screen, sign…), 2 over (unlit).
    pub mode: u32,
    /// Emission intensity in emissive mode (EV).
    pub emission: f32,
    pub opacity: f32,
    pub mix: f32,
    pub mask_invert: bool,
    /// 0 result, 1 decal only, 2 part mask.
    pub view: u32,
}

impl Default for DecalParams {
    fn default() -> Self {
        DecalParams {
            layer: "crypto_obj".into(),
            selection: Vec::new(),
            p_layer: "P".into(),
            n_layer: "N".into(),
            center: [0.0; 3],
            axis_u: [1.0, 0.0, 0.0],
            axis_v: [0.0, 1.0, 0.0],
            size: [1.0, 1.0],
            fitted: false,
            px_per_unit: 100.0,
            offset: [0.0; 2],
            rotate: 0.0,
            scale: 1.0,
            flip_u: false,
            flip_v: false,
            tile: false,
            mode: 0,
            emission: 0.0,
            opacity: 1.0,
            mix: 1.0,
            mask_invert: false,
            view: 0,
        }
    }
}

/// Frame fitted to a part.
#[derive(Clone, Debug)]
pub struct DecalFit {
    pub center: [f32; 3],
    pub axis_u: [f32; 3],
    pub axis_v: [f32; 3],
    /// Extent of the part along u and v.
    pub extent: [f32; 2],
    pub px_per_unit: f32,
    /// The part emits more light than it receives (screen, sign): emissive mode.
    pub emissive: bool,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Eigenvectors of a symmetric 3×3 matrix (Jacobi), decreasing eigenvalues.
fn eigen_sym(mut a: [[f64; 3]; 3]) -> [([f64; 3], f64); 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        let (mut p, mut q, mut big) = (0, 1, 0.0);
        for i in 0..3 {
            for j in i + 1..3 {
                if a[i][j].abs() > big {
                    big = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if big < 1e-14 {
            break;
        }
        let th = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
        let (c, s) = (th.cos(), th.sin());
        for k in 0..3 {
            let (akp, akq) = (a[k][p], a[k][q]);
            a[k][p] = c * akp - s * akq;
            a[k][q] = s * akp + c * akq;
        }
        for k in 0..3 {
            let (apk, aqk) = (a[p][k], a[q][k]);
            a[p][k] = c * apk - s * aqk;
            a[q][k] = s * apk + c * aqk;
        }
        for row in v.iter_mut() {
            let (vp, vq) = (row[p], row[q]);
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }
    let mut out = [0, 1, 2].map(|i| ([v[0][i], v[1][i], v[2][i]], a[i][i]));
    out.sort_by(|x, y| y.1.total_cmp(&x.1));
    out
}

fn norm(v: [f64; 3]) -> [f64; 3] {
    let l = dot(v, v).sqrt().max(1e-30);
    v.map(|x| x / l)
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Solves A x = b (symmetric 3×3), slightly regularized.
fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    let tr = (a[0][0] + a[1][1] + a[2][2]).abs().max(1e-30);
    let mut m = a;
    for i in 0..3 {
        m[i][i] += tr * 1e-6;
    }
    let det = |m: &[[f64; 3]; 3]| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let d = det(&m);
    if d.abs() < 1e-300 {
        return [0.0; 3];
    }
    [0, 1, 2].map(|k| {
        let mut mk = m;
        for i in 0..3 {
            mk[i][k] = b[i];
        }
        det(&mk) / d
    })
}

/// Frame of a part from its points: (world position, normal, pixel x, pixel y) at
/// level `level`. Decal normal = mean normal of the part (otherwise the smallest axis
/// of its positions); u = the "screen right" direction on that plane, v = "up".
pub fn fit_points(pts: &[([f64; 3], [f64; 3], f64, f64)], level: u32) -> Option<DecalFit> {
    // a position or normal that is not a number (an empty pixel of the pass) is left out: one made
    // the whole fit NaN
    let pts: Vec<([f64; 3], [f64; 3], f64, f64)> = pts.iter().filter(|(p, n, _, _)| p.iter().chain(n).all(|v| v.is_finite())).copied().collect();
    let pts = &pts[..];
    if pts.len() < 8 {
        return None;
    }
    let n = pts.len() as f64;
    let mut c = [0.0; 3];
    let mut mn = [0.0; 3];
    for (p, nr, _, _) in pts {
        for k in 0..3 {
            c[k] += p[k] / n;
            mn[k] += nr[k] / n;
        }
    }
    let mut cov = [[0.0; 3]; 3];
    let (mut gx, mut gy) = ([0.0; 3], [0.0; 3]);
    let (mx, my) = (pts.iter().map(|q| q.2).sum::<f64>() / n, pts.iter().map(|q| q.3).sum::<f64>() / n);
    for (p, _, x, y) in pts {
        let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j] / n;
            }
            gx[i] += d[i] * (x - mx) / n;
            gy[i] += d[i] * (y - my) / n;
        }
    }
    let w = if dot(mn, mn) > 1e-6 { norm(mn) } else { eigen_sym(cov)[2].0 };
    // world directions along which the screen goes right / down (least squares)
    let ax = solve3(cov, gx);
    let ay = solve3(cov, gy);
    let on_plane = |v: [f64; 3]| {
        let k = dot(v, w);
        [v[0] - k * w[0], v[1] - k * w[1], v[2] - k * w[2]]
    };
    let mut u = on_plane(ax);
    if dot(u, u) < 1e-24 {
        u = on_plane(eigen_sym(cov)[0].0);
    }
    let u = norm(u);
    let mut v = norm(cross(w, u));
    // v towards the top of the screen (image y points down)
    if dot(v, ay) > 0.0 {
        v = v.map(|x| -x);
    }
    let span = |ax: [f64; 3]| -> (f64, f64) {
        let mut s: Vec<f64> = pts.iter().map(|(p, _, _, _)| dot([p[0] - c[0], p[1] - c[1], p[2] - c[2]], ax)).collect();
        s.sort_by(|a, b| a.total_cmp(b));
        let at = |q: f64| s[((s.len() - 1) as f64 * q).round() as usize];
        (at(0.01), at(0.99))
    };
    let (u0, u1) = span(u);
    let (v0, v1) = span(v);
    let center = [0, 1, 2].map(|k| c[k] + u[k] * (u0 + u1) * 0.5 + v[k] * (v0 + v1) * 0.5);
    let mut xs: Vec<f64> = pts.iter().map(|q| q.2).collect();
    xs.sort_by(|a, b| a.total_cmp(b));
    let px_span = (xs[(xs.len() - 1) * 99 / 100] - xs[(xs.len() - 1) / 100]).max(1.0) * (1u32 << level) as f64;
    Some(DecalFit {
        center: center.map(|x| x as f32),
        axis_u: u.map(|x| x as f32),
        axis_v: v.map(|x| x as f32),
        extent: [(u1 - u0) as f32, (v1 - v0) as f32],
        px_per_unit: (px_span / (u1 - u0).max(1e-9)) as f32,
        emissive: false,
    })
}

impl Engine {
    /// Frame of decal `n` fitted to its Cryptomatte selection (P positions read from a
    /// reduced image, ≤ 1024 px). Call outside of an image in progress.
    pub fn decal_fit(&mut self, n: usize) -> Option<DecalFit> {
        let node = self.graph.get(n)?.clone();
        let NodeKind::Decal(dp) = &node.kind else { return None };
        let main = node.inputs.first().copied().flatten()?;
        let aov = node.inputs.get(2).copied().flatten().unwrap_or(main);
        let ids = self.crypto_ids(aov, &dp.layer, &dp.selection);
        if ids.is_empty() {
            return None;
        }
        let (w, h) = self.graph.size(aov, &self.sources);
        let top = level_count(w, h) - 1;
        let level = (0..=top).find(|&l| {
            let (a, b) = level_size(w, h, l);
            a.max(b) <= 1024
        })?;
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let layers = self.graph.layers(aov, &self.sources);
        let has = |name: &str| layers.iter().any(|l| l.name == name);
        if !has(&dp.p_layer) {
            return None;
        }
        let pfloat = self.layer_is_float(aov, &dp.p_layer);
        let has_n = has(&dp.n_layer);
        let nfloat = has_n && self.layer_is_float(aov, &dp.n_layer);
        self.begin_frame();
        let p_refs = self.eval(aov, &dp.p_layer, level, &tiles);
        let n_refs = if has_n { self.eval(aov, &dp.n_layer, level, &tiles) } else { vec![NO_TILE; tiles.len()] };
        // emitted light and received diffuse light (mode choice)
        let lum_layers: Vec<Vec<TileRef>> = ["emission", "diffuse_direct", "diffuse_indirect"]
            .iter()
            .map(|l| if has(l) { self.eval(aov, l, level, &tiles) } else { vec![NO_TILE; tiles.len()] })
            .collect();
        let ranks: Vec<Vec<TileRef>> = (0..3)
            .map(|r| format!("{}{r:02}", dp.layer))
            .filter(|name| has(name))
            .map(|name| self.eval(aov, &name, level, &tiles))
            .collect();
        self.end_frame();
        let first = |v: &[TileRef]| v.iter().map(|r| r[0]).collect::<Vec<u32>>();
        let second = |v: &[TileRef]| v.iter().map(|r| r[1]).collect::<Vec<u32>>();
        let read = |e: &mut Engine, slots: Vec<u32>| e.read_tiles_half(&slots.iter().map(|s| [*s, NONE]).collect::<Vec<_>>());
        let p0 = read(self, first(&p_refs));
        let p1 = if pfloat { read(self, second(&p_refs)) } else { Vec::new() };
        let n0 = if has_n { read(self, first(&n_refs)) } else { Vec::new() };
        let lums: Vec<Vec<Vec<u32>>> = lum_layers.iter().map(|r| read(self, first(r))).collect();
        let (mut emit, mut recv) = (0f64, 0f64);
        let n1 = if nfloat { read(self, second(&n_refs)) } else { Vec::new() };
        let rk: Vec<(Vec<Vec<u32>>, Vec<Vec<u32>>)> = ranks.iter().map(|r| (read(self, first(r)), read(self, second(r)))).collect();
        let t = TILE as usize;
        let hf = |b: u32| half::f16::from_bits(b as u16).to_f32();
        let mut pts: Vec<([f64; 3], [f64; 3], f64, f64)> = Vec::new();
        for (k, tc) in tiles.iter().enumerate() {
            if p0[k].is_empty() {
                continue;
            }
            for py in 0..t.min(lh as usize - tc.ty as usize * t) {
                for px in 0..t.min(lw as usize - tc.tx as usize * t) {
                    let i = (py * t + px) * 2;
                    let mut cov = 0f32;
                    for (s0, s1) in &rk {
                        for (ws, off) in [(&s0[k], 0usize), (&s1[k], 0usize)] {
                            if ws.is_empty() {
                                continue;
                            }
                            let (id, cv) = (ws[i + off], f32::from_bits(ws[i + off + 1]));
                            if ids.contains(&id) {
                                cov += cv;
                            }
                        }
                    }
                    if cov < 0.5 {
                        continue;
                    }
                    let p = if pfloat {
                        [f32::from_bits(p0[k][i]), f32::from_bits(p0[k][i + 1]), f32::from_bits(p1[k][i])]
                    } else {
                        [hf(p0[k][i]), hf(p0[k][i] >> 16), hf(p0[k][i + 1])]
                    };
                    let nr = if !has_n || n0[k].is_empty() {
                        [0.0f32; 3]
                    } else if nfloat {
                        [f32::from_bits(n0[k][i]), f32::from_bits(n0[k][i + 1]), f32::from_bits(n1[k][i])]
                    } else {
                        [hf(n0[k][i]), hf(n0[k][i] >> 16), hf(n0[k][i + 1])]
                    };
                    let x = (tc.tx as usize * t + px) as f64;
                    let y = (tc.ty as usize * t + py) as f64;
                    pts.push((p.map(|v| v as f64), nr.map(|v| v as f64), x, y));
                    let lum = |ws: &Vec<Vec<u32>>| -> f64 {
                        ws.get(k).filter(|w| !w.is_empty()).map_or(0.0, |w| (hf(w[i]) + hf(w[i] >> 16) + hf(w[i + 1])) as f64)
                    };
                    emit += lum(&lums[0]);
                    recv += lum(&lums[1]) + lum(&lums[2]);
                }
            }
        }
        fit_points(&pts, level).map(|mut f| {
            f.emissive = emit > recv;
            f
        })
    }
}

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decal_eval(&mut self, inputs: &[Option<usize>], nhash: u64, dp: &DecalParams, inp: usize, level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let aov = inputs.get(2).copied().flatten().unwrap_or(inp);
        let map = inputs.get(1).copied().flatten();
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let layers = self.graph.layers(aov, &self.sources);
        let has = |name: &str| layers.iter().any(|l| l.name == name);
        let src = self.eval(inp, RGBA, level, tiles);
        let layer = |e: &mut Engine, name: &str| if has(name) { e.eval(aov, name, level, tiles) } else { vec![NO_TILE; tiles.len()] };
        let p_t = layer(self, &dp.p_layer.clone());
        let n_t = layer(self, &dp.n_layer.clone());
        let dd = layer(self, "diffuse_direct");
        let di = layer(self, "diffuse_indirect");
        let alb = layer(self, "diffuse_albedo");
        let emi = layer(self, "emission");
        let ranks: Vec<Vec<TileRef>> = (0..3).map(|r| format!("{}{r:02}", dp.layer)).map(|n| layer(self, &n)).collect();
        let masks = match inputs.get(3).copied().flatten() {
            Some(mk) => self.eval(mk, RGBA, level, tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        // part mask: the Cryptomatte kernel in "matte only"
        let ids = self.crypto_ids(aov, &dp.layer, &dp.selection);
        let mut pc = [0.0f32; 16];
        (pc[0], pc[2]) = self.crypto_id_list(&ids);
        pc[1] = 1.0;
        let mhash = hash_words(&[nhash, 0xDEC1]);
        let mut matte = vec![NO_TILE; tiles.len()];
        let mut jobs = Vec::new();
        for (k, t) in tiles.iter().enumerate() {
            let key = TileKey { hash: mhash, level, tx: t.tx, ty: t.ty, part: 0 };
            if let Some(r) = self.lookup(key, false) {
                matte[k] = r;
                continue;
            }
            let Some(r) = self.alloc_ref(key, false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, pc);
            for (rank, refs) in ranks.iter().enumerate() {
                j.b[2 * rank] = refs[k][0];
                j.b[2 * rank + 1] = refs[k][1];
            }
            jobs.push(j);
            matte[k] = r;
        }
        if !jobs.is_empty() {
            self.dispatch(Kernel::Crypto, &jobs);
        }
        // the map, at the level matching its on-screen size
        let (mut mtab, mut mw, mut mh) = (NONE, 0u32, 0u32);
        if let Some(mn) = map {
            let (mw0, mh0) = self.graph.size(mn, &self.sources);
            if mw0 > 1 && mh0 > 1 {
                let on_screen = (dp.size[0] * dp.px_per_unit * dp.scale).max(1.0) / (1u32 << level) as f32;
                let ratio = mw0 as f32 / on_screen;
                // one level sharper than the on-screen size (bicubic filter): the map stays HD
                let lm = ((ratio.max(1.0).log2().floor() as i32 - 1).max(0) as u32).min(level_count(mw0, mh0) - 1);
                (mw, mh) = level_size(mw0, mh0, lm);
                let (gx, gy) = tile_grid(mw, mh);
                let all: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
                let refs = self.eval(mn, RGBA, lm, &all);
                let m: HashMap<TileCoord, TileRef> = all.iter().copied().zip(refs).collect();
                mtab = self.map_table(&m, gx, gy);
            }
        }
        let f = |v: f32| v.to_bits();
        let (cs, sn) = (dp.rotate.to_radians().cos(), dp.rotate.to_radians().sin());
        let flags = dp.tile as u32 | (dp.flip_u as u32) << 1 | (dp.flip_v as u32) << 2 | dp.mode.min(2) << 3;
        let mut blk = vec![self.layer_is_float(aov, &dp.p_layer) as u32, self.layer_is_float(aov, &dp.n_layer) as u32, mtab, mw, mh];
        blk.extend(dp.center.iter().chain(&dp.axis_u).chain(&dp.axis_v).map(|v| f(*v)));
        blk.extend([f(dp.size[0].max(1e-6)), f(dp.size[1].max(1e-6)), f(dp.offset[0]), f(dp.offset[1]), f(cs), f(sn), f(dp.scale), flags, f(dp.opacity), f(dp.mix), f(dp.mask_invert as u32 as f32), dp.view, f(2f32.powf(dp.emission))]);
        // camera ray: exact position on the decal plane (the half-float P pass has steps)
        match self.render_camera(aov) {
            Some(c) => {
                blk.push(1);
                blk.extend(c.inv.iter().map(|v| f(*v as f32)));
                blk.extend(c.eye.iter().map(|v| f(*v as f32)));
                blk.extend([f(c.width as f32), f(c.height as f32)]);
            }
            None => blk.push(0),
        }
        let Some(bo) = self.push_aux(&blk) else { return vec![NO_TILE; tiles.len()] };
        let mut out = vec![NO_TILE; tiles.len()];
        let mut jobs = Vec::with_capacity(tiles.len());
        for (k, t) in tiles.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
            j.a[4] = src[k][0];
            j.a[0] = p_t[k][0];
            j.a[1] = p_t[k][1];
            j.a[2] = n_t[k][0];
            j.a[3] = n_t[k][1];
            j.b[0] = dd[k][0];
            j.b[1] = di[k][0];
            j.b[2] = alb[k][0];
            j.b[3] = matte[k][0];
            j.b[4] = masks[k][0];
            j.b[5] = emi[k][0];
            j.pad2 = bo;
            jobs.push(j);
            out[k] = r;
        }
        self.dispatch(Kernel::Decal, &jobs);
        out
    }
}

/// Camera of a render (EXR `worldToNDC` metadata): exact ray for every pixel, without
/// depending on the precision of the P pass (often half).
#[derive(Clone, Debug)]
pub struct RenderCamera {
    /// Inverse of worldToNDC (row convention: [x y z 1] · M).
    pub inv: [f64; 16],
    /// Optical centre (world).
    pub eye: [f64; 3],
    /// Full-resolution image size.
    pub width: u32,
    pub height: u32,
}

fn inv4(m: &[f64; 16]) -> Option<[f64; 16]> {
    let mut a = [[0.0; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            a[r][c] = m[r * 4 + c];
        }
        a[r][4 + r] = 1.0;
    }
    for c in 0..4 {
        let p = (c..4).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))?;
        if a[p][c].abs() < 1e-300 {
            return None;
        }
        a.swap(c, p);
        let d = a[c][c];
        for k in 0..8 {
            a[c][k] /= d;
        }
        for r in 0..4 {
            if r != c {
                let f = a[r][c];
                for k in 0..8 {
                    a[r][k] -= f * a[c][k];
                }
            }
        }
    }
    let mut out = [0.0; 16];
    for r in 0..4 {
        for c in 0..4 {
            out[r * 4 + c] = a[r][4 + c];
        }
    }
    Some(out)
}

impl RenderCamera {
    pub fn from_matrix(m: &[f32; 16], width: u32, height: u32) -> Option<RenderCamera> {
        let md: [f64; 16] = m.map(|v| v as f64);
        let inv = inv4(&md)?;
        // the optical centre: the point whose projection has w = 0 and x = y = 0
        let h = [0, 1, 2, 3].map(|c| inv[2 * 4 + c]);
        if h[3].abs() < 1e-12 {
            return None;
        }
        Some(RenderCamera { inv, eye: [h[0] / h[3], h[1] / h[3], h[2] / h[3]], width, height })
    }

    /// Ray (origin = optical centre, unit direction) of image point (x, y) in full-resolution
    /// pixels (pixel centres at +0.5).
    pub fn ray(&self, x: f64, y: f64) -> ([f64; 3], [f64; 3]) {
        let nx = 2.0 * x / self.width as f64 - 1.0;
        let ny = 1.0 - 2.0 * y / self.height as f64;
        let v = [nx, ny, 0.5, 1.0];
        let p: [f64; 4] = [0, 1, 2, 3].map(|c| (0..4).map(|r| v[r] * self.inv[r * 4 + c]).sum());
        let q = [p[0] / p[3] - self.eye[0], p[1] / p[3] - self.eye[1], p[2] / p[3] - self.eye[2]];
        let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt().max(1e-30);
        (self.eye, q.map(|v| v / l))
    }
}

impl Engine {
    /// Render camera upstream of `aov` (read once from the EXR header).
    pub fn render_camera(&mut self, aov: usize) -> Option<RenderCamera> {
        let file = self.upstream_file(aov)?;
        if let Some(c) = self.cameras.get(&file) {
            return c.clone();
        }
        let cam = adam_exr::info(Path::new(&file)).ok().and_then(|info| {
            let m = info.parts.iter().flat_map(|p| p.matrices.iter()).find(|(k, _)| k == "worldToNDC").map(|(_, m)| *m)?;
            let dw = info.parts.first()?.display_window;
            RenderCamera::from_matrix(&m, dw.width() as u32, dw.height() as u32)
        });
        self.cameras.insert(file, cam.clone());
        cam
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A position or normal sample that is not a number (a render's empty pixel, a division by
    /// zero in the pass) is left out of the fit: one made the centre, the axes and the extent NaN.
    #[test]
    fn samples_that_are_not_finite_are_left_out_of_the_fit() {
        let mut pts: Vec<([f64; 3], [f64; 3], f64, f64)> = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                pts.push(([x as f64 * 0.1, -(y as f64) * 0.1, -5.0], [0.0, 0.0, 1.0], x as f64, y as f64));
            }
        }
        let clean = fit_points(&pts, 0).unwrap();
        pts.push(([f64::NAN, 0.0, -5.0], [0.0, 0.0, 1.0], 9.0, 9.0));
        pts.push(([0.1, 0.1, -5.0], [f64::INFINITY, 0.0, 1.0], 8.0, 8.0));
        let f = fit_points(&pts, 0).unwrap();
        let all = f.center.iter().chain(&f.axis_u).chain(&f.axis_v).chain(&f.extent).chain([&f.px_per_unit]);
        assert!(all.into_iter().all(|v| v.is_finite()), "{f:?}");
        assert_eq!((f.center, f.axis_u, f.axis_v), (clean.center, clean.axis_u, clean.axis_v));
    }
}
