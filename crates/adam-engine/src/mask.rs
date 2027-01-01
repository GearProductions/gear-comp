//! Mask node: selections. Step 1: the magic wand.
//! - a click picks the colour at the point and selects nearby pixels, compared ×255 in "displayed"
//!   values (linear^(1/2.2)) or in a document's own values (`wand_space`). Measured distance: every
//!   channel difference and every difference between two channels' differences ≤ tolerance (a
//!   hexagon around grey), R − G, R − B and B − G one level more; "contiguous": only the area
//!   connected to the point (4-neighbours);
//! - new selection, add (Shift), subtract (Alt), in click order;
//! - smoothing (3 × 3 antialiasing), feather (blur);
//! - `wand_model` 1: the comparison and the smoothing measured on Gear Photo's reference
//!   application instead (`reference_excess`, `reference_edge`);
//! - then pen shapes (Roto kernel) and brush strokes (mask brush),
//!   inversion last;
//! - the mask is computed on the CPU at full resolution (cached), then sent
//!   as tiles with its pyramid.

use crate::dfilm_eval::{all_tiles, hstr};
use crate::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct WandOp {
    /// Clicked point (image pixels).
    pub x: f32,
    pub y: f32,
    /// Tolerance (0–255).
    pub tolerance: f32,
    pub contiguous: bool,
    /// 0 new selection, 1 add, 2 subtract.
    pub mode: u8,
}

impl Default for WandOp {
    fn default() -> Self {
        WandOp { x: 0.0, y: 0.0, tolerance: 32.0, contiguous: true, mode: 0 }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct MaskParams {
    /// Magic wand: the clicks, in order.
    pub ops: Vec<WandOp>,
    /// Pen: Bézier shapes (add / subtract), applied after the wand.
    pub shapes: Vec<crate::RotoShape>,
    /// Brush: strokes (add / subtract), applied last.
    pub strokes: Vec<crate::Stroke>,
    /// Settings of the next click.
    pub tolerance: f32,
    pub contiguous: bool,
    /// Edge antialiasing.
    pub antialias: bool,
    /// Feather (pixels).
    pub feather: f32,
    pub invert: bool,
    /// The mask starts from its input's alpha (a mask image painted on) instead of black.
    #[serde(default)]
    pub base_input: bool,
    /// The values the wand compares: 0 "displayed" (linear^(1/2.2)), 1 an sRGB document's, 2 an
    /// Adobe RGB (1998) document's (straight colour in its primaries and curve).
    #[serde(default)]
    pub wand_space: u32,
    /// The wand's comparison and smoothing: 0 this engine's (the hexagon with R − G, R − B and
    /// B − G one level more, a 3 × 3 box for the anti-alias), 1 measured on Gear Photo's reference
    /// application (`reference_near`, `reference_edge`).
    #[serde(default)]
    pub wand_model: u32,
    /// "mask" (mask only, black and white: default), "alpha" (image, alpha = mask),
    /// "overlay" (image with a red veil over the selection, for viewing).
    pub output: String,
}

impl Default for MaskParams {
    fn default() -> Self {
        MaskParams {
            ops: Vec::new(),
            shapes: Vec::new(),
            strokes: Vec::new(),
            tolerance: 32.0,
            contiguous: true,
            antialias: true,
            feather: 0.0,
            invert: false,
            base_input: false,
            wand_space: 0,
            wand_model: 0,
            output: "mask".into(),
        }
    }
}

/// "Displayed" value of a linear channel (0–1 for 0–1).
fn perceptual(v: f32) -> f32 {
    v.max(0.0).powf(1.0 / 2.2)
}

/// Mask of a list of clicks on an image ("displayed" rgb, w × h).
pub fn wand_mask(rgb: &[[f32; 3]], w: usize, h: usize, mp: &MaskParams) -> Vec<f32> {
    use rayon::prelude::*;
    let mut mask = vec![0f32; w * h];
    for op in &mp.ops {
        let (sx, sy) = (op.x.floor() as i64, op.y.floor() as i64);
        if sx < 0 || sy < 0 || sx >= w as i64 || sy >= h as i64 {
            continue;
        }
        let c0 = rgb[sy as usize * w + sx as usize];
        let tol = op.tolerance.max(0.0) / 255.0;
        // the hexagon (one level more on R − G, R − B, B − G), with half a level of room: whole levels
        // of an 8-bit image compare exactly despite the half floats they pass through
        let (lvl, eps) = (1.0 / 255.0, 0.5 / 255.0);
        let reference = mp.wand_model == 1;
        let near = |p: &[f32; 3]| {
            if reference {
                return reference_excess(p, &c0, op.tolerance.max(0.0)) <= 0.0;
            }
            let d = [p[0] - c0[0], p[1] - c0[1], p[2] - c0[2]];
            d.iter().all(|v| v.abs() <= tol + eps)
                && d[0] - d[1] <= tol + lvl + eps
                && d[1] - d[0] <= tol + eps
                && d[0] - d[2] <= tol + lvl + eps
                && d[2] - d[0] <= tol + eps
                && d[2] - d[1] <= tol + lvl + eps
                && d[1] - d[2] <= tol + eps
        };
        let sel: Vec<bool> = if op.contiguous {
            // scanline fill (segment stack), 4-neighbours
            let mut s = vec![false; w * h];
            let mut stack = vec![(sx as usize, sy as usize)];
            while let Some((x, y)) = stack.pop() {
                let row = y * w;
                if s[row + x] || !near(&rgb[row + x]) {
                    continue;
                }
                let mut l = x;
                while l > 0 && !s[row + l - 1] && near(&rgb[row + l - 1]) {
                    l -= 1;
                }
                let mut r = x;
                while r + 1 < w && !s[row + r + 1] && near(&rgb[row + r + 1]) {
                    r += 1;
                }
                for k in l..=r {
                    s[row + k] = true;
                }
                for ny in [y.wrapping_sub(1), y + 1] {
                    if ny >= h {
                        continue;
                    }
                    let nrow = ny * w;
                    let mut k = l;
                    while k <= r {
                        if !s[nrow + k] && near(&rgb[nrow + k]) {
                            stack.push((k, ny));
                            // a single seed per segment
                            while k <= r && near(&rgb[nrow + k]) {
                                k += 1;
                            }
                        } else {
                            k += 1;
                        }
                    }
                }
            }
            s
        } else {
            rgb.par_iter().map(near).collect()
        };
        // the click's coverage: its pixels, and with the reference's anti-alias the soft ring
        // around them
        let cover: Vec<f32> = if reference && mp.antialias {
            reference_edge(rgb, w, h, &sel, &c0, op.tolerance.max(0.0))
        } else {
            sel.iter().map(|s| *s as u8 as f32).collect()
        };
        match op.mode {
            0 => mask.par_iter_mut().zip(&cover).for_each(|(m, s)| *m = *s),
            1 => mask.par_iter_mut().zip(&cover).for_each(|(m, s)| *m = m.max(*s)),
            _ => mask.par_iter_mut().zip(&cover).for_each(|(m, s)| *m *= 1.0 - *s),
        }
    }
    if mp.antialias && mp.wand_model != 1 {
        mask = box_blur(&mask, w, h, 1);
    }
    if mp.feather > 0.5 {
        // three box blurs ≈ Gaussian with standard deviation ~ feather / 2
        let r = ((mp.feather * 0.5).max(1.0)) as usize;
        for _ in 0..3 {
            mask = box_blur(&mask, w, h, r);
        }
    }
    mask
}

/// How far (8-bit levels) colour `p` lies outside the reference application's wand tolerance
/// around `c0` (0 or less: inside). Measured on its non-contiguous selections of colour charts
/// (4 000 patches, tolerances 10, 32 and 64, every patch as it does): each channel within the
/// tolerance, and each difference between two channels' differences too, R − G, G − B and B − R
/// one level more (inclusive bounds).
pub fn reference_excess(p: &[f32; 3], c0: &[f32; 3], tolerance: f32) -> f32 {
    // whole levels: the values come through half floats
    let d = [0, 1, 2].map(|k| ((p[k] - c0[k]) * 255.0).round());
    let t = tolerance.round();
    [
        d[0].abs() - t,
        d[1].abs() - t,
        d[2].abs() - t,
        d[0] - d[1] - t - 1.0,
        d[1] - d[0] - t,
        d[1] - d[2] - t - 1.0,
        d[2] - d[1] - t,
        d[2] - d[0] - t - 1.0,
        d[0] - d[2] - t,
    ]
    .into_iter()
    .fold(f32::MIN, f32::max)
}

/// The reference application's anti-aliased wand: the selected pixels in full, and the pixels
/// touching them (8-neighbours) partly, by how far outside the tolerance they are, in steps of two
/// levels: with k = ⌈excess / 2⌉ and n steps, 1 − x (1 + x) / 2 for x = k / (n + 1), none past n.
/// n: 0.69 × tolerance when a channel's own difference is the bound that fails, 0.72 × √tolerance
/// when a difference between channels is. Measured on its masks of a graded edge (tolerances 10,
/// 32, 64) and a photograph (32): within a level on average.
pub fn reference_edge(rgb: &[[f32; 3]], w: usize, h: usize, sel: &[bool], c0: &[f32; 3], tolerance: f32) -> Vec<f32> {
    use rayon::prelude::*;
    let t = tolerance.round().max(0.0);
    let (n_chan, n_pair) = ((0.69 * t).round().max(1.0), (0.72 * t.sqrt()).round().max(1.0));
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            if sel[i] {
                return 1.0;
            }
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            let touching = (-1..=1i64).any(|dy| {
                (-1..=1i64).any(|dx| {
                    let (xx, yy) = (x + dx, y + dy);
                    xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h && sel[yy as usize * w + xx as usize]
                })
            });
            if !touching {
                return 0.0;
            }
            let p = &rgb[i];
            let d = [0, 1, 2].map(|k| ((p[k] - c0[k]) * 255.0).round());
            let chan = d.iter().map(|v| v.abs() - t).fold(f32::MIN, f32::max);
            let e = reference_excess(p, c0, tolerance);
            let n = if chan >= e { n_chan } else { n_pair };
            let k = (e.max(0.0) / 2.0).ceil();
            if k > n {
                return 0.0;
            }
            let xk = k / (n + 1.0);
            (1.0 - xk * (1.0 + xk) / 2.0).clamp(0.0, 1.0)
        })
        .collect()
}

/// Separable box blur of radius r (edges extended).
fn box_blur(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let n = (2 * r + 1) as f32;
    let mut tmp = vec![0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let s = &src[y * w..(y + 1) * w];
        let at = |x: i64| s[x.clamp(0, w as i64 - 1) as usize];
        let mut acc: f32 = (-(r as i64)..=r as i64).map(at).sum();
        for x in 0..w {
            row[x] = acc / n;
            acc += at(x as i64 + r as i64 + 1) - at(x as i64 - r as i64);
        }
    });
    let mut out = vec![0f32; w * h];
    // vertical pass in column strips
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut acc = 0.0;
            for dy in -(r as i64)..=r as i64 {
                acc += tmp[(y as i64 + dy).clamp(0, h as i64 - 1) as usize * w + x];
            }
            *o = acc / n;
        }
    });
    out
}

/// 2 × 2 reduction (average, edges extended): size level_size(w, h, 1).
fn half(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = vec![0f32; nw * nh];
    for y in 0..nh {
        for x in 0..nw {
            let (x0, y0) = (2 * x, 2 * y);
            let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
            out[y * nw + x] = 0.25 * (src[y0 * w + x0] + src[y0 * w + x1] + src[y1 * w + x0] + src[y1 * w + x1]);
        }
    }
    (out, nw, nh)
}

fn mask_tiles(m: &[f32], w: usize, h: usize) -> TiledData {
    use adam_core::Box2i;
    let mut p = PlaneF32::zeros(Box2i::from_pos_size(0, 0, w, h));
    p.data.copy_from_slice(m);
    TiledData::from_planes_alpha(w as u32, h as u32, &[&p, &p, &p, &p], false, 1.0)
}

impl Engine {
    /// Mask pyramid (level 0, 1, …), computed once per input image + settings.
    fn mask_levels(&mut self, mp: &MaskParams, inp: usize) -> Arc<Vec<TiledData>> {
        let ih = self.graph.get(inp).map_or(0, |n| n.hash);
        let key = hash_words(&[ih, hstr(&format!("{:?}{}{}{}{}", mp.ops, mp.antialias, mp.feather, mp.wand_space, mp.wand_model))]);
        if let Some(v) = self.mask_cache.get(&key) {
            return v.clone();
        }
        let (w, h) = self.graph.size(inp, &self.sources);
        let all = all_tiles(w, h);
        let refs = self.eval(inp, RGBA, 0, &all);
        let data = self.read_tiles_half(&refs);
        self.encoder = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("adam frame") }));
        let (wu, hu) = (w as usize, h as usize);
        let mut rgb = vec![[0f32; 3]; wu * hu];
        let t = TILE as usize;
        // a document's values: its primaries and its curve, straight colour
        let doc = match mp.wand_space {
            1 => Some((image_io::InputSpace::LinearRec709.from_acescg(), image_io::InputSpace::Srgb)),
            2 => Some((image_io::InputSpace::LinearAdobeRgb.from_acescg(), image_io::InputSpace::AdobeRgb)),
            _ => None,
        };
        {
            use rayon::prelude::*;
            let (gx, _) = tile_grid(w, h);
            rgb.par_chunks_mut(wu).enumerate().for_each(|(y, row)| {
                let ty = y / t;
                for (x, o) in row.iter_mut().enumerate() {
                    let k = ty * gx as usize + x / t;
                    let i = ((y % t) * t + (x % t)) * 2;
                    let words = &data[k];
                    if words.is_empty() {
                        continue;
                    }
                    let rg = words[i];
                    let ba = words[i + 1];
                    let f = |v: u32| half::f16::from_bits(v as u16).to_f32();
                    *o = match doc {
                        Some((m, enc)) => {
                            let a = f(ba >> 16);
                            let s = if a > 0.0 { 1.0 / a } else { 0.0 };
                            let c = [f(rg) * s, f(rg >> 16) * s, f(ba) * s];
                            [0, 1, 2].map(|r| enc.encode((m[r][0] * c[0] + m[r][1] * c[1] + m[r][2] * c[2]).clamp(0.0, 1.0)))
                        }
                        None => [perceptual(f(rg)), perceptual(f(rg >> 16)), perceptual(f(ba))],
                    };
                }
            });
        }
        let m = wand_mask(&rgb, wu, hu, mp);
        let mut levels = vec![mask_tiles(&m, wu, hu)];
        let (mut cur, mut cw, mut ch) = (m, wu, hu);
        while cw > 1 || ch > 1 {
            let (n, nw, nh) = half(&cur, cw, ch);
            levels.push(mask_tiles(&n, nw, nh));
            cur = n;
            cw = nw;
            ch = nh;
        }
        let v = Arc::new(levels);
        if self.mask_cache.len() > 4 {
            self.mask_cache.clear();
        }
        self.mask_cache.insert(key, v.clone());
        v
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mask_eval(&mut self, mp: &MaskParams, inp: usize, hash: u64, level: u32, missing: &[(usize, TileCoord)], key_of: &dyn Fn(TileCoord) -> TileKey, out: &mut [TileRef], preview: bool) {
        // viewer preview: already computed under its own key?
        let pkey = |t: TileCoord| TileKey { hash: key_of(t).hash ^ 0x9E1A_7700_0000_0001, ..key_of(t) };
        let mut missing: Vec<(usize, TileCoord)> = missing.to_vec();
        if preview {
            missing.retain(|(i, t)| match self.lookup(pkey(*t), false) {
                Some(r) => {
                    out[*i] = r;
                    false
                }
                None => true,
            });
            if missing.is_empty() {
                return;
            }
        }
        let missing = &missing[..];
        let tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
        let ins = self.eval(inp, RGBA, level, &tiles);
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let scale = (1u32 << level) as f32;
        // 1. magic wand (cached CPU computation); no click: nothing (black mask)
        let empty = mp.ops.is_empty();
        let levels = if empty { Arc::new(Vec::new()) } else { self.mask_levels(mp, inp) };
        let data = levels.get(level as usize);
        let wh = hash_words(&[hash, hstr(&format!("{:?}{}{}{}{}", mp.ops, mp.antialias, mp.feather, mp.wand_space, mp.wand_model)), 0x3A5C]);
        let mut items: Vec<(u32, &[u32])> = Vec::new();
        let mut mrefs = Vec::with_capacity(tiles.len());
        // a mask image painted on: its alpha is the start
        if mp.base_input {
            mrefs = ins.clone();
        }
        for t in tiles.iter().filter(|_| !mp.base_input) {
            let Some(data) = data else {
                mrefs.push(NO_TILE);
                continue;
            };
            let key = TileKey { hash: wh, level, tx: t.tx, ty: t.ty, part: 0 };
            if let Some(r) = self.lookup(key, false) {
                mrefs.push(r);
                continue;
            }
            match self.alloc_ref(key, false) {
                Some(r) => {
                    items.push((r[0], &data.tile(*t)[..SLOT_U32 as usize]));
                    mrefs.push(r);
                }
                None => mrefs.push(NO_TILE),
            }
        }
        self.upload_batch(&items);
        // 2. pen shapes showing on this frame (Roto kernel: adds / subtracts in the received alpha)
        let frame = self.graph.frame;
        let polys: Vec<(&crate::RotoShape, Vec<[f32; 2]>, Vec<[f32; 2]>, [f32; 4])> = mp
            .shapes
            .iter()
            .filter(|s| s.closed && s.visible && s.points.len() >= 2 && s.lifetime.alive_at(frame))
            .map(|s| {
                let pl = s.polyline();
                let fl = s.feather_polyline().unwrap_or_default();
                let m = s.feather.max(0.0) + 2.0 * scale;
                let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
                for p in pl.iter().chain(&fl) {
                    b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
                }
                (s, pl, fl, [b[0] - m, b[1] - m, b[2] + m, b[3] + m])
            })
            .collect();
        let tile_box = |t: &TileCoord| [(t.tx * TILE) as f32 * scale, (t.ty * TILE) as f32 * scale, ((t.tx + 1) * TILE) as f32 * scale, ((t.ty + 1) * TILE) as f32 * scale];
        if !polys.is_empty() {
            let sh = hash_words(&[wh, hstr(&format!("{:?}", mp.shapes)), 0x5A9E]);
            let base = (self.aux_off / 4) as u32;
            let mut aux: Vec<u32> = Vec::new();
            let mut jobs = Vec::new();
            let mut srefs = Vec::with_capacity(tiles.len());
            for (t, m) in tiles.iter().zip(&mrefs) {
                let key = TileKey { hash: sh, level, tx: t.tx, ty: t.ty, part: 0 };
                if let Some(r) = self.lookup(key, false) {
                    srefs.push(r);
                    continue;
                }
                let Some(r) = self.alloc_ref(key, false) else {
                    srefs.push(*m);
                    continue;
                };
                let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
                let tb = tile_box(t);
                j.pad2 = base + aux.len() as u32;
                let mut n = 0u32;
                for (s, pl, fl, b) in &polys {
                    if b[2] < tb[0] || b[0] > tb[2] || b[3] < tb[1] || b[1] > tb[3] {
                        continue;
                    }
                    aux.extend_from_slice(&[pl.len() as u32, s.subtract as u32, s.opacity.to_bits(), s.feather.max(0.0).to_bits(), fl.len() as u32]);
                    for p in pl.iter().chain(fl) {
                        aux.extend_from_slice(&[p[0].to_bits(), p[1].to_bits()]);
                    }
                    n += 1;
                }
                j.pad3 = n;
                j.a[4] = m[0];
                jobs.push(j);
                srefs.push(r);
            }
            if !aux.is_empty() && self.push_aux(&aux).is_none() {
                for j in &mut jobs {
                    j.pad3 = 0;
                }
            }
            self.dispatch(Kernel::Roto, &jobs);
            mrefs = srefs;
        }
        // 3. brush strokes + inversion + output (Mask kernel)
        let boxes: Vec<[f32; 4]> = mp.strokes.iter().map(|s| s.bbox()).collect();
        let area = tiles_area(missing.iter().map(|(_, t)| *t), level);
        let dabs: Vec<Vec<[f32; 2]>> = mp.strokes.iter().map(|s| s.dabs_in(area)).collect();
        let mut p = [0.0f32; 16];
        p[0] = match mp.output.as_str() {
            _ if preview => 2.0,
            "mask" => 1.0,
            "overlay" => 2.0,
            _ => 0.0,
        };
        p[2] = if mp.invert { 1.0 } else { 0.0 };
        p[3] = if preview { 1.0 } else { 0.0 };
        let aux_base = (self.aux_off / 4) as u32;
        let mut aux: Vec<u32> = Vec::new();
        let mut jobs = Vec::with_capacity(missing.len());
        for (((i, t), s), m) in missing.iter().zip(ins).zip(mrefs) {
            let Some(r) = self.alloc_ref(if preview { pkey(*t) } else { key_of(*t) }, false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.a[0] = s[0];
            j.a[1] = m[0];
            let tb = tile_box(t);
            j.pad2 = aux_base + aux.len() as u32;
            let mut n = 0u32;
            for ((st, b), ds) in mp.strokes.iter().zip(&boxes).zip(&dabs) {
                let mg = st.radius.max(scale) + scale;
                if b[2] + mg < tb[0] || b[0] - mg > tb[2] || b[3] + mg < tb[1] || b[1] - mg > tb[3] || ds.is_empty() {
                    continue;
                }
                let head = aux.len();
                let ik = 1.0 / st.dab_step().1;
                aux.extend_from_slice(&[0, st.add as u32, st.opacity.to_bits(), st.hardness.clamp(0.0, 1.0).to_bits(), st.flow.clamp(0.0, 1.0).to_bits(), st.radius.to_bits(), ik.to_bits()]);
                let mut nd = 0u32;
                for d in ds {
                    if d[0] + mg < tb[0] || d[0] - mg > tb[2] || d[1] + mg < tb[1] || d[1] - mg > tb[3] {
                        continue;
                    }
                    aux.extend_from_slice(&[d[0].to_bits(), d[1].to_bits()]);
                    nd += 1;
                }
                if nd == 0 {
                    aux.truncate(head);
                    continue;
                }
                aux[head] = nd;
                n += 1;
            }
            j.pad3 = n;
            jobs.push(j);
            out[*i] = r;
        }
        if !aux.is_empty() && self.push_aux(&aux).is_none() {
            for j in &mut jobs {
                j.pad3 = 0;
            }
        }
        self.dispatch(Kernel::Mask, &jobs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lv(c: [i32; 3]) -> [f32; 3] {
        c.map(|v| v as f32 / 255.0)
    }

    /// The reference application's tolerance, on patches of its colour charts it took or left.
    #[test]
    fn reference_wand_takes_what_the_reference_takes() {
        let grey = lv([128, 128, 128]);
        let at = |d: [i32; 3]| lv([128 + d[0], 128 + d[1], 128 + d[2]]);
        // tolerance 32: left (R - B one past its bound), taken (on every bound)
        assert!(reference_excess(&at([20, -12, -13]), &grey, 32.0) > 0.0);
        assert!(reference_excess(&at([8, 2, -25]), &grey, 32.0) > 0.0);
        assert!(reference_excess(&at([31, -1, 0]), &grey, 32.0) <= 0.0);
        // tolerance 64: B - R one level more taken, R - B not
        assert!(reference_excess(&at([-29, 31, 36]), &grey, 64.0) <= 0.0);
        assert!(reference_excess(&at([24, -12, -41]), &grey, 64.0) > 0.0);
        // a channel past the tolerance
        assert!(reference_excess(&at([0, 0, 33]), &grey, 32.0) > 0.0);
    }

    /// Its anti-alias: only the pixels touching the selection, softer the farther outside.
    #[test]
    fn reference_edge_rings_the_selection() {
        let (w, h) = (6usize, 1usize);
        let rgb: Vec<[f32; 3]> = [0, 0, 33, 36, 50, 34].iter().map(|v| lv([128, 128, 128 + v])).collect();
        let c0 = lv([128, 128, 128]);
        let sel: Vec<bool> = rgb.iter().map(|p| reference_excess(p, &c0, 32.0) <= 0.0).collect();
        let m = reference_edge(&rgb, w, h, &sel, &c0, 32.0);
        assert_eq!(&m[..2], &[1.0, 1.0]);
        // one level out: n = 22 steps, x = 1 / 23
        assert!((m[2] - (1.0 - (1.0 / 23.0) * (1.0 + 1.0 / 23.0) / 2.0)).abs() < 1e-6, "{m:?}");
        // not touching the selection: nothing, however near its colour
        assert_eq!(m[3], 0.0);
        assert_eq!(m[5], 0.0);
    }
}
