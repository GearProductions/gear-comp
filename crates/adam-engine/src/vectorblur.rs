//! VectorBlur: motion blur from a motion vector pass (3D render).
//!
//! - Vectors: two components of a layer (u, v), decoded by `(raw + offset) × multiplier`,
//!   then Y axis flipped if the pass is "Y up" (standard convention, Blender; Gear Comp has Y down)
//!   and direction reversed if it points to the previous frame. Conventions checked on real
//!   renders.
//! - Shutter: from `offset` to `offset + amount` frame (−0.5 → centred on the frame).
//! - Reconstruction (as accurate as possible without depth): for each 16 × 16 pixel block, the strongest
//!   motion in the neighbourhood (4 px grid); for each pixel and each instant t, the source
//!   point q = p − v·t along that motion (and along its own) only counts if it actually passes
//!   over p at that instant (weight 1 − |(v_q − v)·t|); the rest comes from the pixel itself.
//!   A still background thus receives the trail of an object passing in front.

use crate::dfilm_eval::{all_tiles, hstr};
use crate::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct VectorBlurParams {
    /// Preset the read settings come from ("standard", "blender", "custom").
    pub preset: String,
    /// Vector layer (in the "vectors" input, otherwise in the source).
    pub layer: String,
    /// Layer components for u and v (0 to 3: x, y, z, w).
    pub u_index: u32,
    pub v_index: u32,
    /// Added to the raw values (−0.5 for a normalized pass centred on 0.5).
    pub offset_uv: [f32; 2],
    /// Multiplies the values (max velocity × 2 for a normalized pass).
    pub multiplier: f32,
    /// "Y up" pass (standard convention, Blender…).
    pub y_up: bool,
    /// Vectors towards the previous frame (or current position − next): direction reversed.
    pub reverse: bool,
    /// Blur length in frames (1 = whole frame, 0.5 = 180° shutter).
    pub amount: f32,
    /// Shutter start, in frames (−0.5: centred).
    pub shutter_offset: f32,
    /// Samples along the motion.
    pub samples: u32,
    /// "uniform" or "gaussian".
    pub profile: String,
    /// Gaussian: standard deviation as a fraction of half the shutter.
    pub falloff: f32,
    /// Maximum blur (full-resolution pixels).
    pub max_blur: f32,
    /// "result" or "vectors" (decoded vectors, in pixels of the displayed level: setting check).
    pub output: String,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for VectorBlurParams {
    fn default() -> Self {
        VectorBlurParams {
            preset: "standard".into(),
            layer: "forward".into(),
            u_index: 0,
            v_index: 1,
            offset_uv: [0.0, 0.0],
            multiplier: 1.0,
            y_up: true,
            reverse: false,
            amount: 1.0,
            shutter_offset: -0.5,
            samples: 16,
            profile: "uniform".into(),
            falloff: 0.33,
            max_blur: 256.0,
            output: "result".into(),
            mix: 1.0,
            mask_invert: false,
        }
    }
}

/// Presets: (name, usual layers, u, v, Y up, reversed direction).
/// Only cases checked on a real render have a preset.
pub const VB_PRESETS: &[(&str, &[&str], u32, u32, bool, bool)] = &[
    ("standard", &["forward", "motion"], 0, 1, true, false),
    ("blender", &["Vector", "ViewLayer.Vector"], 2, 3, true, true),
];

impl VectorBlurParams {
    /// Applies a preset (layer picked from `layers` if it expects one).
    pub fn apply_preset(&mut self, name: &str, layers: &[String]) {
        self.preset = name.to_string();
        if let Some((_, names, u, v, up, rev)) = VB_PRESETS.iter().find(|p| p.0 == name) {
            self.u_index = *u;
            self.v_index = *v;
            self.y_up = *up;
            self.reverse = *rev;
            self.offset_uv = [0.0, 0.0];
            self.multiplier = 1.0;
            if let Some(l) = layers.iter().find(|l| names.iter().any(|n| l.as_str() == *n || l.ends_with(&format!(".{n}")))) {
                self.layer = l.clone();
            }
        }
    }

    /// Most likely vector layer among `layers` (otherwise the current setting).
    pub fn guess_layer(layers: &[String]) -> Option<String> {
        const NAMES: [&str; 9] = ["forward", "motionvectors", "motionvector", "Vector", "MotionVectors", "VRayVelocity", "velocity", "motion", "mv"];
        NAMES.iter().find_map(|n| layers.iter().find(|l| l.as_str() == *n || l.ends_with(&format!(".{n}"))).cloned())
    }

    /// Vector (full-resolution pixels, Y down, towards the next frame) from the layer's raw
    /// values.
    pub fn decode(&self, raw: [f32; 4]) -> [f32; 2] {
        let u = (raw[self.u_index.min(3) as usize] + self.offset_uv[0]) * self.multiplier;
        let mut v = (raw[self.v_index.min(3) as usize] + self.offset_uv[1]) * self.multiplier;
        if self.y_up {
            v = -v;
        }
        let s = if self.reverse { -1.0 } else { 1.0 };
        [u * s, v * s]
    }

    fn gaussian(&self) -> bool {
        self.profile == "gaussian"
    }

    /// Weight of sample k out of n (profile along the shutter).
    pub fn sample_weight(&self, k: u32, n: u32) -> f32 {
        if !self.gaussian() {
            return 1.0;
        }
        let tau = (k as f32 + 0.5) / n as f32 - 0.5;
        let sigma = (self.falloff.max(0.01) * 0.5).max(1e-3);
        (-(tau * tau) / (2.0 * sigma * sigma)).exp()
    }
}

/// Words of the aux block shared by the kernel and the reference (read by `vb_f` / `aux[o + i]`).
/// [0] image table, [1] RG vector table (or half), [2] BA vector table (float), [3] float
/// vectors, [4] u, [5] v, [6] off u, [7] off v, [8] mult, [9] y_up, [10] reverse, [11] amount,
/// [12] offset, [13] n, [14] gaussian, [15] falloff, [16] radius (level pixels), [17] level
/// scale (1/2^l), [18] vector output, [19] mix, [20] invert mask, [21] vectors present.
pub const VB_HDR: u32 = 24;

/// Search grid for the dominant motion: 4 px step, K points on each side of the block.
pub fn vb_grid_k(radius: f32) -> i32 {
    ((radius / 4.0).ceil() as i32 + 1).clamp(1, 64)
}

/// CPU reference of the kernel (same computations, same order): `img` rgba, `vecs` vectors
/// decoded and scaled to the level (level pixels, Y down), `radius` in pixels of the
/// level. Returns the blurred image (rgba).
pub fn vb_reference(p: &VectorBlurParams, img: &[f32], vecs: &[[f32; 2]], w: usize, h: usize, radius: f32) -> Vec<f32> {
    let n = p.samples.clamp(1, 64);
    let k = vb_grid_k(radius);
    let lim = radius.max(0.0);
    let clampv = |v: [f32; 2]| -> [f32; 2] {
        let l = (v[0] * v[0] + v[1] * v[1]).sqrt() * p.amount.abs();
        if l > lim && l > 0.0 {
            let s = lim / l;
            [v[0] * s, v[1] * s]
        } else {
            v
        }
    };
    let vat = |x: i32, y: i32| -> [f32; 2] { clampv(vecs[(y.clamp(0, h as i32 - 1) as usize) * w + x.clamp(0, w as i32 - 1) as usize]) };
    let cat = |x: i32, y: i32| -> [f32; 4] {
        let i = ((y.clamp(0, h as i32 - 1) as usize) * w + x.clamp(0, w as i32 - 1) as usize) * 4;
        [img[i], img[i + 1], img[i + 2], img[i + 3]]
    };
    let mut out = vec![0f32; w * h * 4];
    let (bw, bh) = (w.div_ceil(16), h.div_ceil(16));
    for by in 0..bh {
        for bx in 0..bw {
            // dominant motion in the block's neighbourhood
            let (ox, oy) = ((bx * 16) as i32, (by * 16) as i32);
            let side = 2 * k + 4;
            let mut best = [0f32; 2];
            let mut best_l = -1f32;
            for idx in 0..(side * side) {
                let (gi, gj) = (idx % side, idx / side);
                let gx = ox + 2 + (gi - k) * 4;
                let gy = oy + 2 + (gj - k) * 4;
                if gx < 0 || gy < 0 || gx >= w as i32 || gy >= h as i32 {
                    continue;
                }
                let v = vat(gx, gy);
                let l = v[0] * v[0] + v[1] * v[1];
                if l > best_l {
                    best_l = l;
                    best = v;
                }
            }
            for y in (by * 16)..((by * 16 + 16).min(h)) {
                for x in (bx * 16)..((bx * 16 + 16).min(w)) {
                    let i = (y * w + x) * 4;
                    if p.output == "vectors" {
                        let v = vat(x as i32, y as i32);
                        out[i..i + 4].copy_from_slice(&[v[0], v[1], 0.0, 1.0]);
                        continue;
                    }
                    out[i..i + 4].copy_from_slice(&vb_pixel(p, n, x as i32, y as i32, best, &vat, &cat));
                }
            }
        }
    }
    out
}

/// `a` clearly slower than `b` (less than half its speed).
fn slower(a: [f32; 2], b: [f32; 2]) -> bool {
    4.0 * (a[0] * a[0] + a[1] * a[1]) < b[0] * b[0] + b[1] * b[1]
}

/// One pixel (same computation as the kernel).
fn vb_pixel(p: &VectorBlurParams, n: u32, x: i32, y: i32, vmax: [f32; 2], vat: &dyn Fn(i32, i32) -> [f32; 2], cat: &dyn Fn(i32, i32) -> [f32; 4]) -> [f32; 4] {
    let vp = vat(x, y);
    let c0 = cat(x, y);
    // still neighbourhood: the pixel as is (exact, and nothing to compute)
    if vmax == [0.0, 0.0] {
        return c0;
    }
    let mut acc = [0f32; 4];
    let mut wsum = 0f32;
    let same = (vp[0] - vmax[0]).abs() < 1e-6 && (vp[1] - vmax[1]).abs() < 1e-6;
    for k in 0..n {
        let t = p.shutter_offset + p.amount * (k as f32 + 0.5) / n as f32;
        let wk = p.sample_weight(k, n);
        let cover = |q: [f32; 2], v: [f32; 2]| -> f32 {
            let dx = (q[0] - v[0]) * t;
            let dy = (q[1] - v[1]) * t;
            (1.0 - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0)
        };
        // source point along the dominant motion
        let q1x = (x as f32 - vmax[0] * t + 0.5).floor() as i32;
        let q1y = (y as f32 - vmax[1] * t + 0.5).floor() as i32;
        let v1 = vat(q1x, q1y);
        let w1 = cover(v1, vmax);
        let c1 = cat(q1x, q1y);
        // a source point clearly slower than the tracked motion is revealed background: it
        // fills the rest (otherwise the pixel itself)
        let f1 = if slower(v1, vmax) { c1 } else { c0 };
        let c = if same {
            [0, 1, 2, 3].map(|ch| w1 * c1[ch] + (1.0 - w1) * f1[ch])
        } else {
            // along its own motion
            let q2x = (x as f32 - vp[0] * t + 0.5).floor() as i32;
            let q2y = (y as f32 - vp[1] * t + 0.5).floor() as i32;
            let v2 = vat(q2x, q2y);
            let w2 = cover(v2, vp);
            let c2 = cat(q2x, q2y);
            let f2 = if slower(v2, vp) { c2 } else { c0 };
            [0, 1, 2, 3].map(|ch| w1 * c1[ch] + (1.0 - w1) * (w2 * c2[ch] + (1.0 - w2) * f2[ch]))
        };
        for ch in 0..4 {
            acc[ch] += c[ch] * wk;
        }
        wsum += wk;
    }
    acc.map(|v| v / wsum.max(1e-12))
}

impl Engine {
    /// Blur radius (full-resolution pixels): longest vector of the image × length,
    /// read from a small version of the pass, with a margin; at most `max_blur`. Cached.
    pub fn vb_radius(&mut self, p: &VectorBlurParams, vsrc: usize, w: u32, h: u32) -> f32 {
        let vh = self.graph.get(vsrc).map_or(0, |n| n.hash);
        let key = hash_words(&[vh, hstr(&format!("{}|{}|{:?}|{}|{}", p.layer, p.u_index, p.offset_uv, p.multiplier, p.v_index)), 0xB1E5]);
        if let Some(v) = self.vb_ranges.get(&key) {
            return (*v * p.amount.abs() * 1.25 + 8.0).min(p.max_blur.max(1.0));
        }
        let levels = level_count(w, h);
        let lv = (0..levels).find(|&l| {
            let (a, b) = level_size(w, h, l);
            a.max(b) <= 512
        });
        let lv = lv.unwrap_or(levels - 1);
        let (lw, lh) = level_size(w, h, lv);
        let all = all_tiles(lw, lh);
        let refs = self.eval(vsrc, &p.layer.clone(), lv, &all);
        let fl = self.layer_is_float(vsrc, &p.layer);
        let data0 = self.read_tiles_half(&refs.iter().map(|r| [r[0], NONE]).collect::<Vec<_>>());
        let data1 = if fl { self.read_tiles_half(&refs.iter().map(|r| [r[1], NONE]).collect::<Vec<_>>()) } else { Vec::new() };
        self.encoder = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("adam frame") }));
        let t = TILE as usize;
        let mut mx = 0f32;
        for (k, tc) in all.iter().enumerate() {
            for py in 0..t.min(lh as usize - tc.ty as usize * t) {
                for px in 0..t.min(lw as usize - tc.tx as usize * t) {
                    let i = py * t + px;
                    let raw = vb_raw(fl, &data0[k], data1.get(k).map(|v| v.as_slice()), i);
                    let v = p.decode(raw);
                    let l = (v[0] * v[0] + v[1] * v[1]).sqrt();
                    if l.is_finite() {
                        mx = mx.max(l);
                    }
                }
            }
        }
        if self.vb_ranges.len() > 64 {
            self.vb_ranges.clear();
        }
        self.vb_ranges.insert(key, mx);
        (mx * p.amount.abs() * 1.25 + 8.0).min(p.max_blur.max(1.0))
    }

    pub(crate) fn vectorblur_eval(&mut self, p: &VectorBlurParams, inputs: &[Option<usize>], mask_ch: &MaskChannel, level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let mut out = vec![NO_TILE; tiles.len()];
        let Some(inp) = inputs.first().copied().flatten() else { return out };
        let vsrc = inputs.get(1).copied().flatten().unwrap_or(inp);
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let scale = (1u32 << level) as f32;
        let has_vec = self.graph.layers(vsrc, &self.sources).iter().any(|l| l.name == p.layer);
        let fl = self.layer_is_float(vsrc, &p.layer);
        let radius_full = if has_vec { self.vb_radius(p, vsrc, w, h) } else { 0.0 };
        let radius = radius_full / scale;
        // tiles read: the requested area grown by the radius (dominant motion search included)
        let margin = radius + 4.0 * (vb_grid_k(radius) as f32 + 2.0);
        let mt = ((margin + 1.0) / TILE as f32).ceil() as i64;
        let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
        for t in tiles {
            x0 = x0.min(t.tx as i64);
            y0 = y0.min(t.ty as i64);
            x1 = x1.max(t.tx as i64);
            y1 = y1.max(t.ty as i64);
        }
        let mut need = Vec::new();
        for ty in (y0 - mt).max(0)..=(y1 + mt).min(gy as i64 - 1) {
            for tx in (x0 - mt).max(0)..=(x1 + mt).min(gx as i64 - 1) {
                need.push(TileCoord { tx: tx as u32, ty: ty as u32 });
            }
        }
        let img = self.eval(inp, RGBA, level, &need);
        let vec_t = if has_vec { self.eval(vsrc, &p.layer.clone(), level, &need) } else { vec![NO_TILE; need.len()] };
        let masks = match inputs.get(2).copied().flatten() {
            Some(mk) => self.eval_mask(mask_ch, mk, level, tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        let table = |refs: &[TileRef], which: usize| -> Vec<u32> {
            if need.is_empty() {
                return vec![0, 0, 0, 0];
            }
            let (ox, oy) = (need.iter().map(|t| t.tx).min().unwrap(), need.iter().map(|t| t.ty).min().unwrap());
            let (ex, ey) = (need.iter().map(|t| t.tx).max().unwrap() + 1, need.iter().map(|t| t.ty).max().unwrap() + 1);
            let map: HashMap<TileCoord, u32> = need.iter().copied().zip(refs.iter().map(|r| r[which])).collect();
            let mut v = vec![ox, oy, ex - ox, ey - oy];
            for ty in oy..ey {
                for tx in ox..ex {
                    v.push(*map.get(&TileCoord { tx, ty }).unwrap_or(&NONE));
                }
            }
            v
        };
        let f = |v: f32| v.to_bits();
        let mut blk: Vec<u32> = vec![0; VB_HDR as usize];
        let vals: [(usize, u32); 18] = [
            (3, fl as u32),
            (4, p.u_index.min(3)),
            (5, p.v_index.min(3)),
            (6, f(p.offset_uv[0])),
            (7, f(p.offset_uv[1])),
            (8, f(p.multiplier)),
            (9, p.y_up as u32),
            (10, p.reverse as u32),
            (11, f(p.amount)),
            (12, f(p.shutter_offset)),
            (13, p.samples.clamp(1, 64)),
            (14, p.gaussian() as u32),
            (15, f(p.falloff)),
            (16, f(radius)),
            (17, f(1.0 / scale)),
            (18, (p.output == "vectors") as u32),
            (19, f(p.mix.clamp(0.0, 1.0))),
            (21, has_vec as u32),
        ];
        for (k, v) in vals {
            blk[k] = v;
        }
        blk[20] = p.mask_invert as u32;
        // sample weights (profile), precomputed
        let n = p.samples.clamp(1, 64);
        blk[22] = blk.len() as u32;
        blk.extend((0..n).map(|k| f(p.sample_weight(k, n))));
        blk[0] = blk.len() as u32;
        blk.extend(table(&img, 0));
        blk[1] = blk.len() as u32;
        blk.extend(table(&vec_t, 0));
        blk[2] = blk.len() as u32;
        blk.extend(table(&vec_t, 1));
        let Some(off) = self.push_aux(&blk) else { return out };
        let mut jobs = Vec::with_capacity(tiles.len());
        for (i, t) in tiles.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
            j.b[4] = masks[i][0];
            j.pad2 = off;
            jobs.push(j);
            out[i] = r;
        }
        self.dispatch(Kernel::VectorBlur, &jobs);
        out
    }
}

/// Raw values (4 components) of pixel `i` of a vector tile: half (one slot, two
/// words per pixel) or float (two slots: RG then BA, two words per pixel each).
pub fn vb_raw(float: bool, d0: &[u32], d1: Option<&[u32]>, i: usize) -> [f32; 4] {
    if float {
        let d1 = d1.unwrap_or(d0);
        [f32::from_bits(d0[i * 2]), f32::from_bits(d0[i * 2 + 1]), f32::from_bits(d1[i * 2]), f32::from_bits(d1[i * 2 + 1])]
    } else {
        let h = |w: u32, hi: bool| half::f16::from_bits(if hi { (w >> 16) as u16 } else { w as u16 }).to_f32();
        [h(d0[i * 2], false), h(d0[i * 2], true), h(d0[i * 2 + 1], false), h(d0[i * 2 + 1], true)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(w: usize, h: usize) -> Vec<f32> {
        (0..w * h).flat_map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            [(x * 0.37).sin() * 0.5 + 0.5, (y * 0.21).cos() * 0.5 + 0.5, ((x + y) * 0.13).sin().abs(), 1.0]
        })
        .collect()
    }

    #[test]
    fn vecteurs_nuls_identite() {
        let (w, h) = (40, 30);
        let img = pattern(w, h);
        let p = VectorBlurParams::default();
        let out = vb_reference(&p, &img, &vec![[0.0, 0.0]; w * h], w, h, 8.0);
        assert_eq!(out, img);
    }

    #[test]
    fn translation_uniforme_flou_de_boite() {
        // 8 px motion to the right, centred shutter: exact average of the 8 samples
        let (w, h) = (64, 8);
        let img = pattern(w, h);
        let p = VectorBlurParams { samples: 8, ..Default::default() };
        let out = vb_reference(&p, &img, &vec![[8.0, 0.0]; w * h], w, h, 20.0);
        for y in 0..h {
            for x in 12..52 {
                for c in 0..4 {
                    let mut s = 0.0;
                    for k in 0..8 {
                        let t = -0.5 + (k as f32 + 0.5) / 8.0;
                        let qx = (x as f32 - 8.0 * t + 0.5).floor() as usize;
                        s += img[(y * w + qx) * 4 + c];
                    }
                    let want = s / 8.0;
                    assert!((out[(y * w + x) * 4 + c] - want).abs() < 1e-5, "{x},{y},{c}");
                }
            }
        }
    }

    #[test]
    fn decodage_blender_et_standard() {
        // Blender: cube +11.70 / +5.85 px per frame (Y up); Z = −11.70, W = −5.85
        let mut p = VectorBlurParams::default();
        p.apply_preset("blender", &[]);
        let v = p.decode([-11.7, -5.85, -11.7, -5.85]);
        assert!((v[0] - 11.7).abs() < 1e-5 && (v[1] + 5.85).abs() < 1e-5, "{v:?}");
        // Standard: forward (u, v) = (32.55, 16.28), Y up
        p.apply_preset("standard", &[]);
        let v = p.decode([32.55, 16.28, 0.0, 0.0]);
        assert!((v[0] - 32.55).abs() < 1e-5 && (v[1] + 16.28).abs() < 1e-5, "{v:?}");
    }

    #[test]
    fn objet_mobile_deborde_sur_le_fond() {
        // white square (alpha 1) moving 10 px to the right over a fixed transparent black background:
        // the trail must spill over both sides of the square, fading
        let (w, h) = (64, 32);
        let mut img = vec![0f32; w * h * 4];
        let mut vecs = vec![[0f32; 2]; w * h];
        for y in 10..22 {
            for x in 24..40 {
                img[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
                vecs[y * w + x] = [10.0, 0.0];
            }
        }
        let p = VectorBlurParams::default();
        let out = vb_reference(&p, &img, &vecs, w, h, 20.0);
        let a = |x: usize| out[(16 * w + x) * 4 + 3];
        assert!(a(21) > 0.05 && a(21) < 0.6, "before, left {}", a(21));
        assert!(a(42) > 0.05 && a(42) < 0.6, "after, right {}", a(42));
        assert!(a(32) > 0.95, "centre {}", a(32));
        // object edges: the background reappears part of the time (object on [24, 40[ shifted by ±5)
        assert!(a(25) > 0.4 && a(25) < 0.8, "trailing edge {}", a(25));
        assert!(a(38) > 0.4 && a(38) < 0.8, "leading edge {}", a(38));
        assert!(a(10) == 0.0 && a(55) == 0.0, "far");
    }
}
