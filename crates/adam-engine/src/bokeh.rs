//! Bokeh: lens blur (Bokeh node).
//!
//! - Blur size (circle of confusion radius, in pixels):
//!   real lens: c = f² / (N·(F − f)) · |z − F| / z (mm, thin lens), radius =
//!   c/2 · √(width × height) / 18.672 (default camera vertical aperture);
//!   otherwise: radius = multiplier/2 · clamp(|z − F| / (focus zone / 2)) (linear or squared).
//! - Shape: disc (or bladed polygon), aspect ratio, rotation; soft edge
//!   v = clamp((1 − r²) / softness); each source pixel spreads its energy (normalized kernel).
//! - Occlusion: depth slices composited back to front ("corrective
//!   slices"): a blurred foreground passes in front, a blurred background does not bleed onto
//!   a sharp foreground.
//! - Lens from a camera: in real-lens mode, a Camera node on the "camera" input gives the
//!   focal length, f-stop and focus distance at the frame rendered (`camera_lens`), in place of
//!   the node's own; a value the camera does not know (0) keeps the node's.

use crate::*;
use crate::dfilm_eval::{all_tiles, hstr};

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct BokehParams {
    /// Depth layer (R channel of the layer), e.g. "depth" (Karma) or "Z".
    pub depth_layer: String,
    /// "real" (distance) or "inverse" (1/z, as written by common scanline renderers).
    pub depth_style: String,
    /// Real lens (focal length, aperture); otherwise multiplier and focus zone.
    pub real_lens: bool,
    /// Focal plane (scene units).
    pub focal_plane: f32,
    pub focal_length: f32,
    pub fstop: f32,
    /// mm, cm, m, inches, feet.
    pub world_scale: String,
    pub world_scale_mult: f32,
    pub multiplier: f32,
    /// Blur strength (in-house): multiplies all blurs, whatever the mode.
    pub strength: f32,
    pub front_mult: f32,
    pub back_mult: f32,
    pub focus_region: f32,
    /// "linear" or "quadratic".
    pub falloff: String,
    /// "circular" or "blades".
    pub kernel: String,
    pub blades: f32,
    pub curvature: f32,
    pub rotation: f32,
    pub softness: f32,
    pub aspect: f32,
    /// Maximum kernel size (diameter, pixels).
    pub max_kernel: f32,
    pub slices: u32,
    /// "defocused", "focal" (focal plane visualization), "shape" (filter shape), "matte".
    pub output: String,
    /// "both", "front", "back".
    pub focus_output: String,
    /// No depth layer: everything at infinity, the whole image blurred (the usual depth-defocus convention);
    /// otherwise the image passes through.
    pub no_depth_far: bool,
    /// Depth edges (pixels): each pixel takes the farthest depth within this distance. A
    /// render's depth pass is not antialiased and its objects overlap the background a few
    /// pixels in the image: without this, those pixels stay sharp around an object in focus.
    pub edge_fix: f32,
}

impl Default for BokehParams {
    fn default() -> Self {
        BokehParams {
            depth_layer: "depth".into(),
            depth_style: "real".into(),
            real_lens: false,
            focal_plane: 100.0,
            focal_length: 35.0,
            fstop: 6.0,
            world_scale: "cm".into(),
            world_scale_mult: 1.0,
            multiplier: 1.0,
            strength: 1.0,
            front_mult: 1.0,
            back_mult: 1.0,
            focus_region: 1.0,
            falloff: "linear".into(),
            kernel: "circular".into(),
            blades: 6.0,
            curvature: 0.1,
            rotation: 0.0,
            softness: 0.1,
            aspect: 1.0,
            max_kernel: 256.0,
            slices: 10,
            output: "defocused".into(),
            focus_output: "both".into(),
            no_depth_far: false,
            edge_fix: 3.0,
        }
    }
}

pub const WORLD_SCALES: [(&str, f64); 5] = [("mm", 1.0), ("cm", 10.0), ("m", 1000.0), ("inches", 25.4), ("feet", 304.8)];

/// The Bokeh's input slot for a camera ("camera").
pub const CAMERA_INPUT: usize = 2;

/// The lens a Bokeh reads from the Camera on its camera input, at one frame.
///
/// Units, as `BokehParams::coc` reads them: the focal length is in mm, as the camera's and the
/// node's own; the focus distance is in scene units, as the camera's position and the depth
/// pass are, so it becomes the node's `focal_plane` unchanged: `world_scale` then turns depth
/// and focal plane alike into mm (zf = z·u, ff = F·u) before the thin-lens formula with f in mm.
/// The camera's film back is not read: the blur's size in pixels keeps the node's 18.672 mm
/// reference, so a typed value and the same value from a camera blur alike.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraLens {
    /// The Camera node.
    pub camera: usize,
    /// Focal length (mm).
    pub focal_length: f64,
    /// f-number; None when the camera's is 0 (unknown, USD's "no depth of field").
    pub fstop: Option<f64>,
    /// Focus distance (scene units); None when the camera's is 0 (unknown).
    pub focus_distance: Option<f64>,
}

/// The lens of the Camera on Bokeh node `id`'s camera input (through Dots, group routes and
/// disabled nodes) at frame `f`: the file's sample at that frame when the camera uses its file,
/// else its settings. None without a camera there.
pub fn camera_lens(g: &Graph, id: usize, f: i32) -> Option<CameraLens> {
    let n = g.get(id)?;
    if !matches!(n.kind, NodeKind::Bokeh(_)) {
        return None;
    }
    let cam = crate::geo3d::camera_source(g, n.inputs.get(CAMERA_INPUT).copied().flatten())?;
    let c = crate::geo3d::camera_at(g, cam, f)?;
    let known = |v: f64| (v > 0.0 && v.is_finite()).then_some(v);
    Some(CameraLens { camera: cam, focal_length: c.focal, fstop: known(c.fstop), focus_distance: known(c.focus_distance) })
}

/// The settings Bokeh node `id` renders with at the graph's frame (`BokehParams::with_lens`).
pub fn effective(g: &Graph, id: usize, bp: &BokehParams) -> BokehParams {
    bp.with_lens(camera_lens(g, id, g.frame).as_ref())
}

impl BokehParams {
    /// The settings rendered with a linked camera's lens: in real-lens mode its focal length,
    /// f-stop and focus distance (as the focal plane) replace the node's own, except those the
    /// camera does not know. The multiplier mode has no lens to take: unchanged.
    pub fn with_lens(&self, lens: Option<&CameraLens>) -> BokehParams {
        let mut bp = self.clone();
        if let (true, Some(l)) = (self.real_lens, lens) {
            if l.focal_length > 0.0 && l.focal_length.is_finite() {
                bp.focal_length = l.focal_length as f32;
            }
            if let Some(n) = l.fstop {
                bp.fstop = n as f32;
            }
            if let Some(d) = l.focus_distance {
                bp.focal_plane = d as f32;
            }
        }
        bp
    }

    fn unit_mm(&self) -> f64 {
        WORLD_SCALES.iter().find(|(n, _)| *n == self.world_scale).map_or(10.0, |(_, v)| *v) * self.world_scale_mult.max(1e-6) as f64
    }

    /// Signed blur radius (pixels, level 0; negative in front of the focal plane) for a
    /// depth `d` read in a w × h image.
    pub fn coc(&self, d: f64, w: u32, h: u32) -> f64 {
        let mut z = if self.depth_style == "inverse" { if d.abs() > 1e-12 { 1.0 / d } else { f64::INFINITY } } else { d };
        if !(z > 0.0) {
            z = f64::INFINITY; // no geometry: at infinity
        }
        let fp = self.focal_plane as f64;
        let r = if self.real_lens {
            let u = self.unit_mm();
            let (zf, ff, f, n) = (z * u, fp * u, self.focal_length as f64, self.fstop.max(0.1) as f64);
            let k = if z.is_finite() { (zf - ff).abs() / zf } else { 1.0 };
            let c = f * f / (n * (ff - f).max(1e-6)) * k;
            c / 2.0 * ((w as f64) * (h as f64)).sqrt() / 18.672
        } else {
            // sharp within the focus region; beyond, the blur grows with the distance past it,
            // relative to the depth (as a lens): toward "blur size" far behind, larger in front
            let half = (self.focus_region as f64 / 2.0).max(0.0);
            let mut t = if z.is_finite() { ((z - fp).abs() - half).max(0.0) / z } else { 1.0 };
            if self.falloff == "quadratic" {
                t *= t;
            }
            self.multiplier as f64 / 2.0 * t
        };
        let front = z < fp;
        let r = r * if front { self.front_mult } else { self.back_mult } as f64 * self.strength.max(0.0) as f64;
        let r = r.min(self.max_kernel as f64 / 2.0);
        if front {
            -r
        } else {
            r
        }
    }
}

/// Kernel parameter block for the GPU (shape, normalization, CoC).
fn shape_value(bp: &BokehParams, x: f64, y: f64) -> f64 {
    // x, y: normalized coordinates (1 = radius)
    let (s, c) = (-(bp.rotation as f64).to_radians()).sin_cos();
    let (u, v) = (x * c - y * s, x * s + y * c);
    let v = v / (bp.aspect as f64).max(0.05);
    let r = (u * u + v * v).sqrt();
    let rb = if bp.kernel == "blades" { blade_rb(bp, u, v) } else { r };
    if bp.softness > 0.0 {
        ((1.0 - rb * rb) / bp.softness as f64).clamp(0.0, 1.0)
    } else if rb <= 1.0 {
        1.0
    } else {
        0.0
    }
}

/// Bladed iris (in-house, more realistic): each blade is a circular arc
/// of radius 1/curvature (0 = straight sides, 1 = circle), vertices on the unit circle.
/// Returns 1 + signed distance to the edge, neighbouring blades blended by a smooth max
/// (width tied to softness): soft edge rounded at the corners, no radial ridge.
fn blade_rb(bp: &BokehParams, u: f64, v: f64) -> f64 {
    let n = bp.blades.round().max(3.0) as f64;
    let seg = std::f64::consts::TAU / n;
    let ph = seg / 2.0;
    let curv = bp.curvature.clamp(0.0, 1.0) as f64;
    let s = bp.softness as f64;
    let w = if s < 1.0 { 1.0 - (1.0 - s).max(0.0).sqrt() } else { 1.0 };
    let k = (0.5 * w).max(0.003);
    let i = (v.atan2(u) / seg).floor();
    let mut d = [0.0f64; 3];
    for (j, dj) in d.iter_mut().enumerate() {
        let th = (i + j as f64 - 0.5) * seg;
        let (ny, nx) = th.sin_cos();
        *dj = if curv < 1e-3 {
            u * nx + v * ny - ph.cos()
        } else {
            let rb = 1.0 / curv;
            let m = ph.cos() + rb - (rb * rb - ph.sin() * ph.sin()).sqrt();
            let (cx, cy) = (-nx * (rb - m), -ny * (rb - m));
            ((u - cx).powi(2) + (v - cy).powi(2)).sqrt() - rb
        };
    }
    let mx = d.iter().cloned().fold(f64::MIN, f64::max);
    1.0 + mx + k * d.iter().map(|x| ((x - mx) / k).exp()).sum::<f64>().ln()
}

/// Antialiased shape for a kernel of radius `r` pixels (like the GPU kernel).
fn shape_aa(bp: &BokehParams, x: f64, y: f64, r: f64) -> f64 {
    let soft = bp.softness;
    let mut b = bp.clone();
    b.softness = 0.0;
    // normalized radius of the shape: recovered from zero softness over a small step
    let (s, c) = (-(bp.rotation as f64).to_radians()).sin_cos();
    let (u, v) = (x * c - y * s, (x * s + y * c) / (bp.aspect as f64).max(0.05));
    let mut rb = (u * u + v * v).sqrt();
    if bp.kernel == "blades" {
        rb = blade_rb(bp, u, v);
    }
    let _ = b;
    if soft > 0.0 {
        let s0 = soft as f64;
        if r * s0 * 0.5 < 1.0 {
            let re = (1.0 - s0 * 0.5).max(0.0).sqrt();
            return (r * (re - rb) + 0.5).clamp(0.0, 1.0);
        }
        shape_value(bp, x, y)
    } else {
        (r * (1.0 - rb) + 0.5).clamp(0.0, 1.0)
    }
}

/// Sum of the weights of the radius-R kernel (whole pixels around the centre): normalization.
fn kernel_sum(bp: &BokehParams, r: f64) -> f64 {
    let n = r.ceil() as i64 + 1;
    let mut s = 0.0;
    for dy in -n..=n {
        for dx in -n..=n {
            s += shape_aa(bp, dx as f64 / r, dy as f64 / r, r);
        }
    }
    s.max(1e-9)
}

impl Engine {
    pub(crate) fn bokeh_eval(&mut self, bp: &BokehParams, inputs: &[Option<usize>], hash: u64, level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let mut out = vec![NO_TILE; tiles.len()];
        let Some(inp) = inputs.first().copied().flatten() else { return out };
        let dsrc = inputs.get(1).copied().flatten().unwrap_or(inp);
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let scale = (1u32 << level) as f64;
        let has_depth = self.graph.layers(dsrc, &self.sources).iter().any(|l| l.name == bp.depth_layer);
        let dfloat = self.layer_is_float(dsrc, &bp.depth_layer);
        // blur range of the image (min / max depths read from a small version)
        // no depth and `no_depth_far`: depth 0 everywhere (read as infinity), uniform blur
        let uniform = !has_depth && bp.no_depth_far;
        let (cmin, cmax) = if has_depth {
            self.bokeh_range(bp, dsrc, w, h)
        } else if uniform {
            let c = bp.coc(0.0, w, h);
            (c, c)
        } else {
            (0.0, 0.0)
        };
        // margin: the small version averages depths (object edges)
        let rmax_l = ((cmin.abs().max(cmax.abs()) * 1.15).min(bp.max_kernel as f64 / 2.0) / scale).ceil() as i64 + 1;
        // tiles read: the requested area grown by the largest blur
        let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
        for t in tiles {
            x0 = x0.min(t.tx as i64);
            y0 = y0.min(t.ty as i64);
            x1 = x1.max(t.tx as i64);
            y1 = y1.max(t.ty as i64);
        }
        // large blurs: distant sources (beyond FINE pixels) read from a version
        // reduced 2^cm times, each cell weighing for its 4^cm pixels
        const FINE: i64 = 24;
        let cm: u32 = if rmax_l > 64 { ((rmax_l as f64 / 48.0).log2().ceil() as u32).max(1) } else { 0 };
        let fine_r = if cm > 0 { FINE } else { rmax_l };
        let mt = (fine_r + TILE as i64 - 1) / TILE as i64;
        let mut need = Vec::new();
        if bp.output == "defocused" || bp.output == "focal" || bp.output == "matte" {
            let m = if bp.output == "defocused" { mt } else { 0 };
            for ty in (y0 - m).max(0)..=(y1 + m).min(gy as i64 - 1) {
                for tx in (x0 - m).max(0)..=(x1 + m).min(gx as i64 - 1) {
                    need.push(TileCoord { tx: tx as u32, ty: ty as u32 });
                }
            }
        }
        // only the pixels the blur reads around the tiles (`fine_r`, the reduced version beyond):
        // depth correction reads a separate margin around its own tiles.
        let part = bp.output == "defocused" && !self.whole_tiles && fine_r + 2 < TILE as i64;
        let img = if part && !need.is_empty() {
            let fr = (fine_r + 2) as u32;
            let r = [
                (x0 as u32 * TILE).saturating_sub(fr),
                (y0 as u32 * TILE).saturating_sub(fr),
                ((x1 as u32 + 1) * TILE + fr).min(lw),
                ((y1 as u32 + 1) * TILE + fr).min(lh),
            ];
            let rects: Vec<crate::Rect> = need
                .iter()
                .map(|t| {
                    let tr = Self::tile_rect(*t, lw, lh);
                    [r[0].max(tr[0]), r[1].max(tr[1]), r[2].min(tr[2]).max(r[0].max(tr[0])), r[3].min(tr[3]).max(r[1].max(tr[1]))]
                })
                .collect();
            self.eval_need(inp, RGBA, level, &need, Some(&rects))
        } else {
            self.eval(inp, RGBA, level, &need)
        };
        let sub_table = |need: &[TileCoord], refs: &[TileRef]| -> Vec<u32> {
            if need.is_empty() {
                return vec![0, 0, 0, 0];
            }
            let (ox, oy) = (need.iter().map(|t| t.tx).min().unwrap(), need.iter().map(|t| t.ty).min().unwrap());
            let (ex, ey) = (need.iter().map(|t| t.tx).max().unwrap() + 1, need.iter().map(|t| t.ty).max().unwrap() + 1);
            let map: HashMap<TileCoord, u32> = need.iter().copied().zip(refs.iter().map(|r| r[0])).collect();
            let mut v = vec![ox, oy, ex - ox, ey - oy];
            for ty in oy..ey {
                for tx in ox..ex {
                    v.push(*map.get(&TileCoord { tx, ty }).unwrap_or(&NONE));
                }
            }
            v
        };
        let ti = sub_table(&need, &img);
        // depth edges: the farthest depth within `edge_fix` pixels, in tiles of their own
        // (half, R) that the blur reads instead of the depth; the reduced version below too
        // (one source must blur the same in both, or the fine area shows as rectangles)
        let fixing = has_depth && bp.edge_fix > 0.0 && bp.output == "defocused";
        // A corrected depth tile is cached whole. Even its outermost pixels need
        // their neighbours, including when it first serves only the edge of a blur.
        let depth_table = |e: &mut Engine, tiles: &[TileCoord], l: u32| {
            if !has_depth {
                return (vec![0; 4], 0);
            }
            if !fixing {
                return (sub_table(tiles, &e.eval(dsrc, &bp.depth_layer, l, tiles)), 0);
            }
            let r = (bp.edge_fix as f64 / (1u64 << l) as f64).round().clamp(1.0, 8.0) as u32;
            let (lw, lh) = level_size(w, h, l);
            let (ts, rects) = Self::grow_need(tiles, None, r, r, lw, lh);
            let refs = e.eval_need(dsrc, &bp.depth_layer, l, &ts, Some(&rects));
            (sub_table(&ts, &refs), r)
        };
        let (mut td, fix_r) = depth_table(self, &need, level);
        let mut dfloat = dfloat;
        if fixing {
            if let Some(fixed) = self.bokeh_depth_fix(bp, &need, &td, dfloat, hash, (w, h, level), fix_r) {
                td = sub_table(&need, &fixed);
                dfloat = false;
            }
        }
        // reduced version (large blurs)
        let lc = level + cm;
        let (cw, ch) = level_size(w, h, lc);
        let (mut ti2, mut td2) = (vec![0, 0, 0, 0], vec![0, 0, 0, 0]);
        if cm > 0 && bp.output == "defocused" {
            let (cgx, cgy) = tile_grid(cw, ch);
            let k = 1i64 << cm;
            let m = rmax_l / k + 2;
            let (cx0, cy0) = ((x0 * TILE as i64) / k - m, (y0 * TILE as i64) / k - m);
            let (cx1, cy1) = (((x1 + 1) * TILE as i64) / k + m, ((y1 + 1) * TILE as i64) / k + m);
            let mut cneed = Vec::new();
            for ty in (cy0 / TILE as i64).max(0)..=(cy1 / TILE as i64).min(cgy as i64 - 1) {
                for tx in (cx0 / TILE as i64).max(0)..=(cx1 / TILE as i64).min(cgx as i64 - 1) {
                    cneed.push(TileCoord { tx: tx as u32, ty: ty as u32 });
                }
            }
            let cimg = self.eval(inp, RGBA, lc, &cneed);
            ti2 = sub_table(&cneed, &cimg);
            let (coarse, fix_r) = depth_table(self, &cneed, lc);
            td2 = coarse;
            if fixing {
                let fl = self.layer_is_float(dsrc, &bp.depth_layer);
                match self.bokeh_depth_fix(bp, &cneed, &td2, fl, hash, (w, h, lc), fix_r) {
                    Some(fixed) => td2 = sub_table(&cneed, &fixed),
                    // both tables are read with one depth format: no fixed fine depth without it
                    None => {
                        td = sub_table(&need, &self.eval(dsrc, &bp.depth_layer, level, &need));
                        dfloat = fl;
                    }
                }
            }
        }
        // kernel normalization: exact sum up to R = 16, analytic area beyond
        let norm_key = format!("{:?}{:?}{:?}{:?}{:?}{:?}{:?}", bp.kernel, bp.blades, bp.curvature, bp.rotation, bp.softness, bp.aspect, 0);
        let norms = self.bokeh_norms(bp, &norm_key);
        let f = |v: f64| (v as f32).to_bits();
        // block: [img, depth, depth float, w0, h0, level, parameters…, normalizations]
        let mut blk: Vec<u32> = Vec::new();
        let hdr = 40u32;
        blk.resize(hdr as usize, 0);
        let u = bp.unit_mm();
        let vals: [(usize, u32); 30] = [
            (2, dfloat as u32),
            (3, w),
            (4, h),
            (5, level),
            (6, f(scale)),
            (7, bp.real_lens as u32),
            (8, (bp.depth_style == "inverse") as u32),
            (9, f(bp.focal_plane as f64)),
            (10, f(u)),
            (11, f(bp.focal_length as f64)),
            (12, f(bp.fstop.max(0.1) as f64)),
            (13, f(bp.multiplier as f64)),
            (14, f(bp.front_mult as f64 * bp.strength.max(0.0) as f64)),
            (15, f(bp.back_mult as f64 * bp.strength.max(0.0) as f64)),
            (16, f(bp.focus_region as f64)),
            (17, (bp.falloff == "quadratic") as u32),
            (18, f(bp.max_kernel as f64 / 2.0)),
            (19, (bp.kernel == "blades") as u32),
            (20, f(bp.blades.round().max(3.0) as f64)),
            (21, f(bp.curvature.clamp(0.0, 1.0) as f64)),
            (22, f(-(bp.rotation as f64).to_radians())),
            (23, f(bp.softness as f64)),
            (24, f((bp.aspect as f64).max(0.05))),
            (25, bp.slices.clamp(1, 16)),
            (26, f(cmin / scale)),
            (27, f(cmax / scale)),
            (28, match bp.output.as_str() { "focal" => 1, "shape" => 2, "matte" => 3, _ => 0 }),
            (29, match bp.focus_output.as_str() { "front" => 1, "back" => 2, _ => 0 }),
            (30, rmax_l.clamp(0, 255) as u32),
            (31, (has_depth || uniform) as u32),
        ];
        for (k, v) in vals {
            blk[k] = v;
        }
        blk[32] = hdr; // start of normalizations (relative)
        blk[35] = cm;
        blk[36] = fine_r as u32;
        blk[37] = cw;
        blk[38] = ch;
        blk.extend(norms.iter().map(|v| v.to_bits()));
        let ti_off = blk.len() as u32;
        blk.extend(ti);
        let td_off = blk.len() as u32;
        blk.extend(td);
        blk[0] = ti_off;
        blk[1] = td_off;
        blk[33] = blk.len() as u32;
        blk.extend(ti2);
        blk[34] = blk.len() as u32;
        blk.extend(td2);
        let Some(off) = self.push_aux(&blk) else { return out };
        let mut jobs = Vec::with_capacity(tiles.len());
        for (i, t) in tiles.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
            j.pad2 = off;
            jobs.push(j);
            out[i] = r;
        }
        self.dispatch(Kernel::Bokeh, &jobs);
        out
    }

    /// Depth edges: the tiles `need` of the depth whose table is `table`, each pixel taking the
    /// farthest depth within `r` pixels (half tiles, R). None when the pool cannot hold them.
    #[allow(clippy::too_many_arguments)]
    fn bokeh_depth_fix(&mut self, bp: &BokehParams, need: &[TileCoord], table: &[u32], dfloat: bool, hash: u64, (w, h, level): (u32, u32, u32), r: u32) -> Option<Vec<TileRef>> {
        if need.is_empty() {
            return None;
        }
        let (lw, lh) = level_size(w, h, level);
        // block read by bk_depth: [_, table offset, depth float, …, 8: 1/z]
        let mut fb = vec![0u32; 40];
        fb[1] = 40;
        fb[2] = dfloat as u32;
        fb[8] = (bp.depth_style == "inverse") as u32;
        fb.extend_from_slice(table);
        let foff = self.push_aux(&fb)?;
        let fh = hash ^ 0xB0CE_DE77_0000_0001 ^ (r as u64) << 40;
        let mut fixed = vec![NO_TILE; need.len()];
        let mut jobs = Vec::new();
        for (k, t) in need.iter().enumerate() {
            let key = TileKey { hash: fh, level, tx: t.tx, ty: t.ty, part: 0 };
            if let Some(r) = self.lookup(key, false) {
                fixed[k] = r;
                continue;
            }
            let ref_ = self.alloc_ref(key, false)?;
            let mut j = Job::new(ref_[0], level, *t, lw, lh, [0.0; 16]);
            j.p[0] = r as f32;
            j.pad2 = foff;
            jobs.push(j);
            fixed[k] = ref_;
        }
        if !jobs.is_empty() {
            self.dispatch(Kernel::BokehDepth, &jobs);
        }
        Some(fixed)
    }

    /// Normalizations: 1 / kernel sum for R = 0, 1/16, … 16, then area of the unit shape
    /// (for R > 16: 1 / (area · R²)).
    fn bokeh_norms(&mut self, bp: &BokehParams, key: &str) -> Arc<Vec<f32>> {
        if let Some(v) = self.bokeh_norm_cache.get(key) {
            return v.clone();
        }
        let mut v: Vec<f32> = (0..=256).map(|i| (1.0 / kernel_sum(bp, (i as f64 / 16.0).max(0.25))) as f32).collect();
        // area of the unit shape, finely sampled
        let n = 400;
        let mut a = 0.0;
        for y in 0..n {
            for x in 0..n {
                a += shape_value(bp, (x as f64 + 0.5) / n as f64 * 2.4 - 1.2, (y as f64 + 0.5) / n as f64 * 2.4 - 1.2);
            }
        }
        v.push((a * (2.4 / n as f64) * (2.4 / n as f64)) as f32);
        let v = Arc::new(v);
        if self.bokeh_norm_cache.len() > 16 {
            self.bokeh_norm_cache.clear();
        }
        self.bokeh_norm_cache.insert(key.to_string(), v.clone());
        v
    }

    /// Signed min / max blurs of the image (radii, level-0 pixels), read from a small version
    /// of the depth; cached.
    fn bokeh_range(&mut self, bp: &BokehParams, dsrc: usize, w: u32, h: u32) -> (f64, f64) {
        let dh = self.graph.get(dsrc).map_or(0, |n| n.hash);
        let key = hash_words(&[dh, hstr(&format!("{bp:?}")), 0xB0E4]);
        if let Some(v) = self.bokeh_ranges.get(&key) {
            return *v;
        }
        // a level where the image fits in a few tiles; min / max depths → blurs
        let levels = level_count(w, h);
        let lv = (0..levels).find(|&l| {
            let (a, b) = level_size(w, h, l);
            a.max(b) <= 512
        });
        let lv = lv.unwrap_or(levels - 1);
        let (lw, lh) = level_size(w, h, lv);
        let all = all_tiles(lw, lh);
        let refs = self.eval(dsrc, &bp.depth_layer.clone(), lv, &all);
        let fl = self.layer_is_float(dsrc, &bp.depth_layer);
        // float tile: the first half carries R, G as f32 (two words per pixel, like half)
        let r0: Vec<TileRef> = refs.iter().map(|r| [r[0], NONE]).collect();
        let data = self.read_tiles_half(&r0);
        self.encoder = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("adam frame") }));
        let t = TILE as usize;
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for (k, tc) in all.iter().enumerate() {
            for py in 0..t.min(lh as usize - tc.ty as usize * t) {
                for px in 0..t.min(lw as usize - tc.tx as usize * t) {
                    let i = py * t + px;
                    let d = if fl { f32::from_bits(data[k][i * 2]) as f64 } else { half::f16::from_bits(data[k][i * 2] as u16).to_f32() as f64 };
                    let c = bp.coc(d, w, h);
                    lo = lo.min(c);
                    hi = hi.max(c);
                }
            }
        }
        if lo > hi {
            (lo, hi) = (0.0, 0.0);
        }
        if self.bokeh_ranges.len() > 64 {
            self.bokeh_ranges.clear();
        }
        self.bokeh_ranges.insert(key, (lo, hi));
        (lo, hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo3d::{CamSample, CameraParams};

    /// A Camera using its file: 35 mm at f/2.8, the focus pulled from 3 (frame 1) to 6 (frame 2).
    fn focus_pull() -> CameraParams {
        let mut cp = CameraParams { use_file: true, file: "shot.usd".into(), prim: "/cam".into(), ..Default::default() };
        cp.samples.insert(1, CamSample { focal: 35.0, fstop: 2.8, focus_distance: 3.0, ..Default::default() });
        cp.samples.insert(2, CamSample { focal: 35.0, fstop: 2.8, focus_distance: 6.0, ..Default::default() });
        cp
    }

    fn own() -> BokehParams {
        BokehParams { real_lens: true, focal_plane: 100.0, focal_length: 50.0, fstop: 6.0, ..Default::default() }
    }

    /// Camera1 → Dot1 → Bokeh1's camera input.
    fn linked(cp: CameraParams, bp: BokehParams) -> (Graph, usize, usize) {
        let mut g = Graph::default();
        let cam = g.add("Camera1", NodeKind::Camera(Box::new(cp)), vec![], [0.0, 0.0]);
        let dot = g.add("Dot1", NodeKind::Dot, vec![Some(cam)], [0.0, 60.0]);
        let bk = g.add("Bokeh1", NodeKind::Bokeh(Box::new(bp)), vec![None, None, Some(dot)], [0.0, 120.0]);
        (g, cam, bk)
    }

    fn hash_at(g: &mut Graph, id: usize, f: i32) -> u64 {
        g.frame = f;
        g.rehash(&[]);
        g.get(id).unwrap().hash
    }

    #[test]
    fn a_focus_pull_on_the_camera_drives_the_bokeh() {
        let (mut g, cam, bk) = linked(focus_pull(), own());
        let (a, b) = (camera_lens(&g, bk, 1).unwrap(), camera_lens(&g, bk, 2).unwrap());
        assert_eq!(a, CameraLens { camera: cam, focal_length: 35.0, fstop: Some(2.8), focus_distance: Some(3.0) });
        assert_eq!(b, CameraLens { camera: cam, focal_length: 35.0, fstop: Some(2.8), focus_distance: Some(6.0) });
        // rendered with the camera's lens at the graph's frame, the node's own lens unused
        for (f, plane) in [(1, 3.0), (2, 6.0)] {
            g.frame = f;
            let p = effective(&g, bk, &own());
            assert_eq!((p.focal_plane, p.fstop, p.focal_length), (plane, 2.8, 35.0), "frame {f}");
            assert_eq!(BokehParams { focal_plane: 100.0, focal_length: 50.0, fstop: 6.0, ..p }, own());
        }
        // one image per frame: the cache does not give frame 1's to frame 2
        let (h1, h2) = (hash_at(&mut g, bk, 1), hash_at(&mut g, bk, 2));
        assert_ne!(h1, h2);
        assert_eq!(hash_at(&mut g, bk, 1), h1);
        // a camera changed by hand: a new image too
        if let Some(NodeKind::Camera(cp)) = g.get_mut(cam).map(|n| &mut n.kind) {
            cp.samples.get_mut(&1).unwrap().focus_distance = 4.0;
        }
        assert_ne!(hash_at(&mut g, bk, 1), h1);
    }

    #[test]
    fn without_a_camera_the_bokeh_keeps_its_own_lens() {
        let mut g = Graph::default();
        let bk = g.add("Bokeh1", NodeKind::Bokeh(Box::new(own())), vec![], [0.0, 0.0]);
        assert_eq!(g.get(bk).unwrap().inputs.len(), 3);
        assert_eq!(camera_lens(&g, bk, 1), None);
        assert_eq!(effective(&g, bk, &own()), own());
        // something else on the camera input: no lens either
        let other = g.add("Bokeh2", NodeKind::Bokeh(Box::new(own())), vec![], [0.0, 60.0]);
        g.get_mut(bk).unwrap().inputs[CAMERA_INPUT] = Some(other);
        assert_eq!(camera_lens(&g, bk, 1), None);
        assert_eq!(effective(&g, bk, &own()), own());
    }

    #[test]
    fn what_the_camera_does_not_know_stays_the_bokehs() {
        // a camera from its settings, f-stop unknown (0): the node's own f-stop stays
        let cp = CameraParams { focal: 24.0, focus_distance: 12.5, ..Default::default() };
        let (mut g, _, bk) = linked(cp, own());
        let l = camera_lens(&g, bk, 1).unwrap();
        assert_eq!((l.fstop, l.focus_distance), (None, Some(12.5)));
        let p = effective(&g, bk, &own());
        assert_eq!((p.focal_plane, p.fstop, p.focal_length), (12.5, 6.0, 24.0));
        // neither known: only the focal length comes from the camera
        let p = own().with_lens(Some(&CameraLens { focus_distance: None, ..l.clone() }));
        assert_eq!((p.focal_plane, p.fstop, p.focal_length), (100.0, 6.0, 24.0));
        // the multiplier mode has no lens to take
        let soft = BokehParams { real_lens: false, ..own() };
        assert_eq!(effective(&g, bk, &soft), soft);
        // a disabled node on the way passes the camera on; a disabled camera unlinks it
        let dot = g.get(bk).unwrap().inputs[CAMERA_INPUT].unwrap();
        g.get_mut(dot).unwrap().disabled = true;
        assert!(camera_lens(&g, bk, 1).is_some());
        let cam = g.get(dot).unwrap().inputs[0].unwrap();
        g.get_mut(cam).unwrap().disabled = true;
        assert_eq!(camera_lens(&g, bk, 1), None);
        assert_eq!(effective(&g, bk, &own()), own());
    }

    /// The same focus distance typed in the node or given by its camera: the same blur.
    #[test]
    fn a_camera_focus_blurs_as_the_same_value_typed() {
        let cp = CameraParams { focal: 50.0, fstop: 6.0, focus_distance: 30.0, ..Default::default() };
        let (g, _, bk) = linked(cp, own());
        let from_cam = effective(&g, bk, &own());
        let typed = BokehParams { focal_plane: 30.0, ..own() };
        assert_eq!(from_cam, typed);
        for d in [5.0, 29.0, 30.0, 80.0, 1e4] {
            assert_eq!(from_cam.coc(d, 1920, 1080), typed.coc(d, 1920, 1080));
        }
    }

    /// A scene saved before the camera input and the camera's lens: a Bokeh with two inputs, a
    /// Camera without f-stop nor focus distance. It opens unchanged and renders with its own lens.
    #[test]
    fn an_older_scene_opens_unchanged() {
        let mut g = Graph::default();
        let cam = g.add("Camera1", NodeKind::Camera(Box::new(CameraParams { focal: 35.0, ..Default::default() })), vec![], [0.0, 0.0]);
        let bk = g.add("Bokeh1", NodeKind::Bokeh(Box::new(own())), vec![Some(cam), Some(cam)], [0.0, 60.0]);
        let text = g.to_ron_string();
        let old = text.replace("fstop:0.0,focus_distance:0.0,", "").replace(&format!("inputs:[Some({cam}),Some({cam}),None]"), &format!("inputs:[Some({cam}),Some({cam})]"));
        assert!(!old.contains("focus_distance") && !old.contains(",None]"), "{old}");
        let back = Graph::from_ron_str(&old).unwrap();
        let (c, b) = (back.get(cam).unwrap(), back.get(bk).unwrap());
        assert_eq!(c.kind, NodeKind::Camera(Box::new(CameraParams { focal: 35.0, ..Default::default() })));
        assert_eq!(b.kind, NodeKind::Bokeh(Box::new(own())));
        assert_eq!(b.inputs, vec![Some(cam), Some(cam), None]);
        assert_eq!(camera_lens(&back, bk, 1), None);
        assert_eq!(effective(&back, bk, &own()), own());
    }
}
