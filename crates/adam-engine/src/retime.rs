//! Motion from the images: VectorGenerator (motion vectors computed by optical flow) and
//! Retime (speed changes, intermediate frames built along the motion).
//!
//! Both read their input at other frames than the current one (`eval_at`: the graph set to
//! that frame, evaluated, set back). The flow is computed on the CPU at a reduced size (at
//! most `detail` pixels wide) between two frames, in both directions, and kept in memory.
//!
//! VectorGenerator's "forward" layer: motion to the next frame (x, y) and to the previous one
//! (z, w), in full-resolution pixels, Y up — like Render3D's, read by VectorBlur's standard
//! preset. Retime: output frame f shows input time s (speed, or an animatable input frame);
//! between two frames, each one is pulled along the flow towards s and the two are blended,
//! weighted by how well the forward and backward flows agree (occlusions).

use crate::flow::{flow, Img};
use crate::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct VectorGenParams {
    /// Width of the analysis (pixels): more is finer and slower.
    pub detail: u32,
}

impl Default for VectorGenParams {
    fn default() -> Self {
        VectorGenParams { detail: 960 }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RetimeParams {
    /// "speed" (input time = start + (frame − start) × speed) or "frame" (input frame given,
    /// animatable).
    pub timing: String,
    pub speed: f32,
    /// Frame where output and input coincide (speed timing).
    pub start: i32,
    pub input_frame: f32,
    /// "motion" (along the flow), "blend" (cross-fade) or "nearest" (frame repeat).
    pub method: String,
    pub filter: String,
    /// Width of the motion analysis (pixels).
    pub detail: u32,
}

impl Default for RetimeParams {
    fn default() -> Self {
        RetimeParams { timing: "speed".into(), speed: 0.5, start: 1, input_frame: 1.0, method: "motion".into(), filter: "Cubic".into(), detail: 960 }
    }
}

impl RetimeParams {
    /// Input time shown at output frame f.
    pub fn source_time(&self, f: i32) -> f64 {
        match self.timing.as_str() {
            "frame" => self.input_frame as f64,
            // (the difference in 64 bits: a start at the 32-bit limits wrapped it round)
            _ => self.start as f64 + (f as f64 - self.start as f64) * self.speed as f64,
        }
    }

    /// Output frames whose input time falls in the input's frames `a..=b` (the timeline's range,
    /// a Write's default one): speed timing stretches or squeezes them about `start` (half speed:
    /// twice the frames), a negative speed plays them backwards. None when the input time does not
    /// follow the frame (frame timing; a speed of 0, under 0.001 or not a number: a hold), the
    /// input's range then standing.
    pub fn output_range(&self, (a, b): (i32, i32)) -> Option<(i32, i32)> {
        if self.timing == "frame" || !self.speed.is_finite() || self.speed.abs() < 1e-3 {
            return None;
        }
        let (s, v) = (self.start as f64, self.speed as f64);
        let (x, y) = (s + (a as f64 - s) / v, s + (b as f64 - s) / v);
        let (lo, hi) = (x.min(y), x.max(y));
        // (a little slack: a speed of 0.3 is not exactly 0.3 in 32 bits, nor 9 / 0.3 exactly 30)
        let (mut first, mut last) = ((lo - 1e-3).ceil(), (hi + 1e-3).floor());
        // no whole frame inside (a fast speed over a single frame): the nearest one
        if first > last {
            first = ((lo + hi) / 2.0).round();
            last = first;
        }
        let held = |f: f64| f.clamp(i32::MIN as f64, i32::MAX as f64) as i32;
        Some((held(first), held(last)))
    }
}

/// Flow between two frames of a node, both ways, at a reduced size.
pub struct FlowPair {
    pub w: usize,
    pub h: usize,
    /// Full-resolution pixels per flow pixel.
    pub scale: f32,
    /// From frame a to frame b, and back (flow pixels).
    pub fwd: Vec<[f32; 2]>,
    pub bwd: Vec<[f32; 2]>,
    /// For the GPU: [w, h, scale, fwd (2 × w × h f32), bwd].
    pub words: Arc<Vec<u32>>,
}

impl FlowPair {
    /// Bilinear sample of a field at flow pixel (x, y).
    fn sample(&self, field: &[[f32; 2]], x: f32, y: f32) -> [f32; 2] {
        let (w, h) = (self.w as i64, self.h as i64);
        let at = |x: i64, y: i64| field[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize];
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let l = |a: [f32; 2], b: [f32; 2], t: f32| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        l(l(at(x0, y0), at(x0 + 1, y0), fx), l(at(x0, y0 + 1), at(x0 + 1, y0 + 1), fx), fy)
    }
}

impl Engine {
    /// Tiles of node `n` at another frame (graph set to it, evaluated, set back), and the
    /// node's fingerprint there.
    pub(crate) fn eval_at(&mut self, n: usize, layer: &str, level: u32, tiles: &[TileCoord], frame: i32) -> (Vec<TileRef>, u64) {
        self.eval_at_routed(n, layer, level, tiles, frame, None)
    }

    pub(crate) fn eval_at_routed(&mut self, n: usize, layer: &str, level: u32, tiles: &[TileCoord], frame: i32, offset: Option<usize>) -> (Vec<TileRef>, u64) {
        let f = self.graph.frame;
        if frame == f {
            let h = self.graph.get(n).map_or(0, |x| x.hash);
            return (self.eval(n, layer, level, tiles), h);
        }
        let here = self.graph.size(n, &self.sources);
        // set_frame points *all* Reads at this time. Keep only the failures on
        // the branch being asked for, without charging them to its neighbours.
        let saved = offset.map(|id| (id, std::mem::take(&mut self.missing_frames)));
        self.set_frame(frame);
        self.graph.rehash(&self.sources);
        // its size there is not the one the image is computed in (`Graph::size` at the frame
        // computed): noted for the farm render's warning (held at a few, the window never clears it)
        let there = self.graph.size(n, &self.sources);
        if there != here && self.size_changes.len() < 64 {
            self.size_changes.insert((n, f, here, frame, there));
        }
        let h = self.graph.get(n).map_or(0, |x| x.hash);
        let r = self.eval(n, layer, level, tiles);
        if let Some((id, before)) = saved {
            let failed = if self.missing_frames.is_empty() && self.missing_reads.is_empty() && self.scene_errors.is_empty() { Vec::new() } else { self.missing_inputs(n) };
            self.missing_frames = before;
            if !failed.is_empty() {
                self.missing_frames.entry(id).or_default().extend(failed);
            }
        }
        self.set_frame(f);
        self.graph.rehash(&self.sources);
        (r, h)
    }

    /// Luminance of node `n` at a frame, at `level` (CPU), with its fingerprint there.
    fn luma_at(&mut self, n: usize, frame: i32, level: u32) -> (Img, u64) {
        let (w, h) = self.graph.size(n, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let (refs, hash) = self.eval_at(n, RGBA, level, &tiles, frame);
        let words = self.read_tiles_half(&refs);
        // the frame goes on after the readback
        self.jobs_off = 0;
        self.encoder = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("adam frame (after readback)") }));
        let mut l = vec![0.0f32; (lw * lh) as usize];
        let t = TILE as usize;
        for (tc, wd) in tiles.iter().zip(words) {
            if wd.is_empty() {
                continue;
            }
            let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
            for y in y0..(y0 + t).min(lh as usize) {
                for x in x0..(x0 + t).min(lw as usize) {
                    let v = crate::vectorblur::vb_raw(false, &wd, None, (y - y0) * t + (x - x0));
                    l[y * lw as usize + x] = 0.272229 * v[0] + 0.674082 * v[1] + 0.0536895 * v[2];
                }
            }
        }
        (Img::from_luma(lw as usize, lh as usize, &l), hash)
    }

    /// RGBA of node `n` at a frame and `level` (rows from the top), without moving the current
    /// frame; in bands of tiles so that a large image fits in video memory. None: empty node or
    /// not enough video memory.
    pub fn rgba_at(&mut self, n: usize, frame: i32, level: u32) -> Option<(usize, usize, Vec<f32>)> {
        let (w, h) = self.graph.size(n, &self.sources);
        if w <= 1 || h <= 1 {
            return None;
        }
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let (lw, lh) = (lw as usize, lh as usize);
        let t = TILE as usize;
        let mut out = vec![0f32; lw * lh * 4];
        for band in tiles.chunks(64) {
            self.begin_frame();
            let (refs, _) = self.eval_at(n, RGBA, level, band, frame);
            if self.stats.out_of_memory > 0 {
                self.discard_frame();
                return None;
            }
            let words = self.read_tiles_half(&refs);
            for (tc, wd) in band.iter().zip(words) {
                if wd.is_empty() {
                    continue;
                }
                let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
                for y in y0..(y0 + t).min(lh) {
                    for x in x0..(x0 + t).min(lw) {
                        let v = crate::vectorblur::vb_raw(false, &wd, None, (y - y0) * t + (x - x0));
                        out[(y * lw + x) * 4..(y * lw + x) * 4 + 4].copy_from_slice(&v);
                    }
                }
            }
        }
        Some((lw, lh, out))
    }

    /// Flow between frames a and b of node `n` (both ways), analysed at most `detail` wide.
    pub(crate) fn flow_pair(&mut self, n: usize, a: i32, b: i32, detail: u32) -> Option<Arc<FlowPair>> {
        let (w, h) = self.graph.size(n, &self.sources);
        if w <= 1 || h <= 1 {
            return None;
        }
        let mut level = 0;
        while (w >> level) > detail.max(64) && level < 8 {
            level += 1;
        }
        // fingerprints of the input at both frames (without computing it)
        let ha = self.hash_at(n, a);
        let hb = self.hash_at(n, b);
        let key = hash_words(&[ha, hb, level as u64]);
        if let Some(p) = self.flows.get(&key) {
            return Some(p.clone());
        }
        let t0 = std::time::Instant::now();
        let (ia, _) = self.luma_at(n, a, level);
        let (ib, _) = self.luma_at(n, b, level);
        let (fwd, bwd) = rayon::join(|| flow(&ia, &ib), || flow(&ib, &ia));
        let scale = (1u32 << level) as f32;
        let mut words = vec![ia.w as u32, ia.h as u32, scale.to_bits()];
        for v in fwd.iter().chain(bwd.iter()) {
            words.push(v[0].to_bits());
            words.push(v[1].to_bits());
        }
        if std::env::var_os("GEAR_COMP_PROF").is_some() {
            eprintln!("flow {a} ↔ {b}: {}×{} in {:.2} s", ia.w, ia.h, t0.elapsed().as_secs_f64());
        }
        let p = Arc::new(FlowPair { w: ia.w, h: ia.h, scale, fwd, bwd, words: Arc::new(words) });
        if self.flows.len() > 24 {
            self.flows.clear();
        }
        self.flows.insert(key, p.clone());
        Some(p)
    }

    /// Fingerprint of node `n` at a frame.
    pub(crate) fn hash_at(&mut self, n: usize, frame: i32) -> u64 {
        let f = self.graph.frame;
        if frame == f {
            return self.graph.get(n).map_or(0, |x| x.hash);
        }
        self.set_frame(frame);
        self.graph.rehash(&self.sources);
        let h = self.graph.get(n).map_or(0, |x| x.hash);
        self.set_frame(f);
        self.graph.rehash(&self.sources);
        h
    }

    /// VectorGenerator, layer "forward": motion to the next and previous frames (float tiles).
    pub(crate) fn vectorgen_eval(&mut self, vp: &VectorGenParams, inp: usize, level: u32, tiles: &[(usize, TileCoord)], key_of: &dyn Fn(TileCoord) -> TileKey, out: &mut [TileRef]) {
        let f = self.graph.frame;
        let next = self.flow_pair(inp, f, f + 1, vp.detail);
        let prev = self.flow_pair(inp, f - 1, f, vp.detail);
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let s = (1u32 << level) as f32;
        let t = TILE as usize;
        // tiles filled in parallel, then uploaded
        let fill = |tc: &TileCoord| -> (Vec<u32>, Vec<u32>) {
            let mut rg = vec![0u32; t * t * 2];
            let mut ba = vec![0u32; t * t * 2];
            for y in 0..t {
                for x in 0..t {
                    let (px, py) = (tc.tx as usize * t + x, tc.ty as usize * t + y);
                    if px >= lw as usize || py >= lh as usize {
                        continue;
                    }
                    // full-resolution position, then flow pixels
                    let (fx, fy) = ((px as f32 + 0.5) * s, (py as f32 + 0.5) * s);
                    let mut v = [0.0f32; 4];
                    if let Some(p) = &next {
                        let m = p.sample(&p.fwd, fx / p.scale - 0.5, fy / p.scale - 0.5);
                        v[0] = m[0] * p.scale;
                        v[1] = -m[1] * p.scale;
                    }
                    if let Some(p) = &prev {
                        let m = p.sample(&p.bwd, fx / p.scale - 0.5, fy / p.scale - 0.5);
                        v[2] = m[0] * p.scale;
                        v[3] = -m[1] * p.scale;
                    }
                    let k = (y * t + x) * 2;
                    rg[k] = v[0].to_bits();
                    rg[k + 1] = v[1].to_bits();
                    ba[k] = v[2].to_bits();
                    ba[k + 1] = v[3].to_bits();
                }
            }
            (rg, ba)
        };
        use rayon::prelude::*;
        let filled: Vec<(Vec<u32>, Vec<u32>)> = tiles.par_iter().map(|(_, tc)| fill(tc)).collect();
        for ((i, tc), (rg, ba)) in tiles.iter().zip(filled) {
            let Some(r) = self.alloc_ref(key_of(*tc), true) else { continue };
            self.write_slot(r[0], &rg);
            self.write_slot(r[1], &ba);
            out[*i] = r;
        }
    }

    /// Retime (rgba): the input at time s, along the motion between its two frames.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn retime_eval(&mut self, rp: &RetimeParams, inp: usize, level: u32, tiles: &[(usize, TileCoord)], key_of: &dyn Fn(TileCoord) -> TileKey, out: &mut [TileRef]) {
        let f = self.graph.frame;
        // a time past the 32-bit frames shows the last (first) one: the frame after `a` must not
        // wrap round to the other end
        let st = rp.source_time(f).clamp(i32::MIN as f64, i32::MAX as f64);
        let a = st.floor() as i32;
        let tt = (st - a as f64) as f32;
        let coords: Vec<TileCoord> = tiles.iter().map(|t| t.1).collect();
        // on a frame, or frame repeat: the input's tiles
        if rp.method == "nearest" || tt < 1e-4 || tt > 1.0 - 1e-4 {
            let fr = if rp.method == "nearest" { st.round() as i32 } else if tt < 0.5 { a } else { a + 1 };
            let (refs, _) = self.eval_at(inp, RGBA, level, &coords, fr);
            for ((i, _), r) in tiles.iter().zip(refs) {
                out[*i] = r;
            }
            return;
        }
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let motion = rp.method == "motion";
        let pair = if motion { self.flow_pair(inp, a, a + 1, rp.detail) } else { None };
        // margin: the largest motion over the tiles (pixels at this level)
        let s = (1u32 << level) as f32;
        let margin = pair.as_ref().map_or(0.0, |p| {
            let m = p.fwd.iter().chain(p.bwd.iter()).map(|v| v[0].abs().max(v[1].abs())).fold(0.0f32, f32::max);
            m * p.scale / s
        });
        let mg = (margin / TILE as f32).ceil() as i64 + 1;
        let x0 = coords.iter().map(|t| t.tx as i64).min().unwrap_or(0);
        let y0 = coords.iter().map(|t| t.ty as i64).min().unwrap_or(0);
        let x1 = coords.iter().map(|t| t.tx as i64).max().unwrap_or(0);
        let y1 = coords.iter().map(|t| t.ty as i64).max().unwrap_or(0);
        let (ox, oy) = ((x0 - mg).max(0) as u32, (y0 - mg).max(0) as u32);
        let (ex, ey) = (((x1 + mg).min(gx as i64 - 1) + 1) as u32, ((y1 + mg).min(gy as i64 - 1) + 1) as u32);
        let need: Vec<TileCoord> = (oy..ey).flat_map(|ty| (ox..ex).map(move |tx| TileCoord { tx, ty })).collect();
        let (t0, _) = self.eval_at(inp, RGBA, level, &need, a);
        let (t1, _) = self.eval_at(inp, RGBA, level, &need, a + 1);
        let table = |ts: &[TileRef]| -> Vec<u32> {
            let mut v = vec![ox, oy, ex - ox, ey - oy];
            v.extend(ts.iter().map(|r| r[0]));
            v
        };
        let mut blk = vec![0u32; 16];
        blk[0] = motion as u32;
        blk[1] = tt.to_bits();
        blk[2] = crate::warp::filter_id(&rp.filter);
        blk[3] = lw;
        blk[4] = lh;
        blk[5] = s.to_bits();
        let tab0 = table(&t0);
        let tab1 = table(&t1);
        blk[6] = 16;
        blk[7] = 16 + tab0.len() as u32;
        if let Some(p) = &pair {
            let Some(off) = self.geo_upload(std::slice::from_ref(&p.words)) else { return };
            blk[8] = off[0];
        }
        blk.extend(tab0);
        blk.extend(tab1);
        let Some(boff) = self.push_aux(&blk) else { return };
        let mut jobs = Vec::with_capacity(tiles.len());
        for (i, tc) in tiles {
            let Some(r) = self.alloc_ref(key_of(*tc), false) else { continue };
            let mut j = Job::new(r[0], level, *tc, lw, lh, [0.0; 16]);
            j.pad2 = boff;
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::Retime, &jobs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The input time is counted in 64 bits: a start frame typed at the 32-bit limits (the knob
    /// is not held to its bar) wrapped `frame - start` round to the other end, and panicked in a
    /// debug build.
    #[test]
    fn the_input_time_far_from_the_start() {
        let p = |start: i32, speed: f32| RetimeParams { start, speed, ..Default::default() };
        assert_eq!(p(1, 0.5).source_time(11), 6.0);
        assert_eq!(p(i32::MIN, 1.0).source_time(0), 0.0);
        assert_eq!(p(i32::MAX, 1.0).source_time(-1), -1.0);
        assert_eq!(p(i32::MIN, 0.5).source_time(i32::MAX), i32::MIN as f64 + u32::MAX as f64 * 0.5);
    }

    /// The frames a Retime shows its input's frames on: the timeline and a Write's default range
    /// took the input's own (a plate at half speed rendered half its frames, at double speed its
    /// last frame held over the second half).
    #[test]
    fn the_output_range_follows_the_speed() {
        let p = |start: i32, speed: f32| RetimeParams { start, speed, ..Default::default() };
        assert_eq!(p(1001, 0.5).output_range((1001, 1010)), Some((1001, 1019)));
        assert_eq!(p(1001, 2.0).output_range((1001, 1010)), Some((1001, 1005)));
        assert_eq!(p(1001, 0.4).output_range((1001, 1010)), Some((1001, 1023)));
        assert_eq!(p(1001, 0.3).output_range((1001, 1010)), Some((1001, 1031)));
        assert_eq!(p(1001, 1.0).output_range((1001, 1010)), Some((1001, 1010)));
        // backwards about frame 1005
        assert_eq!(p(1005, -1.0).output_range((1001, 1010)), Some((1000, 1009)));
        // a start before the plate: the plate comes later, at half speed
        assert_eq!(p(1, 0.5).output_range((1001, 1010)), Some((2001, 2019)));
        // one frame at a speed that steps over it: the nearest output frame
        assert_eq!(p(1, 3.0).output_range((1001, 1001)), Some((334, 334)));
        // the source time following no frame: the input's range stands
        assert_eq!(p(1001, 0.0).output_range((1001, 1010)), None);
        assert_eq!(p(1001, f32::NAN).output_range((1001, 1010)), None);
        assert_eq!(RetimeParams { timing: "frame".into(), ..p(1001, 0.5) }.output_range((1001, 1010)), None);
        // held at the 32-bit limits
        assert_eq!(p(0, 0.001).output_range((i32::MAX - 1, i32::MAX)), Some((i32::MAX, i32::MAX)));
    }
}
