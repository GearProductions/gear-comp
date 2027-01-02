//! Node thumbnails: output image, and
//! mask thumbnail for nodes that have one (Grade, Merge) or that
//! produce one (Cryptomatte). Computed by the engine at the top level
//! of the pyramid (a single tile ≤ 256 px), read back, passed through the
//! exact OCIO display transform, then loaded as egui textures.
//! Recomputed only when the node's hash changes. The window computes them, so it never waits for
//! them: a file they need is decoded in the background (a very big one, not at all: its
//! thumbnails come once its branch is viewed), and when they take long they wait for a pause in
//! the work.

use adam_core::{level_count, level_size, TileCoord};
use adam_engine::undecoded::Undecoded;
use adam_engine::{Engine, NodeKind, NONE, RGBA};
use eframe::egui;
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ThumbKind {
    Image,
    Mask,
}

pub struct Thumb {
    hash: u64,
    pub tex: egui::TextureHandle,
    pub aspect: f32,
}

/// The most decoded for thumbnails alone in one file (bytes): the passes of a 2K or 4K render,
/// not those of an 8K one, which nobody looks at yet.
const DECODE_MAX: u64 = 2 << 30;
/// Thumbnails that take longer than this each (ms) wait until nothing is touched.
const SLOW_MS: f32 = 8.0;
/// How long what is not decoded is taken as still not, the graph unchanged.
const LOOK_AGAIN: std::time::Duration = std::time::Duration::from_millis(1500);

#[derive(Default)]
pub struct Thumbs {
    map: HashMap<(usize, ThumbKind), Thumb>,
    pub enabled: bool,
    /// A thumbnail waits for its sequence frame to be decoded (lib.rs then asks for it).
    pub waiting: bool,
    /// Some come later on their own: a file being decoded, a pause in the work.
    pub later: bool,
    /// More to compute at the next image of the window.
    pub more: bool,
    /// What the nodes would decode on the spot: for which graph, looked at when.
    undecoded: Option<(u64, std::time::Instant, Undecoded)>,
    /// Files being decoded for them.
    decoding: Option<std::thread::JoinHandle<()>>,
    /// What one takes (ms), lately.
    cost: f32,
}

/// Whether layers of these sizes (width, height, bytes a pixel) are decoded for thumbnails, with
/// `room` bytes of RAM to spare.
fn worth_decoding(layers: impl Iterator<Item = (u32, u32, u64)>, room: Option<u64>) -> bool {
    let need: u64 = layers.map(|(w, h, b)| w as u64 * h as u64 * b * 4 / 3).sum();
    need <= DECODE_MAX && room.is_none_or(|r| need <= r / 4)
}

/// Node whose alpha is used as the mask for the "mask" thumbnail of `id`.
fn mask_source(engine: &Engine, id: usize) -> Option<(usize, bool)> {
    let n = engine.graph.get(id)?;
    match &n.kind {
        NodeKind::Grade => n.inputs.get(1).copied().flatten().map(|m| (m, n.params[8] > 0.5)),
        NodeKind::GradeClassic(np) => n.inputs.get(1).copied().flatten().map(|m| (m, np.mask_invert)),
        NodeKind::Invert(ip) => n.inputs.get(1).copied().flatten().map(|m| (m, ip.mask_invert)),
        NodeKind::Saturation(sp) => n.inputs.get(1).copied().flatten().map(|m| (m, sp.mask_invert)),
        NodeKind::Clamp(cp) => n.inputs.get(1).copied().flatten().map(|m| (m, cp.mask_invert)),
        NodeKind::Ocio(op) => n.inputs.get(1).copied().flatten().map(|m| (m, op.mask_invert)),
        NodeKind::VectorBlur(vp) => n.inputs.get(2).copied().flatten().map(|m| (m, vp.mask_invert)),
        NodeKind::Expression(ep) => n.inputs.get(1).copied().flatten().map(|m| (m, ep.mask_invert)),
        NodeKind::Kernel(kp) => n.inputs.get(kp.inputs as usize).copied().flatten().map(|m| (m, kp.mask_invert)),
        NodeKind::LensDistortion(lp) => n.inputs.get(1).copied().flatten().map(|m| (m, lp.mask_invert)),
        NodeKind::STMap(sp) => n.inputs.get(2).copied().flatten().map(|m| (m, sp.mask_invert)),
        NodeKind::HueShift(hp) => n.inputs.get(1).copied().flatten().map(|m| (m, hp.mask_invert)),
        NodeKind::Noise(np) => n.inputs.get(1).copied().flatten().map(|m| (m, np.mask_invert)),
        NodeKind::Grid(gp) => n.inputs.get(1).copied().flatten().map(|m| (m, gp.mask_invert)),
        NodeKind::GridWarp(gp) => n.inputs.get(3).copied().flatten().map(|m| (m, gp.mask_invert)),
        NodeKind::ColorGrade(gp) => n.inputs.get(1).copied().flatten().map(|m| (m, gp.mask_invert)),
        NodeKind::Glow(gp) => n.inputs.get(1).copied().flatten().map(|m| (m, gp.mask_invert)),
        NodeKind::Flare(fp) => n.inputs.get(1).copied().flatten().map(|m| (m, fp.mask_invert)),
        NodeKind::Merge => n.inputs.get(2).copied().flatten().map(|m| (m, n.params[2] > 0.5)),
        NodeKind::AddMix(ap) => n.inputs.get(2).copied().flatten().map(|m| (m, ap.mask_invert)),
        NodeKind::ZMerge(zp) => n.inputs.get(2).copied().flatten().map(|m| (m, zp.mask_invert)),
        NodeKind::Cryptomatte { .. } | NodeKind::Roto { .. } | NodeKind::Ramp(_) | NodeKind::DataMask(_) => Some((id, false)),
        NodeKind::Keyer(kp) => n.inputs.get(1).copied().flatten().map(|m| (m, kp.mask_invert)),
        NodeKind::Sharpen(sp) => n.inputs.get(1).copied().flatten().map(|m| (m, sp.mask_invert)),
        NodeKind::Dissolve(dp) => n.inputs.get(2).copied().flatten().map(|m| (m, dp.mask_invert)),
        NodeKind::Median(mp) => n.inputs.get(1).copied().flatten().map(|m| (m, mp.mask_invert)),
        NodeKind::MaskEdge(_) => n.inputs.get(1).copied().flatten().map(|m| (m, false)),
        NodeKind::TemporalSmooth(tp) => n.inputs.get(1).copied().flatten().map(|m| (m, tp.mask_invert)),
        NodeKind::Text(tp) => n.inputs.get(1).copied().flatten().map(|m| (m, tp.mask_invert)),
        _ => None,
    }
}

impl Thumbs {
    pub fn new(enabled: bool) -> Self {
        Self { enabled, ..Default::default() }
    }

    pub fn get(&self, id: usize, kind: ThumbKind) -> Option<&Thumb> {
        self.map.get(&(id, kind))
    }

    /// The files of `waiting` (nodes whose thumbnail would decode on the spot) decoded in the
    /// background, the first that are not too big.
    fn decode(&mut self, engine: &Engine, waiting: &[usize]) {
        let Some((_, _, missing)) = self.undecoded.as_ref().filter(|_| self.decoding.is_none()) else { return };
        let room = engine.ram_headroom.and_then(|f| f());
        let size = |(s, l): (usize, usize)| {
            let src = &engine.sources[s];
            (src.width, src.height, if src.layers[l].float { 16 } else { 8 })
        };
        // (the whole of what the graph reads of the file, in one pass)
        let mut seen: Vec<usize> = Vec::new();
        let Some(layers) = waiting.iter().find_map(|&n| {
            let first = missing.of(n).next()?.0;
            if seen.contains(&first) {
                return None;
            }
            seen.push(first);
            Some(missing.around(n)).filter(|l| worth_decoding(l.iter().copied().map(size), room))
        }) else { return };
        let mut todo: Vec<(std::sync::Arc<adam_engine::Source>, Vec<usize>)> = Vec::new();
        let mut last = None;
        for (s, l) in layers {
            if last != Some(s) {
                todo.push((engine.sources[s].clone(), Vec::new()));
                last = Some(s);
            }
            todo.last_mut().unwrap().1.push(l);
        }
        self.decoding = Some(std::thread::spawn(move || {
            crate::low_priority();
            for (src, layers) in todo {
                src.load_layers(&layers);
                // one that cannot be read (damaged, its share offline): black from now on, with a
                // warning in its Read, as in a view. Left missing, it was read again for ever
                for l in layers.into_iter().filter(|&l| !src.is_retired() && !src.is_loaded(l)) {
                    src.layer(l);
                }
            }
        }));
        self.later = true;
    }

    /// Updates at most `budget` stale thumbnails. To call before
    /// the viewer evaluation in the frame. `at_work`: the user is doing something (a button, a
    /// key, the wheel, a moment ago).
    pub fn update(
        &mut self,
        ctx: &egui::Context,
        engine: &mut Engine,
        ocio: Option<&adam_ocio::OcioDisplay>,
        display_view: Option<(&str, &str)>,
        budget: usize,
        at_work: bool,
    ) {
        if !self.enabled {
            return;
        }
        if self.decoding.as_ref().is_some_and(|h| h.is_finished()) {
            let _ = self.decoding.take().map(|h| h.join());
            self.undecoded = None;
        }
        self.later = self.decoding.is_some();
        self.more = false;
        if at_work && self.cost > SLOW_MS {
            self.later = true;
            return;
        }
        engine.graph.rehash(&engine.sources);
        let ids: Vec<usize> = engine.graph.ids().collect();
        // a thumbnail that depends on a sequence waits for the current frame to be ready (otherwise it
        // would trigger decoding in the UI thread); at most ~25 ms of thumbnails per frame
        let seq_dep = engine.seq_dependent();
        let frame_ready = seq_dep.is_empty() || engine.frame_is_ready(engine.graph.frame);
        let t0 = std::time::Instant::now();
        self.map.retain(|(id, _), _| engine.graph.get(*id).is_some());
        // the graph as it is now (every node's hash)
        let state = ids.iter().fold(0u64, |a, &i| (a.rotate_left(5) ^ engine.graph.get(i).map_or(0, |n| n.hash)).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut waiting: Vec<usize> = Vec::new();
        let mut done = 0;
        self.waiting = false;
        for id in ids {
            if done >= budget || (done > 0 && t0.elapsed().as_millis() > 25) {
                self.more = true;
                break;
            }
            let Some(node) = engine.graph.get(id) else {
                continue;
            };
            // a Dot: only if its thumbnail is on (T); the others: unless disabled
            if if node.kind == NodeKind::Dot { !node.stamp } else { !node.thumb } {
                continue;
            }
            // image thumbnail
            // "paint only" (Alt + click): the thumbnail changes with the mode
            let h_img = node.hash ^ if engine.paint_only == Some(id) { 0x7061_696e_745f_6f6e } else { 0 };
            // its sequence frame not decoded yet: no old picture meanwhile (another file, or a
            // node deleted whose number came back), and the frame is asked for
            if !frame_ready && seq_dep.contains(&id) {
                if self.map.get(&(id, ThumbKind::Image)).is_none_or(|t| t.hash != h_img) {
                    self.map.remove(&(id, ThumbKind::Image));
                    self.waiting = true;
                }
                if let Some((m, invert)) = mask_source(engine, id) {
                    let h_mask = engine.graph.get(m).map(|n| n.hash).unwrap_or(0) ^ (invert as u64);
                    if self.map.get(&(id, ThumbKind::Mask)).is_none_or(|t| t.hash != h_mask) {
                        self.map.remove(&(id, ThumbKind::Mask));
                        self.waiting = true;
                    }
                }
                continue;
            }
            let stale = |k: ThumbKind, h: u64| self.map.get(&(id, k)).is_none_or(|t| t.hash != h);
            let h_mask = mask_source(engine, id).map(|(m, invert)| engine.graph.get(m).map(|n| n.hash).unwrap_or(0) ^ (invert as u64));
            if stale(ThumbKind::Image, h_img) || h_mask.is_some_and(|h| stale(ThumbKind::Mask, h)) {
                if self.undecoded.as_ref().is_none_or(|(of, at, _)| *of != state || at.elapsed() > LOOK_AGAIN) {
                    self.undecoded = Some((state, std::time::Instant::now(), engine.undecoded()));
                }
                if self.undecoded.as_ref().is_some_and(|(_, _, u)| u.needs(id)) {
                    // no old picture meanwhile (what the node was before)
                    self.map.remove(&(id, ThumbKind::Image));
                    self.map.remove(&(id, ThumbKind::Mask));
                    waiting.push(id);
                    continue;
                }
            }
            if self.map.get(&(id, ThumbKind::Image)).map(|t| t.hash != h_img).unwrap_or(true) {
                let t0 = std::time::Instant::now();
                let r = render(ctx, engine, id, false, false, h_img, ocio, display_view);
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.cost += (ms - self.cost) * 0.2;
                crate::trace(&format!("thumbnail {}: {ms:.0} ms", engine.graph.get(id).map(|n| n.name.as_str()).unwrap_or("?")));
                match r {
                    Some(t) => {
                        self.map.insert((id, ThumbKind::Image), t);
                    }
                    // nothing computed: never the picture of what the node was before
                    None => {
                        self.map.remove(&(id, ThumbKind::Image));
                    }
                }
                done += 1;
            }
            // mask thumbnail
            match mask_source(engine, id) {
                Some((m, invert)) => {
                    let h_mask = engine.graph.get(m).map(|n| n.hash).unwrap_or(0) ^ (invert as u64);
                    if self.map.get(&(id, ThumbKind::Mask)).map(|t| t.hash != h_mask).unwrap_or(true) {
                        if let Some(t) = render(ctx, engine, m, true, invert, h_mask, ocio, display_view) {
                            self.map.insert((id, ThumbKind::Mask), t);
                        }
                        done += 1;
                    }
                }
                None => {
                    self.map.remove(&(id, ThumbKind::Mask));
                }
            }
        }
        if !waiting.is_empty() {
            self.decode(engine, &waiting);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render(
    ctx: &egui::Context,
    engine: &mut Engine,
    node: usize,
    alpha: bool,
    invert: bool,
    hash: u64,
    ocio: Option<&adam_ocio::OcioDisplay>,
    display_view: Option<(&str, &str)>,
) -> Option<Thumb> {
    let (w, h) = engine.graph.size(node, &engine.sources);
    if w <= 1 || h <= 1 {
        return None;
    }
    let level = level_count(w, h) - 1;
    let (lw, lh) = level_size(w, h, level);
    engine.begin_frame();
    let r = engine.eval(node, RGBA, level, &[TileCoord { tx: 0, ty: 0 }]);
    engine.end_frame();
    if r[0][0] == NONE {
        return None;
    }
    let words = engine.read_tiles_half(&r).pop()?;
    let t = adam_core::TILE as usize;
    let (lw, lh) = (lw as usize, lh as usize);
    let mut rgba = vec![0.0f32; lw * lh * 4];
    for y in 0..lh {
        for x in 0..lw {
            let i = (y * t + x) * 2;
            let o = (y * lw + x) * 4;
            let rg = words[i];
            let ba = words[i + 1];
            rgba[o] = half::f16::from_bits(rg as u16).to_f32();
            rgba[o + 1] = half::f16::from_bits((rg >> 16) as u16).to_f32();
            rgba[o + 2] = half::f16::from_bits(ba as u16).to_f32();
            rgba[o + 3] = half::f16::from_bits((ba >> 16) as u16).to_f32();
        }
    }
    let mut bytes = vec![255u8; lw * lh * 4];
    if alpha {
        for (px, b) in rgba.chunks_exact(4).zip(bytes.chunks_exact_mut(4)) {
            let mut a = px[3].clamp(0.0, 1.0);
            if invert {
                a = 1.0 - a;
            }
            let v = (a * 255.0 + 0.5) as u8;
            b[0] = v;
            b[1] = v;
            b[2] = v;
        }
    } else {
        let mut ok = false;
        if let (Some(o), Some((d, v))) = (ocio, display_view) {
            ok = o.apply(d, v, &mut rgba).is_ok();
        }
        for (px, b) in rgba.chunks_exact(4).zip(bytes.chunks_exact_mut(4)) {
            for c in 0..3 {
                let mut v = px[c].clamp(0.0, 1.0);
                if !ok {
                    v = if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
                }
                b[c] = (v * 255.0 + 0.5) as u8;
            }
        }
    }
    let img = egui::ColorImage::from_rgba_unmultiplied([lw, lh], &bytes);
    let tex = ctx.load_texture(format!("thumb-{node}-{alpha}"), img, egui::TextureOptions::LINEAR);
    Some(Thumb { hash, tex, aspect: lw as f32 / lh as f32 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_too_big_is_not_decoded_for_thumbnails() {
        let passes = |w, h, n| std::iter::repeat_n((w, h, 8u64), n);
        // the passes of a 2K render, of a 4K one; those of an 8K one: no
        assert!(worth_decoding(passes(2048, 1152, 30), None));
        assert!(worth_decoding(passes(4096, 2160, 20), Some(64 << 30)));
        assert!(!worth_decoding(passes(7680, 3292, 36), Some(100 << 30)));
        // a machine short of RAM
        assert!(!worth_decoding(passes(4096, 2160, 20), Some(4 << 30)));
    }

    /// A file whose pixels cannot be read (its header can) is read once in the background, not
    /// again at every image of the window: its node has a thumbnail after that, like any other.
    #[test]
    fn a_file_that_cannot_be_read_is_not_read_again() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        let ctx = egui::Context::default();
        let dir = std::env::temp_dir().join(format!("adam_thumbs_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // every node looked at (one image of the window leaves the rest to the next once a
        // thumbnail has taken its time, as on a busy machine)
        let update = |t: &mut Thumbs, e: &mut Engine| loop {
            t.update(&ctx, e, None, None, 3, false);
            if !t.more {
                break;
            }
        };
        for damaged in [false, true] {
            let file = dir.join(format!("{damaged}.exr"));
            let px: Vec<f32> = (0..64 * 64 * 4).map(|i| (i % 97) as f32 / 97.0).collect();
            adam_exr::write_rgba(&file, 64, 64, &px, true).unwrap();
            let rd = e.graph.add("Read1", NodeKind::read(0, file.to_string_lossy().replace('\\', "/")), vec![], [0.0, 0.0]);
            e.resolve_reads();
            if damaged {
                let bytes = std::fs::read(&file).unwrap();
                std::fs::write(&file, &bytes[..bytes.len() / 3]).unwrap();
            }
            let mut t = Thumbs::new(true);
            update(&mut t, &mut e);
            assert!(t.get(rd, ThumbKind::Image).is_none(), "damaged {damaged}: read by the window");
            while !t.decoding.as_ref().expect("not read in the background").is_finished() {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            update(&mut t, &mut e);
            assert!(t.decoding.is_none(), "damaged {damaged}: read again");
            assert!(t.get(rd, ThumbKind::Image).is_some(), "damaged {damaged}: no thumbnail");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
