//! The 2D viewer's display tools, keys over the viewer (`handle_viewer2d_keys`; default keys,
//! all rebindable in the Settings, `shortcuts.rs`):
//! - Alt+M: the matte overlay, a channel of the image (alpha by default) shown as a tint of its
//!   own colour over the picture (M stays the Mask's rectangle selection);
//! - Alt+↑ / Alt+↓: the viewer bar above the image / the info bar under it hidden or shown
//!   ([ and ] stay the brush size);
//! - Q: every overlay and handle hidden (node handles, guides, the sampled region), or shown
//!   again (while a Roto shape is being drawn, Q still closes it);
//! - Enter: A and B of the comparison change places; Shift+↑ / ↓: the previous or next B;
//! - Shift+S: the viewer settings window, its options in one place (S stays the RotoPaint clone);
//! - Alt+P: the input process, a node of the scene (a review LUT, a grade) the viewed image goes
//!   through before it is displayed; chosen in the settings, saved with the scene;
//! - Ctrl+Shift+P: anamorphic images shown with their pixel aspect (stretched) or squeezed;
//! - Ctrl+Shift+drag: a region whose average, minimum and maximum are shown beside it; Ctrl+right
//!   click clears it.
//!
//! Display only: nothing here changes what is rendered. The settings that last are in the
//! preferences (`ViewerOpts`); the rest lasts the session (`ViewerTools`).

use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};
use crate::App;
use adam_engine::NodeKind;
use eframe::egui;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// The matte overlay's channels, as the assistant names them.
pub const MATTE_CHANNELS: [&str; 4] = ["r", "g", "b", "a"];

/// Pixel aspects offered besides the file's own (0).
pub const PIXEL_ASPECTS: [f32; 6] = [0.0, 1.0, 1.333, 1.5, 1.8, 2.0];

/// The viewer settings kept between sessions (in the preferences).
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(default)]
pub struct ViewerOpts {
    /// Matte overlay: the channel shown (0 R, 1 G, 2 B, 3 A).
    pub matte_channel: u8,
    /// Matte overlay: its colour and how strongly it tints (0-1).
    pub matte_color: [f32; 3],
    pub matte_opacity: f32,
    /// Frames Shift+← / → skip.
    pub skip_frames: u32,
    /// Pixel aspect the image is shown with: 0, the file's own; else a pixel's width over its height.
    pub pixel_aspect: f32,
}

impl Default for ViewerOpts {
    fn default() -> Self {
        ViewerOpts { matte_channel: 3, matte_color: [1.0, 0.15, 0.15], matte_opacity: 0.5, skip_frames: 10, pixel_aspect: 0.0 }
    }
}

/// A region measured in the image (Ctrl+Shift+drag).
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    /// Full-resolution pixels, bounds included: x0, y0, x1, y1.
    pub rect: [u32; 4],
    pub stats: Option<Stats>,
    /// What it was measured on (node, frame, layer) and when.
    measured: Option<(usize, i32, String)>,
    measured_at: f64,
}

/// Average, minimum and maximum of each channel over a region, and the pixels read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    pub avg: [f32; 4],
    pub min: [f32; 4],
    pub max: [f32; 4],
    pub count: u64,
}

/// The viewer tools' state for the session.
#[derive(Default)]
pub struct ViewerTools {
    pub matte: bool,
    /// The viewer bar ([) and the info bar (]) hidden.
    pub hide_bar: bool,
    pub hide_info: bool,
    /// Overlays and handles hidden (Q).
    pub overlays_off: bool,
    pub settings_open: bool,
    /// The input process on (Alt+P).
    pub ip_on: bool,
    /// The input process's node with its main input pointed at the viewed node for this frame's
    /// computation: (node, input, what it was connected to).
    ip_wired: Option<(usize, usize, Option<usize>)>,
    /// Pixels shown square whatever the pixel aspect (Ctrl+Shift+P).
    pub ignore_par: bool,
    /// The pixel aspect the image is shown with this frame (1: square).
    pub par: f32,
    pub sample: Option<Sample>,
    /// Ctrl+Shift+drag under way: where it started, in image pixels.
    sample_drag: Option<[f32; 2]>,
    /// Pixel aspect read in each Read's file (by its path).
    par_cache: HashMap<String, f32>,
}

/// The shader's matte values: (channel + 1, colour and opacity); 0 when off.
pub fn matte_params(on: bool, o: &ViewerOpts) -> (u32, [f32; 4]) {
    if !on {
        return (0, [0.0; 4]);
    }
    let c = o.matte_color;
    (o.matte_channel.min(3) as u32 + 1, [c[0], c[1], c[2], o.matte_opacity.clamp(0.0, 1.0)])
}

/// The pixel aspect shown: square when ignored, else the settings' own or the file's.
pub fn shown_par(ignore: bool, setting: f32, file: f32) -> f32 {
    let p = if setting > 0.0 { setting } else { file };
    if ignore || !p.is_finite() || p <= 0.0 {
        1.0
    } else {
        p.clamp(0.1, 10.0)
    }
}

/// The full-resolution box between two image points, inside a `w` × `h` image (None outside).
pub fn region_box(a: [f32; 2], b: [f32; 2], w: u32, h: u32) -> Option<[u32; 4]> {
    if w == 0 || h == 0 {
        return None;
    }
    let (x0, x1) = (a[0].min(b[0]).floor().max(0.0), a[0].max(b[0]).floor().min(w as f32 - 1.0));
    let (y0, y1) = (a[1].min(b[1]).floor().max(0.0), a[1].max(b[1]).floor().min(h as f32 - 1.0));
    (x0 <= x1 && y0 <= y1).then_some([x0 as u32, y0 as u32, x1 as u32, y1 as u32])
}

/// Running average, minimum and maximum of pixels.
#[derive(Default)]
pub struct Acc {
    sum: [f64; 4],
    min: [f32; 4],
    max: [f32; 4],
    n: u64,
}

impl Acc {
    pub fn add(&mut self, v: [f32; 4]) {
        if self.n == 0 {
            self.min = v;
            self.max = v;
        }
        for k in 0..4 {
            self.sum[k] += v[k] as f64;
            self.min[k] = self.min[k].min(v[k]);
            self.max[k] = self.max[k].max(v[k]);
        }
        self.n += 1;
    }

    pub fn stats(&self) -> Option<Stats> {
        (self.n > 0).then(|| Stats { avg: self.sum.map(|s| (s / self.n as f64) as f32), min: self.min, max: self.max, count: self.n })
    }
}

/// The level a region is read at: the viewer's, or smaller while it holds more than about a
/// million pixels (an average over a whole 8K frame stays quick).
pub fn sample_level(r: [u32; 4], viewer_level: u32) -> u32 {
    let (w, h) = ((r[2] - r[0] + 1) as u64, (r[3] - r[1] + 1) as u64);
    let mut l = viewer_level.min(8);
    while l < 8 && (w >> l) * (h >> l) > 1 << 20 {
        l += 1;
    }
    l
}

/// Average, minimum and maximum of `layer` of node `n` over the box `r` (full-resolution pixels),
/// read at `level` from the computed tiles (half or float).
pub fn measure(e: &mut adam_engine::Engine, n: usize, layer: &str, r: [u32; 4], level: u32) -> Option<Stats> {
    use adam_core::{TileCoord, TILE};
    let (w, h) = e.graph.size(n, &e.sources);
    if r[0] >= w || r[1] >= h {
        return None;
    }
    let (lw, lh) = adam_core::level_size(w, h, level);
    let (x0, y0) = (r[0] >> level, r[1] >> level);
    let (x1, y1) = ((r[2].min(w - 1) >> level).min(lw - 1), (r[3].min(h - 1) >> level).min(lh - 1));
    let tiles: Vec<TileCoord> = (y0 / TILE..=y1 / TILE).flat_map(|ty| (x0 / TILE..=x1 / TILE).map(move |tx| TileCoord { tx, ty })).collect();
    let float = e.layer_is_float(n, layer);
    e.begin_frame();
    let refs = e.eval(n, layer, level, &tiles);
    let words = e.read_tiles_half(&refs);
    let hf = |v: u32| half::f16::from_bits(v as u16).to_f32();
    let slot = adam_engine::SLOT_U32 as usize;
    let mut acc = Acc::default();
    for (tc, wd) in tiles.iter().zip(&words) {
        if wd.is_empty() {
            continue;
        }
        for y in (tc.ty * TILE).max(y0)..=((tc.ty + 1) * TILE - 1).min(y1) {
            for x in (tc.tx * TILE).max(x0)..=((tc.tx + 1) * TILE - 1).min(x1) {
                let o = (((y % TILE) * TILE + (x % TILE)) * 2) as usize;
                let v = if float && wd.len() >= 2 * slot {
                    [f32::from_bits(wd[o]), f32::from_bits(wd[o + 1]), f32::from_bits(wd[slot + o]), f32::from_bits(wd[slot + o + 1])]
                } else {
                    [hf(wd[o]), hf(wd[o] >> 16), hf(wd[o + 1]), hf(wd[o + 1] >> 16)]
                };
                acc.add(v);
            }
        }
    }
    acc.stats()
}

impl App {
    /// The info bar under the image is shown (the preference, and not hidden with Alt+↓).
    pub(crate) fn info_shown(&self) -> bool {
        self.prefs.viewer_info && !self.v2d.hide_info
    }

    /// The selected node picks points of the image with Ctrl (+Shift) clicks: the region picker
    /// leaves Ctrl+Shift+drag to it.
    fn node_takes_ctrl_drag(&self) -> bool {
        matches!(
            self.graph_ui.selected.and_then(|s| self.engine.graph.get(s)).map(|n| &n.kind),
            Some(NodeKind::RampP(_)) | Some(NodeKind::DataMask(_)) | Some(NodeKind::Relight(_)) | Some(NodeKind::Grid(_)) | Some(NodeKind::Bokeh(_)) | Some(NodeKind::Cryptomatte { .. }) | Some(NodeKind::Decal(_)) | Some(NodeKind::Texture(_))
        )
    }

    fn say(&mut self, ctx: &egui::Context, m: String) {
        self.message = m;
        self.msg_at = ctx.input(|i| i.time);
    }

    /// The viewer tools' keys, mouse over the viewer (`hovered`), not while typing.
    pub(crate) fn handle_viewer2d_keys(&mut self, ctx: &egui::Context, hovered: bool) {
        if !hovered || crate::graph_ui::text_field_focused(ctx) {
            return;
        }
        let k = ctx.input(|i| {
            let p = |a| keys::pressed(i, a);
            [
                p(Act::MatteOverlay),
                p(Act::ViewerBar),
                p(Act::InfoBar),
                p(Act::Overlays),
                p(Act::SwapCompare),
                p(Act::ViewerSettings),
                p(Act::InputProcess),
                p(Act::PixelAspect),
                p(Act::PrevB),
                p(Act::NextB),
            ]
        });
        let [matte, bar, info, overlays, swap, settings, ip, par_key, b_up, b_down] = k;
        if matte && self.view3d.is_none() {
            self.toggle_matte(ctx);
        }
        if bar {
            self.v2d.hide_bar = !self.v2d.hide_bar;
        }
        if info {
            self.v2d.hide_info = !self.v2d.hide_info;
        }
        // Q and Enter: a Roto shape being drawn still takes them (they close the shape)
        if overlays && !self.roto.creating {
            self.toggle_overlays(ctx);
        }
        if swap && !self.roto.creating {
            self.swap_compare(ctx);
        }
        if settings && self.view3d.is_none() {
            self.v2d.settings_open = !self.v2d.settings_open;
        }
        if ip {
            self.toggle_input_process(ctx);
        }
        if par_key {
            self.toggle_pixel_aspect(ctx);
        }
        if b_up || b_down {
            let g = &self.engine.graph;
            if let Some(m) = self.compare.step_b(g, if b_up { -1 } else { 1 }) {
                self.say(ctx, m);
            }
        }
    }

    pub(crate) fn toggle_matte(&mut self, ctx: &egui::Context) {
        self.v2d.matte = !self.v2d.matte;
        let ch = MATTE_CHANNELS[self.prefs.viewer2d.matte_channel.min(3) as usize].to_uppercase();
        let m = if self.v2d.matte { fill(t("Matte overlay: channel {}"), &[&ch]) } else { t("Matte overlay off").to_string() };
        self.say(ctx, m);
    }

    pub(crate) fn toggle_overlays(&mut self, ctx: &egui::Context) {
        self.v2d.overlays_off = !self.v2d.overlays_off;
        let m = if self.v2d.overlays_off { fill(t("Overlays and handles hidden ({}: show them)"), &[&keys::menu_label(Act::Overlays)]) } else { t("Overlays and handles shown").to_string() };
        self.say(ctx, m);
    }

    pub(crate) fn swap_compare(&mut self, ctx: &egui::Context) {
        if let Some(m) = self.compare.swap(&mut self.engine.graph) {
            self.graph_ui.viewed = self.engine.graph.viewed();
            self.say(ctx, m);
        }
    }

    pub(crate) fn toggle_input_process(&mut self, ctx: &egui::Context) {
        let Some(name) = self.engine.graph.input_process.clone() else {
            self.v2d.settings_open = true;
            self.say(ctx, t("Input process: choose its node in the viewer settings (Shift+S)").to_string());
            return;
        };
        self.v2d.ip_on = !self.v2d.ip_on;
        let m = if self.v2d.ip_on { fill(t("Input process on: {}"), &[&name]) } else { t("Input process off").to_string() };
        self.say(ctx, m);
    }

    pub(crate) fn toggle_pixel_aspect(&mut self, ctx: &egui::Context) {
        self.v2d.ignore_par = !self.v2d.ignore_par;
        let m = if self.v2d.ignore_par { t("Pixel aspect ignored: square pixels") } else { t("Pixel aspect applied") };
        self.say(ctx, m.to_string());
    }

    /// The input process's node (by its name), if it still exists.
    pub(crate) fn input_process_node(&self) -> Option<usize> {
        let name = self.engine.graph.input_process.as_deref()?;
        let g = &self.engine.graph;
        g.ids().find(|&i| g.get(i).is_some_and(|n| n.name == name))
    }

    /// Before the viewer computes node `viewed` (after the engine's `begin_frame`): with the input
    /// process on, its node's main input is pointed at `viewed` for this computation (`ip_end`
    /// puts it back) and that node is the one computed. Returns the node to compute.
    pub(crate) fn ip_begin(&mut self, viewed: usize) -> usize {
        self.ip_end();
        if !self.v2d.ip_on {
            return viewed;
        }
        let Some(ip) = self.input_process_node() else { return viewed };
        let g = &mut self.engine.graph;
        // (a node upstream of the image would make a loop)
        if ip == viewed || g.depends_on(viewed, ip) {
            return viewed;
        }
        let Some(n) = g.get_mut(ip) else { return viewed };
        let k = n.kind.passthrough_input();
        if k >= n.inputs.len() {
            return viewed;
        }
        let old = n.inputs[k].replace(viewed);
        self.v2d.ip_wired = Some((ip, k, old));
        self.engine.graph.rehash(&self.engine.sources);
        ip
    }

    /// After the viewer's computation: the input process's node gets its own input back.
    pub(crate) fn ip_end(&mut self) {
        if let Some((ip, k, old)) = self.v2d.ip_wired.take() {
            if let Some(n) = self.engine.graph.get_mut(ip) {
                if k < n.inputs.len() {
                    n.inputs[k] = old;
                }
            }
            self.engine.graph.rehash(&self.engine.sources);
        }
    }

    /// The pixel aspect written in the viewed image's file (EXR `pixelAspectRatio`), read once
    /// per file; 1 for other files.
    fn file_pixel_aspect(&mut self) -> f32 {
        let g = &self.engine.graph;
        let Some(read) = self.graph_ui.viewed.and_then(|v| {
            let mut cur = v;
            for _ in 0..10_000 {
                let n = g.get(cur)?;
                if matches!(n.kind, NodeKind::Read { .. }) {
                    return Some(cur);
                }
                cur = g.passthrough(cur)?;
            }
            None
        }) else {
            return 1.0;
        };
        let Some(NodeKind::Read { path, source, .. }) = g.get(read).map(|n| &n.kind) else { return 1.0 };
        if let Some(p) = self.v2d.par_cache.get(path) {
            return *p;
        }
        let file = self.engine.sources.get(*source).map(|s| s.name.clone()).unwrap_or_default();
        let exr = std::path::Path::new(&file).extension().is_some_and(|x| x.eq_ignore_ascii_case("exr"));
        let p = if exr { adam_exr::info(std::path::Path::new(&file)).ok().and_then(|i| i.parts.first().map(|p| p.pixel_aspect)).filter(|p| p.is_finite() && *p > 0.0).unwrap_or(1.0) } else { 1.0 };
        self.v2d.par_cache.insert(path.clone(), p);
        p
    }

    /// The pixel aspect the viewer shows the image with this frame (kept in `v2d.par`).
    pub(crate) fn update_view_par(&mut self) -> f32 {
        let file = if self.prefs.viewer2d.pixel_aspect > 0.0 || self.v2d.ignore_par || self.view3d.is_some() { 1.0 } else { self.file_pixel_aspect() };
        let p = if self.view3d.is_some() { 1.0 } else { shown_par(self.v2d.ignore_par, self.prefs.viewer2d.pixel_aspect, file) };
        self.v2d.par = p;
        p
    }

    /// The matte overlay and the pixel aspect in the viewer shader's values.
    pub(crate) fn fill_viewer2d_params(&self, p: &mut crate::gpu::Params) {
        (p.matte, p.matte_color) = matte_params(self.v2d.matte, &self.prefs.viewer2d);
        p.par = self.v2d.par.max(0.01);
    }

    /// Ctrl+Shift+drag in the image: the region to measure; Ctrl+right click clears it. (Not with
    /// a colour picker armed, a brush, or a node that picks points with Ctrl.)
    pub(crate) fn sample_input(&mut self, ctx: &egui::Context, resp: &egui::Response, to_img: &dyn Fn(egui::Pos2) -> [f32; 2]) {
        let (ctrl, shift) = ctx.input(|i| (i.modifiers.command, i.modifiers.shift));
        if ctrl && resp.secondary_clicked() && self.v2d.sample.take().is_some() {
            self.say(ctx, t("Sampled region cleared").to_string());
        }
        let free = crate::pipette_get(ctx) == 0 && !self.brush.on && !self.node_takes_ctrl_drag() && self.view3d.is_none();
        if free && ctrl && shift && resp.drag_started_by(egui::PointerButton::Primary) {
            self.v2d.sample_drag = ctx.input(|i| i.pointer.press_origin()).map(to_img);
        }
        let Some(a) = self.v2d.sample_drag else { return };
        if !resp.dragged_by(egui::PointerButton::Primary) && !resp.drag_stopped() {
            self.v2d.sample_drag = None;
            return;
        }
        let Some(b) = ctx.input(|i| i.pointer.latest_pos()).map(to_img) else { return };
        let (w, h) = match self.graph_ui.viewed {
            Some(v) => self.engine.graph.size(v, &self.engine.sources),
            None => (0, 0),
        };
        if let Some(r) = region_box(a, b, w, h) {
            if self.v2d.sample.as_ref().is_none_or(|s| s.rect != r) {
                self.v2d.sample = Some(Sample { rect: r, stats: None, measured: None, measured_at: 0.0 });
            }
        }
        if resp.drag_stopped() {
            self.v2d.sample_drag = None;
        }
    }

    /// The sampled region: measured (again when the image, the frame or the layer change, and
    /// twice a second while stopped), its box and values drawn over the image.
    pub(crate) fn sample_draw(&mut self, ui: &egui::Ui, rect: egui::Rect, to_scr: &dyn Fn([f32; 2]) -> egui::Pos2) {
        let Some(viewed) = self.graph_ui.viewed else { return };
        let Some(mut s) = self.v2d.sample.take() else { return };
        let now = ui.input(|i| i.time);
        let key = (viewed, self.engine.graph.frame, self.layer.clone());
        let busy = self.timeline.playing != 0 || self.brush.stroking || self.v2d.sample_drag.is_some();
        if !busy && (s.measured.as_ref() != Some(&key) || now - s.measured_at > 0.5) {
            let level = sample_level(s.rect, self.last_level);
            s.stats = measure(&mut self.engine, viewed, &self.layer, s.rect, level);
            s.measured = Some(key);
            s.measured_at = now;
        }
        if !self.v2d.overlays_off {
            let r = s.rect;
            let b = egui::Rect::from_two_pos(to_scr([r[0] as f32, r[1] as f32]), to_scr([r[2] as f32 + 1.0, r[3] as f32 + 1.0]));
            let p = ui.painter_at(rect);
            p.rect_stroke(b.expand(1.0), 0.0, egui::Stroke::new(1.0, egui::Color32::BLACK), egui::StrokeKind::Middle);
            p.rect_stroke(b, 0.0, egui::Stroke::new(1.0, egui::Color32::from_rgb(255, 210, 60)), egui::StrokeKind::Middle);
            let font = egui::FontId::monospace(11.0);
            let line = |name: &str, v: [f32; 4]| format!("{name:<4}{:>9.4}{:>9.4}{:>9.4}{:>9.4}", v[0], v[1], v[2], v[3]);
            let text = match &s.stats {
                Some(st) => format!(
                    "{}\n{}\n{}\n{}",
                    fill(t("{} × {} px · {} read"), &[&(r[2] - r[0] + 1), &(r[3] - r[1] + 1), &st.count]),
                    line(t("avg"), st.avg),
                    line(t("min"), st.min),
                    line(t("max"), st.max)
                ),
                None => t("outside the image").to_string(),
            };
            let g = p.layout_no_wrap(text, font, egui::Color32::from_gray(235));
            let mut at = egui::pos2(b.left(), b.bottom() + 6.0);
            if at.y + g.size().y > rect.bottom() - 4.0 {
                at.y = (b.top() - 6.0 - g.size().y).max(rect.top() + 4.0);
            }
            at.x = at.x.clamp(rect.left() + 4.0, (rect.right() - g.size().x - 4.0).max(rect.left() + 4.0));
            let back = egui::Rect::from_min_size(at, g.size()).expand(5.0);
            p.rect_filled(back, 4.0, egui::Color32::from_black_alpha(190));
            p.galley(at, g, egui::Color32::WHITE);
        }
        self.v2d.sample = Some(s);
    }

    /// Small tags at the bottom right of the image saying which viewer tools change what is
    /// shown: matte, input process, pixel aspect, overlays hidden.
    pub(crate) fn viewer2d_tags(&self, ui: &egui::Ui, rect: egui::Rect) {
        let mut tags: Vec<String> = Vec::new();
        if self.v2d.matte {
            tags.push(fill(t("matte {}"), &[&MATTE_CHANNELS[self.prefs.viewer2d.matte_channel.min(3) as usize].to_uppercase()]));
        }
        if self.v2d.ip_on {
            let name = self.engine.graph.input_process.clone().unwrap_or_default();
            let ok = self.input_process_node().is_some();
            tags.push(if ok { fill(t("IP {}"), &[&name]) } else { fill(t("IP {} (not in the scene)"), &[&name]) });
        }
        if (self.v2d.par - 1.0).abs() > 1e-3 {
            tags.push(fill(t("pixel aspect {}"), &[&format!("{:.3}", self.v2d.par).trim_end_matches('0').trim_end_matches('.')]));
        } else if self.v2d.ignore_par {
            tags.push(t("square pixels").to_string());
        }
        if self.v2d.overlays_off {
            tags.push(fill(t("overlays hidden ({})"), &[&keys::menu_label(Act::Overlays)]));
        }
        if tags.is_empty() {
            return;
        }
        let p = ui.painter_at(rect);
        let g = p.layout_no_wrap(tags.join("  ·  "), egui::FontId::proportional(11.0), egui::Color32::from_gray(230));
        let at = egui::pos2(rect.right() - g.size().x - 10.0, rect.bottom() - g.size().y - 8.0);
        p.rect_filled(egui::Rect::from_min_size(at, g.size()).expand(4.0), 4.0, egui::Color32::from_black_alpha(160));
        p.galley(at, g, egui::Color32::WHITE);
    }

    /// View > Viewer tools: the same actions as the keys over the viewer.
    pub(crate) fn viewer2d_menu(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let entry = |ui: &mut egui::Ui, on: bool, text: &str, a: Act| ui.add(egui::Button::new(text).selected(on).shortcut_text(keys::menu_label(a))).clicked();
        if entry(ui, self.v2d.settings_open, t("Viewer settings…"), Act::ViewerSettings) {
            self.v2d.settings_open = !self.v2d.settings_open;
            ui.close();
        }
        ui.separator();
        if entry(ui, self.v2d.matte, t("Matte overlay"), Act::MatteOverlay) {
            self.toggle_matte(&ctx);
            ui.close();
        }
        if entry(ui, self.v2d.ip_on, t("Input process"), Act::InputProcess) {
            self.toggle_input_process(&ctx);
            ui.close();
        }
        if entry(ui, self.v2d.ignore_par, t("Square pixels (ignore the pixel aspect)"), Act::PixelAspect) {
            self.toggle_pixel_aspect(&ctx);
            ui.close();
        }
        if entry(ui, !self.v2d.overlays_off, t("Overlays and handles"), Act::Overlays) {
            self.toggle_overlays(&ctx);
            ui.close();
        }
        if entry(ui, !self.v2d.hide_bar, t("Viewer bar"), Act::ViewerBar) {
            self.v2d.hide_bar = !self.v2d.hide_bar;
            ui.close();
        }
        if entry(ui, !self.v2d.hide_info, t("Info bar"), Act::InfoBar) {
            self.v2d.hide_info = !self.v2d.hide_info;
            ui.close();
        }
        ui.separator();
        if ui.add_enabled(self.compare.on, egui::Button::new(t("Swap A and B")).shortcut_text(keys::menu_label(Act::SwapCompare))).clicked() {
            self.swap_compare(&ctx);
            ui.close();
        }
        if ui.add_enabled(self.v2d.sample.is_some(), egui::Button::new(t("Clear the sampled region")).shortcut_text(t("Ctrl+right click"))).clicked() {
            self.v2d.sample = None;
            ui.close();
        }
    }

    /// The viewer settings window (S over the viewer): the viewer's options in one place.
    pub(crate) fn viewer_settings_window(&mut self, ctx: &egui::Context) {
        if !self.v2d.settings_open {
            return;
        }
        let mut open = true;
        crate::guide_ui::close_on_esc(ctx, &mut open);
        let before = self.prefs.clone();
        let ip_before = self.engine.graph.input_process.clone();
        let file_par = self.file_pixel_aspect();
        crate::guide_ui::floating(ctx, egui::Window::new(t("Viewer settings")).id(egui::Id::new("viewer_settings")), [360.0, 520.0]).open(&mut open).collapsible(false).resizable(false).default_width(360.0).show(ctx, |ui| {
            crate::guide_ui::mark(ui.ctx(), ui.layer_id(), t("Viewer settings"), ui.max_rect());
            let heading = |ui: &mut egui::Ui, s: &str| {
                ui.add_space(4.0);
                ui.label(egui::RichText::new(s).strong());
            };
            heading(ui, t("Display"));
            egui::Grid::new("v2d_display").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label(t("Exposure"));
                crate::numfield::add(ui, egui::DragValue::new(&mut self.exposure).range(-20.0..=20.0).speed(0.02).fixed_decimals(2).suffix(" EV"));
                ui.end_row();
                ui.label(t("Gamma"));
                crate::numfield::add(ui, egui::DragValue::new(&mut self.review.gamma).range(0.05..=10.0).speed(0.01).fixed_decimals(2));
                ui.end_row();
                ui.label(t("Background"));
                let cur = crate::VIEWER_BGS.get(self.viewer_bg).map_or("", |b| b.0);
                let mut bg = self.viewer_bg;
                crate::combo::show(ui, egui::ComboBox::from_id_salt("v2d_bg").selected_text(t(cur)), |ui| {
                    for (k, (name, _)) in crate::VIEWER_BGS.iter().enumerate() {
                        crate::combo::value(ui, &mut bg, k, t(name));
                    }
                });
                if bg != self.viewer_bg {
                    self.viewer_bg = bg;
                    crate::save_viewer_bg(bg);
                }
                ui.end_row();
                ui.label(t("Pixel aspect"));
                ui.horizontal(|ui| {
                    let label = |v: f32| if v > 0.0 { format!("{v}") } else { fill(t("from the file ({})"), &[&format!("{file_par}")]) };
                    let pa = &mut self.prefs.viewer2d.pixel_aspect;
                    crate::combo::show(ui, egui::ComboBox::from_id_salt("v2d_par").selected_text(label(*pa)), |ui| {
                        for v in PIXEL_ASPECTS {
                            crate::combo::value(ui, pa, v, label(v));
                        }
                    })
                    .response
                    .on_hover_text(t("A pixel's width over its height: anamorphic images are shown stretched back to their real shape (display only)."));
                    ui.checkbox(&mut self.v2d.ignore_par, fill(t("square ({})"), &[&keys::menu_label(Act::PixelAspect)]));
                });
                ui.end_row();
            });
            heading(ui, t("Matte overlay"));
            egui::Grid::new("v2d_matte").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label(t("Shown"));
                ui.checkbox(&mut self.v2d.matte, fill(t("on ({} over the viewer)"), &[&keys::menu_label(Act::MatteOverlay)]));
                ui.end_row();
                ui.label(t("Channel"));
                let mut ch = self.prefs.viewer2d.matte_channel as u32;
                crate::theme::segmented(ui, &mut ch, &[(0, "R"), (1, "G"), (2, "B"), (3, "A")], false);
                self.prefs.viewer2d.matte_channel = ch as u8;
                ui.end_row();
                ui.label(t("Colour"));
                crate::color_picker::rgb_button(ui, &mut self.prefs.viewer2d.matte_color);
                ui.end_row();
                ui.label(t("Opacity"));
                let mut pc = self.prefs.viewer2d.matte_opacity * 100.0;
                crate::numfield::add(ui, egui::DragValue::new(&mut pc).range(0.0..=100.0).speed(0.5).suffix(" %"));
                self.prefs.viewer2d.matte_opacity = pc / 100.0;
                ui.end_row();
            });
            heading(ui, t("Input process"));
            egui::Grid::new("v2d_ip").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label(t("Node"));
                let g = &self.engine.graph;
                let mut names: Vec<String> = g.ids().filter_map(|i| g.get(i)).filter(|n| n.kind.passthrough_input() < n.inputs.len()).map(|n| n.name.clone()).collect();
                names.sort();
                let mut ip = self.engine.graph.input_process.clone();
                let none = t("none").to_string();
                crate::combo::show(ui, egui::ComboBox::from_id_salt("v2d_ip_node").selected_text(ip.clone().unwrap_or(none.clone())).truncate().width(180.0), |ui| {
                    crate::combo::value(ui, &mut ip, None, &none);
                    for n in &names {
                        crate::combo::value(ui, &mut ip, Some(n.clone()), n);
                    }
                })
                .response
                .on_hover_text(t("A node of the scene (a review LUT, a grade) the viewed image goes through before it is displayed. Its main input is the viewed image; renders never see it. Saved with the scene."));
                self.engine.graph.input_process = ip;
                ui.end_row();
                ui.label(t("Applied"));
                ui.add_enabled(self.engine.graph.input_process.is_some(), egui::Checkbox::new(&mut self.v2d.ip_on, fill(t("on ({})"), &[&keys::menu_label(Act::InputProcess)])));
                ui.end_row();
            });
            heading(ui, t("Bars and overlays"));
            let mut bar = !self.v2d.hide_bar;
            let mut info = !self.v2d.hide_info;
            let mut over = !self.v2d.overlays_off;
            ui.checkbox(&mut bar, format!("{} ({})", t("Viewer bar"), keys::menu_label(Act::ViewerBar)));
            ui.add_enabled(self.prefs.viewer_info, egui::Checkbox::new(&mut info, format!("{} ({})", t("Info bar"), keys::menu_label(Act::InfoBar))));
            ui.checkbox(&mut over, format!("{} ({})", t("Overlays and handles"), keys::menu_label(Act::Overlays)));
            (self.v2d.hide_bar, self.v2d.hide_info, self.v2d.overlays_off) = (!bar, !info, !over);
            heading(ui, t("Playback"));
            ui.horizontal(|ui| {
                ui.label(format!("{} ({} / {})", t("Skip"), keys::menu_label(Act::SkipBack), keys::menu_label(Act::SkipOn)));
                crate::numfield::add(ui, egui::DragValue::new(&mut self.prefs.viewer2d.skip_frames).range(1..=10_000).suffix(t(" frames")));
            });
            if let Some(s) = &self.v2d.sample {
                heading(ui, t("Sampled region"));
                let r = s.rect;
                ui.horizontal(|ui| {
                    ui.label(fill(t("{}, {} to {}, {}"), &[&r[0], &r[1], &r[2], &r[3]]));
                    if ui.button(t("Clear")).on_hover_text(t("Ctrl+right click in the viewer")).clicked() {
                        self.v2d.sample = None;
                    }
                });
            } else {
                ui.add_space(4.0);
                ui.weak(t("Ctrl+Shift+drag in the image: average, minimum and maximum of a region."));
            }
        });
        if !open {
            self.v2d.settings_open = false;
        }
        if self.prefs != before {
            self.prefs.save();
        }
        // a new input process: the history takes it as a change of the scene
        if self.engine.graph.input_process != ip_before {
            if self.engine.graph.input_process.is_none() {
                self.v2d.ip_on = false;
            }
            self.graph_ui.acted = true;
        }
    }

    /// The assistant's viewer_settings arguments that are these tools'. Returns whether the
    /// preferences changed (the caller saves them).
    pub(crate) fn viewer2d_apply_json(v2d: &mut ViewerTools, prefs: &mut crate::prefs::Prefs, g: &mut adam_engine::Graph, a: &serde_json::Value) -> Result<bool, String> {
        use serde_json::Value;
        let o = &mut prefs.viewer2d;
        let before = o.clone();
        if let Some(b) = a.get("matte").and_then(Value::as_bool) {
            v2d.matte = b;
        }
        if let Some(c) = a.get("matte_channel").and_then(Value::as_str) {
            o.matte_channel = MATTE_CHANNELS.iter().position(|k| k.eq_ignore_ascii_case(c.trim())).ok_or_else(|| format!("unknown matte_channel “{c}” (r, g, b, a)"))? as u8;
        }
        if let Some(c) = a.get("matte_color").and_then(Value::as_array) {
            let v: Vec<f32> = c.iter().filter_map(Value::as_f64).map(|v| v as f32).collect();
            if v.len() < 3 {
                return Err("matte_color: [r, g, b]".into());
            }
            o.matte_color = [v[0].max(0.0), v[1].max(0.0), v[2].max(0.0)];
        }
        if let Some(v) = a.get("matte_opacity").and_then(Value::as_f64) {
            o.matte_opacity = (v as f32).clamp(0.0, 1.0);
        }
        if let Some(v) = a.get("skip_frames").and_then(Value::as_u64) {
            o.skip_frames = (v as u32).clamp(1, 10_000);
        }
        if let Some(v) = a.get("pixel_aspect").and_then(Value::as_f64) {
            o.pixel_aspect = if v > 0.0 { (v as f32).clamp(0.1, 10.0) } else { 0.0 };
        }
        if let Some(b) = a.get("ignore_pixel_aspect").and_then(Value::as_bool) {
            v2d.ignore_par = b;
        }
        if let Some(b) = a.get("overlays").and_then(Value::as_bool) {
            v2d.overlays_off = !b;
        }
        if let Some(s) = a.get("input_process").and_then(Value::as_str) {
            let s = s.trim();
            if s.is_empty() {
                g.input_process = None;
                v2d.ip_on = false;
            } else if g.ids().any(|i| g.get(i).is_some_and(|n| n.name == s)) {
                g.input_process = Some(s.to_string());
            } else {
                return Err(format!("input_process: no node named “{s}”"));
            }
        }
        if let Some(b) = a.get("input_process_on").and_then(Value::as_bool) {
            if b && g.input_process.is_none() {
                return Err("input_process_on: choose the node first (input_process)".into());
            }
            v2d.ip_on = b;
        }
        Ok(*o != before)
    }

    /// The assistant's view of these tools (tool viewer_settings).
    pub(crate) fn viewer2d_json(v2d: &ViewerTools, prefs: &crate::prefs::Prefs, g: &adam_engine::Graph) -> serde_json::Value {
        let o = &prefs.viewer2d;
        serde_json::json!({
            "matte": v2d.matte,
            "matte_channel": MATTE_CHANNELS[o.matte_channel.min(3) as usize],
            "matte_color": o.matte_color,
            "matte_opacity": o.matte_opacity,
            "input_process": g.input_process.clone().unwrap_or_default(),
            "input_process_on": v2d.ip_on,
            "pixel_aspect": o.pixel_aspect,
            "pixel_aspect_shown": v2d.par,
            "ignore_pixel_aspect": v2d.ignore_par,
            "overlays": !v2d.overlays_off,
            "skip_frames": o.skip_frames,
            "sampled_region": v2d.sample.as_ref().map(|s| serde_json::json!({
                "rect": s.rect,
                "average": s.stats.map(|st| st.avg),
                "minimum": s.stats.map(|st| st.min),
                "maximum": s.stats.map(|st| st.max),
            })),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The matte overlay's shader values: the channel plus one (0 off), the colour with its opacity.
    #[test]
    fn matte_values() {
        let o = ViewerOpts::default();
        assert_eq!(matte_params(false, &o).0, 0);
        assert_eq!(matte_params(true, &o), (4, [1.0, 0.15, 0.15, 0.5]));
        let o = ViewerOpts { matte_channel: 0, matte_opacity: 3.0, ..Default::default() };
        assert_eq!(matte_params(true, &o).0, 1);
        assert_eq!(matte_params(true, &o).1[3], 1.0);
    }

    /// The pixel aspect shown: the setting over the file's, square when ignored or nonsense.
    #[test]
    fn pixel_aspect_shown() {
        assert_eq!(shown_par(false, 0.0, 2.0), 2.0);
        assert_eq!(shown_par(false, 1.5, 2.0), 1.5);
        assert_eq!(shown_par(true, 1.5, 2.0), 1.0);
        assert_eq!(shown_par(false, 0.0, f32::NAN), 1.0);
        assert_eq!(shown_par(false, 0.0, 0.0), 1.0);
    }

    /// A dragged box in image pixels: either corner first, cut at the image, None outside it.
    #[test]
    fn region_from_a_drag() {
        assert_eq!(region_box([10.7, 20.2], [3.1, 5.9], 100, 50), Some([3, 5, 10, 20]));
        assert_eq!(region_box([-5.0, -5.0], [500.0, 500.0], 100, 50), Some([0, 0, 99, 49]));
        assert_eq!(region_box([200.0, 10.0], [300.0, 20.0], 100, 50), None);
        assert_eq!(region_box([1.0, 1.0], [2.0, 2.0], 0, 0), None);
    }

    /// Average, minimum and maximum per channel; nothing read, no values.
    #[test]
    fn region_values() {
        let mut a = Acc::default();
        assert!(a.stats().is_none());
        a.add([0.0, 1.0, -2.0, 1.0]);
        a.add([1.0, 3.0, 2.0, 0.5]);
        let s = a.stats().unwrap();
        assert_eq!(s.avg, [0.5, 2.0, 0.0, 0.75]);
        assert_eq!(s.min, [0.0, 1.0, -2.0, 0.5]);
        assert_eq!(s.max, [1.0, 3.0, 2.0, 1.0]);
        assert_eq!(s.count, 2);
        // a small box at the viewer's level; a whole 8K frame at a smaller one
        assert_eq!(sample_level([0, 0, 99, 99], 0), 0);
        assert_eq!(sample_level([0, 0, 99, 99], 2), 2);
        assert!(sample_level([0, 0, 8191, 4319], 0) >= 3);
    }

    /// The settings of older preferences (none of these fields) read back as the defaults.
    #[test]
    fn options_round_trip() {
        let o: ViewerOpts = ron::from_str("()").unwrap();
        assert_eq!(o, ViewerOpts::default());
        let o = ViewerOpts { matte_channel: 1, skip_frames: 24, pixel_aspect: 2.0, ..Default::default() };
        let back: ViewerOpts = ron::from_str(&ron::to_string(&o).unwrap()).unwrap();
        assert_eq!(back, o);
    }

    /// The assistant's settings: applied, refused when wrong, read back.
    #[test]
    fn assistant_settings() {
        let mut v = ViewerTools::default();
        let mut p = crate::prefs::Prefs::default();
        let mut g = adam_engine::Graph::default();
        g.add("Grade1", NodeKind::Grade, vec![None], [0.0, 0.0]);
        let a = serde_json::json!({"matte": true, "matte_channel": "g", "skip_frames": 5, "input_process": "Grade1", "input_process_on": true, "overlays": false});
        assert!(App::viewer2d_apply_json(&mut v, &mut p, &mut g, &a).unwrap(), "the preferences changed");
        assert!(v.matte && v.ip_on && v.overlays_off);
        assert_eq!((p.viewer2d.matte_channel, p.viewer2d.skip_frames), (1, 5));
        assert_eq!(g.input_process.as_deref(), Some("Grade1"));
        assert!(App::viewer2d_apply_json(&mut v, &mut p, &mut g, &serde_json::json!({"input_process": "Nope"})).is_err());
        assert!(App::viewer2d_apply_json(&mut v, &mut p, &mut g, &serde_json::json!({"matte_channel": "z"})).is_err());
        let j = App::viewer2d_json(&v, &p, &g);
        assert_eq!(j["matte_channel"], "g");
        assert_eq!(j["input_process"], "Grade1");
        App::viewer2d_apply_json(&mut v, &mut p, &mut g, &serde_json::json!({"input_process": ""})).unwrap();
        assert!(g.input_process.is_none() && !v.ip_on);
    }
}
