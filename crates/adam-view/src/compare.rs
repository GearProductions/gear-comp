//! Compare versions: right-click on a Read > "Compare with…" sets up an A/B comparison
//! between the current image (A) and another version of the same shot, another file or another
//! viewer input (B). Wipe, side by side or difference in the viewer, a bar at its top, and
//! "Export comparison" (PNG of the view, version names burnt in).
//!
//! B is never a node of the scene: for the frame's computation only, the Read's file is
//! swapped for the version's (its source and path), the graph rehashed, B's tiles evaluated,
//! and the Read put back. Its tiles live in the engine cache under their own hash; nothing is
//! saved, nothing appears in the graph. A's dropdown swaps the same way around A's evaluation.
//! Both sides go through the one viewer pass, so the same OCIO display / view.

use crate::gpu::Params;
use crate::i18n::{fill, t};
use adam_engine::versions::{self, Version};
use adam_engine::{image_io, seq, Engine, NodeKind};
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};
use std::path::{Path, PathBuf};

pub const WIPE: u32 = 1;
pub const SIDE_BY_SIDE: u32 = 2;
pub const DIFFERENCE: u32 = 3;
pub const BLEND: u32 = 4;
/// The modes as the assistant names them (viewer_settings `compare`), off first.
const COMPARE_KEYS: [&str; 5] = ["off", "wipe", "side_by_side", "difference", "blend"];

/// What one side shows.
#[derive(Clone, Debug, PartialEq)]
pub enum Side {
    /// The Read with this file (a `#` pattern for a sequence).
    File(String),
    /// What a viewer input shows (0..4).
    Input(usize),
}

/// Choice made in the Read's menu.
#[derive(Clone, Debug, PartialEq)]
pub enum Pick {
    File(String),
    Input(usize),
    OtherFile,
}

/// B evaluated for this frame: its level, its size at that level, its tile table and slots.
pub struct BView {
    pub level: u32,
    pub w: u32,
    pub h: u32,
    pub table: Vec<u32>,
    pub slots: Vec<adam_engine::TileRef>,
}

#[derive(Clone, Copy, PartialEq)]
enum Drag {
    Move,
    Turn,
}

/// Tag of the export's screen capture (other captures are not ours).
struct ExportShot;

pub struct Compare {
    pub on: bool,
    read: usize,
    read_uid: u64,
    versions: Vec<Version>,
    a: Side,
    b: Side,
    pub mode: u32,
    /// Full frame: 0 none, 1 A, 2 B.
    solo: u8,
    /// Wipe centre, as a fraction of the viewer.
    wipe_at: [f32; 2],
    /// Wipe angle in degrees: 0 = vertical, B on the right.
    wipe_angle: f32,
    diff_gain: f32,
    /// Blend: share of B.
    blend: f32,
    /// Comparing versions of a Read (else two viewer inputs, A the active one).
    has_read: bool,
    /// Pixel inspector: B's value under the cursor (B a viewer input).
    pub pix_b: Option<[f32; 4]>,
    drag: Option<Drag>,
    /// The Read's own (source, path) while it is swapped during the frame.
    orig: Option<(usize, String)>,
    /// Sources opened for the comparison (sequence frames), most recent last.
    recent: Vec<usize>,
    ranges: std::collections::HashMap<String, Option<(i32, i32)>>,
    /// Export: file, capture asked.
    export: Option<(PathBuf, bool)>,
}

impl Default for Compare {
    fn default() -> Self {
        Compare {
            on: false,
            read: 0,
            read_uid: 0,
            versions: Vec::new(),
            a: Side::Input(0),
            b: Side::Input(0),
            mode: WIPE,
            solo: 0,
            wipe_at: [0.5, 0.5],
            wipe_angle: 0.0,
            diff_gain: 10.0,
            blend: 0.5,
            has_read: false,
            pix_b: None,
            drag: None,
            orig: None,
            recent: Vec::new(),
            ranges: Default::default(),
            export: None,
        }
    }
}

/// The file of a Read node.
fn read_path(e: &Engine, id: usize) -> Option<String> {
    match e.graph.get(id).map(|n| &n.kind) {
        Some(NodeKind::Read { path, .. }) => Some(path.clone()),
        _ => None,
    }
}

/// Versions of a Read's file, cached a few seconds (the menu is drawn every frame it is open).
fn versions_cached(path: &str) -> Vec<Version> {
    use std::cell::RefCell;
    thread_local! {
        static CACHE: RefCell<Option<(String, std::time::Instant, Vec<Version>)>> = const { RefCell::new(None) };
    }
    CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if let Some((p, at, v)) = c.as_ref() {
            if p == path && at.elapsed().as_secs_f32() < 5.0 {
                return v.clone();
            }
        }
        let v = versions::discover(path);
        *c = Some((path.to_string(), std::time::Instant::now(), v.clone()));
        v
    })
}

fn same_path(a: &str, b: &str) -> bool {
    a.replace('\\', "/").eq_ignore_ascii_case(&b.replace('\\', "/"))
}

/// Right-click menu of a Read: "Compare with…" and its choices.
pub fn read_menu(ui: &mut egui::Ui, e: &Engine, id: usize) -> Option<Pick> {
    let mut pick = None;
    ui.menu_button(t("Compare with…"), |ui| {
        let path = read_path(e, id).unwrap_or_default();
        let vs = if path.is_empty() { Vec::new() } else { versions_cached(&path) };
        let others: Vec<&Version> = vs.iter().filter(|v| !same_path(&v.path, &path)).collect();
        ui.label(egui::RichText::new(t("Other versions")).weak());
        if others.is_empty() {
            ui.weak(t("no other version found"));
        }
        for v in others {
            if ui.button(&v.label).on_hover_text(&v.path).clicked() {
                pick = Some(Pick::File(v.path.clone()));
                ui.close();
            }
        }
        ui.separator();
        for k in 0..adam_engine::VIEWER_INPUTS {
            let Some(n) = e.graph.viewer[k].filter(|&n| n != id).and_then(|n| e.graph.get(n)) else { continue };
            if ui.button(fill(t("Viewer input {}: {}"), &[&(k + 1), &n.name])).clicked() {
                pick = Some(Pick::Input(k));
                ui.close();
            }
        }
        if ui.button(t("Other file…")).clicked() {
            pick = Some(Pick::OtherFile);
            ui.close();
        }
    });
    pick
}

/// File dialog for "Other file…": a frame of a sequence gives its pattern.
fn ask_file() -> Option<String> {
    let p = rfd::FileDialog::new().add_filter(t("Images and videos"), &["exr", "png", "jpg", "jpeg", "tif", "tiff", "dpx", "psd", "psb", "mov", "mp4", "mxf"]).pick_file()?;
    let s = p.to_string_lossy().replace('\\', "/");
    if adam_engine::is_video_path(&s) {
        return Some(s);
    }
    Some(seq::detect(&p).map(|i| i.pattern).unwrap_or(s))
}

impl Compare {
    /// Starts a comparison on Read `read`, B = `pick`. Returns a message for the status bar.
    pub fn start(&mut self, e: &mut Engine, read: usize, pick: Pick) -> Option<String> {
        let path = read_path(e, read)?;
        self.has_read = true;
        let b = match pick {
            Pick::File(p) => Side::File(p),
            Pick::Input(k) => Side::Input(k),
            Pick::OtherFile => Side::File(ask_file()?),
        };
        self.versions = if path.is_empty() { Vec::new() } else { versions_cached(&path) };
        self.read = read;
        self.read_uid = e.graph.get(read).map(|n| n.uid).unwrap_or(0);
        self.a = Side::File(path);
        self.b = b;
        self.solo = 0;
        self.on = true;
        // A is the current image when it comes from this Read, else the Read itself
        let viewed = e.graph.viewed();
        if !viewed.is_some_and(|v| e.graph.depends_on(v, read)) {
            e.graph.set_viewed(Some(read));
        }
        Some(fill(t("Comparing {} with {}"), &[&self.a_label(&e.graph), &self.side_label(&e.graph, &self.b)]))
    }

    /// Starts a comparison of the active viewer input (A) with viewer input `b` (no Read: the
    /// two images as they are).
    pub fn start_inputs(&mut self, g: &adam_engine::Graph, b: usize) -> Option<String> {
        g.viewer.get(b).copied().flatten().filter(|&n| g.get(n).is_some())?;
        self.has_read = false;
        self.versions = Vec::new();
        self.a = Side::Input(g.viewer_active);
        self.b = Side::Input(b);
        self.solo = 0;
        self.on = true;
        Some(fill(t("Comparing {} with {}"), &[&self.a_label(g), &self.side_label(g, &self.b)]))
    }

    /// The first other viewer input in use (B of a comparison of the viewer inputs).
    fn other_input(g: &adam_engine::Graph) -> Option<usize> {
        (0..adam_engine::VIEWER_INPUTS).find(|&k| k != g.viewer_active && g.viewer[k].is_some_and(|n| g.get(n).is_some()))
    }

    /// B's node when B is a viewer input (pixel values, sequence frames to decode).
    pub fn b_input_node(&self, g: &adam_engine::Graph) -> Option<usize> {
        match self.b {
            Side::Input(k) if self.on => g.viewer[k].filter(|&n| g.get(n).is_some()),
            _ => None,
        }
    }

    pub fn stop(&mut self) {
        self.on = false;
        self.drag = None;
        self.export = None;
    }

    /// C (or Shift+W) over the viewer: stops the comparison, or starts one in the last mode used:
    /// the selected Read (else a Read of the viewed image) against its previous version (else
    /// the closest other one); without another version, the active viewer input against another
    /// one in use.
    pub fn toggle(&mut self, e: &mut Engine, selected: Option<usize>) -> Option<String> {
        if self.on {
            self.stop();
            return Some(t("Comparison off").to_string());
        }
        let is_read = |i: usize| matches!(e.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. }));
        let read = selected.filter(|&i| is_read(i)).or_else(|| {
            let v = e.graph.viewed()?;
            let reads: Vec<usize> = e.graph.ids().filter(|&i| is_read(i) && e.graph.depends_on(v, i)).collect();
            // a Read that has other versions first
            reads.iter().copied().find(|&i| read_path(e, i).is_some_and(|p| !p.is_empty() && versions_cached(&p).len() > 1)).or(reads.first().copied())
        });
        let previous = read.and_then(|read| {
            let path = read_path(e, read).unwrap_or_default();
            let vs = if path.is_empty() { Vec::new() } else { versions_cached(&path) };
            let cur = vs.iter().find(|v| same_path(&v.path, &path)).map(|v| v.num);
            let others: Vec<&Version> = vs.iter().filter(|v| !same_path(&v.path, &path)).collect();
            let b = match cur {
                Some(c) => others.iter().filter(|v| v.num < c).max_by_key(|v| v.num).or_else(|| others.iter().min_by_key(|v| v.num.abs_diff(c))),
                None => others.first(),
            };
            b.map(|v| (read, v.path.clone()))
        });
        match (previous, Self::other_input(&e.graph)) {
            (Some((read, p)), _) => self.start(e, read, Pick::File(p)),
            (None, Some(k)) => self.start_inputs(&e.graph, k),
            (None, None) => Some(t("Nothing to compare: no other version of the Read, and no node on another viewer input").to_string()),
        }
    }

    /// Enter over the viewer: A and B change places. Comparing versions, the two versions; comparing
    /// viewer inputs, B's input becomes the active one (A) and the old active one B. Returns the
    /// message for the status bar (None when nothing is compared, or B is not a version).
    pub fn swap(&mut self, g: &mut adam_engine::Graph) -> Option<String> {
        if !self.on {
            return None;
        }
        match (self.has_read, self.b.clone()) {
            (true, Side::File(_)) => std::mem::swap(&mut self.a, &mut self.b),
            (false, Side::Input(k)) if g.viewer[k].is_some_and(|n| g.get(n).is_some()) => {
                let old = g.viewer_active;
                g.viewer_active = k;
                self.a = Side::Input(k);
                self.b = Side::Input(old);
            }
            _ => return None,
        }
        self.solo = match self.solo {
            1 => 2,
            2 => 1,
            s => s,
        };
        Some(fill(t("Comparing {} with {}"), &[&self.a_label(g), &self.side_label(g, &self.b)]))
    }

    /// Shift+↑ / ↓ over the viewer: B goes to the next (`dir` 1) or previous (-1) version of the
    /// Read, or to the next or previous viewer input in use, A's own left out; round the list.
    pub fn step_b(&mut self, g: &adam_engine::Graph, dir: i32) -> Option<String> {
        if !self.on {
            return None;
        }
        let list: Vec<Side> = if self.has_read {
            let a = match &self.a {
                Side::File(p) => Some(p.clone()),
                Side::Input(_) => None,
            };
            self.versions.iter().filter(|v| a.as_deref().is_none_or(|a| !same_path(a, &v.path))).map(|v| Side::File(v.path.clone())).collect()
        } else {
            (0..adam_engine::VIEWER_INPUTS).filter(|&k| k != g.viewer_active && g.viewer[k].is_some_and(|n| g.get(n).is_some())).map(Side::Input).collect()
        };
        let next = step_in(&list, &self.b, dir, |a, b| match (a, b) {
            (Side::File(x), Side::File(y)) => same_path(x, y),
            _ => a == b,
        })?;
        if next == self.b {
            return None;
        }
        self.b = next;
        self.solo = 0;
        Some(fill(t("Comparing {} with {}"), &[&self.a_label(g), &self.side_label(g, &self.b)]))
    }

    /// Short name of a side.
    fn side_label(&self, g: &adam_engine::Graph, s: &Side) -> String {
        match s {
            Side::File(p) => self.versions.iter().find(|v| same_path(&v.path, p)).map(|v| v.label.clone()).unwrap_or_else(|| versions::label_for(p)),
            Side::Input(k) => {
                let name = g.viewer[*k].and_then(|n| g.get(n)).map(|n| n.name.clone()).unwrap_or_else(|| "·".into());
                fill(t("input {}: {}"), &[&(k + 1), &name])
            }
        }
    }

    /// A's name: its version, or the active viewer input.
    fn a_label(&self, g: &adam_engine::Graph) -> String {
        if self.has_read {
            self.side_label(g, &self.a)
        } else {
            self.side_label(g, &Side::Input(g.viewer_active))
        }
    }

    /// The Read still exists (not deleted, nor replaced by undo).
    fn read_ok(&self, e: &Engine) -> bool {
        e.graph.get(self.read).is_some_and(|n| n.uid == self.read_uid && matches!(n.kind, NodeKind::Read { .. }))
    }

    fn range(&mut self, path: &str) -> Option<(i32, i32)> {
        if let Some(r) = self.ranges.get(path) {
            return *r;
        }
        let r = if adam_engine::is_video_path(path) { adam_engine::clip_summary(path).ok().map(|i| (1, i.1)) } else { seq::scan(path) };
        self.ranges.insert(path.to_string(), r);
        r
    }

    /// Source of `path` at the current frame (the same frame number as A; clamped to its range).
    fn source_for(&mut self, e: &mut Engine, path: &str) -> Option<usize> {
        let over = e.graph.get(self.read).and_then(|n| image_io::InputSpace::from_code(n.params[0]));
        let f = e.graph.frame;
        let i = if adam_engine::is_video_path(path) {
            let (a, b) = self.range(path)?;
            e.source_for_video(path, f.clamp(a, b), over).ok()?
        } else {
            // the Read's colour space (setting 0) on every version, as on its own file (a source
            // of its own: another Read of that file keeps its space)
            let space = over.filter(|_| image_io::is_image_path(Path::new(path)));
            if seq::is_pattern(path) {
                let (a, b) = self.range(path)?;
                let i = e.source_for_path_space(Path::new(&seq::frame_path(path, f.clamp(a, b))), space).ok()?;
                e.sources[i].set_seq(true);
                i
            } else {
                e.source_for_path_space(Path::new(path), space).ok()?
            }
        };
        // RAM: only the last few frames opened by the comparison keep their layers
        self.recent.retain(|&x| x != i);
        self.recent.push(i);
        while self.recent.len() > 6 {
            let old = self.recent.remove(0);
            let used = e.graph.ids().any(|id| matches!(e.graph.get(id).map(|n| &n.kind), Some(NodeKind::Read { source, .. }) if *source == old));
            if !used && self.orig.as_ref().is_none_or(|o| o.0 != old) {
                e.sources[old].unload();
            }
        }
        Some(i)
    }

    /// Points the Read at (source, path); rehashes when it changed.
    fn set_read(&self, e: &mut Engine, to: (usize, String)) {
        let changed = match e.graph.get_mut(self.read).map(|n| &mut n.kind) {
            Some(NodeKind::Read { source, path, .. }) if (*source, path.as_str()) != (to.0, to.1.as_str()) => {
                *source = to.0;
                *path = to.1;
                true
            }
            _ => false,
        };
        if changed {
            e.graph.rehash(&e.sources);
        }
    }

    /// (source, path) the Read takes for side `s` (None: an input, or the Read's own file).
    fn side_read(&mut self, e: &mut Engine, s: &Side) -> Option<(usize, String)> {
        let orig = self.orig.clone()?;
        match s {
            Side::File(p) if !same_path(p, &orig.1) => self.source_for(e, p).map(|i| (i, p.clone())),
            _ => None,
        }
    }

    /// Before the viewer's computation: the Read shows A's version. Paired with `end`.
    pub fn begin(&mut self, e: &mut Engine) {
        if self.on && self.has_read && !self.read_ok(e) {
            self.stop();
        }
        // B on the active input itself (or emptied): nothing left to compare
        if self.on && !self.has_read && self.b_input_node(&e.graph).is_none_or(|b| Some(b) == e.graph.viewed()) {
            self.stop();
        }
        if !self.on || !self.has_read {
            return;
        }
        let Some(NodeKind::Read { source, path, .. }) = e.graph.get(self.read).map(|n| n.kind.clone()) else { return };
        self.orig = Some((source, path));
        let a = self.a.clone();
        if let Some(to) = self.side_read(e, &a) {
            self.set_read(e, to);
        }
    }

    /// After the viewer's computation: the Read gets its own file back.
    pub fn end(&mut self, e: &mut Engine) {
        if let Some(o) = self.orig.take() {
            self.set_read(e, o);
        }
    }

    /// Evaluates B over the view (between the engine's begin_frame / end_frame of A, so that
    /// neither set of tiles evicts the other): `viewed` with the Read on B's version, or another
    /// viewer input. `view` = view_x, view_y, scale; `vp` the viewport in pixels.
    pub fn eval_b(&mut self, e: &mut Engine, viewed: usize, layer: &str, level: u32, view: (f32, f32, f32), vp: (f32, f32)) -> Option<BView> {
        if !self.on {
            return None;
        }
        // two viewer inputs: B as it is
        if !self.has_read {
            let node = self.b_input_node(&e.graph)?;
            return Some(Self::eval_node(e, node, layer, level, view, vp));
        }
        let orig = self.orig.clone()?;
        let a_state = match e.graph.get(self.read).map(|n| &n.kind) {
            Some(NodeKind::Read { source, path, .. }) => (*source, path.clone()),
            _ => return None,
        };
        let b = self.b.clone();
        let node = match &b {
            Side::Input(k) => e.graph.viewer[*k].filter(|&n| e.graph.get(n).is_some())?,
            Side::File(_) => viewed,
        };
        let to = self.side_read(e, &b).unwrap_or(orig);
        self.set_read(e, to);
        let out = Self::eval_node(e, node, layer, level, view, vp);
        self.set_read(e, a_state);
        Some(out)
    }

    /// `node`'s tiles over the view at `level` (or its smallest level when it has fewer).
    pub(crate) fn eval_node(e: &mut Engine, node: usize, layer: &str, level: u32, view: (f32, f32, f32), vp: (f32, f32)) -> BView {
        let (w, h) = e.graph.size(node, &e.sources);
        if w == 0 || h == 0 {
            return BView { level: 0, w: 0, h: 0, table: vec![0; 4], slots: Vec::new() };
        }
        let level = level.min(adam_core::level_count(w, h) - 1);
        let (lw, lh) = adam_core::level_size(w, h, level);
        let d = (1u32 << level) as f32;
        let (vx, vy, vs) = view;
        let tiles = adam_core::tiles_covering(lw, lh, vx / d, vy / d, (vx + vp.0 * vs) / d, (vy + vp.1 * vs) / d);
        let slots = e.eval(node, layer, level, &tiles);
        BView { level, w: lw, h: lh, table: crate::gpu::tile_table(&tiles, &slots), slots }
    }

    /// The comparison's values for the viewer shader (off without B this frame).
    pub fn fill_params(&self, p: &mut Params, rect: Rect, ppp: f32, b: Option<&BView>) {
        let Some(b) = b.filter(|_| self.on) else { return };
        (p.b_level, p.b_img_w, p.b_img_h) = (b.level, b.w, b.h);
        p.diff_gain = self.diff_gain;
        p.blend = self.blend.clamp(0.0, 1.0);
        match self.solo {
            1 => p.compare = 0,
            // B full frame: a wipe with everything on B's side
            2 => {
                p.compare = WIPE;
                p.wipe = [-1.0e9, 0.0, 1.0, 0.0];
            }
            _ => {
                p.compare = self.mode;
                let n = wipe_normal(self.wipe_angle);
                p.wipe = [self.wipe_at[0] * rect.width() * ppp, self.wipe_at[1] * rect.height() * ppp, n.x, n.y];
            }
        }
    }

    /// The viewer point whose image pixel is shown under `pos` (side by side shifts each half).
    pub fn image_point(&self, rect: Rect, pos: Pos2) -> Pos2 {
        if !self.on || self.mode != SIDE_BY_SIDE || self.solo != 0 {
            return pos;
        }
        let half = rect.width() * 0.5;
        let x = pos.x - rect.min.x;
        egui::pos2(rect.min.x + if x >= half { x - half * 0.5 } else { x + half * 0.5 }, pos.y)
    }

    fn wipe_centre(&self, rect: Rect) -> Pos2 {
        rect.min + egui::vec2(self.wipe_at[0] * rect.width(), self.wipe_at[1] * rect.height())
    }

    /// Wipe handle, before the image is drawn (line and image agree on this frame): drag moves
    /// the line, Shift+drag turns it, double-click puts it back in the middle, vertical.
    pub fn input(&mut self, ui: &egui::Ui, rect: Rect) {
        if !self.on || self.mode != WIPE || self.solo != 0 || self.export.is_some() {
            self.drag = None;
            return;
        }
        let c = self.wipe_centre(rect);
        // grab zone: a band along the line (vertical), or the handle at its centre
        let band = if self.wipe_angle.abs() < 0.01 { Rect::from_min_max(egui::pos2(c.x - 6.0, rect.min.y + 34.0), egui::pos2(c.x + 6.0, rect.max.y)) } else { Rect::from_center_size(c, egui::vec2(22.0, 22.0)) };
        let r = ui.interact(band, ui.id().with("compare_wipe"), egui::Sense::click_and_drag());
        let r2 = ui.interact(Rect::from_center_size(c, egui::vec2(22.0, 22.0)), ui.id().with("compare_wipe_c"), egui::Sense::click_and_drag());
        let resp = if r2.hovered() || r2.dragged() { &r2 } else { &r };
        if resp.hovered() && !resp.dragged() {
            resp.clone().on_hover_text(t("Drag: move the line · Shift+drag: turn it · double-click: back to the middle"));
        }
        if resp.hovered() || resp.dragged() {
            ui.ctx().set_cursor_icon(if ui.input(|i| i.modifiers.shift) { egui::CursorIcon::Alias } else { egui::CursorIcon::ResizeHorizontal });
        }
        if resp.double_clicked() {
            self.wipe_at = [0.5, 0.5];
            self.wipe_angle = 0.0;
            return;
        }
        if resp.drag_started() {
            self.drag = Some(if ui.input(|i| i.modifiers.shift) { Drag::Turn } else { Drag::Move });
        }
        if !(r.dragged() || r2.dragged()) {
            self.drag = None;
            return;
        }
        let Some(p) = ui.input(|i| i.pointer.interact_pos()) else { return };
        match self.drag {
            Some(Drag::Move) => {
                self.wipe_at = [((p.x - rect.min.x) / rect.width().max(1.0)).clamp(0.0, 1.0), ((p.y - rect.min.y) / rect.height().max(1.0)).clamp(0.0, 1.0)];
            }
            Some(Drag::Turn) => {
                let v = p - c;
                if v.length() > 8.0 {
                    let d = v.normalized();
                    // normal of the line through the pointer, on the side B was (no flip)
                    let mut n = egui::vec2(-d.y, d.x);
                    if n.dot(wipe_normal(self.wipe_angle)) < 0.0 {
                        n = -n;
                    }
                    let mut a = n.y.atan2(n.x).to_degrees();
                    // snap to the axes and diagonals within 2°
                    for s in [-180.0, -135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0] {
                        if (a - s).abs() < 2.0 {
                            a = s;
                        }
                    }
                    self.wipe_angle = a;
                }
            }
            None => {}
        }
    }

    /// Over the image: wipe line, the names of the versions, the compare bar at the top and the
    /// export capture.
    pub fn overlay(&mut self, ui: &mut egui::Ui, rect: Rect, e: &mut Engine, scene: Option<&Path>, message: &mut String) {
        if !self.on {
            return;
        }
        let ctx = ui.ctx().clone();
        let painter = ui.painter_at(rect);
        let exporting = self.export.is_some();
        let (la, lb) = (self.a_label(&e.graph), self.side_label(&e.graph, &self.b));
        let top = if exporting { rect.min.y + 8.0 } else { rect.min.y + 40.0 };
        let tag = |p: &egui::Painter, at: Pos2, align: egui::Align2, text: &str| {
            let g = p.layout_no_wrap(text.to_string(), egui::FontId::proportional(14.0), Color32::WHITE);
            let r = align.anchor_size(at, g.size());
            p.rect_filled(r.expand(4.0), 3.0, Color32::from_black_alpha(170));
            p.galley(r.min, g, Color32::WHITE);
        };
        let (a_txt, b_txt) = (format!("A · {la}"), format!("B · {lb}"));
        match (self.solo, self.mode) {
            (1, _) => tag(&painter, egui::pos2(rect.min.x + 10.0, top), egui::Align2::LEFT_TOP, &a_txt),
            (2, _) => tag(&painter, egui::pos2(rect.min.x + 10.0, top), egui::Align2::LEFT_TOP, &b_txt),
            (_, WIPE) => {
                let c = self.wipe_centre(rect);
                let d = line_dir(self.wipe_angle);
                if let Some((p0, p1)) = line_in_rect(rect, c, d) {
                    painter.line_segment([p0, p1], Stroke::new(3.0, Color32::from_black_alpha(120)));
                    painter.line_segment([p0, p1], Stroke::new(1.5, Color32::from_gray(235)));
                }
                if !exporting {
                    painter.circle_filled(c, 7.0, Color32::from_gray(235));
                    painter.circle_stroke(c, 7.0, Stroke::new(1.5, Color32::from_black_alpha(160)));
                }
                tag(&painter, egui::pos2(rect.min.x + 10.0, top), egui::Align2::LEFT_TOP, &a_txt);
                tag(&painter, egui::pos2(rect.max.x - 10.0, top), egui::Align2::RIGHT_TOP, &b_txt);
            }
            (_, SIDE_BY_SIDE) => {
                tag(&painter, egui::pos2(rect.min.x + 10.0, top), egui::Align2::LEFT_TOP, &a_txt);
                tag(&painter, egui::pos2(rect.center().x + 10.0, top), egui::Align2::LEFT_TOP, &b_txt);
            }
            (_, BLEND) => {
                let txt = format!("A · {la}  {:.0} %   ·   B · {lb}  {:.0} %", (1.0 - self.blend) * 100.0, self.blend * 100.0);
                tag(&painter, egui::pos2(rect.min.x + 10.0, top), egui::Align2::LEFT_TOP, &txt);
            }
            _ => {
                let txt = fill(t("|A − B| × {}   ({} / {})"), &[&format!("{:.0}", self.diff_gain), &la, &lb]);
                tag(&painter, egui::pos2(rect.min.x + 10.0, top), egui::Align2::LEFT_TOP, &txt);
            }
        }
        if !exporting {
            let mut swap = false;
            self.bar(ui, rect, e, scene, &la, &lb, &mut swap);
            if swap {
                if let Some(m) = self.swap(&mut e.graph) {
                    *message = m;
                }
            }
        }
        self.poll_export(&ctx, rect, message);
    }

    /// The compare bar, at the top of the viewer.
    fn bar(&mut self, ui: &mut egui::Ui, rect: Rect, e: &mut Engine, scene: Option<&Path>, la: &str, lb: &str, swap: &mut bool) {
        let area = Rect::from_min_max(egui::pos2(rect.min.x + 6.0, rect.min.y + 4.0), egui::pos2(rect.max.x - 6.0, rect.min.y + 34.0));
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(area).layout(egui::Layout::left_to_right(egui::Align::Center)));
        let ui = &mut child;
        egui::Frame::new().fill(Color32::from_black_alpha(200)).corner_radius(4.0).inner_margin(egui::Margin::symmetric(6, 3)).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                // A / B: click shows that side full frame, again: back to the comparison
                if ui.selectable_label(self.solo == 1, egui::RichText::new("A").strong()).on_hover_text(t("Show A full frame (click again: back to the comparison)")).clicked() {
                    self.solo = if self.solo == 1 { 0 } else { 1 };
                }
                // A: a version of the Read, or the active viewer input
                if self.has_read {
                    if let Some(s) = self.side_combo(ui, e, "compare_a", la, true) {
                        self.a = s;
                    }
                } else {
                    ui.label(la);
                }
                ui.add_space(6.0);
                if ui.selectable_label(self.solo == 2, egui::RichText::new("B").strong()).on_hover_text(t("Show B full frame (click again: back to the comparison)")).clicked() {
                    self.solo = if self.solo == 2 { 0 } else { 2 };
                }
                if let Some(s) = self.side_combo(ui, e, "compare_b", lb, false) {
                    self.b = s;
                }
                if ui.button("⇄").on_hover_text(fill(t("Swap A and B ({} over the viewer) · {} / {}: the previous or next B"), &[&crate::shortcuts::menu_label(crate::shortcuts::Act::SwapCompare), &crate::shortcuts::menu_label(crate::shortcuts::Act::PrevB), &crate::shortcuts::menu_label(crate::shortcuts::Act::NextB)])).clicked() {
                    *swap = true;
                }
                ui.separator();
                for (m, name) in [(WIPE, t("Wipe")), (SIDE_BY_SIDE, t("Side by side")), (DIFFERENCE, t("Difference")), (BLEND, t("Blend"))] {
                    if ui.selectable_label(self.mode == m && self.solo == 0, name).clicked() {
                        self.mode = m;
                        self.solo = 0;
                    }
                }
                if self.mode == DIFFERENCE {
                    let r = ui.add(egui::Slider::new(&mut self.diff_gain, 1.0..=200.0).logarithmic(true).text(t("gain")));
                    crate::slider_reset(r, ui, &mut self.diff_gain, 10.0).on_hover_text(t("|A − B| is multiplied by this: what changed lights up, the rest stays dark"));
                }
                if self.mode == BLEND {
                    let mut pc = self.blend * 100.0;
                    let r = ui.add(egui::Slider::new(&mut pc, 0.0..=100.0).suffix(" % B"));
                    crate::slider_reset(r, ui, &mut pc, 50.0).on_hover_text(t("Share of B in the blend (0 %: A only)."));
                    self.blend = pc / 100.0;
                }
                ui.separator();
                if ui.button(t("Export comparison…")).on_hover_text(t("PNG of the viewer as shown, version names burnt in")).clicked() {
                    let dir = scene.and_then(Path::parent).map(Path::to_path_buf);
                    let name = format!("compare_{}_{}.png", file_safe(la), file_safe(lb));
                    let mut d = rfd::FileDialog::new().add_filter("PNG", &["png"]).set_file_name(&name);
                    if let Some(dir) = &dir {
                        d = d.set_directory(dir);
                    }
                    if let Some(p) = d.save_file() {
                        self.export_to(p);
                    }
                }
                if ui.button("×").on_hover_text(t("End the comparison")).clicked() {
                    self.stop();
                }
            });
        });
    }

    /// Dropdown of a side: the versions, and for B the viewer inputs and another file.
    fn side_combo(&mut self, ui: &mut egui::Ui, e: &Engine, id: &str, label: &str, is_a: bool) -> Option<Side> {
        let cur = if is_a { self.a.clone() } else { self.b.clone() };
        let mut out = None;
        egui::ComboBox::from_id_salt(id).selected_text(label).width(110.0).icon(crate::combo::chevron).show_ui(ui, |ui| {
            for v in &self.versions {
                let s = Side::File(v.path.clone());
                if ui.selectable_label(cur == s, &v.label).on_hover_text(&v.path).clicked() {
                    out = Some(s);
                }
            }
            if let Side::File(p) = &cur {
                if !self.versions.iter().any(|v| same_path(&v.path, p)) {
                    let _ = ui.selectable_label(true, versions::label_for(p)).on_hover_text(p.as_str());
                }
            }
            if !is_a {
                ui.separator();
                for k in 0..adam_engine::VIEWER_INPUTS {
                    let Some(n) = e.graph.viewer[k].and_then(|n| e.graph.get(n)) else { continue };
                    if ui.selectable_label(cur == Side::Input(k), fill(t("Viewer input {}: {}"), &[&(k + 1), &n.name])).clicked() {
                        out = Some(Side::Input(k));
                    }
                }
                if ui.button(t("Other file…")).clicked() {
                    out = ask_file().map(Side::File);
                }
            }
        });
        out
    }

    /// Writes the comparison view to `path` (PNG) on the next frames.
    pub fn export_to(&mut self, path: PathBuf) {
        if self.on {
            self.export = Some((path, false));
        }
    }

    /// Export: the bar and handles hidden, the window captured, the viewer cut out of it.
    fn poll_export(&mut self, ctx: &egui::Context, rect: Rect, message: &mut String) {
        let Some((path, asked)) = self.export.clone() else { return };
        if !asked {
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::new(ExportShot)));
            self.export = Some((path, true));
            ctx.request_repaint();
            return;
        }
        let shot = ctx.input(|i| {
            i.raw.events.iter().find_map(|ev| match ev {
                egui::Event::Screenshot { image, user_data, .. } if user_data.data.as_ref().is_some_and(|d| d.is::<ExportShot>()) => Some(image.clone()),
                _ => None,
            })
        });
        let Some(img) = shot else {
            ctx.request_repaint();
            return;
        };
        let part = img.region(&rect, Some(ctx.pixels_per_point()));
        *message = match write_png(&path, &part) {
            Ok(()) => fill(t("Comparison exported: {}"), &[&path.display()]),
            Err(err) => fill(t("{}: {}"), &[&path.display(), &err]),
        };
        self.export = None;
    }

    /// The assistant's view of the comparison (tool viewer_settings).
    pub fn to_json(&self, g: &adam_engine::Graph) -> serde_json::Value {
        let mode = if self.on { COMPARE_KEYS[self.mode.min(BLEND) as usize] } else { "off" };
        let b = match &self.b {
            Side::Input(k) if self.on => serde_json::json!(k + 1),
            _ => serde_json::Value::Null,
        };
        serde_json::json!({
            "compare": mode,
            "b_input": b,
            "compared": if self.on { serde_json::json!([self.a_label(g), self.side_label(g, &self.b)]) } else { serde_json::Value::Null },
            "wipe_position": self.wipe_at,
            "wipe_angle": self.wipe_angle,
            "difference_gain": self.diff_gain,
            "blend": self.blend,
        })
    }

    /// Applies the assistant's comparison arguments: `compare` (a mode or "off"; on, it compares
    /// with viewer input `b_input` when given, else like the C key), and the mode's settings.
    pub fn apply_json(&mut self, a: &serde_json::Value, e: &mut Engine, selected: Option<usize>) -> Result<(), String> {
        let num = |k: &str| a.get(k).and_then(serde_json::Value::as_f64).map(|v| v as f32);
        let b_input = match a.get("b_input").and_then(serde_json::Value::as_u64) {
            Some(k) if (1..=adam_engine::VIEWER_INPUTS as u64).contains(&k) => Some(k as usize - 1),
            Some(_) => return Err("b_input: a viewer input from 1 to 9".into()),
            None => None,
        };
        if let Some(s) = a.get("compare").and_then(serde_json::Value::as_str) {
            let m = COMPARE_KEYS.iter().position(|k| *k == s).ok_or_else(|| format!("unknown compare mode “{s}” ({})", COMPARE_KEYS.join(", ")))? as u32;
            if m == 0 {
                self.stop();
            } else {
                if let Some(k) = b_input {
                    if self.start_inputs(&e.graph, k).is_none() {
                        return Err(format!("viewer input {} is empty", k + 1));
                    }
                } else if !self.on {
                    let msg = self.toggle(e, selected);
                    if !self.on {
                        return Err(msg.unwrap_or_default());
                    }
                }
                self.mode = m;
                self.solo = 0;
            }
        } else if let (Some(k), true) = (b_input, self.on) {
            if self.start_inputs(&e.graph, k).is_none() {
                return Err(format!("viewer input {} is empty", k + 1));
            }
        }
        if let Some(p) = a.get("wipe_position").and_then(serde_json::Value::as_array) {
            let f = |i: usize| p.get(i).and_then(serde_json::Value::as_f64).map(|v| (v as f32).clamp(0.0, 1.0));
            if let (Some(x), Some(y)) = (f(0), f(1)) {
                self.wipe_at = [x, y];
            }
        }
        if let Some(v) = num("wipe_angle") {
            self.wipe_angle = v;
        }
        if let Some(v) = num("difference_gain") {
            self.diff_gain = v.clamp(1.0, 1000.0);
        }
        if let Some(v) = num("blend") {
            self.blend = v.clamp(0.0, 1.0);
        }
        Ok(())
    }

    /// Test hook: GEAR_COMP_COMPARE="<version label | input:N>,<wipe | side | diff>[,<wipe x 0-1>[,<angle>]]"
    /// starts a comparison on the selected Read (or the first Read) after 3 s;
    /// GEAR_COMP_COMPARE_EXPORT=<png> exports it at GEAR_COMP_COMPARE_EXPORT_AT seconds (10 by default).
    pub fn test_hook(&mut self, ctx: &egui::Context, e: &mut Engine, selected: Option<usize>) -> Option<String> {
        use std::sync::atomic::{AtomicBool, Ordering};
        static STARTED: AtomicBool = AtomicBool::new(false);
        static EXPORTED: AtomicBool = AtomicBool::new(false);
        let spec = std::env::var("GEAR_COMP_COMPARE").ok()?;
        let now = ctx.input(|i| i.time);
        if now > 3.0 && !STARTED.swap(true, Ordering::SeqCst) {
            let is_read = |i: usize| matches!(e.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. }));
            let read = selected.filter(|&i| is_read(i)).or_else(|| e.graph.ids().find(|&i| is_read(i)))?;
            let f: Vec<&str> = spec.split(',').map(str::trim).collect();
            let pick = match f.first().copied().unwrap_or("") {
                s if s.starts_with("input:") => Pick::Input(s[6..].parse::<usize>().ok()?.saturating_sub(1)),
                s => Pick::File(versions_cached(&read_path(e, read)?).into_iter().find(|v| v.label.eq_ignore_ascii_case(s))?.path),
            };
            let msg = self.start(e, read, pick);
            self.mode = match f.get(1).copied() {
                Some("side") => SIDE_BY_SIDE,
                Some("diff") => DIFFERENCE,
                Some("blend") => BLEND,
                _ => WIPE,
            };
            if let Some(x) = f.get(2).and_then(|v| v.parse().ok()) {
                self.wipe_at[0] = x;
            }
            if let Some(a) = f.get(3).and_then(|v| v.parse().ok()) {
                self.wipe_angle = a;
            }
            note!("compare: {msg:?}, versions {:?}", self.versions.iter().map(|v| &v.label).collect::<Vec<_>>());
            return msg;
        }
        let at: f64 = std::env::var("GEAR_COMP_COMPARE_EXPORT_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(10.0);
        if let Some(p) = std::env::var_os("GEAR_COMP_COMPARE_EXPORT") {
            if now > at && !EXPORTED.swap(true, Ordering::SeqCst) {
                self.export_to(PathBuf::from(p));
            }
        }
        if !STARTED.load(Ordering::SeqCst) || (std::env::var_os("GEAR_COMP_COMPARE_EXPORT").is_some() && !EXPORTED.load(Ordering::SeqCst)) {
            ctx.request_repaint();
        }
        None
    }
}

/// The entry `dir` steps after `cur` in `list` (round it), or its first / last one when `cur` is
/// not in it; None for an empty list.
fn step_in<T: Clone>(list: &[T], cur: &T, dir: i32, same: impl Fn(&T, &T) -> bool) -> Option<T> {
    if list.is_empty() {
        return None;
    }
    let n = list.len() as i32;
    let k = match list.iter().position(|x| same(x, cur)) {
        Some(i) => (i as i32 + dir).rem_euclid(n),
        None if dir < 0 => n - 1,
        None => 0,
    };
    Some(list[k as usize].clone())
}

/// Unit normal of a wipe line at `angle_deg` (B on its side).
fn wipe_normal(angle_deg: f32) -> Vec2 {
    let a = angle_deg.to_radians();
    egui::vec2(a.cos(), a.sin())
}

/// Direction of the wipe line itself.
fn line_dir(angle_deg: f32) -> Vec2 {
    let n = wipe_normal(angle_deg);
    egui::vec2(-n.y, n.x)
}

/// The part of the line through `p` along `dir` inside `r`.
fn line_in_rect(r: Rect, p: Pos2, dir: Vec2) -> Option<(Pos2, Pos2)> {
    let (mut t0, mut t1) = (f32::NEG_INFINITY, f32::INFINITY);
    for (pc, d, lo, hi) in [(p.x, dir.x, r.min.x, r.max.x), (p.y, dir.y, r.min.y, r.max.y)] {
        if d.abs() < 1e-6 {
            if pc < lo || pc > hi {
                return None;
            }
        } else {
            let (a, b) = ((lo - pc) / d, (hi - pc) / d);
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
    }
    (t0 <= t1).then(|| (p + dir * t0, p + dir * t1))
}

/// A label as part of a file name.
fn file_safe(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect()
}

fn write_png(path: &Path, img: &egui::ColorImage) -> anyhow::Result<()> {
    let (w, h) = (img.size[0] as u32, img.size[1] as u32);
    // opaque: the viewer is (the capture's alpha is not meaningful)
    let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| [c.r(), c.g(), c.b(), 255]).collect();
    let f = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wipe_geometry() {
        let n = wipe_normal(0.0);
        assert!((n.x - 1.0).abs() < 1e-6 && n.y.abs() < 1e-6);
        let d = line_dir(0.0);
        assert!(d.x.abs() < 1e-6);
        let r = Rect::from_min_size(Pos2::ZERO, egui::vec2(100.0, 50.0));
        let (a, b) = line_in_rect(r, egui::pos2(30.0, 25.0), d).unwrap();
        assert!((a.x - 30.0).abs() < 1e-4 && (b.x - 30.0).abs() < 1e-4);
        assert!((a.y - b.y).abs() > 49.0);
        assert_eq!(file_safe("v05 (a.exr)"), "v05__a_exr_");
    }

    #[test]
    fn viewer_inputs_compare() {
        let mut g = adam_engine::Graph::default();
        let a = g.add("A", NodeKind::Dot, vec![], [0.0, 0.0]);
        let b = g.add("B", NodeKind::Dot, vec![], [0.0, 0.0]);
        g.viewer[0] = Some(a);
        g.viewer[2] = Some(b);
        g.viewer_active = 0;
        // B on the first other input in use, A the active one
        assert_eq!(Compare::other_input(&g), Some(2));
        let mut c = Compare::default();
        assert!(c.start_inputs(&g, 1).is_none(), "an empty input is not a B");
        assert!(c.start_inputs(&g, 2).is_some());
        assert!(c.on && !c.has_read);
        assert_eq!(c.b_input_node(&g), Some(b));
        assert_eq!(c.a_label(&g), fill(t("input {}: {}"), &[&1, &"A"]));
        c.stop();
        assert_eq!(c.b_input_node(&g), None);
        g.viewer[2] = None;
        assert_eq!(Compare::other_input(&g), None);
    }

    /// Enter swaps A and B: the two viewer inputs change places (B's becomes the active one);
    /// Shift+↑ / ↓ takes B round the other inputs in use, A's left out.
    #[test]
    fn swap_and_step_b() {
        let mut g = adam_engine::Graph::default();
        let a = g.add("A", NodeKind::Dot, vec![], [0.0, 0.0]);
        let b = g.add("B", NodeKind::Dot, vec![], [0.0, 0.0]);
        let c = g.add("C", NodeKind::Dot, vec![], [0.0, 0.0]);
        g.viewer = [None; adam_engine::VIEWER_INPUTS];
        g.viewer[..4].copy_from_slice(&[Some(a), Some(b), None, Some(c)]);
        g.viewer_active = 0;
        let mut cmp = Compare::default();
        assert!(cmp.swap(&mut g).is_none(), "nothing compared: nothing to swap");
        cmp.start_inputs(&g, 1).unwrap();
        assert!(cmp.swap(&mut g).is_some());
        assert_eq!(g.viewer_active, 1);
        assert_eq!(cmp.b_input_node(&g), Some(a));
        // B round the inputs in use other than A's (0 and 3), both ways
        assert!(cmp.step_b(&g, 1).is_some());
        assert_eq!(cmp.b_input_node(&g), Some(c));
        assert!(cmp.step_b(&g, 1).is_some());
        assert_eq!(cmp.b_input_node(&g), Some(a));
        assert!(cmp.step_b(&g, -1).is_some());
        assert_eq!(cmp.b_input_node(&g), Some(c));
        // versions: A's own file is never B
        let mut v = Compare { on: true, has_read: true, a: Side::File("s_v2.exr".into()), b: Side::File("s_v1.exr".into()), ..Default::default() };
        v.versions = ["s_v1.exr", "s_v2.exr", "s_v3.exr"].iter().enumerate().map(|(k, p)| Version { num: k as u32 + 1, label: format!("v{}", k + 1), path: p.to_string() }).collect();
        v.step_b(&g, 1);
        assert_eq!(v.b, Side::File("s_v3.exr".into()));
        v.step_b(&g, 1);
        assert_eq!(v.b, Side::File("s_v1.exr".into()));
        v.swap(&mut g);
        assert_eq!((v.a.clone(), v.b.clone()), (Side::File("s_v1.exr".into()), Side::File("s_v2.exr".into())));
        assert_eq!(step_in::<u8>(&[], &1, 1, |a, b| a == b), None);
        assert_eq!(step_in(&[4, 5], &9, -1, |a, b| a == b), Some(5));
    }

    #[test]
    fn side_by_side_point() {
        let c = Compare { on: true, mode: SIDE_BY_SIDE, ..Default::default() };
        let r = Rect::from_min_size(Pos2::ZERO, egui::vec2(200.0, 100.0));
        // the middle of each half shows the middle of the view
        assert_eq!(c.image_point(r, egui::pos2(50.0, 10.0)).x, 100.0);
        assert_eq!(c.image_point(r, egui::pos2(150.0, 10.0)).x, 100.0);
    }
}
