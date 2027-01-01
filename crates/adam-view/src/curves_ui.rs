//! Curve editor: on the left the animated
//! settings of the selected nodes, on the right the curves (frames on the x axis, values on the
//! y axis). Keys: click (Shift: add), selection box, drag (snapped to frames),
//! Delete; tangent handles on selected keys (Alt: broken tangent);
//! Ctrl + click on a curve: new key; right click: segment shape, copy and paste.
//!
//! View: F frames the selected keys (all without a selection); a middle click fits every curve;
//! a box drawn with the middle button is zoomed into; Alt + drag (left or middle button) pans;
//! wheel: zoom (Shift: time, Ctrl: values).
//!
//! Keys over the editor (`handle_curve_keys`): R Catmull-Rom, Ctrl+A every key of every curve shown,
//! Ctrl+C / Ctrl+X / Ctrl+V copy, cut and paste keys; Ctrl+Shift+C, Ctrl+E and Ctrl+L copy the
//! picked setting's curve, expression or link, which Ctrl+V pastes on another setting (anim_copy.rs).
//!
//! Gestures: hold Ctrl+Shift and the points hide, to grab the selection box where they cover it;
//! Alt+Shift+drag moves one point out of a selection; Ctrl+Alt+Shift+drag sketches keys on a curve.

use crate::anim_copy::{self, Clip};
use crate::gutter::Gutter;
use crate::i18n::{fill, t, t_dyn};
use crate::shortcuts::{self as keys, Act};
use adam_engine::{Curve, Engine, Interp};
use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use std::collections::HashSet;

const COLORS: [Color32; 8] = [
    Color32::from_rgb(240, 90, 90),
    Color32::from_rgb(110, 220, 110),
    Color32::from_rgb(100, 150, 255),
    Color32::from_rgb(240, 200, 80),
    Color32::from_rgb(220, 120, 230),
    Color32::from_rgb(90, 210, 220),
    Color32::from_rgb(250, 150, 80),
    Color32::from_rgb(200, 200, 200),
];
const RULER: f32 = 18.0;
const LIST_W: f32 = 190.0;
const HANDLE: f32 = 40.0;

/// The segment shapes offered wherever keys are edited (curve editor, Dope Sheet, knob menu).
pub const INTERPS: [(&str, Interp); 5] = [("Bézier", Interp::Bezier), ("Linear", Interp::Linear), ("Constant", Interp::Constant), ("Ease", Interp::Ease), ("Catmull-Rom", Interp::CatmullRom)];

/// A key: (node, setting path, key index).
type KeyRef = (usize, String, usize);
/// A curve: (node, setting path).
type CurveRef = (usize, String);

enum Drag {
    Keys { start: Pos2, orig: Vec<(KeyRef, f32, f32)> },
    Tangent { key: KeyRef, side: i8, broken: bool },
    Box { start: Pos2 },
    Scrub,
    /// Selection box: dragged edge (0 left, 1 right, 2 bottom, 3 top), pivot (opposite edge).
    Scale { edge: u8, start: Pos2, pivot: f32, orig: Vec<(KeyRef, f32, f32)> },
    /// Middle button: the box to zoom into (a click without moving fits everything).
    Zoom { start: Pos2 },
    /// Alt + drag: the view follows the pointer.
    Pan,
    /// Ctrl+Alt+Shift + drag: keys drawn on a curve, from the curve as it was at the press and the
    /// stroke's points (frame, value).
    Sketch { target: CurveRef, orig: Curve, pts: Vec<(f32, f32)> },
}

/// The editor's view: frame at the left edge, frames per point; value at the bottom edge, values
/// per point.
#[derive(Clone, Copy)]
struct View {
    x0: f32,
    sx: f32,
    y0: f32,
    sy: f32,
}

impl View {
    fn to_screen(&self, r: Rect, f: f32, v: f32) -> Pos2 {
        Pos2::new(r.left() + (f - self.x0) / self.sx, r.bottom() - (v - self.y0) / self.sy)
    }

    fn to_world(&self, r: Rect, p: Pos2) -> (f32, f32) {
        (self.x0 + (p.x - r.left()) * self.sx, self.y0 + (r.bottom() - p.y) * self.sy)
    }

    /// The view showing the screen box `b` of area `r` (zoom into a box).
    fn zoomed(&self, r: Rect, b: Rect) -> View {
        let (f0, v0) = self.to_world(r, b.left_bottom());
        let (f1, v1) = self.to_world(r, b.right_top());
        View { x0: f0, sx: (f1 - f0) / r.width().max(1.0), y0: v0, sy: (v1 - v0) / r.height().max(1.0) }
    }
}

/// What the keyboard asked of the editor this frame (`handle_curve_keys`).
#[derive(Default, Debug, PartialEq)]
struct Ops {
    frame: bool,
    delete: bool,
    select_all: bool,
    copy_keys: bool,
    cut: bool,
    copy_curve: bool,
    copy_expr: bool,
    copy_link: bool,
    paste: bool,
    interp: Option<Interp>,
}

/// The editor's keys, mouse over it and no text being typed (shortcuts.rs, Curve editor):
/// F, Delete, R, Ctrl+A, Ctrl+E, Ctrl+L. Ctrl+C, Ctrl+Shift+C, Ctrl+X and Ctrl+V reach egui as
/// Copy, Cut and Paste events, the key itself not reported.
fn handle_curve_keys(i: &egui::InputState) -> Ops {
    let m = i.modifiers;
    let ctrl = m.command && !m.alt && !m.shift;
    let copy = i.events.iter().any(|e| matches!(e, egui::Event::Copy)) || (m.command && i.key_pressed(egui::Key::C));
    Ops {
        frame: keys::pressed(i, Act::FrameCurves),
        delete: keys::pressed(i, Act::DeleteKeys),
        select_all: keys::pressed(i, Act::SelectAllKeys),
        copy_keys: copy && !m.shift,
        copy_curve: copy && m.shift,
        cut: i.events.iter().any(|e| matches!(e, egui::Event::Cut)) || (ctrl && i.key_pressed(egui::Key::X)),
        paste: i.events.iter().any(|e| matches!(e, egui::Event::Paste(_))) || (ctrl && i.key_pressed(egui::Key::V)),
        copy_expr: keys::pressed(i, Act::CopyExpression),
        copy_link: keys::pressed(i, Act::CopyLink),
        interp: keys::pressed(i, Act::CatmullRom).then_some(Interp::CatmullRom),
    }
}

/// A curve as sketched: the keys of `orig` outside the frames the stroke `pts` (frame, value)
/// covers, and one key on each whole frame it covers, at the stroke's value there (where it
/// passed twice, its last passage).
pub fn sketched(orig: &Curve, pts: &[(f32, f32)]) -> Curve {
    let (lo, hi) = pts.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.0), b.max(p.0)));
    if pts.is_empty() || !lo.is_finite() || !hi.is_finite() {
        return orig.clone();
    }
    let (lo, hi) = (lo.round() as i64, hi.round() as i64);
    let mut c = orig.clone();
    c.keys.retain(|k| (k.frame.round() as i64) < lo || (k.frame.round() as i64) > hi);
    for f in lo..=hi {
        let ff = f as f32;
        // the last stretch of the stroke over this frame (a single point: its own value)
        let mut v = None;
        for w in pts.windows(2) {
            let ((f0, v0), (f1, v1)) = (w[0], w[1]);
            let (a, b) = (f0.min(f1), f0.max(f1));
            if ff >= a.round() - 0.5 && ff <= b.round() + 0.5 {
                let t = if (f1 - f0).abs() < 1e-6 { 1.0 } else { ((ff - f0) / (f1 - f0)).clamp(0.0, 1.0) };
                v = Some(v0 + (v1 - v0) * t);
            }
        }
        let v = v.unwrap_or(pts[0].1);
        c.set_key(ff, v);
    }
    c
}

pub struct CurveEditor {
    view: View,
    fitted: bool,
    /// The next framing takes every curve, whatever the selection (middle click).
    fit_all: bool,
    sel: HashSet<KeyRef>,
    hidden: HashSet<CurveRef>,
    /// Curves picked in the list (or by a click on them): what Ctrl+Shift+C, Ctrl+E, Ctrl+L copy
    /// and Ctrl+V pastes on.
    picked: HashSet<CurveRef>,
    drag: Option<Drag>,
    /// The last copy or paste said (text, whether it failed).
    note: Option<(String, bool)>,
    /// The scene changed without a key press or a mouse release (a paste or a cut arrive as
    /// events): the history takes a step.
    pub acted: bool,
}

impl Default for CurveEditor {
    fn default() -> Self {
        CurveEditor {
            view: View { x0: 0.0, sx: 0.2, y0: -0.1, sy: 0.01 },
            fitted: false,
            fit_all: false,
            sel: HashSet::new(),
            hidden: HashSet::new(),
            picked: HashSet::new(),
            drag: None,
            note: None,
            acted: false,
        }
    }
}

/// "Round" step (1, 2, 5 × 10ⁿ) of at least `min` units.
pub(crate) fn nice_step(min: f32) -> f32 {
    let p = 10f32.powf(min.max(1e-9).log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if p * m >= min {
            return p * m;
        }
    }
    p * 10.0
}

/// The name a node's panel gives to its numbered setting `i` (the nodes whose settings are a
/// list of numbers: Blur, Merge and the first Grade).
fn param_name(kind: &adam_engine::NodeKind, i: usize) -> Option<&'static str> {
    let names: &[&str] = match kind {
        adam_engine::NodeKind::Blur => &["size"],
        adam_engine::NodeKind::Merge => &["operation", "mix"],
        adam_engine::NodeKind::Grade => &["blackpoint", "whitepoint", "lift", "gain", "multiply", "offset", "gamma", "mix"],
        _ => &[],
    };
    names.get(i).copied()
}

/// Readable name of a path: "amount", "center [0]", "p3".
fn short_name(path: &str) -> String {
    let parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    match parts.as_slice() {
        ["params", i] => format!("p{i}"),
        [.., a, i] if i.parse::<usize>().is_ok() => format!("{a} [{i}]"),
        [.., a] => a.to_string(),
        _ => path.to_string(),
    }
}

/// The name a setting is listed under (curve editor, Dope Sheet): a numbered setting under the
/// name its panel gives it (« size », not « p0 »).
pub(crate) fn setting_label(kind: &adam_engine::NodeKind, path: &str) -> String {
    let numbered = path.strip_prefix("/params/").and_then(|i| i.parse::<usize>().ok()).and_then(|i| param_name(kind, i));
    numbered.map_or_else(|| short_name(path), t_dyn)
}

/// Text of the long help (hover on the editor's hint).
const HELP: &str = "F: frame the selected keys (all without a selection) · middle click: fit everything · middle-drag: zoom into a box · Alt+drag: pan\nR: Catmull-Rom · Ctrl+A: select every key · Ctrl+C / Ctrl+X / Ctrl+V: copy / cut / paste keys\nCtrl+Shift+C: copy the curve · Ctrl+E: copy the expression · Ctrl+L: copy the link · then Ctrl+V on another setting\nHold Ctrl+Shift: points hidden, to grab the selection box · Alt+Shift+drag: one point out of the selection · Ctrl+Alt+Shift+drag: sketch keys on a curve";

impl CurveEditor {
    /// Frames the given keys (all if empty).
    fn frame(&mut self, r: Rect, pts: &[(f32, f32)], range: (i32, i32)) {
        let (mut f0, mut f1, mut v0, mut v1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for &(f, v) in pts {
            f0 = f0.min(f);
            f1 = f1.max(f);
            v0 = v0.min(v);
            v1 = v1.max(v);
        }
        if pts.is_empty() {
            (f0, f1, v0, v1) = (range.0 as f32, range.1 as f32, 0.0, 1.0);
        }
        if f1 - f0 < 1.0 {
            f0 -= 5.0;
            f1 += 5.0;
        }
        if v1 - v0 < 1e-3 {
            v0 -= 0.5;
            v1 += 0.5;
        }
        let (mf, mv) = ((f1 - f0) * 0.08, (v1 - v0) * 0.12);
        self.view.sx = (f1 - f0 + 2.0 * mf) / r.width().max(10.0);
        self.view.sy = (v1 - v0 + 2.0 * mv) / r.height().max(10.0);
        self.view.x0 = f0 - mf;
        self.view.y0 = v0 - mv;
        self.fitted = true;
        self.fit_all = false;
    }

    /// The settings a copy of a whole setting reads, or a paste writes: those picked in the list,
    /// else those whose keys are selected, else the only one shown.
    fn setting_targets(&self, visible: &[CurveRef]) -> Vec<CurveRef> {
        let mut v: Vec<CurveRef> = visible.iter().filter(|c| self.picked.contains(*c)).cloned().collect();
        if v.is_empty() {
            v = visible.iter().filter(|c| self.sel.iter().any(|(n, p, _)| (*n, p) == (c.0, &c.1))).cloned().collect();
        }
        if v.is_empty() && visible.len() == 1 {
            v = visible.to_vec();
        }
        v
    }

    /// Copies (Ctrl+Shift+C: 0 curve, Ctrl+E: 1 expression, Ctrl+L: 2 link) the first target
    /// setting, saying what it did.
    fn copy_setting(&mut self, ctx: &egui::Context, engine: &Engine, visible: &[CurveRef], what: u8) {
        let Some((id, p)) = self.setting_targets(visible).into_iter().next() else {
            self.note = Some((t("Pick a curve in the list first.").to_string(), true));
            return;
        };
        let g = &engine.graph;
        let name = adam_engine::knob_expr::knob_name(g, id, &p);
        let ok = match what {
            0 => anim_copy::copy_curve(g, id, &p),
            1 => anim_copy::copy_expr(g, id, &p),
            _ => anim_copy::copy_link(g, id, &p),
        };
        self.note = Some(match (ok, what) {
            (true, 0) => (fill(t("Curve of {} copied"), &[&name]), false),
            (true, 1) => (fill(t("Expression of {} copied"), &[&name]), false),
            (true, _) => (fill(t("Link to {} copied"), &[&name]), false),
            (false, 1) => (fill(t("{} has no expression"), &[&name]), true),
            (false, _) => (fill(t("{} has no animation"), &[&name]), true),
        });
        if let Some(c) = anim_copy::get().filter(|_| ok) {
            ctx.copy_text(anim_copy::text(&c));
        }
    }

    /// Ctrl+V: copied keys at the current frame, or the copied curve, expression or link on every
    /// target setting.
    fn paste(&mut self, engine: &mut Engine, visible: &[CurveRef], frame: i32) {
        match anim_copy::get() {
            None => self.note = Some((t("Nothing to paste: copy keys, a curve (Ctrl+Shift+C), an expression (Ctrl+E) or a link (Ctrl+L) first.").to_string(), true)),
            Some(Clip::Keys(keys)) => {
                let picked: Vec<CurveRef> = visible.iter().filter(|c| self.picked.contains(*c)).cloned().collect();
                let targets = if picked.is_empty() { visible.to_vec() } else { picked };
                let n = anim_copy::paste_keys(&mut engine.graph, &keys, frame as f32, &targets);
                self.note = Some((fill(t("{} keys pasted"), &[&n]), n == 0));
                self.acted = true;
            }
            Some(_) => {
                let targets = self.setting_targets(visible);
                if targets.is_empty() {
                    self.note = Some((t("Pick a curve in the list first.").to_string(), true));
                    return;
                }
                let mut errors = Vec::new();
                for (id, p) in &targets {
                    if let Err(e) = anim_copy::paste_setting(&mut engine.graph, *id, p, frame as f32) {
                        errors.push(format!("{}: {}", adam_engine::knob_expr::knob_name(&engine.graph, *id, p), t_dyn(&e)));
                    }
                }
                self.note = Some(if errors.is_empty() { (fill(t("Pasted on {} settings"), &[&targets.len()]), false) } else { (errors.join(" · "), true) });
                self.acted = true;
            }
        }
    }

    /// Draws the editor; returns the requested frame (click in the ruler).
    pub fn ui(&mut self, ui: &mut egui::Ui, engine: &mut Engine, nodes: &[usize], frame: i32, range: (i32, i32)) -> Option<i32> {
        let mut goto = None;
        // animated settings of the selected nodes
        let mut chans: Vec<(usize, String, String)> = Vec::new();
        for &id in nodes {
            if let Some(n) = engine.graph.get(id) {
                for (p, c) in &n.anim {
                    let name = format!("{} › {}", n.name, setting_label(&n.kind, p));
                    chans.push((id, p.clone(), if c.has_expr() { fill(t("{} (expression)"), &[&name]) } else { name }));
                }
            }
        }
        self.sel.retain(|(n, p, k)| engine.graph.get(*n).and_then(|x| x.anim.get(p)).is_some_and(|c| *k < c.keys.len()));
        self.picked.retain(|(n, p)| chans.iter().any(|(i, q, _)| i == n && q == p));
        let visible: Vec<CurveRef> = chans.iter().filter(|(id, p, _)| !self.hidden.contains(&(*id, p.clone()))).map(|(id, p, _)| (*id, p.clone())).collect();

        // --- top bar: shape of the selected keys
        let mut ops = Ops::default();
        let mut flat = false;
        let mut auto = false;
        ui.horizontal(|ui| {
            for (name, it) in INTERPS {
                if ui.add_enabled(!self.sel.is_empty(), egui::Button::new(t(name))).clicked() {
                    ops.interp = Some(it);
                }
            }
            ui.separator();
            if crate::guide_ui::button_enabled(ui, !self.sel.is_empty(), "Auto tangents").clicked() {
                auto = true;
            }
            if crate::guide_ui::button_enabled(ui, !self.sel.is_empty(), "Flat tangents").clicked() {
                flat = true;
            }
            ui.separator();
            let label = keys::with_key(t("Frame ({})"), Act::FrameCurves);
            let r = ui.button(&label);
            crate::guide_ui::mark_response(ui, &label, &r);
            if r.clicked() {
                self.fitted = false;
            }
            match &self.note {
                Some((text, true)) => ui.colored_label(crate::theme::error(), text.as_str()),
                Some((text, false)) => ui.weak(text.as_str()),
                None => ui.weak(t("Alt+click on a parameter label: key · Ctrl+C / Ctrl+V: copy / paste keys")),
            }
            .on_hover_text(t(HELP));
        });

        let full = ui.available_rect_before_wrap();
        // --- settings list: the box shows / hides a curve, its name picks it
        let list = Rect::from_min_size(full.min, Vec2::new(LIST_W.min(full.width() * 0.4), full.height()));
        let area = Rect::from_min_max(Pos2::new(list.right() + 4.0, full.top()), full.max);
        ui.allocate_rect(full, Sense::hover());
        let mut list_ui = ui.new_child(egui::UiBuilder::new().max_rect(list.shrink(4.0)));
        let mut list_ops = Ops::default();
        egui::ScrollArea::vertical().id_salt("curve_list").show_gutter(&mut list_ui, |ui| {
            if chans.is_empty() {
                ui.weak(t("No animated parameter on the selected nodes."));
            }
            for (k, (id, p, name)) in chans.iter().enumerate() {
                let key = (*id, p.clone());
                let mut on = !self.hidden.contains(&key);
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                    ui.painter().rect_filled(r, 2.0, COLORS[k % COLORS.len()]);
                    if ui.checkbox(&mut on, "").changed() {
                        if on {
                            self.hidden.remove(&key);
                        } else {
                            self.hidden.insert(key.clone());
                        }
                    }
                    let picked = self.picked.contains(&key);
                    let r = ui.selectable_label(picked, name.as_str());
                    if r.clicked() {
                        let m = ui.input(|i| i.modifiers);
                        if m.shift || m.command {
                            if !self.picked.remove(&key) {
                                self.picked.insert(key.clone());
                            }
                        } else {
                            self.picked = HashSet::from([key.clone()]);
                        }
                    }
                    if r.secondary_clicked() && !picked {
                        self.picked = HashSet::from([key.clone()]);
                    }
                    r.context_menu(|ui| setting_menu(ui, &mut list_ops));
                });
            }
        });
        let painter = ui.painter_at(area);
        painter.rect_filled(area, 0.0, Color32::from_rgb(30, 30, 33));
        let graph = Rect::from_min_max(Pos2::new(area.left(), area.top() + RULER), area.max);
        let all_pts: Vec<(f32, f32)> = visible.iter().filter_map(|(id, p)| engine.graph.get(*id).and_then(|n| n.anim.get(p))).flat_map(|c| c.keys.iter().map(|k| (k.frame, k.value))).collect();
        // curves given by an expression: sampled (knob_expr::Sampler), dashed
        let mut sampler = adam_engine::knob_expr::Sampler::new(&engine.graph);
        let mut all_pts = all_pts;
        if !self.fitted {
            let step = ((range.1 - range.0) / 64).max(1) as usize;
            for (id, p) in &visible {
                if engine.graph.get(*id).and_then(|n| n.anim.get(p)).is_some_and(|c| c.has_expr()) {
                    all_pts.extend((range.0..=range.1).step_by(step).filter_map(|f| sampler.value(*id, p, f as f32).map(|v| (f as f32, v))));
                }
            }
        }
        if !self.fitted {
            let sel_pts: Vec<(f32, f32)> = self
                .sel
                .iter()
                .filter_map(|(n, p, k)| engine.graph.get(*n).and_then(|x| x.anim.get(p)).and_then(|c| c.keys.get(*k)).map(|k| (k.frame, k.value)))
                .collect();
            let pts = if sel_pts.is_empty() || self.fit_all { all_pts.clone() } else { sel_pts };
            self.frame(graph, &pts, range);
        }
        let view = self.view;

        // --- ruler (top band: click = frame), grid and ticks
        painter.rect_filled(Rect::from_min_max(area.min, Pos2::new(area.right(), graph.top())), 0.0, Color32::from_rgb(38, 38, 42));
        let fstep = nice_step(70.0 * view.sx).max(1.0);
        let vstep = nice_step(40.0 * view.sy);
        let grid = Stroke::new(1.0, Color32::from_gray(44));
        let font = egui::FontId::proportional(10.0);
        let (fa, _) = view.to_world(graph, graph.left_top());
        let (fb, _) = view.to_world(graph, graph.right_top());
        let mut f = (fa / fstep).floor() * fstep;
        while f <= fb {
            let x = view.to_screen(graph, f, 0.0).x;
            painter.line_segment([Pos2::new(x, graph.top()), Pos2::new(x, graph.bottom())], grid);
            painter.text(Pos2::new(x + 2.0, area.top() + 2.0), egui::Align2::LEFT_TOP, format!("{}", f as i32), font.clone(), Color32::from_gray(150));
            f += fstep;
        }
        let (_, vb) = view.to_world(graph, graph.left_bottom());
        let (_, vt) = view.to_world(graph, graph.left_top());
        let mut v = (vb / vstep).floor() * vstep;
        let dec = (-vstep.log10()).ceil().max(0.0) as usize;
        while v <= vt {
            let y = view.to_screen(graph, 0.0, v).y;
            painter.line_segment([Pos2::new(graph.left(), y), Pos2::new(graph.right(), y)], if v.abs() < vstep * 0.5 { Stroke::new(1.0, Color32::from_gray(70)) } else { grid });
            painter.text(Pos2::new(graph.left() + 3.0, y - 1.0), egui::Align2::LEFT_BOTTOM, format!("{v:.dec$}"), font.clone(), Color32::from_gray(140));
            v += vstep;
        }
        // current frame
        let cx = view.to_screen(graph, frame as f32, 0.0).x;
        painter.line_segment([Pos2::new(cx, area.top()), Pos2::new(cx, area.bottom())], Stroke::new(1.5, Color32::from_rgb(230, 60, 60)));

        // --- curves and keys
        let resp = ui.interact(area, ui.id().with("curves_area"), Sense::click_and_drag());
        let pointer = ui.input(|i| i.pointer.interact_pos());
        let mods = ui.input(|i| i.modifiers);
        // Ctrl+Shift held: the points are hidden, the selection box can be grabbed where they are
        let hide_points = mods.command && mods.shift && !mods.alt;
        let mut hit_key: Option<KeyRef> = None;
        let mut hit_tan: Option<(KeyRef, i8)> = None;
        let mut near_curve: Option<(CurveRef, f32)> = None;
        for (k, (id, p, _)) in chans.iter().enumerate() {
            if self.hidden.contains(&(*id, p.clone())) {
                continue;
            }
            let Some(c) = engine.graph.get(*id).and_then(|n| n.anim.get(p)) else { continue };
            let col = COLORS[k % COLORS.len()];
            let picked = self.picked.contains(&(*id, p.clone()));
            let width = if picked { 2.6 } else { 1.6 };
            if c.has_expr() {
                // the expression's value at each column (gaps where it fails)
                let mut run: Vec<Pos2> = Vec::new();
                for i in 0..=(graph.width() as usize / 2) {
                    let x = graph.left() + i as f32 * 2.0;
                    let (f, _) = view.to_world(graph, Pos2::new(x, 0.0));
                    match sampler.value(*id, p, f) {
                        Some(v) => run.push(view.to_screen(graph, f, v)),
                        None if run.len() > 1 => painter.extend(egui::Shape::dashed_line(&std::mem::take(&mut run), Stroke::new(width + 0.2, col), 6.0, 3.0)),
                        None => run.clear(),
                    }
                }
                if run.len() > 1 {
                    painter.extend(egui::Shape::dashed_line(&run, Stroke::new(width + 0.2, col), 6.0, 3.0));
                }
                // its keys (what it reads as `curve`) drawn below, dimmer
                if c.keys.is_empty() {
                    continue;
                }
            }
            let col = if c.has_expr() { col.gamma_multiply(0.45) } else { col };
            let pts: Vec<Pos2> = (0..=(graph.width() as usize / 2))
                .map(|i| {
                    let x = graph.left() + i as f32 * 2.0;
                    let (f, _) = view.to_world(graph, Pos2::new(x, 0.0));
                    view.to_screen(graph, f, c.eval(f))
                })
                .collect();
            painter.add(egui::Shape::line(pts, Stroke::new(width, col)));
            if let Some(m) = pointer.filter(|m| graph.contains(*m)) {
                let (f, _) = view.to_world(graph, m);
                let d = (view.to_screen(graph, f, c.eval(f)).y - m.y).abs();
                if d < 10.0 && near_curve.as_ref().is_none_or(|(_, b)| d < *b) {
                    near_curve = Some(((*id, p.clone()), d));
                }
            }
            if hide_points {
                continue;
            }
            for (ki, key) in c.keys.iter().enumerate() {
                let kr: KeyRef = (*id, p.clone(), ki);
                let q = view.to_screen(graph, key.frame, key.value);
                let selected = self.sel.contains(&kr);
                // tangent handles (selected keys in Bézier)
                if selected && key.interp == Interp::Bezier || selected && ki > 0 && c.keys[ki - 1].interp == Interp::Bezier {
                    let (si, so) = c.slopes(ki);
                    for (side, s) in [(-1i8, si), (1i8, so)] {
                        let d = Vec2::new(1.0 / view.sx, -s / view.sy).normalized() * HANDLE * side as f32;
                        let h = q + d;
                        painter.line_segment([q, h], Stroke::new(1.0, Color32::from_gray(170)));
                        painter.circle_filled(h, 3.5, Color32::from_rgb(240, 200, 80));
                        if pointer.is_some_and(|m| m.distance(h) < 6.0) {
                            hit_tan = Some((kr.clone(), side));
                        }
                    }
                }
                let r = Rect::from_center_size(q, Vec2::splat(7.0));
                painter.rect_filled(r, 1.0, if selected { Color32::from_rgb(255, 230, 90) } else { col });
                painter.rect_stroke(r, 1.0, Stroke::new(1.0, Color32::from_gray(15)), egui::StrokeKind::Outside);
                if pointer.is_some_and(|m| m.distance(q) < 6.0) {
                    hit_key = Some(kr);
                }
            }
        }

        // --- selection box (2 keys or more): edges to drag (stretch), inside (move)
        let sel_keys: Vec<(KeyRef, f32, f32)> = self
            .sel
            .iter()
            .filter_map(|s| engine.graph.get(s.0).and_then(|n| n.anim.get(&s.1)).and_then(|c| c.keys.get(s.2)).map(|k| (s.clone(), k.frame, k.value)))
            .collect();
        let mut hit_edge: Option<u8> = None;
        let mut in_box = false;
        let mut sel_box = Rect::NOTHING;
        if sel_keys.len() >= 2 && self.drag.is_none() || matches!(self.drag, Some(Drag::Scale { .. })) {
            for (_, f, v) in &sel_keys {
                sel_box = sel_box.union(Rect::from_center_size(view.to_screen(graph, *f, *v), Vec2::ZERO));
            }
            let b = sel_box.expand(8.0);
            painter.rect_stroke(b, 2.0, Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 230, 90, 140)), egui::StrokeKind::Middle);
            let edges = [
                (0u8, Pos2::new(b.left(), b.center().y)),
                (1, Pos2::new(b.right(), b.center().y)),
                (2, Pos2::new(b.center().x, b.bottom())),
                (3, Pos2::new(b.center().x, b.top())),
            ];
            for (e, c) in edges {
                let r = Rect::from_center_size(c, Vec2::splat(9.0));
                painter.rect_filled(r, 1.0, Color32::from_rgb(255, 230, 90));
                if pointer.is_some_and(|m| r.expand(3.0).contains(m)) {
                    hit_edge = Some(e);
                }
            }
            in_box = pointer.is_some_and(|m| b.contains(m));
        }

        // --- mouse
        let in_ruler = pointer.is_some_and(|m| m.y < graph.top() && area.contains(m));
        // the gesture starts from the press (where the key, the handle… are), not from when egui
        // recognizes a drag (the mouse has already left the key by a few pixels)
        let pressed = self.drag.is_none() && ui.input(|i| i.pointer.primary_pressed()) && pointer.is_some_and(|m| area.contains(m)) && resp.hovered();
        let sel_orig = |sel: &HashSet<KeyRef>, engine: &Engine| -> Vec<(KeyRef, f32, f32)> {
            sel.iter().filter_map(|s| engine.graph.get(s.0).and_then(|n| n.anim.get(&s.1)).and_then(|c| c.keys.get(s.2)).map(|k| (s.clone(), k.frame, k.value))).collect()
        };
        if pressed {
            let start = pointer.unwrap_or_default();
            self.note = None;
            let sketch = mods.command && mods.alt && mods.shift;
            if in_ruler {
                self.drag = Some(Drag::Scrub);
            } else if sketch {
                // the curve picked alone, else the one under the pointer, else the only one shown
                let picked: Vec<CurveRef> = visible.iter().filter(|c| self.picked.contains(*c)).cloned().collect();
                let target = near_curve.clone().map(|(c, _)| c).or_else(|| (picked.len() == 1).then(|| picked[0].clone())).or_else(|| (visible.len() == 1).then(|| visible[0].clone()));
                if let Some(target) = target {
                    if let Some(orig) = engine.graph.get(target.0).and_then(|n| n.anim.get(&target.1)).cloned() {
                        self.sel.retain(|(n, p, _)| (*n, p) != (target.0, &target.1));
                        self.drag = Some(Drag::Sketch { target, orig, pts: vec![view.to_world(graph, start)] });
                    }
                }
            } else if let Some((kr, side)) = hit_tan.clone() {
                self.drag = Some(Drag::Tangent { key: kr, side, broken: mods.alt });
            } else if let (true, true, Some(kr)) = (mods.alt, mods.shift, hit_key.clone()) {
                // Alt+Shift: this point alone, out of the selection
                let one: HashSet<KeyRef> = HashSet::from([kr]);
                self.drag = Some(Drag::Keys { start, orig: sel_orig(&one, engine) });
            } else if mods.alt && !mods.shift && !mods.command {
                self.drag = Some(Drag::Pan);
            } else if let (Some(edge), None) = (hit_edge, &hit_key) {
                // pivot: the opposite edge of the box, in frame or in value
                let (fs, vs): (Vec<f32>, Vec<f32>) = sel_keys.iter().map(|(_, f, v)| (*f, *v)).unzip();
                let pivot = match edge {
                    0 => fs.iter().cloned().fold(f32::MIN, f32::max),
                    1 => fs.iter().cloned().fold(f32::MAX, f32::min),
                    2 => vs.iter().cloned().fold(f32::MIN, f32::max),
                    _ => vs.iter().cloned().fold(f32::MAX, f32::min),
                };
                self.drag = Some(Drag::Scale { edge, start, pivot, orig: sel_keys.clone() });
            } else if hit_key.is_none() && in_box && (hide_points || !mods.shift && !mods.command) {
                self.drag = Some(Drag::Keys { start, orig: sel_keys.clone() });
            } else if let Some(kr) = hit_key.clone() {
                if !self.sel.contains(&kr) {
                    if !mods.shift {
                        self.sel.clear();
                    }
                    self.sel.insert(kr);
                }
                self.drag = Some(Drag::Keys { start, orig: sel_orig(&self.sel, engine) });
            } else if mods.command && near_curve.is_some() {
                // Ctrl + click on a curve: new key (curve value at this frame)
                let ((id, p), _) = near_curve.clone().unwrap();
                let (f, _) = view.to_world(graph, start);
                let f = f.round();
                if let Some(c) = engine.graph.get_mut(id).and_then(|n| n.anim.get_mut(&p)) {
                    let v = c.eval(f);
                    c.set_key(f, v);
                }
            } else {
                if !mods.shift {
                    self.sel.clear();
                    // a click on a curve picks it
                    if let Some((c, _)) = &near_curve {
                        self.picked = HashSet::from([c.clone()]);
                    }
                }
                self.drag = Some(Drag::Box { start });
            }
        }
        // middle button: a box to zoom into (Alt: pan)
        if self.drag.is_none() && ui.input(|i| i.pointer.button_pressed(egui::PointerButton::Middle)) && pointer.is_some_and(|m| area.contains(m)) && resp.hovered() {
            self.drag = Some(if mods.alt { Drag::Pan } else { Drag::Zoom { start: pointer.unwrap_or_default() } });
        }
        if resp.secondary_clicked() {
            if let Some(kr) = hit_key.clone() {
                if !self.sel.contains(&kr) {
                    self.sel.clear();
                    self.sel.insert(kr);
                }
            } else if let Some((c, _)) = &near_curve {
                if !self.picked.contains(c) {
                    self.picked = HashSet::from([c.clone()]);
                }
            }
        }
        let mut menu_ops = Ops::default();
        resp.context_menu(|ui| {
            for (name, it) in INTERPS {
                let r = if it == Interp::CatmullRom { ui.add(egui::Button::new(t(name)).shortcut_text(keys::menu_label(Act::CatmullRom))) } else { ui.button(t(name)) };
                if r.clicked() {
                    menu_ops.interp = Some(it);
                    ui.close();
                }
            }
            ui.separator();
            if crate::guide_ui::button(ui, "Auto tangents").clicked() {
                auto = true;
                ui.close();
            }
            if crate::guide_ui::button(ui, "Flat tangents").clicked() {
                flat = true;
                ui.close();
            }
            ui.separator();
            if crate::guide_ui::button(ui, "Delete keys").clicked() {
                menu_ops.delete = true;
                ui.close();
            }
            if ui.add(egui::Button::new(t("Select all")).shortcut_text(keys::menu_label(Act::SelectAllKeys))).clicked() {
                menu_ops.select_all = true;
                ui.close();
            }
            ui.separator();
            if ui.add(egui::Button::new(t("Copy keys")).shortcut_text(keys::menu_label(Act::Copy))).clicked() {
                menu_ops.copy_keys = true;
                ui.close();
            }
            if ui.add(egui::Button::new(t("Cut keys")).shortcut_text(keys::menu_label(Act::Cut))).clicked() {
                menu_ops.cut = true;
                ui.close();
            }
            setting_menu(ui, &mut menu_ops);
        });
        if let (Some(d), Some(m)) = (&mut self.drag, pointer) {
            match d {
                Drag::Scrub => {
                    goto = Some(view.to_world(graph, m).0.round() as i32);
                }
                Drag::Keys { start, orig } => {
                    let (df, dv) = ((m.x - start.x) * view.sx, -(m.y - start.y) * view.sy);
                    for ((n, p, k), f0, v0) in orig.iter() {
                        if let Some(key) = engine.graph.get_mut(*n).and_then(|x| x.anim.get_mut(p)).and_then(|c| c.keys.get_mut(*k)) {
                            key.frame = (f0 + df).round();
                            key.value = v0 + dv;
                        }
                    }
                }
                Drag::Tangent { key: (n, p, k), side, broken } => {
                    if let Some(key) = engine.graph.get_mut(*n).and_then(|x| x.anim.get_mut(p)).and_then(|c| c.keys.get_mut(*k)) {
                        let q = view.to_screen(graph, key.frame, key.value);
                        let (dx, dy) = ((m.x - q.x) * view.sx * *side as f32, -(m.y - q.y) * view.sy * *side as f32);
                        if dx > 1e-4 {
                            let s = dy / dx;
                            key.auto = false;
                            if *broken {
                                if *side < 0 {
                                    key.slope_in = s;
                                } else {
                                    key.slope_out = s;
                                }
                            } else {
                                key.slope_in = s;
                                key.slope_out = s;
                            }
                        }
                    }
                }
                Drag::Scale { edge, start, pivot, orig } => {
                    // factor: distance to the pivot (screen) before / after
                    let horiz = *edge < 2;
                    let (fw0, vw0) = view.to_world(graph, *start);
                    let (fw1, vw1) = view.to_world(graph, m);
                    let (a0, a1) = if horiz { (fw0 - *pivot, fw1 - *pivot) } else { (vw0 - *pivot, vw1 - *pivot) };
                    let k = if a0.abs() > 1e-6 { a1 / a0 } else { 1.0 };
                    for ((n, p, ki), f0, v0) in orig.iter() {
                        if let Some(key) = engine.graph.get_mut(*n).and_then(|x| x.anim.get_mut(p)).and_then(|c| c.keys.get_mut(*ki)) {
                            if horiz {
                                key.frame = (*pivot + (f0 - *pivot) * k).round();
                            } else {
                                key.value = *pivot + (v0 - *pivot) * k;
                            }
                        }
                    }
                }
                Drag::Box { start } => {
                    let r = Rect::from_two_pos(*start, m);
                    painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::from_gray(200)), egui::StrokeKind::Middle);
                    painter.rect_filled(r, 0.0, Color32::from_white_alpha(12));
                }
                Drag::Zoom { start } => {
                    let r = Rect::from_two_pos(*start, m);
                    painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::from_rgb(120, 180, 255)), egui::StrokeKind::Middle);
                }
                Drag::Pan => {
                    let d = ui.input(|i| i.pointer.delta());
                    self.view.x0 -= d.x * view.sx;
                    self.view.y0 += d.y * view.sy;
                }
                Drag::Sketch { target, orig, pts } => {
                    let w = view.to_world(graph, m);
                    if pts.last() != Some(&w) {
                        pts.push(w);
                    }
                    let c = sketched(orig, pts);
                    if let Some(n) = engine.graph.get_mut(target.0) {
                        n.anim.insert(target.1.clone(), c);
                    }
                    let s: Vec<Pos2> = pts.iter().map(|(f, v)| view.to_screen(graph, *f, *v)).collect();
                    painter.add(egui::Shape::line(s, Stroke::new(1.0, Color32::from_white_alpha(140))));
                }
            }
        }
        if ui.input(|i| i.pointer.any_released()) {
            match (&self.drag, pointer) {
                (Some(Drag::Box { start }), Some(m)) => {
                    let r = Rect::from_two_pos(*start, m);
                    for (id, p) in &visible {
                        if let Some(c) = engine.graph.get(*id).and_then(|n| n.anim.get(p)) {
                            for (ki, key) in c.keys.iter().enumerate() {
                                if r.contains(view.to_screen(graph, key.frame, key.value)) {
                                    self.sel.insert((*id, p.clone(), ki));
                                }
                            }
                        }
                    }
                }
                (Some(Drag::Zoom { start }), m) => {
                    let r = Rect::from_two_pos(*start, m.unwrap_or(*start));
                    if r.width() > 4.0 && r.height() > 4.0 {
                        self.view = view.zoomed(graph, r);
                        self.fitted = true;
                    } else {
                        // a click: everything fitted
                        self.fitted = false;
                        self.fit_all = true;
                    }
                }
                _ => {}
            }
            if let Some(Drag::Keys { orig, .. } | Drag::Scale { orig, .. }) = &self.drag {
                // keys put back in order (selection recovered by frame and value), on every curve
                // touched (a point moved alone may be on a curve without a selected key)
                let picked: Vec<(usize, String, f32, f32)> = self
                    .sel
                    .iter()
                    .filter_map(|s| engine.graph.get(s.0).and_then(|n| n.anim.get(&s.1)).and_then(|c| c.keys.get(s.2)).map(|k| (s.0, s.1.clone(), k.frame, k.value)))
                    .collect();
                let mut touched: Vec<CurveRef> = orig.iter().map(|((n, p, _), _, _)| (*n, p.clone())).collect();
                touched.sort();
                touched.dedup();
                self.sel.clear();
                for (n, p) in touched {
                    if let Some(c) = engine.graph.get_mut(n).and_then(|x| x.anim.get_mut(&p)) {
                        c.sort();
                        c.keys.dedup_by(|a, b| (a.frame - b.frame).abs() < 0.5);
                    }
                }
                for (n, p, f, v) in picked {
                    if let Some(i) = engine.graph.get(n).and_then(|x| x.anim.get(&p)).and_then(|c| c.keys.iter().position(|k| k.frame == f && k.value == v)) {
                        self.sel.insert((n, p.clone(), i));
                    }
                }
            }
            self.drag = None;
        }

        // --- keyboard and wheel (mouse over the editor)
        // not through a window placed on top (wheel, shortcuts)
        let hovered = ui.rect_contains_pointer(area);
        if hovered && !crate::graph_ui::text_field_focused(ui.ctx()) {
            let keys = ui.input(handle_curve_keys);
            ops = Ops {
                frame: keys.frame,
                delete: keys.delete,
                select_all: keys.select_all,
                copy_keys: keys.copy_keys,
                cut: keys.cut,
                copy_curve: keys.copy_curve,
                copy_expr: keys.copy_expr,
                copy_link: keys.copy_link,
                paste: keys.paste,
                interp: ops.interp.or(keys.interp),
            };
            let wheel = ui.input(|i| i.smooth_scroll_delta.y);
            if wheel != 0.0 {
                if let Some(m) = ui.input(|i| i.pointer.hover_pos()) {
                    let k = (-wheel * 0.002).exp();
                    let (fw, vw) = view.to_world(graph, m);
                    if !mods.command {
                        self.view.sx *= k;
                        self.view.x0 = fw - (m.x - graph.left()) * self.view.sx;
                    }
                    if !mods.shift {
                        self.view.sy *= k;
                        self.view.y0 = vw - (graph.bottom() - m.y) * self.view.sy;
                    }
                }
            }
        }
        // the menus' choices join the keyboard's
        for o in [menu_ops, list_ops] {
            ops.delete |= o.delete;
            ops.select_all |= o.select_all;
            ops.copy_keys |= o.copy_keys;
            ops.cut |= o.cut;
            ops.copy_curve |= o.copy_curve;
            ops.copy_expr |= o.copy_expr;
            ops.copy_link |= o.copy_link;
            ops.paste |= o.paste;
            ops.interp = ops.interp.or(o.interp);
        }
        if ops.frame {
            self.fitted = false;
        }
        if ops.select_all {
            for (id, p) in &visible {
                if let Some(c) = engine.graph.get(*id).and_then(|n| n.anim.get(p)) {
                    self.sel.extend((0..c.keys.len()).map(|k| (*id, p.clone(), k)));
                }
            }
            self.picked = visible.iter().cloned().collect();
        }
        if ops.copy_keys || ops.cut {
            let keys: Vec<KeyRef> = self.sel.iter().cloned().collect();
            let n = anim_copy::copy_keys(&engine.graph, &keys);
            if n > 0 {
                self.note = Some((fill(t("{} keys copied"), &[&n]), false));
                if let Some(c) = anim_copy::get() {
                    ui.ctx().copy_text(anim_copy::text(&c));
                }
            }
            if ops.cut && n > 0 {
                ops.delete = true;
                self.acted = true;
            }
        }
        for (what, on) in [(0u8, ops.copy_curve), (1, ops.copy_expr), (2, ops.copy_link)] {
            if on {
                self.copy_setting(ui.ctx(), engine, &visible, what);
            }
        }
        if ops.paste {
            self.paste(engine, &visible, frame);
        }
        // --- operations on the selection
        if ops.interp.is_some() || flat || auto || ops.delete {
            let mut by_curve: Vec<(usize, String, Vec<usize>)> = Vec::new();
            for (n, p, k) in &self.sel {
                match by_curve.iter_mut().find(|(a, b, _)| a == n && b == p) {
                    Some(e) => e.2.push(*k),
                    None => by_curve.push((*n, p.clone(), vec![*k])),
                }
            }
            for (n, p, mut ks) in by_curve {
                let Some(node) = engine.graph.get_mut(n) else { continue };
                let Some(c) = node.anim.get_mut(&p) else { continue };
                ks.sort_unstable();
                for &k in ks.iter().rev() {
                    if k >= c.keys.len() {
                        continue;
                    }
                    if ops.delete {
                        c.keys.remove(k);
                        continue;
                    }
                    let key = &mut c.keys[k];
                    if let Some(it) = ops.interp {
                        key.interp = it;
                    }
                    if flat {
                        key.auto = false;
                        key.slope_in = 0.0;
                        key.slope_out = 0.0;
                    }
                    if auto {
                        key.auto = true;
                    }
                }
                if c.keys.is_empty() && !c.has_expr() {
                    node.anim.remove(&p);
                }
            }
            if ops.delete {
                self.sel.clear();
            }
        }
        if !self.fitted && chans.is_empty() {
            self.fitted = true;
        }
        if in_ruler {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        goto
    }
}

/// The entries that copy a whole setting and paste (right-click on the curves or on a name).
fn setting_menu(ui: &mut egui::Ui, ops: &mut Ops) {
    ui.separator();
    for (label, act, op) in [("Copy curve", Act::CopyCurve, 0u8), ("Copy expression", Act::CopyExpression, 1), ("Copy link", Act::CopyLink, 2), ("Paste", Act::Paste, 3)] {
        if ui.add(egui::Button::new(t(label)).shortcut_text(keys::menu_label(act))).clicked() {
            match op {
                0 => ops.copy_curve = true,
                1 => ops.copy_expr = true,
                2 => ops.copy_link = true,
                _ => ops.paste = true,
            }
            ui.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(events: Vec<egui::Event>, modifiers: egui::Modifiers) -> egui::InputState {
        let mut ev = vec![egui::Event::ModifiersChanged(modifiers)];
        ev.extend(events);
        let raw = egui::RawInput { events: ev, ..Default::default() };
        egui::InputState::default().begin_pass(raw, false, 1.0, egui::InputOptions::default())
    }

    fn key(k: egui::Key, modifiers: egui::Modifiers) -> egui::Event {
        egui::Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers }
    }

    /// The editor's keys: R Catmull-Rom; Ctrl+A, Ctrl+E, Ctrl+L; Ctrl+C copies keys, with Shift
    /// the curve; Cut and Paste as egui reports them.
    #[test]
    fn the_editor_keys() {
        let ctrl = egui::Modifiers::COMMAND;
        let cs = egui::Modifiers { shift: true, ..egui::Modifiers::COMMAND };
        let none = egui::Modifiers::NONE;
        assert_eq!(handle_curve_keys(&input(vec![key(egui::Key::R, none)], none)).interp, Some(Interp::CatmullRom));
        assert_eq!(handle_curve_keys(&input(vec![key(egui::Key::R, ctrl)], ctrl)).interp, None);
        assert!(handle_curve_keys(&input(vec![key(egui::Key::A, ctrl)], ctrl)).select_all);
        assert!(handle_curve_keys(&input(vec![key(egui::Key::E, ctrl)], ctrl)).copy_expr);
        assert!(handle_curve_keys(&input(vec![key(egui::Key::L, ctrl)], ctrl)).copy_link);
        let c = handle_curve_keys(&input(vec![egui::Event::Copy], ctrl));
        assert!(c.copy_keys && !c.copy_curve);
        let c = handle_curve_keys(&input(vec![egui::Event::Copy], cs));
        assert!(c.copy_curve && !c.copy_keys);
        assert!(handle_curve_keys(&input(vec![egui::Event::Cut], ctrl)).cut);
        assert!(handle_curve_keys(&input(vec![egui::Event::Paste("x".into())], ctrl)).paste);
        assert!(handle_curve_keys(&input(vec![key(egui::Key::F, none)], none)).frame);
        assert_eq!(handle_curve_keys(&input(vec![], none)), Ops::default());
    }

    /// Keys sketched over frames 3 to 6 of a curve keyed on 1, 4 and 10: its keys there replaced by
    /// one on each frame, following the stroke; its others kept.
    #[test]
    fn keys_sketched_on_a_curve() {
        let mut c = Curve::default();
        for (f, v) in [(1.0, 0.0), (4.0, 4.0), (10.0, 10.0)] {
            c.set_key(f, v);
        }
        let s = sketched(&c, &[(3.0, 1.0), (4.5, 2.5), (6.2, 4.2)]);
        let keys: Vec<(f32, f32)> = s.keys.iter().map(|k| (k.frame, k.value)).collect();
        assert_eq!(keys.len(), 6);
        assert_eq!(keys[0], (1.0, 0.0));
        assert_eq!(keys[5], (10.0, 10.0));
        for (i, f) in [3.0, 4.0, 5.0, 6.0].iter().enumerate() {
            assert_eq!(keys[i + 1].0, *f);
            assert!((keys[i + 1].1 - (f - 2.0)).abs() < 0.05, "{keys:?}");
        }
        // a stroke going back over frames already drawn: its last passage
        let s = sketched(&c, &[(3.0, 0.0), (5.0, 0.0), (3.0, 7.0)]);
        assert_eq!(s.keys[s.key_at(3.0).unwrap()].value, 7.0);
        // nothing drawn: the curve as it was
        assert_eq!(sketched(&c, &[]), c);
    }

    /// The box drawn with the middle button becomes the view.
    #[test]
    fn zoom_into_a_box() {
        let v = View { x0: 0.0, sx: 1.0, y0: 0.0, sy: 0.01 };
        let r = Rect::from_min_size(Pos2::ZERO, Vec2::new(100.0, 100.0));
        let z = v.zoomed(r, Rect::from_min_max(Pos2::new(10.0, 50.0), Pos2::new(30.0, 90.0)));
        let (f0, v0) = z.to_world(r, r.left_bottom());
        let (f1, v1) = z.to_world(r, r.right_top());
        assert!((f0 - 10.0).abs() < 1e-4 && (f1 - 30.0).abs() < 1e-4);
        assert!((v0 - 0.1).abs() < 1e-5 && (v1 - 0.5).abs() < 1e-5);
    }
}
