//! Dope Sheet (Alt+D, Window menu): every animated node of the scene as a row, its animated
//! settings as rows below it (the triangle folds them), their keys as marks over a frame ruler;
//! sequence and clip Read nodes as bars of the frames they show.
//!
//! Keys: click (Shift: add, Ctrl: add / remove), box drawn from an empty place (Shift: add), drag
//! to move them in time (whole frames); with two keys or more on different frames, the box around
//! them has a handle at each end that scales them in time from the other end. A mark on a node's
//! row stands for all of that node's keys on that frame. Hold Ctrl+Shift and the keys hide, to
//! grab the box where they cover it. A Read's bar slides its frames (frame offset); its ends
//! trim its first and last frame. Right click: segment shape, copy, cut, paste, delete.
//!
//! View: F frames the selected keys (all without a selection); a middle click fits everything;
//! a box drawn with the middle button is zoomed into (in time); Alt + drag pans; wheel: zoom in
//! time (Shift + wheel, or the wheel over the names: scroll the rows). Ruler: click or drag to go
//! to a frame. Every change is one step of the history (the mouse released or a key pressed).

use crate::anim_copy::{self, Clip};
use crate::curves_ui::{nice_step, setting_label, INTERPS};
use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};
use adam_engine::{Curve, Graph, Interp, NodeKind};
use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use std::collections::{HashMap, HashSet};

const RULER: f32 = 18.0;
const ROW_H: f32 = 20.0;
const LIST_W: f32 = 200.0;
/// Distance (points) at which a key or a bar's end is grabbed.
const GRAB: f32 = 5.0;

/// A key: (node, setting path, key index).
pub type KeyRef = (usize, String, usize);
/// A curve: (node, setting path).
type CurveRef = (usize, String);

/// One row: a node (`path` None) or one of its animated settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub node: usize,
    pub path: Option<String>,
    pub label: String,
    /// Frames of its keys (a node's row: every frame one of its settings has a key on).
    pub keys: Vec<f32>,
    /// A sequence or clip Read: the frames it shows (its range, shifted by its frame offset).
    pub bar: Option<(i32, i32)>,
    /// A node's row with settings rows under it (folded or not).
    pub parent: bool,
    /// A setting driven by an expression.
    pub expr: bool,
}

/// The Dope Sheet's rows: the nodes `nodes` (all of the scene's when None) that are animated or
/// are a sequence or clip Read (`reads`: its frames before its offset), each followed by its
/// animated settings unless `folded`.
pub fn rows(g: &Graph, nodes: Option<&[usize]>, folded: &HashSet<usize>, reads: &HashMap<usize, (i32, i32)>) -> Vec<Row> {
    let mut out = Vec::new();
    let ids: Vec<usize> = match nodes {
        Some(n) => {
            let mut v = n.to_vec();
            v.sort_unstable();
            v
        }
        None => g.ids().collect(),
    };
    for id in ids {
        let Some(n) = g.get(id) else { continue };
        let curves: Vec<(&String, &Curve)> = n.anim.iter().filter(|(_, c)| !c.keys.is_empty() || c.has_expr()).collect();
        let bar = match &n.kind {
            NodeKind::Read { frame_offset, .. } => reads.get(&id).map(|r| (r.0.saturating_add(*frame_offset), r.1.saturating_add(*frame_offset))),
            _ => None,
        };
        if curves.is_empty() && bar.is_none() {
            continue;
        }
        let mut keys: Vec<f32> = curves.iter().flat_map(|(_, c)| c.keys.iter().map(|k| k.frame)).collect();
        keys.sort_by(|a, b| a.total_cmp(b));
        keys.dedup_by(|a, b| (*a - *b).abs() < 0.5);
        out.push(Row { node: id, path: None, label: n.name.clone(), keys, bar, parent: !curves.is_empty(), expr: false });
        if folded.contains(&id) {
            continue;
        }
        for (p, c) in curves {
            out.push(Row { node: id, path: Some(p.clone()), label: setting_label(&n.kind, p), keys: c.keys.iter().map(|k| k.frame).collect(), bar: None, parent: false, expr: c.has_expr() });
        }
    }
    out
}

/// The keys a mark of `row` on frame `f` stands for: the setting's key there, or on a node's row
/// every key of the node on that frame.
pub fn keys_at(g: &Graph, row: &Row, f: f32) -> Vec<KeyRef> {
    let Some(n) = g.get(row.node) else { return Vec::new() };
    n.anim
        .iter()
        .filter(|(p, _)| row.path.as_ref().is_none_or(|q| q == *p))
        .flat_map(|(p, c)| c.keys.iter().enumerate().filter(|(_, k)| (k.frame - f).abs() < 0.5).map(|(i, _)| (row.node, p.clone(), i)))
        .collect()
}

/// The curves holding selected keys, as they are, with the indices of their selected keys: what a
/// move or a scale starts from.
pub fn grab(g: &Graph, sel: &HashSet<KeyRef>) -> Vec<(CurveRef, Curve, Vec<usize>)> {
    let mut by: HashMap<CurveRef, Vec<usize>> = HashMap::new();
    for (n, p, k) in sel {
        by.entry((*n, p.clone())).or_default().push(*k);
    }
    let mut out: Vec<_> = by
        .into_iter()
        .filter_map(|(c, mut ks)| {
            let curve = g.get(c.0)?.anim.get(&c.1)?.clone();
            ks.sort_unstable();
            ks.retain(|k| *k < curve.keys.len());
            Some((c, curve, ks))
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// The grabbed keys (`grab`) moved in time, each to `to(its frame)` from the curves as they were:
/// written into the graph; returns the selection, the moved keys where they are now.
pub fn retime(g: &mut Graph, orig: &[(CurveRef, Curve, Vec<usize>)], to: impl Fn(f32) -> f32) -> HashSet<KeyRef> {
    let mut sel = HashSet::new();
    for ((n, p), c, ks) in orig {
        let (moved, at) = c.retimed(ks, &to);
        if let Some(node) = g.get_mut(*n) {
            node.anim.insert(p.clone(), moved);
            sel.extend(at.into_iter().map(|i| (*n, p.clone(), i)));
        }
    }
    sel
}

/// Which part of a Read's bar is dragged: the whole bar (its frame offset), or its first or last
/// frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BarPart {
    Slide,
    First,
    Last,
}

/// A Read's bar dragged by `df` frames from where it was (`orig`: its frame offset, first and last
/// settings; `files`: its frames before the offset when the drag began).
pub fn drag_read(g: &mut Graph, id: usize, part: BarPart, orig: (i32, Option<i32>, Option<i32>), files: (i32, i32), df: i32) {
    let Some(NodeKind::Read { frame_offset, first, last, .. }) = g.get_mut(id).map(|n| &mut n.kind) else { return };
    (*frame_offset, *first, *last) = orig;
    match part {
        BarPart::Slide => *frame_offset = orig.0.saturating_add(df),
        BarPart::First => *first = Some(files.0.saturating_add(df).min(files.1)),
        BarPart::Last => *last = Some(files.1.saturating_add(df).max(files.0)),
    }
}

enum Drag {
    Scrub,
    Box { start: Pos2 },
    /// Keys moved in time: the curves as they were, and their keys that move.
    Move { start: Pos2, orig: Vec<(CurveRef, Curve, Vec<usize>)> },
    /// Keys scaled in time from frame `pivot` (the box's other end), `from` the frame grabbed.
    Scale { from: f32, pivot: f32, orig: Vec<(CurveRef, Curve, Vec<usize>)> },
    Read { id: usize, part: BarPart, start: Pos2, orig: (i32, Option<i32>, Option<i32>), files: (i32, i32) },
    /// Middle button: the frames to zoom into (a click without moving fits everything).
    Zoom { start: Pos2 },
    Pan,
}

/// What the keyboard asked of the Dope Sheet this frame (`handle_dopesheet_keys`).
#[derive(Default, Debug, PartialEq)]
struct Ops {
    frame: bool,
    delete: bool,
    select_all: bool,
    copy: bool,
    cut: bool,
    paste: bool,
    interp: Option<Interp>,
}

/// The Dope Sheet's keys, mouse over it and no text being typed (shortcuts.rs, Dope Sheet): F,
/// Delete, R (Catmull-Rom), Ctrl+A; Ctrl+C, Ctrl+X, Ctrl+V reach egui as Copy, Cut and Paste events.
fn handle_dopesheet_keys(i: &egui::InputState) -> Ops {
    let m = i.modifiers;
    let ctrl = m.command && !m.alt && !m.shift;
    Ops {
        frame: keys::pressed(i, Act::FrameCurves),
        delete: keys::pressed(i, Act::DeleteKeys),
        select_all: keys::pressed(i, Act::SelectAllKeys),
        copy: i.events.iter().any(|e| matches!(e, egui::Event::Copy)) || (ctrl && i.key_pressed(egui::Key::C)),
        cut: i.events.iter().any(|e| matches!(e, egui::Event::Cut)) || (ctrl && i.key_pressed(egui::Key::X)),
        paste: i.events.iter().any(|e| matches!(e, egui::Event::Paste(_))) || (ctrl && i.key_pressed(egui::Key::V)),
        interp: keys::pressed(i, Act::CatmullRom).then_some(Interp::CatmullRom),
    }
}

/// The Alt+D key that opens the Dope Sheet (the Node Graph keeps Alt+D for its linked copies,
/// mouse over it).
pub fn handle_open_key(ctx: &egui::Context) -> bool {
    !crate::graph_ui::text_field_focused(ctx) && ctx.input(|i| keys::pressed(i, Act::OpenDopeSheet))
}

/// What the Dope Sheet asks of the application.
#[derive(Default)]
pub struct Out {
    /// Go to this frame (ruler).
    pub goto: Option<i32>,
    /// Select this node in the graph (click on its name).
    pub select: Option<usize>,
}

pub struct DopeSheet {
    /// Frame at the left edge of the keys, frames per point; rows scrolled (points).
    x0: f32,
    sx: f32,
    scroll: f32,
    fitted: bool,
    fit_all: bool,
    folded: HashSet<usize>,
    sel: HashSet<KeyRef>,
    /// Only the nodes selected in the graph.
    pub selected_only: bool,
    drag: Option<Drag>,
    note: Option<(String, bool)>,
    /// The scene changed without a key press or a mouse release (paste, cut): one history step.
    pub acted: bool,
    /// Where the rows' keys were drawn last (below the ruler).
    keys_rect: Rect,
}

impl Default for DopeSheet {
    fn default() -> Self {
        DopeSheet { x0: 0.0, sx: 0.5, scroll: 0.0, fitted: false, fit_all: false, folded: HashSet::new(), sel: HashSet::new(), selected_only: false, drag: None, note: None, acted: false, keys_rect: Rect::NOTHING }
    }
}

const HELP: &str = "Click a key (Shift: add, Ctrl: add / remove) or draw a box, then drag: keys moved in time · the box's ends: scaled in time · hold Ctrl+Shift: keys hidden, to grab the box\nA Read's bar: drag to slide its frames, its ends to trim them\nF: frame the selected keys · middle click: fit everything · middle-drag: zoom into a box · Alt+drag: pan · wheel: zoom (Shift: scroll)\nR: Catmull-Rom · Ctrl+A: select every key · Ctrl+C / Ctrl+X / Ctrl+V: copy / cut / paste keys · Delete";

impl DopeSheet {
    fn x(&self, r: Rect, f: f32) -> f32 {
        r.left() + (f - self.x0) / self.sx
    }

    fn frame_at(&self, r: Rect, x: f32) -> f32 {
        self.x0 + (x - r.left()) * self.sx
    }

    /// Frames `lo..=hi` fill the width `r` (a margin on each side).
    fn fit(&mut self, r: Rect, lo: f32, hi: f32) {
        let (lo, hi) = if hi - lo < 1.0 { (lo - 5.0, hi + 5.0) } else { (lo, hi) };
        let m = (hi - lo) * 0.06;
        self.sx = (hi - lo + 2.0 * m) / r.width().max(10.0);
        self.x0 = lo - m;
        self.fitted = true;
        self.fit_all = false;
    }

    /// Draws the Dope Sheet. `reads`: the frames of each sequence or clip Read before its offset;
    /// `selection`: the nodes selected in the graph; `range`: the shot's frames.
    pub fn ui(&mut self, ui: &mut egui::Ui, g: &mut Graph, reads: &HashMap<usize, (i32, i32)>, selection: &[usize], frame: i32, range: (i32, i32)) -> Out {
        let mut out = Out::default();
        let rows = rows(g, self.selected_only.then_some(selection), &self.folded, reads);
        self.sel.retain(|(n, p, k)| g.get(*n).and_then(|x| x.anim.get(p)).is_some_and(|c| *k < c.keys.len()));

        // --- top bar
        let mut ops = Ops::default();
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.selected_only, t("Selected nodes only"));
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
                None => ui.weak(t("Drag keys to move them in time · their box's ends scale them · a Read's bar slides")),
            }
            .on_hover_text(t(HELP));
        });

        let full = ui.available_rect_before_wrap();
        ui.allocate_rect(full, Sense::hover());
        let list = Rect::from_min_size(full.min, Vec2::new(LIST_W.min(full.width() * 0.4), full.height()));
        let area = Rect::from_min_max(Pos2::new(list.right() + 4.0, full.top()), full.max);
        let keys_r = Rect::from_min_max(Pos2::new(area.left(), area.top() + RULER), area.max);
        self.keys_rect = keys_r;
        let rows_h = rows.len() as f32 * ROW_H;
        self.scroll = self.scroll.clamp(0.0, (rows_h - keys_r.height() + ROW_H).max(0.0));
        let scroll = self.scroll;
        let row_top = |i: usize| keys_r.top() + i as f32 * ROW_H - scroll;
        let pal = crate::gear_theme::look().pal;

        // --- names: a triangle folds a node's settings, a click on its name selects it
        let lp = ui.painter_at(Rect::from_min_max(Pos2::new(list.left(), keys_r.top()), list.max));
        ui.painter().rect_filled(list, 0.0, Color32::from_rgb(34, 34, 37));
        if rows.is_empty() {
            ui.painter().text(list.min + Vec2::new(8.0, RULER + 6.0), egui::Align2::LEFT_TOP, t("No animated node."), egui::FontId::proportional(12.0), pal.ink_muted);
        }
        for (i, row) in rows.iter().enumerate() {
            let r = Rect::from_min_size(Pos2::new(list.left(), row_top(i)), Vec2::new(list.width(), ROW_H));
            if r.bottom() < keys_r.top() || r.top() > list.bottom() {
                continue;
            }
            let selected_node = selection.contains(&row.node) && row.path.is_none();
            if selected_node {
                lp.rect_filled(r, 0.0, Color32::from_rgb(48, 56, 62));
            }
            let indent = if row.path.is_some() { 26.0 } else { 6.0 };
            if row.parent {
                let tri = Rect::from_center_size(Pos2::new(r.left() + 12.0, r.center().y), Vec2::splat(12.0));
                let folded = self.folded.contains(&row.node);
                let pts = if folded {
                    vec![tri.left_top() + Vec2::new(3.0, 2.0), tri.left_bottom() + Vec2::new(3.0, -2.0), Pos2::new(tri.right() - 2.0, tri.center().y)]
                } else {
                    vec![tri.left_top() + Vec2::new(2.0, 3.0), tri.right_top() + Vec2::new(-2.0, 3.0), Pos2::new(tri.center().x, tri.bottom() - 2.0)]
                };
                lp.add(egui::Shape::convex_polygon(pts, Color32::from_gray(170), Stroke::NONE));
                if ui.interact(tri, ui.id().with(("ds_fold", row.node)), Sense::click()).clicked() && !self.folded.remove(&row.node) {
                    self.folded.insert(row.node);
                }
            }
            let text = if row.expr { fill(t("{} (expression)"), &[&row.label]) } else { row.label.clone() };
            let col = if row.path.is_none() { pal.ink } else { pal.ink_muted };
            let name_r = Rect::from_min_max(Pos2::new(r.left() + indent + 12.0, r.top()), r.max);
            lp.with_clip_rect(name_r).text(Pos2::new(name_r.left(), r.center().y), egui::Align2::LEFT_CENTER, text, egui::FontId::proportional(12.0), col);
            if ui.interact(name_r, ui.id().with(("ds_name", i)), Sense::click()).clicked() {
                out.select = Some(row.node);
            }
        }

        // --- the keys' area: background, shot range, ruler, grid
        let painter = ui.painter_at(area);
        painter.rect_filled(area, 0.0, Color32::from_rgb(30, 30, 33));
        if !self.fitted {
            let sel_frames: Vec<f32> = self.sel.iter().filter_map(|(n, p, k)| g.get(*n).and_then(|x| x.anim.get(p)).and_then(|c| c.keys.get(*k)).map(|k| k.frame)).collect();
            let all: Vec<f32> = rows.iter().flat_map(|r| r.keys.iter().copied().chain(r.bar.into_iter().flat_map(|b| [b.0 as f32, b.1 as f32]))).collect();
            let pts = if sel_frames.is_empty() || self.fit_all { all } else { sel_frames };
            let (lo, hi) = if pts.is_empty() { (range.0 as f32, range.1 as f32) } else { pts.iter().fold((f32::MAX, f32::MIN), |(a, b), f| (a.min(*f), b.max(*f))) };
            self.fit(keys_r, lo, hi);
        }
        for (i, _) in rows.iter().enumerate() {
            if i % 2 == 1 {
                painter.rect_filled(Rect::from_min_size(Pos2::new(area.left(), row_top(i)), Vec2::new(area.width(), ROW_H)).intersect(keys_r), 0.0, Color32::from_rgb(34, 34, 38));
            }
        }
        // outside the shot: darker
        let (sa, sb) = (self.x(keys_r, range.0 as f32 - 0.5), self.x(keys_r, range.1 as f32 + 0.5));
        let shade = Color32::from_black_alpha(70);
        painter.rect_filled(Rect::from_min_max(keys_r.min, Pos2::new(sa.max(keys_r.left()), keys_r.bottom())), 0.0, shade);
        painter.rect_filled(Rect::from_min_max(Pos2::new(sb.min(keys_r.right()), keys_r.top()), keys_r.max), 0.0, shade);
        painter.rect_filled(Rect::from_min_max(area.min, Pos2::new(area.right(), keys_r.top())), 0.0, Color32::from_rgb(38, 38, 42));
        let fstep = nice_step(70.0 * self.sx).max(1.0);
        let font = egui::FontId::proportional(10.0);
        let mut f = (self.frame_at(keys_r, keys_r.left()) / fstep).floor() * fstep;
        while f <= self.frame_at(keys_r, keys_r.right()) {
            let x = self.x(keys_r, f);
            painter.line_segment([Pos2::new(x, keys_r.top()), Pos2::new(x, keys_r.bottom())], Stroke::new(1.0, Color32::from_gray(44)));
            painter.text(Pos2::new(x + 2.0, area.top() + 2.0), egui::Align2::LEFT_TOP, format!("{}", f as i32), font.clone(), Color32::from_gray(150));
            f += fstep;
        }

        // --- bars and keys
        let pointer = ui.input(|i| i.pointer.interact_pos());
        let mods = ui.input(|i| i.modifiers);
        // Ctrl+Shift held: the keys are hidden, the selection box can be grabbed where they are
        let hide = mods.command && mods.shift && !mods.alt;
        let kp = ui.painter_at(keys_r);
        let mut hit_key: Option<(usize, f32)> = None;
        let mut hit_bar: Option<(usize, BarPart)> = None;
        let mut sel_span: Option<(f32, f32, f32, f32)> = None;
        for (i, row) in rows.iter().enumerate() {
            let y = row_top(i) + ROW_H * 0.5;
            if y < keys_r.top() - ROW_H || y > keys_r.bottom() + ROW_H {
                continue;
            }
            if let Some((a, b)) = row.bar {
                let r = Rect::from_min_max(Pos2::new(self.x(keys_r, a as f32 - 0.5), y - 7.0), Pos2::new(self.x(keys_r, b as f32 + 0.5), y + 7.0));
                kp.rect_filled(r, 3.0, Color32::from_rgb(64, 96, 140));
                kp.rect_stroke(r, 3.0, Stroke::new(1.0, Color32::from_rgb(110, 150, 200)), egui::StrokeKind::Inside);
                for x in [r.left(), r.right()] {
                    kp.line_segment([Pos2::new(x, r.top() + 2.0), Pos2::new(x, r.bottom() - 2.0)], Stroke::new(2.0, Color32::from_rgb(170, 200, 240)));
                }
                kp.with_clip_rect(r.shrink(3.0)).text(Pos2::new(r.left() + 6.0, y), egui::Align2::LEFT_CENTER, format!("{a} – {b}"), font.clone(), Color32::from_gray(225));
                if let Some(m) = pointer.filter(|m| keys_r.contains(*m) && (m.y - y).abs() < ROW_H * 0.5) {
                    if (m.x - r.left()).abs() < GRAB {
                        hit_bar = Some((row.node, BarPart::First));
                    } else if (m.x - r.right()).abs() < GRAB {
                        hit_bar = Some((row.node, BarPart::Last));
                    } else if r.contains(m) {
                        hit_bar = Some((row.node, BarPart::Slide));
                    }
                }
            }
            if row.expr && row.keys.is_empty() {
                kp.extend(egui::Shape::dashed_line(&[Pos2::new(keys_r.left(), y), Pos2::new(keys_r.right(), y)], Stroke::new(1.0, Color32::from_rgb(90, 110, 170)), 6.0, 4.0));
            }
            // the keys on this row: lines between them, marks on them
            let n = g.get(row.node);
            let selected_at = |f: f32| -> (bool, bool) {
                let ks = n.map(|n| n.anim.iter().filter(|(p, _)| row.path.as_ref().is_none_or(|q| q == *p)).flat_map(|(p, c)| c.keys.iter().enumerate().filter(|(_, k)| (k.frame - f).abs() < 0.5).map(move |(i, _)| (p.clone(), i))).collect::<Vec<_>>()).unwrap_or_default();
                let on = ks.iter().filter(|(p, i)| self.sel.contains(&(row.node, p.clone(), *i))).count();
                (on > 0, on == ks.len() && on > 0)
            };
            if row.keys.len() > 1 {
                let (a, b) = (self.x(keys_r, row.keys[0]), self.x(keys_r, *row.keys.last().unwrap()));
                kp.line_segment([Pos2::new(a, y), Pos2::new(b, y)], Stroke::new(1.0, Color32::from_gray(70)));
            }
            for &f in &row.keys {
                let x = self.x(keys_r, f);
                if x < keys_r.left() - 8.0 || x > keys_r.right() + 8.0 {
                    continue;
                }
                let (any, _) = selected_at(f);
                if any {
                    sel_span = Some(match sel_span {
                        Some((lo, hi, top, bot)) => (lo.min(f), hi.max(f), top.min(y), bot.max(y)),
                        None => (f, f, y, y),
                    });
                }
                if hide {
                    continue;
                }
                let s = if row.path.is_none() { 5.5 } else { 4.5 };
                let col = if any { Color32::from_rgb(255, 230, 90) } else if row.path.is_none() { Color32::from_gray(150) } else { Color32::from_gray(205) };
                let c = Pos2::new(x, y);
                kp.add(egui::Shape::convex_polygon(vec![c + Vec2::new(0.0, -s), c + Vec2::new(s, 0.0), c + Vec2::new(0.0, s), c + Vec2::new(-s, 0.0)], col, Stroke::new(1.0, Color32::from_gray(15))));
                if pointer.is_some_and(|m| keys_r.contains(m) && (m.x - x).abs() < GRAB + 1.0 && (m.y - y).abs() < ROW_H * 0.5) {
                    hit_key = Some((i, f));
                }
            }
        }
        // current frame
        let cx = self.x(keys_r, frame as f32);
        painter.line_segment([Pos2::new(cx, area.top()), Pos2::new(cx, area.bottom())], Stroke::new(1.5, Color32::from_rgb(230, 60, 60)));

        // --- the box around the selected keys (several frames): its ends scale them in time
        let mut hit_edge: Option<(f32, f32)> = None;
        let mut in_box = false;
        let sel_box = sel_span.filter(|s| s.1 - s.0 >= 1.0 && self.sel.len() >= 2).map(|(lo, hi, top, bot)| {
            Rect::from_min_max(Pos2::new(self.x(keys_r, lo) - 7.0, top - ROW_H * 0.5 + 1.0), Pos2::new(self.x(keys_r, hi) + 7.0, bot + ROW_H * 0.5 - 1.0))
        });
        if let (Some(b), None | Some(Drag::Scale { .. })) = (sel_box, &self.drag) {
            kp.rect_stroke(b, 2.0, Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 230, 90, 140)), egui::StrokeKind::Middle);
            let (lo, hi, _, _) = sel_span.unwrap_or_default();
            for (x, grab_f, pivot) in [(b.left(), lo, hi), (b.right(), hi, lo)] {
                let h = Rect::from_center_size(Pos2::new(x, b.center().y), Vec2::new(6.0, (b.height() - 4.0).clamp(8.0, 18.0)));
                kp.rect_filled(h, 1.0, Color32::from_rgb(255, 230, 90));
                if pointer.is_some_and(|m| h.expand(3.0).contains(m)) {
                    hit_edge = Some((grab_f, pivot));
                }
            }
            in_box = pointer.is_some_and(|m| b.contains(m));
        }

        // --- mouse
        let resp = ui.interact(area, ui.id().with("dopesheet_area"), Sense::click_and_drag());
        let in_ruler = pointer.is_some_and(|m| m.y < keys_r.top() && area.contains(m));
        let pressed = self.drag.is_none() && ui.input(|i| i.pointer.primary_pressed()) && pointer.is_some_and(|m| area.contains(m)) && resp.hovered();
        if pressed {
            let start = pointer.unwrap_or_default();
            self.note = None;
            let hit_key = hit_key.filter(|_| !hide);
            if in_ruler {
                self.drag = Some(Drag::Scrub);
            } else if mods.alt && !mods.shift && !mods.command {
                self.drag = Some(Drag::Pan);
            } else if let (Some((from, pivot)), None) = (hit_edge, hit_key) {
                self.drag = Some(Drag::Scale { from, pivot, orig: grab(g, &self.sel) });
            } else if let Some((i, f)) = hit_key {
                let ks = keys_at(g, &rows[i], f);
                let all_in = ks.iter().all(|k| self.sel.contains(k));
                if mods.command {
                    // Ctrl: added or taken out, no drag
                    for k in ks {
                        if all_in {
                            self.sel.remove(&k);
                        } else {
                            self.sel.insert(k);
                        }
                    }
                } else {
                    if !all_in && !mods.shift {
                        self.sel.clear();
                    }
                    self.sel.extend(ks);
                    self.drag = Some(Drag::Move { start, orig: grab(g, &self.sel) });
                }
            } else if in_box && (hide || !mods.shift && !mods.command) {
                self.drag = Some(Drag::Move { start, orig: grab(g, &self.sel) });
            } else if let Some((id, part)) = hit_bar {
                if let (Some(NodeKind::Read { frame_offset, first, last, .. }), Some(files)) = (g.get(id).map(|n| &n.kind), reads.get(&id)) {
                    self.drag = Some(Drag::Read { id, part, start, orig: (*frame_offset, *first, *last), files: *files });
                }
            } else {
                if !mods.shift {
                    self.sel.clear();
                }
                self.drag = Some(Drag::Box { start });
            }
        }
        if self.drag.is_none() && ui.input(|i| i.pointer.button_pressed(egui::PointerButton::Middle)) && pointer.is_some_and(|m| area.contains(m)) && resp.hovered() {
            self.drag = Some(if mods.alt { Drag::Pan } else { Drag::Zoom { start: pointer.unwrap_or_default() } });
        }
        if resp.secondary_clicked() {
            if let Some((i, f)) = hit_key {
                let ks = keys_at(g, &rows[i], f);
                if !ks.iter().all(|k| self.sel.contains(k)) {
                    self.sel = ks.into_iter().collect();
                }
            }
        }
        let mut menu = Ops::default();
        resp.context_menu(|ui| {
            for (name, it) in INTERPS {
                let r = if it == Interp::CatmullRom { ui.add(egui::Button::new(t(name)).shortcut_text(keys::menu_label(Act::CatmullRom))) } else { ui.button(t(name)) };
                if r.clicked() {
                    menu.interp = Some(it);
                    ui.close();
                }
            }
            ui.separator();
            for (label, act, which) in [
                ("Select all", Act::SelectAllKeys, 0u8),
                ("Copy keys", Act::Copy, 1),
                ("Cut keys", Act::Cut, 2),
                ("Paste", Act::Paste, 3),
                ("Delete keys", Act::DeleteKeys, 4),
                ("Frame the curves", Act::FrameCurves, 5),
            ] {
                if ui.add(egui::Button::new(t(label)).shortcut_text(keys::menu_label(act))).clicked() {
                    match which {
                        0 => menu.select_all = true,
                        1 => menu.copy = true,
                        2 => menu.cut = true,
                        3 => menu.paste = true,
                        4 => menu.delete = true,
                        _ => menu.frame = true,
                    }
                    ui.close();
                }
            }
        });
        if let (Some(d), Some(m)) = (&self.drag, pointer) {
            match d {
                Drag::Scrub => out.goto = Some(self.frame_at(keys_r, m.x).round() as i32),
                Drag::Move { start, orig } => {
                    let df = ((m.x - start.x) * self.sx).round();
                    self.sel = retime(g, orig, |f| f + df);
                }
                Drag::Scale { from, pivot, orig } => {
                    let to = self.frame_at(keys_r, m.x);
                    let k = if (from - pivot).abs() > 1e-6 { (to - pivot) / (from - pivot) } else { 1.0 };
                    let pivot = *pivot;
                    self.sel = retime(g, orig, |f| (pivot + (f - pivot) * k).round());
                }
                Drag::Read { id, part, start, orig, files } => {
                    let df = ((m.x - start.x) * self.sx).round() as i32;
                    drag_read(g, *id, *part, *orig, *files, df);
                }
                Drag::Box { start } => {
                    let r = Rect::from_two_pos(*start, m);
                    painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::from_gray(200)), egui::StrokeKind::Middle);
                    painter.rect_filled(r, 0.0, Color32::from_white_alpha(12));
                }
                Drag::Zoom { start } => {
                    let r = Rect::from_min_max(Pos2::new(start.x.min(m.x), keys_r.top()), Pos2::new(start.x.max(m.x), keys_r.bottom()));
                    painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::from_rgb(120, 180, 255)), egui::StrokeKind::Middle);
                }
                Drag::Pan => {
                    let d = ui.input(|i| i.pointer.delta());
                    self.x0 -= d.x * self.sx;
                    self.scroll -= d.y;
                }
            }
        }
        if ui.input(|i| i.pointer.any_released()) {
            match (&self.drag, pointer) {
                (Some(Drag::Box { start }), Some(m)) => {
                    let b = Rect::from_two_pos(*start, m);
                    for (i, row) in rows.iter().enumerate() {
                        let y = row_top(i) + ROW_H * 0.5;
                        for &f in &row.keys {
                            if b.contains(Pos2::new(self.x(keys_r, f), y)) {
                                self.sel.extend(keys_at(g, row, f));
                            }
                        }
                    }
                }
                (Some(Drag::Zoom { start }), m) => {
                    let (a, b) = (start.x, m.map_or(start.x, |m| m.x));
                    if (a - b).abs() > 4.0 {
                        let (lo, hi) = (self.frame_at(keys_r, a.min(b)), self.frame_at(keys_r, a.max(b)));
                        self.x0 = lo;
                        self.sx = (hi - lo) / keys_r.width().max(1.0);
                    } else {
                        self.fitted = false;
                        self.fit_all = true;
                    }
                }
                _ => {}
            }
            self.drag = None;
        }

        // --- keyboard and wheel (mouse over the Dope Sheet)
        let hovered = ui.rect_contains_pointer(full);
        if hovered && !crate::graph_ui::text_field_focused(ui.ctx()) {
            ops = ui.input(handle_dopesheet_keys);
            let wheel = ui.input(|i| i.smooth_scroll_delta);
            let over_list = pointer.is_some_and(|m| list.contains(m)) || ui.input(|i| i.pointer.hover_pos()).is_some_and(|m| list.contains(m));
            if over_list || mods.shift {
                self.scroll -= wheel.y + wheel.x;
            } else if wheel.y != 0.0 {
                if let Some(m) = ui.input(|i| i.pointer.hover_pos()) {
                    let fw = self.frame_at(keys_r, m.x);
                    self.sx *= (-wheel.y * 0.002).exp();
                    self.x0 = fw - (m.x - keys_r.left()) * self.sx;
                }
            }
        }
        ops.frame |= menu.frame;
        ops.delete |= menu.delete;
        ops.select_all |= menu.select_all;
        ops.copy |= menu.copy;
        ops.cut |= menu.cut;
        ops.paste |= menu.paste;
        ops.interp = ops.interp.or(menu.interp);
        self.apply(ui.ctx(), g, &rows, ops, frame);
        if in_ruler {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        } else if matches!(hit_bar, Some((_, BarPart::First | BarPart::Last))) || matches!(self.drag, Some(Drag::Read { part: BarPart::First | BarPart::Last, .. })) {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        out
    }

    /// The keyboard's and the menu's operations on the selected keys.
    fn apply(&mut self, ctx: &egui::Context, g: &mut Graph, rows: &[Row], ops: Ops, frame: i32) {
        if ops.frame {
            self.fitted = false;
        }
        if ops.select_all {
            for row in rows.iter().filter(|r| r.path.is_some()) {
                for &f in &row.keys {
                    self.sel.extend(keys_at(g, row, f));
                }
            }
            // a folded node's keys too
            for row in rows.iter().filter(|r| r.path.is_none() && self.folded.contains(&r.node)) {
                for &f in &row.keys {
                    self.sel.extend(keys_at(g, row, f));
                }
            }
        }
        if ops.copy || ops.cut {
            let keys: Vec<KeyRef> = self.sel.iter().cloned().collect();
            let n = anim_copy::copy_keys(g, &keys);
            if n > 0 {
                self.note = Some((fill(t("{} keys copied"), &[&n]), false));
                if let Some(c) = anim_copy::get() {
                    ctx.copy_text(anim_copy::text(&c));
                }
            }
        }
        if ops.paste {
            match anim_copy::get() {
                Some(Clip::Keys(keys)) => {
                    let targets: Vec<CurveRef> = rows.iter().filter_map(|r| r.path.clone().map(|p| (r.node, p))).collect();
                    let n = anim_copy::paste_keys(g, &keys, frame as f32, &targets);
                    self.note = Some((fill(t("{} keys pasted"), &[&n]), n == 0));
                    self.acted = true;
                }
                _ => self.note = Some((t("Copy keys first (Ctrl+C).").to_string(), true)),
            }
        }
        let delete = ops.delete || ops.cut;
        if delete || ops.interp.is_some() {
            if ops.cut {
                self.acted = true;
            }
            for ((n, p), _, ks) in grab(g, &self.sel) {
                let Some(node) = g.get_mut(n) else { continue };
                let Some(c) = node.anim.get_mut(&p) else { continue };
                for &k in ks.iter().rev() {
                    if delete {
                        c.keys.remove(k);
                    } else if let Some(it) = ops.interp {
                        c.keys[k].interp = it;
                    }
                }
                if c.keys.is_empty() && !c.has_expr() {
                    node.anim.remove(&p);
                }
            }
            if delete {
                self.sel.clear();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AMOUNT: &str = "/kind/Chromatic/amount";

    fn curve(keys: &[(f32, f32)]) -> Curve {
        let mut c = Curve::default();
        for (f, v) in keys {
            c.set_key(*f, *v);
        }
        c
    }

    /// A scene: an animated node (two settings), a node without animation, a sequence Read.
    fn scene() -> (Graph, usize, usize, HashMap<usize, (i32, i32)>) {
        let mut g = Graph::default();
        let a = g.add("Chroma", NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        g.add("Still", NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        let r = g.add("Plate", NodeKind::read(0, "plate.####.exr".to_string()), vec![], [0.0, 0.0]);
        g.get_mut(a).unwrap().anim.insert(AMOUNT.into(), curve(&[(1.0, 0.0), (10.0, 1.0)]));
        g.get_mut(a).unwrap().anim.insert("/params/2".into(), curve(&[(10.0, 0.0), (20.0, 1.0)]));
        (g, a, r, HashMap::from([(r, (1001, 1100))]))
    }

    /// Every animated node and its settings, and the Read as a bar of the frames it shows; the
    /// node without animation is not listed; a folded node keeps its own row.
    #[test]
    fn rows_of_the_scene() {
        let (mut g, a, r, reads) = scene();
        if let Some(NodeKind::Read { frame_offset, .. }) = g.get_mut(r).map(|n| &mut n.kind) {
            *frame_offset = -1000;
        }
        let rs = rows(&g, None, &HashSet::new(), &reads);
        let names: Vec<(&str, bool)> = rs.iter().map(|r| (r.label.as_str(), r.path.is_some())).collect();
        assert_eq!(names, [("Chroma", false), ("amount", true), ("p2", true), ("Plate", false)]);
        assert_eq!(rs[0].keys, [1.0, 10.0, 20.0]);
        assert_eq!(rs[3].bar, Some((1, 100)));
        assert!(rs[0].parent && !rs[3].parent);
        let rs = rows(&g, None, &HashSet::from([a]), &reads);
        assert_eq!(rs.len(), 2);
        // the nodes selected only
        assert_eq!(rows(&g, Some(&[r]), &HashSet::new(), &reads).len(), 1);
    }

    /// A mark on a node's row stands for all its keys on that frame; on a setting's row, its key.
    #[test]
    fn a_node_mark_holds_its_settings_keys() {
        let (g, a, _, reads) = scene();
        let rs = rows(&g, None, &HashSet::new(), &reads);
        let mut ks = keys_at(&g, &rs[0], 10.0);
        ks.sort();
        assert_eq!(ks, [(a, "/kind/Chromatic/amount".to_string(), 1), (a, "/params/2".to_string(), 0)]);
        assert_eq!(keys_at(&g, &rs[1], 10.0), [(a, AMOUNT.to_string(), 1)]);
        assert!(keys_at(&g, &rs[1], 20.0).is_empty());
    }

    /// Keys moved in time from where they were at the press: one moved onto another of its curve
    /// replaces it, and moving back does not bring the replaced key back (the curve as it was at
    /// the press is the base, so it is back while the drag goes on).
    #[test]
    fn keys_moved_and_scaled_in_time() {
        let (mut g, a, _, _) = scene();
        let sel: HashSet<KeyRef> = HashSet::from([(a, AMOUNT.to_string(), 0)]);
        let orig = grab(&g, &sel);
        let s = retime(&mut g, &orig, |f| f + 9.0);
        assert_eq!(g.get(a).unwrap().anim[AMOUNT].keys.iter().map(|k| (k.frame, k.value)).collect::<Vec<_>>(), [(10.0, 0.0)]);
        assert_eq!(s, HashSet::from([(a, AMOUNT.to_string(), 0)]));
        // further on, same drag: the key it covered is back
        let s = retime(&mut g, &orig, |f| f + 14.0);
        assert_eq!(g.get(a).unwrap().anim[AMOUNT].keys.iter().map(|k| k.frame).collect::<Vec<_>>(), [10.0, 15.0]);
        assert_eq!(s, HashSet::from([(a, AMOUNT.to_string(), 1)]));
        // all the node's keys scaled twice as long from frame 10
        let all: HashSet<KeyRef> = [(AMOUNT, 0), (AMOUNT, 1), ("/params/2", 0), ("/params/2", 1)].iter().map(|(p, k)| (a, p.to_string(), *k)).collect();
        let orig = grab(&g, &all);
        retime(&mut g, &orig, |f| (10.0 + (f - 10.0) * 2.0).round());
        assert_eq!(g.get(a).unwrap().anim[AMOUNT].keys.iter().map(|k| k.frame).collect::<Vec<_>>(), [10.0, 20.0]);
        assert_eq!(g.get(a).unwrap().anim["/params/2"].keys.iter().map(|k| k.frame).collect::<Vec<_>>(), [10.0, 30.0]);
    }

    /// A Read's bar: slid, its frame offset follows; its ends trim its first and last frames, never
    /// past each other; each drag starts from the Read as it was.
    #[test]
    fn a_read_bar_slid_and_trimmed() {
        let (mut g, _, r, _) = scene();
        let read = |g: &Graph| match &g.get(r).unwrap().kind {
            NodeKind::Read { frame_offset, first, last, .. } => (*frame_offset, *first, *last),
            _ => panic!(),
        };
        let orig = read(&g);
        drag_read(&mut g, r, BarPart::Slide, orig, (1001, 1100), -1000);
        assert_eq!(read(&g), (-1000, None, None));
        drag_read(&mut g, r, BarPart::Slide, orig, (1001, 1100), 5);
        assert_eq!(read(&g), (5, None, None));
        drag_read(&mut g, r, BarPart::First, orig, (1001, 1100), 10);
        assert_eq!(read(&g), (0, Some(1011), None));
        drag_read(&mut g, r, BarPart::Last, orig, (1001, 1100), -500);
        assert_eq!(read(&g), (0, None, Some(1001)));
        // saved and read back
        drag_read(&mut g, r, BarPart::Slide, orig, (1001, 1100), 24);
        let back = Graph::from_ron_str(&g.file_text().unwrap()).unwrap();
        assert!(matches!(back.get(r).unwrap().kind, NodeKind::Read { frame_offset: 24, .. }));
    }

    /// The Dope Sheet's keys, and Alt+D.
    #[test]
    fn the_dope_sheet_keys() {
        let input = |events: Vec<egui::Event>, modifiers: egui::Modifiers| {
            egui::InputState::default().begin_pass(egui::RawInput { events: [vec![egui::Event::ModifiersChanged(modifiers)], events].concat(), ..Default::default() }, false, 1.0, egui::InputOptions::default())
        };
        let key = |k: egui::Key, modifiers: egui::Modifiers| egui::Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers };
        let (ctrl, none) = (egui::Modifiers::COMMAND, egui::Modifiers::NONE);
        assert!(handle_dopesheet_keys(&input(vec![key(egui::Key::A, ctrl)], ctrl)).select_all);
        assert!(handle_dopesheet_keys(&input(vec![egui::Event::Cut], ctrl)).cut);
        assert!(handle_dopesheet_keys(&input(vec![key(egui::Key::Delete, none)], none)).delete);
        assert_eq!(handle_dopesheet_keys(&input(vec![key(egui::Key::R, none)], none)).interp, Some(Interp::CatmullRom));
        let ctx = egui::Context::default();
        let alt = egui::Modifiers::ALT;
        let mut opened = false;
        let _ = crate::test_frame(
            &ctx,
            egui::RawInput { events: vec![egui::Event::ModifiersChanged(alt), key(egui::Key::D, alt)], ..Default::default() },
            |ui| opened = handle_open_key(ui.ctx()),
        );
        assert!(opened);
    }

    /// Replays the gestures in the panel: a click on a key's mark selects it, a drag moves it by
    /// whole frames, Delete removes the selected keys.
    #[test]
    fn click_and_drag_a_key() {
        let (mut g, a, _, _) = scene();
        let reads = HashMap::new();
        let ctx = egui::Context::default();
        let mut ds = DopeSheet::default();
        let screen = egui::Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 400.0));
        let mut rect = Rect::NOTHING;
        let mut run = |g: &mut Graph, ds: &mut DopeSheet, events: Vec<egui::Event>, modifiers: egui::Modifiers| {
            let mut raw = egui::RawInput { screen_rect: Some(screen), events: [vec![egui::Event::ModifiersChanged(modifiers)], events].concat(), ..Default::default() };
            raw.time = Some(ctx.input(|i| i.time) + 0.1);
            let _ = crate::test_frame(&ctx, raw, |ui| {
                rect = ui.max_rect();
                ds.ui(ui, g, &reads, &[], 1, (1, 100));
            });
            rect
        };
        let none = egui::Modifiers::NONE;
        run(&mut g, &mut ds, vec![], none);
        run(&mut g, &mut ds, vec![], none);
        // frame 1 of the « amount » row (the second row)
        let p = Pos2::new(ds.keys_rect.left() + (1.0 - ds.x0) / ds.sx, ds.keys_rect.top() + ROW_H * 1.5);
        let click = |g: &mut Graph, ds: &mut DopeSheet, run: &mut dyn FnMut(&mut Graph, &mut DopeSheet, Vec<egui::Event>, egui::Modifiers) -> Rect, p: Pos2, m: egui::Modifiers| {
            run(g, ds, vec![egui::Event::PointerMoved(p)], m);
            run(g, ds, vec![egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: m }], m);
            run(g, ds, vec![egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: m }], m);
        };
        click(&mut g, &mut ds, &mut run, p, none);
        assert_eq!(ds.sel, HashSet::from([(a, AMOUNT.to_string(), 0)]));
        // Ctrl+click on the node's mark at frame 10: its two keys there added
        let q = Pos2::new(ds.keys_rect.left() + (10.0 - ds.x0) / ds.sx, ds.keys_rect.top() + ROW_H * 0.5);
        click(&mut g, &mut ds, &mut run, q, egui::Modifiers::COMMAND);
        assert_eq!(ds.sel.len(), 3);
        // a click elsewhere: nothing selected; on the key again: it alone
        click(&mut g, &mut ds, &mut run, Pos2::new(p.x + 450.0, p.y + 2.0 * ROW_H), none);
        assert!(ds.sel.is_empty());
        click(&mut g, &mut ds, &mut run, p, none);
        assert_eq!(ds.sel.len(), 1);
        // dragged 4 frames later
        let q = p + Vec2::new(4.0 / ds.sx, 0.0);
        run(&mut g, &mut ds, vec![egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: none }], none);
        run(&mut g, &mut ds, vec![egui::Event::PointerMoved(p + Vec2::new(2.0, 0.0))], none);
        run(&mut g, &mut ds, vec![egui::Event::PointerMoved(q)], none);
        run(&mut g, &mut ds, vec![egui::Event::PointerButton { pos: q, button: egui::PointerButton::Primary, pressed: false, modifiers: none }], none);
        assert_eq!(g.get(a).unwrap().anim[AMOUNT].keys[0].frame, 5.0);
        // Delete, the mouse over the panel
        run(&mut g, &mut ds, vec![egui::Event::Key { key: egui::Key::Delete, physical_key: None, pressed: true, repeat: false, modifiers: none }], none);
        assert_eq!(g.get(a).unwrap().anim[AMOUNT].keys.len(), 1);
    }
}
