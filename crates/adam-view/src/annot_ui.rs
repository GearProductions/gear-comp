//! Review annotations, drawn on the image in the viewer: pencil and text, in color.
//! They are in image pixels (they follow zoom and pan), stored per timeline
//! frame, saved with the scene, and never exported (viewer overlay only).

use crate::i18n::t;
use crate::shortcuts::{self as keys, Act};
use adam_engine::Annotation;
use eframe::egui::{self, Color32, FontId, Pos2, Rect, Stroke, Vec2};

pub const ANNOT_COLORS: [[u8; 3]; 6] = [[255, 60, 60], [255, 200, 40], [60, 220, 90], [60, 160, 255], [255, 255, 255], [20, 20, 20]];

#[derive(Clone, Copy, PartialEq)]
pub enum AnnotTool {
    /// Select a placed annotation: move it, edit it, erase it.
    Select,
    Pen,
    Text,
}

pub struct AnnotEdit {
    /// Annotation mode: left click draws (pan with middle click).
    pub on: bool,
    pub show: bool,
    pub tool: AnnotTool,
    pub color: [u8; 3],
    /// Stroke width / text size, in screen points at drawing time.
    pub width: f32,
    pub text_size: f32,
    drawing: bool,
    editing: Option<usize>,
    /// Selected annotation, and last mouse position while it is being moved.
    sel: Option<usize>,
    moving: Option<[f32; 2]>,
    /// Image pixels per screen point (to set the selection's width from the bar).
    img_per_pt: f32,
}

impl Default for AnnotEdit {
    fn default() -> Self {
        AnnotEdit { on: false, show: true, tool: AnnotTool::Pen, color: ANNOT_COLORS[0], width: 3.0, text_size: 22.0, drawing: false, editing: None, sel: None, moving: None, img_per_pt: 1.0 }
    }
}

fn col(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

/// Visible at this frame (without timeline: all).
/// Pencil stroke smoothed for display: Catmull-Rom curve through the recorded points
/// (without it, a loop showed each segment), one sub-point every ~2 screen px.
fn smooth(pts: &[Pos2]) -> Vec<Pos2> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len() * 4);
    out.push(pts[0]);
    for i in 0..pts.len() - 1 {
        let p0 = pts[i.saturating_sub(1)];
        let (p1, p2) = (pts[i], pts[i + 1]);
        let p3 = pts[(i + 2).min(pts.len() - 1)];
        let n = ((p2 - p1).length() / 2.0).ceil().clamp(1.0, 24.0) as usize;
        for k in 1..=n {
            let t = k as f32 / n as f32;
            let (t2, t3) = (t * t, t * t * t);
            let v = (p1.to_vec2() * 2.0
                + (p2 - p0) * t
                + (p0.to_vec2() * 2.0 - p1.to_vec2() * 5.0 + p2.to_vec2() * 4.0 - p3.to_vec2()) * t2
                + (p1.to_vec2() * 3.0 - p0.to_vec2() - p2.to_vec2() * 3.0 + p3.to_vec2()) * t3)
                * 0.5;
            out.push(v.to_pos2());
        }
    }
    out
}

fn visible(a: &Annotation, frame: i32, seq: bool) -> bool {
    !seq || a.frame == frame
}

impl AnnotEdit {
    /// Viewer bar: mode button, then (active mode) tools, colors, size, erase.
    pub fn bar(&mut self, ui: &mut egui::Ui, list: &mut Vec<Annotation>, frame: i32, seq: bool) {
        let n = list.iter().filter(|a| visible(a, frame, seq)).count();
        let label = if n > 0 { format!("✏ {} ({n})", t("Annotate")) } else { format!("✏ {}", t("Annotate")) };
        if ui.selectable_label(self.on, label).on_hover_text(t("Draw on the image (review). Never exported. Middle-click pans.")).clicked() {
            self.on = !self.on;
            self.show = true;
        }
        if !self.on {
            if !list.is_empty() {
                crate::guide_ui::checkbox(ui, &mut self.show, "show");
            }
            return;
        }
        ui.selectable_value(&mut self.tool, AnnotTool::Select, t("⬉ select")).on_hover_text(t("Click an annotation: select · drag: move · double-click a text: edit · Del: erase"));
        ui.selectable_value(&mut self.tool, AnnotTool::Pen, t("pen"));
        ui.selectable_value(&mut self.tool, AnnotTool::Text, t("text"));
        if self.tool != AnnotTool::Select {
            self.sel = None;
        }
        // the selected annotation takes the chosen color and width
        let sel = self.sel.filter(|&k| k < list.len());
        if let Some(k) = sel {
            let a = &list[k];
            if a.text.is_empty() {
                self.width = (a.width / self.img_per_pt).max(1.0);
            } else {
                self.text_size = (a.width / self.img_per_pt).max(8.0);
            }
        }
        for c in ANNOT_COLORS {
            let (r, resp) = ui.allocate_exact_size(Vec2::splat(16.0), egui::Sense::click());
            ui.painter().circle_filled(r.center(), 6.5, col(c));
            if self.color == c {
                ui.painter().circle_stroke(r.center(), 8.0, Stroke::new(1.5, Color32::from_gray(220)));
            }
            if resp.clicked() {
                self.color = c;
                if let Some(k) = sel {
                    list[k].color = c;
                }
            }
        }
        let is_text = sel.map(|k| !list[k].text.is_empty()).unwrap_or(self.tool == AnnotTool::Text);
        let r = if is_text {
            crate::numfield::add(ui, egui::DragValue::new(&mut self.text_size).range(8.0..=120.0).speed(0.2).max_decimals(0).suffix(" pt"))
        } else {
            crate::numfield::add(ui, egui::DragValue::new(&mut self.width).range(1.0..=30.0).speed(0.1).max_decimals(0).suffix(" px"))
        };
        if r.changed() {
            if let Some(k) = sel {
                list[k].width = if is_text { self.text_size } else { self.width } * self.img_per_pt;
            }
        }
        if crate::guide_ui::button_enabled(ui, n > 0, "Clear").on_hover_text(t("Erase the annotations of this frame")).clicked() {
            list.retain(|a| !visible(a, frame, seq));
            self.editing = None;
        }
    }

    /// Mouse (active mode) and annotation drawing. `img_per_pt`: image pixels per screen point.
    #[allow(clippy::too_many_arguments)]
    pub fn ui(&mut self, ctx: &egui::Context, resp: &egui::Response, painter: &egui::Painter, list: &mut Vec<Annotation>, frame: i32, seq: bool, to_img: &dyn Fn(Pos2) -> [f32; 2], to_scr: &dyn Fn([f32; 2]) -> Pos2, img_per_pt: f32) {
        if self.editing.is_some_and(|k| k >= list.len()) {
            self.editing = None;
        }
        if self.sel.is_some_and(|k| k >= list.len() || !visible(&list[k], frame, seq)) {
            self.sel = None;
        }
        self.img_per_pt = img_per_pt;
        // screen area of each annotation (for selection)
        let hit = |a: &Annotation, m: Pos2| -> bool {
            if a.points.is_empty() {
                return false;
            }
            let w = (a.width / img_per_pt).max(0.5);
            if !a.text.is_empty() {
                let g = painter.layout_no_wrap(a.text.clone(), FontId::proportional(w.max(4.0)), Color32::WHITE);
                return Rect::from_min_size(to_scr(a.points[0]), g.size()).expand(4.0).contains(m);
            }
            let pts: Vec<Pos2> = a.points.iter().map(|p| to_scr(*p)).collect();
            let tol = w * 0.5 + 5.0;
            if pts.len() == 1 {
                return pts[0].distance(m) < tol;
            }
            pts.windows(2).any(|s| {
                let (a, b) = (s[0], s[1]);
                let d = b - a;
                let t = ((m - a).dot(d) / d.length_sq().max(1e-6)).clamp(0.0, 1.0);
                (a + d * t).distance(m) < tol
            })
        };
        if self.on {
            if resp.hovered() {
                ctx.set_cursor_icon(match self.tool {
                    AnnotTool::Text => egui::CursorIcon::Text,
                    AnnotTool::Select => egui::CursorIcon::Default,
                    AnnotTool::Pen => egui::CursorIcon::Crosshair,
                });
            }
            match self.tool {
                AnnotTool::Select => {
                    let pressed = ctx.input(|i| i.pointer.primary_pressed()) && resp.hovered();
                    if pressed {
                        if let Some(m) = ctx.input(|i| i.pointer.interact_pos()) {
                            // the most recent above the others
                            self.sel = (0..list.len()).rev().find(|&k| visible(&list[k], frame, seq) && hit(&list[k], m));
                            self.moving = self.sel.map(|_| to_img(m));
                        }
                    }
                    if let (Some(k), Some(last)) = (self.sel, self.moving) {
                        if ctx.input(|i| i.pointer.primary_down()) {
                            if let Some(m) = ctx.input(|i| i.pointer.interact_pos()) {
                                let cur = to_img(m);
                                let d = [cur[0] - last[0], cur[1] - last[1]];
                                for p in list[k].points.iter_mut() {
                                    p[0] += d[0];
                                    p[1] += d[1];
                                }
                                self.moving = Some(cur);
                            }
                        } else {
                            self.moving = None;
                        }
                    }
                    if let Some(k) = self.sel {
                        if resp.double_clicked() && !list[k].text.is_empty() {
                            self.editing = Some(k);
                        }
                        let (del, esc) = ctx.input(|i| (keys::pressed(i, Act::DeleteAnnotation), i.key_pressed(egui::Key::Escape)));
                        if del && self.editing.is_none() && resp.hovered() && !crate::graph_ui::text_field_focused(ctx) {
                            list.remove(k);
                            self.sel = None;
                        } else if esc && self.editing.is_none() {
                            self.sel = None;
                        }
                    }
                }
                AnnotTool::Pen => {
                    if resp.drag_started_by(egui::PointerButton::Primary) {
                        if let Some(p) = resp.interact_pointer_pos() {
                            list.push(Annotation { frame, color: self.color, width: self.width * img_per_pt, points: vec![to_img(p)], text: String::new() });
                            self.drawing = true;
                        }
                    }
                    if self.drawing && resp.dragged_by(egui::PointerButton::Primary) {
                        if let (Some(p), Some(a)) = (resp.interact_pointer_pos(), list.last_mut()) {
                            let q = to_img(p);
                            let min = img_per_pt * 1.5;
                            if a.points.last().is_none_or(|l| (l[0] - q[0]).abs() + (l[1] - q[1]).abs() > min) {
                                a.points.push(q);
                            }
                        }
                    }
                    // single click: a point
                    if resp.clicked_by(egui::PointerButton::Primary) {
                        if let Some(p) = resp.interact_pointer_pos() {
                            list.push(Annotation { frame, color: self.color, width: self.width * img_per_pt, points: vec![to_img(p)], text: String::new() });
                        }
                    }
                    if !ctx.input(|i| i.pointer.primary_down()) {
                        self.drawing = false;
                    }
                }
                AnnotTool::Text => {
                    if resp.clicked_by(egui::PointerButton::Primary) && self.editing.is_none() {
                        if let Some(p) = resp.interact_pointer_pos() {
                            list.push(Annotation { frame, color: self.color, width: self.text_size * img_per_pt, points: vec![to_img(p)], text: String::new() });
                            self.editing = Some(list.len() - 1);
                        }
                    }
                }
            }
        } else {
            self.drawing = false;
        }
        if !self.show && !self.on {
            return;
        }
        // drawing (dark shadow under the stroke to stay readable on any image)
        for (k, a) in list.iter().enumerate() {
            if !visible(a, frame, seq) || a.points.is_empty() || self.editing == Some(k) {
                continue;
            }
            let w = (a.width / img_per_pt).max(0.5);
            if !a.text.is_empty() {
                let at = to_scr(a.points[0]);
                let font = FontId::proportional(w.max(4.0));
                painter.text(at + Vec2::splat(1.0), egui::Align2::LEFT_TOP, &a.text, font.clone(), Color32::from_black_alpha(160));
                painter.text(at, egui::Align2::LEFT_TOP, &a.text, font, col(a.color));
                continue;
            }
            let pts: Vec<Pos2> = smooth(&a.points.iter().map(|p| to_scr(*p)).collect::<Vec<_>>());
            if pts.len() == 1 {
                painter.circle_filled(pts[0], w * 0.5 + 1.0, Color32::from_black_alpha(110));
                painter.circle_filled(pts[0], w * 0.5, col(a.color));
            } else {
                painter.add(egui::Shape::line(pts.clone(), Stroke::new(w + 2.0, Color32::from_black_alpha(110))));
                painter.add(egui::Shape::line(pts, Stroke::new(w, col(a.color))));
            }
        }
        // selected annotation: yellow frame
        if let Some(k) = self.sel.filter(|&k| k < list.len()) {
            let a = &list[k];
            let w = (a.width / img_per_pt).max(0.5);
            let r = if !a.text.is_empty() {
                let g = painter.layout_no_wrap(a.text.clone(), FontId::proportional(w.max(4.0)), Color32::WHITE);
                Rect::from_min_size(to_scr(a.points[0]), g.size())
            } else {
                a.points.iter().fold(Rect::NOTHING, |r, p| r.union(Rect::from_center_size(to_scr(*p), Vec2::ZERO))).expand(w * 0.5)
            };
            painter.rect_stroke(r.expand(5.0), 2.0, Stroke::new(1.5, Color32::from_rgb(255, 220, 80)), egui::StrokeKind::Middle);
        }
        // text being typed
        if let Some(k) = self.editing {
            let a = &mut list[k];
            let at = to_scr(a.points[0]);
            let font = FontId::proportional((a.width / img_per_pt).max(4.0));
            let mut done = false;
            egui::Area::new(egui::Id::new("annot_text")).order(egui::Order::Foreground).fixed_pos(at).show(ctx, |ui| {
                let resp = ui.add(egui::TextEdit::singleline(&mut a.text).font(font).text_color(col(a.color)).frame(egui::Frame::NONE).background_color(Color32::from_black_alpha(90)).desired_width(240.0).hint_text(t("text…")));
                if !resp.has_focus() && !resp.lost_focus() {
                    resp.request_focus();
                }
                if resp.lost_focus() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    done = true;
                }
            });
            if done {
                if list[k].text.trim().is_empty() {
                    list.remove(k);
                }
                self.editing = None;
            }
        }
    }
}
