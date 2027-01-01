//! CornerPin panel (the four "to" and "from" points, invert, filter) and its viewer handles:
//! the four points of the edited quad are dragged (numbered 1 to 4: bottom left, bottom right,
//! top right, top left), the other quad is drawn dimmed.

use crate::i18n::t;
use adam_engine::CornerPinParams;
use eframe::egui::{self, Color32, Pos2, Stroke};

const HIT: f32 = 9.0;

#[derive(Default)]
pub struct CornerPinEdit {
    /// Handles move the "from" points (otherwise the "to" points).
    pub edit_from: bool,
    drag: Option<usize>,
    last: [f32; 2],
}

fn quad_ui(ui: &mut egui::Ui, q: &mut [[f32; 2]; 4], prefix: &str, size: (u32, u32)) {
    let (w, h) = (size.0 as f32, size.1 as f32);
    let corners = CornerPinParams::corners(size.0, size.1);
    for (i, p) in q.iter_mut().enumerate() {
        crate::knob(ui, &mut p[0], -w..=2.0 * w, &format!("{prefix}{} x", i + 1), corners[i][0]);
        crate::knob(ui, &mut p[1], -h..=2.0 * h, &format!("{prefix}{} y", i + 1), corners[i][1]);
    }
}

/// `size`: input image. The points are filled with the image corners before the panel (see
/// `init_selected`): changed here, during the animation marking pass, they would be restored.
pub fn panel(ui: &mut egui::Ui, p: &mut CornerPinParams, ed: &mut CornerPinEdit, size: (u32, u32)) {
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "viewer handles");
        ui.selectable_value(&mut ed.edit_from, false, t("to"));
        ui.selectable_value(&mut ed.edit_from, true, t("from"));
    });
    crate::theme::section(ui, t("to"), !ed.edit_from, |ui| quad_ui(ui, &mut p.to, "to", size));
    crate::theme::section(ui, t("from"), ed.edit_from, |ui| quad_ui(ui, &mut p.from, "from", size));
    ui.horizontal_wrapped(|ui| {
        if crate::guide_ui::button(ui, "Copy “to” to “from”").clicked() {
            p.from = p.to;
        }
        if crate::guide_ui::button(ui, "Copy “from” to “to”").clicked() {
            p.to = p.from;
        }
        if crate::guide_ui::button(ui, "“from” = image corners").clicked() {
            p.from = CornerPinParams::corners(size.0, size.1);
        }
    });
    crate::guide_ui::checkbox(ui, &mut p.invert, "invert").on_hover_text(t("Moves the “to” points back onto the “from” points (stabilize)."));
    crate::geo_ui::warp_filter_combo(ui, "cp_filter", &mut p.filter);
    crate::guide_ui::checkbox(ui, &mut p.black_outside, "black outside");
    crate::geo_ui::motion_blur_ui(ui, "cp_shutter_mode", &mut p.motion_samples, &mut p.shutter, &mut p.shutter_mode, &mut p.shutter_offset);
    if p.matrix(size.0, size.1).is_none() {
        ui.colored_label(crate::theme::warn(), t("Flat quad: three points are aligned."));
    }
}

/// New CornerPin (or one whose points are all collapsed): points on the input image corners.
/// Called outside the panel's animation marking pass.
pub fn init_selected(graph: &mut adam_engine::Graph, sources: &[std::sync::Arc<adam_engine::Source>], sel: Option<usize>) {
    let Some(id) = sel else { return };
    let size = graph.passthrough(id).map(|i| graph.size(i, sources));
    if let (Some((w, h)), Some(adam_engine::NodeKind::CornerPin(cp))) = (size, graph.get_mut(id).map(|n| &mut n.kind)) {
        cp.init(w, h);
    }
}

impl CornerPinEdit {
    pub fn ui(&mut self, ctx: &egui::Context, resp: &egui::Response, painter: &egui::Painter, p: &mut CornerPinParams, size: (u32, u32), to_img: &dyn Fn(Pos2) -> [f32; 2], to_scr: &dyn Fn([f32; 2]) -> Pos2) {
        p.init(size.0, size.1);
        let hf = size.1 as f32;
        // y-up points ↔ viewer image (y down)
        let scr = |q: [f32; 2]| to_scr([q[0], hf - q[1]]);
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let edited = if self.edit_from { p.from } else { p.to };
        let hover = pointer.and_then(|m| (0..4).filter(|&i| scr(edited[i]).distance(m) < HIT).min_by(|&a, &b| scr(edited[a]).distance(m).total_cmp(&scr(edited[b]).distance(m))));
        if let (true, Some(pos)) = (resp.hovered() && ctx.input(|i| i.pointer.primary_pressed()), pointer) {
            self.drag = hover;
            self.last = to_img(pos);
        }
        if let (true, Some(pos), Some(k)) = (ctx.input(|i| i.pointer.primary_down()), pointer, self.drag) {
            let ip = to_img(pos);
            let (dx, dy) = (ip[0] - self.last[0], ip[1] - self.last[1]);
            self.last = ip;
            let q = if self.edit_from { &mut p.from } else { &mut p.to };
            q[k][0] += dx;
            q[k][1] -= dy;
        }
        if !ctx.input(|i| i.pointer.primary_down()) {
            self.drag = None;
        }
        if hover.is_some() || self.drag.is_some() {
            ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        // drawing: the other quad dimmed, then the edited one with numbered points
        let yellow = Color32::from_rgb(255, 210, 60);
        let blue = Color32::from_rgb(120, 170, 255);
        let (cur, other, ccur, cother) = if self.edit_from { (p.from, p.to, blue, yellow) } else { (p.to, p.from, yellow, blue) };
        let outline = |q: [[f32; 2]; 4], c: Color32, wdt: f32| {
            let pts: Vec<Pos2> = q.iter().map(|v| scr(*v)).collect();
            painter.add(egui::Shape::closed_line(pts, Stroke::new(wdt, c)));
        };
        outline(other, cother.gamma_multiply(0.45), 1.0);
        outline(cur, ccur, 1.3);
        for (i, q) in cur.iter().enumerate() {
            let c = scr(*q);
            let on = hover == Some(i) || self.drag == Some(i);
            painter.circle_stroke(c, if on { 6.0 } else { 4.5 }, Stroke::new(1.5, ccur));
            painter.text(c + egui::vec2(7.0, -7.0), egui::Align2::LEFT_BOTTOM, format!("{}", i + 1), egui::FontId::proportional(12.0), ccur);
        }
    }
}
