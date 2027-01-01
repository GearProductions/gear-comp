//! The Measure node's panel (what it reads, the analysis over a frame range, the value at this
//! frame and whether it is up to date) and its viewer handle (the point, or the region's box).

use crate::i18n::{fill, t};
use adam_engine::measure::Freshness;
use adam_engine::MeasureParams;
use eframe::egui::{self, Color32, Pos2, Stroke};

/// What the panel asks the application to do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MeasureCmd {
    /// Analyse frames `first` to `last` (a run in the window, as a tracking).
    Analyse { first: i32, last: i32 },
    Stop,
}

/// What the panel shows besides the settings.
pub struct PanelCtx {
    pub name: String,
    pub frame: i32,
    /// The in / out points, else the shot's range.
    pub in_out: Option<(i32, i32)>,
    /// The input's size (full-resolution pixels).
    pub size: (u32, u32),
    /// A tracking or an analysis runs (of any node): no new analysis starts meanwhile.
    pub running: bool,
    /// The run is this node's analysis: the only one its Stop button stops.
    pub own_run: bool,
    pub freshness: Freshness,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Drag {
    Point,
    /// Region edges (bits: 1 left, 2 right, 4 top, 8 bottom).
    Edge(u8),
    Move,
}

/// The panel's choices and the handle being dragged.
#[derive(Default)]
pub struct MeasureEdit {
    drag: Option<Drag>,
    last: [f32; 2],
    /// The frames an analysis covers: 0 the current frame, 1 the in / out points, 2 the frames
    /// typed (`first` to `to`).
    pub range: u8,
    pub first: i32,
    pub to: i32,
}

/// Grab distance of a handle (screen pixels).
const HIT: f32 = 9.0;

/// Names and tips of the statistics, in the order of `adam_engine::measure::STATISTICS`.
const STATISTICS: [(&str, &str, &str); 4] = [
    ("average", "Average", "The average of each channel."),
    ("minimum", "Minimum", "The lowest value of each channel."),
    ("maximum", "Maximum", "The highest value of each channel."),
    ("luminance", "Luminance", "The average luminance (ACEScg weights) in r, g and b; the average alpha in a."),
];

/// The frames the analysis covers with the range chosen, or None (in / out without a range).
pub fn range_of(ed: &MeasureEdit, frame: i32, in_out: Option<(i32, i32)>) -> Option<(i32, i32)> {
    match ed.range {
        1 => in_out,
        2 => Some((ed.first.min(ed.to), ed.first.max(ed.to))),
        _ => Some((frame, frame)),
    }
}

pub fn panel(ui: &mut egui::Ui, mp: &mut MeasureParams, ed: &mut MeasureEdit, cx: &PanelCtx) -> Option<MeasureCmd> {
    let mut cmd = None;
    let (w, h) = (cx.size.0 as f32, cx.size.1 as f32);
    crate::sections::band(ui, "Measure");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "reads");
        ui.selectable_value(&mut mp.mode, "point".to_string(), t("Point")).on_hover_text(t("The pixel the point lies in."));
        ui.selectable_value(&mut mp.mode, "region".to_string(), t("Region")).on_hover_text(t("The pixels whose centre lies in the rectangle."));
    });
    ui.horizontal_wrapped(|ui| {
        crate::guide_ui::label(ui, "statistic");
        for (key, en, tip) in STATISTICS {
            ui.selectable_value(&mut mp.statistic, key.to_string(), t(en)).on_hover_text(t(tip));
        }
    });
    if mp.mode == "region" {
        let d = MeasureParams::default().area;
        crate::knob(ui, &mut mp.area[0], 0.0..=w.max(1.0), "x", d[0]);
        crate::knob(ui, &mut mp.area[1], 0.0..=h.max(1.0), "y", d[1]);
        crate::knob(ui, &mut mp.area[2], 0.0..=w.max(1.0), "r", d[2]);
        crate::knob(ui, &mut mp.area[3], 0.0..=h.max(1.0), "t", d[3]);
    } else {
        let d = MeasureParams::default().point;
        crate::knob(ui, &mut mp.point[0], 0.0..=w.max(1.0), "x", d[0]);
        crate::knob(ui, &mut mp.point[1], 0.0..=h.max(1.0), "y", d[1]);
    }
    if crate::guide_ui::button(ui, "Centre in the image").on_hover_text(t("The point, or a region a tenth of the image wide, at the image centre.")).clicked() && w > 0.0 {
        centre(mp, cx.size);
    }
    ui.weak(t("Drag the point or the region's edges in the viewer. Full-resolution pixels, y up; keyable, and an expression can make them follow a Tracker."));

    crate::sections::band(ui, "Analysis");
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut ed.range, 0, t("This frame"));
        ui.add_enabled_ui(cx.in_out.is_some(), |ui| ui.selectable_value(&mut ed.range, 1, t("In / out")));
        ui.selectable_value(&mut ed.range, 2, t("Frames"));
    });
    if ed.range == 2 {
        if ed.first == 0 && ed.to == 0 {
            (ed.first, ed.to) = cx.in_out.unwrap_or((cx.frame, cx.frame));
        }
        ui.horizontal(|ui| {
            crate::numfield::add(ui, egui::DragValue::new(&mut ed.first).speed(0.2).prefix(t("from ")));
            crate::numfield::add(ui, egui::DragValue::new(&mut ed.to).speed(0.2).prefix(t("to ")));
        });
    }
    let range = range_of(ed, cx.frame, cx.in_out);
    ui.horizontal(|ui| {
        let go = crate::guide_ui::button_enabled(ui, !cx.running && range.is_some(), "Analyse")
            .on_hover_text(t("Measure every frame of the range at full resolution and key the value there (the viewer follows; Esc stops)."));
        if go.clicked() {
            if let Some((first, last)) = range {
                cmd = Some(MeasureCmd::Analyse { first, last });
            }
        }
        if crate::guide_ui::button_enabled(ui, cx.own_run, "Stop").clicked() {
            cmd = Some(MeasureCmd::Stop);
        }
        if let Some((a, b)) = range {
            ui.weak(if a == b { fill(t("frame {}"), &[&a]) } else { fill(t("frames {} to {}"), &[&a, &b]) });
        }
    });

    crate::sections::band(ui, "Value");
    let v = mp.value;
    ui.horizontal(|ui| {
        // (the swatch shows the value as it is, clipped to the screen's range)
        let c = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
        let (r, _) = ui.allocate_exact_size(egui::vec2(18.0, 18.0), egui::Sense::hover());
        ui.painter().rect_filled(r, 2.0, Color32::from_rgb(c(v[0]), c(v[1]), c(v[2])));
        ui.monospace(value_text(v));
    });
    match cx.freshness {
        Freshness::UpToDate => {
            ui.weak(t("Analysed at this frame."));
        }
        Freshness::Stale => {
            ui.colored_label(crate::theme::accent(), t("Out of date: the image upstream, the pixels read or the statistic changed since this frame was analysed. Analyse again."));
        }
        Freshness::NotAnalysed => {
            ui.weak(t("Not analysed at this frame: the value comes from the analysed frames around it."));
        }
    }
    ui.weak(fill(t("Expressions read it as {}.value.r, .g, .b and .a (or value[0] to value[3]). It is a snapshot, not computed live: analyse again after a change upstream."), &[&cx.name]));
    cmd
}

/// The point at the image centre, or a region a tenth of the image wide around it.
fn centre(mp: &mut MeasureParams, size: (u32, u32)) {
    let (w, h) = (size.0 as f32, size.1 as f32);
    let (cx, cy) = ((w / 2.0).floor(), (h / 2.0).floor());
    let r = (w / 20.0).round().max(1.0);
    mp.point = [cx + 0.5, cy + 0.5];
    mp.area = [cx - r, cy - r, cx + r, cy + r];
}

/// The value as the panel and the viewer write it.
pub fn value_text(v: [f32; 4]) -> String {
    format!("r {:.4}  g {:.4}  b {:.4}  a {:.4}", v[0], v[1], v[2], v[3])
}

/// The message at the end of an analysis: how many frames got a value, and those that did not.
pub fn summary(measured: usize, skipped: &[(i32, String)]) -> String {
    let mut s = fill(t("Analysed {} frame(s)"), &[&measured]);
    if let Some((_, why)) = skipped.first() {
        let frames: Vec<String> = skipped.iter().take(12).map(|(f, _)| f.to_string()).collect();
        let more = if skipped.len() > 12 { "…" } else { "" };
        s.push_str(&fill(t("; without a value: {} ({})"), &[&format!("{}{more}", frames.join(", ")), &crate::i18n::t_dyn(why)]));
    }
    s
}

impl MeasureEdit {
    /// Viewer handle of the selected Measure: its point (a cross on the pixel read) or its
    /// region (a box, edges and inside dragged). Image coordinates of the viewer are y down;
    /// the settings are y up.
    #[allow(clippy::too_many_arguments)]
    pub fn viewer(&mut self, ctx: &egui::Context, resp: &egui::Response, painter: &egui::Painter, mp: &mut MeasureParams, size: (u32, u32), to_img: &dyn Fn(Pos2) -> [f32; 2], to_scr: &dyn Fn([f32; 2]) -> Pos2) {
        let h = size.1 as f32;
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let down = ctx.input(|i| i.pointer.primary_down());
        let pressed = resp.hovered() && ctx.input(|i| i.pointer.primary_pressed());
        let yellow = Color32::from_rgb(255, 210, 60);
        let dark = Stroke::new(3.0, Color32::from_black_alpha(150));
        let lite = Stroke::new(1.2, yellow);
        let anchor = if mp.mode == "region" {
            let a = mp.area;
            let (x0, x1, y0, y1) = (a[0].min(a[2]), a[0].max(a[2]), a[1].min(a[3]), a[1].max(a[3]));
            let r = egui::Rect::from_two_pos(to_scr([x0, h - y1]), to_scr([x1, h - y0]));
            if let (true, Some(pos)) = (pressed, pointer) {
                self.last = to_img(pos);
                let mut e = 0u8;
                for (bit, d) in [(1, pos.x - r.min.x), (2, pos.x - r.max.x), (4, pos.y - r.min.y), (8, pos.y - r.max.y)] {
                    if d.abs() < HIT {
                        e |= bit;
                    }
                }
                self.drag = if e != 0 && r.expand(HIT).contains(pos) {
                    Some(Drag::Edge(e))
                } else if r.contains(pos) {
                    Some(Drag::Move)
                } else {
                    None
                };
            }
            if let (true, Some(pos), Some(d)) = (down, pointer, self.drag) {
                let ip = to_img(pos);
                // whole pixels, as the pixels read are; the rest is kept for the next move
                let (dx, dy) = ((ip[0] - self.last[0]).round(), (-(ip[1] - self.last[1])).round());
                let mut b = [x0, y0, x1, y1];
                match d {
                    Drag::Edge(e) => {
                        if e & 1 != 0 {
                            b[0] = (b[0] + dx).min(b[2] - 1.0);
                        }
                        if e & 2 != 0 {
                            b[2] = (b[2] + dx).max(b[0] + 1.0);
                        }
                        if e & 4 != 0 {
                            b[3] = (b[3] + dy).max(b[1] + 1.0);
                        }
                        if e & 8 != 0 {
                            b[1] = (b[1] + dy).min(b[3] - 1.0);
                        }
                    }
                    _ => b = [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy],
                }
                self.last = [self.last[0] + dx, self.last[1] - dy];
                if b != [x0, y0, x1, y1] {
                    mp.area = b;
                }
            }
            painter.rect_stroke(r, 0.0, dark, egui::StrokeKind::Middle);
            painter.rect_stroke(r, 0.0, lite, egui::StrokeKind::Middle);
            for c in [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom()] {
                painter.rect_filled(egui::Rect::from_center_size(c, egui::vec2(7.0, 7.0)), 1.0, yellow);
            }
            r.left_top()
        } else {
            let p = mp.point;
            let c = to_scr([p[0], h - p[1]]);
            if let (true, Some(pos)) = (pressed, pointer) {
                self.drag = (c.distance(pos) < HIT * 1.5).then_some(Drag::Point);
            }
            if let (true, Some(pos), Some(Drag::Point)) = (down, pointer, self.drag) {
                let ip = to_img(pos);
                // the centre of the pixel under the mouse: the pixel read
                let q = [ip[0].floor() + 0.5, (h - ip[1]).floor() + 0.5];
                if q != mp.point {
                    mp.point = q;
                }
            }
            // the pixel read, and a cross on it
            let px = egui::Rect::from_two_pos(to_scr([p[0].floor(), h - p[1].floor() - 1.0]), to_scr([p[0].floor() + 1.0, h - p[1].floor()]));
            painter.rect_stroke(px, 0.0, lite, egui::StrokeKind::Outside);
            for (a, b) in [(egui::vec2(-12.0, 0.0), egui::vec2(-4.0, 0.0)), (egui::vec2(4.0, 0.0), egui::vec2(12.0, 0.0)), (egui::vec2(0.0, -12.0), egui::vec2(0.0, -4.0)), (egui::vec2(0.0, 4.0), egui::vec2(0.0, 12.0))] {
                painter.line_segment([c + a, c + b], dark);
                painter.line_segment([c + a, c + b], Stroke::new(1.5, yellow));
            }
            c + egui::vec2(10.0, -10.0)
        };
        if !down {
            self.drag = None;
        }
        if self.drag.is_some() || pointer.is_some_and(|m| resp.hovered() && self.near(mp, h, m, to_scr)) {
            ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        painter.text(anchor + egui::vec2(0.0, -4.0), egui::Align2::LEFT_BOTTOM, value_text(mp.value), egui::FontId::monospace(11.0), yellow);
    }

    /// The mouse is over a handle.
    fn near(&self, mp: &MeasureParams, h: f32, m: Pos2, to_scr: &dyn Fn([f32; 2]) -> Pos2) -> bool {
        if mp.mode == "region" {
            let a = mp.area;
            let r = egui::Rect::from_two_pos(to_scr([a[0], h - a[1]]), to_scr([a[2], h - a[3]]));
            r.expand(HIT).contains(m)
        } else {
            to_scr([mp.point[0], h - mp.point[1]]).distance(m) < HIT * 1.5
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::{ConstantParams, Engine, NodeKind};
    use serde_json::json;

    /// The range buttons: this frame, the in / out points, the frames typed (either order).
    #[test]
    fn the_range_chosen() {
        let mut ed = MeasureEdit::default();
        assert_eq!(range_of(&ed, 7, Some((1, 9))), Some((7, 7)));
        ed.range = 1;
        assert_eq!(range_of(&ed, 7, Some((1, 9))), Some((1, 9)));
        assert_eq!(range_of(&ed, 7, None), None);
        ed.range = 2;
        (ed.first, ed.to) = (12, 4);
        assert_eq!(range_of(&ed, 7, None), Some((4, 12)));
    }

    /// The end of an analysis says the frames measured and those without a value.
    #[test]
    fn the_summary() {
        assert_eq!(summary(3, &[]), "Analysed 3 frame(s)");
        let s = summary(2, &[(4, "the point is outside the image (8 × 8)".into()), (5, "x".into())]);
        assert!(s.starts_with("Analysed 2 frame(s); without a value: 4, 5 ("), "{s}");
    }

    /// The agent creates a Measure by its catalogue name, and its help says what it is.
    #[test]
    fn agent_creates_a_measure() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        let cat = crate::graph_ui::agent_catalog(&e);
        let call = |e: &mut Engine, name: &str, a: serde_json::Value| adam_engine::agent::call(e, &cat, name, &a).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert!(call(&mut e, "node_types", json!({})).as_array().unwrap().iter().any(|v| v == "Measure"));
        let c = e.graph.add("c", NodeKind::Constant(Box::new(ConstantParams { color: [0.25, 0.5, 0.75, 1.0], width: 16, height: 16 })), vec![], [0.0, 0.0]);
        let id = call(&mut e, "create_node", json!({"type": "Measure", "inputs": [c]}))["id"].as_u64().unwrap() as usize;
        let d = call(&mut e, "node_details", json!({"id": id}));
        assert_eq!(d["type"], "Measure");
        assert!(d["help"]["what"].as_str().unwrap().contains("snapshot"), "{}", d["help"]);
        call(&mut e, "set_params", json!({"id": id, "changes": [{"path": "/kind/Measure/point", "value": [3.5, 3.5]}]}));
        let r = call(&mut e, "measure_analyze", json!({"id": id, "first": 1, "last": 1}));
        assert_eq!(r["frames"][0]["value"], json!([0.25, 0.5, 0.75, 1.0]), "{r}");
    }
}
