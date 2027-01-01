//! PlanarTracker panel (tracking buttons, settings, output, export) and its viewer handles:
//! the tracked polygon (points dragged, Ctrl + click on an edge adds a point, Shift + click
//! removes one, dragging inside moves it) and the plane (four corners, perspective grid).
//! Shapes are edited at any frame: the change is brought back to the base frame.

use crate::i18n::{fill, t};
use crate::tracker_ui::TrackCmd;
use adam_engine::{PlanarParams, PlanarSample};
use eframe::egui::{self, Color32, Pos2, Stroke};

const HIT: f32 = 9.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Grab {
    Region(usize),
    Surface(usize),
    /// The whole polygon.
    Move,
}

pub struct PlanarEdit {
    pub show_surface: bool,
    drag: Option<Grab>,
    last: [f32; 2],
}

impl Default for PlanarEdit {
    fn default() -> Self {
        PlanarEdit { show_surface: true, drag: None, last: [0.0; 2] }
    }
}

/// New PlanarTracker (or one without a polygon): a rectangle at the image centre. Called
/// outside the panel's animation marking pass.
pub fn init_selected(graph: &mut adam_engine::Graph, sources: &[std::sync::Arc<adam_engine::Source>], sel: Option<usize>) {
    let Some(id) = sel else { return };
    let size = graph.passthrough(id).map(|i| graph.size(i, sources));
    if let (Some((w, h)), Some(adam_engine::NodeKind::PlanarTracker(pp))) = (size, graph.get_mut(id).map(|n| &mut n.kind)) {
        pp.init(w, h);
    }
}

/// Panel. `frame`: current frame; `running`: a tracking is in progress; `guides`: the state of
/// each guide model.
pub fn panel(ui: &mut egui::Ui, pp: &mut PlanarParams, ed: &mut PlanarEdit, frame: i32, running: bool, guides: &[(String, crate::track_guide::GuideState)]) -> Option<TrackCmd> {
    crate::sections::band(ui, "Track");
    let mut cmd = None;
    ui.horizontal(|ui| {
        // Each button is also listed under a plain name, so an external agent can press it
        // (list_ui / click_ui) although it shows only an icon.
        let b = |ui: &mut egui::Ui, txt: &str, name: &str, tip: &'static str| {
            let r = ui.add_enabled(!running, egui::Button::new(txt)).on_hover_text(t(tip));
            crate::guide_ui::mark_response(ui, name, &r);
            r.clicked()
        };
        if b(ui, "◀|", "Track one frame backward", "Track the surface one frame backward.") {
            cmd = Some(TrackCmd::Run { dir: -1, single: true });
        }
        if b(ui, "◀", "Track backward", "Track the surface backward (Esc stops).") {
            cmd = Some(TrackCmd::Run { dir: -1, single: false });
        }
        let stop = ui.add_enabled(running, egui::Button::new("■")).on_hover_text(t("Stop tracking (Esc)."));
        crate::guide_ui::mark_response(ui, "Stop tracking", &stop);
        if stop.clicked() {
            cmd = Some(TrackCmd::Stop);
        }
        if b(ui, "▶", "Track forward", "Track the surface forward (Esc stops).") {
            cmd = Some(TrackCmd::Run { dir: 1, single: false });
        }
        if b(ui, "|▶", "Track one frame forward", "Track the surface one frame forward.") {
            cmd = Some(TrackCmd::Run { dir: 1, single: true });
        }
    });
    ui.horizontal(|ui| {
        if crate::guide_ui::button(ui, "Key").on_hover_text(t("Key frame here: the image of this frame becomes the reference of the surface.")).clicked() && !pp.samples.is_empty() {
            let h = pp.h_at(frame);
            let s = 1.0 / if h[2][2].abs() > 1e-12 { h[2][2] } else { 1.0 };
            let flat = [h[0][0] * s, h[0][1] * s, h[0][2] * s, h[1][0] * s, h[1][1] * s, h[1][2] * s, h[2][0] * s, h[2][1] * s, 1.0];
            pp.samples.insert(frame, PlanarSample { h: flat, error: 0.0, key: true });
        }
        crate::guide_ui::menu_button(ui, "Clear", |ui| {
            for (label, dir) in [(t("after this frame"), 1), (t("before this frame"), -1), (t("all (keys kept)"), 0)] {
                if ui.button(label).clicked() {
                    pp.clear_dir(frame, dir);
                    ui.close();
                }
            }
            if crate::guide_ui::button(ui, "all, keys too").clicked() {
                // the shapes stay where they are seen now
                let (r, s) = (pp.region_at(frame), pp.surface_at(frame));
                pp.samples.clear();
                pp.region = r;
                pp.surface = s;
                ui.close();
            }
        });
        ui.add_enabled_ui(!running, |ui| {
            crate::guide_ui::menu_button(ui, "Export", |ui| {
                for (label, stabilize) in [(t("CornerPin (match-move)"), false), (t("CornerPin (stabilize)"), true)] {
                    if ui.button(label).clicked() {
                        cmd = Some(TrackCmd::Export { cornerpin: true, stabilize });
                        ui.close();
                    }
                }
            })
            .response
            .on_hover_text(t("New CornerPin keyed at every tracked frame: the plane at the reference frame moved onto the plane at each frame."));
        });
    });
    ui.horizontal(|ui| {
        crate::guide_ui::checkbox(ui, &mut ed.show_surface, "show the plane");
        if crate::guide_ui::button(ui, "Plane = polygon bounds").on_hover_text(t("Puts the plane's corners on the polygon (four points) or on its bounding box.")).clicked() {
            if pp.region.len() == 4 {
                pp.surface = [pp.region[0], pp.region[1], pp.region[2], pp.region[3]];
            } else if !pp.region.is_empty() {
                let (x0, x1) = (pp.region.iter().map(|p| p[0]).fold(f32::MAX, f32::min), pp.region.iter().map(|p| p[0]).fold(f32::MIN, f32::max));
                let (y0, y1) = (pp.region.iter().map(|p| p[1]).fold(f32::MAX, f32::min), pp.region.iter().map(|p| p[1]).fold(f32::MIN, f32::max));
                pp.surface = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
            }
        }
    });
    match pp.samples.get(&frame) {
        Some(s) if s.key => ui.weak(fill(t("{} tracked frames · key frame here"), &[&pp.samples.len()])),
        Some(s) => ui.weak(fill(t("{} tracked frames · error here {}"), &[&pp.samples.len(), &format!("{:.3}", s.error)])),
        None if pp.samples.is_empty() => ui.weak(t("Place the polygon on a flat surface (points, Ctrl + click on an edge to add one), then ▶.")),
        None => ui.weak(fill(t("{} tracked frames · not tracked here"), &[&pp.samples.len()])),
    };
    crate::sections::band(ui, "Tracking");
    crate::track_guide::row(ui, &mut pp.guide, guides);
    egui::CollapsingHeader::new(t("Tracking settings")).id_salt("pt_settings").show(ui, |ui| {
        crate::knob(ui, &mut pp.error_max, 0.01..=1.0, "max error", 0.35).on_hover_text(t("Tracking stops when the error (1 − correlation with the reference) goes above this."));
        crate::guide_ui::checkbox(ui, &mut pp.adjust_luminance, "adjust for luminance changes").on_hover_text(t("Tolerates brightness and contrast changes of the pattern."));
        crate::guide_ui::checkbox(ui, &mut pp.predict, "predict motion").on_hover_text(t("Starts from the motion of the previous frames."));
        let mut g = pp.grab_every as f32;
        if crate::knob_int(ui, &mut g, 0.0..=50.0, "new reference every (frames)", 0.0).on_hover_text(t("0: the image of the key frames only. Otherwise a new reference every N frames (follows slow changes, but can drift).")).changed() {
            pp.grab_every = g.round().max(0.0) as u32;
        }
    });
    crate::sections::band(ui, "Transform");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "transform");
        ui.selectable_value(&mut pp.mode, "none".to_string(), t("none"));
        ui.selectable_value(&mut pp.mode, "matchmove".to_string(), t("match-move")).on_hover_text(t("Moves the input like the plane (to stick an element onto the surface)."));
        ui.selectable_value(&mut pp.mode, "stabilize".to_string(), t("stabilize")).on_hover_text(t("Cancels the motion of the plane (the surface stays still)."));
    });
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "reference frame");
        crate::numfield::add(ui, egui::DragValue::new(&mut pp.reference_frame).speed(0.2));
        if crate::guide_ui::button(ui, "this frame").clicked() {
            pp.reference_frame = frame;
        }
    })
    .response
    .on_hover_text(t("Frame where the transform is the identity."));
    crate::geo_ui::warp_filter_combo(ui, "pt_filter", &mut pp.filter);
    crate::guide_ui::checkbox(ui, &mut pp.black_outside, "black outside");
    crate::geo_ui::motion_blur_ui(ui, "pt_shutter_mode", &mut pp.motion_samples, &mut pp.shutter, &mut pp.shutter_mode, &mut pp.shutter_offset);
    cmd
}

/// Distance from `p` to the segment a-b.
fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_sq().max(1e-6)).clamp(0.0, 1.0);
    (a + ab * t).distance(p)
}

impl PlanarEdit {
    #[allow(clippy::too_many_arguments)]
    pub fn ui(&mut self, ctx: &egui::Context, resp: &egui::Response, painter: &egui::Painter, pp: &mut PlanarParams, frame: i32, size: (u32, u32), to_img: &dyn Fn(Pos2) -> [f32; 2], to_scr: &dyn Fn([f32; 2]) -> Pos2) {
        let hf = size.1 as f32;
        // y-up points ↔ viewer image (y down)
        let scr = |q: [f32; 2]| to_scr([q[0], hf - q[1]]);
        let region: Vec<Pos2> = pp.region_at(frame).iter().map(|p| scr(*p)).collect();
        let surface: Vec<Pos2> = pp.surface_at(frame).iter().map(|p| scr(*p)).collect();
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let (ctrl, shift) = ctx.input(|i| (i.modifiers.command, i.modifiers.shift));
        // what is under the pointer: plane corners first (when shown), then polygon points, then inside
        let mut hover = None;
        if let Some(m) = pointer {
            if self.show_surface {
                hover = (0..4).find(|&i| surface[i].distance(m) < HIT).map(Grab::Surface);
            }
            if hover.is_none() {
                hover = (0..region.len()).find(|&i| region[i].distance(m) < HIT).map(Grab::Region);
            }
            if hover.is_none() && region.len() >= 3 {
                let poly: Vec<[f64; 2]> = region.iter().map(|p| [p.x as f64, p.y as f64]).collect();
                if adam_engine::planar::inside(&poly, [m.x as f64, m.y as f64]) {
                    hover = Some(Grab::Move);
                }
            }
        }
        if let (true, Some(pos)) = (resp.hovered() && ctx.input(|i| i.pointer.primary_pressed()), pointer) {
            self.last = to_img(pos);
            self.drag = None;
            if ctrl && region.len() >= 2 {
                // new point on the nearest edge
                let n = region.len();
                let (i, d) = (0..n).map(|i| (i, seg_dist(pos, region[i], region[(i + 1) % n]))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                if d < 2.0 * HIT {
                    let ip = to_img(pos);
                    let p = pp.unmap(frame, [ip[0], hf - ip[1]]);
                    pp.region.insert(i + 1, p);
                    self.drag = Some(Grab::Region(i + 1));
                }
            } else if shift {
                if let Some(Grab::Region(i)) = hover {
                    if pp.region.len() > 3 {
                        pp.region.remove(i);
                    }
                }
            } else {
                self.drag = hover;
            }
        }
        if let (true, Some(pos), Some(g)) = (ctx.input(|i| i.pointer.primary_down()), pointer, self.drag) {
            let ip = to_img(pos);
            let (dx, dy) = (ip[0] - self.last[0], -(ip[1] - self.last[1]));
            self.last = ip;
            // the point moved at this frame, brought back to the base frame
            let moved = |pp: &PlanarParams, p: [f32; 2]| {
                let q = pp.map(frame, p);
                pp.unmap(frame, [q[0] + dx, q[1] + dy])
            };
            match g {
                Grab::Region(i) if i < pp.region.len() => pp.region[i] = moved(pp, pp.region[i]),
                Grab::Surface(i) => pp.surface[i] = moved(pp, pp.surface[i]),
                Grab::Move => {
                    let r: Vec<[f32; 2]> = pp.region.iter().map(|p| moved(pp, *p)).collect();
                    pp.region = r;
                }
                _ => {}
            }
        }
        if !ctx.input(|i| i.pointer.primary_down()) {
            self.drag = None;
        }
        if hover.is_some() || self.drag.is_some() {
            ctx.set_cursor_icon(if matches!(hover.or(self.drag), Some(Grab::Move)) { egui::CursorIcon::Move } else { egui::CursorIcon::PointingHand });
        }
        // drawing
        let yellow = Color32::from_rgb(255, 210, 60);
        let blue = Color32::from_rgb(120, 170, 255);
        if region.len() >= 2 {
            painter.add(egui::Shape::closed_line(region.clone(), Stroke::new(1.4, yellow)));
        }
        for (i, p) in region.iter().enumerate() {
            let on = hover == Some(Grab::Region(i)) || self.drag == Some(Grab::Region(i));
            painter.circle_filled(*p, if on { 5.0 } else { 3.5 }, yellow);
        }
        if self.show_surface {
            // perspective grid of the plane (4 × 4 cells), through the plane's homography
            let s = pp.surface_at(frame);
            let q = |u: f32, v: f32| {
                // bilinear in the unit square is not projective: map through the quad's homography
                let cp = adam_engine::CornerPinParams { to: s, from: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], set: true, ..Default::default() };
                cp.matrix(1, 1).map(|m| {
                    let r = adam_engine::warp::apply(&m, [u as f64, v as f64]);
                    scr([r[0] as f32, r[1] as f32])
                })
            };
            let thin = Stroke::new(1.0, blue.gamma_multiply(0.5));
            for k in 1..4 {
                let f = k as f32 / 4.0;
                if let (Some(a), Some(b)) = (q(f, 0.0), q(f, 1.0)) {
                    painter.line_segment([a, b], thin);
                }
                if let (Some(a), Some(b)) = (q(0.0, f), q(1.0, f)) {
                    painter.line_segment([a, b], thin);
                }
            }
            painter.add(egui::Shape::closed_line(surface.clone(), Stroke::new(1.3, blue)));
            for (i, p) in surface.iter().enumerate() {
                let on = hover == Some(Grab::Surface(i)) || self.drag == Some(Grab::Surface(i));
                painter.circle_stroke(*p, if on { 6.0 } else { 4.5 }, Stroke::new(1.5, blue));
                painter.text(*p + egui::vec2(7.0, -7.0), egui::Align2::LEFT_BOTTOM, format!("{}", i + 1), egui::FontId::proportional(12.0), blue);
            }
        }
    }
}
