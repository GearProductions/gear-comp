//! Geometry nodes: panels (Transform, Reformat, Crop, Crop Factor, Constant) and
//! handles in the viewer.
//!
//! Transform, as usual: the center cross moves the image (Ctrl: moves the
//! pivot without moving the image), the handle at the end of the arm rotates, the handles at the middle of the
//! sides change the scale (Shift: uniform), dragging in the image moves it, dragging outside
//! the image rotates it. The 4 corners each move freely (free transform).
//! Crop: box edges and corners, dragging inside moves it. Crop Factor: drag the image
//! in the frame (Shift: rotate), framing guides of your choice.

use crate::i18n::{fill, t};
use crate::{knob, knob_dec, knob_int};
use adam_engine::warp::{self, CROP_RATIOS, FILTERS, M3};
use adam_engine::{RampPParams, MaskParams, RawParams, BokehParams, ErodeParams, ConstantParams, CropFactorParams, CropParams, ReformatParams, TransformParams};
use eframe::egui::{self, Color32, Pos2, Stroke};

const HIT: f32 = 9.0;

pub(crate) fn filter_combo(ui: &mut egui::Ui, id: &str, f: &mut String) {
    filter_row(ui, id, f);
}

fn filter_row(ui: &mut egui::Ui, id: &str, f: &mut String) -> egui::Response {
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "filter");
        crate::combo::show(ui, egui::ComboBox::from_id_salt(id).selected_text(f.as_str()), |ui| {
            for name in FILTERS {
                crate::combo::value(ui, f, name.to_string(), name);
            }
        });
    })
    .response
}

/// Filter of a warp node that concatenates (Transform, CornerPin, Reformat, trackers).
pub(crate) fn warp_filter_combo(ui: &mut egui::Ui, id: &str, f: &mut String) {
    filter_row(ui, id, f).on_hover_text(t("Stacked Transform, CornerPin, Reformat and Tracker nodes are computed together: the image is filtered once, with the filter of the last node."));
}

/// 2D motion blur of a warp node (the knobs of Render3D): instants, shutter length and
/// placement. `id`: unique salt of the panel.
pub(crate) fn motion_blur_ui(ui: &mut egui::Ui, id: &str, samples: &mut u32, shutter: &mut f32, mode: &mut String, offset: &mut f32) {
    crate::theme::section(ui, t("Motion blur"), *samples > 1, |ui| {
        let mut ms = *samples as f32;
        if knob_int(ui, &mut ms, 1.0..=32.0, t("samples"), 1.0).on_hover_text(t("Instants rendered over the shutter and averaged (1: no motion blur).")).changed() {
            *samples = ms.round().clamp(1.0, 64.0) as u32;
        }
        if *samples > 1 {
            knob(ui, shutter, 0.0..=2.0, t("shutter"), 0.5).on_hover_text(t("Shutter length in frames (0.5 = 180°)."));
            const MODES: [&str; 4] = ["centred", "start", "end", "custom"];
            let cur = MODES.iter().find(|m| **m == mode.as_str()).map_or("centred", |m| *m);
            crate::combo::show(ui, egui::ComboBox::from_id_salt(id).selected_text(t(cur)), |ui| {
                for m in MODES {
                    crate::combo::value(ui, mode, m.to_string(), t(m));
                }
            });
            if mode == "custom" {
                knob(ui, offset, -2.0..=1.0, t("shutter offset"), -0.25).on_hover_text(t("Shutter start in frames from the frame (−0.25 with 0.5: centred)."));
            }
            ui.weak(t("The motion of the warp nodes concatenated above this one is blurred too."));
        }
    });
}

/// `size`: input image; `out`: output format (that of the image the Transform
/// is placed on, if any), which bounds the moves.
pub fn transform_panel(ui: &mut egui::Ui, tp: &mut TransformParams, size: (u32, u32), out: (u32, u32)) {
    let (w, h) = (size.0 as f32, size.1 as f32);
    let (mw, mh) = (w.max(out.0 as f32), h.max(out.1 as f32));
    crate::theme::section(ui, t("Transform"), true, |ui| {
        knob(ui, &mut tp.translate[0], -mw..=mw, t("translate x"), 0.0);
        knob(ui, &mut tp.translate[1], -mh..=mh, t("translate y"), 0.0);
        knob(ui, &mut tp.rotate, -180.0..=180.0, t("rotate"), 0.0);
        // uniform scale: during animation marking, values are markers
        // (all different); the panel shape stays that of the last normal frame
        // (otherwise it changes every frame and the panel flickers)
        let uni_id = ui.id().with("tr_uniform");
        let mut uni = if crate::anim_ui::probing() {
            ui.data(|d| d.get_temp::<bool>(uni_id)).unwrap_or((tp.scale[0] - tp.scale[1]).abs() < 1e-6)
        } else {
            let u = (tp.scale[0] - tp.scale[1]).abs() < 1e-6;
            ui.data_mut(|d| d.insert_temp(uni_id, u));
            u
        };
        if uni {
            let mut s = tp.scale[0];
            if knob(ui, &mut s, 0.0..=4.0, t("scale"), 1.0).changed() {
                tp.scale = [s, s];
            }
        } else {
            knob(ui, &mut tp.scale[0], 0.0..=4.0, t("scale w"), 1.0);
            knob(ui, &mut tp.scale[1], 0.0..=4.0, t("scale h"), 1.0);
        }
        if crate::guide_ui::checkbox(ui, &mut uni, "uniform scale").changed() && uni {
            tp.scale[1] = tp.scale[0];
        } else if !uni && !crate::anim_ui::probing() && (tp.scale[0] - tp.scale[1]).abs() < 1e-6 {
            // split w / h: the unchecked box keeps the value, both knobs appear
            tp.scale[1] += 1e-5;
        }
        knob(ui, &mut tp.skew[0], -2.0..=2.0, t("skew X"), 0.0);
        knob(ui, &mut tp.skew[1], -2.0..=2.0, t("skew Y"), 0.0);
        let mut c = tp.center.unwrap_or([w / 2.0, h / 2.0]);
        let a = knob(ui, &mut c[0], 0.0..=w, t("center x"), w / 2.0).changed();
        let b = knob(ui, &mut c[1], 0.0..=h, t("center y"), h / 2.0).changed();
        if a || b {
            tp.center = Some(c);
        }
        warp_filter_combo(ui, "tr_filter", &mut tp.filter);
        ui.horizontal(|ui| {
            crate::guide_ui::checkbox(ui, &mut tp.black_outside, "black outside");
            crate::guide_ui::checkbox(ui, &mut tp.invert, "invert");
        });
    });
    crate::theme::section(ui, t("Free transform (4 corners)"), true, |ui| {
        let mut on = tp.corners.is_some();
        if crate::guide_ui::checkbox(ui, &mut on, "move the 4 corners independently").changed() {
            tp.corners = if on { Some([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]) } else { None };
        }
        if tp.corners.is_some() {
            ui.weak(t("Drag the corners in the viewer."));
            if crate::guide_ui::button(ui, "Reset corners").clicked() {
                tp.corners = Some([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]);
            }
        }
    });
    motion_blur_ui(ui, "tr_shutter_mode", &mut tp.motion_samples, &mut tp.shutter, &mut tp.shutter_mode, &mut tp.shutter_offset);
}

const FORMATS: [(&str, u32, u32); 9] = [
    ("HD 1920×1080", 1920, 1080),
    ("UHD 3840×2160", 3840, 2160),
    ("2K DCI 2048×1080", 2048, 1080),
    ("4K DCI 4096×2160", 4096, 2160),
    ("8K 8192×4320", 8192, 4320),
    ("8192×5456", 8192, 5456),
    ("Square 2048", 2048, 2048),
    ("Instagram 1080×1350", 1080, 1350),
    ("Story 1080×1920", 1080, 1920),
];

pub fn reformat_panel(ui: &mut egui::Ui, rp: &mut ReformatParams, size: (u32, u32)) {
    crate::sections::band(ui, "Format");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "type");
        ui.selectable_value(&mut rp.mode, "format".into(), t("to format"));
        ui.selectable_value(&mut rp.mode, "scale".into(), t("scale"));
    });
    if rp.mode == "scale" {
        let mut uni = (rp.scale[0] - rp.scale[1]).abs() < 1e-6;
        if uni {
            let mut s = rp.scale[0];
            if knob(ui, &mut s, 0.05..=4.0, t("scale"), 0.5).changed() {
                rp.scale = [s, s];
            }
        } else {
            knob(ui, &mut rp.scale[0], 0.05..=4.0, t("scale w"), 0.5);
            knob(ui, &mut rp.scale[1], 0.05..=4.0, t("scale h"), 0.5);
        }
        if crate::guide_ui::checkbox(ui, &mut uni, "uniform scale").changed() && uni {
            rp.scale[1] = rp.scale[0];
        } else if !uni && (rp.scale[0] - rp.scale[1]).abs() < 1e-6 {
            rp.scale[1] += 1e-4;
        }
    } else {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "format");
            crate::combo::show(ui, egui::ComboBox::from_id_salt("rf_fmt").selected_text(format!("{}×{}", rp.width, rp.height)), |ui| {
                for (name, fw, fh) in FORMATS {
                    if crate::combo::label(ui, rp.width == fw && rp.height == fh, name) {
                        rp.width = fw;
                        rp.height = fh;
                    }
                }
                if crate::combo::label(ui, false, format!("{} ({}×{})", t("input"), size.0, size.1)) {
                    rp.width = size.0;
                    rp.height = size.1;
                }
            });
        });
        ui.horizontal(|ui| {
            crate::numfield::add(ui, egui::DragValue::new(&mut rp.width).range(1..=32768).prefix("w "));
            crate::numfield::add(ui, egui::DragValue::new(&mut rp.height).range(1..=32768).prefix("h "));
        });
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "resize type");
        const RESIZE: [&str; 6] = ["none", "width", "height", "fit", "fill", "distort"];
        let cur = RESIZE.iter().find(|r| **r == rp.resize).map(|r| t(r)).unwrap_or("width");
        crate::combo::show(ui, egui::ComboBox::from_id_salt("rf_resize").selected_text(cur), |ui| {
            for r in RESIZE {
                crate::combo::value(ui, &mut rp.resize, r.to_string(), t(r));
            }
        });
    });
    ui.horizontal(|ui| {
        let rp = &mut *rp;
        crate::guide_ui::checkbox(ui, &mut rp.center, "center");
        crate::guide_ui::checkbox(ui, &mut rp.flip, "flip");
        crate::guide_ui::checkbox(ui, &mut rp.flop, "flop");
    });
    warp_filter_combo(ui, "rf_filter", &mut rp.filter);
    crate::guide_ui::checkbox(ui, &mut rp.black_outside, "black outside");
    let (ow, oh) = warp::output_size(&adam_engine::NodeKind::Reformat(Box::new(rp.clone())), size.0, size.1).unwrap_or(size);
    ui.weak(format!("{} {}×{} → {}×{}", t("format:"), size.0, size.1, ow, oh));
}

pub fn crop_panel(ui: &mut egui::Ui, cp: &mut CropParams, size: (u32, u32)) {
    crate::sections::band(ui, "Box");
    let (w, h) = (size.0 as f32, size.1 as f32);
    let mut a = cp.area.unwrap_or([0.0, 0.0, w, h]);
    let mut ch = false;
    ch |= knob(ui, &mut a[0], 0.0..=w, "x", 0.0).changed();
    ch |= knob(ui, &mut a[1], 0.0..=h, "y", 0.0).changed();
    ch |= knob(ui, &mut a[2], 0.0..=w, "r", w).changed();
    ch |= knob(ui, &mut a[3], 0.0..=h, "t", h).changed();
    if ch {
        cp.area = Some(a);
    }
    knob(ui, &mut cp.softness, 0.0..=200.0, t("softness"), 0.0);
    crate::guide_ui::checkbox(ui, &mut cp.reformat, "reformat (the format becomes the box)");
    if crate::guide_ui::button(ui, "Reset to the image").clicked() {
        cp.area = None;
    }
    ui.weak(t("Drag the box edges and corners in the viewer."));
}

fn ratio_label(r: &str) -> String {
    match r {
        "full" => t("Full res").to_string(),
        "custom" => t("Custom").to_string(),
        r => r.replace(':', "/"),
    }
}

pub fn crop_factor_panel(ui: &mut egui::Ui, cf: &mut CropFactorParams, size: (u32, u32), guides: &mut Guides) {
    crate::sections::band(ui, "Crop factor");
    ui.horizontal_wrapped(|ui| {
        for r in CROP_RATIOS {
            ui.selectable_value(&mut cf.ratio, r.to_string(), ratio_label(r));
        }
    });
    if cf.ratio == "custom" {
        ui.horizontal(|ui| {
            crate::numfield::add(ui, egui::DragValue::new(&mut cf.custom[0]).range(0.01..=100.0).speed(0.05).prefix(t("width ")));
            crate::numfield::add(ui, egui::DragValue::new(&mut cf.custom[1]).range(0.01..=100.0).speed(0.05).prefix(t("height ")));
        });
    }
    let (w, h) = (size.0 as f32, size.1 as f32);
    knob(ui, &mut cf.translate[0], -w..=w, t("translate x"), 0.0);
    knob(ui, &mut cf.translate[1], -h..=h, t("translate y"), 0.0);
    knob(ui, &mut cf.rotate, -45.0..=45.0, t("rotate"), 0.0);
    knob(ui, &mut cf.scale, 0.1..=1.0, t("frame size"), 1.0);
    filter_combo(ui, "cf_filter", &mut cf.filter);
    let (ow, oh) = warp::output_size(&adam_engine::NodeKind::CropFactor(Box::new(cf.clone())), size.0, size.1).unwrap_or(size);
    ui.weak(format!("{} {}×{}", t("output:"), ow, oh));
    ui.weak(t("In the viewer: drag to move the image in the frame, Shift+drag to rotate."));
    guides_panel(ui, guides);
}

pub fn constant_panel(ui: &mut egui::Ui, cp: &mut ConstantParams, project: (u32, u32), reads: &[(String, u32, u32)]) {
    crate::sections::band(ui, "Colour & format");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "color");
        // color (rgb) and alpha separate: an alpha at 0 must not erase the chosen tint
        let id = egui::Id::new(("constant_color", &cp.color as *const [f32; 4] as usize));
        crate::color_picker::button(ui, id, &mut cp.color, 1.0, false, crate::i18n::t("Colour"));
    });
    for (k, name) in ["r", "g", "b", "a"].iter().enumerate() {
        knob(ui, &mut cp.color[k], 0.0..=1.0, name, if k == 3 { 1.0 } else { 0.0 });
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "format");
        let cur = if cp.width == 0 { format!("{} ({}×{})", t("auto (merged image, else project)"), project.0, project.1) } else { format!("{}×{}", cp.width, cp.height) };
        crate::combo::show(ui, egui::ComboBox::from_id_salt("cst_fmt").selected_text(cur), |ui| {
            if crate::combo::label(ui, cp.width == 0, format!("{} ({}×{})", t("auto (merged image, else project)"), project.0, project.1)) {
                cp.width = 0;
                cp.height = 0;
            }
            // the format of each image in the graph
            if !reads.is_empty() {
                ui.separator();
                for (name, fw, fh) in reads {
                    if crate::combo::label(ui, cp.width == *fw && cp.height == *fh, format!("{name} ({fw}×{fh})")) {
                        cp.width = *fw;
                        cp.height = *fh;
                    }
                }
                ui.separator();
            }
            for (name, fw, fh) in FORMATS {
                if crate::combo::label(ui, cp.width == fw && cp.height == fh, name) {
                    cp.width = fw;
                    cp.height = fh;
                }
            }
        });
    });
}

// ------------------------------------------------------------------ viewer --

#[derive(Clone, Copy)]
enum Drag {
    Corner(usize),
    Center,
    Pivot,
    Rotate { start: f64, base: f32 },
    Scale { axis: usize, d0: f64, base: [f32; 2] },
    Move,
    CropEdge(u8),
    CropMove,
    CfMove,
    CfRotate { x0: f32, base: f32 },
}

#[derive(Default)]
pub struct GeoEdit {
    drag: Option<Drag>,
    last: [f32; 2],
    /// Crop Factor framing guides (set in its panel).
    pub guides: Guides,
}

fn ap(m: &M3, p: [f64; 2]) -> [f64; 2] {
    warp::apply(m, p)
}

impl GeoEdit {
    /// Transform handles. Viewer image coordinates (y down); `size` = format.
    pub fn transform(
        &mut self,
        ctx: &egui::Context,
        resp: &egui::Response,
        painter: &egui::Painter,
        tp: &mut TransformParams,
        size: (u32, u32),
        to_img: &dyn Fn(Pos2) -> [f32; 2],
        to_scr: &dyn Fn([f32; 2]) -> Pos2,
    ) {
        let (w, h) = size;
        let hf = h as f64;
        // y-up coordinates ↔ viewer image (y down)
        let n2i = |p: [f64; 2]| [p[0] as f32, (hf - p[1]) as f32];
        let i2n = |p: [f32; 2]| [p[0] as f64, hf - p[1] as f64];
        let f = warp::transform_matrix(tp, w, h);
        let a = warp::affine_matrix(tp, w, h);
        let rect = [[0.0, 0.0], [w as f64, 0.0], [w as f64, h as f64], [0.0, h as f64]];
        let corners_n: Vec<[f64; 2]> = match tp.corners {
            Some(c) => c.iter().map(|p| ap(&a, [p[0] as f64, p[1] as f64])).collect(),
            None => rect.iter().map(|p| ap(&f, *p)).collect(),
        };
        let corners: Vec<Pos2> = corners_n.iter().map(|p| to_scr(n2i(*p))).collect();
        let c0 = warp::center_of(tp, w, h);
        let center_n = [c0[0] + tp.translate[0] as f64, c0[1] + tp.translate[1] as f64];
        let center = to_scr(n2i(center_n));
        let arm_len = 70.0;
        // rotation arm: in the direction of the rotated x axis (screen: y down)
        let ang = (tp.rotate as f64).to_radians();
        let arm = center + egui::vec2(ang.cos() as f32, -(ang.sin() as f32)) * arm_len;
        let mids: Vec<(usize, Pos2)> = if tp.corners.is_none() {
            vec![(0, corners[1].lerp(corners[2], 0.5)), (0, corners[3].lerp(corners[0], 0.5)), (1, corners[2].lerp(corners[3], 0.5)), (1, corners[0].lerp(corners[1], 0.5))]
        } else {
            vec![]
        };
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let (ctrl, shift) = ctx.input(|i| (i.modifiers.command, i.modifiers.shift));
        let inside = |p: Pos2| {
            // point in the quadrilateral (convex or nearly)
            let mut sgn = 0.0f32;
            for k in 0..4 {
                let (q0, q1) = (corners[k], corners[(k + 1) % 4]);
                let c = (q1 - q0).x * (p - q0).y - (q1 - q0).y * (p - q0).x;
                if c.abs() > 1e-6 {
                    if sgn == 0.0 {
                        sgn = c.signum();
                    } else if c.signum() != sgn {
                        return false;
                    }
                }
            }
            true
        };
        if let (true, Some(pos)) = (resp.hovered() && ctx.input(|i| i.pointer.primary_pressed()), pointer) {
            self.last = to_img(pos);
            let corner = corners.iter().position(|c| c.distance(pos) < HIT);
            let mid = mids.iter().find(|(_, m)| m.distance(pos) < HIT).map(|(ax, _)| *ax);
            self.drag = Some(if let Some(k) = corner {
                Drag::Corner(k)
            } else if arm.distance(pos) < HIT {
                Drag::Rotate { start: ((pos.y - center.y) as f64).atan2((pos.x - center.x) as f64), base: tp.rotate }
            } else if center.distance(pos) < HIT * 1.4 {
                if ctrl {
                    Drag::Pivot
                } else {
                    Drag::Center
                }
            } else if let Some(axis) = mid {
                let d0 = (pos - center).length() as f64;
                Drag::Scale { axis, d0: d0.max(1.0), base: tp.scale }
            } else if inside(pos) {
                Drag::Move
            } else {
                Drag::Rotate { start: ((pos.y - center.y) as f64).atan2((pos.x - center.x) as f64), base: tp.rotate }
            });
        }
        let down = ctx.input(|i| i.pointer.primary_down());
        if let (true, Some(pos), Some(d)) = (down, pointer, self.drag) {
            let ip = to_img(pos);
            let dl = [ip[0] - self.last[0], -(ip[1] - self.last[1])];
            match d {
                Drag::Corner(k) => {
                    let mut c = tp.corners.unwrap_or([[0.0, 0.0], [w as f32, 0.0], [w as f32, h as f32], [0.0, h as f32]]);
                    if let Some(ai) = warp::inv(&a) {
                        let q = ap(&ai, i2n(ip));
                        c[k] = [q[0] as f32, q[1] as f32];
                    }
                    tp.corners = Some(c);
                }
                Drag::Center | Drag::Move => {
                    tp.translate[0] += dl[0];
                    tp.translate[1] += dl[1];
                }
                Drag::Pivot => {
                    // the pivot moves, the image stays: t' = t + (I − L)(c − c')
                    let c = warp::center_of(tp, w, h);
                    let nc = [c[0] + dl[0] as f64, c[1] + dl[1] as f64];
                    let (dx, dy) = (c[0] - nc[0], c[1] - nc[1]);
                    let lx = a[0][0] * dx + a[0][1] * dy;
                    let ly = a[1][0] * dx + a[1][1] * dy;
                    tp.translate[0] += (dx - lx) as f32;
                    tp.translate[1] += (dy - ly) as f32;
                    tp.center = Some([nc[0] as f32, nc[1] as f32]);
                }
                Drag::Rotate { start, base } => {
                    let now = ((pos.y - center.y) as f64).atan2((pos.x - center.x) as f64);
                    let mut r = base - (now - start).to_degrees() as f32;
                    if shift {
                        r = (r / 15.0).round() * 15.0;
                    }
                    tp.rotate = (r + 180.0).rem_euclid(360.0) - 180.0;
                }
                Drag::Scale { axis, d0, base } => {
                    let k = ((pos - center).length() as f64 / d0) as f32;
                    if shift {
                        tp.scale = [base[0] * k, base[1] * k];
                    } else {
                        tp.scale[axis] = base[axis] * k;
                    }
                }
                _ => {}
            }
            self.last = ip;
        }
        if !down {
            self.drag = None;
        }
        // --- drawing ---
        // kept light, the image shows through (the grab areas above do not depend on the drawing)
        let blue = Color32::from_rgba_unmultiplied(120, 190, 255, 170);
        let dark = Stroke::new(2.0, Color32::from_black_alpha(90));
        let lite = Stroke::new(1.0, blue);
        for k in 0..4 {
            painter.line_segment([corners[k], corners[(k + 1) % 4]], dark);
            painter.line_segment([corners[k], corners[(k + 1) % 4]], lite);
        }
        for c in &corners {
            let r = egui::Rect::from_center_size(*c, egui::vec2(7.0, 7.0));
            painter.rect_filled(r, 1.0, Color32::from_black_alpha(110));
            painter.rect_stroke(r, 1.0, Stroke::new(1.0, Color32::from_white_alpha(200)), egui::StrokeKind::Inside);
        }
        for (_, m) in &mids {
            painter.circle_filled(*m, 3.0, blue);
        }
        painter.line_segment([center, arm], lite);
        painter.circle_filled(arm, 4.0, Color32::from_rgba_unmultiplied(255, 200, 80, 200));
        // centre: a small cross with a dot, no ring
        let cross = Stroke::new(1.0, Color32::from_white_alpha(150));
        for (a, b) in [(egui::vec2(6.0, 0.0), egui::vec2(-6.0, 0.0)), (egui::vec2(0.0, 6.0), egui::vec2(0.0, -6.0))] {
            painter.line_segment([center + a, center + b], dark);
            painter.line_segment([center + a, center + b], cross);
        }
        painter.circle_filled(center, 1.5, Color32::from_white_alpha(180));
    }

    /// Crop box (without reformat: coordinates of the viewed image).
    pub fn crop(
        &mut self,
        ctx: &egui::Context,
        resp: &egui::Response,
        painter: &egui::Painter,
        cp: &mut CropParams,
        size: (u32, u32),
        to_img: &dyn Fn(Pos2) -> [f32; 2],
        to_scr: &dyn Fn([f32; 2]) -> Pos2,
    ) {
        let (w, h) = (size.0 as f32, size.1 as f32);
        let a = cp.area.unwrap_or([0.0, 0.0, w, h]);
        // screen: x0 left, x1 right, y top (t), y bottom (y)
        let tl = to_scr([a[0], h - a[3]]);
        let br = to_scr([a[2], h - a[1]]);
        let r = egui::Rect::from_two_pos(tl, br);
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        if let (true, Some(pos)) = (resp.hovered() && ctx.input(|i| i.pointer.primary_pressed()), pointer) {
            self.last = to_img(pos);
            // bits: 1 left, 2 right, 4 top, 8 bottom
            let mut e = 0u8;
            if (pos.x - r.min.x).abs() < HIT {
                e |= 1;
            }
            if (pos.x - r.max.x).abs() < HIT {
                e |= 2;
            }
            if (pos.y - r.min.y).abs() < HIT {
                e |= 4;
            }
            if (pos.y - r.max.y).abs() < HIT {
                e |= 8;
            }
            let near = r.expand(HIT).contains(pos);
            self.drag = if e != 0 && near {
                Some(Drag::CropEdge(e))
            } else if r.contains(pos) {
                Some(Drag::CropMove)
            } else {
                None
            };
        }
        let down = ctx.input(|i| i.pointer.primary_down());
        if let (true, Some(pos), Some(d)) = (down, pointer, self.drag) {
            let ip = to_img(pos);
            let (dx, dy) = (ip[0] - self.last[0], -(ip[1] - self.last[1]));
            let mut b = a;
            match d {
                Drag::CropEdge(e) => {
                    if e & 1 != 0 {
                        b[0] = (b[0] + dx).min(b[2] - 1.0).round();
                    }
                    if e & 2 != 0 {
                        b[2] = (b[2] + dx).max(b[0] + 1.0).round();
                    }
                    if e & 4 != 0 {
                        b[3] = (b[3] + dy).max(b[1] + 1.0).round();
                    }
                    if e & 8 != 0 {
                        b[1] = (b[1] + dy).min(b[3] - 1.0).round();
                    }
                    // the edge follows the mouse (rounded to the pixel): only the remainder is kept
                    self.last = [
                        if e & 3 != 0 { self.last[0] + (if e & 1 != 0 { b[0] - a[0] } else { b[2] - a[2] }) } else { ip[0] },
                        if e & 12 != 0 { self.last[1] - (if e & 4 != 0 { b[3] - a[3] } else { b[1] - a[1] }) } else { ip[1] },
                    ];
                }
                Drag::CropMove => {
                    let (rx, ry) = (dx.round(), dy.round());
                    b = [b[0] + rx, b[1] + ry, b[2] + rx, b[3] + ry];
                    self.last = [self.last[0] + rx, self.last[1] - ry];
                }
                _ => {}
            }
            if b != a {
                cp.area = Some(b);
            }
        }
        if !down {
            self.drag = None;
        }
        let dark = Stroke::new(3.0, Color32::from_black_alpha(150));
        let lite = Stroke::new(1.2, Color32::from_rgb(255, 200, 80));
        painter.rect_stroke(r, 0.0, dark, egui::StrokeKind::Middle);
        painter.rect_stroke(r, 0.0, lite, egui::StrokeKind::Middle);
        for c in [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom()] {
            painter.rect_filled(egui::Rect::from_center_size(c, egui::vec2(8.0, 8.0)), 1.0, Color32::from_rgb(255, 200, 80));
        }
    }

    /// Crop Factor: the viewed image is the frame; dragging moves the image, Shift rotates. Rule-of-thirds grid.
    pub fn crop_factor(
        &mut self,
        ctx: &egui::Context,
        resp: &egui::Response,
        painter: &egui::Painter,
        cf: &mut CropFactorParams,
        out: (u32, u32),
        to_img: &dyn Fn(Pos2) -> [f32; 2],
        to_scr: &dyn Fn([f32; 2]) -> Pos2,
    ) {
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let shift = ctx.input(|i| i.modifiers.shift);
        if let (true, Some(pos)) = (resp.hovered() && ctx.input(|i| i.pointer.primary_pressed()), pointer) {
            self.last = to_img(pos);
            self.drag = Some(if shift { Drag::CfRotate { x0: pos.x, base: cf.rotate } } else { Drag::CfMove });
        }
        let down = ctx.input(|i| i.pointer.primary_down());
        if let (true, Some(pos), Some(d)) = (down, pointer, self.drag) {
            let ip = to_img(pos);
            match d {
                Drag::CfMove => {
                    cf.translate[0] += ip[0] - self.last[0];
                    cf.translate[1] -= ip[1] - self.last[1];
                }
                Drag::CfRotate { x0, base } => cf.rotate = (base + (pos.x - x0) * 0.1).clamp(-45.0, 45.0),
                _ => {}
            }
            self.last = ip;
        }
        if !down {
            self.drag = None;
        }
        let (w, h) = (out.0 as f32, out.1 as f32);
        let r = egui::Rect::from_two_pos(to_scr([0.0, 0.0]), to_scr([w, h]));
        draw_guides(painter, r, &self.guides);
        painter.rect_stroke(r, 0.0, Stroke::new(1.5, Color32::from_rgb(255, 200, 80)), egui::StrokeKind::Middle);
    }
}

pub fn erode_panel(ui: &mut egui::Ui, ep: &mut ErodeParams) {
    crate::sections::band(ui, "Erode");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "type");
        ui.selectable_value(&mut ep.mode, "filter".into(), t("filter (smooth)"));
        ui.selectable_value(&mut ep.mode, "fast".into(), t("fast (min / max)"));
    });
    knob(ui, &mut ep.size, -20.0..=20.0, t("size"), 1.0);
    ui.weak(t("positive: the matte shrinks; negative: it grows"));
    if ep.mode == "filter" {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "filter");
            for f in adam_engine::morph::ERODE_FILTERS {
                ui.selectable_value(&mut ep.filter, f.to_string(), f);
            }
        });
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "channels");
        for c in ["alpha", "rgb", "rgba"] {
            ui.selectable_value(&mut ep.channels, c.to_string(), c);
        }
    });
}

fn choice(ui: &mut egui::Ui, label: &'static str, v: &mut String, opts: &[(&'static str, &'static str)]) {
    ui.horizontal_wrapped(|ui| {
        ui.label(t(label));
        for (k, name) in opts {
            ui.selectable_value(v, k.to_string(), t(name));
        }
    });
}

/// A Bokeh lens setting: greyed with the linked camera's value when the camera gives it.
fn lens_knob(ui: &mut egui::Ui, v: &mut f32, from: Option<f64>, range: std::ops::RangeInclusive<f32>, label: &str, default: f32, decimals: usize) {
    match from {
        Some(c) => {
            let mut c = c as f32;
            ui.add_enabled_ui(false, |ui| knob_dec(ui, &mut c, range, label, default, decimals));
        }
        None => {
            knob_dec(ui, v, range, label, default, decimals);
        }
    }
}

/// `lens`: the Camera on the node's camera input (its name, its lens at this frame).
pub fn bokeh_panel(ui: &mut egui::Ui, bp: &mut BokehParams, layers: &[String], lens: Option<(&str, &adam_engine::bokeh::CameraLens)>) {
    let d = BokehParams::default();
    // real-lens mode with a camera: the camera's values, greyed, in place of the node's own
    let linked = lens.filter(|_| bp.real_lens);
    let focus_from = linked.and_then(|(_, l)| l.focus_distance);
    crate::theme::section(ui, t("Depth"), true, |ui| {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "depth layer");
            crate::combo::show(ui, egui::ComboBox::from_id_salt("bk_depth").selected_text(bp.depth_layer.as_str()), |ui| {
                for l in layers {
                    crate::combo::value(ui, &mut bp.depth_layer, l.clone(), l.as_str());
                }
            });
        });
        if !layers.iter().any(|l| *l == bp.depth_layer) {
            crate::guide_ui::checkbox(ui, &mut bp.no_depth_far, "no depth: blur everything").on_hover_text(t("Without a depth layer, everything is at infinity and the whole image is blurred."));
            if !bp.no_depth_far {
                ui.colored_label(crate::theme::accent(), t("No such layer: the image passes through unchanged."));
            }
        }
        choice(ui, "depth style", &mut bp.depth_style, &[("real", "Real"), ("inverse", "1/z")]);
        lens_knob(ui, &mut bp.focal_plane, focus_from, 0.0..=10000.0, t("focal plane"), d.focal_plane, 3);
        knob_dec(ui, &mut bp.edge_fix, 0.0..=8.0, t("depth edge fix (px)"), d.edge_fix, 1).on_hover_text(t("Each pixel takes the farthest depth within this distance: the edges of a render's depth pass are not antialiased and overlap the background, which otherwise stays sharp around an object in focus. 0: off."));
        if focus_from.is_none() {
            ui.weak(t("Ctrl+click in the viewer: focus on that point."));
        }
        choice(ui, "output", &mut bp.output, &[("defocused", "Defocused image"), ("focal", "Focal distance"), ("matte", "Focus matte"), ("shape", "Filter shape")]);
        choice(ui, "focus region output", &mut bp.focus_output, &[("both", "Both"), ("front", "Front"), ("back", "Back")]);
    });
    crate::theme::section(ui, t("Lens"), true, |ui| {
        knob_dec(ui, &mut bp.strength, 0.0..=4.0, t("strength"), 1.0, 2);
        crate::guide_ui::checkbox(ui, &mut bp.real_lens, "real world lens simulation");
        if let Some((name, l)) = linked {
            let mut parts = vec![format!("{:.1} mm", l.focal_length)];
            if let Some(n) = l.fstop {
                parts.push(format!("f/{n:.2}"));
            }
            if let Some(f) = l.focus_distance {
                parts.push(fill(t("focus {}"), &[&format!("{f:.3}")]));
            }
            ui.colored_label(crate::theme::accent(), fill(t("From {}: {}"), &[&name, &parts.join(", ")]));
            if l.fstop.is_none() {
                ui.weak(t("The camera has no f-stop (0): this node's own is used."));
            }
            if l.focus_distance.is_none() {
                ui.weak(t("The camera has no focus distance (0): this node's focal plane is used."));
            }
        } else if lens.is_some() {
            ui.weak(t("The camera input gives the lens in real world lens mode only."));
        }
        if bp.real_lens {
            let focal_from = linked.map(|(_, l)| l.focal_length).filter(|f| *f > 0.0 && f.is_finite());
            lens_knob(ui, &mut bp.focal_length, focal_from, 8.0..=300.0, t("focal length (mm)"), d.focal_length, 1);
            lens_knob(ui, &mut bp.fstop, linked.and_then(|(_, l)| l.fstop), 0.7..=32.0, t("aperture (f-stop)"), d.fstop, 2);
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "world scale");
                for (u, _) in adam_engine::bokeh::WORLD_SCALES {
                    ui.selectable_value(&mut bp.world_scale, u.to_string(), u);
                }
            });
            knob_dec(ui, &mut bp.world_scale_mult, 0.01..=100.0, t("world scale multiplier"), 1.0, 3);
        } else {
            knob_dec(ui, &mut bp.multiplier, 0.0..=200.0, t("blur size (px)"), d.multiplier, 1);
            knob_dec(ui, &mut bp.focus_region, 0.0..=1000.0, t("focus region size"), d.focus_region, 3);
            choice(ui, "falloff", &mut bp.falloff, &[("linear", "Linear"), ("quadratic", "Quadratic")]);
        }
        knob_dec(ui, &mut bp.front_mult, 0.0..=4.0, t("front multiplier"), 1.0, 2);
        knob_dec(ui, &mut bp.back_mult, 0.0..=4.0, t("back multiplier"), 1.0, 2);
    });
    crate::theme::section(ui, t("Kernel"), true, |ui| {
        choice(ui, "kernel type", &mut bp.kernel, &[("circular", "Circular"), ("blades", "Aperture blades")]);
        if bp.kernel == "blades" {
            knob_int(ui, &mut bp.blades, 3.0..=16.0, t("blade count"), d.blades);
            knob_dec(ui, &mut bp.curvature, 0.0..=1.0, t("curvature"), d.curvature, 2);
            knob_dec(ui, &mut bp.rotation, -180.0..=180.0, t("rotation"), 0.0, 1);
        }
        knob_dec(ui, &mut bp.softness, 0.0..=1.0, t("softness"), d.softness, 2);
        knob_dec(ui, &mut bp.aspect, 0.2..=2.0, t("aspect ratio"), 1.0, 2);
        knob_int(ui, &mut bp.max_kernel, 4.0..=1024.0, t("maximum kernel size"), d.max_kernel);
        let mut sl = bp.slices as f32;
        if knob_int(ui, &mut sl, 1.0..=16.0, t("corrective slices"), 10.0).changed() {
            bp.slices = sl.clamp(1.0, 16.0) as u32;
        }
    });
}

// ------------------------------------------------------------- guides --

/// Crop Factor framing guides (display only, they don't change the image): the classic
/// ones (thirds, fifths, grid, diagonals, center, golden ratio, golden spiral,
/// golden triangles) + the harmonic armature and the SMPTE ST 2046-1 safe areas
/// (action 93 %, titles 90 %).
#[derive(Clone)]
pub struct Guides {
    pub thirds: bool,
    pub fifths: bool,
    pub grid: bool,
    pub grid_n: u32,
    pub diagonals: bool,
    pub center: bool,
    pub golden: bool,
    pub spiral: bool,
    pub triangles: bool,
    pub armature: bool,
    pub safe: bool,
    /// 4:3 safe areas of SMPTE RP 27.3 (action 90 %, title 80 %).
    pub safe_43: bool,
    /// Orientation of the spiral and triangles (quarter turn).
    pub orient: u8,
}

impl Default for Guides {
    fn default() -> Self {
        Guides { thirds: true, fifths: false, grid: false, grid_n: 6, diagonals: false, center: false, golden: false, spiral: false, triangles: false, armature: false, safe: false, safe_43: false, orient: 0 }
    }
}

/// Safe areas, as a share of the frame width and height: 16:9 per SMPTE ST 2046-1 and EBU R 95
/// (action 93 %, title 90 %), 4:3 per SMPTE RP 27.3 (action 90 %, title 80 %).
pub const SAFE_169: [(f32, &str); 2] = [(0.93, "action safe 93 %"), (0.90, "title safe 90 %")];
pub const SAFE_43: [(f32, &str); 2] = [(0.90, "action safe 90 %"), (0.80, "title safe 80 %")];

/// Aspect masks of the viewer bar (the image outside the aspect darkened): name, width / height.
pub const MASK_CHOICES: [(&str, f32); 5] = [("no mask", 0.0), ("2.39:1", 2.39), ("1.85:1", 1.85), ("16:9", 16.0 / 9.0), ("4:3", 4.0 / 3.0)];

/// The largest rectangle of `aspect` (width / height) centred in `frame`: letterbox when the
/// aspect is wider than the frame, pillarbox when narrower.
pub fn aspect_rect(frame: egui::Rect, aspect: f32) -> egui::Rect {
    if aspect <= 0.0 || frame.height() <= 0.0 {
        return frame;
    }
    let fa = frame.width() / frame.height();
    let size = if aspect > fa { egui::vec2(frame.width(), frame.width() / aspect) } else { egui::vec2(frame.height() * aspect, frame.height()) };
    egui::Rect::from_center_size(frame.center(), size)
}

/// Rectangle of a safe area covering `share` of the frame in width and height.
pub fn safe_rect(frame: egui::Rect, share: f32) -> egui::Rect {
    egui::Rect::from_center_size(frame.center(), frame.size() * share)
}

/// Aspect mask: the frame outside `aspect` darkened by `dark` (0..1), a thin line on its edge
/// and its name in the corner.
pub fn draw_mask(painter: &egui::Painter, frame: egui::Rect, aspect: f32, dark: f32, name: &str) {
    let inner = aspect_rect(frame, aspect);
    let shade = Color32::from_black_alpha((dark.clamp(0.0, 1.0) * 255.0) as u8);
    for r in [
        egui::Rect::from_min_max(frame.min, egui::pos2(frame.max.x, inner.min.y)),
        egui::Rect::from_min_max(egui::pos2(frame.min.x, inner.max.y), frame.max),
        egui::Rect::from_min_max(egui::pos2(frame.min.x, inner.min.y), egui::pos2(inner.min.x, inner.max.y)),
        egui::Rect::from_min_max(egui::pos2(inner.max.x, inner.min.y), egui::pos2(frame.max.x, inner.max.y)),
    ] {
        if r.is_positive() {
            painter.rect_filled(r, 0.0, shade);
        }
    }
    painter.rect_stroke(inner, 0.0, Stroke::new(1.0, Color32::from_white_alpha(110)), egui::StrokeKind::Middle);
    painter.text(inner.right_bottom() + egui::vec2(-4.0, -3.0), egui::Align2::RIGHT_BOTTOM, name, egui::FontId::proportional(11.0), Color32::from_white_alpha(150));
}

/// Guides of the viewer bar menu (one at a time).
pub const GUIDE_CHOICES: [&str; 12] = [
    "no guide",
    "rule of thirds",
    "fifths",
    "grid",
    "golden ratio",
    "golden spiral",
    "golden triangles",
    "harmonic armature",
    "diagonals",
    "center cross",
    "safe areas (93 % / 90 %)",
    "safe areas 4:3 (90 % / 80 %)",
];

impl Guides {
    /// Guide number `k` of GUIDE_CHOICES alone.
    pub fn choice(k: u32, grid_n: u32, orient: u8) -> Guides {
        let mut g = Guides { thirds: false, grid_n, orient, ..Default::default() };
        match k {
            1 => g.thirds = true,
            2 => g.fifths = true,
            3 => g.grid = true,
            4 => g.golden = true,
            5 => g.spiral = true,
            6 => g.triangles = true,
            7 => g.armature = true,
            8 => g.diagonals = true,
            9 => g.center = true,
            10 => g.safe = true,
            11 => g.safe_43 = true,
            _ => {}
        }
        g
    }
}

pub fn guides_panel(ui: &mut egui::Ui, g: &mut Guides) {
    crate::theme::section(ui, t("Composition guides"), true, |ui| {
        ui.horizontal_wrapped(|ui| {
            crate::guide_ui::checkbox(ui, &mut g.thirds, "rule of thirds");
            crate::guide_ui::checkbox(ui, &mut g.fifths, "fifths");
            crate::guide_ui::checkbox(ui, &mut g.golden, "golden ratio");
            crate::guide_ui::checkbox(ui, &mut g.spiral, "golden spiral");
            crate::guide_ui::checkbox(ui, &mut g.triangles, "golden triangles");
            crate::guide_ui::checkbox(ui, &mut g.armature, "harmonic armature");
            crate::guide_ui::checkbox(ui, &mut g.diagonals, "diagonals");
            crate::guide_ui::checkbox(ui, &mut g.center, "center cross");
            crate::guide_ui::checkbox(ui, &mut g.safe, "safe areas (93 % / 90 %)");
            crate::guide_ui::checkbox(ui, &mut g.safe_43, "safe areas 4:3 (90 % / 80 %)");
        });
        ui.horizontal(|ui| {
            crate::guide_ui::checkbox(ui, &mut g.grid, "grid");
            if g.grid {
                crate::numfield::add(ui, egui::DragValue::new(&mut g.grid_n).range(2..=24).suffix(" ×"));
            }
            if (g.spiral || g.triangles) && crate::guide_ui::button(ui, "↻ rotate spiral / triangles").clicked() {
                g.orient = (g.orient + 1) % 4;
            }
        });
    });
}

/// Draws the guides in the frame `r` (screen).
pub fn draw_guides(painter: &egui::Painter, r: egui::Rect, g: &Guides) {
    let line = Stroke::new(1.0, Color32::from_white_alpha(90));
    let gold = Stroke::new(1.2, Color32::from_rgba_unmultiplied(255, 205, 90, 170));
    let at = |u: f32, v: f32| egui::pos2(r.min.x + r.width() * u, r.min.y + r.height() * v);
    let seg = |a: (f32, f32), b: (f32, f32), s: Stroke| {
        painter.line_segment([at(a.0, a.1), at(b.0, b.1)], s);
    };
    let divide = |n: u32, s: Stroke| {
        for k in 1..n {
            let f = k as f32 / n as f32;
            seg((f, 0.0), (f, 1.0), s);
            seg((0.0, f), (1.0, f), s);
        }
    };
    if g.thirds {
        divide(3, line);
    }
    if g.fifths {
        divide(5, line);
    }
    if g.grid {
        divide(g.grid_n.clamp(2, 24), Stroke::new(1.0, Color32::from_white_alpha(55)));
    }
    if g.golden {
        let p = 1.0 / std::f32::consts::GOLDEN_RATIO;
        for f in [1.0 - p, p] {
            seg((f, 0.0), (f, 1.0), gold);
            seg((0.0, f), (1.0, f), gold);
        }
    }
    if g.diagonals {
        seg((0.0, 0.0), (1.0, 1.0), line);
        seg((1.0, 0.0), (0.0, 1.0), line);
    }
    if g.center {
        let k = 0.05 * r.width() / r.height().max(1.0);
        seg((0.45, 0.5), (0.55, 0.5), line);
        seg((0.5, 0.5 - k), (0.5, 0.5 + k), line);
    }
    if g.armature {
        // harmonic armature (14 lines): 2 diagonals, each corner to the middle of the two
        // opposite sides, diamond of the midpoints
        seg((0.0, 0.0), (1.0, 1.0), line);
        seg((1.0, 0.0), (0.0, 1.0), line);
        for (cx, cy) in [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            seg((cx, cy), (1.0 - cx, 0.5), line);
            seg((cx, cy), (0.5, 1.0 - cy), line);
        }
        seg((0.5, 0.0), (1.0, 0.5), line);
        seg((1.0, 0.5), (0.5, 1.0), line);
        seg((0.5, 1.0), (0.0, 0.5), line);
        seg((0.0, 0.5), (0.5, 0.0), line);
    }
    // orientation: bit 0 = horizontal mirror, bit 1 = vertical mirror
    let fx = |u: f32| if g.orient & 1 == 1 { 1.0 - u } else { u };
    let fy = |v: f32| if g.orient & 2 == 2 { 1.0 - v } else { v };
    if g.triangles {
        // a diagonal and the perpendiculars dropped from the two other corners (in pixels)
        let (w, h) = (r.width().max(1.0), r.height().max(1.0));
        let foot = |px: f32, py: f32| {
            let t = (px * w + py * h) / (w * w + h * h);
            (t * w, t * h)
        };
        let to_uv = |x: f32, y: f32| (fx(x / w), fy(y / h));
        seg(to_uv(0.0, 0.0), to_uv(w, h), gold);
        for (px, py) in [(w, 0.0), (0.0, h)] {
            let f = foot(px, py);
            seg(to_uv(px, py), to_uv(f.0, f.1), gold);
        }
    }
    if g.spiral {
        // golden spiral: quarter circles in the successive squares of a golden rectangle,
        // stretched to the frame; vertical frame: rotated spiral
        let phi = std::f32::consts::GOLDEN_RATIO;
        let portrait = r.height() > r.width();
        let (mut x, mut y, mut w, mut h) = (0.0f32, 0.0f32, phi, 1.0f32);
        let mut pts: Vec<egui::Pos2> = Vec::new();
        for k in 0..14 {
            let (c, a0, s) = match k % 4 {
                0 => ((x + h, y + h), 180.0f32, h),
                1 => ((x, y + w), 270.0, w),
                2 => ((x + w - h, y), 0.0, h),
                _ => ((x + w, y + h - w), 90.0, w),
            };
            for i in 0..=16 {
                let a = (a0 + 90.0 * i as f32 / 16.0).to_radians();
                let (px, py) = (c.0 + s * a.cos(), c.1 + s * a.sin());
                let (u, v) = (px / phi, py);
                let (u, v) = if portrait { (v, u) } else { (u, v) };
                pts.push(at(fx(u), fy(v)));
            }
            match k % 4 {
                0 => {
                    x += h;
                    w -= h;
                }
                1 => {
                    y += w;
                    h -= w;
                }
                2 => w -= h,
                _ => h -= w,
            }
        }
        painter.add(egui::Shape::line(pts, gold));
    }
    // safe areas, each named in its top left corner (action, then title)
    for (on, areas) in [(g.safe, SAFE_169), (g.safe_43, SAFE_43)] {
        if !on {
            continue;
        }
        for ((f, name), a) in areas.into_iter().zip([110u8, 70]) {
            let col = Color32::from_rgba_unmultiplied(120, 220, 255, a);
            let sr = safe_rect(r, f);
            painter.rect_stroke(sr, 0.0, Stroke::new(1.0, col), egui::StrokeKind::Middle);
            if r.width() > 240.0 {
                painter.text(sr.left_top() + egui::vec2(4.0, 3.0), egui::Align2::LEFT_TOP, t(name), egui::FontId::proportional(10.0), col);
            }
        }
    }
}

/// The development of a RAW: the Raw node's (`gear` None), or a Read's (`gear` Some: the Gear
/// demosaicing offered; Some(Some(learnt)) when its picture is the Gear demosaicing's, `learnt`
/// when Deep Denoise made it).
pub fn raw_panel(ui: &mut egui::Ui, rp: &mut RawParams, meta: Option<&adam_engine::raw::RawMeta>, gear: Option<Option<bool>>) {
    let Some(m) = meta else {
        ui.colored_label(crate::theme::accent(), t("Connect a Read of a camera RAW file (CR2, CR3, NEF, ARW, RAF, DNG…)."));
        return;
    };
    ui.weak(format!("{} — {}×{}", m.model, m.width, m.height));
    ui.weak(format!("ISO {}   {}   f/{:.1}", m.iso, m.shutter, m.fnumber));
    crate::theme::section(ui, t("White balance"), true, |ui| {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut rp.wb_mode, "camera".into(), t("As shot"));
            ui.selectable_value(&mut rp.wb_mode, "daylight".into(), t("Daylight (D65)"));
            if ui.selectable_label(rp.wb_mode == "custom", t("Custom")).clicked() && rp.wb_mode != "custom" {
                rp.wb = rp.coeffs(m);
                rp.wb_mode = "custom".into();
            }
        });
        if rp.wb_mode == "custom" {
            knob_dec(ui, &mut rp.wb[0], 0.2..=4.0, t("red"), m.wb[0], 3);
            knob_dec(ui, &mut rp.wb[1], 0.2..=4.0, t("green"), 1.0, 3);
            knob_dec(ui, &mut rp.wb[2], 0.2..=4.0, t("blue"), m.wb[2], 3);
        } else {
            let c = rp.coeffs(m);
            ui.weak(format!("R {:.3}   G {:.3}   B {:.3}", c[0], c[1], c[2]));
        }
    });
    crate::theme::section(ui, t("Development"), true, |ui| {
        knob_dec(ui, &mut rp.exposure, -5.0..=5.0, t("exposure (EV)"), 0.0, 2);
        let rebuilt = rp.gear() && matches!(gear, Some(Some(_)));
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "highlights");
            if rebuilt {
                // the Gear demosaicing rebuilt them above the sensor's white: never cut
                ui.weak(t("rebuilt above the sensor's white"));
            } else {
                ui.selectable_value(&mut rp.highlights, "clip".into(), t("clip (neutral white)"));
                ui.selectable_value(&mut rp.highlights, "none".into(), t("none (raw data)"));
            }
        });
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "demosaic");
            if gear.is_some() {
                // anything but the fast way is the Gear demosaicing (a scene saved with one that is gone)
                let chosen = ui.selectable_label(rp.gear(), "Gear").on_hover_text(t(
                    "Demosaiced once when the file opens: Bayer and X-Trans sensors, burnt highlights rebuilt from the colours that did not burn, the lens' chromatic aberration taken out",
                ));
                if chosen.clicked() {
                    rp.demosaic = adam_engine::raw::GEAR.into();
                }
                ui.selectable_value(&mut rp.demosaic, adam_engine::raw::FAST.into(), t("fast (half res)"))
                    .on_hover_text(t("One pixel per four photosites, enlarged to the full size: shown at once, less detail"));
            } else {
                // the Raw node has the photosites only
                ui.weak(t("fast (half res)")).on_hover_text(t(
                    "The Raw node has the photosites only: one pixel per four photosites, enlarged to the full size. For the full detail, let the Read develop its file (its RAW section)",
                ));
            }
        });
    });
    if gear.is_some() && rp.gear() {
        crate::theme::section(ui, t("Lens and noise"), true, |ui| {
            crate::guide_ui::checkbox(ui, &mut rp.lateral_ca, "Remove chromatic aberration")
                .on_hover_text(t("Red and blue put back where green is, as the lens shifted them (measured in the picture, or read from the file's lens data)"));
            crate::guide_ui::checkbox(ui, &mut rp.purple_fringe, "Remove purple fringing")
                .on_hover_text(t("The violet rim next to burnt highlights given the colour of its surroundings (Bayer sensors)"));
            crate::guide_ui::checkbox(ui, &mut rp.deep_denoise, "Deep Denoise").on_hover_text(t(
                "Demosaiced and denoised at once by a learnt network, on the graphics card; a fine grain is kept. The file is processed again when this changes",
            ));
            if rp.deep_denoise && gear == Some(Some(false)) {
                ui.colored_label(crate::theme::accent(), t("Deep Denoise could not run on this graphics card: Gear demosaicing instead."));
            }
            ui.weak(t("Each change processes the file again (a few seconds)."));
        });
    }
    ui.weak(t("Output: linear ACEScg, camera standard matrix."));
}

pub fn mask_panel(ui: &mut egui::Ui, mp: &mut MaskParams, tool: u8) {
    ui.weak(t("Connect the photo to select from; the output is a mask (white = selected) to plug into the mask input of a Grade, a Merge…"));
    crate::theme::section(ui, t("Magic wand"), tool == 0, |ui| {
        ui.weak(t("Click in the viewer: new selection · Shift+click: add · Alt+click: subtract"));
        knob_int(ui, &mut mp.tolerance, 0.0..=255.0, t("tolerance"), 32.0);
        ui.horizontal(|ui| {
            crate::guide_ui::checkbox(ui, &mut mp.contiguous, "contiguous");
            crate::guide_ui::checkbox(ui, &mut mp.antialias, "anti-alias");
        });
        ui.horizontal(|ui| {
            ui.label(fill(t("{} click(s)"), &[&mp.ops.len()]));
            if crate::guide_ui::button_enabled(ui, !mp.ops.is_empty(), "↶ undo last").clicked() {
                mp.ops.pop();
            }
            if crate::guide_ui::button_enabled(ui, !mp.ops.is_empty(), "clear").clicked() {
                mp.ops.clear();
            }
        });
    });
    crate::theme::section(ui, t("Mask"), true, |ui| {
        knob_dec(ui, &mut mp.feather, 0.0..=200.0, t("feather (px)"), 0.0, 1);
        crate::guide_ui::checkbox(ui, &mut mp.invert, "invert");
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "output");
            ui.selectable_value(&mut mp.output, "mask".into(), t("mask (black and white)"));
            ui.selectable_value(&mut mp.output, "alpha".into(), t("image + alpha"));
            ui.selectable_value(&mut mp.output, "overlay".into(), t("red overlay (to see)"));
        });
    });
    ui.weak(t("Order: magic wand, then pen shapes, then brush strokes; invert last."));
}

pub fn rampp_panel(ui: &mut egui::Ui, rp: &mut RampPParams, layers: &[String]) {
    crate::sections::band(ui, "Ramp");
    use adam_engine::{RampInterp, RampShape};
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "position pass");
        crate::combo::show(ui, egui::ComboBox::from_id_salt("rampp_layer").selected_text(rp.layer.as_str()), |ui| {
            for l in layers {
                crate::combo::value(ui, &mut rp.layer, l.clone(), l.as_str());
            }
        });
    });
    if !layers.iter().any(|l| *l == rp.layer) {
        ui.colored_label(crate::theme::accent(), t("No such layer: the image passes through unchanged."));
    }
    ui.weak(t("In the viewer: Ctrl+click = start (0), Ctrl+Shift+click = end (1), taken on the position pass."));
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "shape");
        ui.selectable_value(&mut rp.shape, RampShape::Linear, t("linear (plane)"));
        ui.selectable_value(&mut rp.shape, RampShape::Radial, t("radial (sphere)"));
    });
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "profile");
        ui.selectable_value(&mut rp.interp, RampInterp::Linear, t("linear"));
        ui.selectable_value(&mut rp.interp, RampInterp::Smooth, t("smooth"));
        ui.selectable_value(&mut rp.interp, RampInterp::Smooth0, t("smooth start"));
        ui.selectable_value(&mut rp.interp, RampInterp::Smooth1, t("smooth end"));
    });
    knob_dec(ui, &mut rp.midpoint, 0.02..=0.98, t("midpoint (50%)"), 0.5, 2);
    crate::guide_ui::checkbox(ui, &mut rp.matte, "black and white matte (otherwise colours over the image)");
    if !rp.matte {
        for (label, c) in [(t("color 0"), &mut rp.color0), (t("color 1"), &mut rp.color1)] {
            ui.horizontal(|ui| {
                ui.label(label);
                crate::edit_rgba(ui, c, crate::color_picker::PIP_ANY);
            });
        }
        if crate::guide_ui::button(ui, "↔ reverse").clicked() {
            std::mem::swap(&mut rp.color0, &mut rp.color1);
        }
    }
    crate::sections::band(ui, "Points");
    for (label, v) in [(t("start (0)"), &mut rp.p0), (t("end (1)"), &mut rp.p1)] {
        ui.horizontal(|ui| {
            ui.label(label);
            for k in 0..3 {
                crate::numfield::add(ui, egui::DragValue::new(&mut v[k]).speed(0.1).max_decimals(3));
            }
        });
    }
}

/// A layer chosen among the input's (`none`: an empty choice allowed).
fn layer_choice(ui: &mut egui::Ui, id: &str, label: &str, v: &mut String, layers: &[String], none: Option<&str>) {
    ui.horizontal(|ui| {
        ui.label(label);
        let shown = if v.is_empty() { none.unwrap_or("") } else { v.as_str() };
        crate::combo::show(ui, egui::ComboBox::from_id_salt(id).selected_text(shown), |ui| {
            if let Some(n) = none {
                crate::combo::value(ui, v, String::new(), n);
            }
            for l in layers {
                crate::combo::value(ui, v, l.clone(), l.as_str());
            }
        });
    });
}

pub fn relight_panel(ui: &mut egui::Ui, rp: &mut adam_engine::RelightParams, layers: &[String], has_cam: bool, has_seen: bool) {
    crate::sections::band(ui, "Light");
    use adam_engine::LightType;
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "light");
        ui.selectable_value(&mut rp.light, LightType::Directional, t("directional"));
        ui.selectable_value(&mut rp.light, LightType::Point, t("point"));
        ui.selectable_value(&mut rp.light, LightType::Spot, t("spot"));
    });
    ui.weak(t("In the viewer: Ctrl+click on a surface = the light faces it."));
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "color");
        let mut c = [rp.color[0], rp.color[1], rp.color[2], 1.0];
        if crate::color_picker::button(ui, egui::Id::new("relight_color"), &mut c, 1.0, false, &t("Light color")) {
            rp.color = [c[0], c[1], c[2]];
        }
    });
    knob_dec(ui, &mut rp.exposure, -10.0..=10.0, t("exposure (stops)"), 0.0, 2);
    if rp.light != LightType::Point {
        let (az, el) = if rp.light == LightType::Spot { (t("aim azimuth"), t("aim elevation")) } else { (t("azimuth (from)"), t("elevation (from)")) };
        knob_dec(ui, &mut rp.azimuth, -180.0..=180.0, az, 30.0, 1);
        knob_dec(ui, &mut rp.elevation, -90.0..=90.0, el, 40.0, 1);
        crate::guide_ui::checkbox(ui, &mut rp.from_camera, "angles seen from the camera").on_hover_text(t("Azimuth and elevation seen from the camera: 0 and 0 light from it, 90 from its right. Off: along the scene's axes."));
    }
    if rp.light != LightType::Directional {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "position");
            for k in 0..3 {
                crate::numfield::add(ui, egui::DragValue::new(&mut rp.position[k]).speed(0.5).max_decimals(3));
            }
        });
        knob_dec(ui, &mut rp.falloff_ref, 0.0..=10000.0, t("full strength distance (0: no falloff)"), 100.0, 1);
        knob_dec(ui, &mut rp.pick_distance, 0.0..=10000.0, t("distance from the surface clicked"), 50.0, 1);
    }
    if rp.light == LightType::Spot {
        knob_dec(ui, &mut rp.cone, 1.0..=179.0, t("cone (degrees)"), 40.0, 1);
        knob_dec(ui, &mut rp.softness, 0.0..=90.0, t("soft edge (degrees)"), 10.0, 1);
    }
    knob_dec(ui, &mut rp.wrap, 0.0..=1.0, t("wrap"), 0.0, 2);
    knob_dec(ui, &mut rp.specular, 0.0..=4.0, t("specular"), 0.0, 2);
    knob_dec(ui, &mut rp.roughness, 0.02..=1.0, t("roughness"), 0.4, 2);
    if rp.specular > 0.0 && !has_cam {
        ui.colored_label(crate::theme::accent(), t("Specular needs the camera input (where the highlight is seen from)."));
    }
    crate::guide_ui::checkbox(ui, &mut rp.light_only, "the light alone (to grade or merge it apart)");
    crate::guide_ui::checkbox(ui, &mut rp.add_light, "add the light").on_hover_text(t("Off: the light only shapes the image below, nothing is added."));
    crate::sections::band(ui, "Relief");
    knob_dec(ui, &mut rp.shape, 0.0..=2.0, t("shape"), 0.0, 2).on_hover_text(t("The image itself, brighter where it faces the light and darker where it turns away: its matter stays."));
    knob_dec(ui, &mut rp.edges, 0.0..=4.0, t("edges"), 0.0, 2).on_hover_text(t("Brightens the edges that turn away from the camera."));
    if rp.edges != 0.0 {
        knob_dec(ui, &mut rp.edge_width, 0.5..=8.0, t("edge thinness"), 3.0, 1);
        knob_dec(ui, &mut rp.edge_light, 0.0..=1.0, t("edges as light"), 0.0, 2).on_hover_text(t("0: the edges brighten the matter; 1: they add light of their colour, as on glass."));
        if rp.edge_light > 0.0 {
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "color");
                crate::color_picker::rgb_button(ui, &mut rp.edge_color);
            });
        }
    }
    knob_dec(ui, &mut rp.hollows, 0.0..=2.0, t("hollows"), 0.0, 2).on_hover_text(t("Darkens the folds and where things touch."));
    if rp.hollows != 0.0 {
        knob_dec(ui, &mut rp.hollow_size, 0.1..=10.0, t("hollow size (%)"), 1.8, 1).on_hover_text(t("How far around a pixel the folds are looked for, in % of the image's width."));
        knob_dec(ui, &mut rp.hollow_reach, 0.0..=1000.0, t("hollow reach"), 0.0, 3).on_hover_text(t("How far a fold reaches, in the scene's units; 0: from the camera and the size above."));
    }
    if !has_seen && (rp.from_camera || rp.edges != 0.0) {
        ui.colored_label(crate::theme::accent(), t("No camera in this render: connect one to the cam input for the edges and for angles seen from it."));
    }
    crate::sections::band(ui, "Passes");
    layer_choice(ui, "relight_n", &t("normal pass"), &mut rp.normal_layer, layers, None);
    layer_choice(ui, "relight_p", &t("position pass"), &mut rp.position_layer, layers, None);
    layer_choice(ui, "relight_a", &t("surface color"), &mut rp.albedo_layer, layers, Some(&t("the image")));
    if !layers.iter().any(|l| *l == rp.normal_layer) {
        ui.colored_label(crate::theme::accent(), t("No such layer: the image passes through unchanged."));
    }
}

#[cfg(test)]
mod guide_tests {
    use super::*;

    #[test]
    fn aspect_masks_letterbox_and_pillarbox() {
        // UHD frame (16:9): 2.39 letterboxes, 4:3 pillarboxes, 16:9 leaves it whole
        let f = egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(3840.0, 2160.0));
        let r = aspect_rect(f, 2.39);
        assert!((r.width() - 3840.0).abs() < 1e-3 && (r.height() - 3840.0 / 2.39).abs() < 1e-2);
        assert!((r.center() - f.center()).length() < 1e-3);
        let r = aspect_rect(f, 4.0 / 3.0);
        assert!((r.height() - 2160.0).abs() < 1e-3 && (r.width() - 2880.0).abs() < 1e-2);
        let r = aspect_rect(f, 16.0 / 9.0);
        assert!((r.min - f.min).length() < 1e-2 && (r.max - f.max).length() < 1e-2);
        assert_eq!(aspect_rect(f, 0.0), f);
        // the menu's masks are the standard ratios
        assert_eq!(MASK_CHOICES.iter().map(|m| m.1).collect::<Vec<_>>()[1..3], [2.39, 1.85]);
    }

    #[test]
    fn safe_areas_are_the_standard_ones() {
        let f = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1920.0, 1080.0));
        let a = safe_rect(f, SAFE_169[0].0);
        assert!((a.width() - 1785.6).abs() < 1e-2 && (a.min.x - 67.2).abs() < 1e-2 && (a.min.y - 37.8).abs() < 1e-2);
        assert_eq!(SAFE_169.map(|s| s.0), [0.93, 0.90]);
        assert_eq!(SAFE_43.map(|s| s.0), [0.90, 0.80]);
        let g = Guides::choice(11, 6, 0);
        assert!(g.safe_43 && !g.safe && !g.thirds);
        assert_eq!(GUIDE_CHOICES[11], "safe areas 4:3 (90 % / 80 %)");
    }
}
