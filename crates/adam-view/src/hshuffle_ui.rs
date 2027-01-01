//! HardShuffle panel, modeled on a per-layer Shuffle: input and output layers
//! at the top, then wires from the input channels (left, with 0 and 1) to the output
//! channels (right). Dragging from one point to the other connects; right click on an output: black.

use crate::i18n::t;
use adam_engine::{HardShuffleParams, LayerDesc, RGBA};
use eframe::egui::{self, Color32, Pos2, Sense, Stroke, Vec2};

const ROW: f32 = 20.0;
const DOT: f32 = 5.0;

fn chan_color(name: &str) -> Color32 {
    match name.to_lowercase().as_str() {
        "r" | "red" => Color32::from_rgb(225, 70, 70),
        "g" | "green" => Color32::from_rgb(80, 200, 90),
        "b" | "blue" => Color32::from_rgb(85, 135, 245),
        "a" | "alpha" => Color32::from_gray(225),
        _ => Color32::from_rgb(200, 170, 110),
    }
}

/// Channels of a layer (unknown output: new layer in R G B A).
fn channels(name: &str, layers: &[LayerDesc], new_ok: bool) -> Vec<String> {
    if name.is_empty() {
        return Vec::new();
    }
    match layers.iter().find(|l| l.name == name) {
        Some(l) => l.channels.iter().take(4).cloned().collect(),
        None if new_ok || name == RGBA => ["R", "G", "B", "A"].iter().map(|s| s.to_string()).collect(),
        None => Vec::new(),
    }
}

fn layer_combo(ui: &mut egui::Ui, salt: &str, value: &mut String, layers: &[LayerDesc], none: bool) {
    let shown = if value.is_empty() { t("none").to_string() } else { value.clone() };
    crate::combo::show(ui, egui::ComboBox::from_id_salt(salt).selected_text(shown).width(130.0).height(400.0), |ui| {
        if none {
            crate::combo::value(ui, value, String::new(), t("none"));
        }
        for l in layers {
            crate::combo::value(ui, value, l.name.clone(), &l.name);
        }
    });
}

/// Input B / A of an input layer.
fn src_toggle(ui: &mut egui::Ui, src: &mut u8) {
    for (k, name) in ["B", "A"].iter().enumerate() {
        if ui.selectable_label(*src == k as u8, *name).clicked() {
            *src = k as u8;
        }
    }
}

pub fn panel(ui: &mut egui::Ui, hp: &mut HardShuffleParams, lb: &[LayerDesc], la: &[LayerDesc]) {
    let of = |src: u8| if src == 0 { lb } else { la };
    crate::sections::band(ui, "Layers");
    // --- layers ---
    egui::Grid::new("hs_layers").num_columns(4).spacing([8.0, 4.0]).show(ui, |ui| {
        ui.label("in 1");
        ui.horizontal(|ui| {
            src_toggle(ui, &mut hp.in1_src);
            layer_combo(ui, "hs_in1", &mut hp.in1, of(hp.in1_src), false);
        });
        ui.label("out 1");
        ui.horizontal(|ui| {
            layer_combo(ui, "hs_out1", &mut hp.out1, lb, false);
            ui.add(egui::TextEdit::singleline(&mut hp.out1).desired_width(80.0).hint_text(t("new layer")));
        });
        ui.end_row();
        ui.label("in 2");
        ui.horizontal(|ui| {
            src_toggle(ui, &mut hp.in2_src);
            layer_combo(ui, "hs_in2", &mut hp.in2, of(hp.in2_src), true);
        });
        ui.label("out 2");
        ui.horizontal(|ui| {
            layer_combo(ui, "hs_out2", &mut hp.out2, lb, true);
            ui.add(egui::TextEdit::singleline(&mut hp.out2).desired_width(80.0).hint_text(t("new layer")));
        });
        ui.end_row();
    });
    if hp.out1.is_empty() {
        hp.out1 = RGBA.into();
    }
    ui.add_space(6.0);

    crate::sections::band(ui, "Channels");
    // --- sources (left) and outputs (right) ---
    let in1 = channels(&hp.in1, of(hp.in1_src), false);
    let in2 = channels(&hp.in2, of(hp.in2_src), false);
    let mut srcs: Vec<(i8, String)> = vec![(-1, "0".into()), (-2, "1".into())];
    for (k, c) in in1.iter().enumerate() {
        srcs.push((k as i8, format!("{}.{}", hp.in1, c)));
    }
    for (k, c) in in2.iter().enumerate() {
        srcs.push((4 + k as i8, format!("{}.{}", hp.in2, c)));
    }
    let o1 = channels(&hp.out1, lb, true);
    let o2 = channels(&hp.out2, lb, true);
    let mut outs: Vec<(u8, usize, String)> = Vec::new();
    for (k, c) in o1.iter().enumerate() {
        outs.push((1, k, format!("{}.{}", hp.out1, c)));
    }
    for (k, c) in o2.iter().enumerate() {
        outs.push((2, k, format!("{}.{}", hp.out2, c)));
    }
    let rows = srcs.len().max(outs.len()) as f32;
    let w = ui.available_width().max(260.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, rows * ROW + 8.0), Sense::hover());
    let lx = rect.min.x + w * 0.42;
    let rx = rect.max.x - w * 0.42;
    let src_pos = |i: usize| Pos2::new(lx, rect.min.y + 4.0 + (i as f32 + 0.5) * ROW);
    let out_pos = |i: usize| Pos2::new(rx, rect.min.y + 4.0 + (i as f32 + 0.5) * ROW);
    let color_of = |label: &str| chan_color(label.rsplit('.').next().unwrap_or(""));
    let painter = ui.painter_at(rect.expand(4.0));
    let font = egui::FontId::proportional(12.0);
    let label_col = ui.visuals().text_color();

    // interactions: drag from a point (source or output) to the other column
    let drag_id = ui.id().with("hs_drag");
    // (side 0 source / 1 output, index)
    let mut drag: Option<(u8, usize)> = ui.data(|d| d.get_temp(drag_id));
    let pointer = ui.input(|i| i.pointer.interact_pos());
    let mut set: Option<(usize, i8)> = None;
    for (i, (code, name)) in srcs.iter().enumerate() {
        let p = src_pos(i);
        let r = ui.interact(egui::Rect::from_center_size(p, Vec2::splat(ROW)), ui.id().with(("hs_s", i)), Sense::drag());
        if r.drag_started() {
            drag = Some((0, i));
        }
        let col = if *code < 0 { Color32::from_gray(if *code == -1 { 60 } else { 235 }) } else { color_of(name) };
        painter.circle_filled(p, DOT, col);
        painter.circle_stroke(p, DOT, Stroke::new(1.0, Color32::from_gray(20)));
        painter.text(p - Vec2::new(DOT + 6.0, 0.0), egui::Align2::RIGHT_CENTER, name, font.clone(), label_col);
        if r.hovered() {
            painter.circle_stroke(p, DOT + 3.0, Stroke::new(1.0, Color32::WHITE));
        }
    }
    for (i, (m, k, name)) in outs.iter().enumerate() {
        let p = out_pos(i);
        let r = ui.interact(egui::Rect::from_center_size(p, Vec2::splat(ROW)), ui.id().with(("hs_o", i)), Sense::click_and_drag());
        if r.drag_started() {
            drag = Some((1, i));
        }
        // right click: black (0), like a disconnected wire
        if r.secondary_clicked() {
            let _ = (m, k);
            set = Some((i, -1));
        }
        painter.circle_filled(p, DOT, color_of(name));
        painter.circle_stroke(p, DOT, Stroke::new(1.0, Color32::from_gray(20)));
        painter.text(p + Vec2::new(DOT + 6.0, 0.0), egui::Align2::LEFT_CENTER, name, font.clone(), label_col);
        if r.hovered() {
            painter.circle_stroke(p, DOT + 3.0, Stroke::new(1.0, Color32::WHITE));
        }
    }
    // existing wires
    let curve = |a: Pos2, b: Pos2, col: Color32| {
        let dx = (b.x - a.x) * 0.5;
        let pts = [a, a + Vec2::new(dx, 0.0), b - Vec2::new(dx, 0.0), b];
        egui::epaint::CubicBezierShape::from_points_stroke(pts, false, Color32::TRANSPARENT, Stroke::new(1.6, col))
    };
    for (i, (m, k, _)) in outs.iter().enumerate() {
        let code = if *m == 1 { hp.map1[*k] } else { hp.map2[*k] };
        if let Some(si) = srcs.iter().position(|(c, _)| *c == code) {
            let col = if code < 0 { Color32::from_gray(if code == -1 { 90 } else { 230 }) } else { color_of(&srcs[si].1) };
            painter.add(curve(src_pos(si) + Vec2::new(DOT, 0.0), out_pos(i) - Vec2::new(DOT, 0.0), col));
        }
    }
    // wire in progress
    if let (Some((side, idx)), Some(p)) = (drag, pointer) {
        let from = if side == 0 { src_pos(idx) } else { out_pos(idx) };
        let (a, b) = if side == 0 { (from, p) } else { (p, from) };
        painter.add(curve(a, b, Color32::from_rgb(255, 200, 90)));
        if ui.input(|i| i.pointer.any_released()) {
            if side == 0 {
                if let Some(oi) = (0..outs.len()).find(|&oi| out_pos(oi).distance(p) < ROW * 0.6) {
                    set = Some((oi, srcs[idx].0));
                }
            } else if let Some(si) = (0..srcs.len()).find(|&si| src_pos(si).distance(p) < ROW * 0.6) {
                set = Some((idx, srcs[si].0));
            }
            drag = None;
        }
    }
    if !ui.input(|i| i.pointer.any_down()) {
        drag = None;
    }
    ui.data_mut(|d| match drag {
        Some(v) => {
            d.insert_temp(drag_id, v);
        }
        None => d.remove::<(u8, usize)>(drag_id),
    });
    if let Some((oi, code)) = set {
        let (m, k, _) = &outs[oi];
        if *m == 1 {
            hp.map1[*k] = code;
        } else {
            hp.map2[*k] = code;
        }
    }
    ui.weak(t("Drag from an input channel to an output channel. Right-click an output: black."));
}
