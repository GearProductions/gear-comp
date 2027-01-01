//! VectorBlur panel: where the vectors come from (ready-made preset per software or manual
//! reading), shutter, quality, mask.

use crate::i18n::t;
use adam_engine::{VectorBlurParams, VB_PRESETS};
use eframe::egui;

const COMPONENTS: [&str; 4] = ["x / r / u", "y / g / v", "z / b", "w / a"];

/// `layers`: layers of the vectors input (otherwise of the source).
pub fn panel(ui: &mut egui::Ui, p: &mut VectorBlurParams, layers: &[String]) {
    crate::sections::band(ui, "Motion pass");
    // layer not found (new node, other render): the most likely one
    if !layers.iter().any(|l| *l == p.layer) {
        if let Some(l) = VectorBlurParams::guess_layer(layers) {
            // ready-made preset from the pass name (Blender: "Vector")
            let name = if l == "Vector" || l.ends_with(".Vector") { "blender" } else if l == "forward" || l.ends_with(".forward") { "standard" } else { "custom" };
            if name != "custom" {
                p.apply_preset(name, layers);
            } else {
                p.preset = "custom".into();
            }
            p.layer = l;
        }
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "vectors from");
        let label = |n: &str| match n {
            "standard" => t("Standard (u, v)"),
            "blender" => t("Blender (Vector pass)"),
            _ => t("custom"),
        };
        crate::combo::show(ui, egui::ComboBox::from_id_salt("vb_preset").selected_text(label(&p.preset)), |ui| {
            for (name, ..) in VB_PRESETS {
                if ui.selectable_label(p.preset == *name, label(name)).clicked() {
                    p.apply_preset(name, layers);
                }
            }
            if ui.selectable_label(p.preset == "custom", label("custom")).clicked() {
                p.preset = "custom".into();
            }
        });
    })
    .response
    .on_hover_text(t("Standard: “forward” layer (u, v), Y up, towards the next frame. Blender: “Vector” pass. Both checked on real renders. Other renderers: choose “custom” and set the reading below (output “vectors” shows what is read)."));
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "layer");
        crate::combo::show(ui, egui::ComboBox::from_id_salt("vb_layer").selected_text(p.layer.as_str()), |ui| {
            for l in layers {
                crate::combo::value(ui, &mut p.layer, l.clone(), l.as_str());
            }
        });
        if !layers.iter().any(|l| *l == p.layer) {
            ui.colored_label(crate::theme::warn(), t("not found"));
        }
    });
    // manual reading (any change switches it to "custom")
    let before = (p.u_index, p.v_index, p.offset_uv, p.multiplier, p.y_up, p.reverse);
    ui.horizontal(|ui| {
        for (lab, idx, id) in [("u", &mut p.u_index, "vb_u"), ("v", &mut p.v_index, "vb_v")] {
            ui.label(lab);
            crate::combo::show(ui, egui::ComboBox::from_id_salt(id).selected_text(COMPONENTS[(*idx).min(3) as usize]), |ui| {
                for (k, name) in COMPONENTS.iter().enumerate() {
                    crate::combo::value(ui, idx, k as u32, *name);
                }
            });
        }
    });
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "offset");
        crate::numfield::add(ui, egui::DragValue::new(&mut p.offset_uv[0]).speed(0.01).prefix("u "));
        crate::numfield::add(ui, egui::DragValue::new(&mut p.offset_uv[1]).speed(0.01).prefix("v "));
    })
    .response
    .on_hover_text(t("Added to the raw values: −0.5 for a normalized pass centred on 0.5."));
    crate::knob(ui, &mut p.multiplier, -4.0..=4.0, "multiplier", 1.0).on_hover_text(t("Normalized pass: 2 × the maximum velocity of the render."));
    ui.horizontal(|ui| {
        crate::guide_ui::checkbox(ui, &mut p.y_up, "Y up").on_hover_text(t("The pass counts Y upwards (common in 3D renders)."));
        crate::guide_ui::checkbox(ui, &mut p.reverse, "towards the previous frame").on_hover_text(t("The vectors point to the previous frame (or are current − next position): direction reversed."));
    });
    if before != (p.u_index, p.v_index, p.offset_uv, p.multiplier, p.y_up, p.reverse) {
        p.preset = "custom".into();
    }
    crate::sections::band(ui, "Shutter");
    crate::knob(ui, &mut p.amount, 0.0..=2.0, "shutter length", 1.0).on_hover_text(t("In frames: 1 = the whole frame, 0.5 = 180° shutter."));
    crate::knob(ui, &mut p.shutter_offset, -1.0..=0.0, "shutter offset", -0.5).on_hover_text(t("Start of the shutter, in frames: −0.5 = centred on the frame, 0 = opening on the frame."));
    let mut s = p.samples as f32;
    if crate::knob_int(ui, &mut s, 1.0..=64.0, "samples", 16.0).changed() {
        p.samples = s.round().clamp(1.0, 64.0) as u32;
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "profile");
        ui.selectable_value(&mut p.profile, "uniform".to_string(), t("uniform"));
        ui.selectable_value(&mut p.profile, "gaussian".to_string(), t("gaussian"));
    });
    if p.profile == "gaussian" {
        crate::knob(ui, &mut p.falloff, 0.01..=1.0, "falloff", 0.33);
    }
    crate::knob(ui, &mut p.max_blur, 1.0..=1024.0, "max blur (px)", 256.0).on_hover_text(t("Longest blur allowed, in full resolution pixels."));
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "output");
        ui.selectable_value(&mut p.output, "result".to_string(), t("result"));
        ui.selectable_value(&mut p.output, "vectors".to_string(), t("vectors")).on_hover_text(t("The decoded vectors (red = x, green = y, in pixels, Y down, towards the next frame): to check the reading."));
    });
    crate::sections::band(ui, "Mix");
    crate::knob(ui, &mut p.mix, 0.0..=1.0, "mix", 1.0);
    crate::guide_ui::checkbox(ui, &mut p.mask_invert, "invert mask");
}
