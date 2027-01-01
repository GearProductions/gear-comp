//! Clamp panel: the usual Clamp settings, in the usual order (channels, minimum,
//! maximum, replacement values, unpremult, mask).

use crate::i18n::t;
use crate::grade_classic_ui::rgba_knob;
use adam_engine::ClampParams;
use eframe::egui;

/// An r, g, b, a setting with its enable checkbox (greyed out when unchecked).
fn bound(ui: &mut egui::Ui, id: &str, on: &mut bool, v: &mut [f32; 4], label: &'static str, default: f32, tip: &'static str) {
    ui.checkbox(on, t(label)).on_hover_text(t(tip));
    ui.add_enabled_ui(*on, |ui| rgba_knob(ui, id, v, -1.0..=2.0, t(label), default));
}

pub fn panel(ui: &mut egui::Ui, cp: &mut ClampParams) {
    crate::sections::band(ui, "Channels");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "channels");
        for (k, name) in ["r", "g", "b", "a"].iter().enumerate() {
            ui.checkbox(&mut cp.channels[k], *name);
        }
    });
    crate::sections::band(ui, "Range");
    let tip_min = "Values below the minimum become the minimum, or this value.";
    let tip_max = "Values above the maximum (and NaN) become the maximum, or this value.";
    bound(ui, "clamp_min", &mut cp.minimum_enable, &mut cp.minimum, "minimum", 0.0, tip_min);
    bound(ui, "clamp_max", &mut cp.maximum_enable, &mut cp.maximum, "maximum", 1.0, tip_max);
    crate::sections::band(ui, "Clamp to");
    bound(ui, "clamp_minto", &mut cp.min_clamp_to_enable, &mut cp.min_clamp_to, "min clamp to", 0.0, tip_min);
    bound(ui, "clamp_maxto", &mut cp.max_clamp_to_enable, &mut cp.max_clamp_to, "max clamp to", 1.0, tip_max);
    crate::sections::band(ui, "Alpha");
    let tip_unp = "The rgb is divided by the alpha (limited to 0..1), clamped, then multiplied again; the alpha is left untouched.";
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "(un)premult by");
        ui.selectable_value(&mut cp.unpremult, false, t("none"));
        ui.selectable_value(&mut cp.unpremult, true, "alpha").on_hover_text(t(tip_unp));
        if cp.unpremult {
            crate::guide_ui::checkbox(ui, &mut cp.invert_unpremult, "1 − alpha");
        }
    });
    crate::sections::band(ui, "Mix");
    crate::knob(ui, &mut cp.mix, 0.0..=1.0, "mix", 1.0);
    ui.horizontal(|ui| {
        crate::guide_ui::checkbox(ui, &mut cp.mask_invert, "invert mask");
        crate::guide_ui::checkbox(ui, &mut cp.fringe, "fringe").on_hover_text(t("Only the edge of the mask: 4 × mask × (1 − mask)."));
    });
}
