//! STMap panel: layer and channels read from the "stmap" input, t direction, filter, mix, mask.

use crate::i18n::t;
use adam_engine::{LayerDesc, STMapParams};
use eframe::egui;

const COMPONENTS: [&str; 4] = ["r / x", "g / y", "b / z", "a / w"];

/// `layers`: layers of the "stmap" input (empty if it is not connected).
pub fn panel(ui: &mut egui::Ui, p: &mut STMapParams, layers: &[LayerDesc]) {
    crate::sections::band(ui, "Map");
    if layers.is_empty() {
        ui.colored_label(crate::theme::warn(), t("Connect a STMap to the “stmap” input."));
    }
    let used = p.resolve_layer(layers);
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "layer");
        let shown = if p.layer.is_empty() { format!("{} ({used})", t("automatic")) } else { p.layer.clone() };
        crate::combo::show(ui, egui::ComboBox::from_id_salt("st_layer").selected_text(shown), |ui| {
            crate::combo::value(ui, &mut p.layer, String::new(), t("automatic"));
            for l in layers {
                crate::combo::value(ui, &mut p.layer, l.name.clone(), l.name.as_str());
            }
        });
    })
    .response
    .on_hover_text(t("Automatic: “rgba_f32” (the rgba of a float EXR, kept in float), otherwise “rgba”."));
    if layers.iter().any(|l| l.name == used && !l.float) {
        ui.colored_label(crate::theme::warn(), t("Half precision: up to 2 pixels off in 4K. Write the STMap as a float EXR."));
    }
    ui.horizontal(|ui| {
        for (lab, idx, id) in [("s", &mut p.u_index, "st_u"), ("t", &mut p.v_index, "st_v")] {
            ui.label(lab);
            crate::combo::show(ui, egui::ComboBox::from_id_salt(id).selected_text(COMPONENTS[(*idx).min(3) as usize]), |ui| {
                for (k, name) in COMPONENTS.iter().enumerate() {
                    crate::combo::value(ui, idx, k as u32, *name);
                }
            });
        }
    });
    crate::guide_ui::checkbox(ui, &mut p.t_up, "t from the bottom").on_hover_text(t("Usual convention: t = 0 at the bottom of the image, 1 at the top."));
    crate::geo_ui::filter_combo(ui, "st_filter", &mut p.filter);
    crate::sections::band(ui, "Mix");
    crate::knob(ui, &mut p.mix, 0.0..=1.0, "mix", 1.0);
    crate::guide_ui::checkbox(ui, &mut p.mask_invert, "invert mask");
}
