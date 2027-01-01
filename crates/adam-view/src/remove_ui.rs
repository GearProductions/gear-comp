//! Remove panel: operation (remove / keep only) and four
//! channel choices: none, all layers, a whole layer or a single channel of a layer.

use crate::i18n::t;
use adam_engine::{LayerDesc, RemoveEffect, RemoveParams};
use eframe::egui;

/// Text of a channel choice.
fn label(v: &str) -> String {
    match v {
        "" => t("none").to_string(),
        "all" => t("all").to_string(),
        _ => v.to_string(),
    }
}

fn channel_combo(ui: &mut egui::Ui, k: usize, value: &mut String, layers: &[LayerDesc]) {
    crate::combo::show(ui, egui::ComboBox::from_id_salt(("remove_ch", k)).selected_text(label(value)).width(170.0).height(500.0), |ui| {
        crate::combo::value(ui, value, String::new(), t("none"));
        crate::combo::value(ui, value, "all".to_string(), t("all"));
        ui.separator();
        for l in layers {
            // the whole layer, then its channels one by one (indented)
            crate::combo::value(ui, value, l.name.clone(), egui::RichText::new(&l.name).strong());
            if l.channels.len() > 1 {
                for c in &l.channels {
                    let v = format!("{}.{}", l.name, c);
                    crate::combo::value(ui, value, v.clone(), format!("      {v}"));
                }
            }
        }
    });
}

pub fn panel(ui: &mut egui::Ui, rp: &mut RemoveParams, input_layers: &[LayerDesc]) {
    crate::sections::band(ui, "Channels");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "operation");
        ui.selectable_value(&mut rp.keep, false, t("remove")).on_hover_text(t("Removes the chosen layers or channels"));
        ui.selectable_value(&mut rp.keep, true, t("keep")).on_hover_text(t("Keeps only the chosen layers or channels"));
    });
    egui::Grid::new("remove_grid").num_columns(2).spacing([10.0, 4.0]).show(ui, |ui| {
        for k in 0..4 {
            ui.label(if k == 0 { t("channels") } else { t("and") });
            channel_combo(ui, k, &mut rp.channels[k], input_layers);
            ui.end_row();
        }
    });
    // summary: what comes out of the node
    ui.add_space(4.0);
    let mut kept = 0;
    let mut gone = Vec::new();
    for l in input_layers {
        match rp.effect(l) {
            RemoveEffect::Keep => kept += 1,
            RemoveEffect::Drop => gone.push(l.name.clone()),
            RemoveEffect::Partial(m) => {
                kept += 1;
                for (i, c) in l.channels.iter().enumerate().take(4) {
                    if !m[i] {
                        gone.push(format!("{}.{}", l.name, c));
                    }
                }
            }
        }
    }
    ui.weak(crate::i18n::fill(t("Output: {} layer(s) kept"), &[&kept]));
    if !gone.is_empty() {
        let shown: Vec<&str> = gone.iter().take(8).map(String::as_str).collect();
        let more = if gone.len() > 8 { format!(" … (+{})", gone.len() - 8) } else { String::new() };
        ui.weak(format!("{} {}{}", t("Removed:"), shown.join(", "), more));
    }
}
