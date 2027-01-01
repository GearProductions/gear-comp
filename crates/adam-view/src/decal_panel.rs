//! Decal node panel: the piece (Cryptomatte, Ctrl+click in the viewer), the automatic
//! fit on the piece, fine placement and rendering.

use crate::i18n::{fill, t};
use crate::knob;
use adam_engine::{CryptoManifest, DecalParams};
use eframe::egui;

/// What the panel asks of the application.
pub enum DecalAction {
    Fit,
}

pub fn decal_panel(ui: &mut egui::Ui, dp: &mut DecalParams, manifests: &[CryptoManifest], has_map: bool) -> Option<DecalAction> {
    let mut act = None;
    let d = DecalParams::default();
    if !has_map {
        ui.colored_label(crate::theme::accent(), t("Connect an image to the “map” input."));
    }
    crate::theme::section(ui, t("Part"), true, |ui| {
        ui.horizontal(|ui| {
            ui.label("Cryptomatte");
            crate::combo::show(ui, egui::ComboBox::from_id_salt("decal_layer").selected_text(dp.layer.as_str()), |ui| {
                for m in manifests {
                    if crate::combo::value(ui, &mut dp.layer, m.layer.clone(), format!("{} ({})", m.layer, m.entries.len())).changed() {
                        dp.fitted = false;
                    }
                }
            });
        });
        if dp.selection.is_empty() {
            ui.weak(t("Ctrl+click on a part in the viewer to choose it."));
        } else {
            let mut remove = None;
            for (i, name) in dp.selection.iter().enumerate() {
                ui.horizontal(|ui| {
                    if ui.small_button("×").on_hover_text(t("Remove from the selection")).clicked() {
                        remove = Some(i);
                    }
                    let short = name.rsplit('/').find(|s| !s.is_empty() && *s != "renderShape").unwrap_or(name);
                    ui.label(short).on_hover_text(name);
                });
            }
            if let Some(i) = remove {
                dp.selection.remove(i);
                dp.fitted = false;
            }
            ui.weak(t("Ctrl+click in the viewer: adds or removes a part."));
        }
        ui.horizontal(|ui| {
            if crate::guide_ui::button(ui, "Fit to the part").on_hover_text(t("Places the map on the selected part, at its aspect ratio")).clicked() {
                act = Some(DecalAction::Fit);
            }
            if dp.fitted {
                ui.weak(fill(t("{} × {} scene units"), &[&format!("{:.3}", dp.size[0]), &format!("{:.3}", dp.size[1])]));
            }
        });
    });
    crate::theme::section(ui, t("Placement"), true, |ui| {
        knob(ui, &mut dp.offset[0], -1.0..=1.0, t("Offset U"), 0.0);
        knob(ui, &mut dp.offset[1], -1.0..=1.0, t("Offset V"), 0.0);
        knob(ui, &mut dp.rotate, -180.0..=180.0, t("Rotation °"), 0.0);
        knob(ui, &mut dp.scale, 0.05..=4.0, t("Scale"), d.scale);
        ui.horizontal(|ui| {
            crate::guide_ui::checkbox(ui, &mut dp.flip_u, "Mirror U");
            crate::guide_ui::checkbox(ui, &mut dp.flip_v, "Mirror V");
            crate::guide_ui::checkbox(ui, &mut dp.tile, "Repeat (pattern)");
        });
    });
    crate::theme::section(ui, t("Look"), true, |ui| {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut dp.mode, 0, t("Lit surface")).on_hover_text(t("Takes the diffuse light of the part; covers its emission"));
            ui.selectable_value(&mut dp.mode, 1, t("Emissive (screen)")).on_hover_text(t("Replaces the emission of the part (screen, sign…)"));
            ui.selectable_value(&mut dp.mode, 2, t("Over")).on_hover_text(t("Laid as is, without lighting"));
        });
        if dp.mode == 1 {
            knob(ui, &mut dp.emission, -6.0..=6.0, t("Emission (stops)"), 0.0);
        }
        knob(ui, &mut dp.opacity, 0.0..=1.0, t("Opacity"), d.opacity);
        knob(ui, &mut dp.mix, 0.0..=1.0, "mix", d.mix);
        crate::guide_ui::checkbox(ui, &mut dp.mask_invert, "invert mask");
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "view");
            ui.selectable_value(&mut dp.view, 0, t("Result"));
            ui.selectable_value(&mut dp.view, 1, t("Decal only"));
            ui.selectable_value(&mut dp.view, 2, t("Part mask"));
        });
    });
    act
}
