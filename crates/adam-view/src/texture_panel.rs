//! Texture node panel: the piece (Cryptomatte, Ctrl+click), the USD scene, placement
//! in UV space and rendering.

use crate::i18n::{fill, t};
use crate::knob;
use adam_engine::{CryptoManifest, TextureParams};
use eframe::egui;

/// Returns true when the USD scene of the connected render must be loaded.
pub fn texture_panel(ui: &mut egui::Ui, tp: &mut TextureParams, manifests: &[CryptoManifest], has_map: bool, status: Option<String>) -> bool {
    crate::sections::band(ui, "Map");
    let mut from_render = false;
    let d = TextureParams::default();
    if !has_map {
        ui.colored_label(crate::theme::accent(), t("Connect an image to the “map” input."));
    }
    if let Some(s) = status {
        ui.colored_label(crate::theme::accent(), s);
    }
    crate::theme::section(ui, t("Part"), true, |ui| {
        ui.horizontal(|ui| {
            ui.label("Cryptomatte");
            crate::combo::show(ui, egui::ComboBox::from_id_salt("tex_layer").selected_text(tp.layer.as_str()), |ui| {
                for m in manifests {
                    crate::combo::value(ui, &mut tp.layer, m.layer.clone(), format!("{} ({})", m.layer, m.entries.len()));
                }
            });
        });
        if tp.selection.is_empty() {
            ui.weak(t("Ctrl+click on a part in the viewer to choose it."));
        } else {
            let mut remove = None;
            for (i, name) in tp.selection.iter().enumerate() {
                ui.horizontal(|ui| {
                    if ui.small_button("×").on_hover_text(t("Remove from the selection")).clicked() {
                        remove = Some(i);
                    }
                    let short = name.rsplit('/').find(|s| !s.is_empty() && *s != "renderShape").unwrap_or(name);
                    ui.label(short).on_hover_text(name);
                });
            }
            if let Some(i) = remove {
                tp.selection.remove(i);
            }
            ui.weak(t("Ctrl+click in the viewer: adds or removes a part."));
        }
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "USD scene");
            if crate::guide_ui::button(ui, "⤓ from the connected render").on_hover_text(t("Reads the USD scene written by husk in the connected render")).clicked() {
                from_render = true;
            }
            if ui.button("…").on_hover_text(t("Choose a USD file")).clicked() {
                if let Some(p) = rfd::FileDialog::new().add_filter("USD", &crate::any_case(&["usd", "usda", "usdc", "usdz"])).pick_file() {
                    tp.usd = p.to_string_lossy().replace('\\', "/");
                }
            }
        });
        ui.add(egui::TextEdit::singleline(&mut tp.usd).hint_text(t("from the render (husk metadata)")).desired_width(f32::INFINITY));
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "UV set");
            ui.add(egui::TextEdit::singleline(&mut tp.uv_set).desired_width(80.0));
        });
    });
    crate::theme::section(ui, t("Placement (UV)"), true, |ui| {
        knob(ui, &mut tp.repeat[0], 0.1..=50.0, t("Repeat U"), d.repeat[0]);
        knob(ui, &mut tp.repeat[1], 0.1..=50.0, t("Repeat V"), d.repeat[1]);
        knob(ui, &mut tp.offset[0], -1.0..=1.0, t("Offset U"), 0.0);
        knob(ui, &mut tp.offset[1], -1.0..=1.0, t("Offset V"), 0.0);
        knob(ui, &mut tp.rotate, -180.0..=180.0, t("Rotation °"), 0.0);
        crate::guide_ui::checkbox(ui, &mut tp.flip_v, "Mirror V");
    });
    crate::theme::section(ui, t("Look"), true, |ui| {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut tp.mode, 0, t("Lit surface")).on_hover_text(t("Takes the diffuse light of the part; covers its emission"));
            ui.selectable_value(&mut tp.mode, 1, t("Emissive (screen)")).on_hover_text(t("Replaces the emission of the part (screen, sign…)"));
            ui.selectable_value(&mut tp.mode, 2, t("Over")).on_hover_text(t("Laid as is, without lighting"));
        });
        if tp.mode == 1 {
            knob(ui, &mut tp.emission, -6.0..=6.0, t("Emission (stops)"), 0.0);
        }
        // the Merge modes, in the Merge's order; over = the mode's own way
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "Blend");
            let ops = adam_engine::MERGE_OPS.map(|(v, n)| (v, n));
            let cur = ops.iter().find(|o| o.0 == tp.blend).map_or("over", |o| o.1);
            crate::combo::show(ui, egui::ComboBox::from_id_salt("tex_blend").selected_text(if tp.blend == 6 { t(cur) } else { cur }).height(600.0), |ui| {
                for (i, n) in ops {
                    if i == 6 {
                        ui.separator();
                    }
                    crate::combo::value(ui, &mut tp.blend, i, if i == 6 { t(n) } else { n });
                }
            });
        })
        .response
        .on_hover_text(t("How the map mixes with the image, like a Merge (map = A, image = B); over: the look's own way"));
        knob(ui, &mut tp.opacity, 0.0..=1.0, t("Opacity"), d.opacity);
        knob(ui, &mut tp.mix, 0.0..=1.0, "mix", d.mix);
        crate::guide_ui::checkbox(ui, &mut tp.mask_invert, "invert mask");
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "view");
            ui.selectable_value(&mut tp.view, 0, t("Result"));
            ui.selectable_value(&mut tp.view, 1, t("Texture only"));
            ui.selectable_value(&mut tp.view, 2, "UV");
        });
    });
    let _ = fill;
    from_render
}
