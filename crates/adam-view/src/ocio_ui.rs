//! OCIO node panel: the mode, then its settings (colour spaces grouped by family, the LUT / CDL
//! file, CDL values, display / view), the direction; the GPU path taken or why the image passes
//! through; unpremult, mix, mask. Also the colour space menu of the Write.

use crate::i18n::{fill, t};
use adam_engine::{OcioInterp, OcioMode, OcioParams};
use adam_ocio::ops::ConfigInfo;
use eframe::egui;
use std::sync::Arc;

/// The graph's OCIO config (the viewer's), read once.
pub fn config_info() -> Option<Arc<ConfigInfo>> {
    adam_engine::ocio_node::config_path().and_then(|c| adam_ocio::ops::config_info(&c).ok())
}

/// A display transform needs a colour space as input. Other conversions also take named transforms.
pub fn colorspace_combo(ui: &mut egui::Ui, id: &str, value: &mut String, info: Option<&ConfigInfo>, named: bool) {
    crate::combo::show(ui, egui::ComboBox::from_id_salt(id).selected_text(value.as_str()).width(230.0).height(420.0), |ui| {
        let Some(info) = info else {
            ui.weak(t("No OCIO config found."));
            return;
        };
        for (family, spaces) in info.by_family() {
            ui.label(egui::RichText::new(family).small().weak());
            for c in spaces {
                let r = crate::combo::value(ui, value, c.name.clone(), &c.name);
                let mut tip = c.description.clone();
                if !c.aliases.is_empty() {
                    tip = format!("{tip}\n{} {}", t("Aliases:"), c.aliases.join(", ")).trim().to_string();
                }
                if !tip.is_empty() {
                    r.on_hover_text(tip);
                }
            }
        }
        if !named {
            return;
        }
        let Ok(cfg) = adam_ocio::ops::config(&info.path) else { return };
        if !cfg.named_transforms.is_empty() {
            ui.separator();
        }
        for transform in &cfg.named_transforms {
            crate::combo::value(ui, value, transform.name.clone(), &transform.name).on_hover_text(&transform.description);
        }
    });
    // a name from another config (scene opened elsewhere): said, not replaced
    let Some(info) = info else { return };
    if value.is_empty() || info.canonical(value).is_some() {
        return;
    }
    let Ok(cfg) = adam_ocio::ops::config(&info.path) else { return };
    let name = cfg.resolve_vars(value);
    if cfg.colorspace(&name).is_none() && (!named || cfg.named_transform(&name).is_none()) {
        ui.colored_label(crate::theme::error(), fill(t("“{}” is not in this OCIO config"), &[value]));
    }
}

/// r, g, b knobs: one knob for the three, or each apart (the "3" button), like the Grade's.
fn rgb_knob(ui: &mut egui::Ui, id: &str, v: &mut [f32; 3], range: std::ops::RangeInclusive<f32>, label: &str, default: f32) {
    let split_id = egui::Id::new(("ocio_split", id));
    let mut split = ui.data(|d| d.get_temp::<bool>(split_id)).unwrap_or(v[0] != v[1] || v[1] != v[2]);
    ui.horizontal(|ui| {
        if ui.selectable_label(split, "3").on_hover_text(t("Separate r, g, b values")).clicked() {
            split = !split;
        }
        if !split {
            let before = v[0];
            crate::knob(ui, &mut v[0], range.clone(), label, default);
            if v[0] != before {
                *v = [v[0]; 3];
            }
        } else {
            ui.label(egui::RichText::new(label).strong());
        }
    });
    if split {
        ui.indent(split_id, |ui| {
            for (k, name) in ["r", "g", "b"].iter().enumerate() {
                ui.scope(|ui| {
                    ui.visuals_mut().selection.bg_fill = crate::color_picker::CHANNEL_COLORS[k];
                    crate::knob(ui, &mut v[k], range.clone(), &format!("{label} {name}"), default);
                });
            }
        });
    }
    ui.data_mut(|d| d.insert_temp(split_id, split));
}

fn pick_file(p: &mut OcioParams) {
    let exts = adam_ocio::ops::lut_extensions();
    let mut dlg = rfd::FileDialog::new().set_title(t("LUT or CDL file"));
    if !exts.is_empty() {
        let e: Vec<&str> = exts.iter().map(|s| s.as_str()).collect();
        dlg = dlg.add_filter(t("LUT / CDL files"), &e);
    }
    let file = p.file_path();
    if let Some(dir) = std::path::Path::new(&file).parent().filter(|d| d.is_dir()) {
        dlg = dlg.set_directory(dir);
    }
    if let Some(f) = dlg.pick_file() {
        p.file = f.to_string_lossy().replace('\\', "/");
    }
}

pub fn panel(ui: &mut egui::Ui, p: &mut OcioParams) {
    crate::sections::band(ui, "Mode");
    let info = config_info();
    let info = info.as_deref();
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "mode");
        crate::combo::show(ui, egui::ComboBox::from_id_salt("ocio_mode").selected_text(t(p.mode.name())), |ui| {
            for m in OcioMode::ALL {
                crate::combo::value(ui, &mut p.mode, m, t(m.name()));
            }
        });
    });
    crate::sections::band(ui, "Transform");
    match p.mode {
        OcioMode::ColorSpace => {
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "in");
                colorspace_combo(ui, "ocio_src", &mut p.src, info, true);
            });
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "out");
                colorspace_combo(ui, "ocio_dst", &mut p.dst, info, true);
            });
            if crate::guide_ui::button(ui, "↔ Swap in / out").clicked() {
                std::mem::swap(&mut p.src, &mut p.dst);
            }
            crate::guide_ui::checkbox(ui, &mut p.inverse, "inverse (out → in)");
        }
        OcioMode::File => {
            crate::guide_ui::label(ui, "file");
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut p.file).desired_width(ui.available_width() - 40.0));
                if ui.button("…").on_hover_text(t("Choose a LUT or CDL file")).clicked() {
                    pick_file(p);
                }
            });
            let ext = std::path::Path::new(&p.file).extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            if matches!(ext.as_str(), "ccc" | "cdl" | "cc") {
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "CCC id");
                    ui.add(egui::TextEdit::singleline(&mut p.cccid).desired_width(160.0)).on_hover_text(t("The correction to take from the collection (empty: the first)."));
                });
            }
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "interpolation");
                crate::combo::show(ui, egui::ComboBox::from_id_salt("ocio_interp").selected_text(t(p.interp.name())), |ui| {
                    for i in OcioInterp::ALL {
                        crate::combo::value(ui, &mut p.interp, i, t(i.name()));
                    }
                });
            });
            crate::guide_ui::checkbox(ui, &mut p.inverse, "inverse");
        }
        OcioMode::Cdl => {
            rgb_knob(ui, "ocio_slope", &mut p.slope, 0.0..=4.0, t("slope"), 1.0);
            rgb_knob(ui, "ocio_offset", &mut p.offset, -0.5..=0.5, t("offset"), 0.0);
            rgb_knob(ui, "ocio_power", &mut p.power, 0.2..=4.0, t("power"), 1.0);
            crate::knob(ui, &mut p.saturation, 0.0..=2.0, t("saturation"), 1.0);
            crate::guide_ui::checkbox(ui, &mut p.inverse, "inverse");
            let err_id = egui::Id::new("ocio_cdl_read_error");
            if crate::guide_ui::button(ui, "Load values from a .cc / .ccc / .cdl file…").clicked() {
                if let Some(f) = rfd::FileDialog::new().set_title(t("CDL file")).add_filter("CDL", &["cc", "ccc", "cdl"]).pick_file() {
                    let err = match adam_ocio::ops::read_cdl(&f.to_string_lossy(), "") {
                        Ok((s, o, pw, sat)) => {
                            p.slope = s.map(|x| x as f32);
                            p.offset = o.map(|x| x as f32);
                            p.power = pw.map(|x| x as f32);
                            p.saturation = sat as f32;
                            String::new()
                        }
                        Err(e) => e.to_string(),
                    };
                    ui.data_mut(|d| d.insert_temp(err_id, err));
                }
            }
            if let Some(e) = ui.data(|d| d.get_temp::<String>(err_id)).filter(|e| !e.is_empty()) {
                ui.colored_label(crate::theme::error(), e);
            }
            ui.weak(t("ASC CDL without clamping: (in × slope + offset) ^ power, then saturation (Rec.709 luma)."));
        }
        OcioMode::Display => {
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "in");
                colorspace_combo(ui, "ocio_dsrc", &mut p.src, info, false);
            });
            let displays = info.map(|i| i.displays.clone()).unwrap_or_default();
            let before = p.display.clone();
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "display");
                crate::combo::show(ui, egui::ComboBox::from_id_salt("ocio_disp").selected_text(p.display.as_str()), |ui| {
                    for (d, _) in &displays {
                        crate::combo::value(ui, &mut p.display, d.clone(), d);
                    }
                });
            });
            let views = displays.iter().find(|(d, _)| *d == p.display).map(|(_, v)| v.clone()).unwrap_or_default();
            if !views.is_empty() && (p.view.is_empty() || before != p.display && !views.contains(&p.view)) {
                p.view = views[0].clone();
            }
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "view");
                crate::combo::show(ui, egui::ComboBox::from_id_salt("ocio_view").selected_text(p.view.as_str()), |ui| {
                    for v in &views {
                        crate::combo::value(ui, &mut p.view, v.clone(), v);
                    }
                });
            });
            crate::guide_ui::checkbox(ui, &mut p.inverse, "inverse (display → scene)");
            ui.weak(t("Baked into a 3D LUT on the graphics card (close to OCIO, not exact at the gamut edges): for a delivery, use the Write's output colour space or display transform, computed exactly."));
        }
    }
    crate::sections::band(ui, "Status");
    match adam_engine::ocio_node::status(p) {
        Ok(desc) => {
            let desc = if desc == "identity" { t("identity: the image passes through").to_string() } else { fill(t("on the graphics card: {}"), &[&desc]) };
            ui.colored_label(crate::theme::ok(), desc);
        }
        Err(e) => {
            ui.colored_label(crate::theme::error(), crate::i18n::t_dyn(&e)).on_hover_text(t("The image passes through unchanged until this is fixed."));
        }
    }
    crate::guide_ui::checkbox(ui, &mut p.unpremult, "unpremult").on_hover_text(t("The colours are divided by the alpha (where it is above 0) before the transform and multiplied by it again after."));
    crate::knob(ui, &mut p.mix, 0.0..=1.0, "mix", 1.0);
    crate::guide_ui::checkbox(ui, &mut p.mask_invert, "invert mask");
}
