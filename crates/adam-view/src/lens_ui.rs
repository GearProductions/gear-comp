//! LensDistortion panel: model, direction, coefficients, center and normalization, zoom, filter,
//! mix and mask.

use crate::i18n::t;
use adam_engine::LensDistortionParams;
use eframe::egui;

fn coef(ui: &mut egui::Ui, v: &mut f32, name: &str) {
    ui.label(name);
    crate::numfield::add(ui, egui::DragValue::new(v).speed(0.0005).max_decimals(6));
}

pub fn panel(ui: &mut egui::Ui, p: &mut LensDistortionParams) {
    crate::sections::band(ui, "Model");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "model");
        let label = |m: &str| match m {
            "fisheye" => t("Fisheye (Kannala-Brandt)"),
            "division" => t("Division (one or two terms)"),
            _ => t("Brown-Conrady (radial + tangential)"),
        };
        crate::combo::show(ui, egui::ComboBox::from_id_salt("lens_model").selected_text(label(&p.model)), |ui| {
            for m in adam_engine::lens::MODELS {
                crate::combo::value(ui, &mut p.model, m.to_string(), label(m));
            }
        });
    })
    .response
    .on_hover_text(t("Published models; the coefficients are those of OpenCV calibrations (normalization “focal”)."));
    ui.horizontal(|ui| {
        ui.selectable_value(&mut p.direction, "undistort".to_string(), t("undistort")).on_hover_text(t("Removes the lens distortion (straight lines become straight)."));
        ui.selectable_value(&mut p.direction, "distort".to_string(), t("distort")).on_hover_text(t("Applies the lens distortion (puts a CG render back into the lens)."));
    });
    crate::sections::band(ui, "Coefficients");
    ui.horizontal(|ui| match p.model.as_str() {
        "fisheye" => {
            for (i, n) in ["k1", "k2", "k3", "k4"].iter().enumerate() {
                coef(ui, &mut p.k[i], n);
            }
        }
        "division" => {
            coef(ui, &mut p.k[0], "k1");
            coef(ui, &mut p.k[1], "k2");
        }
        _ => {
            for (i, n) in ["k1", "k2", "k3"].iter().enumerate() {
                coef(ui, &mut p.k[i], n);
            }
        }
    });
    if p.model == "brown" {
        ui.horizontal(|ui| {
            coef(ui, &mut p.p[0], "p1");
            coef(ui, &mut p.p[1], "p2");
        });
    }
    if p.model == "fisheye" && p.k == [0.0; 4] {
        ui.weak(t("Without coefficients: equidistant fisheye (angle proportional to the distance)."));
    }
    crate::sections::band(ui, "Image");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "normalization");
        ui.selectable_value(&mut p.norm, "diagonal".to_string(), t("half diagonal")).on_hover_text(t("r = 1 in the corners."));
        ui.selectable_value(&mut p.norm, "width".to_string(), t("half width")).on_hover_text(t("r = 1 on the left and right edges."));
        ui.selectable_value(&mut p.norm, "focal".to_string(), t("focal (px)")).on_hover_text(t("Focal length in pixels (fx, fy), as in an OpenCV calibration."));
    });
    if p.norm == "focal" {
        ui.horizontal(|ui| {
            ui.label("fx");
            crate::numfield::add(ui, egui::DragValue::new(&mut p.focal[0]).speed(1.0).range(1.0..=100000.0));
            ui.label("fy");
            crate::numfield::add(ui, egui::DragValue::new(&mut p.focal[1]).speed(1.0).range(1.0..=100000.0));
        });
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "center offset");
        crate::numfield::add(ui, egui::DragValue::new(&mut p.center[0]).speed(0.5).prefix("x "));
        crate::numfield::add(ui, egui::DragValue::new(&mut p.center[1]).speed(0.5).prefix("y "));
    })
    .response
    .on_hover_text(t("Optical centre relative to the image centre, in pixels, Y up. From an OpenCV calibration: x = cx − width / 2, y = height / 2 − cy."));
    crate::knob(ui, &mut p.scale, 0.5..=2.0, "zoom", 1.0).on_hover_text(t("Enlarges the result around the centre (hides the black edges of an undistortion)."));
    crate::geo_ui::filter_combo(ui, "lens_filter", &mut p.filter);
    crate::sections::band(ui, "Mix");
    crate::knob(ui, &mut p.mix, 0.0..=1.0, "mix", 1.0);
    crate::guide_ui::checkbox(ui, &mut p.mask_invert, "invert mask");
}
