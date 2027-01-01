//! Grid panel: the usual Grid settings (usual order: grid, color, output) and the
//! grid projected by the P pass (floor, walls, three planes), with the origin picked with Ctrl + click.

use crate::i18n::t;
use crate::knob;
use adam_engine::{GridParams, GRID_OUTPUTS, GRID_PLANES, GRID_PREMULTS, GRID_RAMPS, GRID_SOURCES};
use eframe::egui;

fn choice(ui: &mut egui::Ui, id: &str, label: &'static str, v: &mut u32, items: &[&'static str]) {
    ui.horizontal(|ui| {
        ui.label(t(label));
        crate::combo::show(ui, egui::ComboBox::from_id_salt(id).selected_text(t(items[(*v as usize).min(items.len() - 1)])), |ui| {
            for (k, name) in items.iter().enumerate() {
                crate::combo::value(ui, v, k as u32, t(name));
            }
        });
    });
}

fn pair(ui: &mut egui::Ui, label: &'static str, v: &mut [f32; 2], speed: f64) {
    ui.horizontal(|ui| {
        ui.label(t(label));
        crate::numfield::add(ui, egui::DragValue::new(&mut v[0]).speed(speed).prefix("x ").max_decimals(3));
        crate::numfield::add(ui, egui::DragValue::new(&mut v[1]).speed(speed).prefix("y ").max_decimals(3));
    });
}

/// `layers`: layers of the input (for the P pass).
pub fn panel(ui: &mut egui::Ui, gp: &mut GridParams, layers: &[String]) {
    crate::sections::band(ui, "Grid");
    choice(ui, "grid_src", "source", &mut gp.source, &GRID_SOURCES);
    if gp.source == 0 {
        pair(ui, "number", &mut gp.number, 0.05);
        pair(ui, "size", &mut gp.size, 0.05);
        pair(ui, "translate", &mut gp.translate, 0.5);
        gp.number = gp.number.map(|v| v.max(0.01));
        gp.size = gp.size.map(|v| v.max(0.0));
    } else {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "position pass");
            crate::combo::show(ui, egui::ComboBox::from_id_salt("grid_layer").selected_text(gp.layer.as_str()), |ui| {
                for l in layers {
                    crate::combo::value(ui, &mut gp.layer, l.clone(), l.as_str());
                }
            });
        });
        if !layers.iter().any(|l| *l == gp.layer) {
            ui.colored_label(crate::theme::accent(), t("No such layer: no grid is drawn."));
        }
        choice(ui, "grid_plane", "plane", &mut gp.plane, &GRID_PLANES);
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "spacing");
            for (k, axis) in ["X ", "Y ", "Z "].iter().enumerate() {
                let used = match gp.plane {
                    1 => k != 2,
                    2 => k != 0,
                    3 => true,
                    _ => k != 1,
                };
                if used {
                    crate::numfield::add(ui, egui::DragValue::new(&mut gp.spacing[k]).speed(0.5).range(0.001..=1e7).prefix(*axis).max_decimals(3));
                }
            }
        });
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "origin");
            for (k, axis) in ["X ", "Y ", "Z "].iter().enumerate() {
                crate::numfield::add(ui, egui::DragValue::new(&mut gp.origin[k]).speed(0.5).prefix(*axis).max_decimals(3));
            }
        });
        ui.weak(t("In the viewer: Ctrl+click puts the origin of the grid on the point under the cursor."));
        knob(ui, &mut gp.rotate, -180.0..=180.0, t("rotate"), 0.0).on_hover_text(t("Around the normal of the plane (around Y for the floor and the three planes)."));
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "line width");
            crate::numfield::add(ui, egui::DragValue::new(&mut gp.line_width).speed(0.05).range(0.0..=1e6).max_decimals(3));
            crate::guide_ui::checkbox(ui, &mut gp.width_px, "in pixels").on_hover_text(t("Checked: constant width on screen. Unchecked: width in scene units (thinner in the distance)."));
        });
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "major line every");
            crate::numfield::add(ui, egui::DragValue::new(&mut gp.major_every).range(0..=100)).on_hover_text(t("0: no major lines"));
            if gp.major_every > 0 {
                crate::guide_ui::label(ui, "width ×");
                crate::numfield::add(ui, egui::DragValue::new(&mut gp.major_scale).speed(0.05).range(0.0..=20.0).max_decimals(2));
            }
        });
    }
    crate::sections::band(ui, "Look");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "color");
        crate::color_picker::rgba_button(ui, &mut gp.color);
    });
    choice(ui, "grid_ramp", "ramp", &mut gp.ramp, &GRID_RAMPS);
    if gp.ramp > 0 {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "color 0");
            crate::color_picker::rgba_button(ui, &mut gp.color0);
        });
        pair(ui, "point 0", &mut gp.p0, 1.0);
        pair(ui, "point 1", &mut gp.p1, 1.0);
    }
    crate::sections::band(ui, "Mix");
    crate::guide_ui::checkbox(ui, &mut gp.invert, "invert");
    knob(ui, &mut gp.opacity, 0.0..=1.0, t("opacity"), 1.0);
    crate::guide_ui::checkbox(ui, &mut gp.replace, "replace").on_hover_text(t("The grid replaces the image instead of going over it."));
    choice(ui, "grid_out", "output", &mut gp.output, &GRID_OUTPUTS);
    choice(ui, "grid_pm", "premult", &mut gp.premult, &GRID_PREMULTS);
    knob(ui, &mut gp.mix, 0.0..=1.0, "mix", 1.0);
    crate::guide_ui::checkbox(ui, &mut gp.mask_invert, "invert mask");
}
