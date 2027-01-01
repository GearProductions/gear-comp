//! ChromaKeyer panel: the usual settings, in the usual order (screen, matte, despill,
//! replacement), plus the clean plate and the masks (node inputs) and the views.
//! Screen and bias eyedroppers: a click takes the average of 5 × 5 pixels of the node's
//! source, a rectangle dragged in the image takes the average of the area.

use crate::i18n::t;
use crate::{knob, PIP_CK_ABIAS, PIP_CK_DBIAS, PIP_CK_REPLACE, PIP_CK_SCREEN};
use adam_engine::{ChromaKeyParams, CHROMAKEY_INSIDE, CHROMAKEY_REPLACE, CHROMAKEY_VIEWS};
use eframe::egui;

fn color_row(ui: &mut egui::Ui, label: &'static str, c: &mut [f32; 3], pip: u8) {
    ui.horizontal(|ui| {
        ui.label(t(label));
        crate::color_picker::rgb_button_pip(ui, c, pip);
        for v in c.iter_mut() {
            crate::numfield::add(ui, egui::DragValue::new(v).speed(0.005).max_decimals(4));
        }
    });
}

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

/// `inputs`: plate, inside mask, exclusion connected.
pub fn panel(ui: &mut egui::Ui, cp: &mut ChromaKeyParams, inputs: [bool; 3]) {
    crate::sections::band(ui, "Screen");
    choice(ui, "ck_view", "view", &mut cp.view, &CHROMAKEY_VIEWS);
    color_row(ui, "screen color", &mut cp.screen, PIP_CK_SCREEN);
    if inputs[0] {
        ui.weak(t("Clean plate connected: the screen color is read from it pixel by pixel."));
    }
    knob(ui, &mut cp.screen_gain, 0.0..=2.0, t("screen gain"), 1.0)
        .on_hover_text(t("How much of the screen color defines the matte: higher keys more."));
    knob(ui, &mut cp.screen_balance, 0.0..=1.0, t("screen balance"), 0.5)
        .on_hover_text(t("Balance between the two other components of the screen color: near 0 the smaller one counts, near 1 the larger."));
    crate::sections::band(ui, "Matte");
    knob(ui, &mut cp.chroma_gain, 0.0..=2.0, t("chroma gain"), 0.0)
        .on_hover_text(t("Uses the chroma difference to the screen to fill the foreground (harder edges)."));
    knob(ui, &mut cp.white_point, 0.0..=1.0, t("white point"), 1.0).on_hover_text(t("Alpha above this point becomes 1."));
    knob(ui, &mut cp.black_point, 0.0..=1.0, t("black point"), 0.0).on_hover_text(t("Alpha below this point becomes 0."));
    color_row(ui, "alpha bias", &mut cp.alpha_bias, PIP_CK_ABIAS);
    ui.weak(t("Alpha bias: pick a foreground color that becomes transparent (screen not pure)."));
    choice(ui, "ck_inside", "inside mask", &mut cp.inside, &CHROMAKEY_INSIDE);
    if inputs[1] {
        crate::guide_ui::checkbox(ui, &mut cp.inside_invert, "invert inside mask");
    }
    if inputs[2] {
        crate::guide_ui::checkbox(ui, &mut cp.garbage_invert, "invert garbage mask");
    }
    crate::sections::band(ui, "Despill");
    crate::guide_ui::checkbox(ui, &mut cp.override_despill, "Use custom despill bias");
    if cp.override_despill {
        color_row(ui, "despill bias", &mut cp.despill_bias, PIP_CK_DBIAS);
        ui.weak(t("Despill bias: pick skin tones or hair."));
    }
    choice(ui, "ck_replace", "replace", &mut cp.replace, &CHROMAKEY_REPLACE);
    if cp.replace > 0 {
        crate::guide_ui::checkbox(ui, &mut cp.replace_alpha_diff, "add-in matte fix").on_hover_text(t("Adds the replace color where the white / black points changed the matte."));
        color_row(ui, "replace color", &mut cp.replace_color, PIP_CK_REPLACE);
        knob(ui, &mut cp.replace_amount, 0.0..=1.0, t("replace amount"), 1.0);
    }
    crate::sections::band(ui, "Output");
    crate::guide_ui::checkbox(ui, &mut cp.premultiply, "premultiply");
    ui.weak(t("Inputs: plate = clean plate (uneven screen), inside = holdout kept opaque, garbage = forced transparent."));
}
