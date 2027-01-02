//! Panels of the utility nodes: Premult / Unpremult, Switch, Dissolve, FrameHold, FrameRange,
//! Keyer, Sharpen, MaskEdge, Median.

use crate::i18n::{fill, t};
use crate::{knob, knob_int};
use adam_engine::{
    DissolveParams, FrameHoldParams, FrameRangeParams, KeyerParams, MaskEdgeParams, MedianParams, PremultParams, SharpenParams, SwitchParams, KEYER_OPS, KEYER_OUTPUTS, MEDIAN_MAX_RADIUS, SWITCH_INPUTS,
};
use eframe::egui;

pub fn premult_panel(ui: &mut egui::Ui, pp: &mut PremultParams, unpremult: bool) {
    crate::sections::band(ui, "Alpha");
    ui.weak(if unpremult {
        t("The colour divided by the alpha of the input; a pixel whose alpha is 0 is left as it is.")
    } else {
        t("The colour multiplied by the alpha of the input.")
    });
    crate::guide_ui::checkbox(ui, &mut pp.all_layers, "all layers").on_hover_text(t("Also every other layer of the input (AOVs, P, N…), all their channels, by the rgba alpha. Cryptomatte layers are left untouched."));
    crate::guide_ui::checkbox(ui, &mut pp.invert, "1 − alpha");
}

/// `inputs`: the node's inputs (which ones are connected).
pub fn switch_panel(ui: &mut egui::Ui, sp: &mut SwitchParams, inputs: &[Option<usize>]) {
    crate::sections::band(ui, "Input");
    knob_int(ui, &mut sp.which, 0.0..=(SWITCH_INPUTS - 1) as f32, &t("which"), 0.0).on_hover_text(t("Input passed through, untouched (animate it to cut between inputs)."));
    let k = sp.input();
    if inputs.get(k).copied().flatten().is_none() {
        ui.colored_label(ui.visuals().warn_fg_color, fill(t("Input {} is not connected: black."), &[&k]));
    } else {
        ui.weak(fill(t("Shows input {}."), &[&k]));
    }
}

pub fn dissolve_panel(ui: &mut egui::Ui, dp: &mut DissolveParams) {
    crate::sections::band(ui, "Dissolve");
    knob(ui, &mut dp.which, 0.0..=1.0, &t("which"), 0.0).on_hover_text(t("0: input 0, 1: input 1, in between a cross-fade (animatable)."));
    crate::guide_ui::checkbox(ui, &mut dp.mask_invert, "invert mask");
}

/// `frame`: current frame; `input_range`: frame range of the input (if it has one).
pub fn framehold_panel(ui: &mut egui::Ui, fp: &mut FrameHoldParams, frame: i32, input_range: Option<(i32, i32)>) {
    crate::sections::band(ui, "Hold");
    crate::guide_ui::checkbox(ui, &mut fp.first_of_input, "first frame of the input").on_hover_text(t("Hold the first frame of the input's range instead of the frame below."));
    ui.add_enabled_ui(!fp.first_of_input, |ui| {
        knob_int(ui, &mut fp.frame, -1000.0..=10000.0, &t("held frame"), 1.0).on_hover_text(t("Input frame shown on every frame."));
    });
    if crate::guide_ui::button(ui, "Set to current frame").clicked() {
        fp.frame = frame as f32;
        fp.first_of_input = false;
    }
    knob_int(ui, &mut fp.increment, 0.0..=100.0, &t("increment"), 0.0).on_hover_text(t("0: one frame for the whole shot. N: a new frame every N frames, from the held one."));
    ui.weak(fill(t("Here: input frame {}"), &[&fp.source_frame(frame, input_range.map(|r| r.0))]));
}

pub fn framerange_panel(ui: &mut egui::Ui, rp: &mut FrameRangeParams, frame: i32, input_range: Option<(i32, i32)>) {
    crate::sections::band(ui, "Range");
    for (v, label) in [(&mut rp.first, "first frame"), (&mut rp.last, "last frame")] {
        let mut f = *v as f32;
        if knob_int(ui, &mut f, -1000.0..=10000.0, &t(label), 1.0).changed() {
            *v = f.round() as i32;
        }
    }
    if let Some((a, b)) = input_range {
        if crate::guide_ui::button(ui, "Set to input range").on_hover_text(fill(t("Frames {} to {}"), &[&a, &b])).clicked() {
            (rp.first, rp.last) = (a, b);
        }
    }
    crate::guide_ui::checkbox(ui, &mut rp.black_outside, "black outside the range").on_hover_text(t("Otherwise the first and last frames are held."));
    match rp.source_frame(frame) {
        Some(f) => ui.weak(fill(t("Here: input frame {}"), &[&f])),
        None => ui.weak(t("Here: black (outside the range)")),
    };
}

pub fn keyer_panel(ui: &mut egui::Ui, kp: &mut KeyerParams) {
    crate::sections::band(ui, "Key");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "operation");
        let cur = KEYER_OPS.get(kp.operation as usize).copied().unwrap_or(KEYER_OPS[0]);
        crate::combo::show(ui, egui::ComboBox::from_id_salt("keyer_op").selected_text(t(cur)), |ui| {
            for (k, name) in KEYER_OPS.iter().enumerate() {
                crate::combo::value(ui, &mut kp.operation, k as u32, t(name));
            }
        });
    });
    ui.weak(t("Alpha 0 below “low soft”, rising to 1 at “low”, 1 up to “high”, falling to 0 at “high soft” (equal to “high”: no falloff)."));
    let names = ["low soft", "low", "high", "high soft"];
    let defaults = KeyerParams::default().range;
    for k in 0..4 {
        knob(ui, &mut kp.range[k], 0.0..=1.0, &t(names[k]), defaults[k]);
    }
    crate::guide_ui::checkbox(ui, &mut kp.invert, "invert");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "output");
        for (k, name) in KEYER_OUTPUTS.iter().enumerate() {
            ui.selectable_value(&mut kp.output, k as u32, t(name));
        }
    });
    crate::sections::band(ui, "Mix");
    knob(ui, &mut kp.mix, 0.0..=1.0, &t("mix"), 1.0);
    crate::guide_ui::checkbox(ui, &mut kp.mask_invert, "invert mask");
}

pub fn median_panel(ui: &mut egui::Ui, mp: &mut MedianParams) {
    crate::sections::band(ui, "Filter");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "channels");
        for (k, name) in ["r", "g", "b", "a"].iter().enumerate() {
            ui.checkbox(&mut mp.channels[k], *name);
        }
    });
    knob_int(ui, &mut mp.size, 0.0..=MEDIAN_MAX_RADIUS as f32, &t("window radius"), 1.0).on_hover_text(t("1: 3 × 3 pixels, 2: 5 × 5, 3: 7 × 7. Removes dust, fireflies and noise while keeping the edges."));
    crate::guide_ui::checkbox(ui, &mut mp.specks_only, "isolated bright pixels only").on_hover_text(t("Only the pixels that shine alone (fireflies, a sun glint in one pixel) take the median of their window; every other pixel is left exactly as it is, grain and fine detail included."));
    if mp.specks_only {
        knob(ui, &mut mp.speck_ratio, 1.0..=20.0, &t("brighter than"), 4.0).on_hover_text(t("How many times brighter than the median of its window a pixel must be to be a speck."));
        knob(ui, &mut mp.speck_margin, 0.0..=1.0, &t("margin"), 0.1).on_hover_text(t("Added to the limit (scene-linear): raises it in the blacks, where the grain is strong for its level."));
        knob_int(ui, &mut mp.speck_neighbours, 0.0..=8.0, &t("neighbours"), 2.0).on_hover_text(t("A pixel with more neighbours than this at least half as bright is a line or a highlight, not a speck: it is kept."));
    }
    crate::sections::band(ui, "Mix");
    knob(ui, &mut mp.mix, 0.0..=1.0, &t("mix"), 1.0);
    crate::guide_ui::checkbox(ui, &mut mp.mask_invert, "invert mask");
}

pub fn mask_edge_panel(ui: &mut egui::Ui, mp: &mut MaskEdgeParams) {
    let d = MaskEdgeParams::default();
    crate::sections::band(ui, "Edge");
    ui.weak(t("A grade through a blurred mask draws a line along the edge. This mixes the two sides again, each with its own colour."));
    knob(ui, &mut mp.size, 0.0..=200.0, &t("size"), d.size).on_hover_text(t("How far each side's colour is spread under the edge, in pixels: about half the width of the blurred edge, or more."));
    knob(ui, &mut mp.sharp, 1.0..=32.0, &t("sharp edge"), d.sharp).on_hover_text(t("An edge the mask crosses within this many pixels on each side is sharp, and left as it is."));
    crate::sections::band(ui, "Mix");
    knob(ui, &mut mp.mix, 0.0..=1.0, &t("mix"), d.mix);
}

pub fn sharpen_panel(ui: &mut egui::Ui, sp: &mut SharpenParams) {
    crate::sections::band(ui, "Sharpen");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "channels");
        for (k, name) in ["r", "g", "b", "a"].iter().enumerate() {
            ui.checkbox(&mut sp.channels[k], *name);
        }
    });
    knob(ui, &mut sp.size, 0.0..=50.0, &t("size"), 3.0).on_hover_text(t("Size of the blur the image is pushed away from, in pixels (as the Blur node's size; at most about 160)."));
    knob(ui, &mut sp.amount, 0.0..=4.0, &t("amount"), 1.0);
    crate::sections::band(ui, "Mix");
    knob(ui, &mut sp.mix, 0.0..=1.0, &t("mix"), 1.0);
    crate::guide_ui::checkbox(ui, &mut sp.mask_invert, "invert mask");
}
