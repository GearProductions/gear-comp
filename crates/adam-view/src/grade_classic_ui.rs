//! Classic Grade panel (GradeClassic): each setting as a single value or per channel (r, g, b, a),
//! with the color wheel to pick a color; reverse, clamps, channels, unpremult, mix.

use crate::i18n::t;
use adam_engine::GradeClassicParams;
use eframe::egui;

/// A classic Grade setting: one value (the four channels together) or r, g, b, a separate
/// (bars in the channel colors). Opening / closing the "4" changes no value; it is the
/// overall bar, when moved, that sets the four channels to the same value.
/// Color button: Gear Comp's picker (wheel, RGB, HSV, TMI).
pub(crate) fn rgba_knob(ui: &mut egui::Ui, id: &str, v: &mut [f32; 4], range: std::ops::RangeInclusive<f32>, label: &str, default: f32) {
    let split_id = egui::Id::new(("ngrade_split", id));
    // GEAR_COMP_TEST_SPLIT: channels split right away (test screenshots)
    let mut split = ui.data(|d| d.get_temp::<bool>(split_id)).unwrap_or(std::env::var_os("GEAR_COMP_TEST_SPLIT").is_some() && id == "gain");
    // different r, g, b (a wheel, the picker): one knob could not show them. Not in the
    // panel's marking pass (anim_ui): its markers differ on every channel
    if (v[0] != v[1] || v[1] != v[2]) && !crate::anim_ui::probing() {
        split = true;
    }
    ui.horizontal(|ui| {
        ui.set_min_height(24.0);
        // Gear: "4", swatch and eyedropper 6 px apart
        ui.spacing_mut().item_spacing.x = 6.0;
        // "4": a small pill (accent once the channels are split)
        let pal = crate::gear_theme::look().pal;
        let (fill, ink) = if split { (pal.accent, pal.on_accent) } else { (ui.visuals().widgets.inactive.bg_fill, pal.ink_muted) };
        let four = egui::Button::new(egui::RichText::new("4").small().color(ink)).fill(fill).min_size(egui::vec2(22.0, 20.0)).corner_radius(6);
        if ui.add(four).on_hover_text(t("Separate r, g, b, a values")).clicked() {
            split = !split;
            // back to one knob: r, g and b take their mean (the colour goes, the level stays)
            if !split && (v[0] != v[1] || v[1] != v[2]) {
                let m = (v[0] + v[1] + v[2]) / 3.0;
                v[..3].copy_from_slice(&[m; 3]);
            }
        }
        let mut c = *v;
        if crate::color_picker::button(ui, egui::Id::new(("ngrade_color", id)), &mut c, *range.end(), false, label) {
            v[0] = c[0];
            v[1] = c[1];
            v[2] = c[2];
            if v[0] != v[1] || v[1] != v[2] {
                split = true;
            }
        }
        if !split {
            let before = v[0];
            // keyed on the four channels: a key on r alone made r move on its own between keys
            // (a tint), which opened the "4" on the next frame
            crate::anim_ui::group_next(3);
            crate::knob(ui, &mut v[0], range.clone(), label, default);
            if v[0] != before {
                let x = v[0];
                *v = [x; 4];
            }
        } else {
            ui.label(egui::RichText::new(label).strong());
        }
    });
    if split {
        ui.indent(split_id, |ui| {
            for (k, name) in ["r", "g", "b", "a"].iter().enumerate() {
                ui.scope(|ui| {
                    ui.visuals_mut().selection.bg_fill = crate::color_picker::CHANNEL_COLORS[k];
                    crate::knob(ui, &mut v[k], range.clone(), &format!("{label} {name}"), default);
                });
            }
        });
    }
    ui.data_mut(|d| d.insert_temp(split_id, split));
}

pub fn panel(ui: &mut egui::Ui, np: &mut GradeClassicParams) {
    // each group of settings on its band of grey, lighter and darker in turn
    let mut band = 0usize;
    let _ = &mut band;
    // Gear: each title with its choice of mode at the right, as a segmented group
    crate::sections::setting_with(
        ui,
        "Channels",
        |ui| {
            crate::theme::segmented(ui, &mut np.alpha, &[(false, "rgb"), (true, "rgba")], true);
        },
        |_| {},
    );
    // two views of the same values: sliders, or wheels (the last one used stays)
    let tab_id = egui::Id::new("grade_classic_tab");
    let mut wheels = ui.data(|d| d.get_temp::<bool>(tab_id)).unwrap_or_else(|| std::env::var_os("GEAR_COMP_TEST_WHEELS").is_some());
    crate::sections::band_with(ui, "Correction", |ui| {
        crate::theme::segmented(ui, &mut wheels, &[(false, t("Sliders")), (true, t("Wheels"))], true);
    });
    {
        ui.data_mut(|d| d.insert_temp(tab_id, wheels));
        ui.add_space(4.0);
        if wheels {
            crate::grade_wheel_ui::tab(ui, np);
        } else {
            // every bar centred on its default: at rest the handles line up (beyond the bar: typed)
            rgba_knob(ui, "blackpoint", &mut np.blackpoint, -1.0..=1.0, "blackpoint", 0.0);
            rgba_knob(ui, "whitepoint", &mut np.whitepoint, 0.0..=2.0, "whitepoint", 1.0);
            rgba_knob(ui, "lift", &mut np.lift, -1.0..=1.0, "lift", 0.0);
            rgba_knob(ui, "gain", &mut np.gain, 0.0..=2.0, "gain", 1.0);
            rgba_knob(ui, "multiply", &mut np.multiply, 0.0..=2.0, "multiply", 1.0);
            rgba_knob(ui, "offset", &mut np.offset, -1.0..=1.0, "offset", 0.0);
            rgba_knob(ui, "gamma", &mut np.gamma, 0.2..=1.8, "gamma", 1.0);
        }
    }
    crate::sections::end_band(ui);
    // Options and Mix fold (Gear: a chevron before the title)
    let _ = &mut band;
    crate::sections::folding_band(ui, t("Options"), true, |ui| {
        ui.horizontal(|ui| {
            crate::guide_ui::checkbox(ui, &mut np.reverse, "reverse");
            crate::guide_ui::checkbox(ui, &mut np.black_clamp, "black clamp");
            crate::guide_ui::checkbox(ui, &mut np.white_clamp, "white clamp");
        });
        crate::guide_ui::checkbox(ui, &mut np.unpremult, "unpremult by rgba.alpha");
    });
    crate::sections::folding_band(ui, t("Mix"), true, |ui| {
        crate::knob(ui, &mut np.mix, 0.0..=1.0, "mix", 1.0);
        crate::guide_ui::checkbox(ui, &mut np.mask_invert, "invert mask");
    });
}
