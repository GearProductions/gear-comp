//! Text node panel: the message (several lines, tokens), font, size and placement, colours,
//! background box for burn-ins.

use crate::i18n::{fill, t};
use crate::knob;
use adam_engine::{TextParams, TEXT_ANCHORS, TEXT_JUSTIFY, TEXT_TOKENS};
use eframe::egui;

fn choice(ui: &mut egui::Ui, id: &str, label: &'static str, v: &mut u32, items: &[&'static str]) {
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, label);
        crate::combo::show(ui, egui::ComboBox::from_id_salt(id).selected_text(t(items[(*v as usize).min(items.len() - 1)])), |ui| {
            for (k, name) in items.iter().enumerate() {
                crate::combo::value(ui, v, k as u32, t(name));
            }
        });
    });
}

/// Font picker: the interface font, or one of the installed font files (filtered by `filter`).
fn font_choice(ui: &mut egui::Ui, font: &mut String) {
    let default = t("Interface font (default)");
    let shown = if font.is_empty() { default.to_string() } else { font.trim_end_matches(|c| c != '.').trim_end_matches('.').to_string() };
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "font");
        let id = ui.id().with("text_font_filter");
        let mut filter: String = ui.data(|d| d.get_temp(id)).unwrap_or_default();
        crate::combo::show(ui, egui::ComboBox::from_id_salt("text_font").selected_text(shown).height(400.0), |ui| {
            ui.add(egui::TextEdit::singleline(&mut filter).hint_text(t("search…")).desired_width(180.0));
            crate::combo::value(ui, font, String::new(), default);
            let f = filter.to_lowercase();
            for name in adam_engine::text::installed_fonts().iter().filter(|n| f.is_empty() || n.to_lowercase().contains(&f)) {
                crate::combo::value(ui, font, name.clone(), name.as_str());
            }
        });
        ui.data_mut(|d| d.insert_temp(id, filter));
    });
    if !font.is_empty() && adam_core::platform::find_font(&[font.as_str()]).is_none() {
        ui.colored_label(ui.visuals().warn_fg_color, fill(t("Font {} is not installed on this computer: the interface font is used."), &[&font]));
    }
}

fn pair(ui: &mut egui::Ui, label: &'static str, v: &mut [f32; 2]) {
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, label);
        crate::numfield::add(ui, egui::DragValue::new(&mut v[0]).speed(1.0).prefix("x ").max_decimals(2));
        crate::numfield::add(ui, egui::DragValue::new(&mut v[1]).speed(1.0).prefix("y ").max_decimals(2));
    });
}

/// `preview`: the message with its tokens replaced at the current frame.
pub fn panel(ui: &mut egui::Ui, tp: &mut TextParams, preview: Option<&str>) {
    crate::sections::band(ui, "Message");
    crate::guide_ui::label(ui, "message");
    ui.add(egui::TextEdit::multiline(&mut tp.message).desired_rows(3).desired_width(f32::INFINITY));
    if let Some(p) = preview.filter(|p| *p != tp.message) {
        ui.weak(fill(t("Shows: {}"), &[&p.replace('\n', " ⏎ ")]));
    }
    egui::CollapsingHeader::new(t("Tokens")).id_salt("text_tokens").show(ui, |ui| {
        ui.weak(t("Replaced at each frame. Click one to add it to the message."));
        egui::Grid::new("text_tokens_grid").num_columns(2).show(ui, |ui| {
            for (token, what) in TEXT_TOKENS {
                if ui.small_button(token).clicked() {
                    tp.message.push_str(token);
                }
                ui.weak(t(what));
                ui.end_row();
            }
        });
    });
    crate::sections::band(ui, "Font & layout");
    font_choice(ui, &mut tp.font);
    knob(ui, &mut tp.size, 4.0..=400.0, t("size"), 48.0).on_hover_text(t("Font size in pixels, at full resolution."));
    pair(ui, "position", &mut tp.position);
    ui.weak(t("Pixels from the top left of the image."));
    choice(ui, "text_justify", "justify", &mut tp.justify, &TEXT_JUSTIFY);
    choice(ui, "text_anchor", "anchor", &mut tp.anchor, &TEXT_ANCHORS);
    knob(ui, &mut tp.tracking, -10.0..=50.0, t("tracking"), 0.0).on_hover_text(t("Pixels added after each character (full resolution)."));
    knob(ui, &mut tp.leading, 0.5..=3.0, t("leading"), 1.0).on_hover_text(t("Line spacing, times the font's own."));
    crate::sections::band(ui, "Colour");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "color");
        crate::color_picker::rgb_button(ui, &mut tp.color);
    });
    knob(ui, &mut tp.opacity, 0.0..=1.0, t("opacity"), 1.0);
    crate::guide_ui::checkbox(ui, &mut tp.background, "background box")
        .on_hover_text(t("A box behind the text, for burn-ins that stay readable over any image."));
    if tp.background {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "box color");
            crate::color_picker::rgb_button(ui, &mut tp.bg_color);
        });
        knob(ui, &mut tp.bg_opacity, 0.0..=1.0, t("box opacity"), 0.6);
        knob(ui, &mut tp.bg_padding, 0.0..=100.0, t("padding"), 10.0).on_hover_text(t("Margin around the text, in pixels at full resolution."));
    }
    crate::guide_ui::checkbox(ui, &mut tp.mask_invert, "invert mask");
}
