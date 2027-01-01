//! The Read's panel: the colour space an EXR is taken in, and why.

use crate::i18n::{fill, t};
use adam_engine::exr_space::{label, taken, ExrTag, Why, AUTO, SPACES};
use eframe::egui;

/// Why the EXR is taken in its space, in words (None: the user chose it, nothing to say).
fn reason(why: &Why) -> Option<String> {
    Some(match why {
        Why::Chosen => return None,
        Why::Name => t("Named by the file.").to_string(),
        Why::Chromaticities => t("From the file's chromaticities.").to_string(),
        Why::NoTag => t("The file has no colour tag: taken as ACEScg.").to_string(),
        Why::NotUsed(tag) => fill(t("The file has a colour tag ({}) that is not used."), &[tag]),
        Why::Unknown(name) => fill(t("“{}” is not converted (not linear, or not known): choose the file's space."), &[name]),
        Why::Copied(name) => fill(t("Written by Gear Comp with the colour space name of its source ({}): taken as ACEScg. If the pixels were passed through unconverted, choose the file's space."), &[name]),
        Why::BadChromaticities => t("The file's chromaticities do not make a colour space: choose the file's space.").to_string(),
    })
}

/// The menu, what is done and why (`differ`: not every part of the file goes that way); for a scene made before, a button to go by the file's tag.
pub fn row(ui: &mut egui::Ui, choice: &mut String, tag: Option<&ExrTag>, differ: bool) {
    let auto = fill(t("Automatic ({})"), &[&taken(AUTO, tag).space]);
    let as_is = t("As in the file (ACEScg)");
    let cur = match choice.as_str() {
        "" => as_is.to_string(),
        AUTO => auto.clone(),
        c => label(c).to_string(),
    };
    ui.horizontal(|ui| {
        crate::sections::label(ui, "Input colorspace");
        crate::combo::show(ui, egui::ComboBox::from_id_salt("read_exr_space").selected_text(cur), |ui| {
            crate::combo::value(ui, choice, AUTO.to_string(), auto.clone());
            crate::combo::value(ui, choice, String::new(), as_is);
            for (id, name) in SPACES {
                crate::combo::value(ui, choice, id.to_string(), name);
            }
        });
    });
    let why = taken(choice, tag).why;
    let parts =
        (differ && choice == AUTO).then(|| t("The file's parts are not all in one colour space: each layer goes by its own part.").to_string());
    for text in reason(&why).into_iter().chain(parts) {
        ui.horizontal_top(|ui| {
            crate::sections::skip_label(ui);
            ui.add(egui::Label::new(egui::RichText::new(text).weak()).wrap());
        });
    }
    if let Why::NotUsed(_) = why {
        ui.horizontal(|ui| {
            crate::sections::skip_label(ui);
            if crate::guide_ui::button(ui, "Use the file's colour tag")
                .on_hover_text(t("Converts the colour layers to ACEScg by the tag. Remove any colour space node after this Read that did it."))
                .clicked()
            {
                *choice = AUTO.to_string();
            }
        });
    }
}
