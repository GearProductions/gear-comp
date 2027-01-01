//! The trackers' learned guide in the window: the model (adam-track) loaded once and given to
//! each Tracker or PlanarTracker run (`adam_track::Guide`), and the row of the Tracking section
//! that picks it and says where it is. Its download is `model_files.rs`'s, as every model's.

use crate::i18n::{fill, t};
use crate::model_files::{self, Kind};
use adam_engine::tracker::PointGuide;
use eframe::egui;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

fn data_dir() -> PathBuf {
    adam_core::platform::data_dir()
}

/// What the Tracking section shows about a model.
#[derive(Clone, Debug, PartialEq)]
pub enum GuideState {
    /// No guide chosen.
    Off,
    Ready,
    /// Not on this computer: to download, downloading, or a download that failed (the row
    /// shows which: `model_files::row`).
    Missing,
    /// Not on this system (the model runs on Windows for now).
    Unsupported,
    /// The tracking guide add-on is not installed.
    NotInstalled,
}

/// The window's model: the loaded one.
#[derive(Default)]
pub struct Guides {
    loaded: Option<(String, Arc<Mutex<adam_track::Model>>)>,
}

impl Guides {
    pub fn state(&self, name: &str) -> GuideState {
        if name.is_empty() {
            return GuideState::Off;
        }
        if crate::addons_ai::guide_missing().is_some() {
            return GuideState::NotInstalled;
        }
        if !cfg!(windows) {
            return GuideState::Unsupported;
        }
        match model_files::set(Kind::Track, name).map(model_files::state) {
            Some(model_files::State::Ready) => GuideState::Ready,
            _ => GuideState::Missing,
        }
    }

    /// Each model's state, for the panels.
    pub fn states(&self) -> Vec<(String, GuideState)> {
        adam_track::MODELS.iter().map(|(n, _)| (n.to_string(), self.state(n))).collect()
    }

    /// No run holds the guide's model (it can be let go).
    pub fn idle(&self) -> bool {
        self.loaded.as_ref().is_none_or(|(_, m)| Arc::strong_count(m) == 1)
    }

    /// Lets the model go when no run holds it (another one needs the card's memory): it loads
    /// again at the next run.
    pub fn unload(&mut self) {
        if self.idle() {
            self.loaded = None;
        }
    }

    /// The guide for a run with model `name`, loaded at the first run (a second or two). None
    /// with no model chosen or none installed (or no add-on to run one), `Err` when it does not
    /// load (why).
    pub fn guide(&mut self, name: &str) -> Result<Option<Box<dyn PointGuide>>, String> {
        if name.is_empty() || !cfg!(windows) || crate::addons_ai::guide_missing().is_some() {
            return Ok(None);
        }
        let Some(dir) = adam_track::find_model(name, &data_dir()) else { return Ok(None) };
        if self.loaded.as_ref().is_none_or(|(n, _)| n != name) {
            self.loaded = None;
            let mut m = adam_track::Model::load(&dir).map_err(|e| fill(t("The tracking model “{}” does not load: {}"), &[&name, &e]))?;
            m.warm().map_err(|e| fill(t("The tracking model “{}” does not run on this graphics card: {}"), &[&name, &e]))?;
            self.loaded = Some((name.to_string(), Arc::new(Mutex::new(m))));
        }
        let model = self.loaded.as_ref().map(|(_, m)| m.clone()).expect("loaded");
        Ok(Some(Box::new(adam_track::Guide::new(model))))
    }
}

/// The Tracking section's row: the model that guides the tracking (or none), and where it is
/// (ready, or not on this computer: its download, `model_files::row`).
pub fn row(ui: &mut egui::Ui, model: &mut String, states: &[(String, GuideState)]) {
    // no add-on: one line in place of the row (the node keeps the model it names)
    if let Some(line) = crate::addons_ai::guide_missing() {
        ui.horizontal_wrapped(|ui| {
            crate::guide_ui::label(ui, "learned guide");
            ui.colored_label(ui.visuals().weak_text_color(), line);
            crate::addons_ui::manage_button(ui);
        });
        return;
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "learned guide");
        for (name, label) in adam_track::MODELS {
            ui.selectable_value(model, name.to_string(), t(label)).on_hover_text(match name {
                "tapnextpp_256" => t("About four times faster, a little less sure on small or fast details."),
                _ => t("Sees the image at 512 pixels: follows finer details, through occlusions and fast motion."),
            });
        }
        ui.selectable_value(model, String::new(), t("off")).on_hover_text(t("Correlation only, as before: a track stops when its pattern no longer matches."));
    })
    .response
    .on_hover_text(t(
        "A tracking model (TAPNext++, run on this computer's graphics card) follows the points through the shot; each track is searched where it sees it and refined on the full-resolution image. Hidden frames get no position, and a track comes back once its detail is seen again.",
    ));
    let state = states.iter().find(|(n, _)| n == model).map(|(_, s)| s.clone()).unwrap_or(GuideState::Off);
    let weak = ui.visuals().weak_text_color();
    match state {
        // said above, in place of the row
        GuideState::Off | GuideState::NotInstalled => {}
        GuideState::Ready => {
            ui.colored_label(weak, t("Model installed: the next tracking follows it."));
        }
        GuideState::Unsupported => {
            ui.colored_label(weak, t("The tracking model runs on Windows for now: tracking by correlation only."));
        }
        GuideState::Missing => {
            if let Some(set) = model_files::set(Kind::Track, model) {
                model_files::row(ui, set, t("Model not installed: tracking by correlation only."));
            }
        }
    }
}
