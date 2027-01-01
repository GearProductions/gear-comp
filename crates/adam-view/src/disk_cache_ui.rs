//! Panel of the DiskCache node: bypass, what Precache fills, the frames of the range already on
//! disk, Precache in the background (a `gear-comp --precache` job of the Renders panel) and
//! the node's Clear.

use crate::i18n::{fill, t};
use adam_engine::node_cache::Status;
use adam_engine::DiskCacheParams;
use eframe::egui;

/// What the panel asks for (done by the window once the node is no longer borrowed).
pub enum Cmd {
    Precache,
    Cancel,
    Clear,
}

/// What the panel shows, gathered before it borrows the node.
pub struct Ctx {
    /// Frames Precache fills and the status counts.
    pub range: (i32, i32),
    pub status: Option<Status>,
    /// A precache job of this node in the Renders panel: (done 0..1, frames computed, frames
    /// already on disk, whether it runs or waits).
    pub job: Option<(f32, usize, usize, bool)>,
    pub connected: bool,
    /// The folder (None: the cache is off).
    pub folder: Option<String>,
}

fn gb(b: u64) -> String {
    format!("{:.2}", b as f64 / (1u64 << 30) as f64)
}

pub fn panel(ui: &mut egui::Ui, dp: &mut DiskCacheParams, c: &Ctx) -> Option<Cmd> {
    let mut cmd = None;
    crate::sections::band(ui, "Cache");
    ui.weak(t("Stores the image computed above this node on disk, frame by frame and without loss, and reads it back instead of computing it again. Anything changed above gives a new image, computed and stored again: nothing to purge by hand."));
    crate::guide_ui::checkbox(ui, &mut dp.bypass, "bypass")
        .on_hover_text(t("Reads the input live, as if the node were not there: nothing read from or written to disk."));
    crate::guide_ui::checkbox(ui, &mut dp.all_layers, "precache every layer")
        .on_hover_text(t("Precache stores every layer of the input, not only rgba (the other layers are otherwise stored as they are viewed)."));
    crate::sections::band(ui, "Frames");
    let (a, b) = c.range;
    match (&c.folder, &c.status) {
        (None, _) => {
            ui.colored_label(ui.visuals().warn_fg_color, t("The DiskCache folder is off: set one in Settings."));
        }
        (Some(_), Some(s)) => {
            ui.label(fill(t("Frames {} to {}: {} / {} cached ({} at full resolution)"), &[&a, &b, &s.cached, &s.total, &s.full]));
            ui.weak(fill(t("This node: {} GB on disk · folder: {} GB"), &[&gb(s.bytes), &gb(s.store_bytes)]));
        }
        (Some(_), None) => {
            ui.weak(fill(t("Frames {} to {}"), &[&a, &b]));
        }
    }
    if let Some(f) = &c.folder {
        ui.weak(fill(t("Folder: {}"), &[f])).on_hover_text(t("Settings > DiskCache nodes: the folder and its maximum size."));
    }
    match c.job {
        Some((done, computed, skipped, running)) => {
            let text = if running {
                fill(t("Precaching: {} computed, {} already cached"), &[&computed, &skipped])
            } else {
                t("Precache waiting for its turn (Renders panel)").to_string()
            };
            ui.add(egui::ProgressBar::new(done.clamp(0.0, 1.0)).show_percentage().text(text));
            if crate::guide_ui::button(ui, "Cancel").clicked() {
                cmd = Some(Cmd::Cancel);
            }
        }
        None => {
            ui.horizontal(|ui| {
                let can = c.connected && !dp.bypass && c.folder.is_some();
                if crate::guide_ui::button_enabled(ui, can, "Precache")
                    .on_hover_text(t("Computes every frame of the range at full resolution in the background (its own process, progress in the Renders panel) and stores it."))
                    .clicked()
                {
                    cmd = Some(Cmd::Precache);
                }
                if crate::guide_ui::button_enabled(ui, c.folder.is_some(), "Clear cache").on_hover_text(t("Removes the frames this node stored (they are computed again when needed).")).clicked() {
                    cmd = Some(Cmd::Clear);
                }
            });
        }
    }
    if !c.connected {
        ui.colored_label(ui.visuals().warn_fg_color, t("Connect the input whose image is to be stored."));
    }
    cmd
}
