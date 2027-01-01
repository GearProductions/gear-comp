//! Render > Review score mixer. The modal owns its history and never edits the image graph.
mod instrument;
mod document;
#[cfg(windows)]
mod playback;
#[cfg(test)]
mod tests;

use crate::guide_ui;
use crate::i18n::{fill, t};
use adam_video::{ReviewScore, ScoreMode, ScoreSummary};
use anyhow::{ensure, Result};
use document::Document;
use eframe::egui;
use std::{path::PathBuf, thread::JoinHandle, time::Duration};

/// Set in egui's memory while the mixer is open: the shortcuts of the scene behind it wait
/// (`graph_ui::text_field_focused`), Ctrl+W, the in / out points and the timeline's included.
pub const OPEN: &str = "adam_score_mixer_open";

pub struct Mixer {
    doc: Document,
    confirm: bool,
    status: String,
    job: Option<JoinHandle<Result<Render>>>,
    output: Option<PathBuf>,
    instrument: Option<(usize, usize)>,
    #[cfg(windows)]
    playing: Option<playback::Playback>,
}

struct Render {
    summary: ScoreSummary,
    preview: Option<Vec<u8>>,
}

impl Drop for Mixer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// A text of a set width in a row, at the left of its place (`add_sized` centres it).
fn left_cell(ui: &mut egui::Ui, width: f32, text: egui::RichText) -> egui::Response {
    ui.allocate_ui_with_layout(egui::vec2(width, 22.), egui::Layout::left_to_right(egui::Align::Center), |ui| {
        ui.set_min_width(width);
        ui.add(egui::Label::new(text).truncate())
    })
    .inner
}

impl Mixer {
    pub fn open(path: PathBuf) -> Result<Self> {
        Ok(Self {
            doc: Document::open(path)?,
            confirm: false,
            status: String::new(),
            job: None,
            output: None,
            instrument: None,
            #[cfg(windows)]
            playing: None,
        })
    }

    pub fn pick() -> Result<Option<Self>> {
        rfd::FileDialog::new().set_title(t("Open review score")).add_filter("JSON", &["json", "JSON"]).pick_file().map(Self::open).transpose()
    }

    fn save(&mut self) -> bool {
        match self.doc.save() {
            Ok(()) => {
                self.status = fill(t("Saved to {}"), &[&self.doc.path.display()]);
                true
            }
            Err(e) => {
                self.status = format!("{e:#}");
                false
            }
        }
    }

    fn stop(&mut self) {
        #[cfg(windows)]
        if let Some(player) = self.playing.take() {
            player.stop();
        }
    }

    fn start(&mut self, output: Option<PathBuf>, preview: bool) -> Result<()> {
        self.stop();
        let directory = self.doc.path.parent().unwrap_or_else(|| std::path::Path::new(".")).to_path_buf();
        let mut job: ReviewScore = serde_json::from_str(&self.doc.text())?;
        if let Some(path) = &output {
            ensure!(!path.try_exists()?, "{}", t("Choose a new WAV file."));
            job.output = path.clone();
        }
        let render = output.is_some();
        self.status.clear();
        self.job = Some(std::thread::Builder::new().spawn(move || {
            if preview {
                let (summary, bytes) = job.preview_wav(&directory)?;
                return Ok(Render { summary, preview: Some(bytes) });
            }
            let summary = if render { job.export_new(&directory)? } else { job.run(&directory, ScoreMode::Check)? };
            Ok(Render { summary, preview: None })
        })?);
        self.output = output;
        Ok(())
    }

    fn poll(&mut self, ctx: &egui::Context) {
        #[cfg(windows)]
        if let Some(player) = &self.playing {
            if player.finished() {
                if !self.playing.take().unwrap().success() {
                    self.status = t("Cannot play the mix. Check the audio output.").to_owned();
                }
            } else {
                ctx.request_repaint_after(Duration::from_millis(100));
            }
        }
        let Some(handle) = &self.job else { return };
        if !handle.is_finished() {
            ctx.request_repaint_after(Duration::from_millis(100));
            return;
        }
        let db = |v: f64| if v == 0. { "−∞".into() } else { format!("{:.2}", 20. * v.log10()) };
        self.status = match self.job.take().unwrap().join() {
            Ok(Ok(Render { summary: s, preview })) => {
                #[cfg(windows)]
                if let Some(wav) = preview {
                    match playback::Playback::start(wav) {
                        Ok(player) => {
                            self.playing = Some(player);
                            ctx.request_repaint_after(Duration::from_millis(100));
                        }
                        Err(e) => {
                            self.status = e.to_string();
                            return;
                        }
                    }
                }
                #[cfg(not(windows))]
                let _ = preview;
                let levels = fill(t("Peak {} dBFS · RMS {} dBFS"), &[&db(s.peak), &db(s.rms)]);
                match self.output.take() {
                    Some(path) => format!("{levels}    ·    {}", fill(t("Saved to {}"), &[&path.display()])),
                    None => levels,
                }
            }
            Ok(Err(e)) => format!("{e:#}"),
            Err(_) => t("Audio render stopped.").to_owned(),
        };
    }

    /// True once the editor can be dismissed. A request to close the application
    /// goes through the same save question as closing just the editor.
    pub fn show(&mut self, ctx: &egui::Context) -> bool {
        self.poll(ctx);
        let mut close = ctx.input(|i| i.viewport().close_requested());
        let mut dismiss = false;
        let size = ctx.content_rect().size();
        let frame = egui::Frame::popup(&ctx.global_style()).inner_margin(14.);
        let response = egui::Modal::new(egui::Id::new("score_mixer")).frame(frame).show(ctx, |ui| {
            ui.set_width((size.x - 56.).clamp(380., 700.));
            if self.confirm {
                let name = self.doc.path.file_name().unwrap_or_default().to_string_lossy();
                ui.heading(fill(t("Save changes to \"{}\"?"), &[&name]));
                ui.horizontal(|ui| {
                    if guide_ui::button(ui, "Save").clicked() {
                        dismiss = self.save();
                        self.confirm = false;
                    }
                    if guide_ui::button(ui, "Don't save").clicked() {
                        dismiss = true;
                    }
                    if guide_ui::button(ui, "Cancel").clicked() {
                        self.confirm = false;
                    }
                });
                return;
            }
            let busy = self.job.is_some();
            ui.add_enabled_ui(!busy, |ui| {
                ui.horizontal(|ui| {
                    ui.heading(t("Review score mixer"));
                    if self.doc.dirty() {
                        ui.weak(t("Unsaved changes"));
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        close |= guide_ui::button(ui, "Close").clicked();
                    });
                });
                let name = self.doc.path.file_name().unwrap_or_default().to_string_lossy();
                let [n, d] = self.doc.fps;
                let rate = if d == 1 { n.to_string() } else { format!("{n}/{d}") };
                let desc = format!("{name}    ·    {} {}    ·    {rate} fps    ·    {}", self.doc.frames, t("Frames"), self.doc.output.display());
                ui.add(egui::Label::new(desc).truncate()).on_hover_text(self.doc.path.display().to_string());
                ui.separator();
                let height = (size.y - 282.).clamp(75., 455.);
                if let Some((i, mut key)) = self.instrument {
                    let back = guide_ui::button(ui, "Mixer tracks").clicked();
                    let instrument = self.doc.channels[i].instrument.as_ref().unwrap();
                    let edit = egui::ScrollArea::vertical().max_height(height).show(ui, |ui| instrument.controls(ui, &mut key)).inner;
                    if let Some((param, value, dragging)) = edit {
                        self.doc.set_instrument(i, param, value, dragging);
                        self.stop();
                        self.status.clear();
                    }
                    self.instrument = (!back).then_some((i, key));
                } else {
                    self.controls(ui, height);
                }
                if !ui.input(|s| s.pointer.any_down()) {
                    self.doc.end_drag();
                }
                ui.separator();
                self.actions(ui);
            });
            if busy {
                ui.spinner();
            } else if let Some((i, _)) = self.instrument.filter(|_| self.status.is_empty()) {
                let tip = self.doc.channels[i].instrument.as_ref().unwrap().hint();
                ui.add(egui::Label::new(egui::RichText::new(tip).weak()).truncate());
            } else if self.status.is_empty() {
                ui.add(
                    egui::Label::new(egui::RichText::new(t("Double-click a fader for 0 dB. Type a level from −180 to +24 dB.")).weak()).truncate(),
                );
            } else {
                ui.add(egui::Label::new(&self.status).truncate()).on_hover_text(&self.status);
            }
        });
        if self.job.is_none() && (close || response.should_close()) {
            if self.confirm {
                self.confirm = false;
            } else if self.doc.dirty() {
                self.confirm = true;
            } else {
                dismiss = true;
            }
        }
        ctx.data_mut(|d| d.insert_temp(egui::Id::new(OPEN), !dismiss));
        dismiss
    }

    fn controls(&mut self, ui: &mut egui::Ui, height: f32) {
        let width = ui.available_width() - crate::gutter::width(ui);
        self.row(ui, 0, width);
        ui.separator();
        let count = self.doc.channels.len() - 1;
        egui::ScrollArea::vertical().max_height(height).show_rows(ui, 28., count, |ui, range| {
            for i in range {
                self.row(ui, i + 1, width);
            }
        });
    }

    fn row(&mut self, ui: &mut egui::Ui, i: usize, width: f32) {
        let c = &self.doc.channels[i];
        let mut next = c.level;
        let mut changed = false;
        let mut dragging = false;
        ui.push_id(i, |ui| {
            ui.horizontal(|ui| {
                ui.set_height(28.);
                let name_width = (width * 0.32).max(100.);
                let time_width = if width >= 540. { 92. } else { 0. };
                let index = if i == 0 { String::new() } else { i.to_string() };
                ui.add_sized([30., 22.], egui::Label::new(egui::RichText::new(index).monospace().weak()));
                let label = if i == 0 {
                    egui::RichText::new(t("Master")).strong()
                } else {
                    let name = c.label.rsplit(['/', '\\']).next().unwrap_or(&c.label);
                    let label = egui::RichText::new(name);
                    if c.level.muted {
                        label.weak()
                    } else {
                        label
                    }
                };
                let name = if let Some(instrument) = &c.instrument {
                    let text = format!("{} Hz · {}", instrument.pitch(), instrument.label());
                    let response = ui.add_sized([name_width - 30., 22.], egui::Button::new(text).truncate());
                    guide_ui::mark_response(ui, &format!("{} {i}", instrument.label()), &response);
                    if response.clicked() {
                        self.instrument = Some((i, 0));
                    }
                    response
                } else {
                    left_cell(ui, name_width - 30., label)
                };
                if i > 0 {
                    name.on_hover_text(format!("{}\n{}", c.label, fill(t("Frame {} · Offset {} samples"), &[&c.frame, &c.offset])));
                }
                if time_width > 0. {
                    let at = if i == 0 { String::new() } else { format!("f{} +{}", c.frame, c.offset) };
                    left_cell(ui, time_width, egui::RichText::new(at).monospace().weak());
                }
                ui.spacing_mut().slider_width = (width - name_width - time_width - 193.).max(60.);
                // The slider covers the usual working range. The number accepts the
                // entire native gain range, including values outside the slider.
                let mut db = next.gain;
                let slider =
                    egui::Slider::new(&mut db, -60.0..=12.0).clamping(egui::SliderClamping::Never).step_by(0.1).show_value(false).trailing_fill(true);
                let fader = ui.add(slider);
                guide_ui::mark_response(ui, &format!("{i} dB"), &fader);
                if fader.changed() {
                    next.gain = db;
                }
                if fader.double_clicked() {
                    next.gain = 0.;
                    changed = true;
                }
                let mut exact = next.gain;
                // a level typed is one change, made when the field is left: not one a digit
                let number = ui.add_sized(
                    [81., 24.],
                    egui::DragValue::new(&mut exact)
                        .range(-180.0..=24.0)
                        .speed(0.1)
                        .suffix(" dB")
                        .min_decimals(1)
                        .max_decimals(4)
                        .update_while_editing(false),
                );
                if number.changed() {
                    next.gain = exact;
                }
                changed |= fader.changed() || number.changed();
                dragging |= fader.is_pointer_button_down_on() || number.is_pointer_button_down_on();
                if i != 0 {
                    let mute = crate::theme::checkbox(ui, &mut next.muted, t("Mute"));
                    guide_ui::mark_response(ui, &format!("{} {i}", t("Mute")), &mute);
                    changed |= mute.changed();
                }
            });
        });
        if changed {
            self.doc.set(i, next, dragging);
            self.stop();
            self.status.clear();
        }
    }

    fn actions(&mut self, ui: &mut egui::Ui) {
        let keys = if !ui.is_enabled() || crate::graph_ui::typing_in_field(ui.ctx()) || ui.input(|s| s.pointer.any_down()) {
            (false, false, false)
        } else {
            ui.input_mut(|input| {
                let redo = input.consume_key(egui::Modifiers::COMMAND.plus(egui::Modifiers::SHIFT), egui::Key::Z)
                    || input.consume_key(egui::Modifiers::COMMAND, egui::Key::Y);
                let undo = !redo && input.consume_key(egui::Modifiers::COMMAND, egui::Key::Z);
                let save = input.consume_key(egui::Modifiers::COMMAND, egui::Key::S);
                (undo, redo, save)
            })
        };
        ui.horizontal_wrapped(|ui| {
            if guide_ui::button_enabled(ui, self.doc.can_undo(), "Undo").clicked() || keys.0 {
                self.stop();
                self.doc.undo();
                self.status.clear();
            }
            if guide_ui::button_enabled(ui, self.doc.can_redo(), "Redo").clicked() || keys.1 {
                self.stop();
                self.doc.redo();
                self.status.clear();
            }
            if guide_ui::button_enabled(ui, self.doc.dirty(), "Save").clicked() || keys.2 && self.doc.dirty() {
                self.save();
            }
            #[cfg(windows)]
            if self.playing.is_some() {
                if guide_ui::button(ui, "Stop").clicked() {
                    self.stop();
                }
            } else if guide_ui::button(ui, "Play").clicked() {
                if let Err(e) = self.start(None, true) {
                    self.status = format!("{e:#}");
                }
            }
            if guide_ui::button(ui, "Check levels").clicked() {
                if let Err(e) = self.start(None, false) {
                    self.status = format!("{e:#}");
                }
            }
            if guide_ui::button(ui, "Render WAV…").clicked() {
                let mut dialog = rfd::FileDialog::new().add_filter("WAV", &["wav", "WAV"]);
                if let Some(dir) = self.doc.path.parent() {
                    dialog = dialog.set_directory(dir);
                }
                if let Some(output) = dialog.save_file() {
                    if let Err(e) = self.start(Some(output), false) {
                        self.status = format!("{e:#}");
                    }
                }
            }
        });
    }
}
