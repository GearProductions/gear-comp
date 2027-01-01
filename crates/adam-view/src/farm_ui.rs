//! Render > Send to farm…: the saved scene sent as a job to a render queue, a folder on shared
//! storage that render machines watch (`gear-comp --worker`, adam_engine::farm_queue,
//! docs/render-queue.md); and the queue's jobs with their state and progress, read again every
//! few seconds while the dialog is open, each with Cancel. Kept small, in the manner of the
//! Renders panel (render_queue.rs).

use crate::i18n::{fill, t, t_dyn};
use adam_engine::farm_queue as fq;
use adam_engine::{Engine, NodeKind};
use eframe::egui;
use std::path::PathBuf;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

/// How often the queue is read again while the dialog is open.
const REFRESH: Duration = Duration::from_secs(3);
/// Finished jobs shown, the latest first.
const FINISHED_SHOWN: usize = 20;
/// Cards offered for a job's device besides auto (a worker's own numbers, `--list-gpus`).
const DEVICES: u32 = 8;

/// What a read of the queue gives: its jobs and its workers.
type Read = (Vec<fq::Entry>, Vec<fq::WorkerFile>);

#[derive(Default)]
pub struct FarmDialog {
    pub open: bool,
    queue: String,
    /// The scene's Writes and whether each is sent.
    writes: Vec<(String, bool)>,
    frames: String,
    /// None: auto (the first card with enough free memory).
    device: Option<u32>,
    min_free_mb: u64,
    /// The last send's result (text, error).
    message: Option<(String, bool)>,
    jobs: Vec<fq::Entry>,
    workers: Vec<fq::WorkerFile>,
    read_at: Option<Instant>,
    /// A read under way: the share may be slow, the interface never waits for it.
    reading: Option<Receiver<Read>>,
}

/// A device as the dialog names it.
fn device_label(d: Option<u32>) -> String {
    match d {
        None => t("auto: the first card with enough free memory").to_string(),
        Some(i) => fill(t("card {}"), &[&i]),
    }
}

impl FarmDialog {
    /// Opens the dialog for the scene: its selected Writes ticked (every enabled one when none
    /// is selected), its range as frames, the queue folder last used.
    pub fn open_for(&mut self, engine: &mut Engine, selected: &[usize], last_queue: &str) {
        let writes: Vec<(usize, String, bool)> = engine
            .graph
            .ids()
            .filter_map(|i| engine.graph.get(i).filter(|n| matches!(n.kind, NodeKind::Write { .. })).map(|n| (i, n.name.clone(), !n.disabled)))
            .collect();
        let any_selected = writes.iter().any(|(i, _, _)| selected.contains(i));
        self.writes = writes.into_iter().map(|(i, name, enabled)| (name, if any_selected { selected.contains(&i) } else { enabled })).collect();
        self.frames = engine.graph.in_out.or_else(|| engine.frame_range()).map(|(a, b)| format!("{a}-{b}")).unwrap_or_default();
        if self.queue.is_empty() {
            self.queue = last_queue.to_string();
        }
        if self.min_free_mb == 0 {
            self.min_free_mb = adam_render::DEFAULT_POOL_MB;
        }
        self.message = None;
        self.read_at = None;
        self.open = true;
    }

    /// The queue read again in a thread when it is time, and a finished read taken in.
    fn follow(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.reading {
            match rx.try_recv() {
                Ok((jobs, workers)) => {
                    self.jobs = jobs;
                    self.workers = workers;
                    self.reading = None;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => self.reading = None,
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        let due = self.read_at.is_none_or(|t| t.elapsed() >= REFRESH);
        if due && self.reading.is_none() {
            self.read_at = Some(Instant::now());
            let queue = PathBuf::from(self.queue.trim());
            if self.queue.trim().is_empty() || !queue.is_dir() {
                self.jobs.clear();
                self.workers.clear();
            } else {
                let (tx, rx) = std::sync::mpsc::channel();
                let ctx = ctx.clone();
                std::thread::spawn(move || {
                    let _ = tx.send((fq::list(&queue), fq::workers(&queue)));
                    ctx.request_repaint();
                });
                self.reading = Some(rx);
            }
        }
        ctx.request_repaint_after(Duration::from_millis(500));
    }

    /// Sends the scene: `scene` its file (None: never saved), `modified` its unsaved changes.
    fn send(&mut self, engine: &Engine, scene: Option<&str>, modified: bool) -> Option<String> {
        let fail = |s: &mut Self, text: String| {
            s.message = Some((text, true));
            None
        };
        let Some(scene) = scene.filter(|_| !modified) else {
            return fail(self, t("Send to farm: save the scene first (a render machine renders the scene's file)").into());
        };
        let queue = self.queue.trim().to_string();
        if queue.is_empty() {
            return fail(self, t("Send to farm: choose the queue folder").into());
        }
        let outputs: Vec<&String> = self.writes.iter().filter(|(_, on)| *on).map(|(n, _)| n).collect();
        if outputs.is_empty() {
            return fail(self, t("Send to farm: tick at least one Write").into());
        }
        let a = serde_json::json!({
            "queue": queue,
            "outputs": outputs,
            "frames": self.frames.trim(),
            "device": self.device.map_or(serde_json::json!("auto"), |d| serde_json::json!(d)),
            "min_free_mb": self.min_free_mb,
        });
        match fq::submit_scene(scene, &engine.graph, &a, "user") {
            Ok(r) => {
                let id = r["id"].as_str().unwrap_or("").to_string();
                adam_core::session_log::line("render", &format!("sent to the farm: {id} in {queue}"));
                let mut text = fill(t("Sent to the farm: job {}"), &[&id]);
                if let Some(w) = r["warning"].as_str() {
                    text = format!("{text} — {}", t_dyn(w));
                }
                self.message = Some((text, false));
                self.read_at = None;
                Some(queue)
            }
            Err(e) => fail(self, fill(t("Send to farm: {}"), &[&t_dyn(&e)])),
        }
    }

    /// Shows the dialog while it is open. Returns the queue folder to remember when a job was
    /// sent to it.
    pub fn ui(&mut self, ctx: &egui::Context, engine: &Engine, scene: Option<&str>, modified: bool) -> Option<String> {
        if !self.open {
            return None;
        }
        self.follow(ctx);
        let mut open = true;
        let (mut send, mut browse, mut cancel) = (false, false, None);
        crate::guide_ui::floating(ctx, egui::Window::new(t("Send to farm")).id(egui::Id::new("farm_send")), [540.0, 560.0])
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(540.0)
            .show(ctx, |ui| {
                egui::Grid::new("farm_form").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                    ui.label(t("Queue folder"));
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(&mut self.queue).desired_width(330.0).hint_text("//server/share/queue")).on_hover_text(t(
                            "A folder on shared storage that the render machines watch (gear-comp --worker <folder>). Use a network path: a drive letter may not exist on the render machine.",
                        ));
                        if crate::guide_ui::small_button(ui, "Browse…").clicked() {
                            browse = true;
                        }
                    });
                    ui.end_row();
                    ui.label(t("Writes"));
                    ui.vertical(|ui| {
                        if self.writes.is_empty() {
                            ui.weak(t("No Write node in the scene"));
                        }
                        for (name, on) in &mut self.writes {
                            ui.checkbox(on, name.as_str());
                        }
                    });
                    ui.end_row();
                    ui.label(t("Frames"));
                    ui.add(egui::TextEdit::singleline(&mut self.frames).desired_width(180.0).hint_text("1001-1100"))
                        .on_hover_text(t("1001-1100, 1001-1100x2 (every 2nd), 1001,1005,1010-1020; empty: each Write's own range"));
                    ui.end_row();
                    ui.label(t("Device"));
                    egui::ComboBox::from_id_salt("farm_device").selected_text(device_label(self.device)).show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.device, None, device_label(None));
                        for i in 0..DEVICES {
                            ui.selectable_value(&mut self.device, Some(i), device_label(Some(i)));
                        }
                    });
                    ui.end_row();
                    ui.label(t("Minimum free memory"));
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut self.min_free_mb).range(0..=1_000_000).speed(100.0));
                        ui.label(t("MB"));
                    })
                    .response
                    .on_hover_text(t("The job waits in the queue until a card has this much memory free"));
                    ui.end_row();
                });
                ui.horizontal(|ui| {
                    if crate::guide_ui::button(ui, "Send").clicked() {
                        send = true;
                    }
                    if let Some((text, error)) = &self.message {
                        let color = if *error { crate::theme::error() } else { egui::Color32::from_rgb(110, 200, 120) };
                        ui.add(egui::Label::new(egui::RichText::new(text).color(color)).wrap());
                    }
                });
                ui.separator();
                cancel = self.jobs_ui(ui);
            });
        if browse {
            if let Some(d) = rfd::FileDialog::new().set_title(t("Queue folder")).pick_folder() {
                self.queue = d.to_string_lossy().replace('\\', "/");
                self.read_at = None;
            }
        }
        if let Some(id) = cancel {
            if let Err(e) = fq::cancel(std::path::Path::new(self.queue.trim()), &id) {
                self.message = Some((fill(t("Send to farm: {}"), &[&e]), true));
            }
            self.read_at = None;
        }
        let sent = if send { self.send(engine, scene, modified) } else { None };
        self.open = open;
        sent
    }

    /// The queue's jobs and workers; the job whose Cancel was clicked.
    fn jobs_ui(&self, ui: &mut egui::Ui) -> Option<String> {
        let mut cancel = None;
        ui.strong(t("Jobs"));
        let (mut live, finished): (Vec<&fq::Entry>, Vec<&fq::Entry>) = self.jobs.iter().partition(|e| matches!(e.folder, fq::TODO | fq::RUNNING));
        live.sort_by_key(|e| e.folder != fq::RUNNING);
        let shown: Vec<&fq::Entry> = live.into_iter().chain(finished.into_iter().rev().take(FINISHED_SHOWN)).collect();
        egui::ScrollArea::vertical().max_height(260.0).auto_shrink([false, true]).show(ui, |ui| {
            if shown.is_empty() {
                ui.weak(t("No job in this queue yet."));
            }
            for e in shown {
                let state = e.state();
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.strong(&e.id);
                        if let Some(m) = e.machine.as_ref().or(e.status.as_ref().map(|s| &s.machine).filter(|m| !m.is_empty())) {
                            ui.weak(fill(t("on {}"), &[m]));
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let (text, color) = match state.as_str() {
                                fq::QUEUED => (t("waiting"), egui::Color32::GRAY),
                                fq::STATE_RUNNING => (t("rendering…"), egui::Color32::from_rgb(110, 200, 120)),
                                fq::STATE_DONE => (t("done"), egui::Color32::from_rgb(110, 200, 120)),
                                fq::CANCELLED => (t("cancelled"), egui::Color32::GRAY),
                                _ => (t("failed"), egui::Color32::from_rgb(230, 120, 60)),
                            };
                            ui.colored_label(color, text);
                            if matches!(state.as_str(), fq::QUEUED | fq::STATE_RUNNING) && crate::guide_ui::small_button(ui, "Cancel").clicked() {
                                cancel = Some(e.id.clone());
                            }
                        });
                    });
                    if let Some(s) = &e.status {
                        if s.frames_total > 0 {
                            let frac = s.frames_done as f32 / s.frames_total as f32;
                            ui.add(
                                egui::ProgressBar::new(frac).show_percentage().text(fill(t("{} / {} frames"), &[&s.frames_done, &s.frames_total])),
                            );
                        }
                        if let Some(err) = s.error.as_ref().filter(|e| !e.is_empty()) {
                            ui.add(egui::Label::new(egui::RichText::new(t_dyn(err)).color(crate::theme::error())).wrap());
                        }
                    }
                });
            }
        });
        ui.add_space(4.0);
        ui.strong(t("Workers"));
        if self.workers.is_empty() {
            ui.weak(t("No render machine has joined this queue yet: start gear-comp --worker <folder> on one."));
        }
        let now = fq::now_secs();
        for w in &self.workers {
            let ago = fq::parse_utc(&w.updated).map(|u| (now - u).max(0)).unwrap_or(-1);
            let cards: Vec<String> = w
                .devices
                .iter()
                .map(|d| match d.free_mb {
                    Some(f) => fill(t("card {}: {} MB free"), &[&d.index, &f]),
                    None => fill(t("card {}"), &[&d.index]),
                })
                .collect();
            let line = fill(t("{} · seen {} s ago · {}"), &[&w.machine, &ago, &cards.join(", ")]);
            // a worker that has not written for two heartbeats is probably stopped
            if ago < 0 || ago as u64 > 2 * fq::HEARTBEAT_SECS {
                ui.weak(line);
            } else {
                ui.label(line);
            }
        }
        cancel
    }
}
