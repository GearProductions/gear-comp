//! Scenes of other software opened in Gear Comp: a converter script per file extension
//! (`<ext>2adam.py`, in `data/importers` of the install folder, or the `GEAR_COMP_IMPORTERS`
//! folder), run by Gear Comp's Python in the background. It writes the .gcomp scene and a summary
//! beside it, named after the converter (`<scene>.<ext>2adam.json`: counts and the nodes
//! approximated or replaced), shown in a panel.
use crate::gutter::Gutter;
use crate::i18n::{fill, t};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

/// Converter script for this file, if any.
pub fn importer_for(path: &Path) -> Option<PathBuf> {
    let ext = path.extension()?.to_string_lossy().to_lowercase();
    if adam_core::scene::is_scene(path) || ext == "ron" {
        return None;
    }
    let name = format!("{ext}2adam.py");
    let dirs = std::env::var_os("GEAR_COMP_IMPORTERS").map(PathBuf::from).into_iter().chain(adam_engine::install::find("data/importers"));
    dirs.map(|d| d.join(&name)).find(|p| p.is_file())
}

/// Extensions that have a converter (for the Open dialog filter).
pub fn extensions() -> Vec<String> {
    let dirs = std::env::var_os("GEAR_COMP_IMPORTERS").map(PathBuf::from).into_iter().chain(adam_engine::install::find("data/importers"));
    let mut v: Vec<String> = dirs
        .filter_map(|d| std::fs::read_dir(d).ok())
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().to_string_lossy().strip_suffix("2adam.py").map(str::to_string))
        .collect();
    v.sort();
    v.dedup();
    v
}

/// The scene a converted file is offered to be saved as: next to it, same name.
pub fn save_path(src: &Path) -> PathBuf {
    src.with_extension(adam_core::scene::EXT)
}

/// That scene exists and is not older than the file: converted before (maybe retouched).
pub fn converted_before(src: &Path) -> Option<PathBuf> {
    let t_src = std::fs::metadata(src).and_then(|m| m.modified()).ok()?;
    adam_core::scene::siblings(src).find(|p| p.metadata().and_then(|m| m.modified()).is_ok_and(|t| t >= t_src))
}

/// One node of the summary.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct Item {
    pub status: String,
    pub node: String,
    #[serde(default)]
    pub class: String,
}

/// Summary written by the converter.
#[derive(Clone, Debug, Default, serde::Deserialize)]
pub struct Summary {
    #[serde(default)]
    pub read: usize,
    #[serde(default)]
    pub counts: std::collections::BTreeMap<String, usize>,
    #[serde(default)]
    pub items: Vec<Item>,
    /// Full report (text) next to the summary.
    #[serde(default)]
    pub report: String,
}

/// A conversion done: the scene written in Gear Comp's local folder, and its summary.
pub struct Converted {
    pub src: PathBuf,
    pub scene: PathBuf,
    pub summary: Summary,
}

/// Conversion running in the background.
pub struct Job {
    pub src: PathBuf,
    rx: mpsc::Receiver<Result<Converted, String>>,
}

impl Job {
    pub fn start(src: PathBuf) -> Result<Job, String> {
        let ext = src.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let script = importer_for(&src).ok_or_else(|| fill(t("Gear Comp cannot open .{} scenes (no converter installed)."), &[&ext]))?;
        let py = adam_engine::install::python().ok_or_else(|| t(adam_engine::install::PYTHON_MISSING).to_string())?;
        let dir = adam_core::platform::data_dir().join("import");
        let stem = src.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "scene".into());
        let scene = dir.join(format!("{stem}.{}", adam_core::scene::EXT));
        let (tx, rx) = mpsc::channel();
        let s = src.clone();
        std::thread::spawn(move || {
            let run = || -> Result<Converted, String> {
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let out = adam_engine::install::python_command(&py)
                    .env("PYTHONIOENCODING", "utf-8")
                    .arg("-I")
                    .arg(&script)
                    .arg(&s)
                    .arg("-o")
                    .arg(&scene)
                    .arg("--json")
                    .output()
                    .map_err(|e| e.to_string())?;
                if !out.status.success() || !scene.is_file() {
                    // the converter's own words (a traceback, usually) go to the session log
                    let err = String::from_utf8_lossy(&out.stderr);
                    adam_core::session_log::line("import", &format!("{}: conversion failed\n{}", s.display(), err.trim()));
                    let name = s.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    return Err(fill(t("{} could not be converted. The session log has the details."), &[&name]));
                }
                // the summary is named after the converter (nk2adam.py: `<scene>.nk2adam.json`);
                // a converter keeping the first one's name is read too
                let tag = script.file_stem().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                let mut json = scene.with_extension(format!("{tag}.json"));
                if !json.is_file() {
                    json = scene.with_extension("nk2adam.json");
                }
                let summary = std::fs::read_to_string(&json).ok().and_then(|j| serde_json::from_str(&j).ok()).unwrap_or_default();
                Ok(Converted { src: s, scene, summary })
            };
            let _ = tx.send(run());
        });
        Ok(Job { src, rx })
    }

    /// The result once the conversion has ended.
    pub fn poll(&self) -> Option<Result<Converted, String>> {
        match self.rx.try_recv() {
            Ok(r) => Some(r),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some(Err(t("The conversion stopped before it finished.").to_string())),
        }
    }
}

/// Small "Converting…" card at the top of the viewer.
pub fn badge(ctx: &egui::Context, vr: egui::Rect, src: &Path) {
    let p = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("adam-import")));
    let card = egui::Rect::from_center_size(egui::pos2(vr.center().x, vr.top() + 40.0), egui::vec2(320.0, 34.0));
    p.rect_filled(card.expand(1.0), 6.0, egui::Color32::from_black_alpha(120));
    p.rect_filled(card, 6.0, egui::Color32::from_gray(38));
    let name = src.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    p.text(card.center(), egui::Align2::CENTER_CENTER, fill(t("Converting {}…"), &[&name]), egui::FontId::proportional(14.0), egui::Color32::from_gray(230));
}

/// Label of a status of the summary.
fn status_label(s: &str) -> &'static str {
    match s {
        "approximated" => "Approximated",
        "replaced" => "Not converted (replaced by a red Dot)",
        "flattened" => "Groups flattened",
        "converted" => "Converted, with a remark",
        _ => "Other",
    }
}

/// Report panel of the last conversion: counts, then the nodes to check (approximated,
/// not converted); a click selects the node in the graph. Returns the node to select.
pub fn report_window(ctx: &egui::Context, open: &mut Option<Converted>) -> Option<String> {
    let mut pick = None;
    let mut keep = true;
    let Some(c) = open.as_ref() else { return None };
    let name = c.src.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    crate::guide_ui::floating(ctx, egui::Window::new(t("Conversion report")), [420.0, 420.0])
        .id(egui::Id::new("import-report"))
        .open(&mut keep)
        .default_width(420.0)
        .default_height(420.0)
        .show(ctx, |ui| {
            ui.strong(&name);
            let s = &c.summary;
            let n = |k: &str| s.counts.get(k).copied().unwrap_or(0);
            ui.label(fill(t("{} nodes read: {} converted, {} approximated, {} not converted"), &[&s.read, &n("converted"), &n("approximated"), &n("replaced")]));
            ui.horizontal(|ui| {
                if !s.report.is_empty() && ui.button(t("Full report")).clicked() {
                    adam_core::platform::open_path(Path::new(&s.report));
                }
            });
            ui.separator();
            egui::ScrollArea::vertical().show_gutter(ui, |ui| {
                for order in ["replaced", "approximated", "flattened", "converted"] {
                    let items: Vec<&Item> = s.items.iter().filter(|i| i.status == order).collect();
                    if items.is_empty() {
                        continue;
                    }
                    egui::CollapsingHeader::new(fill(t("{} ({})"), &[&t(status_label(order)), &items.len()]))
                        .id_salt(order)
                        .default_open(order != "converted")
                        .show(ui, |ui| {
                            for it in items {
                                if ui.link(format!("{}  ·  {}", it.node, it.class)).on_hover_text(t("Select it in the graph")).clicked() {
                                    pick = Some(it.node.clone());
                                }
                            }
                        });
                }
            });
        });
    if !keep {
        *open = None;
    }
    pick
}

impl crate::App {
    /// A file to convert: if it was converted before (scene next to it, not older), asks
    /// whether to open that scene or convert again; otherwise converts (`asked`: the save
    /// question was already answered).
    pub(crate) fn import_start(&mut self, src: PathBuf, asked: bool) {
        match converted_before(&src) {
            Some(adam) => self.import_choice = Some((src, adam, asked)),
            None if asked => self.import_convert(src),
            None => self.import_choice = Some((src, PathBuf::new(), false)),
        }
    }

    /// Conversion started in the background (after the save question).
    pub(crate) fn import_convert(&mut self, src: PathBuf) {
        match Job::start(src) {
            Ok(j) => self.importing = Some(j),
            Err(e) => self.message = e,
        }
    }

    /// Each frame: request, choice, conversion in progress, result, report panel.
    pub(crate) fn import_frame(&mut self, ctx: &egui::Context) {
        // GEAR_COMP_TEST_IMPORT=<file>: converted as if dropped once Gear Comp has started, the result
        // in the GEAR_COMP_DIAG log, then Gear Comp quits (tests)
        if let Some(f) = std::env::var_os("GEAR_COMP_TEST_IMPORT") {
            use std::sync::atomic::{AtomicU8, Ordering};
            static STEP: AtomicU8 = AtomicU8::new(0);
            let idle = self.boot.is_none() && self.opening.is_none() && self.importing.is_none();
            match STEP.load(Ordering::SeqCst) {
                0 if idle => {
                    self.import_req = Some(PathBuf::from(f));
                    STEP.store(1, Ordering::SeqCst);
                }
                1 if idle && self.import_choice.is_none() && self.dialogs.confirm.is_none() => {
                    crate::diag_line(&format!(
                        "import test: scene “{}”, {} nodes, modified {}, save as {:?}, report {} items, message “{}”",
                        self.scene_name(),
                        self.engine.graph.ids().count(),
                        self.modified(),
                        self.import_save_as,
                        self.import_report.as_ref().map(|c| c.summary.items.len()).unwrap_or(0),
                        self.message
                    ));
                    std::process::exit(0);
                }
                _ => ctx.request_repaint(),
            }
        }
        if let Some(p) = self.import_req.take() {
            self.import_start(p, false);
        }
        if let Some((src, adam, asked)) = self.import_choice.clone() {
            // nothing converted before: straight to the save question, then the conversion
            if adam.as_os_str().is_empty() {
                self.import_choice = None;
                self.ask(crate::menus::Pending::Import(src), ctx);
            } else {
                let mut choice = None;
                egui::Modal::new(egui::Id::new("import-choice")).show(ctx, |ui| {
                    ui.set_width(420.0);
                    ui.heading(t("Already converted"));
                    ui.add_space(6.0);
                    let name = adam.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    ui.label(fill(t("{} is next to the original file and is newer: it may have been retouched in Gear Comp."), &[&name]));
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui.button(t("Open the converted scene")).clicked() {
                            choice = Some(0);
                        }
                        if ui.button(t("Convert again")).clicked() {
                            choice = Some(1);
                        }
                        if ui.button(t("Cancel")).clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                            choice = Some(2);
                        }
                    });
                });
                match choice {
                    Some(0) if asked => {
                        self.import_choice = None;
                        self.open_scene(adam);
                    }
                    Some(0) => {
                        self.import_choice = None;
                        self.ask(crate::menus::Pending::OpenPath(adam), ctx);
                    }
                    Some(1) if asked => {
                        self.import_choice = None;
                        self.import_convert(src);
                    }
                    Some(1) => {
                        self.import_choice = None;
                        self.ask(crate::menus::Pending::Import(src), ctx);
                    }
                    Some(_) => self.import_choice = None,
                    None => {}
                }
            }
        }
        if let Some(job) = &self.importing {
            match job.poll() {
                None => {
                    if let Some(vr) = self.viewer_rect {
                        badge(ctx, vr, &job.src);
                    }
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                }
                Some(Ok(c)) => {
                    self.importing = None;
                    self.import_open = Some((c.scene.clone(), save_path(&c.src)));
                    self.open_scene(c.scene.clone());
                    self.import_report = Some(c);
                }
                Some(Err(e)) => {
                    self.importing = None;
                    self.message = e;
                }
            }
        }
        if let Some(name) = report_window(ctx, &mut self.import_report) {
            match self.engine.graph.ids().find(|&i| self.engine.graph.get(i).is_some_and(|n| n.name == name)) {
                Some(id) => self.graph_ui.focus_node(id),
                None => self.message = fill(t("{} is no longer in the graph"), &[&name]),
            }
        }
    }
}
