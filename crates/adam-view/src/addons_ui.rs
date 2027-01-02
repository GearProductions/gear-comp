//! The Add-ons window (Add-ons > Manage add-ons…): what is installed, where each add-on came from, what it
//! gives Gear Comp and whether it is in use; installing a package file, switching an add-on off,
//! removing one; the format libraries found outside add-ons and every library that was skipped,
//! with its reason; and, when `GEAR_ADDON_INDEX` names an index, what is published there.
//!
//! What an add-on is and how one is checked and installed is the shared crate's (`gear-addon`),
//! reached through `adam_engine::addons`. This file is only the window: it reads the report,
//! shows it and asks. Checking a package, installing and every network call run on a thread;
//! the window reads their results from a channel and never waits.
//!
//! Add-ons are read when Gear Comp starts: what is installed, removed or switched here takes
//! effect at the next start, and the window says so.

use crate::gutter::Gutter;
use crate::i18n::{fill, t};
use adam_engine::addons::{self, gear_addon, Report, Row, State};
use eframe::egui;
use gear_addon::index::{Entry, Package, Release};
use gear_addon::{Kind, Origin, Problem, Verified};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

/// The window's first size.
const SIZE: [f32; 2] = [760.0, 640.0];
/// The width of the facts' first column ("Gives Gear Comp", "From"…).
const FACT: f32 = 150.0;

/// A release of the index that fits this Gear Comp and this system.
struct Offer {
    entry: Entry,
    release: Release,
    package: Package,
}

#[derive(Default)]
enum Offers {
    #[default]
    NotAsked,
    Loading,
    Listed(Vec<Offer>),
    Failed(String),
}

/// What a thread is doing.
enum Work {
    Checking(String),
    Installing(String),
    Downloading { name: String, done: u64, total: u64, cancel: Arc<AtomicBool> },
}

/// A question waiting for its answer.
enum Ask {
    Install { file: PathBuf, package: Box<Verified> },
    Remove { id: String, name: String },
}

enum Event {
    Checked(PathBuf, Result<Box<Verified>, String>),
    /// Name and version of what was installed.
    Installed(Result<(String, String), String>),
    Index(Result<Vec<Offer>, String>),
    Progress(u64, u64),
}

enum Act {
    Refresh,
    PickFile,
    OpenFolder,
    Switch(String, bool),
    AskRemove(String, String),
    Remove(String),
    Install(PathBuf),
    LoadIndex,
    InstallOffer(usize),
    CancelDownload,
    DropAsk,
}

/// The window's state.
#[derive(Default)]
pub struct AddonsUi {
    pub open: bool,
    report: Option<Report>,
    /// The last result, and whether it is an error.
    note: Option<(String, bool)>,
    ask: Option<Ask>,
    work: Option<Work>,
    offers: Offers,
    events: Option<(Sender<Event>, Receiver<Event>)>,
}

fn kind_text(kind: &Kind) -> String {
    match kind {
        Kind::Format => t("file formats").to_string(),
        Kind::Ofx => t("OpenFX plug-ins").to_string(),
        Kind::Scripts => t("scripts").to_string(),
        Kind::Helper => t("a helper program").to_string(),
        Kind::Data => t("data").to_string(),
        Kind::Models => t("models").to_string(),
        Kind::Program => t("nodes, panels and commands").to_string(),
        Kind::Other(name) => name.clone(),
    }
}

/// A kind as an index writes it ("format", "ofx"…).
fn kind_of(key: &str) -> Kind {
    match key {
        "format" => Kind::Format,
        "ofx" => Kind::Ofx,
        "helper" => Kind::Helper,
        "scripts" => Kind::Scripts,
        "data" => Kind::Data,
        "models" => Kind::Models,
        "program" => Kind::Program,
        other => Kind::Other(other.to_string()),
    }
}

/// A slot Gear Comp uses, as the user knows it: the model a helper program runs, the files.
fn slot_text(slot: &str) -> String {
    match slot {
        "matte.model" => t("masks").to_string(),
        "crypto.model" => t("Auto Cryptomatte").to_string(),
        "edges.model" => t("subject edges").to_string(),
        "tracker.guide" => t("tracking guide").to_string(),
        addons::TOOLSETS => t("toolsets").to_string(),
        addons::GIZMOS => t("gizmos").to_string(),
        other => other.to_string(),
    }
}

/// Where the source code of an add-on that gives `kinds` is, or that it says nothing of what it runs.
fn source_label<'a>(ui: &mut egui::Ui, source: &str, kinds: impl IntoIterator<Item = &'a Kind>) {
    if !source.is_empty() {
        ui.label(source);
    } else if addons::plain_files(kinds) {
        ui.label(t("Only plain files, nothing compiled"));
    } else {
        let warn = crate::gear_theme::look().pal.warn;
        ui.label(egui::RichText::new(t("Binary only: it names no source code")).color(warn))
            .on_hover_text(t("Nobody outside its publisher can read what this add-on does."));
    }
}

/// "file formats, OpenFX plug-ins"; the kinds Gear Comp does nothing with yet are said so.
/// `slots`: the slots Gear Comp uses among the ones given (`addons::used_slots`): a helper program
/// that runs learned models is named by them, plain files by what they are.
fn kinds_text(kinds: &[Kind], slots: &[String]) -> String {
    if kinds.is_empty() {
        return t("nothing").to_string();
    }
    let (used, unused): (Vec<&Kind>, Vec<&Kind>) = kinds.iter().partition(|k| addons::uses(k, slots));
    let of = |data: bool| slots.iter().filter(|s| addons::is_data_slot(s) == data).map(|s| slot_text(s)).collect::<Vec<_>>().join(", ");
    let name = |k: &Kind| match k {
        Kind::Helper if addons::uses(k, slots) => fill(t("learned models, run by its own program ({})"), &[&of(false)]),
        Kind::Data if addons::uses(k, slots) => of(true),
        k => kind_text(k),
    };
    let names = |v: &[&Kind]| v.iter().map(|k| name(k)).collect::<Vec<_>>().join(", ");
    match (used.is_empty(), unused.is_empty()) {
        (false, true) => names(&used),
        (true, false) => fill(t("{} (not used by Gear Comp yet)"), &[&names(&unused)]),
        _ => format!("{}; {}", names(&used), fill(t("{} (not used by Gear Comp yet)"), &[&names(&unused)])),
    }
}

fn origin_text(origin: &Origin) -> String {
    match origin {
        Origin::Dev => t("a development folder (GEAR_ADDONS)").to_string(),
        Origin::Bundled => t("shipped with Gear Comp").to_string(),
        Origin::File { file, .. } => fill(t("installed from the file {}"), &[file]),
        Origin::Index { official: true, .. } => t("installed from the index, which marks it official").to_string(),
        Origin::Index { .. } => t("installed from the index").to_string(),
        Origin::Unknown => t("copied into the add-ons folder by hand").to_string(),
    }
}

fn problem_text(problem: &Problem) -> String {
    match problem {
        Problem::NeedsNewerApp { needs } => fill(t("It needs Gear Comp {} or later."), &[needs]),
        Problem::NoFileForPlatform { kind } => fill(t("It has no file for this system ({})."), &[&kind_text(kind)]),
        Problem::Missing { path, .. } => fill(t("A file it names is missing: {}"), &[path]),
        Problem::Misplaced { expected } => fill(t("It is not in the folder an install uses ({})."), &[expected]),
    }
}

fn state_text(state: &State) -> &'static str {
    match state {
        State::InUse => t("In use"),
        State::AtNextStart => t("Used at the next start"),
        State::Off => t("Switched off"),
        State::OffAtNextStart => t("Switched off at the next start"),
        State::Blocked(_) => t("Not used"),
        State::NothingHere => t("Nothing here for Gear Comp"),
    }
}

fn size_text(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.1} MB", b / 1e6)
    } else {
        format!("{:.0} kB", (b / 1e3).max(1.0))
    }
}

/// A section's title, as the groups of the shortcuts window.
fn title(ui: &mut egui::Ui, text: &str) {
    ui.add_space(10.0);
    ui.label(egui::RichText::new(text).family(crate::theme::bold_family()).color(crate::gear_theme::look().pal.accent));
    ui.add_space(2.0);
}

/// One line of a card's facts: its name in the first column, what it is beside it.
fn fact(ui: &mut egui::Ui, name: &str, add: impl FnOnce(&mut egui::Ui)) {
    let pal = crate::gear_theme::look().pal;
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(egui::vec2(FACT, ui.spacing().interact_size.y), egui::Layout::left_to_right(egui::Align::Min), |ui| {
            ui.set_min_width(FACT);
            ui.label(egui::RichText::new(name).color(pal.ink_muted));
        });
        ui.vertical(add);
    });
}

fn card<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let l = crate::gear_theme::look();
    let r = egui::Frame::new()
        .fill(l.pal.raised)
        .stroke(egui::Stroke::new(1.0, l.pal.line))
        .corner_radius(egui::CornerRadius::same(l.radius_group))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner;
    ui.add_space(6.0);
    r
}

const OPEN: &str = "open_addons";

/// Node panels can ask to open the window without borrowing the application.
pub fn manage_button(ui: &mut egui::Ui) {
    if crate::guide_ui::small_button(ui, "Manage add-ons…").clicked() {
        ui.data_mut(|d| d.insert_temp(egui::Id::new(OPEN), true));
        ui.ctx().request_repaint();
    }
}

impl AddonsUi {
    /// Opens the window on what is on disk now.
    pub fn show_window(&mut self) {
        self.open = true;
        self.refresh();
    }

    fn refresh(&mut self) {
        self.report = Some(addons::report());
    }

    fn sender(&mut self) -> Sender<Event> {
        self.events.get_or_insert_with(channel).0.clone()
    }

    fn spawn(&mut self, ctx: &egui::Context, work: Work, job: impl FnOnce(&dyn Fn(Event)) + Send + 'static) {
        let tx = self.sender();
        let ctx = ctx.clone();
        let spawned = std::thread::Builder::new().name("addons".into()).spawn(move || {
            job(&|e| {
                let _ = tx.send(e);
                ctx.request_repaint();
            });
        });
        match spawned {
            Ok(_) => self.work = Some(work),
            Err(e) => self.note = Some((e.to_string(), true)),
        }
    }

    /// The results of the threads, applied.
    fn poll(&mut self) {
        let events: Vec<Event> = match &self.events {
            Some((_, rx)) => rx.try_iter().collect(),
            None => return,
        };
        for e in events {
            match e {
                Event::Progress(done, total) => {
                    if let Some(Work::Downloading { done: d, total: t, .. }) = &mut self.work {
                        (*d, *t) = (done, total);
                    }
                }
                Event::Checked(file, Ok(package)) => {
                    self.work = None;
                    self.ask = Some(Ask::Install { file, package });
                }
                Event::Checked(file, Err(why)) => {
                    self.work = None;
                    let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    self.note = Some((fill(t("{} is not a package Gear Comp can install: {}"), &[&name, &why]), true));
                }
                Event::Installed(Ok((name, version))) => {
                    self.work = None;
                    self.note = Some((fill(t("{} {} is installed. It is used the next time Gear Comp starts."), &[&name, &version]), false));
                    self.refresh();
                }
                Event::Installed(Err(why)) => {
                    self.work = None;
                    self.note = Some((fill(t("Not installed: {}"), &[&why]), true));
                    self.refresh();
                }
                Event::Index(Ok(list)) => self.offers = Offers::Listed(list),
                Event::Index(Err(why)) => self.offers = Offers::Failed(why),
            }
        }
    }

    /// The window, when it is open. Called every frame.
    pub fn show(&mut self, ctx: &egui::Context) {
        if ctx.data_mut(|d| d.remove_temp::<bool>(egui::Id::new(OPEN))).is_some() {
            self.show_window();
        }
        if !self.open {
            return;
        }
        self.poll();
        if self.report.is_none() {
            self.refresh();
        }
        let mut act = None;
        let mut open = true;
        if self.ask.is_none() {
            crate::guide_ui::close_on_esc(ctx, &mut open);
        }
        crate::guide_ui::floating(ctx, egui::Window::new(t("Manage add-ons")).id(egui::Id::new("addons")), SIZE).open(&mut open).collapsible(false).default_width(SIZE[0]).default_height(SIZE[1]).show(ctx, |ui| {
            crate::guide_ui::mark(ui.ctx(), ui.layer_id(), t("Manage add-ons"), ui.max_rect());
            // an add-on runs with the program's rights: what installs, removes or switches one
            // is the user's alone to click, never an agent's (click_ui refuses all that is drawn in it)
            let _user = crate::guide_ui::UserOnly::scope();
            self.contents(ui, &mut act);
        });
        self.open = open;
        {
            // and so are the answers to its questions (Install, Remove)
            let _user = crate::guide_ui::UserOnly::scope();
            self.ask_dialog(ctx, &mut act);
        }
        if let Some(a) = act {
            self.run(a, ctx);
        }
    }

    fn contents(&self, ui: &mut egui::Ui, act: &mut Option<Act>) {
        let pal = crate::gear_theme::look().pal;
        ui.label(egui::RichText::new(t("Add-ons are delivered as they are, without warranty, Gear's own included. An add-on runs with the same rights as Gear Comp: install only what you trust.")).color(pal.ink_muted));
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if crate::guide_ui::button_enabled(ui, self.work.is_none(), "Install from a file…").on_hover_text(t("A package file (.gearaddon). It is checked first, and you see what it is before anything is installed.")).clicked() {
                *act = Some(Act::PickFile);
            }
            if crate::guide_ui::button(ui, "Open the add-ons folder").on_hover_text(t("The folder installed add-ons are in, shared by all Gear applications on this computer")).clicked() {
                *act = Some(Act::OpenFolder);
            }
            if crate::guide_ui::button(ui, "Read again").on_hover_text(t("Looks in the add-ons' folders again")).clicked() {
                *act = Some(Act::Refresh);
            }
        });
        match &self.work {
            Some(Work::Checking(name)) => {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(fill(t("Checking {}…"), &[name]));
                });
            }
            Some(Work::Installing(name)) => {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(fill(t("Installing {}…"), &[name]));
                });
            }
            Some(Work::Downloading { name, done, total, .. }) => {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let frac = if *total > 0 { *done as f32 / *total as f32 } else { 0.0 };
                    ui.add(egui::ProgressBar::new(frac).text(fill(t("{}: {} of {}"), &[name, &size_text(*done), &size_text(*total)])).desired_width(420.0));
                    if crate::guide_ui::button(ui, "Cancel").clicked() {
                        *act = Some(Act::CancelDownload);
                    }
                });
            }
            None => {}
        }
        if let Some((text, error)) = &self.note {
            ui.add_space(6.0);
            ui.label(egui::RichText::new(text).color(if *error { pal.error } else { pal.ok }));
        }
        ui.add_space(6.0);
        ui.separator();
        let Some(report) = &self.report else { return };
        let max_h = (ui.ctx().content_rect().height() - 300.0).max(240.0);
        egui::ScrollArea::vertical().max_height(max_h).auto_shrink([false, true]).show_gutter(ui, |ui| {
            title(ui, t("Installed add-ons"));
            if report.rows.is_empty() {
                ui.label(egui::RichText::new(t("No add-on is installed.")).color(pal.ink_muted));
            }
            for row in &report.rows {
                self.addon_card(ui, row, act);
            }
            if !report.skipped.is_empty() {
                title(ui, t("Folders that are not add-ons Gear Comp can read"));
                for (dir, why) in &report.skipped {
                    card(ui, |ui| {
                        ui.label(dir.display().to_string());
                        ui.label(egui::RichText::new(why).color(pal.warn));
                    });
                }
            }
            self.libraries(ui);
            if let Some(address) = addons::index_address() {
                self.index(ui, &address, report, act);
            }
            ui.add_space(8.0);
        });
    }

    fn addon_card(&self, ui: &mut egui::Ui, row: &Row, act: &mut Option<Act>) {
        let pal = crate::gear_theme::look().pal;
        let a = &row.addon;
        let m = &a.manifest.addon;
        // the libraries of this add-on that this session could not load
        let torn: Vec<&(PathBuf, String)> = adam_engine::format_plugins::status().skipped.iter().filter(|(p, _)| p.starts_with(&a.dir)).collect();
        card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(&m.name).family(crate::theme::bold_family()).size(15.0));
                ui.label(egui::RichText::new(format!("{} · {}", m.version, m.publisher)).color(pal.ink_muted));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (text, colour) = match row.state {
                        State::InUse if !torn.is_empty() => (t("In use, with a problem"), pal.warn),
                        State::InUse => (state_text(&row.state), pal.ok),
                        State::AtNextStart => (state_text(&row.state), pal.accent),
                        State::Blocked(_) => (state_text(&row.state), pal.warn),
                        _ => (state_text(&row.state), pal.ink_muted),
                    };
                    ui.label(egui::RichText::new(text).color(colour));
                });
            });
            if !m.description.is_empty() {
                ui.label(&m.description);
            }
            ui.add_space(4.0);
            fact(ui, t("Gives Gear Comp"), |ui| {
                ui.label(kinds_text(&row.kinds, &row.slots));
            });
            fact(ui, t("From"), |ui| {
                ui.label(origin_text(&a.origin));
            });
            fact(ui, t("Source code"), |ui| {
                source_label(ui, &m.source, a.manifest.provides.iter().map(|p| &p.kind));
            });
            for p in &a.problems {
                ui.label(egui::RichText::new(problem_text(p)).color(pal.warn));
            }
            for (path, why) in &torn {
                let file = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                ui.label(egui::RichText::new(fill(t("Its library {} could not be used: {}"), &[&file, why])).color(pal.warn));
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let mut on = a.enabled;
                if crate::guide_ui::checkbox(ui, &mut on, "On").on_hover_text(t("Off: Gear Comp and the other Gear applications take nothing from this add-on. It takes effect the next time each one starts.")).changed() {
                    *act = Some(Act::Switch(m.id.clone(), on));
                }
                let why_not = match a.origin {
                    Origin::Bundled => t("It ships with Gear Comp: it is not removed here."),
                    Origin::Dev => t("It is in a development folder (GEAR_ADDONS): remove it there."),
                    _ => t("It is not in the add-ons folder of this computer's user."),
                };
                let remove = crate::guide_ui::button_enabled(ui, row.removable && self.work.is_none(), "Remove");
                let remove = if row.removable { remove } else { remove.on_disabled_hover_text(why_not) };
                if remove.clicked() {
                    *act = Some(Act::AskRemove(m.id.clone(), m.name.clone()));
                }
                if matches!(row.state, State::AtNextStart | State::OffAtNextStart) {
                    ui.label(egui::RichText::new(t("Takes effect the next time Gear Comp starts.")).color(pal.ink_muted));
                }
            });
        });
    }

    /// The format libraries found outside add-ons, and every library that was skipped.
    fn libraries(&self, ui: &mut egui::Ui) {
        let pal = crate::gear_theme::look().pal;
        let st = adam_engine::format_plugins::status();
        title(ui, t("Format libraries outside add-ons"));
        let loose: Vec<_> = st.loaded.iter().filter(|l| l.addon.is_none()).collect();
        if loose.is_empty() {
            ui.label(egui::RichText::new(t("None. A library put in the plugins folder beside the program, or named in GEAR_COMP_PLUGINS, shows here.")).color(pal.ink_muted));
        }
        for l in loose {
            card(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&l.name).family(crate::theme::bold_family()));
                    ui.label(egui::RichText::new(&l.version).color(pal.ink_muted));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.label(egui::RichText::new(t("In use")).color(pal.ok)));
                });
                fact(ui, t("Reads"), |ui| {
                    ui.label(l.extensions.join(", "));
                });
                fact(ui, t("File"), |ui| {
                    ui.label(l.path.display().to_string());
                });
            });
        }
        if !st.skipped.is_empty() {
            title(ui, t("Libraries that could not be used"));
            for (path, why) in st.skipped {
                card(ui, |ui| {
                    ui.label(path.display().to_string());
                    if let Some(owner) = addons::owner(path) {
                        ui.label(egui::RichText::new(fill(t("From the add-on {}"), &[&owner.manifest.addon.name])).color(pal.ink_muted));
                    }
                    ui.label(egui::RichText::new(why).color(pal.warn));
                });
            }
        }
    }

    /// What the index publishes for this Gear Comp and this system.
    fn index(&self, ui: &mut egui::Ui, address: &str, report: &Report, act: &mut Option<Act>) {
        let pal = crate::gear_theme::look().pal;
        title(ui, t("Published add-ons"));
        ui.label(egui::RichText::new(fill(t("Index: {}"), &[&address])).color(pal.ink_muted));
        match &self.offers {
            Offers::NotAsked => {
                if crate::guide_ui::button(ui, "Show what is published").on_hover_text(t("Fetches the index. Nothing is installed until you ask.")).clicked() {
                    *act = Some(Act::LoadIndex);
                }
            }
            Offers::Loading => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(t("Fetching the index…"));
                });
            }
            Offers::Failed(why) => {
                ui.label(egui::RichText::new(fill(t("The index could not be read: {}"), &[why])).color(pal.error));
                if crate::guide_ui::button(ui, "Try again").clicked() {
                    *act = Some(Act::LoadIndex);
                }
            }
            Offers::Listed(list) if list.is_empty() => {
                ui.label(egui::RichText::new(t("Nothing there fits this Gear Comp on this system.")).color(pal.ink_muted));
            }
            Offers::Listed(list) => {
                for (i, o) in list.iter().enumerate() {
                    let have = report.rows.iter().find(|r| r.addon.id() == o.entry.id).map(|r| r.addon.version().clone());
                    card(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(&o.entry.name).family(crate::theme::bold_family()).size(15.0));
                            ui.label(egui::RichText::new(format!("{} · {}", o.release.version, o.entry.publisher)).color(pal.ink_muted));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| match &have {
                                Some(v) if *v >= o.release.version => {
                                    ui.label(egui::RichText::new(t("Installed")).color(pal.ok));
                                }
                                Some(_) => {
                                    if crate::guide_ui::button_enabled(ui, self.work.is_none(), "Update").clicked() {
                                        *act = Some(Act::InstallOffer(i));
                                    }
                                }
                                None => {
                                    if crate::guide_ui::button_enabled(ui, self.work.is_none(), "Install").clicked() {
                                        *act = Some(Act::InstallOffer(i));
                                    }
                                }
                            });
                        });
                        if !o.entry.description.is_empty() {
                            ui.label(&o.entry.description);
                        }
                        ui.add_space(4.0);
                        fact(ui, t("Gives Gear Comp"), |ui| {
                            let kinds: Vec<Kind> = o.release.kinds.iter().map(|k| kind_of(k)).collect();
                            // an index says kinds, not slots: what a helper program or files are
                            // for is known from the package
                            let names: Vec<String> = kinds.iter().map(kind_text).collect();
                            ui.label(if names.is_empty() { t("not said").to_string() } else { names.join(", ") });
                        });
                        if o.entry.official {
                            fact(ui, t("Publisher"), |ui| {
                                ui.label(fill(t("{} (marked official by the index)"), &[&o.entry.publisher]));
                            });
                        }
                        fact(ui, t("Source code"), |ui| {
                            let kinds: Vec<Kind> = o.release.kinds.iter().map(|k| kind_of(k)).collect();
                            source_label(ui, &o.entry.source, &kinds);
                        });
                        fact(ui, t("Download size"), |ui| {
                            ui.label(size_text(o.package.size));
                        });
                    });
                }
            }
        }
    }

    /// The question pending: install this package? remove this add-on?
    fn ask_dialog(&mut self, ctx: &egui::Context, act: &mut Option<Act>) {
        let Some(ask) = &self.ask else { return };
        let pal = crate::gear_theme::look().pal;
        egui::Modal::new(egui::Id::new("addons_ask")).show(ctx, |ui| {
            ui.set_width(480.0);
            ui.add_space(4.0);
            let (main, yes) = match ask {
                Ask::Install { file, package } => {
                    let m = &package.manifest.addon;
                    ui.heading(fill(t("Install {}?"), &[&m.name]));
                    ui.add_space(8.0);
                    let app = addons::app();
                    let kinds: Vec<Kind> = {
                        let mut v: Vec<Kind> = package.manifest.provides.iter().filter(|p| p.serves(&app.id)).map(|p| p.kind.clone()).collect();
                        v.sort();
                        v.dedup();
                        v
                    };
                    fact(ui, t("Version"), |ui| {
                        ui.label(m.version.to_string());
                    });
                    fact(ui, t("Publisher"), |ui| {
                        ui.label(&m.publisher);
                    });
                    fact(ui, t("Licence"), |ui| {
                        ui.label(&m.license);
                    });
                    fact(ui, t("Source code"), |ui| {
                        source_label(ui, &m.source, package.manifest.provides.iter().map(|p| &p.kind));
                    });
                    let slots = addons::used_slots(&package.manifest, app);
                    fact(ui, t("Gives Gear Comp"), |ui| {
                        ui.label(kinds_text(&kinds, &slots));
                    });
                    fact(ui, t("Size"), |ui| {
                        ui.label(fill(t("{} ({} once unpacked, {} files)"), &[&size_text(package.size), &size_text(package.bytes), &package.files]));
                    });
                    ui.add_space(8.0);
                    let here = gear_addon::Platform::current().is_some_and(|p| package.platforms.contains(&p));
                    let per_system = package.manifest.provides.iter().any(|p| !p.files.is_empty());
                    if per_system && !here {
                        ui.label(egui::RichText::new(t("This package has no files for this system.")).color(pal.warn));
                    }
                    if !kinds.iter().any(|k| addons::uses(k, &slots)) {
                        ui.label(egui::RichText::new(t("Nothing in it is used by Gear Comp. It can still be installed for the other Gear applications.")).color(pal.warn));
                    }
                    ui.label(t("An add-on runs with the same rights as Gear Comp, and is delivered as it is, without warranty. It is used the next time Gear Comp starts."));
                    ("Install", Act::Install(file.clone()))
                }
                Ask::Remove { id, name } => {
                    ui.heading(fill(t("Remove {}?"), &[name]));
                    ui.add_space(8.0);
                    ui.label(t("Its files are deleted from the add-ons folder, for every Gear application on this computer."));
                    ("Remove", Act::Remove(id.clone()))
                }
            };
            ui.add_space(16.0);
            let (enter, esc) = ui.input_mut(|i| (i.consume_key(egui::Modifiers::NONE, egui::Key::Enter), i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)));
            // in a row of its own: a right-to-left layout alone would centre the buttons in the whole screen height
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if crate::guide_ui::dialog_button(ui, "Cancel", false) || esc {
                        *act = Some(Act::DropAsk);
                    }
                    if crate::guide_ui::dialog_button(ui, main, true) || enter {
                        *act = Some(yes);
                    }
                })
            });
            ui.add_space(4.0);
        });
    }

    fn run(&mut self, act: Act, ctx: &egui::Context) {
        match act {
            Act::Refresh => {
                self.note = None;
                self.refresh();
            }
            Act::DropAsk => self.ask = None,
            Act::OpenFolder => match addons::store().roots.user {
                Some(dir) => {
                    let _ = std::fs::create_dir_all(&dir);
                    if !adam_core::platform::open_path(&dir) {
                        self.note = Some((fill(t("The folder could not be opened: {}"), &[&dir.display()]), true));
                    }
                }
                None => self.note = Some((t("This computer's user has no folder for add-ons.").to_string(), true)),
            },
            Act::Switch(id, on) => {
                match addons::store().set_enabled(&id, on) {
                    Ok(()) => self.note = None,
                    Err(e) => self.note = Some((e.to_string(), true)),
                }
                self.refresh();
            }
            Act::AskRemove(id, name) => self.ask = Some(Ask::Remove { id, name }),
            Act::Remove(id) => {
                self.ask = None;
                self.note = Some(match addons::store().remove(&id) {
                    Ok(()) => (t("Removed. What this session already loaded stays in use until Gear Comp closes.").to_string(), false),
                    Err(gear_addon::Error::InUse { .. }) => (t("It is in use and cannot be removed now: switch it off, start Gear Comp again, then remove it.").to_string(), true),
                    Err(e) => (fill(t("Not removed: {}"), &[&e]), true),
                });
                self.refresh();
            }
            Act::PickFile => {
                let Some(file) = rfd::FileDialog::new().set_title(t("Add-on package")).add_filter(t("Gear add-on"), &[gear_addon::PACKAGE_EXTENSION]).pick_file() else { return };
                self.note = None;
                let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                self.spawn(ctx, Work::Checking(name), move |send| {
                    let checked = gear_addon::verify(&file, &gear_addon::Limits::default()).map(Box::new).map_err(|e| e.to_string());
                    send(Event::Checked(file, checked));
                });
            }
            Act::Install(file) => {
                self.ask = None;
                let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                self.spawn(ctx, Work::Installing(name), move |send| {
                    let done = addons::store().install_file(&file).map(|a| (a.manifest.addon.name.clone(), a.version().to_string())).map_err(|e| e.to_string());
                    send(Event::Installed(done));
                });
            }
            Act::LoadIndex => {
                let Some(address) = addons::index_address() else { return };
                self.offers = Offers::Loading;
                let tx = self.sender();
                let ctx = ctx.clone();
                let spawned = std::thread::Builder::new().name("addons-index".into()).spawn(move || {
                    let list = gear_addon::registry::fetch_index(&address).map_err(|e| e.to_string()).and_then(|index| {
                        let platform = gear_addon::Platform::current().ok_or_else(|| "no add-on is published for this kind of computer".to_string())?;
                        Ok(index.available(addons::app(), platform).into_iter().map(|a| Offer { entry: a.entry.clone(), release: a.release.clone(), package: a.package.clone() }).collect())
                    });
                    let _ = tx.send(Event::Index(list));
                    ctx.request_repaint();
                });
                if let Err(e) = spawned {
                    self.offers = Offers::Failed(e.to_string());
                }
            }
            Act::InstallOffer(i) => {
                let (Some(address), Offers::Listed(list)) = (addons::index_address(), &self.offers) else { return };
                let Some(o) = list.get(i) else { return };
                let (entry, release, package) = (o.entry.clone(), o.release.clone(), o.package.clone());
                let cancel = Arc::new(AtomicBool::new(false));
                let stop = cancel.clone();
                self.note = None;
                self.spawn(ctx, Work::Downloading { name: entry.name.clone(), done: 0, total: package.size, cancel }, move |send| {
                    let mut progress = |done: u64, total: u64| {
                        send(Event::Progress(done, total));
                        !stop.load(Ordering::Relaxed)
                    };
                    let done = addons::store()
                        .install_from_index(&address, &entry, &release, &package, &mut progress)
                        .map(|a| (a.manifest.addon.name.clone(), a.version().to_string()))
                        .map_err(|e| e.to_string());
                    send(Event::Installed(done));
                });
            }
            Act::CancelDownload => {
                if let Some(Work::Downloading { cancel, .. }) = &self.work {
                    cancel.store(true, Ordering::Relaxed);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What an add-on gives is said in plain words, and the kinds Gear Comp does nothing with
    /// yet are set apart.
    #[test]
    fn kinds_in_plain_words() {
        assert_eq!(kinds_text(&[], &[]), "nothing");
        assert_eq!(kinds_text(&[Kind::Format, Kind::Ofx], &[]), "file formats, OpenFX plug-ins");
        assert_eq!(kinds_text(&[Kind::Helper], &[]), "a helper program (not used by Gear Comp yet)");
        assert_eq!(kinds_text(&[Kind::Format, Kind::Data], &[]), "file formats; data (not used by Gear Comp yet)");
        assert_eq!(kinds_text(&[kind_of("ofx"), kind_of("scripts")], &[]), "OpenFX plug-ins, scripts");
        // a helper program for slots Gear Comp uses is named by the models it runs
        let slots = vec!["matte.model".to_string(), "tracker.guide".to_string()];
        assert_eq!(kinds_text(&[Kind::Helper], &slots), "learned models, run by its own program (masks, tracking guide)");
        // plain files are named by what they are
        let slots = vec!["matte.model".to_string(), addons::TOOLSETS.to_string(), addons::GIZMOS.to_string()];
        assert_eq!(kinds_text(&[Kind::Helper, Kind::Data], &slots), "learned models, run by its own program (masks), toolsets, gizmos");
        assert_eq!(kinds_text(&[Kind::Helper], &slots[1..]), "a helper program (not used by Gear Comp yet)");
        assert_eq!(kind_of("tomorrow"), Kind::Other("tomorrow".into()));
    }

    #[test]
    fn sizes() {
        assert_eq!(size_text(300), "1 kB");
        assert_eq!(size_text(2_500_000), "2.5 MB");
        assert_eq!(size_text(3_200_000_000), "3.2 GB");
    }

    /// Everything the window draws, its question included, is the user's alone to click: list_ui
    /// marks it "user only" and an agent's click is refused, with or without the Python box. The
    /// window itself (its name, to show it) is not.
    #[test]
    fn the_window_is_the_users_alone_to_click() {
        let ctx = egui::Context::default();
        crate::theme::install_fonts(&ctx);
        let mut w = AddonsUi { open: true, report: Some(Report { rows: Vec::new(), skipped: Vec::new() }), ask: Some(Ask::Remove { id: "studio.tools".into(), name: "Studio tools".into() }), ..Default::default() };
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 1000.0));
        for _ in 0..3 {
            let raw = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
            let _ = crate::test_frame(&ctx, raw, |ui| w.show(ui.ctx()));
        }
        assert!(w.open && w.ask.is_some(), "drawing it answers nothing");
        let seen = crate::guide_ui::visible();
        for name in ["install from a file", "open the add-ons folder", "read again", "remove", "cancel"] {
            assert!(seen.iter().any(|v| v.starts_with(&format!("{name}  @")) && v.ends_with("(user only)")), "{name}: {seen:?}");
        }
        assert!(seen.iter().any(|v| v.starts_with("manage add-ons  @") && !v.contains("user only")), "{seen:?}");
        for python_ok in [false, true] {
            for path in ["Install from a file…", "Open the add-ons folder", "Read again", "Remove", "Cancel", "Add-ons > Remove"] {
                let err = crate::guide_ui::ask_click(path, python_ok).unwrap_err();
                assert!(err.contains("can only be clicked by the user"), "{path}: {err}");
            }
        }
    }
}
