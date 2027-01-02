//! Menu bar (File, Edit, View, Node, Render, Help), preferences window,
//! confirmation before losing changes, window title.

use crate::gutter::Gutter;
use crate::graph_ui::{self, GraphCmd};
use crate::i18n::{fill, t, t_dyn};
use crate::shortcuts::{self as keys, Act};
use crate::prefs::{self, Prefs};
use crate::App;
use adam_engine::NodeKind;
use std::path::{Path, PathBuf};

/// Action chosen in a menu or with the keyboard.
pub enum Action {
    /// The team's base folder tree (Alt+A).
    Recompose,
    /// Light Mix under the selected Read (Alt+L).
    LightMix,
    New,
    Open,
    OpenPath(PathBuf),
    Save,
    SaveAs,
    /// The next version of the scene (`_v001` → `_v002`), beside it.
    SaveNewVersion,
    Import,
    Render,
    Prefs,
    Quit,
    Undo,
    Redo,
    Graph(GraphCmd),
    /// File versions and cameras, search and replace in paths, UDIM import, paste values.
    Files(crate::files_ui::FileCmd),
    Fit,
    Full,
    /// The viewer filled with the image (Shift+H).
    Fill,
    /// The viewer's zoom locked / free (Alt+Z).
    ZoomLock,
    /// The viewer at a set zoom, 1.0 = 100 % (Alt / Ctrl + digit).
    ZoomTo(f32),
    Shortcuts,
    About,
    Licenses,
    /// The scenes' tabs and the panels (scene_tabs.rs).
    NewSession,
    CloseScene,
    ShowScene(usize),
    StepScene(i32),
    Pane(i32),
}

/// What is waiting for the "Save changes?" answer.
#[derive(Clone)]
pub enum Pending {
    New,
    Open,
    OpenPath(PathBuf),
    /// Conversion of another software's scene, then opening
    Import(PathBuf),
    /// A backup restored over the scene (backup.rs)
    Restore(crate::backup::Offer),
    /// The active scene closed (Ctrl+W, its tab's cross): the next tab shows (scene_tabs.rs)
    CloseScene,
    Quit,
    /// Quitting to let the downloaded installer replace this version (update_ui.rs): the same
    /// questions as Quit, then the installer is started and the window closes.
    Update,
}

impl Pending {
    /// Does it close Gear Comp?
    fn quits(&self) -> bool {
        matches!(self, Pending::Quit | Pending::Update)
    }
}

/// Window state (preferences, shortcuts, about, confirmation).
#[derive(Default)]
pub struct Dialogs {
    /// Preferences being edited (None: window closed).
    pub prefs: Option<Prefs>,
    /// Usage measured on opening: (local copy, disk cache, free copy, free cache), in bytes / GB, and
    /// whether each folder cannot be written.
    usage: (u64, u64, Option<u32>, Option<u32>, (bool, bool)),
    /// The DiskCache nodes' folder: bytes used, GB free on its drive, whether it cannot be written.
    node_usage: (u64, Option<u32>, bool),
    pub shortcuts: bool,
    /// The Customise the interface window (customize.rs) is open.
    pub customize: bool,
    /// The name being typed for the layout saved from that window.
    pub ws_name: Option<String>,
    /// Sequences copied locally (Settings list, re-read on opening and after a deletion).
    mirrors: Vec<adam_engine::seq::MirrorEntry>,
    pub about: bool,
    pub confirm: Option<Pending>,
    /// Close confirmed: we let the window close.
    pub quitting: bool,
    title: String,
}

const GB: f64 = (1u64 << 30) as f64;

fn item(ui: &mut egui::Ui, text: &str, keys: &str) -> bool {
    let r = ui.add(egui::Button::new(text).shortcut_text(keys));
    crate::guide_ui::mark_response(ui, text, &r);
    if r.clicked() {
        ui.close();
    }
    r.clicked()
}

impl App {
    /// Scene name shown in the title and messages.
    pub fn scene_name(&self) -> String {
        match &self.graph_path {
            Some(p) => p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
            // converted, not saved yet: the name it is offered to be saved under
            None => match &self.import_save_as {
                Some(p) => p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
                None => t("Untitled").into(),
            },
        }
    }

    pub fn modified(&self) -> bool {
        self.snapshot != self.saved_snapshot
    }

    /// The history's snapshot brought up to the scene as it is now: a step when it changed. The
    /// snapshot is taken when an action ends (mouse released, key, drop); a change that ended
    /// otherwise (the wheel on a knob, the assistant, a linked file read again) would not count
    /// as modified until the next action, so the questions that guard the scene (quit, new,
    /// open) catch up first.
    pub fn catch_up_snapshot(&mut self) {
        // linked nodes up to date in the same history step as their master's change
        self.engine.graph.sync_links();
        let now = self.engine.graph.to_ron_string();
        if now == self.snapshot {
            return;
        }
        if self.snapshot.is_empty() {
            self.snapshot = now;
            return;
        }
        // the assistant's proposals are no longer current once the user changed the scene
        self.assistant.scene_edited();
        self.undo.push(std::mem::replace(&mut self.snapshot, now));
        if self.undo.len() > 300 {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    /// Menu bar, at the top of the window.
    pub fn menu_bar(&mut self, root: &mut egui::Ui) {
        let mut act: Option<Action> = None;
        let catalog = graph_ui::catalog_names(&self.engine);
        let writes: Vec<(usize, String)> = self
            .engine
            .graph
            .ids()
            .filter_map(|i| self.engine.graph.get(i).filter(|n| matches!(n.kind, NodeKind::Write { .. })).map(|n| (i, n.name.clone())))
            .collect();
        // Band 1, the window's title bar (the designer, 18/11): 34 points across the whole window,
        // flat, from the window's top, the ground's `gap` under it (no rule): the logo, the menus as
        // pills, the scene's file in the middle, the workspaces, Customise, the theme, the
        // Assistant, then the window's buttons at the right end (Windows' title bar is this band's)
        let look = crate::gear_theme::look();
        let pal = look.pal;
        let band = egui::Frame::NONE.fill(pal.surface).inner_margin(egui::Margin { left: 14, right: 0, top: 0, bottom: 0 });
        // full screen (F11): no title bar, no window buttons
        let full_screen = root.ctx().input(|i| i.viewport().fullscreen).unwrap_or(false);
        egui::Panel::top("menu").frame(band).exact_size(crate::titlebar::BAND).resizable(false).show_separator_line(false).show(root, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.set_min_height(crate::titlebar::BAND);
                let bar = ui.max_rect();
                // the menus as pills
                ui.spacing_mut().button_padding.x = 7.0;
                ui.spacing_mut().item_spacing.x = 8.0;
                let pill = egui::CornerRadius::same(14);
                let v = &mut ui.style_mut().visuals.widgets;
                for w in [&mut v.hovered, &mut v.active, &mut v.open] {
                    w.corner_radius = pill;
                }
                // the logo alone (no name beside it), the full name on hover
                let logo = crate::icons::app_logo(ui, 18.0);
                ui.interact(logo, egui::Id::new("app_name"), egui::Sense::hover()).on_hover_text("Gear Comp");
                ui.add_space(10.0);
                crate::guide_ui::bar_menu(ui, "File", |ui| {
                    if item(ui, t("New scene"), &keys::menu_label(Act::NewScene)) {
                        act = Some(Action::New);
                    }
                    if item(ui, t("New session"), &keys::menu_label(Act::NewSession)) {
                        act = Some(Action::NewSession);
                    }
                    if item(ui, t("Open…"), &keys::menu_label(Act::OpenScene)) {
                        act = Some(Action::Open);
                    }
                    crate::guide_ui::menu_button(ui, "Open recent", |ui| {
                        if self.prefs.recent.is_empty() {
                            ui.weak(t("(none)"));
                        }
                        for r in self.prefs.recent.clone() {
                            let name = std::path::Path::new(&r).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| r.clone());
                            if ui.button(name).on_hover_text(&r).clicked() {
                                act = Some(Action::OpenPath(PathBuf::from(&r)));
                                ui.close();
                            }
                        }
                    });
                    if item(ui, t("Close scene"), &keys::menu_label(Act::CloseScene)) {
                        act = Some(Action::CloseScene);
                    }
                    ui.separator();
                    if item(ui, t("Save"), &keys::menu_label(Act::Save)) {
                        act = Some(Action::Save);
                    }
                    if item(ui, t("Save as…"), &keys::menu_label(Act::SaveAs)) {
                        act = Some(Action::SaveAs);
                    }
                    if item(ui, t("Save new version"), &keys::menu_label(Act::SaveVersion)) {
                        act = Some(Action::SaveNewVersion);
                    }
                    ui.separator();
                    if item(ui, t("Import images / sequence…"), &keys::menu_label(Act::Import)) {
                        act = Some(Action::Import);
                    }
                    if item(ui, t("Import a UDIM texture set…"), &keys::menu_label(Act::UdimImport)) {
                        act = Some(Action::Files(crate::files_ui::FileCmd::Udim));
                    }
                    ui.separator();
                    if item(ui, t("Quit"), &keys::menu_label(Act::Quit)) {
                        act = Some(Action::Quit);
                    }
                });
                crate::guide_ui::bar_menu(ui, "Edit", |ui| {
                    if item(ui, t("Undo"), &keys::menu_label(Act::Undo)) {
                        act = Some(Action::Undo);
                    }
                    if item(ui, t("Redo"), &keys::menu_label(Act::Redo)) {
                        act = Some(Action::Redo);
                    }
                    ui.separator();
                    if item(ui, t("Cut"), "Ctrl+X") {
                        act = Some(Action::Graph(GraphCmd::Cut));
                    }
                    if item(ui, t("Copy"), "Ctrl+C") {
                        act = Some(Action::Graph(GraphCmd::Copy));
                    }
                    if item(ui, t("Paste"), "Ctrl+V") {
                        act = Some(Action::Graph(GraphCmd::Paste));
                    }
                    if item(ui, t("Paste values"), &keys::menu_label(Act::PasteValues)) {
                        act = Some(Action::Files(crate::files_ui::FileCmd::PasteValues));
                    }
                    if item(ui, t("Delete"), t("Del")) {
                        act = Some(Action::Graph(GraphCmd::Delete));
                    }
                    ui.separator();
                    if item(ui, t("Snap selection to grid"), &keys::menu_label(Act::SnapToGrid)) {
                        act = Some(Action::Graph(GraphCmd::SnapGrid(false)));
                    }
                    if item(ui, t("Snap all nodes to grid"), &format!("Shift+{}", keys::menu_label(Act::SnapToGrid))) {
                        act = Some(Action::Graph(GraphCmd::SnapGrid(true)));
                    }
                    if crate::guide_ui::checkbox(ui, &mut self.graph_ui.snap_drag, "Snap nodes to grid when moving").clicked() {
                        ui.close();
                    }
                    ui.separator();
                    if item(ui, t("New note"), &keys::menu_label(Act::Note)) {
                        act = Some(Action::Graph(GraphCmd::AddNote));
                    }
                    if item(ui, t("New backdrop (around the selection)"), &keys::menu_label(Act::Backdrop)) {
                        act = Some(Action::Graph(GraphCmd::AddBackdrop));
                    }
                    crate::guide_ui::menu_button(ui, "Align nodes", |ui| {
                        for (a, name, key) in crate::graph_ui::Align::ALL {
                            if item(ui, t(name), &keys::menu_label(key)) {
                                act = Some(Action::Graph(GraphCmd::Align(a)));
                            }
                        }
                    });
                    crate::guide_ui::menu_button(ui, "Node layout", |ui| {
                        if let Some(c) = crate::graph_ui::layout::layout_menu(ui) {
                            act = Some(Action::Graph(GraphCmd::Layout(c)));
                        }
                    });
                    ui.separator();
                    crate::guide_ui::menu_button(ui, "File version", |ui| {
                        for (c, text, a) in crate::files_ui::MOVES {
                            if item(ui, t(text), &keys::menu_label(a)) {
                                act = Some(Action::Files(c));
                            }
                        }
                    });
                    if item(ui, t("Search and replace in file paths…"), &keys::menu_label(Act::ReplaceInPaths)) {
                        act = Some(Action::Files(crate::files_ui::FileCmd::Replace));
                    }
                    ui.separator();
                    if item(ui, t("Select all"), &keys::menu_label(Act::SelectAll)) {
                        act = Some(Action::Graph(GraphCmd::SelectAll));
                    }
                    // upstream, connected nodes, node info, file names, command box
                    for (c, name, key) in crate::graph_ui::nav::NAV_MENU {
                        if item(ui, t(name), &crate::graph_ui::nav::menu_key(key)) {
                            act = Some(Action::Graph(GraphCmd::Nav(c)));
                        }
                    }
                    ui.separator();
                    // bookmarks and graph locations (bookmarks.rs)
                    if let Some(c) = crate::bookmarks::edit_menu(ui) {
                        act = Some(Action::Graph(c));
                    }
                    ui.separator();
                    if item(ui, t("Settings…"), &keys::menu_label(Act::Settings)) {
                        act = Some(Action::Prefs);
                    }
                    if item(ui, t("Customise the interface…"), "") {
                        self.dialogs.customize = true;
                    }
                });
                crate::guide_ui::bar_menu(ui, "Workspace", |ui| self.workspace_menu(ui));
                #[cfg(feature = "corpo")]
                crate::guide_ui::bar_menu(ui, "Studio", |ui| self.corpo_menu(ui));
                crate::guide_ui::bar_menu(ui, "View", |ui| {
                    if item(ui, t("Fit to view"), &keys::menu_label(Act::FitImage)) {
                        act = Some(Action::Fit);
                    }
                    if item(ui, t("Actual size (100%)"), &keys::menu_label(Act::ImageOneToOne)) {
                        act = Some(Action::Full);
                    }
                    if item(ui, t("Fill the viewer"), &keys::menu_label(Act::ViewerFill)) {
                        act = Some(Action::Fill);
                    }
                    crate::guide_ui::menu_button(ui, "Zoom", |ui| {
                        for (z, keys) in [(0.1, "Alt+0"), (0.25, "Alt+4"), (0.5, "Alt+2"), (1.0, "Ctrl+1"), (2.0, "Ctrl+2"), (4.0, "Ctrl+4"), (8.0, "Ctrl+8")] {
                            if item(ui, &format!("{} %", (z * 100.0f32).round()), keys) {
                                act = Some(Action::ZoomTo(z));
                            }
                        }
                    });
                    let r = ui.add(egui::Button::new(t("Lock the zoom")).selected(self.viewer_zoom.lock).shortcut_text(keys::menu_label(Act::ZoomLock)));
                    crate::guide_ui::mark_response(ui, t("Lock the zoom"), &r);
                    if r.clicked() {
                        act = Some(Action::ZoomLock);
                        ui.close();
                    }
                    ui.separator();
                    // the scene's views (stereo): the one shown, and the window that sets them up
                    let has_views = !self.engine.graph.views.is_empty();
                    for (label, key, step) in [(t("Previous view"), keys::menu_label(Act::PrevView), -1), (t("Next view"), keys::menu_label(Act::NextView), 1)] {
                        if ui.add_enabled(has_views, egui::Button::new(label).shortcut_text(key)).clicked() {
                            if let Some(v) = self.engine.graph.view_step(step) {
                                crate::stereo_ui::apply(crate::stereo_ui::Cmd::Show(v), &mut self.engine);
                            }
                            ui.close();
                        }
                    }
                    if crate::guide_ui::button(ui, "Scene views…").on_hover_text(t("Set up the scene's views (left and right for stereo, or any list of names)")).clicked() {
                        self.stereo.setup_open = true;
                        ui.close();
                    }
                    ui.separator();
                    let full = ui.ctx().input(|i| i.viewport().fullscreen.unwrap_or(false));
                    let r = ui.add(egui::Button::new(t("Full screen")).selected(full).shortcut_text(keys::menu_label(Act::FullScreen)));
                    crate::guide_ui::mark_response(ui, t("Full screen"), &r);
                    if r.clicked() {
                        self.toggle_fullscreen(ui.ctx());
                        ui.close();
                    }
                    ui.separator();
                    if crate::guide_ui::button(ui, "Clear memory cache").on_hover_text(t("Lets go of the frames and layers held in RAM and on the graphics card; they are read again from the files (the timeline's green bar fills again).")).clicked() {
                        self.clear_memory();
                        ui.close();
                    }
                    ui.separator();
                    let shown = ui.horizontal(|ui| {
                        let r = crate::guide_ui::checkbox(ui, &mut self.thumbs.enabled, "Show thumbnails");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.weak(keys::menu_label(Act::Thumbnails)));
                        r
                    });
                    if shown.inner.clicked() {
                        ui.close();
                    }
                    let links = ui.horizontal(|ui| {
                        let r = crate::guide_ui::checkbox(ui, &mut self.prefs.graph.expr_links, "Show expression links");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.weak(keys::menu_label(Act::ExprLinks)));
                        r
                    });
                    if links.inner.clicked() {
                        self.prefs.save();
                        ui.close();
                    }
                    if crate::guide_ui::checkbox(ui, &mut self.prefs.show_status, "Status bar (technical info)").clicked() {
                        self.prefs.save();
                        ui.close();
                    }
                    crate::guide_ui::menu_button(ui, "Viewer inputs (1-4)", |ui| {
                        for (k, label) in [t("In the Viewer (bottom left)"), t("In the Node Graph"), t("In both")].into_iter().enumerate() {
                            if crate::theme::radio(ui, self.prefs.viewer_inputs_at == k as u8, label).clicked() {
                                self.prefs.viewer_inputs_at = k as u8;
                                self.prefs.save();
                                ui.close();
                            }
                        }
                    });
                    ui.separator();
                    self.viewers_menu(ui);
                    ui.separator();
                    // the open scenes, one tab each, and the keyboard's panel
                    crate::guide_ui::menu_button(ui, "Scenes", |ui| {
                        let entries = self.scene_entries();
                        for (k, e) in entries.iter().enumerate() {
                            let on = k == self.scenes.active;
                            let label = format!("{} {}{}", if on { "✔" } else { "  " }, e.name, if e.modified { " *" } else { "" });
                            let r = ui.button(label);
                            crate::guide_ui::mark_response(ui, &e.name, &r);
                            if r.clicked() {
                                act = Some(Action::ShowScene(k));
                                ui.close();
                            }
                        }
                        ui.separator();
                        if item(ui, t("Next scene"), &keys::menu_label(Act::NextScene)) {
                            act = Some(Action::StepScene(1));
                        }
                        if item(ui, t("Previous scene"), &keys::menu_label(Act::PrevScene)) {
                            act = Some(Action::StepScene(-1));
                        }
                        ui.separator();
                        if item(ui, t("Next panel"), &keys::menu_label(Act::NextPanel)) {
                            act = Some(Action::Pane(1));
                        }
                        if item(ui, t("Previous panel"), &keys::menu_label(Act::PrevPanel)) {
                            act = Some(Action::Pane(-1));
                        }
                    });
                    crate::guide_ui::menu_button(ui, "Windows", |ui| {
                        for tab in self.all_tabs() {
                            let open = self.dock.find_tab(&tab).is_some();
                            let label = tab.label();
                            let r = ui.button(format!("{} {}", if open { "✔" } else { "  " }, label));
                            crate::guide_ui::mark_response(ui, &label, &r);
                            if r.clicked() {
                                self.show_tab(tab);
                                ui.close();
                            }
                        }
                        ui.separator();
                        // lost detached windows (outside the visible screens): brought back onto Gear Comp
                        if crate::guide_ui::button_enabled(ui, !self.detached.is_empty(), "Gather the separate windows").clicked() {
                            self.gather_windows = self.detached.iter().map(|d| d.tab).collect();
                            for d in self.detached.iter_mut() {
                                d.rect[0] = f32::MIN;
                            }
                            ui.close();
                        }
                        if crate::guide_ui::button(ui, "Reset layout").clicked() {
                            self.dock = crate::default_layout();
                            ui.close();
                        }
                    });
                    crate::guide_ui::menu_button(ui, "Viewer background", |ui| {
                        for (k, (name, _)) in crate::VIEWER_BGS.iter().enumerate() {
                            if crate::theme::radio(ui, self.viewer_bg == k, t(*name)).clicked() {
                                self.viewer_bg = k;
                                crate::save_viewer_bg(k);
                                ui.close();
                            }
                        }
                    });
                    // matte overlay, input process, bars, overlays… (the keys over the viewer)
                    crate::guide_ui::menu_button(ui, "Viewer tools", |ui| self.viewer2d_menu(ui));
                });
                crate::guide_ui::bar_menu(ui, "Node", |ui| {
                    if item(ui, t("Team base tree (Recompose)"), &keys::menu_label(Act::Recompose)) {
                        act = Some(Action::Recompose);
                    }
                    // groups, gizmos, Precomp and clones (groups_ui.rs)
                    crate::guide_ui::menu_button(ui, "Group", |ui| {
                        use crate::groups_ui::GroupCmd;
                        for (label, keys, c) in [
                            (t("Group selection"), keys::menu_label(Act::GroupSelection), GroupCmd::Collapse),
                            (t("Copy selection into a new group"), keys::menu_label(Act::CopyToGroup), GroupCmd::CopyToGroup),
                            (t("Open group"), keys::menu_label(Act::OpenGroup), GroupCmd::Enter),
                            (t("Back out of the group"), keys::menu_label(Act::OpenGroup), GroupCmd::Leave),
                            (t("Expand group"), keys::menu_label(Act::ExpandGroup), GroupCmd::Expand),
                            (t("Convert gizmo to group"), keys::menu_label(Act::GizmoToGroup), GroupCmd::GizmoToGroup),
                            (t("LiveGroup from selection…"), keys::menu_label(Act::LiveGroup), GroupCmd::LiveGroup),
                            (t("Precomp selection"), keys::menu_label(Act::Precomp), GroupCmd::Precomp),
                            (t("Save group as gizmo…"), String::new(), GroupCmd::SaveGizmo),
                        ] {
                            if item(ui, label, &keys) {
                                act = Some(Action::Graph(GraphCmd::Group(c)));
                            }
                        }
                        ui.separator();
                        for (label, keys, c) in [
                            (t("Copy as clones"), keys::menu_label(Act::CopyAsClones), GroupCmd::CopyClones(false)),
                            (t("Force clone (Reads too)"), keys::menu_label(Act::ForceClone), GroupCmd::CopyClones(true)),
                            (t("Declone"), keys::menu_label(Act::Declone), GroupCmd::Declone),
                        ] {
                            if item(ui, label, &keys) {
                                act = Some(Action::Graph(GraphCmd::Group(c)));
                            }
                        }
                    });
                    // gizmos: groups saved as files, the user's, the studio's and the add-ons'
                    crate::guide_ui::menu_button(ui, "Gizmos", |ui| {
                        let list = self.graph_ui.gizmos.list().to_vec();
                        if list.is_empty() {
                            ui.weak(t("(none: a group's panel saves it as a gizmo)"));
                        }
                        for gz in list {
                            let label = gz.label();
                            let r = ui.button(&label).on_hover_text(gz.path.display().to_string());
                            crate::guide_ui::mark_response(ui, &label, &r);
                            if r.clicked() {
                                act = Some(Action::Graph(GraphCmd::Group(crate::groups_ui::GroupCmd::Gizmo(gz))));
                                ui.close();
                            }
                        }
                    });
                    // toolsets: groups of nodes saved by the user, shared by the studio or given by an add-on
                    crate::guide_ui::menu_button(ui, "Toolsets", |ui| {
                        if crate::guide_ui::button(ui, "Save selection as toolset…").clicked() {
                            act = Some(Action::Graph(GraphCmd::SaveToolset));
                            ui.close();
                        }
                        if crate::guide_ui::button(ui, "Manage toolsets…").clicked() {
                            act = Some(Action::Graph(GraphCmd::ManageToolsets));
                            ui.close();
                        }
                        ui.separator();
                        let list = self.graph_ui.toolsets.list().to_vec();
                        if list.is_empty() {
                            ui.weak(t("(none)"));
                        }
                        for ts in list {
                            let label = ts.label();
                            let r = ui.button(&label).on_hover_text(ts.path.display().to_string());
                            crate::guide_ui::mark_response(ui, &label, &r);
                            if r.clicked() {
                                act = Some(Action::Graph(GraphCmd::Toolset(ts)));
                                ui.close();
                            }
                        }
                    });
                    // one entry per task of the add-ons
                    crate::guide_ui::menu_button(ui, "Generate", |ui| {
                        let builtin = crate::graph_ui::builtin_catalog_names(&self.engine);
                        if let Some(name) = crate::workflow_ui::menu(ui, &builtin) {
                            act = Some(Action::Graph(GraphCmd::Add(name)));
                            ui.close();
                        }
                        if !crate::workflow_ui::offered() {
                            ui.weak(crate::workflow_ui::no_addon());
                            ui.separator();
                        }
                        if crate::guide_ui::button(ui, "Add-on Task").on_hover_text(t("An empty Add-on Task node: choose what it does in the panel")).clicked() {
                            act = Some(Action::Graph(GraphCmd::Add("Add-on Task")));
                            ui.close();
                        }
                    });
                    if item(ui, t("Light Mixer"), &keys::menu_label(Act::LightMixer)) {
                        act = Some(Action::LightMix);
                    }
                    ui.separator();
                    // the favorites first, then the node types by family, one submenu each (they
                    // were one alphabetical list of a hundred lines to scroll): a family is found
                    // by what it does, a name by typing it in the graph (Tab)
                    let mut fav_toggle: Option<&'static str> = None;
                    let families = graph_ui::catalog_by_family(&self.engine);
                    let look = crate::gear_theme::look();
                    let favorites = self.prefs.node_favorites.clone();
                    // one node type: its star, its colour in the graph, its name; (star clicked, chosen)
                    let entry = |ui: &mut egui::Ui, name: &'static str, colour: egui::Color32| -> (bool, bool) {
                        let fav = favorites.iter().any(|f| f == name);
                        ui.horizontal(|ui| {
                            let gold = if look.dark { egui::Color32::from_rgb(255, 200, 60) } else { egui::Color32::from_rgb(150, 105, 0) };
                            let star = ui.add(egui::Button::new(egui::RichText::new(if fav { "★" } else { "☆" }).color(if fav { gold } else { look.pal.ink_faint })).frame(false));
                            let star = star.on_hover_text(t("add to / remove from favorites")).clicked();
                            let (chip, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                            ui.painter().rect_filled(chip, 2.0, colour);
                            let r = ui.button(t(name));
                            crate::guide_ui::mark_response(ui, name, &r);
                            (star, r.clicked())
                        })
                        .inner
                    };
                    let all: Vec<(&'static str, egui::Color32)> = families.iter().flat_map(|(_, names)| names.iter().copied()).collect();
                    let favs: Vec<(&'static str, egui::Color32)> = catalog.iter().filter_map(|n| all.iter().find(|(name, _)| name == n).copied()).filter(|(n, _)| favorites.iter().any(|f| f == n)).collect();
                    // only the favorites scroll, when they are many: the families are a dozen lines
                    if !favs.is_empty() {
                        let max_h = (ui.ctx().content_rect().height() - 520.0).max(120.0);
                        egui::ScrollArea::vertical().max_height(max_h).auto_shrink([false, true]).show_gutter(ui, |ui| {
                            for &(name, colour) in &favs {
                                let (star, chosen) = entry(ui, name, colour);
                                if star {
                                    fav_toggle = Some(name);
                                }
                                if chosen {
                                    act = Some(Action::Graph(GraphCmd::Add(name)));
                                    ui.close();
                                }
                            }
                        });
                        ui.separator();
                    }
                    {
                        for (family, names) in &families {
                            // add-ons' nodes, OpenFX plug-ins: one submenu per grouping they give
                            // themselves
                            if matches!(*family, "Add-ons" | "OFX") {
                                crate::guide_ui::menu_button_text(ui, t(*family), |ui| {
                                    for (group, entries) in crate::ofx_ui::menu_groups(names) {
                                        // the plug-in's id and version under the mouse
                                        let list = |ui: &mut egui::Ui| {
                                            for (name, colour, idv) in entries {
                                                let row = ui.scope(|ui| entry(ui, name, colour));
                                                let (star, chosen) = row.inner;
                                                row.response.on_hover_text(idv);
                                                if star {
                                                    fav_toggle = Some(name);
                                                }
                                                if chosen {
                                                    act = Some(Action::Graph(GraphCmd::Add(name)));
                                                    ui.close();
                                                }
                                            }
                                        };
                                        if group.is_empty() {
                                            list(ui);
                                        } else {
                                            crate::guide_ui::menu_button_text(ui, &group, list);
                                        }
                                    }
                                });
                                continue;
                            }
                            crate::guide_ui::menu_button_text(ui, t(*family), |ui| {
                                for &(name, colour) in names {
                                    let (star, chosen) = entry(ui, name, colour);
                                    if star {
                                        fav_toggle = Some(name);
                                    }
                                    if chosen {
                                        act = Some(Action::Graph(GraphCmd::Add(name)));
                                        ui.close();
                                    }
                                }
                            });
                        }
                        ui.separator();
                        ui.weak(t("Tab in the graph: find a node by its name"));
                    }
                    if let Some(name) = fav_toggle {
                        if let Some(i) = self.prefs.node_favorites.iter().position(|f| f == name) {
                            self.prefs.node_favorites.remove(i);
                        } else {
                            self.prefs.node_favorites.push(name.to_string());
                        }
                        self.prefs.save();
                    }
                });
                crate::guide_ui::bar_menu_text(ui, crate::i18n::tc("menu", "Render"), |ui| {
                    if item(ui, t("Render selected Write"), &keys::menu_label(Act::RenderWrite)) {
                        act = Some(Action::Render);
                    }
                    ui.separator();
                    if writes.is_empty() {
                        ui.weak(t("No Write node in the scene"));
                    }
                    for (id, name) in &writes {
                        if ui.button(fill(t("Render {}"), &[name])).clicked() {
                            self.render_request = Some(*id);
                            ui.close();
                        }
                    }
                    // in another process: the interface stays free, and the render survives it
                    if !writes.is_empty() {
                        ui.separator();
                        for (id, name) in &writes {
                            if ui.button(fill(t("Render {} in the background"), &[name])).clicked() {
                                self.bg_render_request = Some(vec![*id]);
                                ui.close();
                            }
                        }
                        if crate::guide_ui::button(ui, "Render all Writes in the background").clicked() {
                            self.bg_render_request = Some(Vec::new());
                            ui.close();
                        }
                    }
                    ui.separator();
                    if crate::guide_ui::button(ui, "Renders panel").clicked() {
                        self.show_tab(crate::Tab::Renders);
                        ui.close();
                    }
                    if crate::guide_ui::button(ui, "Review score mixer…").clicked() {
                        match crate::score_mixer::Mixer::pick() {
                            Ok(mixer) => self.score_mixer = mixer,
                            Err(e) => self.message = format!("{e:#}"),
                        }
                        ui.close();
                    }
                    // to the render machines of a queue on shared storage (farm_ui.rs)
                    if crate::guide_ui::button(ui, "Send to farm…").clicked() {
                        let mut selected: Vec<usize> = self.graph_ui.selection.iter().copied().collect();
                        selected.extend(self.graph_ui.selected);
                        let last = self.prefs.farm_queue.clone();
                        self.farm.open_for(&mut self.engine, &selected, &last);
                        ui.close();
                    }
                });
                // Assistant (any model: Claude, OpenAI-compatible, Ollama local)
                crate::guide_ui::bar_menu(ui, "Assistant", |ui| {
                    if crate::guide_ui::button(ui, "Assistant panel").clicked() {
                        self.set_assistant_open(!self.assistant.prefs.panel_open);
                        ui.close();
                    }
                    if crate::guide_ui::button_enabled(ui, !self.assistant.busy(), "New conversation").clicked() {
                        self.assistant.new_conversation();
                        self.show_tab(crate::Tab::Assistant);
                        ui.close();
                    }
                    if crate::guide_ui::button(ui, "Connection…").clicked() {
                        self.assistant.show_settings = true;
                        self.show_tab(crate::Tab::Assistant);
                        ui.close();
                    }
                    ui.separator();
                    {
                        // what agents may do is the user's to decide: an agent never clicks these two boxes
                        let _user = crate::guide_ui::UserOnly::scope();
                        if crate::guide_ui::checkbox(ui, &mut self.assistant.prefs.live, "Let external agents drive the scene")
                            .on_hover_text(t("Any agent on this computer can then use the assistant's tools on the open scene (only this computer, with a key kept in your profile).\nMCP server: gear-comp.exe --mcp\nCommand line: gear-comp.exe --call <tool> \"{json}\"   (--call --list: the tools)"))
                            .changed()
                        {
                            self.assistant.prefs.save();
                        }
                        if crate::guide_ui::checkbox(ui, &mut self.assistant.prefs.python, "Let agents run Python scripts")
                            .on_hover_text(t("Agents (the assistant, external agents) may then run Python code in Gear Comp's script host with the run_python tool: it runs with your rights on this computer (files, network). Each run shows in the Assistant panel with its first line. Your own scripts (Scripts menu, Script Editor) do not need it."))
                            .changed()
                        {
                            self.assistant.prefs.save();
                        }
                    }
                    let p = &self.assistant.prefs;
                    let provider = crate::assistant::PROVIDERS.iter().find(|q| q.0 == p.provider).map_or(p.provider.as_str(), |q| q.1);
                    ui.weak(format!("{provider} · {}", p.model));
                    ui.weak(t("Only text and numbers are sent, never an image."));
                });
                // Scripts: Python menu entries, panels, the Script Editor (script_host.rs)
                self.scripts_menu(ui);
                self.addons_menu(ui);
                crate::guide_ui::bar_menu(ui, "Help", |ui| {
                    if item(ui, t("Keyboard shortcuts"), &keys::menu_label(Act::ShortcutList)) {
                        act = Some(Action::Shortcuts);
                    }
                    if item(ui, t("Send a report…"), "") {
                        self.beta.open_report();
                    }
                    if item(ui, t("About Gear Comp"), "") {
                        act = Some(Action::About);
                    }
                    if item(ui, t("Third-party licences"), "") {
                        act = Some(Action::Licenses);
                    }
                    ui.separator();
                    if item(ui, t("Open log folder"), "") {
                        let dir = adam_core::session_log::log_dir();
                        if !adam_core::platform::open_path(&dir) {
                            self.message = fill(t("Cannot open {}"), &[&dir.display()]);
                        }
                    }
                });
                let menus_end = ui.cursor().left();
                // right part, from the right end: the window's buttons, Assistant, theme, Customise,
                // the workspaces
                let mut max_button = egui::Rect::NOTHING;
                let right = ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    if !full_screen {
                        let (rect, _) = ui.allocate_exact_size(egui::vec2(3.0 * crate::titlebar::BUTTON_W, crate::titlebar::BAND), egui::Sense::hover());
                        max_button = crate::titlebar::buttons(ui, rect, pal.ink, pal.hover);
                    }
                    let open = self.assistant.prefs.panel_open;
                    let python = self.assistant.prefs.python;
                    let mut hover = t("Assistant: ask how to do something, or have it done").to_string();
                    if python {
                        hover = format!("{hover}\n{}", t(crate::assistant::PYTHON_RISK));
                    }
                    let r = assistant_pill(ui, open, self.assistant.busy(), python).on_hover_text(hover);
                    if r.clicked() {
                        self.set_assistant_open(!open);
                    }
                    let light = self.prefs.ui.theme == crate::gear_theme::Theme::Light;
                    if round_button(ui, "theme", false).on_hover_text(if light { t("Dark theme") } else { t("Light theme") }).clicked() {
                        self.prefs.ui.theme = if light { crate::gear_theme::Theme::Dark } else { crate::gear_theme::Theme::Light };
                        crate::theme::apply_ui(ui.ctx(), &self.prefs.ui);
                        self.prefs.save();
                    }
                    let on = self.dialogs.customize;
                    if round_button(ui, "personnaliser", on).on_hover_text(t("Customise the interface")).clicked() {
                        self.dialogs.customize = !on;
                    }
                    // the presets of the board; the others (Animation, Assistant, yours) in the Workspace menu
                    let mut ws = self.workspace.clone();
                    let opts = [("Compositing".to_string(), t("Compositing")), ("Photo".to_string(), t("Photo")), ("Node Graph".to_string(), t("Graph")), ("Review".to_string(), t("Review"))];
                    let opts: Vec<(String, &str)> = opts.iter().map(|(k, v)| (k.clone(), *v)).collect();
                    // 28 points in the band of 34
                    ui.spacing_mut().interact_size.y = 28.0;
                    if crate::theme::segmented(ui, &mut ws, &opts, false) {
                        self.ws_actions.push(crate::WsAction::Apply(ws));
                    }
                });
                let right_start = right.response.rect.left();
                // for Windows: the band drags the window where it is empty (the scene's name too),
                // the menus and the buttons are the app's, the maximise button opens the snap layouts
                let screen = ui.ctx().content_rect();
                let band = egui::Rect::from_min_max(egui::pos2(screen.left(), bar.top()), egui::pos2(screen.right(), bar.bottom()));
                let menus = egui::Rect::from_min_max(band.left_top(), egui::pos2(menus_end, band.bottom()));
                crate::titlebar::zones(ui.ctx(), !full_screen, band, &[menus, right.response.rect], max_button);
                // the scene's file in the middle, in mono (only if it fits between the two parts)
                let name = self.graph_path.as_ref().or(self.import_save_as.as_ref()).and_then(|p| p.file_name()).map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| t("untitled").to_string());
                let text = if self.modified() { format!("{name} · {}", t("modified")) } else { name };
                let galley = ui.painter().layout_no_wrap(text, egui::FontId::monospace(12.0), pal.ink_muted);
                let w = galley.size().x;
                let (l, r) = (menus_end + 16.0, right_start - 16.0);
                if r - l >= w {
                    let x = (bar.center().x - w * 0.5).clamp(l, r - w);
                    ui.painter().galley(egui::pos2(x, bar.center().y - galley.size().y * 0.5), galley, pal.ink_muted);
                }
            });
        });
        // menu keyboard shortcuts (not under the Save changes? question: Ctrl+N or Ctrl+O there
        // would replace the pending action)
        let ctx = root.ctx().clone();
        if !graph_ui::text_field_focused(&ctx) && self.dialogs.confirm.is_none() {
            let k = ctx.input(|i| {
                [
                    (Act::NewScene, Action::New),
                    (Act::OpenScene, Action::Open),
                    (Act::SaveVersion, Action::SaveNewVersion),
                    (Act::SaveAs, Action::SaveAs),
                    (Act::Save, Action::Save),
                    (Act::Import, Action::Import),
                    (Act::Settings, Action::Prefs),
                    (Act::Quit, Action::Quit),
                    (Act::RenderWrite, Action::Render),
                    (Act::ShortcutList, Action::Shortcuts),
                ]
                .into_iter()
                .find_map(|(key, a)| keys::pressed(i, key).then_some(a))
            });
            if act.is_none() {
                act = k;
            }
        }
        if let Some(a) = act {
            self.run(a, &ctx);
        }
    }

    fn run(&mut self, a: Action, ctx: &egui::Context) {
        match a {
            Action::New => self.ask(Pending::New, ctx),
            Action::Open => self.ask(Pending::Open, ctx),
            Action::OpenPath(p) => self.ask(Pending::OpenPath(p), ctx),
            Action::Quit => self.ask(Pending::Quit, ctx),
            Action::Save => {
                self.save_scene(false);
            }
            Action::SaveAs => {
                self.save_scene(true);
            }
            Action::SaveNewVersion => {
                self.save_new_version();
            }
            Action::Import => {
                if let Some(v) = rfd::FileDialog::new().set_title(t("Import images or sequence")).add_filter(t("Images and videos"), &crate::any_case(&crate::media_exts())).pick_files()
                {
                    self.graph_ui.cmd = Some(GraphCmd::Import(v));
                }
            }
            Action::Render => {
                let sel = self.graph_ui.selected.filter(|&s| matches!(self.engine.graph.get(s).map(|n| &n.kind), Some(NodeKind::Write { .. })));
                let first = self.engine.graph.ids().find(|&i| matches!(self.engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Write { .. })));
                match sel.or(first) {
                    Some(id) => self.render_request = Some(id),
                    None => self.message = t("No Write node in the scene").into(),
                }
            }
            Action::Prefs => self.open_prefs(),
            Action::Undo => self.undo_step(),
            Action::Redo => self.redo_step(),
            Action::Graph(GraphCmd::Paste) => {
                ctx.send_viewport_cmd(egui::ViewportCommand::RequestPaste);
                self.graph_ui.cmd = Some(GraphCmd::Paste);
            }
            Action::Graph(c) => self.graph_ui.cmd = Some(c),
            Action::Files(c) => self.graph_ui.files.request(c, ctx),
            Action::Fit => self.fit_pending = true,
            Action::Full => self.scale = 1.0,
            Action::Fill => self.viewer_zoom.pending = Some(crate::bookmarks::ZoomReq::Fill),
            Action::ZoomLock => self.toggle_zoom_lock(),
            Action::ZoomTo(z) => self.viewer_zoom.pending = Some(crate::bookmarks::ZoomReq::To(z)),
            Action::Shortcuts => self.dialogs.shortcuts = true,
            Action::Recompose => self.request_recompose(),
            Action::LightMix => {
                self.request_light_mix();
                ctx.request_repaint();
            }
            Action::About => self.dialogs.about = true,
            Action::Licenses => self.message = open_licenses(),
            Action::NewSession => self.new_session(),
            Action::CloseScene => self.ask(Pending::CloseScene, ctx),
            Action::ShowScene(k) => {
                if let Err(e) = self.activate_scene(k) {
                    self.message = e;
                }
            }
            Action::StepScene(d) => self.step_scene(d),
            Action::Pane(d) => self.jump_pane(ctx, d),
        }
    }

    /// Launches an action that replaces the scene: first asks whether to save (and, before
    /// quitting, tells about the background renders that go on without the interface).
    /// With several scenes open: a scene already open in another tab is shown rather than opened
    /// again; a scene opened or created while the current one has a file or changes goes into a
    /// new tab (Settings), with no question; quitting asks about each scene with changes in turn.
    pub(crate) fn ask(&mut self, p: Pending, ctx: &egui::Context) {
        if p.quits() && self.score_mixer.is_some() {
            return;
        }
        self.catch_up_snapshot();
        if let Pending::OpenPath(path) = &p {
            if let Some(k) = self.tab_of_path(path) {
                match self.activate_scene(k) {
                    Ok(()) => self.message = fill(t("{} is already open: shown"), &[&self.scene_name()]),
                    Err(e) => self.message = e,
                }
                return;
            }
        }
        if matches!(p, Pending::New | Pending::Open | Pending::OpenPath(_) | Pending::Import(_) | Pending::Restore(_)) && self.opens_in_new_tab() {
            self.scenes.open_in_new = true;
            self.proceed(p, ctx);
            self.scenes.open_in_new = false;
            return;
        }
        if p.quits() {
            // the first scene with changes is shown with its question
            self.scenes.quit_skip.clear();
            if let Some(k) = self.next_unsaved_scene() {
                if let Err(e) = self.activate_scene(k) {
                    self.message = e;
                }
            }
        }
        if self.modified() || (p.quits() && self.render_queue.active() > 0) || (matches!(p, Pending::Update) && self.render_run.is_some()) {
            self.dialogs.confirm = Some(p);
        } else {
            self.proceed(p, ctx);
        }
    }

    fn proceed(&mut self, p: Pending, ctx: &egui::Context) {
        // Adam Corpo: opening or creating a scene during a session would replace it for
        // everyone; we leave the session first (the shared scene stays on the server)
        #[cfg(feature = "corpo")]
        if self.corpo.active() && !p.quits() {
            self.corpo.leave();
            self.graph_ui.locked.clear();
            self.graph_ui.shot_tags.clear();
            self.message = t("Studio: session left (the shared scene stays on the server)").into();
        }
        match p {
            Pending::New => {
                if self.make_room() {
                    self.new_scene();
                }
            }
            Pending::Open => {
                let mut exts = adam_core::scene::EXTENSIONS.to_vec();
                exts.extend(["ron", "sam"]);
                let mut d = rfd::FileDialog::new().set_title(t("Open scene")).add_filter(t("Gear Comp scene"), &crate::any_case(&exts));
                // scenes of other software that a converter turns into Gear Comp scenes
                let other = crate::import_scene::extensions();
                if !other.is_empty() {
                    d = d.add_filter(t("Scene to convert"), &other);
                }
                if let Some(dir) = self.graph_path.as_ref().and_then(|p| p.parent()) {
                    d = d.set_directory(dir);
                }
                if let Some(p) = d.pick_file() {
                    if let Some(k) = self.tab_of_path(&p) {
                        // already open in another tab: shown
                        if let Err(e) = self.activate_scene(k) {
                            self.message = e;
                        }
                    } else if crate::import_scene::importer_for(&p).is_some() {
                        // into a new tab: the conversion's own question makes it when it opens
                        let new_tab = self.scenes.open_in_new;
                        self.import_start(p, !new_tab);
                    } else if self.make_room() {
                        self.open_scene(p);
                    }
                }
            }
            Pending::OpenPath(p) => {
                if self.make_room() {
                    self.open_scene(p);
                }
            }
            Pending::Import(p) => {
                if self.make_room() {
                    self.import_convert(p);
                }
            }
            Pending::Restore(o) => {
                if self.make_room() {
                    self.backup_restore(o);
                } else {
                    self.backup_offers.insert(0, o);
                }
            }
            Pending::CloseScene => self.close_active_scene(),
            Pending::Quit => {
                // the next scene with changes: its own question
                if let Some(k) = self.next_unsaved_scene() {
                    match self.activate_scene(k) {
                        Ok(()) => self.dialogs.confirm = Some(Pending::Quit),
                        Err(e) => self.message = e,
                    }
                    return;
                }
                self.dialogs.quitting = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            Pending::Update => {
                // the next scene with changes: its own question, as when quitting
                if let Some(k) = self.next_unsaved_scene() {
                    match self.activate_scene(k) {
                        Ok(()) => self.dialogs.confirm = Some(Pending::Update),
                        Err(e) => self.message = e,
                    }
                    return;
                }
                // started: the installer waits for this window to close; not started: the
                // notice says why and Gear Comp stays open
                if self.beta.start_installer() {
                    self.dialogs.quitting = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }
    }

    pub fn new_scene(&mut self) {
        // the scene being left was saved, or its changes given up at the save question
        self.backup_leave();
        self.engine.graph = adam_engine::Graph::default();
        self.engine.new_scene_session();
        self.engine.graph.fps = self.prefs.default_fps;
        self.graph_path = None;
        self.import_save_as = None;
        self.reset_history();
        self.graph_ui.selection.clear();
        self.graph_ui.selected = None;
        self.graph_ui.viewed = None;
        self.scripts.scene_replaced();
        self.message = t("New scene").into();
    }

    /// Opens a scene, from any route (startup file, menu, recent scenes, drop, agent): first the
    /// question about a backup newer than its file, if there is one (backup.rs), otherwise the
    /// file itself.
    pub fn open_scene(&mut self, p: PathBuf) {
        match crate::backup::offer_for_scene(&p, false) {
            Some(o) => self.backup_offers.push(o),
            None => {
                // another session's work in progress on this scene stays its own
                if let Some(who) = crate::backup::held_elsewhere(&p) {
                    let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.display().to_string());
                    self.message = fill(t("{} is also open elsewhere ({}). Its backup there is left untouched."), &[&name, &who]);
                }
                self.open_scene_file(p);
            }
        }
    }

    /// Opens a scene's file as it is: graph reading, then loading screen (files, layers) frame
    /// by frame (see opening.rs).
    pub(crate) fn open_scene_file(&mut self, p: PathBuf) {
        // a Gear Photo document: its graph opened untitled, offered to be saved as a .gcomp beside it
        if crate::sam::is_sam(&p) {
            match crate::sam::read(&p, &crate::sam::files_dir(&p)) {
                Ok(g) => {
                    self.import_open = Some((p.clone(), p.with_extension(adam_core::scene::EXT)));
                    self.open_graph(p, g, None);
                }
                Err(e) => {
                    self.message = fill(t("Cannot open {}: {}"), &[&p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), &e]);
                }
            }
            return;
        }
        match adam_engine::Graph::load(&p) {
            Ok(g) => self.open_graph(p, g, None),
            Err(e) => {
                self.message = fill(t("Cannot open {}: {}"), &[&p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), &crate::guide_ui::plain_error(&e.to_string())]);
                // out of Open Recent only when it is gone from a folder that answers: a share offline,
                // a file locked or being written, keeps its place (it was dropped on any failure)
                let gone = !p.exists() && p.parent().is_some_and(|d| d.is_dir());
                if gone {
                    let s = p.to_string_lossy().replace('\\', "/");
                    self.prefs.recent.retain(|r| !adam_engine::paths::same(r, &s));
                    self.prefs.save();
                }
            }
        }
    }

    /// The loading screen on the graph `g`, which becomes the scene `p` (`restore`: `g` comes
    /// from a backup of `p`, not from its file).
    pub(crate) fn open_graph(&mut self, p: PathBuf, g: adam_engine::Graph, restore: Option<crate::backup::Restore>) {
        self.graph_ui.selection.clear();
        self.graph_ui.selected = None;
        self.engine.guide = None;
        self.opening = Some(crate::opening::OpenJob::new(p, g, restore));
    }

    /// Saves the scene (`as_new`: asks for a new name). Returns false if cancelled or failed.
    pub fn save_scene(&mut self, as_new: bool) -> bool {
        let path = match (&self.graph_path, as_new) {
            (Some(p), false) => p.clone(),
            _ => {
                let name = self.scene_name();
                let suggested = adam_core::scene::scene_name(Path::new(&name)).with_extension(adam_core::scene::EXT);
                let mut d = rfd::FileDialog::new()
                    .set_title(t("Save scene"))
                    .add_filter(t("Gear Comp scene"), &crate::any_case(&adam_core::scene::EXTENSIONS))
                    .set_file_name(suggested.to_string_lossy());
                if let Some(dir) = self.graph_path.as_ref().or(self.import_save_as.as_ref()).and_then(|p| p.parent()) {
                    d = d.set_directory(dir);
                }
                let Some(chosen) = d.save_file() else { return false };
                match adam_core::scene::destination(&chosen) {
                    Ok(p) => p,
                    Err(there) => {
                        self.message = fill(t("{} already exists: not overwritten"), &[&there.display()]);
                        return false;
                    }
                }
            }
        };
        self.save_to(path)
    }

    /// Saves the scene as its next version beside it (`shot_v001.gcomp` → `shot_v002.gcomp`,
    /// see `adam_engine::paths::next_version`), never over an existing file. An untitled scene
    /// asks for a name. Returns false if cancelled or failed.
    pub fn save_new_version(&mut self) -> bool {
        let Some(cur) = self.graph_path.clone() else { return self.save_scene(true) };
        let next = adam_engine::paths::next_version(&cur);
        if let Some(there) = adam_core::scene::taken(&next) {
            self.message = fill(t("{} already exists: not overwritten"), &[&there.display()]);
            return false;
        }
        self.write_scene(next, true)
    }

    /// Writes the scene to `path`, which becomes the open scene (title, recent scenes). Refused
    /// when `path` is the file of a scene open in another tab: two tabs would then hold the same
    /// file, and the save of one would undo the other's.
    pub(crate) fn save_to(&mut self, path: PathBuf) -> bool {
        self.write_scene(path, false)
    }

    pub(crate) fn write_scene(&mut self, path: PathBuf, new_version: bool) -> bool {
        if self.tab_of_path(&path).is_some() {
            let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| path.display().to_string());
            self.message = fill(t("{} is open in another tab: not saved over it (save that tab, or choose another name)"), &[&name]);
            return false;
        }
        // changes not yet in the history (an agent's tools before its save, the wheel on a knob
        // then Ctrl+S) become their own undo step first: the snapshot below would absorb them
        self.catch_up_snapshot();
        // File placement can change relative paths. If publication fails,
        // keep the scene referring to the original files in the original folder.
        let frame = self.engine.graph.frame;
        let prior: Vec<_> = self.engine.graph.ids().filter_map(|i| {
            let kind = &self.engine.graph.get(i)?.kind;
            matches!(kind, NodeKind::Read { .. } | NodeKind::Matte(_) | NodeKind::AiCryptomatte(_)).then(|| (i, kind.clone()))
        }).collect();
        self.engine.resolve_reads(); // each Read keeps the path of its file
        // Matte nodes: their files beside the scene, read from its new folder from now on
        let mut matte_errors = crate::matte_ui::place_files(&mut self.engine, &path);
        matte_errors.extend(crate::aicrypto_ui::place_files(&mut self.engine, &path));
        let file_name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| path.display().to_string());
        let saved = if new_version { self.engine.graph.save_new(&path) } else { self.engine.graph.save(&path) };
        match saved {
            Ok(()) => {
                self.engine.scene_name = path.to_string_lossy().to_string();
                // the file now holds everything: the backups of the scene under its old name
                // (Save As, new version) and under this one would only be older than it
                self.backup_leave();
                crate::backup::remove(&crate::backup::path_for(Some(&path)));
                self.graph_path = Some(path.clone());
                self.import_save_as = None;
                self.snapshot = self.engine.graph.to_ron_string();
                self.saved_snapshot = self.snapshot.clone();
                self.backup.clean(&self.snapshot);
                self.prefs.push_recent(&path);
                self.scripts.emit("scene_saved", serde_json::json!({"path": path}));
                // the matte files' warning stays visible: it is part of the save's outcome
                self.message = if matte_errors.is_empty() {
                    fill(t("Scene saved: {}"), &[&file_name])
                } else {
                    fill(t("Scene saved: {}. Matte files not copied beside it: {}"), &[&file_name, &matte_errors.join(", ")])
                };
                true
            }
            Err(e) => {
                for (id, kind) in prior {
                    if let Some(n) = self.engine.graph.get_mut(id) {
                        n.kind = kind;
                    }
                }
                if self.engine.graph.frame != frame {
                    self.engine.set_frame(frame);
                }
                self.message = fill(t("Cannot save {}: {}"), &[&file_name, &crate::guide_ui::plain_error(&e.to_string())]);
                false
            }
        }
    }

    pub(crate) fn reset_history(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.snapshot = self.engine.graph.to_ron_string();
        self.saved_snapshot = self.snapshot.clone();
        // a scene as just opened or created needs no backup until it changes
        self.backup.clean(&self.snapshot);
    }

    /// An undo or redo about to put `g` in place: a tracking run whose node it changes stops
    /// first (the run follows tracks by their place in the node's list), and a camera solve whose
    /// CameraTracker it changes is dropped (its result would undo the undo). What was stopped, to
    /// be said.
    fn stop_runs_changed_by(&mut self, g: &adam_engine::Graph) -> Option<String> {
        let changed = |node: usize| crate::tracker_ui::run_node_changed(&self.engine.graph, g, node);
        let track = self.track_run.as_ref().is_some_and(|tr| changed(tr.run.node()));
        let solve = self.cam_solve.as_ref().is_some_and(|(target, _, _)| changed(target.node));
        let mut said = None;
        if track {
            // (a Measure node's analysis runs as a tracking does)
            let analysis = self.track_run.take().is_some_and(|tr| tr.run.is_analysis());
            said = Some(if analysis {
                t("Analysis stopped: an undo or redo changed the Measure node").to_string()
            } else {
                fill(t("Tracking stopped: {}"), &[&t("an undo or redo changed the tracker")])
            });
        }
        if solve {
            if let Some((_, _, Some(p))) = &self.cam_solve {
                p.cancel();
            }
            self.cam_solve = None;
            said = Some(t("Camera solve dropped: an undo or redo changed the tracker").to_string());
        }
        said
    }

    pub fn undo_step(&mut self) {
        // a change not yet in the history (the wheel on a knob, the assistant, a linked file read
        // again) is a step of its own first: otherwise the undo went back past it, and it was lost
        // (the redo brought back the scene as it was before it)
        self.catch_up_snapshot();
        if let Some(prev) = self.undo.pop() {
            let cur = std::mem::replace(&mut self.snapshot, prev.clone());
            self.redo.push(cur);
            let mut stopped = None;
            if let Ok(g) = adam_engine::Graph::from_snapshot(&prev) {
                stopped = self.stop_runs_changed_by(&g);
                // the current frame and view stay (otherwise undo goes back to the first frame)
                let f = self.engine.graph.frame;
                let view = self.engine.graph.view.clone();
                self.engine.graph = g;
                self.engine.graph.frame = f;
                self.engine.graph.view = view;
                self.engine.graph.apply_anim(f as f32);
                self.engine.resolve_reads();
                crate::anim_ui::invalidate();
            }
            self.message = fill(t("Undone ({} steps left)"), &[&self.undo.len()]);
            if let Some(s) = stopped {
                self.message = format!("{} · {s}", self.message);
            }
        }
    }

    pub fn redo_step(&mut self) {
        // a change not yet in the history is a step of its own, after which there is nothing to
        // redo (the redo put back a scene without it)
        self.catch_up_snapshot();
        if let Some(next) = self.redo.pop() {
            let cur = std::mem::replace(&mut self.snapshot, next.clone());
            self.undo.push(cur);
            let mut stopped = None;
            if let Ok(g) = adam_engine::Graph::from_snapshot(&next) {
                stopped = self.stop_runs_changed_by(&g);
                let f = self.engine.graph.frame;
                let view = self.engine.graph.view.clone();
                self.engine.graph = g;
                self.engine.graph.frame = f;
                self.engine.graph.view = view;
                self.engine.graph.apply_anim(f as f32);
                self.engine.resolve_reads();
                crate::anim_ui::invalidate();
            }
            self.message = t("Redone").into();
            if let Some(s) = stopped {
                self.message = format!("{} · {s}", self.message);
            }
        }
    }

    pub(crate) fn open_prefs(&mut self) {
        let p = self.prefs.clone();
        self.dialogs.usage = measure(&p);
        self.dialogs.node_usage = measure_nodes(&p);
        self.dialogs.mirrors = adam_engine::seq::mirror_listing();
        self.dialogs.prefs = Some(p);
    }

    /// Windows: preferences, shortcuts, about, confirmation; title; closing.
    pub fn dialogs(&mut self, ctx: &egui::Context) {
        // GEAR_COMP_SHOW_PREFS: preferences open at startup (test screenshots)
        if self.dialogs.title.is_empty() && std::env::var_os("GEAR_COMP_SHOW_PREFS").is_some() {
            self.open_prefs();
        }
        // GEAR_COMP_SHOW_BETA=about: the About window open at startup (test screenshots)
        if self.dialogs.title.is_empty() && std::env::var("GEAR_COMP_SHOW_BETA").is_ok_and(|v| v.contains("about")) {
            self.dialogs.about = true;
        }
        // title: scene name, * if modified
        let title = format!("Gear Comp — {}{}", self.scene_name(), if self.modified() { " *" } else { "" });
        if title != self.dialogs.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.dialogs.title = title;
        }
        if self.score_mixer.as_mut().is_some_and(|mixer| mixer.show(ctx)) {
            self.score_mixer = None;
        }
        if self.score_mixer.is_some() && ctx.input(|i| i.viewport().close_requested()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        } else {
            self.close_request(ctx);
        }
        self.confirm_dialog(ctx);
        // a backup a previous session left behind: restore it, or not (backup.rs)
        self.backup_dialog(ctx);
        self.prefs_window(ctx);
        self.customize_window(ctx);
        self.addons_ui.show(ctx);
        if self.dialogs.shortcuts {
            let mut open = true;
            crate::guide_ui::close_on_esc(ctx, &mut open);
            crate::guide_ui::floating(ctx, egui::Window::new(t("Keyboard shortcuts")).id(egui::Id::new("shortcuts")), [820.0, 600.0]).open(&mut open).collapsible(false).default_width(560.0).default_height(600.0).show(ctx, |ui| {
                crate::guide_ui::mark(ui.ctx(), ui.layer_id(), t("Keyboard shortcuts"), ui.max_rect());
                // a filter on the keys and on what they do: the list is some 150 lines long
                let filter_id = egui::Id::new("shortcuts_filter");
                let mut query = ui.data(|d| d.get_temp::<String>(filter_id)).unwrap_or_default();
                let width = ui.available_width();
                ui.add(egui::TextEdit::singleline(&mut query).hint_text(t("Filter: a key or an action…")).desired_width(width));
                ui.data_mut(|d| d.insert_temp(filter_id, query.clone()));
                let q = query.trim().to_lowercase();
                let matches = |k: &'static str, d: &'static str| q.is_empty() || t(k).to_lowercase().contains(&q) || t(d).to_lowercase().contains(&q);
                let pal = crate::gear_theme::look().pal;
                let mut any = false;
                egui::ScrollArea::vertical().max_height(560.0).auto_shrink([false, true]).show_gutter(ui, |ui| {
                    egui::Grid::new("keys").num_columns(2).spacing([24.0, 4.0]).striped(true).show(ui, |ui| {
                        for (i, (k, d)) in SHORTCUTS.iter().enumerate() {
                            if k.is_empty() {
                                // a group's title: only with a line of it shown, in bold on its own
                                // line so the groups stand out of the list
                                let shown = SHORTCUTS[i + 1..].iter().take_while(|(k, _)| !k.is_empty()).any(|(k, d)| matches(*k, *d));
                                if shown {
                                    ui.label(egui::RichText::new(t(*d)).family(crate::theme::bold_family()).color(pal.accent));
                                    ui.end_row();
                                }
                                continue;
                            }
                            if !matches(*k, *d) {
                                continue;
                            }
                            any = true;
                            ui.monospace(t(*k));
                            ui.label(t(*d));
                            ui.end_row();
                        }
                    });
                    if !any {
                        ui.weak(t("No shortcut matches."));
                    }
                });
            });
            self.dialogs.shortcuts = open;
        }
        if self.dialogs.about {
            let mut open = true;
            crate::guide_ui::close_on_esc(ctx, &mut open);
            crate::guide_ui::floating(ctx, egui::Window::new(t("About Gear Comp")).id(egui::Id::new("about")), [420.0, 320.0]).open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
                crate::guide_ui::mark(ui.ctx(), ui.layer_id(), t("About Gear Comp"), ui.max_rect());
                ui.heading("Gear Comp");
                ui.label(egui::RichText::new(fill(t("Version {}"), &[&crate::beta::VERSION])).size(20.0).strong());
                ui.label(t("Node-based compositor"));
                ui.label(fill(t("GPU: {} ({})"), &[&self.adapter, &self.backend]));
                ui.label(fill(t("RAM: {} GB"), &[&prefs::total_ram_gb()]));
                ui.separator();
                if ui.link(t("Third-party licences")).clicked() {
                    self.message = open_licenses();
                }
                // the credits the opening screen showed (it rarely shows now)
                for line in crate::splash::CREDITS {
                    ui.weak(t(line));
                }
                ui.separator();
                self.beta.about_ui(ui);
            });
            self.dialogs.about = open;
        }
        let (scene, gpu) = (self.scene_name(), format!("{} ({})", self.adapter, self.backend));
        self.beta.check_updates(self.prefs.check_updates);
        self.beta.frame(ctx, &scene, &gpu);
        if self.beta.take_update_request() {
            self.ask(Pending::Update, ctx);
        }
    }

    /// The window's close button: let through when nothing is at stake, held back for the
    /// question otherwise (changes not saved, a render in this window or in the background).
    pub fn close_request(&mut self, ctx: &egui::Context) {
        if !ctx.input(|i| i.viewport().close_requested()) || self.dialogs.quitting {
            return;
        }
        self.catch_up_snapshot();
        self.scenes.quit_skip.clear();
        let unsaved = self.next_unsaved_scene();
        if unsaved.is_some() || self.render_run.is_some() || self.render_queue.active() > 0 {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            // the first scene with changes is shown with its question
            if let Some(k) = unsaved {
                if let Err(e) = self.activate_scene(k) {
                    self.message = e;
                }
            }
            self.dialogs.confirm = Some(Pending::Quit);
        }
    }

    /// The question pending (save first? quit while rendering?) and what its answer starts.
    pub fn confirm_dialog(&mut self, ctx: &egui::Context) {
        if let Some(p) = self.dialogs.confirm.clone() {
            let mut choice = None;
            let modified = self.modified();
            // quitting during a render in this window: it stops with the window
            let rendering = p.quits() && self.render_run.is_some();
            // quitting with background renders: the running ones go on in their own process,
            // the waiting ones would have been started by this window
            let renders = if p.quits() { (self.render_queue.running(), self.render_queue.queued()) } else { (0, 0) };
            // the question names the scene, the body says what is at stake, the buttons sit at
            // the right in the usual order (the main action first, Cancel last); Enter takes
            // the main action, Esc cancels
            egui::Modal::new(egui::Id::new("confirm")).show(ctx, |ui| {
                ui.set_width(440.0);
                ui.add_space(4.0);
                ui.heading(if modified {
                    fill(t("Save changes to \"{}\"?"), &[&self.scene_name()])
                } else if rendering {
                    t("A render is running. Quit anyway?").to_string()
                } else if matches!(p, Pending::Update) {
                    t("Quit Gear Comp and install the update?").to_string()
                } else {
                    t("Quit Gear Comp?").to_string()
                });
                ui.add_space(8.0);
                if modified {
                    ui.label(t("The scene has changes that are not saved. If you don't save them, they are lost."));
                }
                // quitting with several scenes changed: each one is asked about in turn
                let others = if p.quits() { self.other_unsaved_names() } else { Vec::new() };
                if !others.is_empty() {
                    ui.add_space(4.0);
                    ui.label(fill(t("Other open scenes have unsaved changes too ({}): you will be asked about each."), &[&others.join(", ")]));
                }
                if rendering {
                    ui.label(t("The render in progress stops when Gear Comp closes."));
                }
                if renders.0 > 0 {
                    ui.label(fill(t("{} background render(s) in progress: they continue on their own after Gear Comp closes (the Renders panel will not show them again)."), &[&renders.0]));
                }
                if renders.1 > 0 {
                    ui.label(fill(t("{} render(s) waiting in the queue will not start."), &[&renders.1]));
                }
                ui.add_space(16.0);
                // the keys are consumed: the question's answer is all they do this frame
                let (enter, esc) = ui.input_mut(|i| (i.consume_key(egui::Modifiers::NONE, egui::Key::Enter), i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)));
                // in a row of its own: a right-to-left layout alone would centre the buttons in the whole screen height
                ui.horizontal(|ui| ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let plain = |ui: &mut egui::Ui, en: &'static str| crate::guide_ui::dialog_button(ui, en, false);
                    let main = |ui: &mut egui::Ui, en: &'static str| crate::guide_ui::dialog_button(ui, en, true);
                    if plain(ui, "Cancel") || esc {
                        choice = Some(2);
                    }
                    if modified {
                        if plain(ui, "Don't save") {
                            choice = Some(1);
                        }
                        if main(ui, "Save") || enter {
                            choice = Some(0);
                        }
                    } else if main(ui, "Quit") || enter {
                        choice = Some(1);
                    }
                }));
                ui.add_space(4.0);
            });
            match choice {
                Some(0) => {
                    self.dialogs.confirm = None;
                    if self.save_scene(false) {
                        self.proceed(p, ctx);
                    } else if let Pending::Restore(o) = p {
                        // not saved (an error, Save As given up): the backup is still there to offer
                        self.backup_offers.insert(0, o);
                    }
                }
                Some(1) => {
                    self.dialogs.confirm = None;
                    // quitting: this scene's changes given up, the next one asked about
                    if p.quits() && modified {
                        let id = self.scenes.active_id();
                        self.scenes.quit_skip.insert(id);
                    }
                    self.proceed(p, ctx);
                }

                Some(_) => {
                    self.dialogs.confirm = None;
                    // a restore given up at the question: the backup is still there to offer
                    if let Pending::Restore(o) = p {
                        self.backup_offers.insert(0, o);
                    }
                }
                None => {}
            }
        }
    }

    fn prefs_window(&mut self, ctx: &egui::Context) {
        let Some(mut p) = self.dialogs.prefs.take() else {
            return;
        };
        let ram_total = prefs::total_ram_gb().max(8);
        let (seq_used, disk_used, seq_free, disk_free, (seq_bad, disk_bad)) = self.dialogs.usage;
        let (ram_used, _) = adam_engine::seq::ram_usage();
        let mut open = true;
        crate::guide_ui::close_on_esc(ctx, &mut open);
        let mut close = false;
        let mut apply = false;
        let look_before = p.ui.clone();
        crate::guide_ui::floating(ctx, egui::Window::new(t("Settings")).id(egui::Id::new("settings")), [560.0, 860.0]).open(&mut open).collapsible(false).resizable(false).default_width(560.0).show(ctx, |ui| {
                crate::guide_ui::mark(ui.ctx(), ui.layer_id(), t("Settings"), ui.max_rect());
            // scrolling content: OK / Cancel / Apply stay visible at the bottom
            let max_h = (ctx.content_rect().height() - 160.0).max(240.0);
            egui::ScrollArea::vertical().max_height(max_h).auto_shrink([false, true]).show_gutter(ui, |ui| {
            let gb_slider = |ui: &mut egui::Ui, v: &mut u32, max: u32, label: &str, default: u32| {
                let r = ui.add(egui::Slider::new(v, 1..=max.max(2)).suffix(format!(" {}", t("GB"))).text(label));
                crate::slider_reset(r, ui, v, default);
            };
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "Language");
                // each language named in itself
                let current = crate::i18n::LANGS.iter().find(|(_, code, _)| *code == p.language).map_or("English", |l| l.2);
                crate::combo::show(ui, egui::ComboBox::from_id_salt("settings_language").selected_text(current), |ui| {
                    for (_, code, name) in crate::i18n::LANGS {
                        crate::combo::value(ui, &mut p.language, code.to_string(), name);
                    }
                });
            });
            crate::guide_ui::checkbox(ui, &mut p.check_updates, "Check for updates at startup")
                .on_hover_text(t("Once per launch, Gear Comp reads the list of its releases on the project's page, and tells you when a newer one is there. The request carries Gear Comp's version and nothing else about you or this computer. Off: no request is made."));
            crate::model_files::token_setting(ui);
            ui.separator();
            ui_look_settings(ui, &mut p.ui);
            ui.separator();
            ui.heading(t("Memory"));
            ui.label(fill(t("This machine: {} GB of RAM."), &[&ram_total]));
            gb_slider(ui, &mut p.ram_cache_gb, ram_total * 3 / 4, t("sequence frames in RAM"), crate::prefs::default_ram_gb());
            ui.weak(fill(
                t("Used: {} GB. About {} UHD frames of 22 layers (proxies), or {} beauty only."),
                &[&format!("{:.1}", ram_used as f64 / GB), &(p.ram_cache_gb as u64 * 1024 / 450), &(p.ram_cache_gb as u64 * 1024 / 17)],
            ));
            let r = ui.add(egui::Slider::new(&mut p.vram_mb, 1000..=crate::prefs::max_vram_mb()).suffix(format!(" {}", t("MB"))).step_by(500.0).text(t("GPU (tiles)")));
            crate::slider_reset(r, ui, &mut p.vram_mb, crate::prefs::default_vram_mb());
            ui.weak(t("GPU memory: applied the next time Gear Comp starts."));
            ui.checkbox(&mut p.use_cpu, t("Run on the processor instead of the graphics card"))
                .on_hover_text(t("For a machine without a usable graphics card: the same images, many times slower. Applied the next time Gear Comp starts."));
            ui.add_space(8.0);
            ui.separator();
            ui.heading(t("Dedicated cache drive"));
            ui.weak(t("An SSD reserved for Gear Comp (1 TB or more): sequence copies and proxies stay there, without"));
            ui.weak(t("evicting anything between sequences or loading the system drive. Choose its root:"));
            ui.horizontal(|ui| {
                if crate::guide_ui::button(ui, "Choose dedicated drive…").clicked() {
                    if let Some(d) = rfd::FileDialog::new().set_title(t("Gear Comp dedicated cache drive")).pick_folder() {
                        let root = d.to_string_lossy().replace('\\', "/").trim_end_matches('/').to_string();
                        p.seq_cache_dir = format!("{root}/adam-cache/seq");
                        p.disk_cache_dir = format!("{root}/adam-cache");
                        p.node_cache_dir = format!("{root}/adam-cache/nodes");
                        // free space of the chosen disk: we offer the largest part of it
                        if let Some(free) = prefs::free_disk_gb(&root) {
                            p.seq_cache_gb = (free * 45 / 100).max(10);
                            p.disk_cache_gb = (free * 45 / 100).max(10);
                        }
                        self.dialogs.usage = measure(&p);
                        self.dialogs.node_usage = measure_nodes(&p);
                    }
                }
                ui.weak(t("sets the folders below and their sizes"));
            });
            ui.add_space(8.0);
            ui.separator();
            ui.heading(t("Local sequence copy"));
            ui.weak(t("Frames read over the network are copied here, then always read from here."));
            dir_row(ui, &mut p.seq_cache_dir, "seqdir");
            if seq_bad {
                ui.colored_label(crate::theme::error(), t("This folder cannot be written: nothing is copied. Choose another one."));
            }
            gb_slider(ui, &mut p.seq_cache_gb, seq_free.map(|f| f + (seq_used as f64 / GB) as u32).unwrap_or(500), t("maximum size"), crate::prefs::Prefs::default().seq_cache_gb);
            ui.horizontal(|ui| {
                ui.weak(format!(
                    "{}{}",
                    fill(t("Used: {} GB"), &[&format!("{:.1}", seq_used as f64 / GB)]),
                    seq_free.map(|f| format!(" — {}", fill(t("{} GB free on drive"), &[&f]))).unwrap_or_default()
                ));
                if crate::guide_ui::button(ui, "Clear").clicked() {
                    adam_engine::seq::clear_mirror();
                    self.dialogs.usage = measure(&p);
                    self.dialogs.mirrors = adam_engine::seq::mirror_listing();
                }
            });
            // copied sequences: one row per sequence, deletable (old versions of a render)
            if !self.dialogs.mirrors.is_empty() {
                egui::CollapsingHeader::new(fill(t("Copied sequences ({})"), &[&self.dialogs.mirrors.len()])).id_salt("mirrors").show(ui, |ui| {
                    let mut remove = None;
                    egui::ScrollArea::vertical().max_height(180.0).show_gutter(ui, |ui| {
                        for m in &self.dialogs.mirrors {
                            ui.horizontal(|ui| {
                                if crate::guide_ui::small_button(ui, "Delete").clicked() {
                                    remove = Some(m.key.clone());
                                }
                                let gb = format!("{:.1}", m.bytes as f64 / GB);
                                let src = if m.source.is_empty() { m.key.clone() } else { m.source.clone() };
                                ui.label(fill(t("{} GB, {} frames — {}"), &[&gb, &m.files, &src]));
                            });
                        }
                    });
                    if let Some(k) = remove {
                        adam_engine::seq::remove_mirror(&k);
                        self.dialogs.mirrors = adam_engine::seq::mirror_listing();
                        self.dialogs.usage = measure(&p);
                    }
                });
            }
            ui.add_space(8.0);
            ui.separator();
            ui.heading(t("Layer disk cache"));
            ui.weak(t("Layers already decoded (compressed), to reopen a scene or sequence quickly."));
            dir_row(ui, &mut p.disk_cache_dir, "diskdir");
            if disk_bad {
                ui.colored_label(crate::theme::error(), t("This folder cannot be written: nothing is cached. Choose another one."));
            }
            gb_slider(ui, &mut p.disk_cache_gb, disk_free.map(|f| f + (disk_used as f64 / GB) as u32).unwrap_or(500), t("maximum size"), crate::prefs::Prefs::default().disk_cache_gb);
            ui.horizontal(|ui| {
                ui.weak(format!(
                    "{}{}",
                    fill(t("Used: {} GB"), &[&format!("{:.1}", disk_used as f64 / GB)]),
                    disk_free.map(|f| format!(" — {}", fill(t("{} GB free on drive"), &[&f]))).unwrap_or_default()
                ));
                if crate::guide_ui::button(ui, "Clear").clicked() {
                    adam_engine::DiskCache::new(PathBuf::from(&p.disk_cache_dir), 0).clear();
                    self.dialogs.usage = measure(&p);
                }
            });
            ui.add_space(8.0);
            ui.separator();
            ui.heading(t("DiskCache nodes"));
            ui.weak(t("Frames a DiskCache node stored, read back instead of computing what is above it again."));
            let (node_used, node_free, node_bad) = self.dialogs.node_usage;
            dir_row(ui, &mut p.node_cache_dir, "nodedir");
            if node_bad {
                ui.colored_label(crate::theme::error(), t("This folder cannot be written: nothing is cached. Choose another one."));
            }
            gb_slider(ui, &mut p.node_cache_gb, node_free.map(|f| f + (node_used as f64 / GB) as u32).unwrap_or(500), t("maximum size"), crate::prefs::Prefs::default().node_cache_gb);
            ui.horizontal(|ui| {
                ui.weak(format!(
                    "{}{}",
                    fill(t("Used: {} GB"), &[&format!("{:.1}", node_used as f64 / GB)]),
                    node_free.map(|f| format!(" — {}", fill(t("{} GB free on drive"), &[&f]))).unwrap_or_default()
                ));
                if crate::guide_ui::button(ui, "Clear cache").on_hover_text(t("Removes every frame the DiskCache nodes stored in this folder (they are computed again when needed).")).clicked() {
                    self.engine.node_cache_flush();
                    adam_engine::node_cache::clear(std::path::Path::new(&p.node_cache_dir));
                    self.engine.node_cache_forget();
                    self.dialogs.node_usage = measure_nodes(&p);
                }
            });
            ui.weak(fill(
                t("These caches always leave {} GB free on their drive, and what nobody used for {} days is removed at startup."),
                &[&(adam_engine::CACHE_KEEP_FREE >> 30), &adam_engine::CACHE_UNUSED_DAYS],
            ));
            ui.add_space(8.0);
            ui.separator();
            // graph appearance: immediate preview while adjusting
            egui::CollapsingHeader::new(egui::RichText::new(t("Node Graph appearance")).heading()).default_open(false).show(ui, |ui| {
                let g = &mut p.graph;
                let gd = crate::prefs::GraphStyle::default();
                let color = |ui: &mut egui::Ui, c: &mut [u8; 3], label: &str| {
                    ui.horizontal(|ui| {
                        ui.color_edit_button_srgb(c);
                        ui.label(label);
                    });
                };
                egui::Grid::new("graph_style").num_columns(2).spacing([24.0, 6.0]).show(ui, |ui| {
                    ui.vertical(|ui| {
                        ui.label(egui::RichText::new(t("Wires")).strong());
                        crate::slider_reset(ui.add(egui::Slider::new(&mut g.wire_width, 0.5..=6.0).text(t("thickness"))), ui, &mut g.wire_width, gd.wire_width);
                        crate::slider_reset(ui.add(egui::Slider::new(&mut g.arrow_size, 3.0..=40.0).text(t("arrows"))), ui, &mut g.arrow_size, gd.arrow_size);
                        color(ui, &mut g.wire_color, t("colour"));
                        color(ui, &mut g.wire_selected, t("selected"));
                    });
                    ui.vertical(|ui| {
                        ui.label(egui::RichText::new(t("Nodes")).strong());
                        crate::slider_reset(ui.add(egui::Slider::new(&mut g.node_round, 0.0..=20.0).text(t("rounded corners (0: rectangle)"))), ui, &mut g.node_round, gd.node_round);
                        crate::slider_reset(ui.add(egui::Slider::new(&mut g.border_width, 0.0..=4.0).text(t("outline"))), ui, &mut g.border_width, gd.border_width);
                        color(ui, &mut g.border_color, t("outline colour"));
                        color(ui, &mut g.selected_color, t("selection colour"));
                    });
                    ui.end_row();
                    ui.vertical(|ui| {
                        ui.label(egui::RichText::new(t("Text")).strong());
                        crate::slider_reset(ui.add(egui::Slider::new(&mut g.text_size, 8.0..=24.0).text(t("size"))), ui, &mut g.text_size, gd.text_size);
                        color(ui, &mut g.text_color, t("colour"));
                    });
                    ui.vertical(|ui| {
                        ui.label(egui::RichText::new(t("Graph")).strong());
                        crate::slider_reset(ui.add(egui::Slider::new(&mut g.pin_scale, 0.5..=2.0).text(t("connection points"))), ui, &mut g.pin_scale, gd.pin_scale);
                        crate::slider_reset(ui.add(egui::Slider::new(&mut g.snap_strength, 0.0..=40.0).text(t("grid magnetism (0: off)"))), ui, &mut g.snap_strength, gd.snap_strength);
                        crate::guide_ui::label(ui, "Wire pulled near the edge: the graph scrolls");
                        crate::slider_reset(ui.add(egui::Slider::new(&mut g.autopan_edge, 0.0..=200.0).suffix(" px").text(t("edge zone (0: off)"))), ui, &mut g.autopan_edge, gd.autopan_edge);
                        crate::slider_reset(ui.add(egui::Slider::new(&mut g.autopan_speed, 100.0..=3000.0).suffix(" px/s").text(t("scroll speed"))), ui, &mut g.autopan_speed, gd.autopan_speed);
                        crate::slider_reset(ui.add(egui::Slider::new(&mut g.autopan_arm, 0.0..=300.0).suffix(" px").text(t("distance before it starts"))), ui, &mut g.autopan_arm, gd.autopan_arm)
                            .on_hover_text(t("How far the mouse must move from where the wire was grabbed before the graph can scroll"));
                        crate::guide_ui::checkbox(ui, &mut g.overview, "overview at the bottom right")
                            .on_hover_text(t("Miniature of the whole graph when nodes are off screen: click or drag in it to move around"));
                        crate::guide_ui::checkbox(ui, &mut g.double_click_views, "double-click on a node shows it in the viewer")
                            .on_hover_text(t("Off: a double-click only selects and frames the node, like F; the viewer's inputs change only with 1 to 4"));
                        color(ui, &mut g.background, t("background"));
                    });
                    ui.end_row();
                });
                if crate::guide_ui::button(ui, "Original appearance").clicked() {
                    *g = crate::prefs::GraphStyle::default();
                }
            });
            ui.separator();
            // shortcuts: every action's key by context, and one key per node to create
            egui::CollapsingHeader::new(egui::RichText::new(t("Keyboard shortcuts")).heading()).default_open(false).show(ui, |ui| {
                use crate::shortcuts::{capture, Context, Holder, Keymap, Who, ACTIONS, WAIT_ID};
                // an action's key field waits under its id behind this tag; a node's under its name
                const ACT_TAG: &str = "action:";
                let wait_id = egui::Id::new(WAIT_ID);
                let msg_id = egui::Id::new("shortcut_msg");
                let waiting = ui.data(|d| d.get_temp::<String>(wait_id));
                if let Some(name) = &waiting {
                    if let Some(got) = capture(ui) {
                        if let Some(c) = got {
                            let km = Keymap::from_map(&p.shortcut_keys);
                            let text = c.text();
                            let def = name.strip_prefix(ACT_TAG).and_then(|id| ACTIONS.iter().find(|a| a.id == id));
                            // a node key taken from another node moves to this one (a key creates
                            // only one node); taken by an action, or an action's key taken by
                            // anything where it is read: refused, naming the holder
                            let held = match def {
                                Some(def) => km.clash(&p.node_keys, Who::Act(def.act), c),
                                None => km.clash(&Default::default(), Who::Node(name), c),
                            };
                            let msg = match held {
                                Some(Holder::Act(a)) => Some(fill(t("{} is already used by “{}” ({})"), &[&c.label(), &t(a.def().label), &t(a.def().ctx[0].name())])),
                                Some(Holder::Node(n)) => Some(fill(t("{} already creates the node {}"), &[&c.label(), &t_dyn(&n)])),
                                None => {
                                    match def {
                                        // its default key again: nothing of the user's to keep
                                        Some(def) if def.keys == [text.as_str()] => {
                                            p.shortcut_keys.remove(def.id);
                                        }
                                        Some(def) => {
                                            p.shortcut_keys.insert(def.id.to_string(), text);
                                        }
                                        None => {
                                            p.node_keys.retain(|_, k| *k != text);
                                            p.node_keys.insert(name.clone(), text);
                                        }
                                    }
                                    None
                                }
                            };
                            ui.data_mut(|d| {
                                if let Some(m) = msg {
                                    d.insert_temp(msg_id, m);
                                } else {
                                    d.remove::<String>(msg_id);
                                }
                            });
                        }
                        ui.data_mut(|d| d.remove::<String>(wait_id));
                    }
                }
                ui.weak(t("Click a key field, then press the key (with Ctrl / Shift / Alt if wanted). Esc: cancel."));
                if let Some(msg) = ui.data(|d| d.get_temp::<String>(msg_id)) {
                    ui.colored_label(crate::theme::warn(), msg);
                }
                ui.add_space(4.0);
                ui.label(egui::RichText::new(t("Gear Comp's shortcuts")).strong());
                let km = Keymap::from_map(&p.shortcut_keys);
                egui::ScrollArea::vertical().id_salt("action_keys").max_height(320.0).show_gutter(ui, |ui| {
                    for cx in Context::ALL {
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new(t(cx.name())).italics());
                        egui::Grid::new(("action_keys_grid", cx.name())).num_columns(3).spacing([16.0, 4.0]).striped(true).show(ui, |ui| {
                            for def in ACTIONS.iter().filter(|d| d.ctx[0] == cx) {
                                ui.label(t(def.label));
                                let tag = format!("{ACT_TAG}{}", def.id);
                                if def.fixed {
                                    ui.add(egui::Button::new(km.label(def.act)).min_size(egui::vec2(110.0, 0.0)).frame(false)).on_hover_text(t("This key cannot be changed"));
                                } else {
                                    let label = if waiting.as_deref() == Some(tag.as_str()) { t("press a key…").to_string() } else { km.label(def.act) };
                                    if ui.add(egui::Button::new(label).min_size(egui::vec2(110.0, 0.0))).clicked() {
                                        ui.data_mut(|d| d.insert_temp(wait_id, tag));
                                    }
                                }
                                if km.is_set(def.act) {
                                    let default = def.keys.iter().filter_map(|k| crate::shortcuts::Combo::parse(k)).map(|c| c.label()).collect::<Vec<_>>().join(" / ");
                                    if ui.small_button("↺").on_hover_text(fill(t("Back to the default key ({})"), &[&default])).clicked() {
                                        p.shortcut_keys.remove(def.id);
                                    }
                                } else {
                                    ui.label("");
                                }
                                ui.end_row();
                            }
                        });
                    }
                });
                if crate::guide_ui::button(ui, "Every key back to its default").clicked() {
                    p.shortcut_keys.clear();
                    ui.data_mut(|d| d.remove::<String>(msg_id));
                }
                ui.add_space(6.0);
                ui.label(egui::RichText::new(t("Create a node")).strong());
                // the Shift / Ctrl variants of these keys are a rule (graph_layout_ui::key_variant), not keys of their own
                ui.weak(t("A node's key with Shift added: the node as a new branch of the selected one; with Ctrl added: the node in place of the selected one (unless that combination is a shortcut already)."));
                egui::ScrollArea::vertical().id_salt("node_keys").max_height(220.0).show_gutter(ui, |ui| {
                    egui::Grid::new("node_keys_grid").num_columns(3).spacing([16.0, 4.0]).striped(true).show(ui, |ui| {
                        for name in crate::graph_ui::catalog_names(&self.engine) {
                            ui.label(t(name));
                            let cur = p.node_keys.get(name).cloned();
                            let shown = cur.as_deref().map(|k| crate::shortcuts::Combo::parse(k).map_or_else(|| k.to_string(), |c| c.label()));
                            let label = if waiting.as_deref() == Some(name) { t("press a key…").to_string() } else { shown.unwrap_or_else(|| "—".into()) };
                            if ui.add(egui::Button::new(label).min_size(egui::vec2(90.0, 0.0))).clicked() {
                                ui.data_mut(|d| d.insert_temp(wait_id, name.to_string()));
                            }
                            if cur.is_some() && ui.small_button("✕").on_hover_text(t("remove the shortcut")).clicked() {
                                p.node_keys.remove(name);
                            }
                            ui.end_row();
                        }
                    });
                });
                if crate::guide_ui::button(ui, "Default shortcuts").clicked() {
                    p.node_keys = crate::prefs::Prefs::default().node_keys;
                }
            });
            ui.separator();
            ui.heading(t("Viewer"));
            crate::guide_ui::checkbox(ui, &mut p.viewer_info, "info bar at the bottom right (pixel position and values)");
            crate::guide_ui::checkbox(ui, &mut p.proxy_enabled, "proxy (1/2, 1/4, 1/8 in the viewer bar, Ctrl+P)");
            crate::viewers::broadcast_setting(ui, &mut p.broadcast_screen);
            ui.separator();
            ui.heading(t("Scenes"));
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "Opening a scene while one with a file or changes is open:");
            });
            if crate::theme::radio(ui, p.open_in_tab, t("opens it in a new tab")).clicked() {
                p.open_in_tab = true;
            }
            if crate::theme::radio(ui, !p.open_in_tab, t("replaces the current scene (after the save question)")).clicked() {
                p.open_in_tab = false;
            }
            ui.separator();
            ui.heading(t("Playback"));
            crate::guide_ui::checkbox(ui, &mut p.fill_cache_paused, "fill the cache with the whole clip while paused (stops as soon as you do something)");
            crate::combo::show(ui, egui::ComboBox::from_label(t("frame rate of new scenes")).selected_text(fill(t("{} fps"), &[&p.default_fps])), |ui| {
                for f in crate::timeline::FPS_CHOICES {
                    crate::combo::value(ui, &mut p.default_fps, f, fill(t("{} fps"), &[&f]));
                }
            });
            // share table of scene paths (adam_engine::paths)
            ui.separator();
            ui.heading(t("Paths"));
            ui.weak(t("Shared drives named differently on other systems, one per line: Windows=Linux (X:/=/mnt/share/)."));
            ui.weak(t("Each line opens the side that does not exist on this computer as the side that does. Empty: the studio's default, if any."));
            ui.add(egui::TextEdit::multiline(&mut p.path_map).id_salt("pathmap").desired_rows(3).desired_width(f32::INFINITY).hint_text(adam_engine::paths::DEFAULT_MAP));
            if std::env::var_os("GEAR_COMP_PATH_MAP").is_some() {
                ui.weak(t("GEAR_COMP_PATH_MAP is set: its entries come first."));
            }
            // network machines a scene may reach (adam_engine::paths::trusted_hosts)
            ui.add_space(6.0);
            ui.weak(t("Trusted network machines, besides those of the table (names or addresses, one per line). A scene path to any other machine is not opened: a scene from outside could otherwise send your name or your Windows credentials to it."));
            ui.add(egui::TextEdit::multiline(&mut p.trusted_hosts).id_salt("trustedhosts").desired_rows(2).desired_width(f32::INFINITY).hint_text("nas01"));
            if std::env::var_os("GEAR_COMP_TRUSTED_HOSTS").is_some() {
                ui.weak(t("GEAR_COMP_TRUSTED_HOSTS is set: its machines are trusted too."));
            }
            });
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                if crate::guide_ui::button(ui, "Restore defaults").clicked() {
                    let recent = std::mem::take(&mut p.recent);
                    p = Prefs { recent, ..Prefs::default() };
                }
                // OK, Cancel, Apply from left to right (laid out from the right)
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if crate::guide_ui::button(ui, "Apply").clicked() {
                        apply = true;
                    }
                    if crate::guide_ui::button(ui, "Cancel").clicked() {
                        close = true;
                    }
                    if crate::guide_ui::button(ui, "OK").clicked() {
                        apply = true;
                        close = true;
                    }
                });
            });
        });
        // the interface look follows its settings at once; closed without applying, it goes back
        if p.ui != look_before {
            crate::theme::apply_ui(ctx, &p.ui);
        }
        if (close || !open) && !apply && p.ui != self.prefs.ui {
            crate::theme::apply_ui(ctx, &self.prefs.ui);
        }
        if apply {
            p.recent = self.prefs.recent.clone();
            p.save();
            p.apply_live();
            // another share table: the scene's files are looked for again
            if p.path_map != self.prefs.path_map || p.trusted_hosts != self.prefs.trusted_hosts {
                self.engine.resolve_reads();
            }
            if p.language != self.prefs.language {
                crate::i18n::set_language(&p.language);
                // the Chinese or Japanese forms of the characters the two scripts share
                crate::theme::install_fonts(ctx);
            }
            if p.use_cpu != self.prefs.use_cpu {
                self.message = t("Settings saved. Gear Comp changes between the processor and the graphics card at the next start").into();
            } else if p.vram_mb != self.prefs.vram_mb {
                self.message = t("Settings saved. The graphics card memory change applies at the next start").into();
            } else {
                self.message = t("Settings saved").into();
            }
            self.prefs = p.clone();
            self.dialogs.usage = measure(&p);
        }
        if open && !close {
            self.dialogs.prefs = Some(p);
        }
    }
}

/// The interface look: the colours and the shape of "Customise the interface", the same rows
/// (Gear Photo's Settings show them too). Each change shows at once (the Settings window applies
/// it live).
fn ui_look_settings(ui: &mut egui::Ui, u: &mut crate::gear_theme::UiPrefs) {
    ui.heading(t("Interface"));
    ui.scope(|ui| {
        // the window's width, the label column on the left
        ui.set_max_width(368.0);
        ui.spacing_mut().item_spacing.y = 12.0;
        crate::App::look_rows(ui, u);
    });
    if crate::guide_ui::button(ui, "Default look").clicked() {
        *u = crate::gear_theme::UiPrefs::default();
    }
}

fn dir_row(ui: &mut egui::Ui, dir: &mut String, id: &str) {
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "folder");
        ui.add(egui::TextEdit::singleline(dir).id_salt(id).desired_width(340.0));
        if crate::guide_ui::button(ui, "Browse…").clicked() {
            if let Some(d) = rfd::FileDialog::new().set_directory(dir.as_str()).pick_folder() {
                *dir = d.to_string_lossy().replace('\\', "/");
            }
        }
    });
}

fn measure(p: &Prefs) -> (u64, u64, Option<u32>, Option<u32>, (bool, bool)) {
    let (seq_ok, disk_ok) = prefs::caches_writable(p);
    (
        adam_engine::seq::copies_size(std::path::Path::new(&p.seq_cache_dir)),
        adam_engine::DiskCache::new(PathBuf::from(&p.disk_cache_dir), 0).usage(),
        prefs::free_disk_gb(&p.seq_cache_dir),
        prefs::free_disk_gb(&p.disk_cache_dir),
        (!seq_ok, !disk_ok),
    )
}

/// The DiskCache nodes' folder: bytes used, GB free on its drive, whether it cannot be written.
fn measure_nodes(p: &Prefs) -> (u64, Option<u32>, bool) {
    let d = std::path::Path::new(&p.node_cache_dir);
    (adam_engine::node_cache::usage(d), prefs::free_disk_gb(&p.node_cache_dir), !adam_core::platform::dir_writable(d))
}

/// Third-party component licenses (tools/notices/build_notices.py), embedded in the exe: written
/// to the temp folder then opened in the browser. Returns the status bar message.
fn open_licenses() -> String {
    const NOTICES: &str = include_str!("../../../THIRD-PARTY-NOTICES.html");
    let path = std::env::temp_dir().join("adam-third-party-licences.html");
    match std::fs::write(&path, NOTICES) {
        Ok(()) => {
            adam_core::platform::open_path(&path);
            t("Third-party licences opened in the browser.").to_string()
        }
        Err(e) => fill(t("Cannot write {}: {}"), &[&path.display().to_string(), &e.to_string()]),
    }
}

/// Help: shortcuts (an empty line = section title).
const SHORTCUTS: &[(&str, &str)] = &[
    ("", "File"),
    ("Ctrl+N", "new scene"),
    ("Ctrl+Shift+N", "new session: another Gear Comp with an empty scene"),
    ("Ctrl+O", "open a scene"),
    ("Ctrl+W", "close the scene (its tab)"),
    ("Ctrl+T", "next scene tab, going round"),
    ("Ctrl+PageDown / Ctrl+PageUp", "next / previous scene tab"),
    ("Ctrl+Alt+` / Ctrl+Alt+Shift+`", "keyboard to the next / previous panel"),
    ("Space held", "the right-click menu of the panel under the mouse"),
    ("Ctrl+S / Ctrl+Shift+S", "save / save as"),
    ("Ctrl+Alt+S", "save a new version (_v001 → _v002)"),
    ("Ctrl+I", "import images or a sequence (or drag and drop)"),
    ("Ctrl+,", "settings"),
    ("F7", "render the selected Write"),
    ("", "Graph"),
    ("Tab", "search and create a node"),
    ("Ctrl+F", "find a node by name, label or type (Enter / Shift+Enter: next / previous, Esc: close)"),
    ("Alt+A", "team base tree (Recompose) under the selected Read"),
    ("Alt+L", "Light Mixer under the selected Read (\\ over the viewer: compare)"),
    ("Ctrl+C / X / V", "copy / cut / paste nodes"),
    ("Del", "delete the selected nodes"),
    ("Ctrl+A", "select all"),
    ("Ctrl+Z / Ctrl+Y", "undo / redo"),
    ("1 to 4", "connect the node to a viewer input"),
    ("Numpad 1 to 4, twice", "go to the input's node in the graph"),
    ("Y (tap) / Alt+Y", "connect the last clicked node into the other selected ones (Shift: replace their main input)"),
    ("Y + drag", "cut wires"),
    ("L", "auto-place the selected nodes (graph)"),
    ("U", "splay onto the last selected node"),
    ("Shift+U", "splay onto the first selected node"),
    ("Alt+U", "splay onto the last selected node's A input"),
    ("Alt+Shift+U", "splay onto the first selected node's A input"),
    ("Alt+Shift+Y", "connect backward onto the A input"),
    ("Shift+X", "swap the A and B inputs"),
    ("Ctrl+↑", "move the node up its branch"),
    ("Ctrl+↓", "move the node down its branch"),
    ("Alt+B", "duplicate as a new branch"),
    ("Shift / Ctrl + a node's key", "the node as a new branch of the selected one / in its place (Tab list: Shift+Enter / Ctrl+Enter)"),
    ("Ctrl+click on a wire", "Dot"),
    ("Shift+drag on a wire's arrow", "a copy of the wire: the same node into the input it is dropped on"),
    ("D / T / Alt+H", "bypass / thumbnail / hide inputs"),
    ("F / middle click", "frame selection / frame all"),
    ("Ctrl+Shift+B", "bookmark the selected nodes (again: take the bookmark off)"),
    ("J", "go to a bookmarked node (list with a search field)"),
    ("Ctrl+F7 … F10", "save the graph location in the scene"),
    ("Shift+F7 … F10", "go back to a saved graph location"),
    ("Ctrl+1 … 9", "zoom in to 100 % … 900 % (graph and viewer)"),
    ("Alt+1 … 9, 0", "zoom out to 100 % … 1/9, 1/10 (graph and viewer)"),
    ("! on a node", "something is wrong with it (red: error, amber: warning); the reason under the mouse, and first in Properties"),
    ("", "Viewer"),
    ("F / middle click", "fit to view"),
    ("H / middle double-click", "100%"),
    ("Shift+H", "fill the viewer with the image (cut on one side)"),
    ("Alt+Z", "lock the zoom: a new image or scene keeps it"),
    ("A", "alpha / RGB"),
    ("Shift+W", "A/B compare on / off (wipe, side by side, difference, blend: viewer bar)"),
    ("C", "Compare versions on / off: wipe against the previous version of the Read (mouse over the viewer)"),
    ("Enter", "swap A and B of the comparison"),
    ("Shift+↑ / ↓", "the previous / next B of the comparison"),
    ("Alt+M", "matte overlay: a channel (alpha by default) tints the image (settings: Shift+S)"),
    ("Shift+S", "viewer settings"),
    ("Q", "hide / show the overlays and handles"),
    ("Alt+↑ / ↓", "hide / show the viewer bar / the info bar"),
    ("Alt+P", "input process: the image through a node chosen in the viewer settings"),
    ("Ctrl+Shift+P", "pixel aspect: anamorphic images stretched or squeezed"),
    ("Ctrl+Shift+drag", "average, minimum and maximum of a region"),
    ("Ctrl+right click", "clear the sampled region"),
    ("; / '", "previous / next view of the scene (mouse over the viewer)"),
    ("right click", "viewer background"),
    ("", "Timeline"),
    ("Space", "play / pause"),
    ("J / K / L", "reverse / stop / forward"),
    ("← / →", "previous / next frame"),
    ("Shift+← / →", "skip frames back / on (10, viewer settings)"),
    ("Numpad ← / →", "nudge one frame back / on (Num Lock off)"),
    ("Shift+numpad ← / →", "nudge back / on by the skipped frames (Num Lock off)"),
    ("Ctrl+← / →", "half-way to the in / out point"),
    ("Home / End", "first / last frame"),
    ("I / O / Alt+X", "in / out / clear"),
    ("Alt+I / Alt+O", "clear the in point only / the out point only"),
    ("wheel / middle drag", "zoom the timeline (Shift+wheel: slide it; middle or right click: whole range / zoomed part)"),
    ("", "Brush and Roto"),
    ("B / E / X", "brush / eraser / invert"),
    ("[ / ]", "size (Shift: hardness)"),
    ("1 … 0", "opacity"),
    ("Z / E (Roto)", "curve / feather"),
];

/// The Assistant's button at the right end of the top bar (Gear): a 28 px pill, "Assistant" in
/// bold and its icon; in the accent while its panel is open; the icon pulses while it answers.
/// Registered for the guide under "Assistant bubble". `python`: the user lets agents run
/// Python (Assistant menu); the pill then carries a warning sign.
fn assistant_pill(ui: &mut egui::Ui, open: bool, busy: bool, python: bool) -> egui::Response {
    let pal = crate::gear_theme::look().pal;
    let ink = if open { pal.on_accent } else { pal.ink };
    let galley = ui.painter().layout_no_wrap(t("Assistant").to_string(), egui::FontId::new(13.0, crate::theme::bold_family()), ink);
    let w = 14.0 + galley.size().x + 8.0 + 16.0 + 12.0;
    let (rect, r) = ui.allocate_exact_size(egui::vec2(w, 28.0), egui::Sense::click());
    crate::guide_ui::mark_response(ui, "Assistant bubble", &r);
    let fill = if open { pal.accent } else if r.hovered() { pal.raised } else { pal.sunken };
    let p = ui.painter();
    p.rect_filled(rect, 14.0, fill);
    p.galley(egui::pos2(rect.left() + 14.0, rect.center().y - galley.size().y * 0.5), galley, ink);
    let a = if busy { 0.35 + 0.65 * ((ui.input(|i| i.time) * 5.0).sin() * 0.5 + 0.5) as f32 } else { 1.0 };
    let icon = egui::Rect::from_center_size(egui::pos2(rect.right() - 12.0 - 8.0, rect.center().y), egui::vec2(16.0, 16.0));
    crate::icons::paint(p, icon, "assistant", ink.gamma_multiply(a), ink);
    if busy {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(60));
    }
    if python {
        // a small warn-coloured dot on the icon's top-right, ringed in the pill's own colour so it reads
        // as a badge of the icon (its hover text: the call site)
        let c = egui::pos2(icon.right() - 1.0, icon.top() + 1.0);
        p.circle_filled(c, 4.5, fill);
        p.circle_filled(c, 3.0, pal.warn);
    }
    r.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A button of the top bar (Gear): a pill 34 wide, 28 high in the band of 34, its icon on
/// `sunken`, in the accent while `on`.
fn round_button(ui: &mut egui::Ui, icon: &str, on: bool) -> egui::Response {
    let pal = crate::gear_theme::look().pal;
    let (rect, r) = ui.allocate_exact_size(egui::vec2(34.0, 28.0), egui::Sense::click());
    let fill = if on { pal.accent } else if r.hovered() { pal.raised } else { pal.sunken };
    ui.painter().rect_filled(rect, 14.0, fill);
    crate::icons::paint(ui.painter(), egui::Rect::from_center_size(rect.center(), egui::vec2(16.0, 16.0)), icon, if on { pal.on_accent } else { pal.ink }, pal.ink);
    r.on_hover_cursor(egui::CursorIcon::PointingHand)
}
