//! File paths and values in the node graph: version up / down / latest (Alt+Up, Alt+Down,
//! Alt+Shift+Up) and the next / previous camera (Alt+Right, Alt+Left) of the selected Reads and
//! Writes, search and replace in their file paths (Ctrl+Shift+/), a UDIM texture set imported as
//! one Read per tile (U), the copied node's settings pasted onto the selected nodes (Ctrl+Alt+V)
//! and the expression links drawn as arrows (Alt+E). The graph's keys of this file are read in
//! `handle_file_keys`; the path logic itself is `adam_engine::versions`.

use crate::graph_ui::GraphUi;
use crate::i18n::{fill, t, t_dyn};
use crate::shortcuts::{self as keys, Act};
use adam_engine::versions::{self, PathMove, Step};
use adam_engine::{Engine, Graph, NodeKind};
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};

/// A command of this file (keys, menus).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FileCmd {
    Move(PathMove),
    Replace,
    Udim,
    PasteValues,
    ToggleExprLinks,
}

/// The path moves as the menus show them: (command, text, its action in the shortcut table).
pub const MOVES: [(FileCmd, &str, Act); 5] = [
    (FileCmd::Move(PathMove::Version(Step::Up)), "Version up", Act::VersionUp),
    (FileCmd::Move(PathMove::Version(Step::Down)), "Version down", Act::VersionDown),
    (FileCmd::Move(PathMove::Version(Step::Latest)), "Latest version", Act::VersionLatest),
    (FileCmd::Move(PathMove::Camera(true)), "Next camera", Act::NextCamera),
    (FileCmd::Move(PathMove::Camera(false)), "Previous camera", Act::PrevCamera),
];

/// The graph's keys of this file: (action of the shortcut table, command). Paste values is not
/// here: the system sends Ctrl+Alt+V as a Paste event.
const KEYS: [(Act, FileCmd); 8] = [
    (Act::VersionUp, FileCmd::Move(PathMove::Version(Step::Up))),
    (Act::VersionDown, FileCmd::Move(PathMove::Version(Step::Down))),
    (Act::VersionLatest, FileCmd::Move(PathMove::Version(Step::Latest))),
    (Act::NextCamera, FileCmd::Move(PathMove::Camera(true))),
    (Act::PrevCamera, FileCmd::Move(PathMove::Camera(false))),
    (Act::ReplaceInPaths, FileCmd::Replace),
    (Act::UdimImport, FileCmd::Udim),
    (Act::ExprLinks, FileCmd::ToggleExprLinks),
];

/// The node graph's state for these commands.
#[derive(Default)]
pub struct Files {
    /// A command chosen in a menu, run at the graph's next display.
    pub cmd: Option<FileCmd>,
    /// Paste values chosen in a menu: frames left to wait for the clipboard's text (the Paste
    /// event the system sends after the request).
    paste_wait: u8,
    /// Alt+E was pressed: the window switches the preference and saves it.
    pub toggle_expr_links: bool,
    replace: Option<Replace>,
    /// The expression links when the graph's expressions last changed: (their signature, links).
    links: Option<(u64, Vec<(usize, usize)>)>,
}

/// The search and replace window: its fields, and whether it looks at every node.
struct Replace {
    find: String,
    with: String,
    match_case: bool,
    all: bool,
    focused: bool,
}

impl Files {
    /// A command from a menu. Paste values asks the system for the clipboard first.
    pub fn request(&mut self, c: FileCmd, ctx: &egui::Context) {
        if c == FileCmd::PasteValues {
            ctx.send_viewport_cmd(egui::ViewportCommand::RequestPaste);
            self.paste_wait = 10;
        } else {
            self.cmd = Some(c);
        }
    }
}

/// The command whose key (shortcut table, the user's keys over the defaults) was just pressed.
pub fn key_cmd(i: &egui::InputState) -> Option<FileCmd> {
    KEYS.iter().find(|(a, _)| keys::pressed(i, *a)).map(|(_, c)| *c)
}

/// The nodes a command acts on: the selection, else the active node.
fn targets(gui: &GraphUi) -> Vec<usize> {
    let mut v: Vec<usize> = if gui.selection.is_empty() { gui.selected.into_iter().collect() } else { gui.selection.iter().copied().collect() };
    v.sort_unstable();
    v
}

/// The keys and menu commands of this file, once per display of the graph (`at`: where a UDIM
/// set goes, in graph coordinates), and the search and replace window.
pub fn handle_file_keys(gui: &mut GraphUi, ui: &mut egui::Ui, engine: &mut Engine, typing: bool, hovered: bool, at: [f32; 2]) {
    let mut cmd = gui.files.cmd.take();
    if cmd.is_none() && !typing && hovered && !gui.paint_keys {
        cmd = ui.input(key_cmd);
    }
    // Ctrl+Alt+V: the system turns it into a Paste event (no key event). With Ctrl and Alt held
    // over the graph, or after the menu's request, that text pastes values instead of nodes: it is
    // taken out of the events before the graph's own paste sees it
    gui.files.paste_wait = gui.files.paste_wait.saturating_sub(1);
    let values = gui.files.paste_wait > 0 || (!typing && hovered && ui.input(|i| i.modifiers.command && i.modifiers.alt));
    if values {
        let text = ui.input_mut(|i| {
            let mut text = None;
            i.events.retain(|e| match e {
                egui::Event::Paste(s) => {
                    text = Some(s.clone());
                    false
                }
                _ => true,
            });
            text
        });
        if let Some(text) = text {
            gui.files.paste_wait = 0;
            paste_values(gui, engine, &text);
        }
    }
    match cmd {
        Some(FileCmd::Move(mv)) => move_paths(gui, engine, mv),
        Some(FileCmd::Replace) => {
            gui.files.replace = Some(Replace { find: String::new(), with: String::new(), match_case: false, all: targets(gui).is_empty(), focused: false });
        }
        Some(FileCmd::Udim) => import_udim(gui, engine, at),
        Some(FileCmd::PasteValues) => gui.files.request(FileCmd::PasteValues, ui.ctx()),
        Some(FileCmd::ToggleExprLinks) => {
            gui.files.toggle_expr_links = true;
            // seen at once; the window saves the preference
            gui.style.expr_links = !gui.style.expr_links;
            let msg = if gui.style.expr_links { t("Expression links shown ({})") } else { t("Expression links hidden ({})") };
            gui.notice = Some(fill(msg, &[&keys::menu_label(Act::ExprLinks)]));
        }
        None => {}
    }
    replace_window(gui, ui.ctx(), engine);
}

/// The menu text of a path move.
fn move_title(mv: PathMove) -> &'static str {
    MOVES.iter().find(|(c, _, _)| *c == FileCmd::Move(mv)).map(|(_, text, _)| *text).unwrap_or("")
}

/// The file name of a path.
fn file_name(p: &str) -> &str {
    p.rsplit(['/', '\\']).next().unwrap_or(p)
}

/// Version or camera of the selected Reads and Writes; the status bar says where each went.
fn move_paths(gui: &mut GraphUi, engine: &mut Engine, mv: PathMove) {
    let ids: Vec<usize> = targets(gui).into_iter().filter(|&i| engine.file_path_of(i).is_some()).collect();
    if ids.is_empty() {
        gui.notice = Some(fill(t("{}: select Read or Write nodes first"), &[&t(move_title(mv))]));
        return;
    }
    let (moved, missed) = engine.move_paths(&ids, mv);
    let mut parts: Vec<String> =
        moved.iter().map(|(id, p)| format!("{} → {}", engine.graph.get(*id).map(|n| n.name.as_str()).unwrap_or(""), file_name(p))).collect();
    parts.extend(missed.iter().map(|m| t_dyn(m)));
    gui.notice = Some(fill(t("{}: {}"), &[&t(move_title(mv)), &parts.join(t("; "))]));
    if !moved.is_empty() {
        gui.acted = true;
    }
}

/// Ctrl+Alt+V: the copied node's settings onto the selected nodes of its type.
fn paste_values(gui: &mut GraphUi, engine: &mut Engine, text: &str) {
    let ids = targets(gui);
    if ids.is_empty() {
        gui.notice = Some(t("Paste values: select the nodes to paste onto first").into());
        return;
    }
    gui.notice = Some(match engine.paste_values(text, &ids) {
        None => t("Ctrl+Alt+V: the clipboard holds no Gear Comp nodes").into(),
        Some(v) if v.is_empty() => t("Paste values: no selected node is of the copied node's type").into(),
        Some(v) => {
            gui.acted = true;
            fill(t("Values pasted onto {} node(s)"), &[&v.len()])
        }
    });
}

/// Ctrl+Shift+U: a UDIM texture set chosen on disk (any of its tiles, or a path with `<UDIM>`), one Read per
/// tile laid out as the tiles are in UV (u to the right, v upwards), their tile in their label, in
/// a backdrop named after the set.
fn import_udim(gui: &mut GraphUi, engine: &mut Engine, at: [f32; 2]) {
    let Some(p) = rfd::FileDialog::new().set_title(t("Import a UDIM texture set")).add_filter(t("Images and videos"), &crate::any_case(&crate::media_exts())).pick_file() else {
        return;
    };
    let path = p.to_string_lossy().replace('\\', "/");
    let Some(set) = versions::udim_tiles(&path) else {
        gui.notice = Some(fill(t("{}: no UDIM tile number (1001 to 1999) in its name"), &[&file_name(&path)]));
        return;
    };
    let pattern = file_name(&set.pattern).to_string();
    let base = pattern.split("<UDIM>").next().unwrap_or("").trim_end_matches(['.', '_', '-', ' ']);
    let base = if base.is_empty() { "UDIM" } else { base };
    let (gap_x, gap_y) = (adam_engine::NODE_W + 40.0, adam_engine::NODE_H + 70.0);
    let top = set.tiles.iter().map(|(n, _)| versions::udim_uv(*n).1).max().unwrap_or(0);
    let (mut made, mut errors) = (Vec::new(), Vec::new());
    for (n, tile) in &set.tiles {
        let (u, v) = versions::udim_uv(*n);
        match engine.read_file_as(std::path::Path::new(tile), false) {
            Ok((src, keep)) => {
                let pos = [at[0] + u as f32 * gap_x, at[1] + (top - v) as f32 * gap_y];
                let id = engine.graph.add(&format!("{base}_{n}"), NodeKind::read(src, keep), vec![], pos);
                if let Some(node) = engine.graph.get_mut(id) {
                    node.label = format!("UDIM {n} · u{u} v{v}");
                }
                engine.settle_display_space(id);
                made.push(id);
            }
            Err(e) => errors.push(format!("{}: {e:#}", file_name(tile))),
        }
    }
    if let Some(r) = made.iter().filter_map(|&i| engine.graph.get(i)).map(|n| Rect::from_min_size(Pos2::new(n.pos[0], n.pos[1]), Vec2::new(adam_engine::NODE_W, adam_engine::NODE_H + 24.0))).reduce(|a, b| a.union(b)) {
        engine.graph.notes.push(adam_engine::StickyNote {
            pos: [r.min.x - 40.0, r.min.y - 70.0],
            size: [r.width() + 80.0, r.height() + 110.0],
            text: pattern.clone(),
            color: [150, 130, 90],
            font_size: 22.0,
            backdrop: true,
            ..Default::default()
        });
    }
    if !made.is_empty() {
        gui.selection = made.iter().copied().collect();
        gui.selected = made.last().copied();
        gui.acted = true;
    }
    let mut msg = fill(t("UDIM set {}: {} Read node(s), one per tile"), &[&pattern, &made.len()]);
    if !errors.is_empty() {
        msg = format!("{msg}{}{}", t("; "), errors.join(t("; ")));
    }
    gui.notice = Some(msg);
}

/// Ctrl+Shift+/: the search and replace window. Every change is listed before it is made; Replace
/// makes them all as one step of the history.
fn replace_window(gui: &mut GraphUi, ctx: &egui::Context, engine: &mut Engine) {
    let Some(mut w) = gui.files.replace.take() else { return };
    let ids: Vec<usize> = if w.all { engine.graph.ids().collect() } else { targets(gui) };
    let changes = engine.replace_preview(&ids, &w.find, &w.with, w.match_case);
    let (mut open, mut apply, mut cancel) = (true, false, false);
    egui::Window::new(t("Search and replace in file paths"))
        .id(egui::Id::new("files_replace"))
        .open(&mut open)
        .collapsible(false)
        .default_width(640.0)
        .show(ctx, |ui| {
            egui::Grid::new("files_replace_fields").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                ui.label(t("Find"));
                let r = ui.add(egui::TextEdit::singleline(&mut w.find).desired_width(480.0));
                if !w.focused {
                    r.request_focus();
                    w.focused = true;
                }
                ui.end_row();
                ui.label(t("Replace with"));
                ui.add(egui::TextEdit::singleline(&mut w.with).desired_width(480.0));
                ui.end_row();
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut w.match_case, t("Match case"));
                ui.separator();
                ui.radio_value(&mut w.all, false, t("Selected nodes"));
                ui.radio_value(&mut w.all, true, t("All nodes"));
            });
            ui.separator();
            if w.find.is_empty() {
                ui.weak(t("Type the text to find in the paths of the Read and Write nodes: each change is listed here before it is made."));
            } else if changes.is_empty() {
                ui.weak(t("No file path of these nodes contains this text."));
            } else {
                ui.label(fill(t("{} file path(s) will change:"), &[&changes.len()]));
                egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                    for (id, old, new) in &changes {
                        ui.label(egui::RichText::new(engine.graph.get(*id).map(|n| n.name.as_str()).unwrap_or("")).strong());
                        ui.label(egui::RichText::new(old).weak().strikethrough());
                        ui.label(new);
                        ui.add_space(4.0);
                    }
                });
            }
            ui.separator();
            ui.horizontal(|ui| {
                apply = ui.add_enabled(!changes.is_empty(), egui::Button::new(t("Replace"))).clicked();
                cancel = ui.button(t("Cancel")).clicked();
            });
        });
    if apply {
        let mut errors = Vec::new();
        for (id, _, new) in &changes {
            if let Err(e) = engine.set_file_path_or_black(*id, new) {
                errors.push(format!("{}: {}", engine.graph.get(*id).map(|n| n.name.as_str()).unwrap_or(""), t_dyn(&e)));
            }
        }
        let mut msg = fill(t("{} file path(s) replaced"), &[&changes.len()]);
        if !errors.is_empty() {
            msg = format!("{msg}{}{}", t("; "), errors.join(t("; ")));
        }
        gui.notice = Some(msg);
        gui.acted = true;
        return;
    }
    if open && !cancel && !ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        gui.files.replace = Some(w);
    }
}

/// What the expression links depend on: the nodes' names and their expressions.
fn expr_signature(g: &Graph) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for id in g.ids() {
        let Some(n) = g.get(id) else { continue };
        id.hash(&mut h);
        n.name.hash(&mut h);
        for (p, c) in n.anim.iter().filter(|(_, c)| c.has_expr()) {
            p.hash(&mut h);
            c.expr.hash(&mut h);
        }
    }
    h.finish()
}

/// The point where the segment from the centre of `r` towards `to` leaves `r`.
fn edge(r: Rect, to: Pos2) -> Pos2 {
    let c = r.center();
    let d = to - c;
    let k = (r.width() * 0.5 / d.x.abs().max(1e-3)).min(r.height() * 0.5 / d.y.abs().max(1e-3)).min(1.0);
    c + d * k
}

/// The colour of the expression arrows.
const EXPR_LINK: Color32 = Color32::from_rgb(96, 196, 112);

/// Alt+E: a dashed green arrow from each node an expression reads to the node of that expression,
/// border to border (shown unless the preference is off).
pub fn draw_expr_links(gui: &mut GraphUi, painter: &egui::Painter, engine: &Engine, origin: Pos2, z: f32) {
    if !gui.style.expr_links {
        return;
    }
    let sig = expr_signature(&engine.graph);
    if gui.files.links.as_ref().is_none_or(|(s, _)| *s != sig) {
        gui.files.links = Some((sig, engine.graph.expr_links()));
    }
    let links = gui.files.links.as_ref().map(|l| l.1.clone()).unwrap_or_default();
    let s = z.clamp(0.5, 1.5);
    for (from, to) in links {
        let (Some(a), Some(b)) = (engine.graph.get(from), engine.graph.get(to)) else { continue };
        let (ra, rb) = (gui.rect_for(origin, a), gui.rect_for(origin, b));
        let (p, q) = (edge(ra, rb.center()), edge(rb, ra.center()));
        let d = q - p;
        if d.length() < 2.0 {
            continue;
        }
        painter.extend(egui::Shape::dashed_line(&[p, q], Stroke::new(1.4, EXPR_LINK), 7.0 * s, 4.0 * s));
        let (u, n) = (d.normalized(), d.normalized().rot90());
        let len = 10.0 * s;
        painter.add(egui::Shape::convex_polygon(vec![q, q - u * len + n * len * 0.45, q - u * len - n * len * 0.45], EXPR_LINK, Stroke::NONE));
    }
}

/// The graph's right-click menu of a node: its file's versions and cameras (Reads and Writes),
/// paste values.
pub fn node_menu(ui: &mut egui::Ui, gui: &mut GraphUi, engine: &Engine, id: usize) {
    if engine.file_path_of(id).is_some() {
        ui.menu_button(t("File version"), |ui| {
            for (c, text, a) in MOVES {
                if ui.add(egui::Button::new(t(text)).shortcut_text(keys::menu_label(a))).clicked() {
                    gui.files.cmd = Some(c);
                    ui.close();
                }
            }
        });
    }
    if ui.add(egui::Button::new(t("Paste values")).shortcut_text(keys::menu_label(Act::PasteValues))).on_hover_text(t("The copied node's settings, keys and expressions onto the selected nodes of its type")).clicked() {
        gui.files.request(FileCmd::PasteValues, ui.ctx());
        ui.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default keys of the file commands, and the Ctrl+Alt arrows that align nodes are not them.
    #[test]
    fn keys_of_the_file_commands() {
        let k = keys::Keymap::DEFAULT;
        let fires = |a: Act, text: &str| k.fires(a, &keys::Combo::parse(text).unwrap());
        for (a, key) in [
            (Act::VersionUp, "Alt+Up"),
            (Act::VersionDown, "Alt+Down"),
            (Act::VersionLatest, "Alt+Shift+Up"),
            (Act::NextCamera, "Alt+Right"),
            (Act::PrevCamera, "Alt+Left"),
            (Act::ReplaceInPaths, "Ctrl+Shift+Slash"),
            (Act::UdimImport, "Ctrl+Shift+U"),
            (Act::PasteValues, "Ctrl+Alt+V"),
            (Act::ExprLinks, "Alt+E"),
            (Act::RunScriptFile, "Alt+Shift+X"),
        ] {
            assert!(fires(a, key), "{key}");
        }
        assert!(!fires(Act::VersionUp, "Alt+Shift+Up"));
        assert!(!fires(Act::PrevCamera, "Ctrl+Alt+Left"));
        assert!(!fires(Act::UdimImport, "U"), "U splays the selection");
        // Alt+Shift+X runs a script file and no longer clears the in / out points
        assert!(!fires(Act::ClearInOut, "Alt+Shift+X"));
        assert!(fires(Act::ClearInOut, "Alt+X"));
    }

    #[test]
    fn arrows_leave_the_node_at_its_border() {
        let r = Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(100.0, 40.0));
        assert_eq!(edge(r, Pos2::new(250.0, 20.0)), Pos2::new(100.0, 20.0));
        assert_eq!(edge(r, Pos2::new(50.0, -200.0)), Pos2::new(50.0, 0.0));
    }
}
