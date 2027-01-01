//! Node Graph navigation and selection, with the mouse over the graph:
//! - ↑ / ↓ (numpad arrows too): the node above (the main input) / below; Shift adds it to the selection;
//! - right click while the left button drags a wire or a node: the next input of the node;
//! - Ctrl+click: the node's upstream highlighted; Ctrl+Shift+click: selected;
//! - Ctrl+Alt+A: every node connected to the selection selected;
//! - Alt+I: the node info window (type, format, bounding box, channels, frame range, files);
//! - Q: the file name under Reads and Writes, for the selection or the whole graph;
//! - X: the command box (a node's name creates it, anything else runs as a Python line).

use super::{node_catalog, GraphUi};
use crate::shortcuts::{self as keys, Act};
use crate::i18n::{fill, t};
use adam_engine::node_info::{upstream, NodeInfo};
use adam_engine::{Engine, Graph, NodeKind};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, Vec2};
use std::collections::HashSet;

/// Graph actions of this module that the menus also give.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NavCmd {
    SelectUpstream,
    SelectConnected,
    NodeInfo,
    ToggleFileNames,
    Command,
}

/// The menu entries of [`NavCmd`]: (action, text, its key in the shortcut table; None: a gesture).
pub const NAV_MENU: [(NavCmd, &str, Option<Act>); 5] = [
    (NavCmd::SelectUpstream, "Select upstream", None),
    (NavCmd::SelectConnected, "Select connected nodes", Some(Act::SelectConnected)),
    (NavCmd::NodeInfo, "Node info", Some(Act::NodeInfo)),
    (NavCmd::ToggleFileNames, "Show / hide file names", Some(Act::FileNames)),
    (NavCmd::Command, "Command…", Some(Act::CommandBox)),
];

/// The key shown beside a [`NAV_MENU`] entry: the action's key in use, or the gesture.
pub fn menu_key(act: Option<Act>) -> String {
    act.map_or_else(|| "Ctrl+Shift+click".to_string(), keys::menu_label)
}

#[derive(Default)]
pub struct NavState {
    /// Ctrl+click: the node whose upstream is highlighted, until a click without Ctrl or Esc;
    /// and that upstream, taken each frame.
    upstream_hi: Option<usize>,
    pub(super) hi_set: HashSet<usize>,
    /// Right clicks while a wire is dragged over a node: (that node, the input chosen).
    wire_input: Option<(usize, usize)>,
    /// Right clicks while a node is dragged over a wire: (that node, its input that takes the wire).
    splice_input: Option<(usize, usize)>,
    /// The right button went down while the left one was held: no right-click menu until both
    /// are up.
    pub(super) cycle_hold: bool,
    info: Option<InfoWin>,
    pub(super) command: Option<CommandBox>,
    /// The commands typed before, the latest last (↑ / ↓ in the box recall them).
    history: Vec<String>,
    /// A script line typed in the command box, for the window to run in the script host.
    pub script_request: Option<String>,
}

struct InfoWin {
    id: usize,
    info: NodeInfo,
}

pub(super) struct CommandBox {
    at: Pos2,
    text: String,
    /// Shown once: the field takes the keyboard from the second frame (the X that opened the box
    /// is not typed in it).
    shown: bool,
    /// The history entry shown (↑ / ↓).
    recall: Option<usize>,
}

/// What the command box does with its text.
#[derive(Debug, PartialEq)]
pub enum Command {
    /// A node type of the catalogue (its name, any case): created like from the Tab list.
    Node(&'static str),
    /// Anything else: a Python line for the script host.
    Script(String),
    Nothing,
}

pub fn parse_command(names: &[&'static str], text: &str) -> Command {
    let s = text.trim();
    if s.is_empty() {
        return Command::Nothing;
    }
    let squash = |x: &str| x.chars().filter(|c| !c.is_whitespace()).collect::<String>().to_lowercase();
    match names.iter().find(|n| squash(n) == squash(s)) {
        Some(n) => Command::Node(n),
        None => Command::Script(s.to_string()),
    }
}

/// ↑: the node feeding `id`'s main input, else its first connected input.
pub fn node_above(g: &Graph, id: usize) -> Option<usize> {
    let n = g.get(id)?;
    let main = n.kind.passthrough_input();
    n.inputs.get(main).copied().flatten().or_else(|| n.inputs.iter().flatten().next().copied()).filter(|&i| g.get(i).is_some())
}

/// ↓: a node fed by `id`: one reading it on its main input first, then the one most straight
/// under it.
pub fn node_below(g: &Graph, id: usize) -> Option<usize> {
    let p = g.get(id)?.pos;
    g.ids()
        .filter_map(|i| g.get(i).map(|n| (i, n)))
        .filter(|(i, n)| *i != id && n.inputs.contains(&Some(id)))
        .min_by(|(_, a), (_, b)| {
            let key = |n: &adam_engine::Node| (n.inputs.get(n.kind.passthrough_input()).copied().flatten() != Some(id), (n.pos[0] - p[0]).abs(), n.pos[1] - p[1]);
            let (ka, kb) = (key(a), key(b));
            ka.0.cmp(&kb.0).then(ka.1.total_cmp(&kb.1)).then(ka.2.total_cmp(&kb.2))
        })
        .map(|(i, _)| i)
}

/// Every node connected to `seeds` through wires, either way.
pub fn connected_tree(g: &Graph, seeds: impl IntoIterator<Item = usize>) -> HashSet<usize> {
    let mut out: HashSet<usize> = HashSet::new();
    let mut stack: Vec<usize> = seeds.into_iter().filter(|&i| g.get(i).is_some()).collect();
    while let Some(k) = stack.pop() {
        if !out.insert(k) {
            continue;
        }
        if let Some(n) = g.get(k) {
            stack.extend(n.inputs.iter().flatten().copied().filter(|&i| g.get(i).is_some()));
        }
        stack.extend(g.ids().filter(|&i| g.get(i).is_some_and(|n| n.inputs.contains(&Some(k)))));
    }
    out
}

/// The file name a Read or a Write shows under it (its path's last part), None for other nodes
/// and an empty path.
pub fn file_label(kind: &NodeKind) -> Option<String> {
    let path = match kind {
        NodeKind::Read { path, .. } | NodeKind::Write { path, .. } => path.trim(),
        _ => return None,
    };
    let name = path.rsplit(['/', '\\']).find(|s| !s.is_empty())?;
    Some(name.to_string())
}

/// The node shows its file name under it (Q).
pub fn shows_file(n: &adam_engine::Node) -> bool {
    n.show_file && n.kind != NodeKind::Dot && file_label(&n.kind).is_some()
}

/// Q: the file names of the Reads and Writes among `ids` (all of the graph when there are none)
/// shown, or hidden when they all show already. Returns (nodes changed, now shown), None when the
/// graph has no Read or Write.
pub fn toggle_file_names(g: &mut Graph, ids: &[usize]) -> Option<(usize, bool)> {
    let has_file = |g: &Graph, i: usize| g.get(i).is_some_and(|n| matches!(n.kind, NodeKind::Read { .. } | NodeKind::Write { .. }));
    let mut targets: Vec<usize> = ids.iter().copied().filter(|&i| has_file(g, i)).collect();
    if targets.is_empty() {
        targets = g.ids().filter(|&i| has_file(g, i)).collect();
    }
    if targets.is_empty() {
        return None;
    }
    let show = !targets.iter().all(|&i| g.get(i).is_some_and(|n| n.show_file));
    for &i in &targets {
        if let Some(n) = g.get_mut(i) {
            n.show_file = show;
        }
    }
    Some((targets.len(), show))
}

impl GraphUi {
    /// The graph centred on `id` when its node is not wholly in view.
    fn reveal(&mut self, engine: &Engine, origin: Pos2, view: Rect, id: usize) {
        let Some(n) = engine.graph.get(id) else { return };
        if view.shrink(30.0).contains_rect(self.rect_for(origin, n)) {
            return;
        }
        let c = self.graph_rect(n).center();
        self.pan = view.center() - view.min - c.to_vec2() * self.zoom;
    }

    /// Ctrl+click on a node: its upstream highlighted (again: no more); with Shift, selected.
    pub(super) fn upstream_click(&mut self, engine: &Engine, id: usize, select: bool) {
        if select {
            let up = upstream(&engine.graph, id);
            self.notice = Some(fill(t("{} node(s) selected upstream of {}"), &[&up.len(), &engine.graph.get(id).map(|n| n.name.as_str()).unwrap_or_default()]));
            self.selection = up.into_iter().collect();
            self.selected = Some(id);
            self.nav.upstream_hi = None;
        } else {
            self.nav.upstream_hi = if self.nav.upstream_hi == Some(id) { None } else { Some(id) };
        }
    }

    /// The selection's nodes, the active one included.
    fn picked(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.selection.iter().copied().chain(self.selected).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// A [`NavCmd`] (menu or key).
    pub(super) fn nav_command(&mut self, engine: &mut Engine, c: NavCmd, at: Pos2) {
        match c {
            NavCmd::SelectUpstream => match self.selected.or(self.picked().first().copied()) {
                Some(id) => self.upstream_click(engine, id, true),
                None => self.notice = Some(t("Select a node first").into()),
            },
            NavCmd::SelectConnected => {
                let seeds = self.picked();
                if seeds.is_empty() {
                    self.notice = Some(t("Select a node first").into());
                    return;
                }
                self.selection = connected_tree(&engine.graph, seeds);
                self.notice = Some(fill(t("{} connected node(s) selected"), &[&self.selection.len()]));
            }
            NavCmd::NodeInfo => match self.selected.or(self.picked().first().copied()) {
                Some(id) => self.nav.info = engine.node_info(id).map(|info| InfoWin { id, info }),
                None => self.notice = Some(t("Select a node first").into()),
            },
            NavCmd::ToggleFileNames => {
                let ids = self.picked();
                self.notice = Some(match toggle_file_names(&mut engine.graph, &ids) {
                    Some((k, true)) => fill(t("File names shown under {} node(s)"), &[&k]),
                    Some((k, false)) => fill(t("File names hidden under {} node(s)"), &[&k]),
                    None => t("No Read or Write in the graph").into(),
                });
                self.acted = true;
            }
            NavCmd::Command => self.nav.command = Some(CommandBox { at, text: String::new(), shown: false, recall: None }),
        }
    }

    /// This module's keys, with the mouse over the graph and nothing being typed.
    pub(super) fn handle_nav_keys(&mut self, ui: &egui::Ui, engine: &mut Engine, origin: Pos2, rect: Rect, typing: bool, hovered: bool, pointer: Option<Pos2>) {
        // the highlighted upstream follows the graph; a click without Ctrl or Esc ends it
        if self.nav.upstream_hi.is_some_and(|i| engine.graph.get(i).is_none()) || (hovered && ui.input(|i| i.pointer.primary_pressed() && !i.modifiers.command)) || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.nav.upstream_hi = None;
        }
        self.nav.hi_set = self.nav.upstream_hi.map(|i| upstream(&engine.graph, i).into_iter().collect()).unwrap_or_default();
        if typing || !hovered || self.paint_keys {
            return;
        }
        let (up, down, up_add, down_add, connected, info, q, x) = ui.input(|i| {
            (
                keys::pressed(i, Act::NodeAbove),
                keys::pressed(i, Act::NodeBelow),
                keys::pressed(i, Act::NodeAboveAdd),
                keys::pressed(i, Act::NodeBelowAdd),
                keys::pressed(i, Act::SelectConnected),
                keys::pressed(i, Act::NodeInfo),
                keys::pressed(i, Act::FileNames),
                keys::pressed(i, Act::CommandBox),
            )
        });
        let shift = up_add || down_add;
        let (up, down) = (up || up_add, down || down_add);
        if up || down {
            let from = self.selected.filter(|s| engine.graph.get(*s).is_some()).or_else(|| self.picked().first().copied());
            match from.and_then(|s| if up { node_above(&engine.graph, s) } else { node_below(&engine.graph, s) }) {
                Some(next) => {
                    if !shift {
                        self.selection.clear();
                    }
                    self.selection.insert(next);
                    self.selected = Some(next);
                    self.reveal(engine, origin, rect, next);
                }
                None if from.is_none() => self.notice = Some(t("↑ / ↓: select a node first").into()),
                None => {}
            }
        }
        let at = pointer.unwrap_or(rect.center());
        if connected {
            self.nav_command(engine, NavCmd::SelectConnected, at);
        }
        if info {
            self.nav_command(engine, NavCmd::NodeInfo, at);
        }
        if q {
            self.nav_command(engine, NavCmd::ToggleFileNames, at);
        }
        if x {
            self.nav_command(engine, NavCmd::Command, at);
        }
    }

    /// While a wire is dragged over a node: the input it goes to (`hovered`: the nearest one),
    /// unless right clicks (`rmb`: one this frame) chose another, kept while over that node.
    pub(super) fn cycle_wire_input(&mut self, engine: &Engine, hovered: Option<(usize, usize)>, rmb: bool) -> Option<(usize, usize)> {
        let Some((tid, k)) = hovered else {
            self.nav.wire_input = None;
            return None;
        };
        let n_in = engine.graph.get(tid).map_or(0, |n| n.inputs.len());
        let cur = match self.nav.wire_input {
            Some((t, c)) if t == tid && c < n_in => c,
            _ => {
                self.nav.wire_input = None;
                k
            }
        };
        if rmb && n_in > 1 {
            let next = (cur + 1) % n_in;
            self.nav.wire_input = Some((tid, next));
            return Some((tid, next));
        }
        Some((tid, cur))
    }

    /// While `node` is dragged over a wire: its input that takes the wire (its main one, unless
    /// right clicks chose another).
    pub(super) fn cycle_splice_input(&mut self, engine: &Engine, node: usize, rmb: bool) -> usize {
        let Some(n) = engine.graph.get(node) else { return 0 };
        let n_in = n.inputs.len().max(1);
        let cur = self.nav.splice_input.filter(|(m, k)| *m == node && *k < n_in).map_or(n.kind.passthrough_input().min(n_in - 1), |(_, k)| k);
        let k = if rmb { (cur + 1) % n_in } else { cur };
        self.nav.splice_input = Some((node, k));
        k
    }

    /// The input chosen for `node` dropped on a wire (None: its main one).
    pub(super) fn splice_choice(&self, node: usize) -> Option<usize> {
        self.nav.splice_input.filter(|(m, _)| *m == node).map(|(_, k)| k)
    }

    /// No wire or node being dragged: the inputs chosen by right clicks are forgotten.
    pub(super) fn end_cycles(&mut self, wiring: bool, moving: bool) {
        if !wiring {
            self.nav.wire_input = None;
        }
        if !moving {
            self.nav.splice_input = None;
        }
    }

    /// The highlighted upstream: a ring around each of its nodes (its wires are drawn lit).
    pub(super) fn draw_upstream(&self, painter: &egui::Painter, engine: &Engine, origin: Pos2) {
        if self.nav.hi_set.is_empty() {
            return;
        }
        let col = crate::gear_theme::look().pal.accent;
        let z = self.zoom;
        for &id in &self.nav.hi_set {
            if let Some(n) = engine.graph.get(id) {
                let r = self.rect_for(origin, n);
                if let Some(geo) = super::kind_geo(&n.kind) {
                    let around = gear_ui::shapes::Around { away: 5.0 * z.max(0.5) + 1.0, small: z < 0.35, card: None };
                    geo.contour(painter, r.center(), super::shape_zoom(geo, r), around, Stroke::new(2.0, col));
                    continue;
                }
                painter.rect_stroke(r.expand(5.0 * z.max(0.5)), 10.0 * z, Stroke::new(2.0, col), StrokeKind::Outside);
            }
        }
    }

    /// The name of the input a dragged node takes a wire on, beside the lit wire.
    pub(super) fn draw_splice_input(&self, painter: &egui::Painter, engine: &Engine, node: usize, k: usize, at: Pos2) {
        let Some(n) = engine.graph.get(node) else { return };
        if n.inputs.len() < 2 {
            return;
        }
        let name = n.kind.input_names().get(k).copied().filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| format!("{}", k + 1));
        let text = fill(t("input {} (right click: next)"), &[&name]);
        let g = painter.layout_no_wrap(text, FontId::proportional(12.0), Color32::WHITE);
        let bg = Rect::from_min_size(at + Vec2::new(12.0, -g.size().y * 0.5), g.size()).expand(3.0);
        painter.rect_filled(bg, 3, Color32::from_black_alpha(210));
        painter.galley(bg.min + Vec2::splat(3.0), g, Color32::WHITE);
    }

    /// The node info window and the command box.
    pub(super) fn nav_windows(&mut self, ui: &egui::Ui, engine: &mut Engine, origin: Pos2) {
        self.info_window(ui.ctx(), engine);
        self.command_box(ui, engine, origin);
    }

    fn info_window(&mut self, ctx: &egui::Context, engine: &mut Engine) {
        let Some(win) = &self.nav.info else { return };
        let win_id = win.id;
        if engine.graph.get(win.id).is_none() {
            self.nav.info = None;
            return;
        }
        let mut open = true;
        let mut refresh = false;
        let mut go_to: Option<usize> = None;
        let info = &win.info;
        egui::Window::new(fill(t("Node info: {}"), &[&info.name]))
            .id(egui::Id::new("graph_node_info"))
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(420.0)
            .show(ctx, |ui| {
                egui::Grid::new("node_info_grid").num_columns(2).spacing([14.0, 4.0]).striped(true).show(ui, |ui| {
                    ui.strong(t("Class"));
                    ui.label(&info.class);
                    ui.end_row();
                    ui.strong(t("Format"));
                    ui.label(format!("{} × {}", info.format.0, info.format.1));
                    ui.end_row();
                    ui.strong(t("Bounding box"));
                    ui.label(format!("{} {} {} {}", info.bbox[0], info.bbox[1], info.bbox[2], info.bbox[3]));
                    ui.end_row();
                    ui.strong(t("Frame range"));
                    ui.label(match info.frame_range {
                        Some((a, b)) => fill(t("{} to {} ({} frames)"), &[&a, &b, &(b - a + 1)]),
                        None => t("a single image (no sequence or clip upstream)").into(),
                    });
                    ui.end_row();
                    ui.strong(t("Channels"));
                    ui.vertical(|ui| {
                        if info.channels.is_empty() {
                            ui.weak(t("none"));
                        }
                        for (layer, ch) in &info.channels {
                            ui.label(format!("{layer}: {}", ch.join(" ")));
                        }
                    });
                    ui.end_row();
                    ui.strong(t("Files read"));
                    ui.vertical(|ui| {
                        if info.reads.is_empty() {
                            ui.weak(t("none"));
                        }
                        for (node, file) in &info.reads {
                            ui.horizontal(|ui| {
                                if ui.small_button(node).on_hover_text(t("Select this node")).clicked() {
                                    go_to = engine.graph.ids().find(|&i| engine.graph.get(i).is_some_and(|n| n.name == *node));
                                }
                                ui.add(egui::Label::new(egui::RichText::new(file).monospace()).wrap());
                            });
                        }
                    });
                    ui.end_row();
                    if let Some(w) = &info.writes {
                        ui.strong(t("File written"));
                        ui.add(egui::Label::new(egui::RichText::new(w).monospace()).wrap());
                        ui.end_row();
                    }
                });
                ui.add_space(4.0);
                if crate::guide_ui::button(ui, "Refresh").clicked() {
                    refresh = true;
                }
            });
        if let Some(id) = go_to {
            self.focus_node(id);
        }
        if refresh {
            self.nav.info = engine.node_info(win_id).map(|info| InfoWin { id: win_id, info });
        }
        crate::guide_ui::close_on_esc(ctx, &mut open);
        if !open {
            self.nav.info = None;
        }
    }

    fn command_box(&mut self, ui: &egui::Ui, engine: &mut Engine, origin: Pos2) {
        let Some(mut cb) = self.nav.command.take() else { return };
        let field = ui.id().with("graph_command");
        let names = super::catalog_names(engine);
        let (enter, esc, up, down) = ui.input(|i| (i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::Escape), i.key_pressed(egui::Key::ArrowUp), i.key_pressed(egui::Key::ArrowDown)));
        let focused = ui.ctx().memory(|m| m.has_focus(field));
        // ↑ / ↓ in the field: the commands typed before
        if focused && (up || down) && !self.nav.history.is_empty() {
            let n = self.nav.history.len();
            let k = match (cb.recall, up) {
                (None, true) => Some(n - 1),
                (None, false) => None,
                (Some(k), true) => Some(k.saturating_sub(1)),
                (Some(k), false) => (k + 1 < n).then_some(k + 1),
            };
            cb.recall = k;
            cb.text = k.map(|k| self.nav.history[k].clone()).unwrap_or_default();
        }
        let parsed = parse_command(&names, &cb.text);
        let q = cb.text.trim().to_lowercase();
        let hints: Vec<&'static str> = if q.is_empty() { Vec::new() } else { names.iter().copied().filter(|n| n.to_lowercase().contains(&q) || t(n).to_lowercase().contains(&q)).take(6).collect() };
        let mut picked: Option<&'static str> = None;
        let inner = egui::Area::new(ui.id().with("graph_command_box")).fixed_pos(cb.at).order(egui::Order::Foreground).show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.set_max_width(320.0);
                let r = ui.add(egui::TextEdit::singleline(&mut cb.text).id(field).hint_text(t("node name or Python line…")).desired_width(300.0).font(egui::TextStyle::Monospace));
                if cb.shown && !focused && !r.lost_focus() {
                    r.request_focus();
                }
                ui.weak(match &parsed {
                    Command::Node(n) => fill(t("Enter: create a {} node"), &[&t(n)]),
                    Command::Script(_) => t("Enter: run this Python line (its output goes to the Script Editor)").into(),
                    Command::Nothing => t("Type a node name to create it, or a Python line to run").into(),
                });
                if !matches!(parsed, Command::Node(_)) {
                    for n in &hints {
                        if ui.selectable_label(false, t(n)).clicked() {
                            picked = Some(n);
                        }
                    }
                }
            });
        });
        cb.shown = true;
        let outside = ui.input(|i| i.pointer.any_pressed() && i.pointer.interact_pos().is_some_and(|p| !inner.response.rect.contains(p)));
        let run = picked.map(Command::Node).or_else(|| (enter && !matches!(parsed, Command::Nothing)).then_some(parsed));
        match run {
            Some(c) => {
                let typed = cb.text.trim().to_string();
                if !typed.is_empty() && self.nav.history.last() != Some(&typed) {
                    self.nav.history.push(typed);
                    if self.nav.history.len() > 50 {
                        self.nav.history.remove(0);
                    }
                }
                match c {
                    Command::Node(name) => {
                        if let Some((_, kind)) = node_catalog(engine).into_iter().find(|(n, _)| *n == name) {
                            // below the active node, like Tab; without one, where the box was
                            let below = self.selected.and_then(|s| engine.graph.get(s)).map(|n| self.to_screen(origin, [n.pos[0] + super::NODE_W * 0.5, n.pos[1] + self.body_h(n) + 50.0]));
                            self.create_node(engine, origin, kind, below.unwrap_or(cb.at), below.is_some());
                            self.acted = true;
                        }
                    }
                    Command::Script(code) => {
                        self.notice = Some(fill(t("Running in the Script Editor: {}"), &[&code]));
                        self.nav.script_request = Some(code);
                    }
                    Command::Nothing => {}
                }
                if focused {
                    ui.ctx().memory_mut(|m| m.surrender_focus(field));
                }
            }
            None if esc || outside => {
                if focused {
                    ui.ctx().memory_mut(|m| m.surrender_focus(field));
                }
            }
            None => self.nav.command = Some(cb),
        }
    }

    /// The node's right-click entries of this module.
    pub(super) fn nav_node_menu(&mut self, ui: &mut egui::Ui, engine: &mut Engine, id: usize) {
        let has_file = engine.graph.get(id).is_some_and(|n| matches!(n.kind, NodeKind::Read { .. } | NodeKind::Write { .. }));
        let at = ui.ctx().pointer_latest_pos().unwrap_or_default();
        for (c, text, act) in NAV_MENU {
            if c == NavCmd::Command || (c == NavCmd::ToggleFileNames && !has_file) {
                continue;
            }
            if ui.add(egui::Button::new(t(text)).shortcut_text(menu_key(act))).clicked() {
                self.selected = Some(id);
                if !self.selection.contains(&id) {
                    self.selection = [id].into_iter().collect();
                }
                self.nav_command(engine, c, at);
                ui.close();
            }
        }
    }
}

/// The file name line under a node (Q), at the bottom of its body above the label's line
/// (`label_h` high, on screen); `z`: the graph's zoom.
pub(super) fn draw_file_line(painter: &egui::Painter, n: &adam_engine::Node, r: Rect, label_h: f32, z: f32, font: FontId, col: Color32) {
    let Some(name) = file_label(&n.kind) else { return };
    let text = super::fit_text(painter, &name, &font, r.width() - 8.0 * z);
    let y = r.max.y - label_h - super::LABEL_H * z * 0.5 - 2.0 * z;
    painter.text(Pos2::new(r.center().x, y), Align2::CENTER_CENTER, text, font, col);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree() -> (Graph, [usize; 5]) {
        let mut g = Graph::default();
        let rd = g.add("Read1", NodeKind::read(0, "C:/shots/sh010/plate.####.exr"), vec![], [0.0, 0.0]);
        let bg = g.add("Constant1", NodeKind::Blur, vec![], [300.0, 0.0]);
        let blur = g.add("Blur1", NodeKind::Blur, vec![Some(rd)], [0.0, 150.0]);
        // Merge: A = the Constant's Blur, B (main) = Blur1
        let m = g.add("Merge1", NodeKind::Merge, vec![Some(bg), Some(blur)], [0.0, 300.0]);
        let side = g.add("Blur2", NodeKind::Blur, vec![Some(blur)], [400.0, 300.0]);
        (g, [rd, bg, blur, m, side])
    }

    #[test]
    fn arrows_follow_the_main_stream() {
        let (g, [rd, bg, blur, m, side]) = tree();
        assert_eq!(node_above(&g, m), Some(blur), "↑ on a Merge: its B, the main input");
        assert_eq!(node_above(&g, blur), Some(rd));
        assert_eq!(node_above(&g, rd), None);
        // ↓ from Blur1: the Merge reads it on its main input, Blur2 too but further aside
        assert_eq!(node_below(&g, blur), Some(m));
        assert_eq!(node_below(&g, rd), Some(blur));
        // the Constant feeds only the Merge's A
        assert_eq!(node_below(&g, bg), Some(m));
        assert_eq!(node_below(&g, side), None);
        assert_eq!(node_below(&g, 999), None);
    }

    #[test]
    fn connected_tree_goes_both_ways() {
        let (mut g, [rd, bg, blur, m, side]) = tree();
        let alone = g.add("Blur3", NodeKind::Blur, vec![], [900.0, 0.0]);
        let t = connected_tree(&g, [side]);
        assert_eq!(t, [rd, bg, blur, m, side].into_iter().collect());
        assert!(!t.contains(&alone));
        assert_eq!(connected_tree(&g, [alone]), [alone].into_iter().collect());
    }

    #[test]
    fn upstream_of_the_merge_is_all_but_the_side_branch() {
        let (g, [rd, bg, blur, m, side]) = tree();
        let up: HashSet<usize> = upstream(&g, m).into_iter().collect();
        assert_eq!(up, [rd, bg, blur, m].into_iter().collect());
        assert!(!up.contains(&side));
    }

    #[test]
    fn file_names_of_reads_and_writes() {
        assert_eq!(file_label(&NodeKind::read(0, "C:/shots/sh010/plate.####.exr")).as_deref(), Some("plate.####.exr"));
        assert_eq!(file_label(&NodeKind::read(0, "D:\\renders\\beauty.exr")).as_deref(), Some("beauty.exr"));
        assert_eq!(file_label(&NodeKind::read(0, "")), None);
        assert_eq!(file_label(&NodeKind::Blur), None);
        let w: NodeKind = serde_json::from_value(serde_json::json!({"Write": {"path": "out/comp_v003.####.exr", "format": "exr", "display": "", "view": ""}})).unwrap();
        assert_eq!(file_label(&w).as_deref(), Some("comp_v003.####.exr"));
    }

    #[test]
    fn q_toggles_the_selection_or_the_whole_graph() {
        let (mut g, [rd, _, blur, _, _]) = tree();
        // a new Read shows its file name
        assert!(g.get(rd).unwrap().show_file);
        assert!(shows_file(g.get(rd).unwrap()));
        assert!(!g.get(blur).unwrap().show_file);
        let rd2 = g.add("Read2", NodeKind::read(0, "b.exr"), vec![], [600.0, 0.0]);
        // the selection holds a Read: only it changes
        assert_eq!(toggle_file_names(&mut g, &[rd, blur]), Some((1, false)));
        assert!(!g.get(rd).unwrap().show_file);
        assert!(g.get(rd2).unwrap().show_file);
        // no Read nor Write selected: the whole graph; one hidden, so all are shown
        assert_eq!(toggle_file_names(&mut g, &[]), Some((2, true)));
        assert!(g.get(rd).unwrap().show_file && g.get(rd2).unwrap().show_file);
        assert_eq!(toggle_file_names(&mut g, &[blur]), Some((2, false)));
        assert_eq!(toggle_file_names(&mut Graph::default(), &[]), None);
    }

    #[test]
    fn a_scene_without_the_flag_shows_no_file_name_and_keeps_it() {
        // a node of a scene saved before the flag existed: no field, no file name
        let (g, [rd, ..]) = tree();
        let mut v = serde_json::to_value(g.get(rd).unwrap()).unwrap();
        assert_eq!(v["show_file"], serde_json::json!(true), "saved with the scene");
        v.as_object_mut().unwrap().remove("show_file");
        let old: adam_engine::Node = serde_json::from_value(v).unwrap();
        assert!(!old.show_file);
        // hidden: the field is not written (the scene stays as an older build wrote it)
        let again = serde_json::to_value(&old).unwrap();
        assert!(again.get("show_file").is_none());
    }

    #[test]
    fn command_text_is_a_node_or_a_script() {
        let names = ["Blur", "Color Correct", "Merge"];
        assert_eq!(parse_command(&names, " blur "), Command::Node("Blur"));
        assert_eq!(parse_command(&names, "colorcorrect"), Command::Node("Color Correct"));
        assert_eq!(parse_command(&names, "print(1)"), Command::Script("print(1)".into()));
        assert_eq!(parse_command(&names, "   "), Command::Nothing);
    }
}

/// The gestures with real mouse and key events, on a headless engine (skipped without one).
#[cfg(test)]
mod gesture_tests {
    use super::*;
    use crate::thumbs::Thumbs;

    struct Rig {
        ctx: egui::Context,
        e: Engine,
        g: GraphUi,
        thumbs: Thumbs,
        origin: Pos2,
    }

    /// Read1 → Blur1 → Merge1 (on its B), a free Read2 on the right.
    fn rig() -> Option<(Rig, [usize; 4])> {
        let (mut e, _, _) = adam_render::headless_engine(256).ok()?;
        e.sources.push(adam_engine::Source::synthetic(256, 256));
        let rd = e.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let blur = e.graph.add("Blur1", NodeKind::Blur, vec![Some(rd)], [0.0, 200.0]);
        let m = e.graph.add("Merge1", NodeKind::Merge, vec![None, Some(blur)], [0.0, 400.0]);
        let rd2 = e.graph.add("Read2", NodeKind::read(0, String::new()), vec![], [400.0, 0.0]);
        let ctx = egui::Context::default();
        crate::theme::apply(&ctx);
        let mut r = Rig { ctx, e, g: GraphUi::new(None), thumbs: Thumbs::new(false), origin: Pos2::ZERO };
        r.frame(vec![], Default::default());
        r.frame(vec![], Default::default());
        Some((r, [rd, blur, m, rd2]))
    }

    impl Rig {
        fn frame(&mut self, events: Vec<egui::Event>, modifiers: egui::Modifiers) {
            let events: Vec<egui::Event> = std::iter::once(egui::Event::ModifiersChanged(modifiers)).chain(events).collect();
            let raw = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0))), events, ..Default::default() };
            let (ctx, e, g, thumbs) = (self.ctx.clone(), &mut self.e, &mut self.g, &self.thumbs);
            let mut origin = Pos2::ZERO;
            let _ = crate::test_frame(&ctx, raw, |ui| {
                origin = ui.available_rect_before_wrap().min;
                g.show(ui, e, thumbs);
            });
            self.origin = origin;
        }

        fn rect(&self, id: usize) -> Rect {
            self.g.rect_for(self.origin, self.e.graph.get(id).unwrap())
        }

        fn key(&mut self, key: egui::Key, modifiers: egui::Modifiers) {
            self.frame(vec![egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers }], modifiers);
            self.frame(vec![egui::Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers }], modifiers);
        }

        fn button(&mut self, at: Pos2, button: egui::PointerButton, pressed: bool, modifiers: egui::Modifiers) {
            self.frame(vec![egui::Event::PointerButton { pos: at, button, pressed, modifiers }], modifiers);
        }

        fn click(&mut self, at: Pos2, modifiers: egui::Modifiers) {
            self.frame(vec![egui::Event::PointerMoved(at)], modifiers);
            self.button(at, egui::PointerButton::Primary, true, modifiers);
            self.button(at, egui::PointerButton::Primary, false, modifiers);
            self.frame(vec![], Default::default());
        }

        /// The mouse resting over the graph's empty corner.
        fn hover(&mut self) {
            self.frame(vec![egui::Event::PointerMoved(Pos2::new(1100.0, 700.0))], Default::default());
        }
    }

    #[test]
    fn arrows_walk_the_tree() {
        let Some((mut r, [rd, blur, m, _])) = rig() else { return };
        r.g.focus_node(m);
        r.hover();
        r.key(egui::Key::ArrowUp, Default::default());
        assert_eq!(r.g.selected, Some(blur));
        r.key(egui::Key::ArrowUp, Default::default());
        assert_eq!(r.g.selected, Some(rd));
        assert_eq!(r.g.selection.len(), 1);
        r.key(egui::Key::ArrowDown, egui::Modifiers::SHIFT);
        assert_eq!(r.g.selected, Some(blur));
        assert_eq!(r.g.selection, [rd, blur].into_iter().collect(), "Shift adds to the selection");
    }

    #[test]
    fn ctrl_clicks_highlight_and_select_the_upstream() {
        let Some((mut r, [rd, blur, m, rd2])) = rig() else { return };
        let c = r.rect(m).center();
        r.click(c, egui::Modifiers::COMMAND);
        assert_eq!(r.g.nav.hi_set, [rd, blur, m].into_iter().collect());
        assert!(!r.g.selection.contains(&m), "a highlight, not a selection");
        let c = r.rect(m).center();
        r.click(c, egui::Modifiers::COMMAND | egui::Modifiers::SHIFT);
        assert_eq!(r.g.selection, [rd, blur, m].into_iter().collect());
        assert!(!r.g.selection.contains(&rd2));
        assert!(r.g.nav.hi_set.is_empty(), "selected, no more highlighted");
        // highlighted again, then a plain click elsewhere ends it
        let c = r.rect(blur).center();
        r.click(c, egui::Modifiers::COMMAND);
        assert_eq!(r.g.nav.hi_set, [rd, blur].into_iter().collect());
        let c = r.rect(rd2).center();
        r.click(c, Default::default());
        assert!(r.g.nav.hi_set.is_empty());
    }

    #[test]
    fn ctrl_alt_a_selects_the_connected_tree_only() {
        let Some((mut r, [rd, blur, m, rd2])) = rig() else { return };
        r.g.focus_node(rd);
        r.hover();
        r.key(egui::Key::A, egui::Modifiers::COMMAND | egui::Modifiers::ALT);
        assert_eq!(r.g.selection, [rd, blur, m].into_iter().collect());
        assert!(!r.g.selection.contains(&rd2), "Ctrl+Alt+A is not Ctrl+A");
    }

    #[test]
    fn right_click_while_dragging_a_wire_picks_the_next_input() {
        let Some((mut r, [_, _, m, rd2])) = rig() else { return };
        let from = GraphUi::output_pos(r.rect(rd2));
        let to = r.rect(m).center();
        let none = egui::Modifiers::default();
        r.frame(vec![egui::Event::PointerMoved(from)], none);
        r.button(from, egui::PointerButton::Primary, true, none);
        for k in 1..=10 {
            r.frame(vec![egui::Event::PointerMoved(from + (to - from) * (k as f32 / 10.0))], none);
        }
        // over the Merge: its nearest input is B (taken by Blur1); a right click goes to the next
        r.button(to, egui::PointerButton::Secondary, true, none);
        r.button(to, egui::PointerButton::Secondary, false, none);
        assert!(r.g.drag_from.is_some(), "the right button's release ends nothing");
        r.frame(vec![egui::Event::PointerMoved(to + Vec2::new(1.0, 0.0))], none);
        r.button(to, egui::PointerButton::Primary, false, none);
        r.frame(vec![], none);
        let n = r.e.graph.get(m).unwrap();
        assert_eq!(n.inputs[2], Some(rd2), "Read2 on the Merge's mask, B's next input: {:?}", n.inputs);
        assert!(r.g.search.is_none(), "no right-click list opened");
    }

    #[test]
    fn q_and_the_info_window() {
        let Some((mut r, [rd, blur, _, rd2])) = rig() else { return };
        r.g.focus_node(rd);
        r.hover();
        assert!(r.e.graph.get(rd).unwrap().show_file);
        r.key(egui::Key::Q, Default::default());
        // Read1 has no path: nothing shows, but its flag follows Q
        assert!(!r.e.graph.get(rd).unwrap().show_file);
        assert!(r.e.graph.get(rd2).unwrap().show_file, "only the selection");
        r.g.focus_node(blur);
        r.key(egui::Key::I, egui::Modifiers::ALT);
        let info = r.g.nav.info.as_ref().map(|w| w.info.clone()).expect("the info window");
        assert_eq!(info.class, "Blur");
        assert_eq!(info.format, (256, 256));
        assert_eq!(info.bbox, [0, 0, 256, 256]);
        r.key(egui::Key::Escape, Default::default());
        assert!(r.g.nav.info.is_none());
    }

    #[test]
    fn x_creates_a_node_by_its_name() {
        let Some((mut r, [_, _, m, _])) = rig() else { return };
        r.g.focus_node(m);
        r.hover();
        let before = r.e.graph.ids().count();
        // the key comes with its character, as from the keyboard
        let none = egui::Modifiers::default();
        r.frame(vec![egui::Event::Key { key: egui::Key::X, physical_key: None, pressed: true, repeat: false, modifiers: none }, egui::Event::Text("x".into())], none);
        r.frame(vec![egui::Event::Key { key: egui::Key::X, physical_key: None, pressed: false, repeat: false, modifiers: none }], none);
        assert!(r.g.nav.command.is_some());
        r.frame(vec![], Default::default());
        r.frame(vec![egui::Event::Text("Blur".into())], Default::default());
        assert_eq!(r.g.nav.command.as_ref().map(|c| c.text.as_str()), Some("Blur"), "the X itself is not typed");
        r.key(egui::Key::Enter, Default::default());
        assert!(r.g.nav.command.is_none());
        assert_eq!(r.e.graph.ids().count(), before + 1);
        let new = r.g.selected.unwrap();
        assert_eq!(r.e.graph.get(new).unwrap().kind, NodeKind::Blur);
        assert_eq!(r.e.graph.get(new).unwrap().inputs[0], Some(m), "below the active node");
    }

    #[test]
    fn x_runs_anything_else_as_python() {
        let Some((mut r, _)) = rig() else { return };
        r.hover();
        r.key(egui::Key::X, Default::default());
        r.frame(vec![], Default::default());
        r.frame(vec![egui::Event::Text("print(42)".into())], Default::default());
        r.key(egui::Key::Enter, Default::default());
        assert_eq!(r.g.nav.script_request.as_deref(), Some("print(42)"));
    }
}
