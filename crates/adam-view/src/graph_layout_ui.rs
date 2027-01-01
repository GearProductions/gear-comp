//! The Node Graph's layout commands, keys and menus (mouse over the graph): auto-place (L),
//! splay onto the last / first selected node (U / Shift+U) or onto its A input (Alt+U /
//! Alt+Shift+U), connect backward onto A (Alt+Shift+Y; Shift+Y is graph_ui's Y), swap A and B
//! (Shift+X), move a node up / down its branch (Ctrl+Up / Ctrl+Down), duplicate as a new branch
//! (Alt+B), and the node creation keys with Shift added (the node as a new branch of the
//! selected one) or Ctrl added (the node in place of the selected one). The graph edits are
//! adam_engine::graph_edit's; here the selection's order, the keys and the messages.

use super::*;
use adam_engine::graph_edit::{self, MoveRefused};

/// A layout command (keys, Edit > Node layout, the node's right-click menu).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutCmd {
    /// L: the selected nodes (all of them without selection) placed under their inputs.
    AutoPlace,
    /// U (last selected), Shift+U (first selected): the other selected nodes feed its inputs;
    /// with Alt, its A input (Merges added for the others).
    Splay { first: bool, to_a: bool },
    /// Shift+Y: the last selected node feeds the others (their main input replaced).
    ConnectBackward,
    /// Alt+Shift+Y: the same into their A input.
    ConnectBackwardA,
    /// Shift+X: A and B inputs swapped.
    SwapAB,
    /// Ctrl+Up / Ctrl+Down: the active node changes places with the one above / below it.
    MoveUp,
    MoveDown,
    /// Alt+B: the selection copied as a new branch reading the same inputs.
    Branch,
}

impl LayoutCmd {
    /// The menu entries: command, text.
    pub const MENU: [(LayoutCmd, &'static str); 11] = [
        (LayoutCmd::AutoPlace, "Auto-place nodes"),
        (LayoutCmd::Splay { first: false, to_a: false }, "Splay onto the last selected"),
        (LayoutCmd::Splay { first: true, to_a: false }, "Splay onto the first selected"),
        (LayoutCmd::Splay { first: false, to_a: true }, "Splay onto the last selected's A input"),
        (LayoutCmd::Splay { first: true, to_a: true }, "Splay onto the first selected's A input"),
        (LayoutCmd::ConnectBackward, "Connect backward"),
        (LayoutCmd::ConnectBackwardA, "Connect backward onto A"),
        (LayoutCmd::SwapAB, "Swap A and B inputs"),
        (LayoutCmd::MoveUp, "Move up the branch"),
        (LayoutCmd::MoveDown, "Move down the branch"),
        (LayoutCmd::Branch, "Duplicate as a new branch"),
    ];

    /// The command's action in the shortcut table. Connect backward is Y's, tapped with Shift
    /// (`Act::TapOrCutY`, a fixed key).
    pub fn act(self) -> Option<Act> {
        Some(match self {
            LayoutCmd::AutoPlace => Act::AutoPlace,
            LayoutCmd::Splay { first: false, to_a: false } => Act::SplayLast,
            LayoutCmd::Splay { first: true, to_a: false } => Act::SplayFirst,
            LayoutCmd::Splay { first: false, to_a: true } => Act::SplayLastA,
            LayoutCmd::Splay { first: true, to_a: true } => Act::SplayFirstA,
            LayoutCmd::ConnectBackward => return None,
            LayoutCmd::ConnectBackwardA => Act::ConnectBackwardA,
            LayoutCmd::SwapAB => Act::SwapAB,
            LayoutCmd::MoveUp => Act::MoveUpBranch,
            LayoutCmd::MoveDown => Act::MoveDownBranch,
            LayoutCmd::Branch => Act::DuplicateBranch,
        })
    }

    /// The key shown beside the command in a menu.
    pub fn key_label(self) -> String {
        match self.act() {
            Some(a) => keys::menu_label(a),
            None => "Shift+Y".into(),
        }
    }
}

/// How a node made from its creation key goes in: connected below the selected node (the key
/// alone, Tab), as a new branch of it (Shift added), in its place (Ctrl added).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreateAs {
    Below,
    Branch,
    Replace,
}

/// The layout command of the keys just pressed (ConnectBackward stays Y's: graph_ui).
pub fn layout_key(i: &egui::InputState) -> Option<LayoutCmd> {
    LayoutCmd::MENU.iter().map(|(c, _)| *c).find(|c| c.act().is_some_and(|a| keys::pressed(i, a)))
}

/// The key combination just pressed, if any.
fn pressed_combo(i: &egui::InputState) -> Option<crate::shortcuts::Combo> {
    i.events.iter().find_map(|e| match e {
        egui::Event::Key { key, pressed: true, modifiers, .. } => Some(crate::shortcuts::Combo { ctrl: modifiers.command, shift: modifiers.shift, alt: modifiers.alt, key: *key, pad: false }),
        _ => None,
    })
}

/// A node creation key with Shift added (`Branch`) or Ctrl added (`Replace`): the node's name. A
/// combination that is itself a node's key, or one of Gear Comp's shortcuts, keeps that meaning.
pub fn key_variant(keys: &std::collections::BTreeMap<String, String>, pressed: crate::shortcuts::Combo) -> Option<(String, CreateAs)> {
    use crate::shortcuts::{Combo, Who};
    let parsed: Vec<(&String, Combo)> = keys.iter().filter_map(|(n, k)| Combo::parse(k).map(|c| (n, c))).collect();
    let taken = keys::keymap().clash(&Default::default(), Who::Node(""), pressed).is_some();
    if parsed.iter().any(|(_, c)| *c == pressed) || taken {
        return None;
    }
    // Ctrl added to a key (which may have Shift itself), else Shift added to one
    let tries = [(pressed.ctrl, Combo { ctrl: false, ..pressed }, CreateAs::Replace), (pressed.shift && !pressed.ctrl, Combo { shift: false, ..pressed }, CreateAs::Branch)];
    tries.into_iter().filter(|(on, _, _)| *on).find_map(|(_, base, how)| parsed.iter().find(|(_, c)| *c == base).map(|(n, _)| ((*n).clone(), how)))
}

/// The node creation key variant just pressed (see `key_variant`).
pub fn node_key_variant(keys: &std::collections::BTreeMap<String, String>, i: &egui::InputState) -> Option<(String, CreateAs)> {
    key_variant(keys, pressed_combo(i)?)
}

impl GraphUi {
    /// A node's size in graph units as it is drawn (thumbnail and label line included).
    fn layout_size(&self, n: &adam_engine::Node) -> [f32; 2] {
        if n.kind == NodeKind::Dot {
            [2.0 * DOT_R, 2.0 * DOT_R]
        } else {
            [NODE_W, self.body_h(n)]
        }
    }

    /// Follows the order in which the nodes joined the selection (first / last selected): those
    /// that left it are dropped, the new ones added at the end (several at once, by a selection
    /// box, in reading order, the active node last).
    pub(super) fn sync_sel_order(&mut self, graph: &adam_engine::Graph) {
        let sel = &self.selection;
        self.sel_order.retain(|i| sel.contains(i));
        let mut new: Vec<usize> = sel.iter().copied().filter(|i| !self.sel_order.contains(i)).collect();
        let key = |i: usize| (self.selected == Some(i), graph.get(i).map(|n| (n.pos[1], n.pos[0])).unwrap_or_default());
        new.sort_by(|&a, &b| key(a).partial_cmp(&key(b)).unwrap_or(std::cmp::Ordering::Equal));
        self.sel_order.extend(new);
    }

    /// The selection in the order it was made, the active node (the last clicked, as for Y) last.
    fn ordered_selection(&self) -> Vec<usize> {
        let mut v = self.sel_order.clone();
        if let Some(s) = self.selected.filter(|s| v.contains(s)) {
            v.retain(|&i| i != s);
            v.push(s);
        }
        v
    }

    /// The layout keys, mouse over the graph. A key the user gave a node to create keeps that
    /// meaning.
    pub(super) fn handle_layout_keys(&mut self, ui: &egui::Ui, engine: &mut Engine, hovered: bool, typing: bool) {
        if typing || !hovered || self.paint_keys {
            return;
        }
        let cmd = ui.input(|i| {
            let mine = pressed_combo(i).is_some_and(|p| self.node_keys.values().any(|k| crate::shortcuts::Combo::parse(k) == Some(p)));
            if mine {
                None
            } else {
                layout_key(i)
            }
        });
        if let Some(c) = cmd {
            self.run_layout(engine, c);
        }
    }

    /// Runs a layout command on the selection.
    pub(super) fn run_layout(&mut self, engine: &mut Engine, cmd: LayoutCmd) {
        self.acted = true;
        let order = self.ordered_selection();
        let names = |g: &adam_engine::Graph, ids: &[usize]| ids.iter().filter_map(|&i| g.get(i).map(|n| n.name.clone())).collect::<Vec<_>>().join(", ");
        match cmd {
            LayoutCmd::AutoPlace => {
                let ids: Vec<usize> = if order.is_empty() { self.selected.into_iter().collect() } else { order };
                let ids = if ids.is_empty() { engine.graph.ids().collect() } else { ids };
                let moved = graph_edit::auto_place(&mut engine.graph, &ids, &|n| self.layout_size(n));
                self.notice = Some(fill(t("Auto-place: {} node(s) moved"), &[&moved]));
            }
            LayoutCmd::Splay { first, to_a } => {
                if order.len() < 2 {
                    self.notice = Some(t("Splay: select the nodes to connect, then the node that takes them (Shift+U: that node first)").into());
                    return;
                }
                let target = if first { order[0] } else { order[order.len() - 1] };
                let sources: Vec<usize> = order.iter().copied().filter(|&i| i != target).collect();
                let (w, made) = if to_a {
                    graph_edit::splay_to_a(&mut engine.graph, target, &sources, &|n| self.layout_size(n))
                } else {
                    (graph_edit::splay(&mut engine.graph, target, &sources), Vec::new())
                };
                let mut parts = Vec::new();
                if !w.connected.is_empty() {
                    parts.push(fill(t("Splay: {} → {}"), &[&names(&engine.graph, &w.connected), &names(&engine.graph, &[target])]));
                }
                if !made.is_empty() {
                    parts.push(fill(t("{} Merge(s) added"), &[&made.len()]));
                }
                if !w.left.is_empty() {
                    parts.push(fill(t("not connected: {} (no input left, or it would make a loop)"), &[&names(&engine.graph, &w.left)]));
                }
                self.notice = Some(parts.join(" · "));
            }
            LayoutCmd::ConnectBackward => self.connect_selection(engine, true),
            LayoutCmd::ConnectBackwardA => {
                if order.len() < 2 {
                    self.notice = Some(t("Connect backward: select the nodes to feed, then the source").into());
                    return;
                }
                let src = order[order.len() - 1];
                let w = graph_edit::connect_to_a(&mut engine.graph, src, &order[..order.len() - 1]);
                let mut parts = Vec::new();
                if !w.connected.is_empty() {
                    parts.push(fill(t("Connect backward onto A: {} → {}"), &[&names(&engine.graph, &[src]), &names(&engine.graph, &w.connected)]));
                }
                if !w.left.is_empty() {
                    parts.push(fill(t("not connected: {} (no input left, or it would make a loop)"), &[&names(&engine.graph, &w.left)]));
                }
                self.notice = Some(parts.join(" · "));
            }
            LayoutCmd::SwapAB => {
                let ids: Vec<usize> = if order.is_empty() { self.selected.into_iter().collect() } else { order };
                let n = ids.iter().filter(|&&i| graph_edit::swap_ab(&mut engine.graph, i)).count();
                self.notice = Some(if n == 0 { t("Shift+X: no node with A and B inputs selected").into() } else { fill(t("A and B swapped on {} node(s)"), &[&n]) });
            }
            LayoutCmd::MoveUp | LayoutCmd::MoveDown => {
                let one = self.selected.filter(|_| order.len() <= 1).or(if order.len() == 1 { Some(order[0]) } else { None });
                let Some(id) = one else {
                    self.notice = Some(t("Select one node to move along its branch").into());
                    return;
                };
                let up = cmd == LayoutCmd::MoveUp;
                let size = |n: &adam_engine::Node| self.layout_size(n);
                let r = if up { graph_edit::move_up(&mut engine.graph, id, &size) } else { graph_edit::move_down(&mut engine.graph, id, &size) };
                let name = names(&engine.graph, &[id]);
                self.notice = Some(match r {
                    Ok(other) => fill(if up { t("{} moved above {}") } else { t("{} moved below {}") }, &[&name, &names(&engine.graph, &[other])]),
                    Err(MoveRefused::Top) => fill(t("Nothing above {} to change places with"), &[&name]),
                    Err(MoveRefused::Bottom) => fill(t("Nothing below {} to change places with"), &[&name]),
                    Err(MoveRefused::Shared) => fill(t("{}: the node above also feeds other nodes, they would change too"), &[&name]),
                    Err(MoveRefused::Branches) => fill(t("{} feeds several nodes (or a side input): no single way down"), &[&name]),
                });
            }
            LayoutCmd::Branch => {
                if order.is_empty() {
                    self.notice = Some(t("Select the nodes to duplicate as a new branch").into());
                    return;
                }
                let made = graph_edit::branch_copy(&mut engine.graph, &order, &|n| self.layout_size(n));
                if let Some(made) = made {
                    if made.iter().any(|&i| matches!(engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. }))) {
                        engine.resolve_reads();
                    }
                    self.notice = Some(fill(t("{} node(s) duplicated as a new branch"), &[&made.len()]));
                    self.selection = made.iter().copied().collect();
                    self.selected = made.last().copied();
                    self.sel_order = made;
                }
            }
        }
    }

    /// A node of `kind` made as a new branch of the selected node (under it, beside what it
    /// already feeds) or in its place (its inputs, what it fed, its place; the old node deleted).
    /// Without a selected node, or `Below`: as the creation key alone does.
    pub(super) fn create_as(&mut self, engine: &mut Engine, origin: Pos2, kind: NodeKind, how: CreateAs, at: Pos2) {
        let sel = self.selected.filter(|&s| engine.graph.get(s).is_some());
        let Some(sel) = sel.filter(|_| how != CreateAs::Below) else {
            let below = sel.and_then(|s| engine.graph.get(s)).map(|n| self.to_screen(origin, [n.pos[0] + NODE_W * 0.5, n.pos[1] + self.body_h(n) + 50.0]));
            match below {
                Some(p) => self.create_node(engine, origin, kind, p, true),
                None => self.create_node(engine, origin, kind, at, false),
            }
            return;
        };
        match how {
            CreateAs::Below => {}
            CreateAs::Branch => {
                let p = graph_edit::branch_place(&engine.graph, sel, &|n| self.layout_size(n));
                let at = self.to_screen(origin, p);
                self.create_node(engine, origin, kind, at, false);
            }
            CreateAs::Replace => {
                // made unconnected, then given the old node's wires and place
                let at = engine.graph.get(sel).map(|n| self.to_screen(origin, n.pos)).unwrap_or(at);
                self.selected = None;
                self.selection.clear();
                self.create_node(engine, origin, kind, at, false);
                match self.selected {
                    Some(new) if graph_edit::replace_node(&mut engine.graph, sel, new) => {
                        if self.viewed == Some(sel) {
                            self.viewed = Some(new);
                        }
                        let name = engine.graph.get(new).map(|n| n.name.clone()).unwrap_or_default();
                        self.notice = Some(fill(t("{} put in place of the selected node"), &[&name]));
                    }
                    _ => {
                        self.selected = Some(sel);
                        self.selection = [sel].into_iter().collect();
                    }
                }
            }
        }
        self.acted = true;
    }
}

/// The layout entries of a menu (Edit, a node's right click): the command clicked.
pub fn layout_menu(ui: &mut egui::Ui) -> Option<LayoutCmd> {
    let mut out = None;
    for (k, (c, text)) in LayoutCmd::MENU.iter().enumerate() {
        if matches!(k, 1 | 5 | 7 | 8 | 10) {
            ui.separator();
        }
        let label = t(text);
        let r = ui.add(egui::Button::new(label).shortcut_text(c.key_label()));
        crate::guide_ui::mark_response(ui, label, &r);
        if r.clicked() {
            out = Some(*c);
            ui.close();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shortcuts::Combo;

    #[test]
    fn creation_key_variants() {
        let keys: std::collections::BTreeMap<String, String> =
            [("Grade", "G"), ("Merge", "M"), ("Blur", "Shift+G"), ("AddMix", "Shift+A"), ("Defocus", "Shift+J")].into_iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        let c = |s: &str| Combo::parse(s).unwrap();
        assert_eq!(key_variant(&keys, c("Shift+M")), Some(("Merge".into(), CreateAs::Branch)));
        // Ctrl+G groups the selection: a key the table already gives keeps its action
        assert_eq!(key_variant(&keys, c("Ctrl+G")), None);
        assert_eq!(key_variant(&keys, c("Ctrl+M")), Some(("Merge".into(), CreateAs::Replace)));
        // a node's own key keeps creating that node
        assert_eq!(key_variant(&keys, c("Shift+G")), None);
        assert_eq!(key_variant(&keys, c("G")), None);
        // Ctrl+Shift+A would be Ctrl added to AddMix's key, but Ctrl+A (Shift allowed) selects all
        assert_eq!(key_variant(&keys, c("Ctrl+Shift+A")), None);
        assert_eq!(key_variant(&keys, c("Ctrl+Shift+M")), None, "neither Shift+M nor Ctrl+M is a key");
        assert_eq!(key_variant(&keys, c("Ctrl+Shift+J")), Some(("Defocus".into(), CreateAs::Replace)));
        // Ctrl+Shift+G converts a gizmo to a group
        assert_eq!(key_variant(&keys, c("Ctrl+Shift+G")), None);
        // Gear Comp's own shortcuts are never taken (Ctrl+A selects all)
        let keys: std::collections::BTreeMap<String, String> = [("Grade", "N"), ("Merge", "Alt+V")].into_iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        assert_eq!(key_variant(&keys, c("Shift+N")), None, "Shift+N makes a note");
        assert_eq!(key_variant(&keys, c("Ctrl+N")), None, "Ctrl+N is a new scene");
        assert_eq!(key_variant(&keys, c("Shift+Alt+V")), Some(("Merge".into(), CreateAs::Branch)));
    }

    #[test]
    fn layout_keys_are_in_the_table() {
        use crate::shortcuts::Context;
        let want = [
            (LayoutCmd::AutoPlace, "L"),
            (LayoutCmd::Splay { first: false, to_a: false }, "U"),
            (LayoutCmd::Splay { first: true, to_a: false }, "Shift+U"),
            (LayoutCmd::Splay { first: false, to_a: true }, "Alt+U"),
            (LayoutCmd::Splay { first: true, to_a: true }, "Alt+Shift+U"),
            (LayoutCmd::ConnectBackwardA, "Alt+Shift+Y"),
            (LayoutCmd::SwapAB, "Shift+X"),
            (LayoutCmd::MoveUp, "Ctrl+Up"),
            (LayoutCmd::MoveDown, "Ctrl+Down"),
            (LayoutCmd::Branch, "Alt+B"),
        ];
        for (cmd, key) in want {
            let a = cmd.act().unwrap();
            assert_eq!(a.def().ctx, &[Context::NodeGraph], "{key}");
            assert_eq!(keys::Keymap::DEFAULT.combos(a), vec![Combo::parse(key).unwrap()], "{key}");
        }
        assert_eq!(LayoutCmd::ConnectBackward.act(), None, "Shift+Y is Y's");
    }

    #[test]
    fn selection_order_follows_the_clicks() {
        let mut e = adam_engine::Graph::default();
        let a = e.add("A", NodeKind::Blur, vec![None], [0.0, 300.0]);
        let b = e.add("B", NodeKind::Blur, vec![None], [0.0, 100.0]);
        let c = e.add("C", NodeKind::Blur, vec![None], [0.0, 200.0]);
        let mut g = GraphUi::new(None);
        let click = |g: &mut GraphUi, sel: &[usize], active: usize| {
            g.selection = sel.iter().copied().collect();
            g.selected = Some(active);
            g.sync_sel_order(&e);
        };
        // clicked one after the other: that order, whatever the positions
        click(&mut g, &[a], a);
        click(&mut g, &[a, c], c);
        click(&mut g, &[a, c, b], b);
        assert_eq!(g.ordered_selection(), vec![a, c, b]);
        // the active node is the last one
        g.selected = Some(c);
        assert_eq!(g.ordered_selection(), vec![a, b, c]);
        // a node left out of the selection leaves the order
        click(&mut g, &[a, b], b);
        assert_eq!(g.sel_order, vec![a, b]);
        // a box selection: reading order, top first, the active node last
        g.sel_order.clear();
        click(&mut g, &[a, b, c], b);
        assert_eq!(g.sel_order, vec![c, a, b]);
    }
}
