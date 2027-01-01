//! Properties panels: the panels kept open in the Properties tab (close one, or the one shown
//! with Esc over the tab, all of them with Ctrl+Shift+A or Alt+click on a close button, all but
//! one with Ctrl+click on its close button; Ctrl+A over the tab selects their nodes), a node's panel in a floating window of its own (Ctrl+Alt+click on the node), and
//! the node menu's entries of the viewers' lot (node buffer, floating panel, flipbook).

use crate::graph_ui::GraphUi;
use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};
use adam_engine::{Engine, Graph};
use eframe::egui;

/// Panels kept open at most: past it, the one opened longest ago closes.
pub const MAX_OPEN: usize = 10;

/// The open panels of the Properties tab and the floating ones.
#[derive(Default)]
pub struct Panels {
    /// Nodes whose panel is open in the Properties tab (uids), the most recently opened first.
    pub open: Vec<u64>,
    /// The selected node whose panel was closed: its settings are not shown until another node
    /// is selected (then selecting it again opens its panel again).
    pub closed_sel: Option<u64>,
    /// The selection last seen: a node newly selected opens its panel.
    seen: Option<u64>,
    /// Nodes whose panel floats in a window of its own (uids), in the order they were opened.
    pub floating: Vec<u64>,
}

impl Panels {
    /// Once a frame: the panels of nodes that left the scene close, a node newly selected opens
    /// its panel at the top.
    pub fn follow(&mut self, g: &Graph, selected: Option<usize>) {
        self.open.retain(|&u| g.find_uid(u).is_some());
        self.floating.retain(|&u| g.find_uid(u).is_some());
        let uid = selected.and_then(|i| g.get(i)).map(|n| n.uid);
        if uid != self.seen {
            self.seen = uid;
            self.closed_sel = None;
            if let Some(u) = uid {
                self.open_uid(u);
            }
        }
    }

    /// Opens node `uid`'s panel at the top (moved there when it was open).
    pub fn open_uid(&mut self, uid: u64) {
        self.open.retain(|&u| u != uid);
        self.open.insert(0, uid);
        self.open.truncate(MAX_OPEN);
        if self.closed_sel == Some(uid) {
            self.closed_sel = None;
        }
    }

    /// Closes node `uid`'s panel (`selected`: the selected node's uid).
    pub fn close(&mut self, uid: u64, selected: Option<u64>) {
        self.open.retain(|&u| u != uid);
        if selected == Some(uid) {
            self.closed_sel = Some(uid);
        }
    }

    /// Closes every panel (Ctrl+Shift+A).
    pub fn close_all(&mut self, selected: Option<u64>) {
        self.open.clear();
        self.closed_sel = selected;
    }

    /// Closes every panel but node `keep`'s (Ctrl+click on its close button).
    pub fn close_others(&mut self, keep: u64, selected: Option<u64>) {
        self.open.retain(|&u| u == keep);
        if selected.is_some_and(|s| s != keep) {
            self.closed_sel = selected;
        }
    }

    /// Does the Properties tab show the selected node's settings?
    pub fn shows(&self, selected: Option<u64>) -> bool {
        selected.is_some_and(|u| self.closed_sel != Some(u) && self.open.contains(&u))
    }

    /// The nodes whose panels are open (Ctrl+A over the Properties tab selects them).
    pub fn open_nodes(&self, g: &Graph) -> Vec<usize> {
        self.open.iter().filter_map(|&u| g.find_uid(u)).collect()
    }

    /// Node `uid`'s panel in a floating window (again: that window comes to the front).
    pub fn float(&mut self, uid: u64) {
        if !self.floating.contains(&uid) {
            self.floating.push(uid);
        }
    }
}

/// The node menu's entries of this lot: the node buffer, the floating panel, the flipbook.
pub fn node_menu(ui: &mut egui::Ui, gui: &mut GraphUi, engine: &mut Engine, id: usize) {
    ui.separator();
    let on = engine.graph.is_buffered(id);
    let label = if on { t("Release the node buffer") } else { t("Buffer the node's output") };
    if ui
        .add(egui::Button::new(label).shortcut_text(keys::menu_label(Act::NodeBuffer)))
        .on_hover_text(t("Keeps the node's output in memory: the nodes above it are not computed again while you work below it."))
        .clicked()
    {
        engine.graph.toggle_buffer(id);
        gui.acted = true;
        ui.close();
    }
    if ui.add(egui::Button::new(t("Properties in a floating window")).shortcut_text("Ctrl+Alt+click")).clicked() {
        gui.float_request = Some(id);
        ui.close();
    }
    if ui.add(egui::Button::new(t("Flipbook")).shortcut_text(keys::menu_label(Act::Flipbook))).on_hover_text(t("Renders the node's frame range into memory in the background and plays it at real-time speed.")).clicked() {
        gui.flipbook_request = Some(id);
        ui.close();
    }
}

/// The node buffer's tag astride the node's top left corner (Ctrl+B).
pub fn buffer_badge(painter: &egui::Painter, r: egui::Rect, z: f32, show_text: bool) {
    let pal = crate::gear_theme::look().pal;
    let size = egui::vec2(16.0, 12.0) * z.max(0.6);
    let tag = egui::Rect::from_center_size(egui::pos2(r.min.x + 4.0 * z, r.min.y + 2.0 * z), size);
    let ink = egui::Color32::from_rgb(70, 190, 230);
    painter.rect_filled(tag, 3.0 * z, ink);
    painter.rect_stroke(tag, 3.0 * z, egui::Stroke::new(1.0, egui::Color32::from_black_alpha(160)), egui::StrokeKind::Outside);
    if show_text {
        painter.text(tag.center(), egui::Align2::CENTER_CENTER, "B", egui::FontId::new((9.0 * z).max(6.0), crate::theme::bold_family()), pal.on_accent);
    }
}

/// What a row of the open panels asked for.
#[derive(Debug, PartialEq)]
pub enum RowAction {
    Select(usize),
    Close(u64),
    CloseOthers(u64),
    CloseAll,
}

/// Esc over the Properties tab closes the panel shown when the pointer is over the tab, no text
/// is typed, a panel is shown and nothing else takes Esc this frame (`others`: a menu, a popup
/// or a dialog open, the brush on, a tracking, Matte or render run going on: Esc is theirs).
pub fn esc_closes_panel(over: bool, typing: bool, shown: bool, others: bool) -> bool {
    over && !typing && shown && !others
}

/// The open panels as a list at the top of the Properties tab: each node's name on its colour,
/// the shown one in the accent; a click shows it (selects its node), its cross closes it, Ctrl +
/// click on the cross closes all the others, Alt + click all of them.
pub fn open_rows(ui: &mut egui::Ui, g: &Graph, open: &[u64], shown: Option<u64>) -> Option<RowAction> {
    let pal = crate::gear_theme::look().pal;
    let mut act = None;
    for &uid in open {
        let Some(id) = g.find_uid(uid) else { continue };
        let Some(n) = g.get(id) else { continue };
        let colour = n.color.map(|c| egui::Color32::from_rgb(c[0], c[1], c[2])).unwrap_or_else(|| crate::graph_ui::kind_color(&n.kind));
        let current = shown == Some(uid);
        let w = ui.available_width();
        let (r, resp) = ui.allocate_exact_size(egui::vec2(w, 22.0), egui::Sense::click());
        let p = ui.painter();
        if current || resp.hovered() {
            p.rect_filled(r, 4.0, if current { pal.raised } else { pal.raised.gamma_multiply(0.6) });
        }
        p.rect_filled(egui::Rect::from_min_size(r.min + egui::vec2(2.0, 4.0), egui::vec2(4.0, r.height() - 8.0)), 2.0, colour);
        let ink = if current { pal.accent } else { pal.ink };
        let text = format!("{}  ·  {}", n.name, crate::workflow_ui::type_name(&n.kind));
        let galley = p.layout_no_wrap(text, egui::FontId::proportional(12.5), ink);
        let clip = egui::Rect::from_min_max(r.min, egui::pos2(r.max.x - 26.0, r.max.y));
        p.with_clip_rect(clip).galley(egui::pos2(r.min.x + 12.0, r.center().y - galley.size().y * 0.5), galley, ink);
        let close = egui::Rect::from_center_size(egui::pos2(r.max.x - 12.0, r.center().y), egui::vec2(20.0, 20.0));
        let tip = t("Close this panel · Ctrl+click: close all the others · Alt+click or Ctrl+Shift+A: close them all");
        let x = ui.scope_builder(egui::UiBuilder::new().max_rect(close), |ui| crate::icons::button(ui, "fermer", 10.0, tip)).inner;
        if x.clicked() {
            let m = ui.input(|i| i.modifiers);
            act = Some(if m.alt && !m.command {
                RowAction::CloseAll
            } else if m.command {
                RowAction::CloseOthers(uid)
            } else {
                RowAction::Close(uid)
            });
        } else if resp.clicked() {
            act = Some(RowAction::Select(id));
        }
    }
    act
}

impl crate::App {
    /// Once a frame, before the panels are drawn: the open panels follow the selection, a node
    /// asked to float gets its window.
    pub(crate) fn panels_frame(&mut self) {
        self.panels.follow(&self.engine.graph, self.graph_ui.selected);
        if let Some(id) = self.graph_ui.float_request.take() {
            if let Some(uid) = self.engine.graph.get(id).map(|n| n.uid) {
                self.panels.float(uid);
                // brought to the front
                self.panels_front = Some(uid);
            }
        }
    }

    /// The selected node's uid.
    pub(crate) fn selected_uid(&self) -> Option<u64> {
        self.graph_ui.selected.and_then(|i| self.engine.graph.get(i)).map(|n| n.uid)
    }

    /// Ctrl+Shift+A: every panel closed.
    pub(crate) fn close_all_panels(&mut self) {
        let sel = self.selected_uid();
        self.panels.close_all(sel);
        self.message = t("Properties panels closed").into();
    }

    /// The open panels' list at the top of the Properties tab, and Ctrl+A over the tab. Returns
    /// whether the selected node's settings are shown below it.
    pub(crate) fn panels_header(&mut self, ui: &mut egui::Ui) -> bool {
        let sel = self.selected_uid();
        let shows = self.panels.shows(sel);
        if !self.panels.open.is_empty() {
            let shown = if shows { sel } else { None };
            match open_rows(ui, &self.engine.graph, &self.panels.open, shown) {
                Some(RowAction::Select(id)) => {
                    self.graph_ui.selection = [id].into_iter().collect();
                    self.graph_ui.selected = Some(id);
                    if let Some(u) = self.engine.graph.get(id).map(|n| n.uid) {
                        self.panels.open_uid(u);
                    }
                }
                Some(RowAction::Close(u)) => self.panels.close(u, sel),
                Some(RowAction::CloseOthers(u)) => self.panels.close_others(u, sel),
                Some(RowAction::CloseAll) => self.close_all_panels(),
                None => {}
            }
            ui.add_space(6.0);
        }
        // Ctrl+A over the panel: the nodes whose panels are open, selected
        let over = ui.rect_contains_pointer(ui.max_rect());
        let typing = crate::graph_ui::text_field_focused(ui.ctx());
        // Esc over the panel: the panel shown closes, unless Esc is something else's now
        let ctx = ui.ctx().clone();
        let others = egui::Popup::is_any_open(&ctx) || ctx.memory(|m| m.top_modal_layer()).is_some() || self.brush.on || self.track_run.is_some() || self.matte.run.is_some() || self.render_run.is_some();
        if esc_closes_panel(over, typing, self.panels.shows(sel), others) && ui.input_mut(|i| keys::consume(i, Act::ClosePanel)) {
            if let Some(u) = sel {
                self.panels.close(u, sel);
            }
        }
        if over && !typing && ui.input(|i| keys::pressed(i, Act::SelectOpenPanels)) {
            let ids = self.panels.open_nodes(&self.engine.graph);
            if !ids.is_empty() {
                self.graph_ui.selection = ids.iter().copied().collect();
                self.graph_ui.selected = ids.first().copied();
                self.message = fill(t("{} node(s) selected: those whose panels are open"), &[&ids.len()]);
            }
        }
        self.panels.shows(self.selected_uid())
    }

    /// The floating panels: one window each, its node's settings, closed by its cross.
    pub(crate) fn floating_panels(&mut self, ctx: &egui::Context) {
        let front = self.panels_front.take();
        for uid in self.panels.floating.clone() {
            let Some(id) = self.engine.graph.find_uid(uid) else { continue };
            let Some(name) = self.engine.graph.get(id).map(|n| n.name.clone()) else { continue };
            let mut open = true;
            let wid = egui::Id::new(("adam_float_panel", uid));
            if front == Some(uid) {
                ctx.move_to_top(egui::LayerId::new(egui::Order::Middle, wid));
            }
            egui::Window::new(fill(t("{} (properties)"), &[&name]))
                .id(wid)
                .open(&mut open)
                .default_size([400.0, 560.0])
                .resizable(true)
                .collapsible(true)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                        ui.push_id(("float_panel", uid), |ui| {
                            let right = ui.max_rect().right();
                            ui.data_mut(|d| d.insert_temp(egui::Id::new(crate::PANEL_RIGHT), right));
                            let locked = self.graph_ui.locked.contains_key(&id);
                            ui.add_enabled_ui(!locked, |ui| self.node_properties(ui, id));
                            ui.data_mut(|d| d.remove_temp::<f32>(egui::Id::new(crate::PANEL_RIGHT)));
                        });
                    });
                });
            if !open {
                self.panels.floating.retain(|&u| u != uid);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::NodeKind;

    fn graph3() -> (Graph, [usize; 3]) {
        let mut g = Graph::default();
        let a = g.add("A", NodeKind::Dot, vec![], [0.0, 0.0]);
        let b = g.add("B", NodeKind::Dot, vec![], [0.0, 0.0]);
        let c = g.add("C", NodeKind::Dot, vec![], [0.0, 0.0]);
        (g, [a, b, c])
    }

    /// Selecting nodes opens their panels, the last one at the top; closing the selected one's
    /// panel hides its settings until another node is selected, then itself again.
    #[test]
    fn panels_open_with_the_selection_and_close() {
        let (g, [a, b, c]) = graph3();
        let uid = |i: usize| g.get(i).unwrap().uid;
        let mut p = Panels::default();
        for i in [a, b, c] {
            p.follow(&g, Some(i));
        }
        assert_eq!(p.open, vec![uid(c), uid(b), uid(a)]);
        assert!(p.shows(Some(uid(c))));
        // the selected node's panel closed: not shown, the others stay
        p.close(uid(c), Some(uid(c)));
        assert!(!p.shows(Some(uid(c))));
        assert_eq!(p.open, vec![uid(b), uid(a)]);
        p.follow(&g, Some(c));
        assert!(!p.shows(Some(uid(c))), "still closed while the same node stays selected");
        p.follow(&g, Some(a));
        p.follow(&g, Some(c));
        assert!(p.shows(Some(uid(c))), "selected again: open again");
        assert_eq!(p.open[0], uid(c));
    }

    /// Ctrl+click on a close button keeps that panel only; Ctrl+Shift+A closes them all; Ctrl+A
    /// selects the nodes of the open panels.
    #[test]
    fn close_all_and_all_but_one() {
        let (g, [a, b, c]) = graph3();
        let uid = |i: usize| g.get(i).unwrap().uid;
        let mut p = Panels::default();
        for i in [a, b, c] {
            p.follow(&g, Some(i));
        }
        let mut sel: Vec<usize> = p.open_nodes(&g);
        sel.sort();
        assert_eq!(sel, vec![a, b, c]);
        p.close_others(uid(b), Some(uid(c)));
        assert_eq!(p.open, vec![uid(b)]);
        assert!(!p.shows(Some(uid(c))), "the selected node's panel was one of the others");
        assert!(p.shows(Some(uid(b))));
        p.close_all(Some(uid(c)));
        assert!(p.open.is_empty() && !p.shows(Some(uid(c))));
        assert!(p.open_nodes(&g).is_empty());
    }

    /// Esc closes the panel shown only when nothing else takes it: the pointer elsewhere, text
    /// being typed, a menu, dialog, brush or run going on keep Esc for themselves.
    #[test]
    fn esc_goes_to_the_panel_last() {
        assert!(esc_closes_panel(true, false, true, false));
        assert!(!esc_closes_panel(false, false, true, false), "pointer not over the Properties tab");
        assert!(!esc_closes_panel(true, true, true, false), "a text field takes Esc");
        assert!(!esc_closes_panel(true, false, false, false), "no panel shown");
        assert!(!esc_closes_panel(true, false, true, true), "a menu, dialog, brush or run takes Esc");
        // and the shown panel is the one closed
        let (g, [a, b, _]) = graph3();
        let uid = |i: usize| g.get(i).unwrap().uid;
        let mut p = Panels::default();
        p.follow(&g, Some(a));
        p.follow(&g, Some(b));
        p.close(uid(b), Some(uid(b)));
        assert_eq!(p.open, vec![uid(a)]);
        assert!(!p.shows(Some(uid(b))));
    }

    /// A node removed from the scene closes its panels, open or floating; at most MAX_OPEN stay.
    #[test]
    fn removed_nodes_and_the_limit() {
        let (mut g, [a, b, _]) = graph3();
        let mut p = Panels::default();
        p.follow(&g, Some(a));
        p.float(g.get(b).unwrap().uid);
        p.float(g.get(b).unwrap().uid);
        assert_eq!(p.floating.len(), 1);
        g.remove(b);
        g.remove(a);
        p.follow(&g, None);
        assert!(p.open.is_empty() && p.floating.is_empty());
        for k in 0..(MAX_OPEN as u64 + 3) {
            p.open_uid(1000 + k);
        }
        assert_eq!(p.open.len(), MAX_OPEN);
        assert_eq!(p.open[0], 1000 + MAX_OPEN as u64 + 2);
    }
}
