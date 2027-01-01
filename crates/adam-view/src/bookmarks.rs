//! Node bookmarks, saved graph locations and zooms to a set percentage:
//! - over the Node Graph, Ctrl+Shift+B bookmarks the selected nodes (pressed again: the bookmark
//!   goes); J lists the bookmarked nodes with a search field, Enter or a click jumps to one
//!   (selected and framed);
//! - Ctrl+F7 to Ctrl+F10 keep the graph's view (the point at its centre and its zoom) in the
//!   scene, Shift+F7 to Shift+F10 go back to it;
//! - over the graph or the viewer, Ctrl+1 to Ctrl+9 zoom in to 100 % to 900 % and Alt+1 to
//!   Alt+9 zoom out to 100 % to 1/9 (Alt+0: 1/10), around the mouse (Ctrl+0 stays the interface
//!   scale's reset, taken by egui before any shortcut);
//! - over the viewer, Shift+H fills the viewer with the image (no empty band, the image cut on
//!   one side) and Alt+Z locks the zoom: a new image, or a scene opened, keeps it.
//!
//! The keys are read in `handle_bookmark_keys` (graph) and `handle_viewer_zoom_keys` (viewer).

use crate::graph_ui::{GraphCmd, GraphUi};
use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};
use adam_engine::{Engine, Graph, GRAPH_LOCATIONS};
use egui::{Color32, Pos2, Rect, Vec2};

/// The digit keys, 0 to 9.
const DIGITS: [egui::Key; 10] = [
    egui::Key::Num0,
    egui::Key::Num1,
    egui::Key::Num2,
    egui::Key::Num3,
    egui::Key::Num4,
    egui::Key::Num5,
    egui::Key::Num6,
    egui::Key::Num7,
    egui::Key::Num8,
    egui::Key::Num9,
];


/// The zoom (1.0 = 100 %) a digit asks for with these modifiers: Ctrl+N zooms in to N:1, Alt+N
/// out to 1:N (Alt+0: 1:10). Ctrl+0 resets the interface scale (egui), Ctrl and Alt together
/// (AltGr) or with Shift: none.
pub fn zoom_for(m: egui::Modifiers, digit: usize) -> Option<f32> {
    if m.shift || m.command == m.alt || digit > 9 || (m.command && digit == 0) {
        return None;
    }
    let n = if digit == 0 { 10.0 } else { digit as f32 };
    Some(if m.command { n } else { 1.0 / n })
}

/// The set zoom asked for by the keys pressed this frame (the key table's families
/// `ZoomInSet`, `ZoomOutSet`: the digit says which zoom).
pub fn zoom_key(i: &egui::InputState) -> Option<f32> {
    if !keys::pressed(i, Act::ZoomInSet) && !keys::pressed(i, Act::ZoomOutSet) {
        return None;
    }
    let digit = DIGITS.iter().position(|k| i.key_pressed(*k))?;
    zoom_for(i.modifiers, digit)
}

/// The actions that save the graph locations, slot by slot.
pub const SAVE_LOCATION: [Act; GRAPH_LOCATIONS] = [Act::SaveLocation1, Act::SaveLocation2, Act::SaveLocation3, Act::SaveLocation4];
/// The actions that go back to them.
pub const GO_TO_LOCATION: [Act; GRAPH_LOCATIONS] = [Act::GoToLocation1, Act::GoToLocation2, Act::GoToLocation3, Act::GoToLocation4];

/// The location key pressed this frame: (slot, save?).
pub fn location_key(i: &egui::InputState) -> Option<(usize, bool)> {
    (0..GRAPH_LOCATIONS).find_map(|k| {
        if keys::pressed(i, SAVE_LOCATION[k]) {
            Some((k, true))
        } else if keys::pressed(i, GO_TO_LOCATION[k]) {
            Some((k, false))
        } else {
            None
        }
    })
}

/// Bookmarks the nodes `ids`, or takes the bookmark off when every one of them has it. Returns
/// the new state, None when none of them is a node.
pub fn toggle_bookmarks(g: &mut Graph, ids: &[usize]) -> Option<bool> {
    let nodes: Vec<usize> = ids.iter().copied().filter(|&i| g.get(i).is_some()).collect();
    if nodes.is_empty() {
        return None;
    }
    let on = !nodes.iter().all(|&i| g.get(i).is_some_and(|n| n.bookmark));
    for i in nodes {
        if let Some(n) = g.get_mut(i) {
            n.bookmark = on;
        }
    }
    Some(on)
}

/// The bookmarked nodes whose name, label or type holds `query` (every one for an empty query),
/// by name.
pub fn bookmarked(g: &Graph, query: &str) -> Vec<usize> {
    let q = query.trim().to_lowercase();
    let mut found: Vec<(String, usize)> = g
        .ids()
        .filter_map(|i| {
            let n = g.get(i).filter(|n| n.bookmark)?;
            let hit = q.is_empty()
                || n.name.to_lowercase().contains(&q)
                || n.label.to_lowercase().contains(&q)
                || adam_engine::agent::node_type(n).to_lowercase().contains(&q)
                || crate::workflow_ui::type_name(&n.kind).to_lowercase().contains(&q);
            hit.then(|| (n.name.to_lowercase(), i))
        })
        .collect();
    found.sort();
    found.into_iter().map(|(_, i)| i).collect()
}

/// The graph location to keep for a view of `size` panned by `pan` at `zoom`: the graph point at
/// its centre, and the zoom.
pub fn location_of(pan: Vec2, zoom: f32, size: Vec2) -> [f32; 3] {
    let c = (size * 0.5 - pan) / zoom;
    [c.x, c.y, zoom]
}

/// The pan and zoom that put a kept location back at the centre of a view of `size`, the zoom
/// kept between `min` and `max`; None for a location that is not a number (a scene edited by hand).
pub fn view_of(loc: [f32; 3], size: Vec2, min: f32, max: f32) -> Option<(Vec2, f32)> {
    if !loc.iter().all(|v| v.is_finite()) || loc[2] <= 0.0 {
        return None;
    }
    let zoom = loc[2].clamp(min, max);
    Some((size * 0.5 - Vec2::new(loc[0], loc[1]) * zoom, zoom))
}

/// The pan that keeps the graph point under the screen point `anchor` (relative to the view's
/// corner) in place when the zoom goes from `zoom` to `to`.
pub fn pan_about(pan: Vec2, zoom: f32, anchor: Vec2, to: f32) -> Vec2 {
    let g = (anchor - pan) / zoom;
    anchor - g * to
}

/// The viewer's scale (image pixels per screen pixel) at which a `w` x `h` image fills a view of
/// `vw` x `vh` screen pixels: no empty band, the image cut on the side that goes past.
pub fn fill_scale(w: f32, h: f32, vw: f32, vh: f32) -> f32 {
    (w / vw.max(1.0)).min(h / vh.max(1.0)).max(1e-6)
}

/// The viewer's corner (image pixels) once its scale goes from `scale` to `to`, the image pixel
/// under the screen point `at` (screen pixels from the view's corner) staying under it.
pub fn view_about(view: (f32, f32), scale: f32, at: (f32, f32), to: f32) -> (f32, f32) {
    let (ix, iy) = (view.0 + at.0 * scale, view.1 + at.1 * scale);
    (ix - at.0 * to, iy - at.1 * to)
}

/// Bookmarks and graph locations asked from a menu.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MarkCmd {
    /// Bookmark the selected nodes, or take the bookmark off (Ctrl+Shift+B).
    Toggle,
    /// The list of bookmarked nodes (J).
    List,
    /// Keep the graph's view in a slot (Ctrl+F7 to Ctrl+F10).
    Save(usize),
    /// Back to a kept view (Shift+F7 to Shift+F10).
    GoTo(usize),
}

/// J's list while it is open: where it opened, the text typed, the row chosen, whether its field
/// has had the keyboard once.
struct List {
    at: Pos2,
    query: String,
    row: usize,
    opened: bool,
}

/// The graph's bookmark list, kept between frames.
#[derive(Default)]
pub struct MarksUi {
    list: Option<List>,
}

/// The colour of a bookmark's ribbon on its node.
const RIBBON: Color32 = Color32::from_rgb(236, 178, 46);

/// A bookmark's ribbon on the top-left corner of the node `r`, at the graph's zoom `z`.
pub fn paint_ribbon(painter: &egui::Painter, r: Rect, z: f32) {
    let w = 9.0 * z.max(0.5);
    let h = 13.0 * z.max(0.5);
    let x = r.min.x + 8.0 * z;
    let y = r.min.y - 3.0 * z;
    let pts = vec![Pos2::new(x, y), Pos2::new(x + w, y), Pos2::new(x + w, y + h), Pos2::new(x + w * 0.5, y + h * 0.7), Pos2::new(x, y + h)];
    painter.add(egui::Shape::convex_polygon(pts, RIBBON, egui::Stroke::new(1.0, Color32::from_black_alpha(160))));
}

/// The graph's node menu: bookmark the node (with the selection it belongs to).
pub fn node_menu(ui: &mut egui::Ui, gui: &mut GraphUi, engine: &mut Engine, id: usize) {
    let on = engine.graph.get(id).is_some_and(|n| n.bookmark);
    let text = if on { t("Remove the bookmark") } else { t("Bookmark") };
    if ui.add(egui::Button::new(text).shortcut_text(keys::menu_label(Act::BookmarkToggle))).clicked() {
        let ids: Vec<usize> = if gui.selection.contains(&id) { gui.selection.iter().copied().collect() } else { vec![id] };
        gui.toggle_marks(engine, &ids);
        ui.close();
    }
}

/// The Edit menu's bookmark and graph location entries; the command chosen.
pub fn edit_menu(ui: &mut egui::Ui) -> Option<GraphCmd> {
    let item = |ui: &mut egui::Ui, text: &str, keys: &str| {
        let r = ui.add(egui::Button::new(text).shortcut_text(keys));
        crate::guide_ui::mark_response(ui, text, &r);
        if r.clicked() {
            ui.close();
        }
        r.clicked()
    };
    let mut cmd = None;
    if item(ui, t("Bookmark the selected nodes"), &keys::menu_label(Act::BookmarkToggle)) {
        cmd = Some(MarkCmd::Toggle);
    }
    if item(ui, t("Go to a bookmarked node…"), &keys::menu_label(Act::BookmarkList)) {
        cmd = Some(MarkCmd::List);
    }
    crate::guide_ui::menu_button(ui, "Graph locations", |ui| {
        for k in 0..GRAPH_LOCATIONS {
            if item(ui, &fill(t("Save location {}"), &[&(k + 1)]), &keys::menu_label(SAVE_LOCATION[k])) {
                cmd = Some(MarkCmd::Save(k));
            }
        }
        ui.separator();
        for k in 0..GRAPH_LOCATIONS {
            if item(ui, &fill(t("Go to location {}"), &[&(k + 1)]), &keys::menu_label(GO_TO_LOCATION[k])) {
                cmd = Some(MarkCmd::GoTo(k));
            }
        }
    });
    cmd.map(GraphCmd::Marks)
}

impl GraphUi {
    /// Bookmarks `ids` (or takes the bookmark off), with a word in the status bar.
    fn toggle_marks(&mut self, engine: &mut Engine, ids: &[usize]) {
        match toggle_bookmarks(&mut engine.graph, ids) {
            None => self.notice = Some(t("Select the nodes to bookmark first").into()),
            Some(on) => {
                let n = ids.len();
                self.notice = Some(if on { fill(t("{} node(s) bookmarked (J: go to a bookmarked node)"), &[&n]) } else { fill(t("Bookmark taken off {} node(s)"), &[&n]) });
                self.acted = true;
            }
        }
    }

    /// The graph's bookmark, location and zoom keys (mouse over the graph, no text being typed),
    /// the bookmark command `cmd` from a menu, and J's list while it is open. `rect`: the graph's
    /// area; `targets`: the selected nodes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn handle_bookmark_keys(&mut self, ui: &mut egui::Ui, engine: &mut Engine, rect: Rect, hovered: bool, typing: bool, targets: &[usize], cmd: Option<MarkCmd>) {
        let pointer = ui.input(|i| i.pointer.hover_pos()).filter(|p| rect.contains(*p));
        let mut cmd = cmd;
        if hovered && !typing {
            let (mark, list, loc, zoom) = ui.input(|i| (keys::pressed(i, Act::BookmarkToggle), keys::pressed(i, Act::BookmarkList), location_key(i), zoom_key(i)));
            if mark {
                cmd = Some(MarkCmd::Toggle);
            } else if list {
                cmd = Some(MarkCmd::List);
            } else if let Some((k, save)) = loc {
                cmd = Some(if save { MarkCmd::Save(k) } else { MarkCmd::GoTo(k) });
            }
            if let Some(z) = zoom {
                let to = z.clamp(crate::graph_ui::ZOOM_MIN, crate::graph_ui::ZOOM_MAX);
                let anchor = pointer.unwrap_or(rect.center()) - rect.min;
                self.pan = pan_about(self.pan, self.zoom, anchor, to);
                self.zoom = to;
            }
        }
        match cmd {
            Some(MarkCmd::Toggle) => self.toggle_marks(engine, targets),
            Some(MarkCmd::List) => {
                if bookmarked(&engine.graph, "").is_empty() {
                    self.notice = Some(t("No bookmarked node: Ctrl+Shift+B bookmarks the selected nodes").into());
                } else {
                    let at = pointer.unwrap_or(rect.center() - Vec2::new(120.0, 80.0));
                    self.marks.list = Some(List { at, query: String::new(), row: 0, opened: false });
                }
            }
            Some(MarkCmd::Save(k)) if k < GRAPH_LOCATIONS => {
                engine.graph.graph_locations[k] = Some(location_of(self.pan, self.zoom, rect.size()));
                self.notice = Some(fill(t("Graph location {} saved (Shift+F{}: back to it)"), &[&(k + 1), &(k + 7)]));
                self.acted = true;
            }
            Some(MarkCmd::GoTo(k)) if k < GRAPH_LOCATIONS => {
                match engine.graph.graph_locations[k].and_then(|l| view_of(l, rect.size(), crate::graph_ui::ZOOM_MIN, crate::graph_ui::ZOOM_MAX)) {
                    Some((pan, zoom)) => {
                        self.pan = pan;
                        self.zoom = zoom;
                        self.notice = Some(fill(t("Graph location {}"), &[&(k + 1)]));
                    }
                    None => self.notice = Some(fill(t("No graph location {} in this scene (Ctrl+F{} saves one)"), &[&(k + 1), &(k + 7)])),
                }
            }
            _ => {}
        }
        self.bookmark_list(ui, engine, rect);
    }

    /// J's list, while open: the bookmarked nodes by name, filtered by the text typed; ↑ / ↓
    /// choose, Enter or a click jumps to the node, Esc or a click elsewhere closes.
    fn bookmark_list(&mut self, ui: &mut egui::Ui, engine: &Engine, rect: Rect) {
        let Some(mut l) = self.marks.list.take() else { return };
        let field = ui.id().with("bookmark_list_text");
        let hits = bookmarked(&engine.graph, &l.query);
        let (enter, down, up, esc) = ui.input(|i| (i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::ArrowDown), i.key_pressed(egui::Key::ArrowUp), i.key_pressed(egui::Key::Escape)));
        if down {
            l.row += 1;
        }
        if up {
            l.row = l.row.saturating_sub(1);
        }
        l.row = l.row.min(hits.len().saturating_sub(1));
        let mut chosen = None;
        // kept inside the graph's area
        let at = Pos2::new(l.at.x.clamp(rect.min.x, (rect.max.x - 260.0).max(rect.min.x)), l.at.y.clamp(rect.min.y, (rect.max.y - 120.0).max(rect.min.y)));
        let inner = egui::Area::new(ui.id().with("bookmark_list")).fixed_pos(at).order(egui::Order::Foreground).show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.set_min_width(240.0);
                crate::guide_ui::label(ui, "Bookmarked nodes");
                ui.add(egui::TextEdit::singleline(&mut l.query).id(field).hint_text(t("name, label or type…")).desired_width(240.0));
                if hits.is_empty() {
                    ui.weak(t("no match"));
                }
                egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                    for (k, &id) in hits.iter().enumerate() {
                        let Some(n) = engine.graph.get(id) else { continue };
                        let label = n.label.lines().next().unwrap_or("").trim();
                        let text = if label.is_empty() { n.name.clone() } else { format!("{}  ·  {label}", n.name) };
                        let r = ui.selectable_label(k == l.row, text);
                        if r.clicked() {
                            chosen = Some(id);
                        }
                        if k == l.row && (up || down) {
                            r.scroll_to_me(None);
                        }
                    }
                });
            });
        });
        if enter {
            chosen = chosen.or(hits.get(l.row).copied());
        }
        if !l.opened {
            ui.ctx().memory_mut(|m| m.request_focus(field));
        }
        let outside = l.opened && ui.input(|i| i.pointer.any_pressed() && i.pointer.interact_pos().is_some_and(|p| !inner.response.rect.contains(p)));
        l.opened = true;
        if let Some(id) = chosen {
            self.focus_node(id);
        }
        if chosen.is_some() || esc || outside {
            ui.ctx().memory_mut(|m| m.surrender_focus(field));
        } else {
            self.marks.list = Some(l);
        }
    }
}

/// What the View menu asked of the viewer's zoom, done at its next frame (it knows its size there).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ZoomReq {
    /// Fill the viewer with the image (Shift+H).
    Fill,
    /// A set zoom, 1.0 = 100 % (Alt / Ctrl + digit).
    To(f32),
}

/// The viewer's zoom lock (Alt+Z) and the zoom asked from a menu.
#[derive(Default)]
pub struct ViewerZoom {
    /// Locked: a new image or a scene opened keeps the zoom and the framing (F, H and the keys
    /// still change it).
    pub lock: bool,
    pub pending: Option<ZoomReq>,
}

impl crate::App {
    /// The viewer's zoom keys, mouse over it (`hover`), no text being typed: Shift+H fills, Alt+Z
    /// locks the zoom, Alt / Ctrl + digit set it; and the zoom asked from a menu. `rect`: the
    /// image's area, `ppp`: screen pixels per point.
    pub(crate) fn handle_viewer_zoom_keys(&mut self, ctx: &egui::Context, hover: Option<Pos2>, rect: Rect, ppp: f32, typing: bool) {
        let mut req = self.viewer_zoom.pending.take();
        if hover.is_some() && !typing {
            let (fill_k, lock_k, to) = ctx.input(|i| (keys::pressed(i, Act::ViewerFill), keys::pressed(i, Act::ZoomLock), zoom_key(i)));
            if fill_k {
                req = Some(ZoomReq::Fill);
            }
            if let Some(z) = to {
                req = Some(ZoomReq::To(z));
            }
            if lock_k {
                self.toggle_zoom_lock();
            }
        }
        let (vw, vh) = (rect.width() * ppp, rect.height() * ppp);
        match req {
            Some(ZoomReq::Fill) => {
                let (w, h) = self.viewed_size();
                let s = fill_scale(w as f32, h as f32, vw, vh);
                self.scale = s;
                self.view_x = (w as f32 - vw * s) * 0.5;
                self.view_y = (h as f32 - vh * s) * 0.5;
            }
            Some(ZoomReq::To(z)) => {
                let c = hover.unwrap_or(rect.center());
                let at = ((c.x - rect.min.x) * ppp, (c.y - rect.min.y) * ppp);
                let to = (1.0 / z).clamp(1.0 / 64.0, 512.0);
                (self.view_x, self.view_y) = view_about((self.view_x, self.view_y), self.scale, at, to);
                self.scale = to;
            }
            None => {}
        }
    }

    /// Alt+Z: the viewer's zoom locked or free again, said in the status bar.
    pub(crate) fn toggle_zoom_lock(&mut self) {
        self.viewer_zoom.lock = !self.viewer_zoom.lock;
        self.message = if self.viewer_zoom.lock { t("Viewer zoom locked: a new image keeps it (Alt+Z: free)") } else { t("Viewer zoom free") }.into();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::NodeKind;
    use egui::Modifiers as M;

    const ALT: M = M { alt: true, ctrl: false, shift: false, mac_cmd: false, command: false };
    const CTRL: M = M { alt: false, ctrl: true, shift: false, mac_cmd: false, command: true };

    #[test]
    fn digits_zoom_in_with_ctrl_and_out_with_alt() {
        assert_eq!(zoom_for(CTRL, 1), Some(1.0));
        assert_eq!(zoom_for(CTRL, 4), Some(4.0));
        assert_eq!(zoom_for(CTRL, 9), Some(9.0));
        assert_eq!(zoom_for(ALT, 1), Some(1.0));
        assert_eq!(zoom_for(ALT, 2), Some(0.5));
        assert_eq!(zoom_for(ALT, 9), Some(1.0 / 9.0));
        assert_eq!(zoom_for(ALT, 0), Some(0.1));
        // Ctrl+0: the interface scale's reset
        assert_eq!(zoom_for(CTRL, 0), None);
        // alone (viewer inputs, brush opacity), AltGr (Ctrl+Alt), with Shift: not a zoom
        assert_eq!(zoom_for(M::NONE, 1), None);
        assert_eq!(zoom_for(M { alt: true, ..CTRL }, 1), None);
        assert_eq!(zoom_for(M { shift: true, ..ALT }, 1), None);
    }

    #[test]
    fn a_location_comes_back_whatever_the_size_of_the_graph() {
        let (pan, zoom) = (Vec2::new(130.0, -45.0), 0.8);
        let loc = location_of(pan, zoom, Vec2::new(800.0, 600.0));
        // the same size: the same view
        let (p, z) = view_of(loc, Vec2::new(800.0, 600.0), 0.01, 4.0).unwrap();
        assert!((p - pan).length() < 1e-3 && z == zoom);
        // a wider graph: the same point at its centre
        let size = Vec2::new(1200.0, 600.0);
        let (p, z) = view_of(loc, size, 0.01, 4.0).unwrap();
        let centre = (size * 0.5 - p) / z;
        assert!((centre - Vec2::new(loc[0], loc[1])).length() < 1e-3);
        // a zoom past the graph's limits is brought back into them; a broken one is refused
        assert_eq!(view_of([0.0, 0.0, 9.0], size, 0.01, 4.0).unwrap().1, 4.0);
        assert!(view_of([f32::NAN, 0.0, 1.0], size, 0.01, 4.0).is_none());
        assert!(view_of([0.0, 0.0, 0.0], size, 0.01, 4.0).is_none());
    }

    #[test]
    fn zooming_keeps_the_point_under_the_mouse() {
        let (pan, zoom, anchor) = (Vec2::new(40.0, 10.0), 0.5, Vec2::new(300.0, 200.0));
        let to = 2.0;
        let p = pan_about(pan, zoom, anchor, to);
        assert!(((anchor - pan) / zoom - (anchor - p) / to).length() < 1e-3);
        // viewer: the image pixel under the mouse stays under it
        let (view, scale, at) = ((100.0, 50.0), 2.0, (400.0, 300.0));
        let v = view_about(view, scale, at, 0.25);
        assert!((view.0 + at.0 * scale - (v.0 + at.0 * 0.25)).abs() < 1e-3);
        assert!((view.1 + at.1 * scale - (v.1 + at.1 * 0.25)).abs() < 1e-3);
    }

    #[test]
    fn fill_covers_the_viewer() {
        // a wide image in a square viewer: its height fills it, its sides are cut
        let s = fill_scale(2000.0, 1000.0, 500.0, 500.0);
        assert_eq!(s, 2.0);
        assert!(1000.0 / s >= 500.0 && 2000.0 / s >= 500.0);
        // a tall image in a wide viewer: its width fills it
        assert_eq!(fill_scale(1000.0, 3000.0, 1000.0, 500.0), 1.0);
    }

    #[test]
    fn bookmarks_toggle_and_are_listed_by_name() {
        let mut g = Graph::default();
        let a = g.add("Zeta", NodeKind::Blur, vec![None], [0.0, 0.0]);
        let b = g.add("Alpha", NodeKind::Blur, vec![None], [0.0, 80.0]);
        let c = g.add("Mid", NodeKind::Blur, vec![None], [0.0, 160.0]);
        assert!(bookmarked(&g, "").is_empty());
        assert_eq!(toggle_bookmarks(&mut g, &[a]), Some(true));
        // one of them bookmarked already: both get it
        assert_eq!(toggle_bookmarks(&mut g, &[a, b]), Some(true));
        assert_eq!(bookmarked(&g, ""), vec![b, a]);
        assert_eq!(bookmarked(&g, "zet"), vec![a]);
        assert!(bookmarked(&g, "mid").is_empty());
        // all of them bookmarked: the bookmark goes
        assert_eq!(toggle_bookmarks(&mut g, &[a, b]), Some(false));
        assert!(bookmarked(&g, "").is_empty());
        g.get_mut(c).unwrap().label = "hero key".into();
        toggle_bookmarks(&mut g, &[c]);
        assert_eq!(bookmarked(&g, "HERO"), vec![c]);
        // no node: nothing
        assert_eq!(toggle_bookmarks(&mut g, &[]), None);
        assert_eq!(toggle_bookmarks(&mut g, &[99]), None);
    }

    #[test]
    fn the_new_keys_are_taken_in_the_key_table() {
        use crate::shortcuts::{Combo, Holder, Keymap, Who};
        let k = Keymap::DEFAULT;
        let nodes = crate::prefs::Prefs::default().node_keys;
        let held = |s: &str| k.clash(&nodes, Who::Anywhere, Combo::parse(s).unwrap());
        for (key, act) in [
            ("Ctrl+Shift+B", Act::BookmarkToggle),
            ("J", Act::BookmarkList),
            ("Ctrl+F7", Act::SaveLocation1),
            ("Ctrl+F10", Act::SaveLocation4),
            ("Shift+F8", Act::GoToLocation2),
            ("Ctrl+3", Act::ZoomInSet),
            ("Alt+0", Act::ZoomOutSet),
            ("Alt+5", Act::ZoomOutSet),
            ("Shift+H", Act::ViewerFill),
            ("Alt+Z", Act::ZoomLock),
        ] {
            let h = held(key);
            // J is also the timeline's (over the viewer): either holder says it is taken
            assert!(h == Some(Holder::Act(act)) || (key == "J" && h.is_some()), "{key}: {h:?}");
        }
        // a node creation key cannot take them over the graph
        assert_eq!(k.clash(&nodes, Who::Node("Blur"), Combo::parse("Ctrl+Shift+B").unwrap()), Some(Holder::Act(Act::BookmarkToggle)));
    }
}
