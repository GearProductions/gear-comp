//! Graph notes, sticky-note style: placed anywhere (under the nodes), text in the chosen font
//! and size, color. Dragging the note moves it, the bottom-right corner resizes it,
//! double click: write, right click: color, font, size, delete; Delete erases the note.
//! A note can be a backdrop: translucent frame under the nodes, title =
//! first line; dragging it takes along the nodes and notes it contains (Ctrl: itself only).

use crate::i18n::t;
use crate::shortcuts::{self as keys, Act};
use adam_engine::{Engine, StickyNote};
use eframe::egui::{self, Color32, FontId, Pos2, Rect, Sense, Stroke, Vec2};

/// Offered colors (pastels).
pub const NOTE_COLORS: [[u8; 3]; 8] = [
    [250, 214, 110],
    [255, 170, 150],
    [250, 160, 205],
    [190, 170, 250],
    [150, 200, 250],
    [140, 225, 205],
    [180, 230, 140],
    [225, 225, 225],
];

#[derive(Clone, Copy, PartialEq)]
enum NDrag {
    Move,
    Resize,
}

#[derive(Default)]
pub struct NotesEdit {
    pub sel: Option<usize>,
    editing: Option<usize>,
    drag: Option<(usize, NDrag)>,
    /// Contents of a backdrop being moved: nodes and notes taken along.
    carry: (Vec<usize>, Vec<usize>),
    /// Right-click menu: note, screen position.
    menu: Option<(usize, Pos2)>,
    /// The group the graph shows (uid of its Group node, 0: the top level): only its notes are
    /// drawn and handled.
    pub group: u64,
}

fn header_h(z: f32) -> f32 {
    (22.0 * z).max(12.0)
}

fn col(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

impl NotesEdit {
    /// Screen rectangle of a note.
    fn rect(n: &StickyNote, to_screen: &dyn Fn([f32; 2]) -> Pos2, z: f32) -> Rect {
        Rect::from_min_size(to_screen(n.pos), Vec2::new(n.size[0], n.size[1]) * z)
    }

    /// Mouse and keyboard (before the nodes: the nodes stay on top). Returns true if a
    /// note was clicked (the node selection is then cleared).
    pub fn interact(&mut self, ui: &mut egui::Ui, engine: &mut Engine, to_screen: &dyn Fn([f32; 2]) -> Pos2, z: f32, area: Rect, nodes: &[(usize, Rect)]) -> bool {
        let notes = &mut engine.graph.notes;
        let mut moved_nodes: Option<Vec2> = None;
        if self.sel.is_some_and(|k| k >= notes.len()) {
            self.sel = None;
        }
        if self.menu.is_some_and(|(k, _)| k >= notes.len()) {
            self.menu = None;
        }
        let mut clicked = false;
        let mut remove: Option<usize> = None;
        // backdrops first (underneath: a note placed on top stays grabbable)
        let g = self.group;
        let mut order: Vec<usize> = (0..notes.len()).filter(|&k| notes[k].backdrop && notes[k].group == g).collect();
        order.sort_by(|&a, &b| (notes[b].size[0] * notes[b].size[1]).total_cmp(&(notes[a].size[0] * notes[a].size[1])));
        order.extend((0..notes.len()).filter(|&k| !notes[k].backdrop && notes[k].group == g));
        for k in order {
            let r = Self::rect(&notes[k], to_screen, z);
            if !r.intersects(area) {
                continue;
            }
            let resp = ui.interact(r, ui.id().with(("note", k)), Sense::click_and_drag());
            let corner = Rect::from_min_max(r.max - Vec2::splat(14.0), r.max);
            if resp.drag_started_by(egui::PointerButton::Primary) {
                let p = resp.interact_pointer_pos().unwrap_or(r.center());
                let mode = if corner.contains(p) { NDrag::Resize } else { NDrag::Move };
                self.drag = Some((k, mode));
                self.sel = Some(k);
                clicked = true;
                // backdrop: what it contains goes with it (Ctrl: itself only)
                self.carry = (Vec::new(), Vec::new());
                if notes[k].backdrop && mode == NDrag::Move && !ui.input(|i| i.modifiers.command) {
                    let br = Rect::from_min_size(Pos2::new(notes[k].pos[0], notes[k].pos[1]), Vec2::new(notes[k].size[0], notes[k].size[1]));
                    self.carry.0 = nodes.iter().filter(|(_, r)| br.contains_rect(*r)).map(|(i, _)| *i).collect();
                    self.carry.1 = (0..notes.len())
                        .filter(|&o| o != k && notes[o].group == g && br.contains_rect(Rect::from_min_size(Pos2::new(notes[o].pos[0], notes[o].pos[1]), Vec2::new(notes[o].size[0], notes[o].size[1]))))
                        .collect();
                }
            }
            if let Some((dk, mode)) = self.drag {
                if dk == k && resp.dragged_by(egui::PointerButton::Primary) {
                    let d = resp.drag_delta() / z;
                    match mode {
                        NDrag::Move => {
                            notes[k].pos[0] += d.x;
                            notes[k].pos[1] += d.y;
                            for &o in &self.carry.1 {
                                if let Some(n) = notes.get_mut(o) {
                                    n.pos[0] += d.x;
                                    n.pos[1] += d.y;
                                }
                            }
                            if !self.carry.0.is_empty() {
                                moved_nodes = Some(d);
                            }
                        }
                        NDrag::Resize => {
                            notes[k].size[0] = (notes[k].size[0] + d.x).max(90.0);
                            notes[k].size[1] = (notes[k].size[1] + d.y).max(50.0);
                        }
                    }
                }
            }
            if resp.clicked() {
                self.sel = Some(k);
                clicked = true;
            }
            if resp.double_clicked() {
                self.editing = Some(k);
            }
            if resp.secondary_clicked() {
                self.sel = Some(k);
                self.menu = Some((k, resp.interact_pointer_pos().unwrap_or(r.center())));
                clicked = true;
            }
            if resp.hovered() {
                let p = ui.input(|i| i.pointer.hover_pos()).unwrap_or_default();
                ui.ctx().set_cursor_icon(if corner.contains(p) { egui::CursorIcon::ResizeNwSe } else { egui::CursorIcon::PointingHand });
            }
        }
        // right click: note settings (custom menu, like the graph's add menu)
        if let Some((k, at)) = self.menu {
            let n = &mut notes[k];
            let mut close = false;
            let inner = egui::Area::new(ui.id().with("note_menu")).fixed_pos(at).order(egui::Order::Foreground).show(ui.ctx(), |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.set_min_width(200.0);
                    crate::guide_ui::label(ui, "Colour");
                    ui.horizontal(|ui| {
                        for c in NOTE_COLORS {
                            let (cr, cresp) = ui.allocate_exact_size(Vec2::splat(18.0), Sense::click());
                            ui.painter().rect_filled(cr, 4.0, col(c));
                            if n.color == c {
                                ui.painter().rect_stroke(cr, 4.0, Stroke::new(2.0, Color32::WHITE), egui::StrokeKind::Outside);
                            }
                            if cresp.clicked() {
                                n.color = c;
                            }
                        }
                    });
                    ui.separator();
                    crate::combo::show(ui, egui::ComboBox::from_label(t("font")).selected_text(n.font.as_str()), |ui| {
                        for (name, _) in crate::theme::NOTE_FONTS {
                            crate::combo::value(ui, &mut n.font, name.to_string(), egui::RichText::new(name).family(crate::theme::note_family(name)));
                        }
                    });
                    let r = ui.add(egui::Slider::new(&mut n.font_size, 8.0..=72.0).text(t("text size")));
                    // a backdrop is made with larger text than a note
                    crate::slider_reset(r, ui, &mut n.font_size, if n.backdrop { 22.0 } else { 16.0 });
                    crate::guide_ui::checkbox(ui, &mut n.backdrop, "Backdrop (moves the nodes inside, Ctrl+drag: alone)");
                    ui.separator();
                    if crate::guide_ui::button(ui, "Edit the text").clicked() {
                        self.editing = Some(k);
                        close = true;
                    }
                    if crate::guide_ui::button(ui, "🗑 Delete the note").clicked() {
                        remove = Some(k);
                        close = true;
                    }
                });
            });
            // closing: Esc, or click outside the menu (except in the font list, a separate popup)
            let outside = ui.input(|i| i.pointer.any_pressed() && i.pointer.interact_pos().is_some_and(|p| !inner.response.rect.contains(p)));
            let combo_open = egui::Popup::is_any_open(ui.ctx());
            if close || ui.input(|i| i.key_pressed(egui::Key::Escape)) || (outside && !combo_open) {
                self.menu = None;
            }
        }
        // Delete: erases the selected note (not while writing)
        if self.editing.is_none() && self.sel.is_some() && ui.input(|i| i.pointer.hover_pos()).is_some_and(|p| area.contains(p)) && ui.input(|i| keys::pressed(i, Act::DeleteNodes)) && !crate::graph_ui::text_field_focused(ui.ctx()) {
            remove = self.sel;
        }
        if let Some(k) = remove {
            notes.remove(k);
            self.sel = None;
            self.editing = None;
            self.menu = None;
        }
        if !ui.input(|i| i.pointer.any_down()) {
            self.drag = None;
            self.carry = (Vec::new(), Vec::new());
        }
        if let Some(d) = moved_nodes {
            for &i in &self.carry.0 {
                if let Some(n) = engine.graph.get_mut(i) {
                    n.pos[0] += d.x;
                    n.pos[1] += d.y;
                }
            }
        }
        clicked
    }

    /// A selected note takes the Delete key (nodes must not be erased).
    pub fn takes_delete(&self) -> bool {
        self.sel.is_some() && self.editing.is_none()
    }

    pub fn deselect(&mut self) {
        self.sel = None;
    }

    /// Drawing (after the grid, before the wires and nodes) and writing area.
    pub fn draw(&mut self, ui: &mut egui::Ui, painter: &egui::Painter, engine: &mut Engine, to_screen: &dyn Fn([f32; 2]) -> Pos2, z: f32, area: Rect) {
        let notes = &mut engine.graph.notes;
        // backdrops first, the largest underneath
        let g = self.group;
        let mut order: Vec<usize> = (0..notes.len()).filter(|&k| notes[k].backdrop && notes[k].group == g).collect();
        order.sort_by(|&a, &b| (notes[b].size[0] * notes[b].size[1]).total_cmp(&(notes[a].size[0] * notes[a].size[1])));
        order.extend((0..notes.len()).filter(|&k| !notes[k].backdrop && notes[k].group == g));
        for k in order {
            let n = &notes[k];
            let r = Self::rect(n, to_screen, z);
            if !r.intersects(area) {
                continue;
            }
            let radius = (8.0 * z).clamp(2.0, 10.0);
            if n.backdrop {
                // translucent frame (the graph shows through), title band, light text
                let c = col(n.color);
                painter.rect_filled(r, radius, c.gamma_multiply(0.38));
                painter.rect_stroke(r, radius, Stroke::new(1.0, c.gamma_multiply(0.9)), egui::StrokeKind::Inside);
                let title_h = (n.font_size * 1.6 * z).max(header_h(z));
                let head = Rect::from_min_max(r.min, Pos2::new(r.max.x, r.min.y + title_h));
                painter.rect_filled(head, egui::CornerRadius { nw: radius as u8, ne: radius as u8, sw: 0, se: 0 }, c.gamma_multiply(0.7));
                if self.editing != Some(k) && z > 0.1 {
                    let ink = Color32::from_gray(240);
                    let pad = 8.0 * z;
                    let mut lines = n.text.splitn(2, '\n');
                    let title = lines.next().unwrap_or("");
                    let g = painter.layout_no_wrap(title.to_string(), FontId::new(n.font_size * z, crate::theme::note_family(&n.font)), ink);
                    painter.with_clip_rect(head).galley(Pos2::new(r.min.x + pad, head.center().y - g.size().y * 0.5), g, ink);
                    if let Some(body_text) = lines.next().filter(|s| !s.trim().is_empty()) {
                        let body = Rect::from_min_max(Pos2::new(r.min.x + pad, head.max.y + pad * 0.6), Pos2::new(r.max.x - pad, r.max.y - pad));
                        let gb = painter.layout(body_text.to_string(), FontId::new(n.font_size * 0.6 * z, crate::theme::note_family(&n.font)), ink, body.width().max(10.0));
                        painter.with_clip_rect(body).galley(body.min, gb, ink);
                    }
                }
                for d in [4.0, 8.0] {
                    painter.line_segment([Pos2::new(r.max.x - d, r.max.y - 2.0), Pos2::new(r.max.x - 2.0, r.max.y - d)], Stroke::new(1.0, Color32::from_white_alpha(120)));
                }
                if self.sel == Some(k) {
                    painter.rect_stroke(r, radius, Stroke::new(1.5, Color32::WHITE), egui::StrokeKind::Outside);
                }
                continue;
            }
            // soft shadow, paper, band (Gear: the default yellow is the board's pale paper, one
            // tone, corners 10, dark ink)
            let gear = n.color == StickyNote::default().color;
            let paper = if gear { Color32::from_rgb(0xe8, 0xd4, 0x8a) } else { col(n.color) };
            let radius = if gear { 10.0 * z } else { radius };
            painter.rect_filled(r.translate(Vec2::new(3.0, 4.0)), radius, Color32::from_black_alpha(if gear { 40 } else { 70 }));
            painter.rect_filled(r, radius, paper);
            let hh = header_h(z);
            let head = Rect::from_min_max(r.min, Pos2::new(r.max.x, r.min.y + hh));
            if !gear {
                painter.rect_filled(head, egui::CornerRadius { nw: radius as u8, ne: radius as u8, sw: 0, se: 0 }, col(n.color).gamma_multiply(0.82));
            }
            let ink = if gear { Color32::from_rgb(0x15, 0x17, 0x1b) } else { Color32::from_gray(25) };
            // text
            if self.editing != Some(k) && !n.text.is_empty() && z > 0.2 {
                let pad = 8.0 * z;
                // (Gear: no band, the text from the top)
                let top = if gear { r.min.y + pad * 1.4 } else { r.min.y + hh + pad * 0.6 };
                let body = Rect::from_min_max(Pos2::new(r.min.x + pad * if gear { 1.5 } else { 1.0 }, top), Pos2::new(r.max.x - pad, r.max.y - pad));
                let galley = painter.layout(n.text.clone(), FontId::new(n.font_size * z, crate::theme::note_family(&n.font)), ink, body.width().max(10.0));
                painter.with_clip_rect(body).galley(body.min, galley, ink);
            }
            // resize corner, selection
            for d in [4.0, 8.0] {
                painter.line_segment([Pos2::new(r.max.x - d, r.max.y - 2.0), Pos2::new(r.max.x - 2.0, r.max.y - d)], Stroke::new(1.0, Color32::from_black_alpha(90)));
            }
            if self.sel == Some(k) {
                painter.rect_stroke(r, radius, Stroke::new(1.5, Color32::WHITE), egui::StrokeKind::Outside);
            }
        }
        // writing: text area on the note
        if let Some(k) = self.editing {
            let Some(n) = notes.get_mut(k) else {
                self.editing = None;
                return;
            };
            let r = Self::rect(n, to_screen, z);
            let hh = header_h(z);
            let pad = 8.0 * z;
            let body = Rect::from_min_max(Pos2::new(r.min.x + pad, r.min.y + hh + pad * 0.6), Pos2::new(r.max.x - pad, r.max.y - pad));
            let font = FontId::new(n.font_size * z, crate::theme::note_family(&n.font));
            let mut done = false;
            egui::Area::new(ui.id().with(("note_edit", k))).order(egui::Order::Foreground).fixed_pos(body.min).show(ui.ctx(), |ui| {
                let te = egui::TextEdit::multiline(&mut n.text)
                    .font(font)
                    .text_color(Color32::from_gray(25))
                    .frame(egui::Frame::NONE)
                    .background_color(Color32::TRANSPARENT)
                    .desired_width(body.width())
                    .min_size(body.size());
                let resp = ui.add(te);
                if !resp.has_focus() && !resp.gained_focus() {
                    resp.request_focus();
                }
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) || (resp.lost_focus() && ui.input(|i| i.pointer.any_pressed())) {
                    done = true;
                }
            });
            if done {
                self.editing = None;
            }
        }
    }
}
