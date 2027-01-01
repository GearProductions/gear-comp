// Included once per version of egui (lib.rs): `egui` is the application's.

use crate::host::{Phase, Session};
use crate::wire::{self, Event, Input, Mods, Paint, Theme};
use std::collections::HashMap;
use std::time::Instant;

/// A panel of an add-on, on screen.
pub struct PanelView {
    session: Session,
    panel: String,
    view: u32,
    seq: u64,
    /// What was last sent, its events left out: nothing is sent while nothing changes.
    sent: Option<Input>,
    sent_at: Option<(u64, Instant)>,
    events: Vec<Event>,
    textures: HashMap<u64, egui::TextureId>,
    meshes: Vec<(egui::Rect, egui::Mesh)>,
    cursor: egui::CursorIcon,
    wants_keyboard: bool,
    /// A button went down in the panel: it keeps the pointer until it is released.
    dragging: bool,
    inside: bool,
    ctx: Option<egui::Context>,
    /// From an input sent to its paint taken, the last ones, in milliseconds.
    pub delays: Vec<f32>,
}

impl Drop for PanelView {
    fn drop(&mut self) {
        self.session.close_view(self.view);
        self.forget_textures();
    }
}

fn mods(m: egui::Modifiers) -> Mods {
    Mods {
        alt: m.alt,
        ctrl: m.ctrl,
        shift: m.shift,
        command: m.command,
    }
}

/// The application's own colours, as its egui style has them.
pub fn theme_of(style: &egui::Style) -> Theme {
    let v = &style.visuals;
    let rgb = |c: egui::Color32| [c.r(), c.g(), c.b()];
    Theme {
        dark: v.dark_mode,
        panel: rgb(v.panel_fill),
        text: rgb(v.text_color()),
        weak_text: rgb(v.weak_text_color()),
        widget: rgb(v.widgets.inactive.weak_bg_fill),
        widget_hovered: rgb(v.widgets.hovered.weak_bg_fill),
        accent: rgb(v.selection.bg_fill),
        field: rgb(v.extreme_bg_color),
        text_size: style.text_styles.get(&egui::TextStyle::Body).map_or(13.0, |f| f.size),
    }
}

impl PanelView {
    pub fn new(session: Session, panel: &str) -> PanelView {
        PanelView {
            view: session.new_view(),
            session,
            panel: panel.to_string(),
            seq: 0,
            sent: None,
            sent_at: None,
            events: Vec::new(),
            textures: HashMap::new(),
            meshes: Vec::new(),
            cursor: egui::CursorIcon::Default,
            wants_keyboard: false,
            dragging: false,
            inside: false,
            ctx: None,
            delays: Vec::new(),
        }
    }

    fn forget_textures(&mut self) {
        if let Some(ctx) = &self.ctx {
            let manager = ctx.tex_manager();
            let mut manager = manager.write();
            for (_, id) in self.textures.drain() {
                manager.free(id);
            }
        }
    }

    /// Starts over, as when the program ended.
    fn reset(&mut self) {
        self.forget_textures();
        self.meshes.clear();
        self.events.clear();
        self.sent = None;
        self.sent_at = None;
        (self.dragging, self.inside, self.wants_keyboard) = (false, false, false);
    }

    /// Shows the panel in all the room `ui` has. When the program has failed, shows why and a
    /// button that starts it again. `say` gives the application's words for an English text.
    pub fn show(&mut self, ui: &mut egui::Ui, say: &dyn Fn(&'static str) -> String) {
        if self.ctx.is_none() {
            let window = ui.ctx().clone();
            self.session.on_news(move || window.request_repaint());
            self.ctx = Some(ui.ctx().clone());
        }
        if let Phase::Failed(why) = self.session.phase() {
            self.reset();
            ui.label(egui::RichText::new(say("The add-on stopped.")).strong());
            ui.add(egui::Label::new(why).wrap());
            if ui.button(say("Start it again")).clicked() {
                self.session.restart();
                ui.ctx().request_repaint();
            }
            return;
        }

        let room = ui.available_rect_before_wrap();
        let ppp = ui.ctx().pixels_per_point();
        // on whole pixels: the program's text stays sharp
        let snap = |v: f32| (v * ppp).round() / ppp;
        let rect = egui::Rect::from_min_max(
            egui::pos2(snap(room.min.x), snap(room.min.y)),
            egui::pos2(snap(room.max.x), snap(room.max.y)),
        );
        if rect.width() < 8.0 || rect.height() < 8.0 {
            return;
        }
        let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());

        for (paint, blob) in self.session.take_paints(self.view) {
            self.take(ui.ctx(), paint, &blob);
        }
        let painter = ui.painter_at(rect);
        for (clip, mesh) in &self.meshes {
            let mut mesh = mesh.clone();
            mesh.translate(rect.min.to_vec2());
            painter
                .with_clip_rect(clip.translate(rect.min.to_vec2()).intersect(painter.clip_rect()))
                .add(egui::Shape::mesh(mesh));
        }
        if self.meshes.is_empty() {
            let font = egui::FontId::proportional(13.0);
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                say("Starting…"),
                font,
                ui.visuals().weak_text_color(),
            );
        } else if self.session.is_slow(self.view) {
            let font = egui::FontId::proportional(12.0);
            painter.text(
                rect.right_top() + egui::vec2(-6.0, 6.0),
                egui::Align2::RIGHT_TOP,
                say("The add-on is busy…"),
                font,
                ui.visuals().warn_fg_color,
            );
        }

        self.gather(ui, rect, &response);
        if self.inside || self.dragging {
            ui.ctx().set_cursor_icon(self.cursor);
        }
        let mut input = Input {
            seq: 0,
            size: [rect.width(), rect.height()],
            pixels_per_point: ppp,
            max_texture_side: ui.input(|i| i.max_texture_side),
            focused: response.has_focus(),
            mods: ui.input(|i| mods(i.modifiers)),
            theme: theme_of(ui.style()),
            events: std::mem::take(&mut self.events),
        };
        if self.sent.as_ref() == Some(&input) {
            return;
        }
        input.seq = self.seq + 1;
        if self.session.send_input(self.view, &self.panel, input.clone()) {
            self.seq += 1;
            self.sent_at = Some((self.seq, Instant::now()));
            self.sent = Some(Input {
                seq: 0,
                events: Vec::new(),
                ..input
            });
        } else {
            // one at a time: these go with the next, once the paint that is due has come
            self.events = input.events;
        }
    }

    /// The events of this frame that are the panel's.
    fn gather(&mut self, ui: &egui::Ui, rect: egui::Rect, response: &egui::Response) {
        let over = response.contains_pointer();
        let focused = response.has_focus();
        let at = |p: egui::Pos2| (p.x - rect.min.x, p.y - rect.min.y);
        let mut wheel = false;
        for e in ui.input(|i| i.events.clone()) {
            match e {
                egui::Event::PointerMoved(p) if over || self.dragging => {
                    let (x, y) = at(p);
                    // where it ends matters, not each step on the way
                    if matches!(self.events.last(), Some(Event::Move { .. })) {
                        self.events.pop();
                    }
                    self.events.push(Event::Move { x, y });
                }
                egui::Event::PointerButton {
                    pos,
                    button,
                    pressed,
                    modifiers,
                } => {
                    if !(if pressed { over } else { self.dragging }) {
                        if pressed && focused {
                            response.surrender_focus();
                        }
                        continue;
                    }
                    let button = match button {
                        egui::PointerButton::Primary => 0,
                        egui::PointerButton::Secondary => 1,
                        egui::PointerButton::Middle => 2,
                        _ => continue,
                    };
                    self.dragging = pressed;
                    let (x, y) = at(pos);
                    self.events.push(Event::Button {
                        x,
                        y,
                        button,
                        pressed,
                        mods: mods(modifiers),
                    });
                }
                egui::Event::MouseWheel { unit, delta, modifiers, .. } if over => {
                    let unit = match unit {
                        egui::MouseWheelUnit::Point => "point",
                        egui::MouseWheelUnit::Line => "line",
                        egui::MouseWheelUnit::Page => "page",
                    };
                    wheel = true;
                    self.events.push(Event::Wheel {
                        dx: delta.x,
                        dy: delta.y,
                        unit: unit.into(),
                        mods: mods(modifiers),
                    });
                }
                egui::Event::Zoom(by) if over => self.events.push(Event::Zoom { by }),
                egui::Event::Key {
                    key,
                    pressed,
                    repeat,
                    modifiers,
                    ..
                } if focused => {
                    self.events.push(Event::Key {
                        key: key.name().into(),
                        pressed,
                        repeat,
                        mods: mods(modifiers),
                    });
                }
                egui::Event::Text(text) if focused => self.events.push(Event::Text { text }),
                egui::Event::Ime(egui::ImeEvent::Commit(text)) if focused => self.events.push(Event::Text { text }),
                egui::Event::Copy if focused => self.events.push(Event::Copy),
                egui::Event::Cut if focused => self.events.push(Event::Cut),
                egui::Event::Paste(text) if focused => self.events.push(Event::Paste { text }),
                _ => {}
            }
        }
        if wheel {
            // the panel has it: what it sits in does not scroll too
            ui.ctx().input_mut(|i| i.smooth_scroll_delta = egui::Vec2::ZERO);
        }
        if self.inside && !over && !self.dragging {
            self.events.push(Event::Gone);
        }
        self.inside = over;
        // the keyboard only while something in the panel takes text: the application keeps its
        // shortcuts the rest of the time
        if self.wants_keyboard {
            if !focused && over {
                response.request_focus();
            }
            let all = egui::EventFilter {
                tab: true,
                horizontal_arrows: true,
                vertical_arrows: true,
                escape: true,
            };
            ui.memory_mut(|m| m.set_focus_lock_filter(response.id, all));
        } else if focused {
            response.surrender_focus();
        }
    }

    /// Takes a paint (checked by the session): its textures and its triangles.
    fn take(&mut self, ctx: &egui::Context, paint: Paint, blob: &[u8]) {
        let f = |b: &[u8], i: usize| f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let indices_at = paint.vertices as usize * wire::VERTEX_BYTES;
        let mut pixels_at = indices_at + paint.indices as usize * 4;
        let manager = ctx.tex_manager();
        for t in &paint.textures {
            let size = [t.size[0] as usize, t.size[1] as usize];
            let n = size[0] * size[1] * 4;
            let image = egui::ColorImage::from_rgba_premultiplied(size, &blob[pixels_at..pixels_at + n]);
            pixels_at += n;
            let options = if t.nearest {
                egui::TextureOptions::NEAREST
            } else {
                egui::TextureOptions::LINEAR
            };
            let mut manager = manager.write();
            match (self.textures.get(&t.id), t.at) {
                (Some(id), Some(at)) => {
                    let pos = [at[0] as usize, at[1] as usize];
                    let room = manager.meta(*id).map_or([0, 0], |m| m.size);
                    // outside its texture, the graphics card would refuse the whole window's frame
                    if pos[0] + size[0] <= room[0] && pos[1] + size[1] <= room[1] {
                        manager.set(*id, egui::epaint::ImageDelta::partial(pos, image, options));
                    }
                }
                (Some(id), None) => manager.set(*id, egui::epaint::ImageDelta::full(image, options)),
                (None, None) => {
                    let id = manager.alloc(format!("add-on panel {}", self.panel), image.into(), options);
                    self.textures.insert(t.id, id);
                }
                (None, Some(_)) => {}
            }
        }
        self.meshes.clear();
        for m in &paint.meshes {
            let Some(texture) = self.textures.get(&m.texture) else { continue };
            let mut mesh = egui::Mesh::with_texture(*texture);
            let v0 = m.vertices[0] as usize * wire::VERTEX_BYTES;
            let vertices = blob[v0..v0 + m.vertices[1] as usize * wire::VERTEX_BYTES]
                .as_chunks::<{ wire::VERTEX_BYTES }>()
                .0;
            mesh.vertices = vertices
                .iter()
                .map(|b| egui::epaint::Vertex {
                    pos: egui::pos2(f(b, 0), f(b, 4)),
                    uv: egui::pos2(f(b, 8), f(b, 12)),
                    color: egui::Color32::from_rgba_premultiplied(b[16], b[17], b[18], b[19]),
                })
                .collect();
            let i0 = indices_at + m.indices[0] as usize * 4;
            mesh.indices = blob[i0..i0 + m.indices[1] as usize * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let c = m.clip;
            self.meshes
                .push((egui::Rect::from_min_max(egui::pos2(c[0], c[1]), egui::pos2(c[2], c[3])), mesh));
        }
        for id in &paint.free {
            if let Some(id) = self.textures.remove(id) {
                manager.write().free(id);
            }
        }
        self.cursor = egui::CursorIcon::ALL
            .iter()
            .copied()
            .find(|c| format!("{c:?}") == paint.cursor)
            .unwrap_or_default();
        self.wants_keyboard = paint.wants_keyboard;
        if let Some(text) = paint.copy {
            ctx.copy_text(text);
        }
        // a link: not a file, not a program
        if let Some(url) = paint.open_url.filter(|u| u.starts_with("https://")) {
            ctx.open_url(egui::OpenUrl::new_tab(url));
        }
        if self.sent_at.is_some_and(|(seq, _)| paint.input >= seq) {
            if let Some((_, t)) = self.sent_at.take() {
                self.delays.push(t.elapsed().as_secs_f32() * 1e3);
            }
            let extra = self.delays.len().saturating_sub(600);
            self.delays.drain(..extra);
        }
        self.session.shown(self.view, paint.seq);
        if !self.events.is_empty() {
            ctx.request_repaint();
        }
    }
}
