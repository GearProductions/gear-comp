//! The panels of a program, drawn with its own egui into triangles.

use super::{App, PanelFn};
use crate::wire::{self, Event, Input, Paint, PaintMesh, PaintTexture, Theme, ToApp, ToProgram};
use egui_037 as egui;
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// The panels on screen, and what draws them.
pub(super) struct Panels {
    draw: HashMap<String, PanelFn>,
    views: HashMap<u32, View>,
    t0: Instant,
    /// To draw now: every one, or those the application waits for.
    all: bool,
    dirty: Vec<u32>,
}

impl Panels {
    pub fn new() -> Panels {
        Panels {
            draw: HashMap::new(),
            views: HashMap::new(),
            t0: Instant::now(),
            all: false,
            dirty: Vec::new(),
        }
    }

    pub fn add(&mut self, id: &str, draw: PanelFn) {
        self.draw.insert(id.into(), draw);
    }

    /// When the next one is to be drawn by itself.
    pub fn due(&self) -> Option<Instant> {
        self.views.values().filter_map(|v| v.due.filter(|_| v.shown >= v.seq)).min()
    }

    /// What they show has changed.
    pub fn refresh(&mut self) {
        self.all = true;
    }

    /// Takes a message about a panel.
    pub fn take(&mut self, m: ToProgram) {
        match m {
            ToProgram::Input { view, panel, input } => {
                self.views.entry(view).or_insert_with(|| View::new(panel)).take(input);
                self.dirty.push(view);
            }
            ToProgram::Shown { view, seq } => {
                if let Some(v) = self.views.get_mut(&view) {
                    v.shown = v.shown.max(seq);
                }
            }
            ToProgram::Close { view } => {
                self.views.remove(&view);
            }
            _ => {}
        }
    }

    /// Draws those that are to be.
    pub fn draw(&mut self, app: &App) {
        let now = Instant::now();
        for (id, v) in &mut self.views {
            if self.all {
                v.due = Some(now);
            }
            // asked by the application: at once. By itself: only once the last one was shown.
            if self.dirty.contains(id) || (v.shown >= v.seq && v.due.is_some_and(|t| t <= now)) {
                let (paint, blob) = v.draw(*id, self.t0, self.draw.get_mut(&v.panel), app);
                app.send(&ToApp::Paint { paint }, &blob);
            }
        }
        self.all = false;
        self.dirty.clear();
    }
}

/// A panel on screen in the application.
struct View {
    panel: String,
    ctx: egui::Context,
    input: Input,
    events: Vec<egui::Event>,
    theme: Option<Theme>,
    mods: wire::Mods,
    seq: u64,
    shown: u64,
    /// When it is to be drawn again by itself.
    due: Option<Instant>,
}

impl View {
    fn new(panel: String) -> View {
        View {
            panel,
            ctx: egui::Context::default(),
            input: Input::default(),
            events: Vec::new(),
            theme: None,
            mods: wire::Mods::default(),
            seq: 0,
            shown: 0,
            due: None,
        }
    }

    fn take(&mut self, mut input: Input) {
        self.events.extend(std::mem::take(&mut input.events).into_iter().filter_map(event));
        self.input = input;
    }

    fn draw(&mut self, id: u32, t0: Instant, panel: Option<&mut PanelFn>, app: &App) -> (Paint, Vec<u8>) {
        if self.theme.as_ref() != Some(&self.input.theme) {
            dress(&self.ctx, &self.input.theme);
            self.theme = Some(self.input.theme.clone());
        }
        let size = egui::vec2(self.input.size[0], self.input.size[1]);
        let mut raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
            max_texture_side: (self.input.max_texture_side > 0).then_some(self.input.max_texture_side),
            time: Some(t0.elapsed().as_secs_f64()),
            events: std::mem::take(&mut self.events),
            focused: true,
            ..Default::default()
        };
        // only when they change: egui draws again after every event, so this one at each drawing
        // would have the panel drawn for ever
        if self.mods != self.input.mods {
            self.mods = self.input.mods;
            raw.events.insert(0, egui::Event::ModifiersChanged(modifiers(self.mods)));
        }
        raw.viewports.entry(egui::ViewportId::ROOT).or_default().native_pixels_per_point = Some(self.input.pixels_per_point);
        let mut panel = panel;
        let mut full = self.ctx.run_ui(raw, |ui| match &mut panel {
            Some(draw) => {
                egui::Frame::new().inner_margin(8.0).show(ui, |ui| draw(ui, app));
            }
            None => {
                ui.label(format!("This add-on has no panel \"{}\".", self.panel));
            }
        });
        self.seq += 1;
        let delay = full
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map_or(Duration::MAX, |v| v.repaint_delay);
        // an animation goes at 60 pictures a second at most
        self.due = Instant::now()
            .checked_add(delay.max(Duration::from_millis(16)))
            .filter(|_| delay < Duration::from_secs(3600));

        let mut p = Paint {
            view: id,
            seq: self.seq,
            input: self.input.seq,
            ..Default::default()
        };
        let mut vertices: Vec<u8> = Vec::new();
        let mut indices: Vec<u8> = Vec::new();
        for c in self.ctx.tessellate(full.shapes, full.pixels_per_point) {
            let egui::epaint::Primitive::Mesh(m) = c.primitive else { continue };
            let r = c.clip_rect;
            p.meshes.push(PaintMesh {
                clip: [r.min.x, r.min.y, r.max.x, r.max.y],
                texture: texture_number(m.texture_id),
                vertices: [p.vertices, m.vertices.len() as u32],
                indices: [p.indices, m.indices.len() as u32],
            });
            p.vertices += m.vertices.len() as u32;
            p.indices += m.indices.len() as u32;
            for v in &m.vertices {
                for f in [v.pos.x, v.pos.y, v.uv.x, v.uv.y] {
                    vertices.extend(f.to_le_bytes());
                }
                vertices.extend(v.color.to_array());
            }
            for i in &m.indices {
                indices.extend(i.to_le_bytes());
            }
        }
        let mut blob = vertices;
        blob.extend(indices);
        for (id, deltas) in std::mem::take(&mut full.textures_delta.set) {
            for d in deltas {
                let egui::ImageData::Color(image) = d.image;
                p.textures.push(PaintTexture {
                    id: texture_number(id),
                    size: image.size.map(|s| s as u32),
                    at: d.pos.map(|at| at.map(|v| v as u32)),
                    nearest: d.options.magnification == egui::TextureFilter::Nearest,
                });
                blob.extend(image.pixels.iter().flat_map(|c| c.to_array()));
            }
        }
        p.free = std::mem::take(&mut full.textures_delta.free).into_iter().map(texture_number).collect();
        p.cursor = format!("{:?}", full.platform_output.cursor_icon);
        p.wants_keyboard = self.ctx.egui_wants_keyboard_input();
        for c in full.platform_output.commands {
            match c {
                egui::OutputCommand::CopyText(t) => p.copy = Some(t),
                egui::OutputCommand::OpenUrl(u) => p.open_url = Some(u.url),
                _ => {}
            }
        }
        (p, blob)
    }
}

fn texture_number(id: egui::TextureId) -> u64 {
    match id {
        egui::TextureId::Managed(n) => n * 2,
        egui::TextureId::User(n) => n * 2 + 1,
    }
}

fn modifiers(m: wire::Mods) -> egui::Modifiers {
    egui::Modifiers {
        alt: m.alt,
        ctrl: m.ctrl,
        shift: m.shift,
        command: m.command,
        mac_cmd: m.command && !m.ctrl,
    }
}

fn event(e: Event) -> Option<egui::Event> {
    Some(match e {
        Event::Move { x, y } => egui::Event::PointerMoved(egui::pos2(x, y)),
        Event::Button { x, y, button, pressed, mods } => egui::Event::PointerButton {
            pos: egui::pos2(x, y),
            button: match button {
                0 => egui::PointerButton::Primary,
                1 => egui::PointerButton::Secondary,
                _ => egui::PointerButton::Middle,
            },
            pressed,
            modifiers: modifiers(mods),
        },
        Event::Gone => egui::Event::PointerGone,
        Event::Wheel { dx, dy, unit, mods } => egui::Event::MouseWheel {
            unit: match unit.as_str() {
                "line" => egui::MouseWheelUnit::Line,
                "page" => egui::MouseWheelUnit::Page,
                _ => egui::MouseWheelUnit::Point,
            },
            delta: egui::vec2(dx, dy),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: modifiers(mods),
        },
        Event::Zoom { by } => egui::Event::Zoom(by),
        Event::Key { key, pressed, repeat, mods } => egui::Event::Key {
            key: egui::Key::from_name(&key)?,
            physical_key: None,
            pressed,
            repeat,
            modifiers: modifiers(mods),
        },
        Event::Text { text } => egui::Event::Text(text),
        Event::Copy => egui::Event::Copy,
        Event::Cut => egui::Event::Cut,
        Event::Paste { text } => egui::Event::Paste(text),
    })
}

/// Gives the panel the application's colours and text size.
fn dress(ctx: &egui::Context, t: &Theme) {
    let rgb = |c: [u8; 3]| egui::Color32::from_rgb(c[0], c[1], c[2]);
    ctx.set_theme(if t.dark { egui::Theme::Dark } else { egui::Theme::Light });
    ctx.all_styles_mut(|s| {
        let v = &mut s.visuals;
        v.panel_fill = rgb(t.panel);
        v.window_fill = rgb(t.panel);
        v.extreme_bg_color = rgb(t.field);
        v.selection.bg_fill = rgb(t.accent);
        v.weak_text_color = Some(rgb(t.weak_text));
        v.widgets.noninteractive.fg_stroke.color = rgb(t.text);
        for (w, fill) in [
            (&mut v.widgets.inactive, t.widget),
            (&mut v.widgets.hovered, t.widget_hovered),
            (&mut v.widgets.active, t.widget_hovered),
        ] {
            w.weak_bg_fill = rgb(fill);
            w.bg_fill = rgb(fill);
            w.fg_stroke.color = rgb(t.text);
        }
        if t.text_size > 0.0 {
            let by = t.text_size / s.text_styles.get(&egui::TextStyle::Body).map_or(13.0, |f| f.size);
            for f in s.text_styles.values_mut() {
                f.size *= by;
            }
        }
    });
}
