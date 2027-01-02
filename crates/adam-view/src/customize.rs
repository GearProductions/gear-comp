//! "Customise the interface" (Gear step 7): the floating window opened by the top bar's palette
//! button and by File > Customise the interface. Colours, shape, the workspaces as schematic
//! cards (save the current layout, reset it), and the theme shared as a small JSON file.
//! Everything applies at once and is saved. The same controls, in the same order and with the
//! same defaults, as Gear Photo's window (only the accent is each application's own); the
//! colours and the shape are also the Interface part of Settings (`look_rows`).

use crate::gutter::Gutter;
use crate::gear_theme::{Contrast, Density, Radius, Theme, Tint, UiPrefs};
use crate::i18n::t;
use crate::{App, Tab, WsAction, Workspace};
use eframe::egui;
use egui_dock::{DockState, Node, NodeIndex};

/// The window's width (the board: 400).
const WIDTH: f32 = 400.0;
/// The labels' column (the board: 122).
const LABEL: f32 = 122.0;
/// A row's controls (the board: 34 high).
const ROW_H: f32 = 34.0;

/// The accents offered: Gear Comp's mint first (its logo's, the default), the former amber,
/// Gear Photo's sky blue, the family's colours that read on every grey (Gear Render's blue and
/// Gear Sim's orange fall below 3:1 on the lighter warm greys, GEAR gold on the light ones), and
/// pink.
const SWATCHES: [(&str, [u8; 3]); 6] = [
    ("Gear Comp mint", crate::theme::GEAR_COMP_ACCENT),
    ("Amber", crate::theme::AMBER),
    ("Sky blue", [0x5c, 0xb2, 0xeb]),
    ("Leaf green", [0x6c, 0xbf, 0x84]),
    ("Purple", [0xa4, 0x87, 0xf0]),
    ("Pink", [0xe8, 0x70, 0x9f]),
];

/// The workspaces shown as cards first (the top bar's), then the user's.
const CARDS: [(&str, &str); 5] = [("Compositing", "Compositing"), ("Photo", "Photo"), ("Node Graph", "Graph"), ("Review", "Review"), ("Roro_singlescreen", "Roro_singlescreen")];

/// What "Export the theme…" writes: the interface's preferences and the saved layouts.
#[derive(serde::Serialize, serde::Deserialize)]
struct Shared {
    ui: UiPrefs,
    #[serde(default)]
    workspaces: Vec<Workspace>,
}

/// The theme file "Export the theme…" writes: Gear Comp's preferences, with Gear Photo's names of the
/// theme, the contrast and the corners beside them (`light`, `high_contrast`, `corners`) so that
/// Gear Photo reads them too.
fn theme_json(u: &UiPrefs, workspaces: &[Workspace]) -> Result<String, String> {
    let mut v = serde_json::to_value(Shared { ui: u.clone(), workspaces: workspaces.to_vec() }).map_err(|e| e.to_string())?;
    if let Some(o) = v.get_mut("ui").and_then(|x| x.as_object_mut()) {
        o.insert("light".into(), serde_json::Value::Bool(u.theme == Theme::Light));
        o.insert("high_contrast".into(), serde_json::Value::Bool(u.contrast == Contrast::High));
        o.insert("corners".into(), serde_json::to_value(u.radius).map_err(|e| e.to_string())?);
    }
    serde_json::to_string_pretty(&v).map_err(|e| e.to_string())
}

/// A theme file read: Gear Comp's own or Gear Photo's (its `light`, `high_contrast` and `corners` read
/// as the theme, the contrast and the corners; its layouts, of Gear Photo's panels, left aside).
fn read_theme(txt: &str) -> Result<(UiPrefs, Vec<Workspace>), String> {
    let v: serde_json::Value = serde_json::from_str(txt).map_err(|e| e.to_string())?;
    let ui = v.get("ui").filter(|x| x.is_object()).ok_or_else(|| "no \"ui\" part".to_string())?;
    let mut u: UiPrefs = serde_json::from_value(ui.clone()).map_err(|e| e.to_string())?;
    let photo = ui.get("theme").is_none() && ui.get("light").is_some();
    if photo {
        if let Some(l) = ui.get("light").and_then(|x| x.as_bool()) {
            u.theme = if l { Theme::Light } else { Theme::Dark };
        }
        if let Some(h) = ui.get("high_contrast").and_then(|x| x.as_bool()) {
            u.contrast = if h { Contrast::High } else { Contrast::Normal };
        }
        if let Some(r) = ui.get("corners").and_then(|x| serde_json::from_value::<Radius>(x.clone()).ok()) {
            u.radius = r;
        }
        return Ok((u, Vec::new()));
    }
    let workspaces = match v.get("workspaces") {
        Some(w) => serde_json::from_value(w.clone()).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    Ok((u, workspaces))
}

/// A part's title: small capitals in bold `ink_muted`, spaced out.
fn title(ui: &mut egui::Ui, text: &str) {
    let pal = crate::gear_theme::look().pal;
    let mut job = egui::text::LayoutJob::default();
    job.append(&text.to_uppercase(), 0.0, egui::TextFormat { font_id: egui::FontId::new(11.0, crate::theme::bold_family()), color: pal.ink_muted, extra_letter_spacing: 1.0, ..Default::default() });
    ui.label(job);
    ui.add_space(4.0);
}

/// A row: its label in the column on the left, `body` filling the rest (its width given).
fn row<R>(ui: &mut egui::Ui, label: &str, height: f32, body: impl FnOnce(&mut egui::Ui, f32) -> R) -> R {
    let pal = crate::gear_theme::look().pal;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        let (col, _) = ui.allocate_exact_size(egui::vec2(LABEL, height), egui::Sense::hover());
        ui.painter().text(egui::pos2(col.left(), col.center().y), egui::Align2::LEFT_CENTER, label, egui::FontId::proportional(13.0), pal.ink_muted);
        let w = ui.available_width();
        body(ui, w)
    })
    .inner
}

/// A thin `line` across the window between two parts.
fn rule(ui: &mut egui::Ui) {
    ui.add_space(3.0);
    let r = ui.available_rect_before_wrap();
    ui.painter().hline(r.x_range(), r.top().round() + 0.5, egui::Stroke::new(1.0, crate::gear_theme::look().pal.line));
    ui.add_space(16.0);
}

/// A note in small `ink_muted` text, wrapped.
fn note(ui: &mut egui::Ui, text: &str) {
    ui.add(egui::Label::new(egui::RichText::new(text).size(11.5).color(crate::gear_theme::look().pal.ink_muted)).wrap());
}

/// The text size of a segmented group's labels: 13 px, smaller (to 10) when the widest label, 13 px
/// wide `widest`, would not fit a part `part` wide with 6 px either side.
fn segment_text_size(widest: f32, part: f32) -> f32 {
    let room = part - 12.0;
    if widest <= room || widest <= 0.0 {
        13.0
    } else {
        (13.0 * room / widest).clamp(10.0, 13.0)
    }
}

/// A segmented group filling `width`: the options in equal parts of a `sunken` pill, the chosen
/// one lighter and in bold. The index clicked, if another. Its text 13 px, smaller when the
/// longest label (in bold) would not fit its part (five greys ran into one another).
fn segmented_fill(ui: &mut egui::Ui, labels: &[&str], on: usize, width: f32) -> Option<usize> {
    let pal = crate::gear_theme::look().pal;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, ROW_H), egui::Sense::hover());
    ui.painter().rect_filled(rect, egui::CornerRadius::same(255), pal.sunken);
    let w = (rect.width() - 4.0) / labels.len() as f32;
    let widest = labels
        .iter()
        .map(|l| ui.painter().layout_no_wrap(l.to_string(), egui::FontId::new(13.0, crate::theme::bold_family()), pal.ink).size().x)
        .fold(0.0, f32::max);
    let size = segment_text_size(widest, w);
    let mut picked = None;
    for (k, label) in labels.iter().enumerate() {
        let r = egui::Rect::from_min_size(egui::pos2(rect.left() + 2.0 + w * k as f32, rect.top() + 2.0), egui::vec2(w, ROW_H - 4.0));
        let resp = ui.interact(r, ui.id().with(("seg_fill", labels[0], k)), egui::Sense::click());
        let chosen = k == on;
        if chosen {
            ui.painter().rect_filled(r, egui::CornerRadius::same(255), pal.raised);
        } else if resp.hovered() {
            ui.painter().rect_filled(r, egui::CornerRadius::same(255), pal.hover);
        }
        let font = if chosen { egui::FontId::new(size, crate::theme::bold_family()) } else { egui::FontId::proportional(size) };
        ui.painter().text(r.center(), egui::Align2::CENTER_CENTER, *label, font, if chosen || resp.hovered() { pal.ink } else { pal.ink_muted });
        crate::guide_ui::mark_response(ui, label, &resp);
        if resp.clicked() && !chosen {
            picked = Some(k);
        }
    }
    picked
}

/// The leaves of a dock's main surface laid out in `rect` (its splits' fractions), in order.
fn leaf_rects(tree: &egui_dock::Tree<Tab>, n: NodeIndex, rect: egui::Rect, out: &mut Vec<egui::Rect>) {
    if n.0 >= tree.len() {
        return;
    }
    match &tree[n] {
        Node::Leaf(_) => out.push(rect),
        Node::Vertical(s) => {
            let y = rect.top() + rect.height() * s.fraction;
            leaf_rects(tree, n.left(), egui::Rect::from_min_max(rect.min, egui::pos2(rect.right(), y)), out);
            leaf_rects(tree, n.right(), egui::Rect::from_min_max(egui::pos2(rect.left(), y), rect.max), out);
        }
        Node::Horizontal(s) => {
            let x = rect.left() + rect.width() * s.fraction;
            leaf_rects(tree, n.left(), egui::Rect::from_min_max(rect.min, egui::pos2(x, rect.bottom())), out);
            leaf_rects(tree, n.right(), egui::Rect::from_min_max(egui::pos2(x, rect.top()), rect.max), out);
        }
        Node::Empty => {}
    }
}

/// A workspace's card: a schematic of its windows (the first, the main one, in the accent, the
/// others in grey), its name under it; framed in the accent when it is the one shown.
fn workspace_card(ui: &mut egui::Ui, name: &str, dock: &DockState<Tab>, on: bool, size: egui::Vec2) -> egui::Response {
    let pal = crate::gear_theme::look().pal;
    let (rect, r) = ui.allocate_exact_size(size, egui::Sense::click());
    let round = egui::CornerRadius::same(14);
    ui.painter().rect_filled(rect, round, if r.hovered() { pal.hover } else { pal.sunken });
    let pic = egui::Rect::from_min_max(rect.min + egui::vec2(8.0, 8.0), egui::pos2(rect.right() - 8.0, rect.bottom() - 30.0));
    let mut leaves = Vec::new();
    leaf_rects(dock.main_surface(), NodeIndex::root(), pic, &mut leaves);
    for (k, l) in leaves.iter().enumerate() {
        ui.painter().rect_filled(l.shrink(2.0), 4.0, if k == 0 { pal.accent } else { pal.line });
    }
    ui.painter().text(egui::pos2(rect.left() + 8.0, rect.bottom() - 15.0), egui::Align2::LEFT_CENTER, name, egui::FontId::new(12.5, crate::theme::bold_family()), pal.ink);
    if on {
        ui.painter().rect_stroke(rect, round, egui::Stroke::new(2.0, pal.accent), egui::StrokeKind::Inside);
    }
    crate::guide_ui::mark_response(ui, name, &r);
    r
}

/// The buttons that follow as the board's pills (`sunken` on the window, round ends, 30 high).
fn pills(ui: &mut egui::Ui) {
    let pal = crate::gear_theme::look().pal;
    ui.spacing_mut().button_padding = egui::vec2(12.0, 7.0);
    ui.spacing_mut().item_spacing.x = 8.0;
    let v = &mut ui.style_mut().visuals.widgets;
    for w in [&mut v.inactive, &mut v.hovered, &mut v.active, &mut v.open] {
        w.corner_radius = egui::CornerRadius::same(15);
    }
    v.inactive.weak_bg_fill = pal.sunken;
    v.inactive.bg_fill = pal.sunken;
    v.inactive.bg_stroke = egui::Stroke::NONE;
}

impl App {
    /// The window, when open: at the right of the screen under the top bar, over the panels.
    pub(crate) fn customize_window(&mut self, ctx: &egui::Context) {
        if !self.dialogs.customize {
            return;
        }
        if self.dialogs.ws_name.is_none() {
            crate::guide_ui::close_on_esc(ctx, &mut self.dialogs.customize);
            if !self.dialogs.customize {
                return;
            }
        }
        let l = crate::gear_theme::look();
        let screen = ctx.content_rect();
        let top = 80.0;
        egui::Area::new(egui::Id::new("customize_window"))
            .order(egui::Order::Foreground)
            .fixed_pos(egui::pos2(screen.right() - 30.0 - WIDTH, screen.top() + top))
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(l.pal.raised)
                    .stroke(egui::Stroke::new(1.0, l.pal.line))
                    .corner_radius(egui::CornerRadius::same(l.radius_card))
                    .shadow(egui::epaint::Shadow { offset: [0, 8], blur: 28, spread: 0, color: egui::Color32::from_black_alpha(90) })
                    .inner_margin(egui::Margin::same(16))
                    .show(ui, |ui| {
                        ui.set_width(WIDTH - 32.0);
                        crate::guide_ui::mark(ui.ctx(), ui.layer_id(), t("Customise the interface"), ui.max_rect());
                        self.customize_header(ui);
                        let h = (screen.height() - top - 20.0 - 72.0).max(200.0);
                        egui::ScrollArea::vertical().max_height(h).min_scrolled_height(h).auto_shrink([false, true]).show_gutter(ui, |ui| {
                            self.customize_ui(ui);
                        });
                    });
            });
    }

    /// The header: the palette, the title, the close button.
    fn customize_header(&mut self, ui: &mut egui::Ui) {
        let pal = crate::gear_theme::look().pal;
        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(egui::vec2(18.0, 30.0), egui::Sense::hover());
            crate::icons::paint(ui.painter(), egui::Rect::from_center_size(r.center(), egui::vec2(18.0, 18.0)), "personnaliser", pal.ink, pal.ink);
            ui.add_space(4.0);
            ui.label(egui::RichText::new(t("Customise the interface")).font(egui::FontId::new(16.0, crate::theme::bold_family())).color(pal.ink));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (rect, r) = ui.allocate_exact_size(egui::vec2(30.0, 30.0), egui::Sense::click());
                ui.painter().circle_filled(rect.center(), 15.0, if r.hovered() { pal.hover } else { pal.sunken });
                crate::icons::paint(ui.painter(), egui::Rect::from_center_size(rect.center(), egui::vec2(10.0, 10.0)), "fermer", pal.ink, pal.ink);
                let r = r.on_hover_text(t("Close"));
                crate::guide_ui::mark_response(ui, t("Close"), &r);
                if r.clicked() {
                    self.dialogs.customize = false;
                }
            });
        });
        ui.add_space(10.0);
    }

    /// The window's content.
    fn customize_ui(&mut self, ui: &mut egui::Ui) {
        let mut u = self.prefs.ui.clone();
        ui.spacing_mut().item_spacing.y = 12.0;
        Self::look_rows(ui, &mut u);
        rule(ui);

        title(ui, t("Layout"));
        self.customize_workspaces(ui);
        ui.add_space(4.0);
        self.customize_share(ui, &mut u);

        if u != self.prefs.ui {
            crate::theme::apply_ui(ui.ctx(), &u);
            self.prefs.ui = u;
            self.prefs.save();
        }
    }

    /// The colours and the shape, in Gear Photo's order (also the Interface part of Settings):
    /// each change made in `u`.
    pub(crate) fn look_rows(ui: &mut egui::Ui, u: &mut UiPrefs) {
        let pal = crate::gear_theme::look().pal;
        title(ui, t("Colours"));
        row(ui, t("Theme"), ROW_H, |ui, w| {
            if let Some(k) = segmented_fill(ui, &[t("Dark"), crate::i18n::tc("theme", "Light")], (u.theme == Theme::Light) as usize, w) {
                u.theme = if k == 1 { Theme::Light } else { Theme::Dark };
            }
        });
        let current = u.accent.unwrap_or(crate::theme::GEAR_COMP_ACCENT);
        row(ui, t("Accent"), 62.0, |ui, _| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 6.0;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    for (name, c) in SWATCHES {
                        let (rect, r) = ui.allocate_exact_size(egui::vec2(26.0, 26.0), egui::Sense::click());
                        ui.painter().circle_filled(rect.center(), 11.0, egui::Color32::from_rgb(c[0], c[1], c[2]));
                        if current == c {
                            // the chosen one: ringed in `ink`
                            ui.painter().circle_stroke(rect.center(), 12.5, egui::Stroke::new(2.0, pal.ink));
                        }
                        let r = r.on_hover_text(t(name));
                        crate::guide_ui::mark_response(ui, t(name), &r);
                        if r.clicked() {
                            // the colour itself, the default's too: a choice stays when the default changes
                            u.accent = Some(c);
                        }
                    }
                });
                // any colour: its swatch (the picker, with its eyedropper) and its value in mono
                egui::Frame::new().fill(pal.sunken).corner_radius(egui::CornerRadius::same(8)).inner_margin(egui::Margin::symmetric(6, 4)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().interact_size = egui::vec2(18.0, 18.0);
                        let lin = egui::Rgba::from(egui::Color32::from_rgb(current[0], current[1], current[2]));
                        let mut c = [lin.r(), lin.g(), lin.b(), 1.0];
                        if crate::color_picker::button(ui, egui::Id::new("customize_accent"), &mut c, 1.0, false, t("Accent")) {
                            let s = egui::Color32::from(egui::Rgba::from_rgb(c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)));
                            let rgb = [s.r(), s.g(), s.b()];
                            u.accent = Some(rgb);
                        }
                        ui.label(egui::RichText::new(format!("#{:02x}{:02x}{:02x}", current[0], current[1], current[2])).font(egui::FontId::monospace(11.5)).color(pal.ink));
                    });
                });
            });
        });
        row(ui, t("Greys"), ROW_H, |ui, w| {
            let names: Vec<&str> = Tint::ALL.iter().map(|x| t(x.label())).collect();
            let on = Tint::ALL.iter().position(|x| *x == u.tint).unwrap_or(0);
            if let Some(k) = segmented_fill(ui, &names, on, w) {
                u.tint = Tint::ALL[k];
            }
        });
        // the greys' level, the current theme's own (light: its tokens are the lightest wanted)
        row(ui, t("Grey level"), ROW_H, |ui, w| {
            let (lo, hi) = u.grey_range();
            let mut v = u.grey();
            ui.spacing_mut().item_spacing.x = 8.0;
            let side = |ui: &mut egui::Ui, s: &str| {
                ui.label(egui::RichText::new(s).size(11.5).color(pal.ink_muted));
            };
            let width = |ui: &egui::Ui, s: &str| ui.painter().layout_no_wrap(s.to_string(), egui::FontId::proportional(11.5), pal.ink_muted).size().x;
            let ends = width(ui, t("Darker")) + width(ui, t("Lighter"));
            side(ui, t("Darker"));
            ui.spacing_mut().slider_width = (w - ends - 2.0 * 8.0 - 4.0).max(80.0);
            let r = ui.add(egui::Slider::new(&mut v, lo..=hi).show_value(false).handle_shape(egui::style::HandleShape::Circle));
            side(ui, t("Lighter"));
            // the value shown while hovered ("+0.40"), what the level does in this theme after it
            let mut shown = format!("{}{:.2}", if v > 0.0 { "+" } else if v < 0.0 { "\u{2212}" } else { "" }, v.abs());
            if crate::i18n::decimal_comma() {
                shown = shown.replace('.', ",");
            }
            let tip = if u.theme == Theme::Light { t("how grey the light theme is: at the right, its lightest") } else { t("how deep or light the dark theme's greys are") };
            let r = r.on_hover_text(format!("{shown}   ({tip})"));
            crate::guide_ui::mark_response(ui, t("Grey level"), &r);
            // double click: the theme's own greys
            let r = crate::slider_reset(r, ui, &mut v, 0.0);
            if r.changed() {
                // a magnet at 0: within 3 % of the course, the theme's own greys
                if v.abs() <= (hi - lo) * 0.03 {
                    v = 0.0;
                }
                u.set_grey(v);
            }
        });
        row(ui, t("Contrast"), ROW_H, |ui, w| {
            if let Some(k) = segmented_fill(ui, &[t("Normal"), t("High")], (u.contrast == Contrast::High) as usize, w) {
                u.contrast = if k == 1 { Contrast::High } else { Contrast::Normal };
            }
        });
        note(ui, t("The colours tied to the image (histogram, R, G, B channels, the nodes' colours) do not change."));
        rule(ui);

        title(ui, t("Shape"));
        row(ui, t("Corners"), ROW_H, |ui, w| {
            let all = [Radius::Sharp, Radius::Soft, Radius::Round];
            let on = all.iter().position(|x| *x == u.radius).unwrap_or(2);
            if let Some(k) = segmented_fill(ui, &[t("Sharp"), t("Soft"), t("Round")], on, w) {
                u.radius = all[k];
            }
        });
        row(ui, t("Density"), ROW_H, |ui, w| {
            let all = [Density::Compact, Density::Comfort, Density::Airy];
            let on = all.iter().position(|x| *x == u.density).unwrap_or(2);
            if let Some(k) = segmented_fill(ui, &[t("Compact"), t("Comfort"), t("Airy")], on, w) {
                u.density = all[k];
            }
        });
        row(ui, t("Text size"), ROW_H, |ui, w| {
            let sizes = [12u8, 13, 14];
            let on = sizes.iter().position(|s| *s == u.text_size).unwrap_or(1);
            if let Some(k) = segmented_fill(ui, &["12", "13", "14"], on, w) {
                u.text_size = sizes[k];
            }
        });
    }

    /// The workspaces as cards (the top bar's, then the user's), "Save current layout…", "Reset".
    fn customize_workspaces(&mut self, ui: &mut egui::Ui) {
        let mut cards: Vec<(String, String, DockState<Tab>, bool)> = Vec::new();
        for (key, label) in CARDS {
            if let Some(ws) = crate::builtin_workspace(key) {
                cards.push((key.to_string(), t(label).to_string(), ws.dock, false));
            }
        }
        for w in &self.user_workspaces {
            cards.push((w.name.clone(), w.name.clone(), w.dock.clone(), true));
        }
        let gap = 10.0;
        let w = ((ui.available_width() - gap) / 2.0).floor();
        let mut delete = None;
        for pair in cards.chunks(2) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (key, label, dock, user) in pair {
                    let r = workspace_card(ui, label, dock, self.workspace == *key, egui::vec2(w, 90.0));
                    let r = r.on_hover_text(if *user { t("Click: this layout (right click: delete it)") } else { t("Click: this workspace as Gear Comp opens it") });
                    if r.clicked() {
                        self.ws_actions.push(WsAction::Apply(key.clone()));
                    }
                    if *user {
                        r.context_menu(|ui| {
                            if ui.button(t("Delete this layout")).clicked() {
                                delete = Some(key.clone());
                                ui.close();
                            }
                        });
                    }
                }
            });
        }
        if let Some(k) = delete {
            self.ws_actions.push(WsAction::Delete(k));
        }
        ui.horizontal(|ui| {
            pills(ui);
            match self.dialogs.ws_name.as_mut() {
                // naming the layout being saved
                Some(name) => {
                    let edit = ui.add(egui::TextEdit::singleline(name).hint_text(t("Name of the layout")).desired_width(170.0));
                    edit.request_focus();
                    let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let n = name.trim().to_string();
                    if (ui.add_enabled(!n.is_empty(), egui::Button::new(t("Save"))).clicked() || enter) && !n.is_empty() {
                        self.ws_actions.push(WsAction::Save(n));
                        self.dialogs.ws_name = None;
                    } else if ui.button(t("Cancel")).clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        self.dialogs.ws_name = None;
                    }
                }
                None => {
                    if crate::guide_ui::button(ui, "Save current layout…").on_hover_text(t("The windows as they are now, kept under a name")).clicked() {
                        self.dialogs.ws_name = Some(String::new());
                    }
                    if crate::guide_ui::button(ui, "Reset").on_hover_text(t("This workspace as Gear Comp opens it")).clicked() {
                        let name = if crate::builtin_workspace(&self.workspace).is_some() { self.workspace.clone() } else { "Compositing".to_string() };
                        self.reset_workspace(&name);
                    }
                }
            }
        });
        note(ui, t("Each window moves, docks or comes off by dragging its title bar; the layout you get is saved here under a name."));
    }

    /// A preset workspace as Gear Comp opens it (a saved one of the same name is left aside).
    fn reset_workspace(&mut self, name: &str) {
        if let Some(ws) = crate::builtin_workspace(name) {
            self.max_restore = None;
            self.column_fit = true;
            self.dock = ws.dock;
            self.detached = ws.detached;
            self.workspace = ws.name;
        }
    }

    /// "Export the theme…", "Import…", "Original values".
    fn customize_share(&mut self, ui: &mut egui::Ui, u: &mut UiPrefs) {
        let pal = crate::gear_theme::look().pal;
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            pills(ui);
            if crate::guide_ui::button(ui, "Export the theme…").on_hover_text(t("Colours, shape and layouts in a small JSON file, to share with the team")).clicked() {
                if let Some(path) = rfd::FileDialog::new().add_filter("Gear theme", &["json"]).set_file_name("adam-theme.json").save_file() {
                    self.message = match theme_json(u, &self.user_workspaces).and_then(|txt| std::fs::write(&path, txt).map_err(|e| e.to_string())) {
                        Ok(()) => format!("{} {}", t("Theme exported:"), path.display()),
                        Err(e) => format!("{} {e}", t("Could not export the theme:")),
                    };
                }
            }
            if crate::guide_ui::button(ui, "Import…").on_hover_text(t("A theme exported by Gear Comp or Gear Photo: its colours, shape and layouts")).clicked() {
                if let Some(path) = rfd::FileDialog::new().add_filter("Gear theme", &["json"]).pick_file() {
                    match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|txt| read_theme(&txt)) {
                        Ok((ui_prefs, workspaces)) => {
                            // each Gear software keeps its own accent
                            let accent = u.accent;
                            *u = ui_prefs;
                            u.accent = accent;
                            for w in workspaces {
                                self.user_workspaces.retain(|x| x.name != w.name);
                                self.user_workspaces.push(w);
                            }
                            crate::save_user_workspaces(&self.user_workspaces);
                            self.message = format!("{} {}", t("Theme imported:"), path.display());
                        }
                        Err(e) => self.message = format!("{} {e}", t("Not a Gear theme:")),
                    }
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let b = egui::Button::new(egui::RichText::new(t("Original values")).color(pal.ink_muted)).frame(false);
                let r = ui.add(b).on_hover_text(t("Colours and shape as Gear Comp comes (the saved layouts stay)"));
                crate::guide_ui::mark_response(ui, t("Original values"), &r);
                if r.clicked() {
                    *u = UiPrefs::default();
                }
            });
        });
        note(ui, t("An exported theme (colours, shape, layouts) is shared with the team; each Gear software keeps its own accent."));
    }
}

#[cfg(test)]
mod segment_tests {
    /// Labels that fit keep 13 px; five greys in a narrow row get smaller text, never below 10.
    #[test]
    fn segment_labels_shrink_to_fit() {
        assert_eq!(super::segment_text_size(40.0, 80.0), 13.0);
        let s = super::segment_text_size(50.0, 54.0);
        assert!(s < 13.0 && 50.0 * s / 13.0 <= 54.0 - 12.0 + 0.01, "{s}");
        assert_eq!(super::segment_text_size(200.0, 30.0), 10.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_theme_reads_back_and_gear_photo_reads_its_theme_and_corners() {
        let u = UiPrefs { theme: Theme::Light, contrast: Contrast::High, radius: Radius::Soft, tint: Tint::Neutral, grey_light: -0.5, ..Default::default() };
        let txt = theme_json(&u, &[]).unwrap();
        let (back, ws) = read_theme(&txt).unwrap();
        assert_eq!((back, ws.len()), (u, 0));
        let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
        assert_eq!((v["ui"]["light"].as_bool(), v["ui"]["high_contrast"].as_bool(), v["ui"]["corners"].as_str()), (Some(true), Some(true), Some("Soft")));
    }

    #[test]
    fn a_gear_photo_theme_is_read() {
        let txt = r#"{"ui": {"light": true, "accent": [92, 178, 235], "tint": "Graphite", "high_contrast": false, "corners": "Sharp", "density": "Compact", "text_size": 14, "options_folded": true, "pen_kind": 1, "grey_dark": 0.4, "grey_light": -0.2}, "workspaces": [{"name": "Mine", "dock": {"photo": "panes"}}]}"#;
        let (u, ws) = read_theme(txt).unwrap();
        assert_eq!((u.theme, u.tint, u.contrast, u.radius, u.density, u.text_size), (Theme::Light, Tint::Graphite, Contrast::Normal, Radius::Sharp, Density::Compact, 14));
        assert_eq!((u.grey_dark, u.grey_light), (0.4, -0.2));
        // its layouts are of Gear Photo's panels
        assert!(ws.is_empty());
        assert!(read_theme("{}").is_err());
    }
}
