//! The general theme: dark palette, Gear Comp's mint accent,
//! HK Grotesk (the identity's font, embedded; Inter, then Segoe UI or a close system font behind it
//! for missing glyphs),
//! JetBrains Mono for monospace text, sliders filled up to the value. The graph keeps its original font
//! ("node" family): node drawing does not change.

use eframe::egui::{self, Color32, FontFamily};
use std::sync::Arc;

/// The application's own accent: the mint at the heart of the gear in Gear Comp's icon.
pub const GEAR_COMP_ACCENT: [u8; 3] = [0x30, 0xc9, 0xa6];

/// The amber, the default accent until 12/11/2026 (the betas'): offered among the accents.
pub const AMBER: [u8; 3] = [0xe3, 0x9b, 0x4f];

/// The accent of the interface now (the user's choice, darkened on a light theme).
pub fn accent() -> Color32 {
    crate::gear_theme::look().pal.accent
}

/// The three states every panel tells the same way: fine, worth a look, wrong.
pub fn ok() -> Color32 {
    crate::gear_theme::look().pal.ok
}
pub fn warn() -> Color32 {
    crate::gear_theme::look().pal.warn
}
pub fn error() -> Color32 {
    crate::gear_theme::look().pal.error
}

/// Graph note fonts: (name, font files to look for: the Windows one first, then fonts with the
/// same metrics or look on Linux and macOS).
pub const NOTE_FONTS: [(&str, &[&str]); 13] = [
    ("Segoe UI", &["segoeui.ttf", "NotoSans-Regular.ttf", "DejaVuSans.ttf"]),
    ("Arial", &["arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"]),
    ("Calibri", &["calibri.ttf", "Carlito-Regular.ttf"]),
    ("Verdana", &["verdana.ttf", "Verdana.ttf", "DejaVuSans.ttf"]),
    ("Bahnschrift", &["bahnschrift.ttf", "DejaVuSansCondensed.ttf"]),
    ("Georgia", &["georgia.ttf", "Georgia.ttf", "Gelasio-Regular.ttf", "DejaVuSerif.ttf"]),
    ("Times New Roman", &["times.ttf", "Times New Roman.ttf", "LiberationSerif-Regular.ttf"]),
    ("Consolas", &["consola.ttf", "Menlo.ttc", "LiberationMono-Regular.ttf", "DejaVuSansMono.ttf"]),
    ("Comic Sans", &["comic.ttf", "Comic Sans MS.ttf", "ComicNeue-Regular.ttf"]),
    ("Impact", &["impact.ttf", "Impact.ttf", "Oswald-Bold.ttf"]),
    ("Segoe Print", &["segoepr.ttf"]),
    ("Segoe Script", &["segoesc.ttf"]),
    ("Ink Free", &["Inkfree.ttf"]),
];

/// Gear interface fonts, embedded (SIL Open Font License, texts in assets/fonts and the notices).
/// HK Grotesk, the Production Gears identity's font: the interface's (Inter behind it, for the
/// glyphs it lacks).
const HK: &[u8] = include_bytes!("../assets/fonts/HKGrotesk-Regular.ttf");
const HK_BOLD: &[u8] = include_bytes!("../assets/fonts/HKGrotesk-SemiBold.ttf");
const INTER: &[u8] = include_bytes!("../assets/fonts/Inter-Regular.ttf");
const INTER_BOLD: &[u8] = include_bytes!("../assets/fonts/Inter-SemiBold.ttf");
const MONO: &[u8] = include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf");
/// Noto Sans CJK (region subsets): Simplified Chinese, Traditional Chinese and Japanese, behind
/// every family for the glyphs the others lack.
const NOTO_SC: &[u8] = include_bytes!("../assets/fonts/NotoSansSC-Regular.otf");
const NOTO_TC: &[u8] = include_bytes!("../assets/fonts/NotoSansTC-Regular.otf");
const NOTO_JP: &[u8] = include_bytes!("../assets/fonts/NotoSansJP-Regular.otf");

/// The CJK fonts in the order they are looked in: the interface language's first, since the
/// two Chinese and Japanese draw many of the characters they share differently.
fn cjk_order() -> [&'static str; 3] {
    use crate::i18n::Lang;
    match crate::i18n::lang() {
        Lang::Ja => ["noto_jp", "noto_sc", "noto_tc"],
        Lang::ZhHant => ["noto_tc", "noto_sc", "noto_jp"],
        _ => ["noto_sc", "noto_tc", "noto_jp"],
    }
}

/// System interface font (Segoe UI on Windows) and its bold: behind Inter, for the glyphs it lacks.
const UI_FONT: &[&str] = &["segoeui.ttf", "Inter-Regular.ttf", "NotoSans-Regular.ttf", "Ubuntu-R.ttf", "Cantarell-Regular.otf", "DejaVuSans.ttf", "Arial.ttf"];
const UI_FONT_BOLD: &[&str] = &["segoeuib.ttf", "Inter-Bold.ttf", "NotoSans-Bold.ttf", "Ubuntu-B.ttf", "Cantarell-Bold.otf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"];

fn font_bytes(names: &[&str]) -> Option<Vec<u8>> {
    adam_core::platform::find_font(names).and_then(|p| std::fs::read(p).ok())
}

/// egui family of a note font (fallback: the interface font).
pub fn note_family(name: &str) -> FontFamily {
    if NOTE_FONTS.iter().any(|(n, _)| *n == name) {
        FontFamily::Name(format!("note:{name}").into())
    } else {
        FontFamily::Proportional
    }
}

/// Bold: label of a setting that is no longer at its default value.
pub fn bold_family() -> FontFamily {
    FontFamily::Name("bold".into())
}

/// Font family of the graph nodes (the one from before the theme).
pub fn node_family() -> FontFamily {
    FontFamily::Name("node".into())
}

/// Fonts (once), then the look of the saved preferences.
pub fn apply(ctx: &egui::Context) {
    install_fonts(ctx);
    apply_ui(ctx, &crate::prefs::Prefs::load().ui);
}

/// The look of `p` (colours, radii, density, text size), applied live: at start and whenever
/// an interface preference changes, never on every frame.
pub fn apply_ui(ctx: &egui::Context, p: &crate::gear_theme::UiPrefs) {
    crate::gear_theme::apply_style(ctx, p, GEAR_COMP_ACCENT);
}

pub(crate) fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let original = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    fonts.families.insert(node_family(), original.clone());
    let mut bold = original.clone();
    if let Some(bytes) = font_bytes(UI_FONT_BOLD) {
        fonts.font_data.insert("segoe_bold".into(), Arc::new(egui::FontData::from_owned(bytes)));
        bold.insert(0, "segoe_bold".into());
    }
    fonts.families.insert(bold_family(), bold);
    // note fonts: each its own family, fallback on the original ones (accents, symbols)
    for (name, files) in NOTE_FONTS {
        let fam = vec![format!("note:{name}")].into_iter().chain(original.clone()).collect::<Vec<_>>();
        if let Some(bytes) = font_bytes(files) {
            fonts.font_data.insert(format!("note:{name}"), Arc::new(egui::FontData::from_owned(bytes)));
            fonts.families.insert(FontFamily::Name(format!("note:{name}").into()), fam);
        } else {
            fonts.families.insert(FontFamily::Name(format!("note:{name}").into()), original.clone());
        }
    }
    if let Some(bytes) = font_bytes(UI_FONT) {
        fonts.font_data.insert("segoe".into(), Arc::new(egui::FontData::from_owned(bytes)));
        if let Some(p) = fonts.families.get_mut(&FontFamily::Proportional) {
            p.insert(0, "segoe".into());
        }
    }
    // HK Grotesk first, Inter then the system font behind it; without hinting (taken from Gear Photo): grid
    // fitting rounds Inter's capitals up to whole pixels (11 instead of the boards' 9.5 at 13)
    let unhinted = egui::FontTweak { hinting: Some(false), ..Default::default() };
    let data = |b: &'static [u8]| Arc::new(egui::FontData::from_static(b).tweak(unhinted.clone()));
    fonts.font_data.insert("inter".into(), data(INTER));
    fonts.font_data.insert("inter_bold".into(), data(INTER_BOLD));
    fonts.font_data.insert("hk".into(), data(HK));
    fonts.font_data.insert("hk_bold".into(), data(HK_BOLD));
    fonts.font_data.insert("mono".into(), data(MONO));
    if let Some(p) = fonts.families.get_mut(&FontFamily::Proportional) {
        p.insert(0, "inter".into());
        p.insert(0, "hk".into());
    }
    if let Some(b) = fonts.families.get_mut(&bold_family()) {
        b.insert(0, "inter_bold".into());
        b.insert(0, "hk_bold".into());
    }
    if let Some(m) = fonts.families.get_mut(&FontFamily::Monospace) {
        m.insert(0, "mono".into());
    }
    // Chinese and Japanese at the end of every family (the graph's, the notes' and bold too)
    fonts.font_data.insert("noto_sc".into(), data(NOTO_SC));
    fonts.font_data.insert("noto_tc".into(), data(NOTO_TC));
    fonts.font_data.insert("noto_jp".into(), data(NOTO_JP));
    for fam in fonts.families.values_mut() {
        fam.extend(cjk_order().iter().map(|s| s.to_string()));
    }
    ctx.set_fonts(fonts);
}

/// A group of a node's settings: its own band of grey (lighter and darker in turn), its name
/// in bold, a small arrow to fold it.
pub fn section<R>(ui: &mut egui::Ui, title: impl Into<egui::WidgetText>, open: bool, body: impl FnOnce(&mut egui::Ui) -> R) {
    crate::sections::folding_band(ui, title, open, body);
}

/// What a card keeps under its contents (the designer, 18/11): what is laid out against the
/// card's bottom edge counts it.
pub const CARD_PAD_BOTTOM: f32 = 4.0;

/// The docked windows as cards (Gear step 2): each one a `surface` card with the card radius,
/// on the `ground` that shows between them, the active tab a raised pill in ink.
pub fn dock_style(base: &egui::Style) -> egui_dock::Style {
    let l = crate::gear_theme::look();
    let pal = l.pal;
    let r = l.radius_card;
    let mut s = egui_dock::Style::from_egui(base);
    // `edge` along the window's sides and bottom, `gap` under the title bar (or a detached window's head)
    s.dock_area_padding = Some(egui::Margin { left: l.edge as i8, right: l.edge as i8, top: l.gap as i8, bottom: l.edge as i8 });
    s.main_surface_border_stroke = egui::Stroke::NONE;
    s.main_surface_border_rounding = egui::CornerRadius::same(r);
    s.separator.width = l.gap;
    s.separator.extra_interact_width = 2.0;
    // the gaps stay `ground`: lib.rs (`dock_gaps`) draws their 2 px thread on hover and drag
    s.separator.color_idle = pal.ground;
    s.separator.color_hovered = pal.ground;
    s.separator.color_dragged = pal.ground;
    // the dock holds every split to this much a side, on every frame: the smallest card there
    // is, the timeline (40). At 160 the timeline could not be its 40 points any more, and the
    // 158 the dock forced on it was saved as the height the user chose. The other cards' smallest
    // sizes are kept in lib.rs (`dock_gaps`): 280 wide, 60 high, 160 when the window is too narrow
    s.separator.extra = 40.0;
    // the tab bar (the designer, 18/11): 28 points, the tab 24 in it, 2 above and below
    s.tab_bar.height = 28.0;
    s.tab_bar.bg_fill = pal.surface;
    s.tab_bar.corner_radius = egui::CornerRadius { nw: r, ne: r, sw: 0, se: 0 };
    s.tab_bar.hline_color = pal.surface;
    // room for the grip on the left and the card buttons on the right (lib.rs)
    s.tab_bar.inner_margin = egui::Margin { left: 30, right: 96, top: 2, bottom: 2 };
    let tab = |text: Color32, bg: Color32| egui_dock::TabInteractionStyle { outline_color: Color32::TRANSPARENT, corner_radius: egui::CornerRadius::same(l.radius_control), bg_fill: bg, text_color: text };
    // the active tab: a raised pill, like the active option of a segmented group
    s.tab.active = tab(pal.ink, pal.raised);
    s.tab.focused = tab(pal.ink, pal.raised);
    s.tab.active_with_kb_focus = tab(pal.ink, pal.raised);
    s.tab.focused_with_kb_focus = tab(pal.ink, pal.raised);
    s.tab.inactive = tab(pal.ink_muted, pal.surface);
    s.tab.inactive_with_kb_focus = tab(pal.ink_muted, pal.surface);
    s.tab.hovered = tab(pal.ink, pal.hover);
    s.tab.hline_below_active_tab_name = false;
    s.tab.tab_body.bg_fill = pal.surface;
    s.tab.tab_body.stroke = egui::Stroke::NONE;
    s.tab.tab_body.corner_radius = egui::CornerRadius { nw: 0, ne: 0, sw: r, se: r };
    // 4 points of the card around its contents (the designer, 18/11)
    s.tab.tab_body.inner_margin = egui::Margin { left: 4, right: 4, top: 2, bottom: CARD_PAD_BOTTOM as i8 };
    s.buttons.close_tab_color = pal.ink_muted;
    s.buttons.close_tab_active_color = pal.ink;
    s.buttons.close_tab_bg_fill = pal.hover;
    s.buttons.add_tab_color = pal.ink_muted;
    s.buttons.add_tab_active_color = pal.ink;
    s.buttons.add_tab_bg_fill = pal.hover;
    s.buttons.add_tab_border_color = pal.surface;
    s.overlay.selection_color = pal.accent.gamma_multiply(0.35);
    s.overlay.button_color = pal.accent;
    s.overlay.button_border_stroke = egui::Stroke::new(1.0, pal.accent);
    s
}

/// The card shadows under the docked windows (`shadow-card`), painted before the cards; then
/// [`card_rims`] once they are drawn.
pub fn card_shadows(painter: &egui::Painter, cards: &[egui::Rect]) {
    let l = crate::gear_theme::look();
    let shadow = if l.dark {
        egui::Shadow { offset: [0, 18], blur: 40, spread: 0, color: Color32::from_black_alpha(115) }
    } else {
        egui::Shadow { offset: [0, 12], blur: 32, spread: 0, color: Color32::from_rgba_unmultiplied(60, 40, 20, 26) }
    };
    for r in cards {
        painter.add(shadow.as_shape(*r, egui::CornerRadius::same(l.radius_card)));
    }
}

/// A light 1 px rim inside each card, in the dark themes (4 % white).
pub fn card_rims(painter: &egui::Painter, cards: &[egui::Rect]) {
    let l = crate::gear_theme::look();
    if !l.dark {
        return;
    }
    for r in cards {
        painter.rect_stroke(*r, egui::CornerRadius::same(l.radius_card), egui::Stroke::new(1.0, Color32::from_white_alpha(10)), egui::StrokeKind::Inside);
    }
}

/// A segmented group (Gear): the options side by side in one pill of the controls' fill
/// (`sunken` on a card, `raised` in a group). The active one is in the accent with `on_accent`
/// for a choice of mode (`mode`: Sliders / Wheels, rgb / rgba), otherwise lighter and in bold.
/// True when the value changed.
pub fn segmented<T: PartialEq + Clone>(ui: &mut egui::Ui, value: &mut T, options: &[(T, &str)], mode: bool) -> bool {
    let l = crate::gear_theme::look();
    let pal = l.pal;
    let fill = ui.visuals().widgets.inactive.bg_fill;
    let lighter = if fill == pal.raised { pal.hover } else { pal.raised };
    let font = egui::TextStyle::Button.resolve(ui.style());
    let galleys: Vec<_> = options.iter().map(|(_, s)| ui.painter().layout_no_wrap(s.to_string(), font.clone(), pal.ink)).collect();
    let pad = egui::vec2(10.0, 4.0);
    // the pill's height: the controls' own when they are set to 24 or more (the viewer bar's
    // 30 px rows), otherwise from the text
    let outer = if ui.spacing().interact_size.y >= 24.0 { ui.spacing().interact_size.y } else { font.size + 2.0 * pad.y + 6.0 };
    let h = outer - 4.0;
    let widths: Vec<f32> = galleys.iter().map(|g| g.size().x + 2.0 * pad.x).collect();
    let total = widths.iter().sum::<f32>() + 4.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(total, outer), egui::Sense::hover());
    ui.painter().rect_filled(rect, egui::CornerRadius::same(255), fill);
    let mut x = rect.left() + 2.0;
    let mut changed = false;
    for (k, ((v, label), w)) in options.iter().zip(&widths).enumerate() {
        let r = egui::Rect::from_min_size(egui::pos2(x, rect.top() + 2.0), egui::vec2(*w, h));
        x += w;
        let resp = ui.interact(r, ui.id().with(("segmented", k, *label)), egui::Sense::click());
        let on = *value == *v;
        let (bg, ink) = match (on, mode) {
            (true, true) => (Some(pal.accent), pal.on_accent),
            (true, false) => (Some(lighter), pal.ink),
            (false, _) if resp.hovered() => (Some(pal.hover), pal.ink),
            _ => (None, pal.ink_muted),
        };
        if let Some(bg) = bg {
            ui.painter().rect_filled(r, egui::CornerRadius::same(255), bg);
        }
        let text = if on && !mode { egui::RichText::new(*label).family(bold_family()) } else { egui::RichText::new(*label) };
        let g = egui::WidgetText::from(text).into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Button);
        ui.painter().galley(r.center() - g.size() / 2.0, g, ink);
        if resp.clicked() && !on {
            *value = v.clone();
            changed = true;
        }
    }
    changed
}

/// A radio button (Gear): a ring with a `line_control` edge, or full in the accent with an
/// `on_accent` dot when it is the choice. (egui's own has no edge: an empty one was a disc of
/// nearly the ground's grey, and the chosen one a small dot in it.)
pub fn radio(ui: &mut egui::Ui, selected: bool, text: impl Into<egui::WidgetText>) -> egui::Response {
    let pal = crate::gear_theme::look().pal;
    let galley = text.into().into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Button);
    let (d, gap) = (14.0, 6.0);
    let size = egui::vec2(d + gap + galley.size().x, ui.spacing().interact_size.y.max(galley.size().y));
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::RadioButton, ui.is_enabled(), selected, galley.text()));
    if ui.is_rect_visible(rect) {
        let c = egui::pos2(rect.left() + d / 2.0, rect.center().y);
        let p = ui.painter();
        if selected {
            p.circle_filled(c, d / 2.0, pal.accent);
            p.circle_filled(c, 2.5, pal.on_accent);
        } else {
            p.circle(c, d / 2.0 - 0.5, pal.sunken, egui::Stroke::new(1.0, if resp.hovered() { pal.ink } else { pal.line_control }));
        }
        let at = egui::pos2(rect.left() + d + gap, rect.center().y - galley.size().y / 2.0);
        p.galley(at, galley, pal.ink);
    }
    resp
}

/// [`radio`] for one value of a choice: a click makes `alternative` the `current` value.
pub fn radio_value<T: PartialEq>(ui: &mut egui::Ui, current: &mut T, alternative: T, text: impl Into<egui::WidgetText>) -> egui::Response {
    let mut resp = radio(ui, *current == alternative, text);
    if resp.clicked() && *current != alternative {
        *current = alternative;
        resp.mark_changed();
    }
    resp
}

/// A check box (Gear): a pill of the controls' fill holding the box and the label; a shortcut
/// written at the end in brackets ("bypass (D)") shows in mono `ink_muted`. The box is empty
/// with a `line_control` edge, or full in the accent with an `on_accent` tick.
pub fn checkbox(ui: &mut egui::Ui, v: &mut bool, text: &str) -> egui::Response {
    let pal = crate::gear_theme::look().pal;
    let (label, key) = match text.rsplit_once(" (") {
        // a longer bracket is a shortcut when it is a chord ("hide mask (Alt+Shift+H)")
        Some((l, k)) if k.ends_with(')') && (k.len() <= 10 || (k.len() <= 20 && k.contains('+'))) => (l, Some(&k[..k.len() - 1])),
        _ => (text, None),
    };
    let font = egui::TextStyle::Button.resolve(ui.style());
    let mono = egui::FontId::monospace(font.size * 0.85);
    let g = ui.painter().layout_no_wrap(label.to_string(), font.clone(), pal.ink);
    let gk = key.map(|k| ui.painter().layout_no_wrap(k.to_string(), mono, pal.ink_muted));
    let boxs = 14.0;
    let (padx, gap) = (8.0, 6.0);
    let w = padx + boxs + gap + g.size().x + gk.as_ref().map_or(0.0, |k| 6.0 + k.size().x) + padx;
    let h = (font.size + 10.0).max(boxs + 8.0);
    let (rect, mut resp) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::click());
    if resp.clicked() {
        *v = !*v;
        resp.mark_changed();
    }
    let fill = if resp.hovered() { pal.hover } else { ui.visuals().widgets.inactive.bg_fill };
    let p = ui.painter();
    p.rect_filled(rect, egui::CornerRadius::same(255), fill);
    let b = egui::Rect::from_center_size(egui::pos2(rect.left() + padx + boxs / 2.0, rect.center().y), egui::vec2(boxs, boxs));
    if *v {
        p.rect_filled(b, 4.0, pal.accent);
        let pts = [b.left_center() + egui::vec2(3.0, 0.0), b.center_bottom() + egui::vec2(-1.0, -3.5), b.right_top() + egui::vec2(-3.0, 3.5)];
        p.add(egui::Shape::line(pts.to_vec(), egui::Stroke::new(1.8, pal.on_accent)));
    } else {
        p.rect(b, 4.0, pal.sunken, egui::Stroke::new(1.0, pal.line_control), egui::StrokeKind::Inside);
    }
    let x = b.right() + gap;
    let gw = g.size().x;
    p.galley(egui::pos2(x, rect.center().y - g.size().y / 2.0), g, pal.ink);
    if let Some(k) = gk {
        p.galley(egui::pos2(x + gw + 6.0, rect.center().y - k.size().y / 2.0), k, pal.ink_muted);
    }
    resp.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::Checkbox, ui.is_enabled(), *v, text));
    resp
}
