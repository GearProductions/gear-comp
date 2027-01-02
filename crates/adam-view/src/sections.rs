//! Building blocks of a properties panel laid out in sections: the node's block, sections that
//! open and close, an on / off switch, and what tells a numbered file (a frame of a possible
//! sequence).
//!
//! Gear: the whole node lives in one `surface` block ([`node_block`]) with a 5 px stripe of the
//! node's colour on its left; its sections are apart by 1 px `line` rules, under neutral titles
//! (`ink`, 13 px bold, a chevron in `ink_faint`), their contents starting where the title's text
//! does; the labels share one column of [`LABEL_W`].

use crate::i18n::t;

/// Colours of the kinds of setting (kept for the panels that still tint a word or an icon).
pub const FILE: egui::Color32 = egui::Color32::from_rgb(110, 205, 120);
pub const COLOUR: egui::Color32 = egui::Color32::from_rgb(255, 170, 70);
pub const PHOTOSHOP: egui::Color32 = egui::Color32::from_rgb(49, 168, 255);
pub const PASSES: egui::Color32 = egui::Color32::from_rgb(70, 205, 200);
pub const AI: egui::Color32 = egui::Color32::from_rgb(190, 130, 255);
pub const FORMAT: egui::Color32 = egui::Color32::from_rgb(235, 210, 80);
pub const RUN: egui::Color32 = egui::Color32::from_rgb(255, 120, 170);

/// Width of the node's stripe, on the block's left edge.
const STRIPE: f32 = 5.0;
/// Room between the stripe and the contents.
const INSET: f32 = 16.0;
/// Corners of the block.
const BLOCK_RADIUS: u8 = 8;
/// Height of a section's title row.
const TITLE_H: f32 = 32.0;
/// Size of the titles (semi-bold 13 px).
const TITLE_SIZE: f32 = 13.0;
/// From the chevron to the title's text, and so to the section's contents.
const TITLE_IN: f32 = 14.0;
/// The labels' column, the same in every section.
pub const LABEL_W: f32 = 108.0;

/// Where the block's rules run (from the stripe to the right border), noted while it is drawn.
const BLOCK_ID: &str = "props_block_span";

/// The node's block: one `surface` ground, a 1 px `line` frame with corners of 8, a 5 px stripe
/// of the node's `colour` down its left edge (cut by the rounding), the contents 16 px from it.
pub fn node_block(ui: &mut egui::Ui, colour: egui::Color32, add: impl FnOnce(&mut egui::Ui)) {
    let pal = crate::gear_theme::look().pal;
    let painter = ui.painter().clone();
    let bg = painter.add(egui::Shape::Noop);
    // to the right of what shows of the panel, before the scroll bar's gutter (gutter.rs)
    let (left, right) = (ui.cursor().left(), ui.clip_rect().right() - 2.0);
    let id = egui::Id::new(BLOCK_ID);
    let before = ui.data(|d| d.get_temp::<(f32, f32)>(id));
    ui.data_mut(|d| d.insert_temp(id, (left + STRIPE, right - 1.0)));
    let margin = egui::Margin { left: (STRIPE + INSET) as i8, right: 12, top: 10, bottom: 8 };
    let r = egui::Frame::new()
        .inner_margin(margin)
        .show(ui, |ui| {
            ui.set_width(right - left - margin.leftf() - margin.rightf());
            add(ui);
        })
        .response
        .rect;
    // a row wider than the panel (a long path) does not push the frame out of sight
    let r = egui::Rect::from_min_max(r.min, egui::pos2(r.right().min(right), r.bottom()));
    ui.data_mut(|d| match before {
        Some(b) => {
            d.insert_temp(id, b);
        }
        None => {
            d.remove_temp::<(f32, f32)>(id);
        }
    });
    let rad = BLOCK_RADIUS;
    let ground = egui::Rect::from_min_max(egui::pos2(r.left() + STRIPE, r.top()), r.max);
    let inner = egui::CornerRadius { nw: 0, sw: 0, ne: rad, se: rad };
    painter.set(
        bg,
        egui::Shape::Vec(vec![egui::Shape::rect_filled(r, rad, colour), egui::epaint::RectShape::filled(ground, inner, pal.surface).into()]),
    );
    painter.rect_stroke(r, rad, egui::Stroke::new(1.0, pal.line), egui::StrokeKind::Inside);
}

thread_local! {
    /// How many sections hold what is drawn now: a section inside another is a plain row.
    static DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn nested() -> bool {
    DEPTH.with(|d| d.get()) > 0
}

/// The block's span (the panel's width outside a block, the section's inside another).
fn span(ui: &egui::Ui) -> (f32, f32) {
    let own = (ui.max_rect().left(), ui.max_rect().right());
    if nested() {
        return own;
    }
    ui.data(|d| d.get_temp::<(f32, f32)>(egui::Id::new(BLOCK_ID))).unwrap_or(own)
}

/// A 1 px `line` rule across the block.
pub fn rule(ui: &mut egui::Ui) {
    let (l, r) = span(ui);
    let y = ui.cursor().top();
    ui.painter().hline(l..=r, y + 0.5, egui::Stroke::new(1.0, crate::gear_theme::look().pal.line));
    ui.add_space(1.0);
}

/// A label in the column the controls start after ([`LABEL_W`]), `ink_muted`.
pub fn label(ui: &mut egui::Ui, en: &'static str) -> egui::Response {
    let h = ui.spacing().interact_size.y;
    let lw = LABEL_W - ui.spacing().item_spacing.x;
    ui.allocate_ui_with_layout(egui::vec2(lw, h), egui::Layout::left_to_right(egui::Align::Center), |ui| {
        ui.set_min_width(lw);
        ui.visuals_mut().override_text_color = Some(crate::gear_theme::look().pal.ink_muted);
        crate::guide_ui::label(ui, en)
    })
    .inner
}

/// Leaves the labels' column empty: a row without a label starts where the controls do.
pub fn skip_label(ui: &mut egui::Ui) {
    ui.add_space(LABEL_W - ui.spacing().item_spacing.x);
}

/// A section's title row: 32 px across the block, its text in `ink`; with `open`, a chevron in
/// `ink_faint`, the whole row clickable and lit in `hover` under the pointer.
fn title_row(ui: &mut egui::Ui, text: &str, open: Option<bool>) -> egui::Response {
    let pal = crate::gear_theme::look().pal;
    let (l, r) = span(ui);
    let w = ui.available_width();
    let sense = if open.is_some() { egui::Sense::click() } else { egui::Sense::hover() };
    // a section inside another: a lighter row (24 px, regular text), no rule above
    let inner = nested();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, if inner { 24.0 } else { TITLE_H }), sense);
    let p = ui.painter();
    // GEAR_COMP_TEST_TITLE_HOVER=<title>: that title drawn as hovered (captures)
    let test_hover = std::env::var("GEAR_COMP_TEST_TITLE_HOVER").is_ok_and(|v| v == text);
    if open.is_some() && (resp.hovered() || test_hover) {
        p.rect_filled(egui::Rect::from_x_y_ranges(l..=r, rect.y_range()), 0.0, pal.hover);
    }
    // the text where the contents start; the chevron hangs in the room before it (in a
    // section inside another: before the text, the contents under the text)
    let mut x = rect.left();
    if let Some(open) = open {
        let c = egui::pos2(if inner { x + 4.0 } else { x - TITLE_IN + 4.0 }, rect.center().y);
        let tri = if open {
            vec![c + egui::vec2(-4.0, -2.5), c + egui::vec2(4.0, -2.5), c + egui::vec2(0.0, 3.0)]
        } else {
            vec![c + egui::vec2(-2.5, -4.0), c + egui::vec2(3.0, 0.0), c + egui::vec2(-2.5, 4.0)]
        };
        p.add(egui::Shape::convex_polygon(tri, pal.ink_faint, egui::Stroke::NONE));
        if inner {
            x += TITLE_IN;
        }
    }
    let family = if inner { egui::FontFamily::Proportional } else { crate::theme::bold_family() };
    p.text(egui::pos2(x, rect.center().y), egui::Align2::LEFT_CENTER, text, egui::FontId::new(TITLE_SIZE, family), pal.ink);
    if open.is_some() {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        resp
    }
}

/// The contents of an open section, from the title's text on.
fn contents<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) {
    let left = if nested() { TITLE_IN as i8 } else { 0 };
    egui::Frame::new().inner_margin(egui::Margin { left, right: 0, top: 0, bottom: 10 }).show(ui, |ui| {
        ui.set_width(ui.available_width());
        DEPTH.with(|d| d.set(d.get() + 1));
        add(ui);
        DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    });
}

/// A section of the panel: a rule, its title that opens or closes it (remembered across
/// sessions, the same for every node), then its contents. `colour` and `band` are kept for the
/// callers; the titles are neutral now.
pub fn section(ui: &mut egui::Ui, key: &'static str, en: &'static str, colour: egui::Color32, band: &mut usize, add: impl FnOnce(&mut egui::Ui)) {
    section_with(ui, key, en, colour, true, band, add)
}

/// [`section`], open or closed the first time it is shown (`open_at_first`).
pub fn section_with(
    ui: &mut egui::Ui,
    key: &'static str,
    en: &'static str,
    _colour: egui::Color32,
    open_at_first: bool,
    band: &mut usize,
    add: impl FnOnce(&mut egui::Ui),
) {
    end_band(ui);
    let id = egui::Id::new(("panel_section", key));
    let mut open = ui.data_mut(|d| *d.get_persisted_mut_or(id, open_at_first));
    // GEAR_COMP_TEST_FOLD=<title>: that section folded (captures)
    open &= !std::env::var("GEAR_COMP_TEST_FOLD").is_ok_and(|v| v == en);
    *band += 1;
    if !nested() {
        rule(ui);
    }
    if title_row(ui, t(en), Some(open)).clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_persisted(id, open));
    }
    if open {
        contents(ui, add);
    }
}

thread_local! {
    /// A band open now (its frame pass and layer): what follows belongs to it until the next.
    static OPEN: std::cell::Cell<Option<(u64, egui::LayerId)>> = const { std::cell::Cell::new(None) };
}

fn close(ui: &mut egui::Ui) {
    let Some((pass, layer)) = OPEN.with(|o| o.take()) else { return };
    // a band left open by another panel or an earlier frame is dropped
    if pass != ui.ctx().cumulative_pass_nr() || layer != ui.layer_id() {
        return;
    }
    ui.add_space(10.0);
}

fn open(ui: &mut egui::Ui) {
    close(ui);
    rule(ui);
    OPEN.with(|o| o.set(Some((ui.ctx().cumulative_pass_nr(), ui.layer_id()))));
}

/// Starts a group for the settings that follow, under a rule and its title: it runs to the next
/// group, or to the end of the node's panel ([`end_bands`]).
pub fn band(ui: &mut egui::Ui, en: &'static str) {
    open(ui);
    title_row(ui, t(en), None);
}

/// Ends the group open now.
pub fn end_band(ui: &mut egui::Ui) {
    close(ui);
}

/// Ends the panel's last group (called once after a node's panel is drawn).
pub fn end_bands(ui: &mut egui::Ui) {
    close(ui);
}

/// A group of settings that folds, under a rule and its title with a chevron
/// (`open_at_first`: how it is the first time; then remembered).
pub fn folding_band<R>(ui: &mut egui::Ui, title: impl Into<egui::WidgetText>, open_at_first: bool, body: impl FnOnce(&mut egui::Ui) -> R) {
    let title: egui::WidgetText = title.into();
    let id = ui.id().with(("folding_band", title.text().to_string()));
    let mut is_open = ui.data_mut(|d| *d.get_persisted_mut_or(id, open_at_first));
    close(ui);
    if !nested() {
        rule(ui);
    }
    if title_row(ui, title.text(), Some(is_open)).clicked() {
        is_open = !is_open;
        ui.data_mut(|d| d.insert_persisted(id, is_open));
    }
    if is_open {
        contents(ui, body);
    }
}

/// [`setting`] with a control at the right of the group's title (Gear: "Correction  [Sliders | Wheels]").
pub fn setting_with(ui: &mut egui::Ui, en: &'static str, right: impl FnOnce(&mut egui::Ui), add: impl FnOnce(&mut egui::Ui)) {
    band_with(ui, en, right);
    add(ui);
    close(ui);
}

/// [`band`] with a control at the right of its title; the group runs to [`end_band`].
pub fn band_with(ui: &mut egui::Ui, en: &'static str, right: impl FnOnce(&mut egui::Ui)) {
    open(ui);
    let w = ui.available_width();
    ui.allocate_ui_with_layout(egui::vec2(w, TITLE_H), egui::Layout::left_to_right(egui::Align::Center), |ui| {
        ui.set_min_height(TITLE_H);
        let pal = crate::gear_theme::look().pal;
        ui.label(egui::RichText::new(t(en)).size(TITLE_SIZE).family(crate::theme::bold_family()).color(pal.ink));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), right);
    });
}

/// A setting of a small node in its own group (see [`band`]); the group ends with it.
pub fn setting(ui: &mut egui::Ui, en: &'static str, _band: &mut usize, add: impl FnOnce(&mut egui::Ui)) {
    band(ui, en);
    add(ui);
    close(ui);
}

/// An on / off switch (a rounded track and its knob), `on` toggled by a click.
pub fn switch(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let size = egui::vec2(30.0, 17.0);
    let (rect, mut resp) = ui.allocate_exact_size(size, egui::Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let k = ui.ctx().animate_bool(resp.id, *on);
    // Gear: `accent` when on, `line_control` when off
    let pal = crate::gear_theme::look().pal;
    let track = if *on { pal.accent } else { pal.line_control };
    let p = ui.painter();
    p.rect_filled(rect, rect.height() / 2.0, track);
    let r = rect.height() / 2.0 - 2.0;
    let x = egui::lerp((rect.left() + r + 2.0)..=(rect.right() - r - 2.0), k);
    p.circle_filled(egui::pos2(x, rect.center().y), r, egui::Color32::WHITE);
    resp
}

/// `text` cut in its middle by "…" to fit `width` with `font`, the end kept (a path keeps its
/// file's name: "X:/SHOWS/DEMO…/plate_v14.0000.exr"); unchanged when it fits.
pub fn middle_ellipsis(ui: &egui::Ui, text: &str, font: &egui::FontId, width: f32) -> String {
    let w = |s: &str| ui.fonts_mut(|f| f.layout_no_wrap(s.to_string(), font.clone(), egui::Color32::WHITE).size().x);
    if w(text) <= width {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    // the end kept whole: the file's name and the separator before it
    let tail_at = chars.iter().rposition(|c| *c == '/' || *c == '\\').unwrap_or(0);
    let tail: String = chars[tail_at..].iter().collect();
    // as much of the start as fits before it
    let mut head = tail_at;
    while head > 0 {
        let s = format!("{}…{tail}", chars[..head].iter().collect::<String>());
        if w(&s) <= width {
            return s;
        }
        head -= 1;
    }
    // even the name alone is too long: its end
    for from in 0..chars.len() {
        let s = format!("…{}", chars[from..].iter().collect::<String>());
        if w(&s) <= width {
            return s;
        }
    }
    "…".to_string()
}

/// A file whose name ends with a number (frame_0012.exr): it may be one frame of a sequence.
pub fn looks_numbered(path: &str) -> bool {
    std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy().chars().last().is_some_and(|c| c.is_ascii_digit())).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    /// Two groups then the end of the panel: a rule over each, the first above the second,
    /// with the first group's lines between them.
    #[test]
    fn groups_are_apart_by_rules() {
        let ctx = egui::Context::default();
        crate::theme::install_fonts(&ctx);
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            super::band(ui, "Mix");
            ui.label("one");
            ui.label("two");
            super::band(ui, "Layer");
            ui.label("three");
            super::end_bands(ui);
            ui.label("after");
        });
        out.textures_delta.clear();
        let ys: Vec<f32> = out
            .shapes
            .iter()
            .filter_map(|c| match &c.shape {
                egui::Shape::LineSegment { points, .. } if (points[0].y - points[1].y).abs() < 0.01 => Some(points[0].y),
                _ => None,
            })
            .collect();
        assert_eq!(ys.len(), 2, "{ys:?}");
        assert!(ys[1] - ys[0] > 32.0 + 2.0 * 14.0, "the first group holds its title and two lines: {ys:?}");
    }

    /// A section's title row is 32 px high and its click folds it, remembered.
    #[test]
    fn a_section_title_folds_it() {
        let ctx = egui::Context::default();
        crate::theme::install_fonts(&ctx);
        let mut shown = false;
        let _ = crate::test_frame(&ctx, egui::RawInput::default(), |ui| {
            let mut n = 0;
            super::section(ui, "test_fold", "File", super::FILE, &mut n, |ui| {
                shown = true;
                ui.label("inside");
            });
        });
        assert!(shown);
        ctx.data_mut(|d| d.insert_persisted(egui::Id::new(("panel_section", "test_fold")), false));
        shown = false;
        let _ = crate::test_frame(&ctx, egui::RawInput::default(), |ui| {
            let mut n = 0;
            let top = ui.cursor().top();
            super::section(ui, "test_fold", "File", super::FILE, &mut n, |_| shown = true);
            let h = ui.cursor().top() - top - ui.spacing().item_spacing.y;
            assert!((h - 33.0).abs() < 1.5, "rule + 32 px title: {h}");
        });
        assert!(!shown);
    }

    /// A long path is cut in its middle, its file's name kept whole; a short one is unchanged.
    #[test]
    fn a_path_keeps_its_file_name() {
        let ctx = egui::Context::default();
        crate::theme::install_fonts(&ctx);
        let _ = crate::test_frame(&ctx, egui::RawInput::default(), |ui| {
            let font = egui::FontId::proportional(13.0);
            let p = "X:/SHOWS/DEMO_FILM/03_OUTPUT/cam_01/02_RENDER/v14/cam_01_v14_masterLayer.####.exr";
            let s = super::middle_ellipsis(ui, p, &font, 300.0);
            assert!(s.starts_with("X:/SHOW") && s.ends_with("/cam_01_v14_masterLayer.####.exr") && s.contains('…'), "{s}");
            assert_eq!(super::middle_ellipsis(ui, "X:/a.exr", &font, 300.0), "X:/a.exr");
            let tiny = super::middle_ellipsis(ui, p, &font, 60.0);
            assert!(tiny.starts_with('…') && tiny.ends_with(".exr"), "{tiny}");
        });
    }

    #[test]
    fn numbered_names() {
        assert!(super::looks_numbered("X:/a/plate_0012.exr"));
        assert!(!super::looks_numbered("X:/a/plate.psb"));
        assert!(super::looks_numbered("X:/a/2025-06-22_1276_2.psb"), "a date or a version also ends with a digit");
    }
}

