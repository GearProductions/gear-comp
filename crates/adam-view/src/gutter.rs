//! Scroll areas whose bar never covers the contents, and whose contents never move when it
//! appears (Gear: "a gutter kept on the right of every panel that scrolls", the equivalent of
//! `scrollbar-gutter: stable`).
//!
//! egui's bars (`gear_theme`: 8 px in a gutter of 12, as in Gear Photo) take their room only
//! while they show, so the contents grew narrower the moment a list overflowed. `show_gutter` keeps
//! that room on the right whether the bar shows or not: the contents always stop at the same
//! place, the bar comes into the empty gutter.

use eframe::egui;

/// Room the vertical bar takes on the right: its width and the gap before it.
pub fn width(ui: &egui::Ui) -> f32 {
    ui.spacing().scroll.allocated_width()
}

pub trait Gutter {
    /// `show`, the vertical bar's room kept on the right even when the bar is hidden.
    fn show_gutter<R>(self, ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> egui::scroll_area::ScrollAreaOutput<R>;
}

impl Gutter for egui::ScrollArea {
    fn show_gutter<R>(self, ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> egui::scroll_area::ScrollAreaOutput<R> {
        let outer = ui.available_rect_before_wrap().right();
        let want = width(ui);
        self.show(ui, |ui| {
            // what the bar leaves now (nothing when hidden, its room when shown, in between
            // while it slides in): the rest is kept empty
            let taken = (outer - ui.max_rect().right()).max(0.0);
            let keep = (want - taken).max(0.0);
            // nothing drawn in the gutter, even a row wider than the panel
            let clip = ui.clip_rect();
            ui.set_clip_rect(clip.with_max_x(clip.right().min(outer - want)));
            // always the same frame around the contents, its margin 0 once the bar shows: the
            // widgets inside keep their ids whether the bar shows or not. Without the frame when
            // the bar showed, a section that opened (taller: the bar shows) changed id, lost its
            // state and closed (shorter: no bar), opened again, and so on every frame.
            let mut r = None;
            egui::Frame::new().inner_margin(egui::Margin { left: 0, right: keep.round() as i8, top: 0, bottom: 0 }).show(ui, |ui| {
                ui.set_width(ui.available_width());
                r = Some(add(ui));
            });
            r.expect("the frame ran its contents")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Gutter;
    use eframe::egui;

    /// Right edge of what is drawn in a panel 300 px wide, with `lines` lines.
    fn right_edge(ctx: &egui::Context, lines: usize) -> f32 {
        let mut right = 0.0;
        let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(300.0, 200.0))), ..Default::default() };
        let mut out = ctx.run_ui(input, |ui| {
            ui.spacing_mut().scroll = egui::style::ScrollStyle { floating_allocated_width: 12.0, ..egui::style::ScrollStyle::floating() };
            egui::ScrollArea::vertical().auto_shrink([false, false]).show_gutter(ui, |ui| {
                for i in 0..lines {
                    ui.label(format!("line {i}"));
                }
                // what shows: the rows' room, and where drawing stops
                right = ui.max_rect().right().max(ui.clip_rect().right());
            });
        });
        // the fonts' texture is never uploaded here
        out.textures_delta.clear();
        right
    }

    /// The contents (laid out and drawn) stop at the same place whether the list scrolls or
    /// not, before the bar.
    #[test]
    fn contents_do_not_move_when_the_bar_shows() {
        let short = egui::Context::default();
        let a = right_edge(&short, 2);
        let long = egui::Context::default();
        // a few frames: the bar shows from the second one on, then slides in
        let mut b = 0.0;
        for _ in 0..30 {
            b = right_edge(&long, 200);
        }
        let room = 12.0;
        assert!((a - b).abs() < 1.0, "short list {a}, long list {b}");
        assert!(a <= 300.0 - room + 1.0, "the gutter is kept: {a}");
    }
    /// The contents keep their ids when the bar shows: a section opened (taller, the bar
    /// shows) keeps its state instead of closing again at once.
    #[test]
    fn ids_do_not_change_when_the_bar_shows() {
        let inner_id = |lines: usize| {
            let ctx = egui::Context::default();
            let mut id = egui::Id::NULL;
            for _ in 0..5 {
                let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(300.0, 200.0))), ..Default::default() };
                let mut out = ctx.run_ui(input, |ui| {
                    ui.spacing_mut().scroll = egui::style::ScrollStyle { floating_allocated_width: 12.0, ..egui::style::ScrollStyle::floating() };
                    egui::ScrollArea::vertical().auto_shrink([false, false]).show_gutter(ui, |ui| {
                        id = ui.id();
                        for i in 0..lines {
                            ui.label(format!("line {i}"));
                        }
                    });
                });
                out.textures_delta.clear();
            }
            id
        };
        assert_eq!(inner_id(2), inner_id(200));
    }
}
