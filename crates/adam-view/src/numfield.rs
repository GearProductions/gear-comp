//! Numeric fields keep the keyboard after Enter: the value is validated and the field stays
//! ready for the next one, as in a paint program's option bar, instead of
//! losing focus and needing another click.
//!
//! egui's `DragValue` surrenders focus on Enter. Fields added with `add` are noted every frame;
//! at the start of the next one, if Enter was pressed while one of them had the keyboard and
//! nothing has it now, it gets it back (a `DragValue` then opens for typing, its text selected).
//! The knob rows' fields do the same themselves (`knob_ex`).

use eframe::egui;

const NOTED: &str = "numfield_noted";
const LAST: &str = "numfield_last";

/// `ui.add(widget)` for a numeric field (a `DragValue`…), noted so that Enter keeps it focused.
pub fn add(ui: &mut egui::Ui, widget: impl egui::Widget) -> egui::Response {
    let r = ui.add(widget);
    note(ui.ctx(), r.id);
    r
}

/// Same with a size (`ui.add_sized`).
pub fn add_sized(ui: &mut egui::Ui, size: impl Into<egui::Vec2>, widget: impl egui::Widget) -> egui::Response {
    let r = ui.add_sized(size, widget);
    note(ui.ctx(), r.id);
    r
}

/// Same, enabled or not (`ui.add_enabled`).
pub fn add_enabled(ui: &mut egui::Ui, enabled: bool, widget: impl egui::Widget) -> egui::Response {
    let r = ui.add_enabled(enabled, widget);
    note(ui.ctx(), r.id);
    r
}

/// Gives the keyboard to the numeric field `id`, its text selected: the next value typed
/// replaces it (the end is clamped to the text).
pub fn focus_selected(ctx: &egui::Context, id: egui::Id) {
    ctx.memory_mut(|m| m.request_focus(id));
    let mut st = egui::text_edit::TextEditState::load(ctx, id).unwrap_or_default();
    st.cursor.set_char_range(Some(egui::text::CCursorRange::two(egui::text::CCursor::new(0), egui::text::CCursor::new(usize::MAX / 2))));
    st.store(ctx, id);
}

/// Notes `id` as a numeric field this frame.
pub fn note(ctx: &egui::Context, id: egui::Id) {
    ctx.data_mut(|d| d.get_temp_mut_or_default::<Vec<egui::Id>>(egui::Id::new(NOTED)).push(id));
}

/// At the start of a frame: gives the keyboard back to the numeric field Enter validated in the
/// previous one, then notes this frame's state.
pub fn frame_start(ctx: &egui::Context) {
    let noted: Vec<egui::Id> = ctx.data_mut(|d| std::mem::take(d.get_temp_mut_or_default::<Vec<egui::Id>>(egui::Id::new(NOTED))));
    let last: Option<(Option<egui::Id>, bool)> = ctx.data(|d| d.get_temp(egui::Id::new(LAST)));
    if let Some((Some(id), true)) = last {
        if noted.contains(&id) && ctx.memory(|m| m.focused().is_none()) {
            focus_selected(ctx, id);
        }
    }
    let now = (ctx.memory(|m| m.focused()), ctx.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.any()));
    ctx.data_mut(|d| d.insert_temp(egui::Id::new(LAST), now));
}

#[cfg(test)]
mod tests {
    use eframe::egui;

    fn key(k: egui::Key) -> egui::Event {
        egui::Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: egui::Modifiers::NONE }
    }

    /// One frame of a panel holding a DragValue: its id, and whether it has the keyboard.
    fn frame(ctx: &egui::Context, events: Vec<egui::Event>, v: &mut f32) -> (egui::Id, bool) {
        let mut out = (egui::Id::NULL, false);
        let input = egui::RawInput { events, screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0))), ..Default::default() };
        let _ = crate::test_frame(ctx, input, |ui| {
            super::frame_start(ui.ctx());
            let r = super::add(ui, egui::DragValue::new(v));
            out = (r.id, r.has_focus());
        });
        out
    }

    #[test]
    fn enter_keeps_a_numeric_field_focused() {
        let ctx = egui::Context::default();
        let mut v = 1.0f32;
        let (id, _) = frame(&ctx, vec![], &mut v);
        // the DragValue opened for typing: a value, Enter
        ctx.memory_mut(|m| m.request_focus(id));
        frame(&ctx, vec![], &mut v);
        frame(&ctx, vec![key(egui::Key::A), egui::Event::Text("7".into())], &mut v);
        let _ = frame(&ctx, vec![key(egui::Key::Enter)], &mut v);
        let mut focused = false;
        for _ in 0..3 {
            focused |= frame(&ctx, vec![], &mut v).1;
        }
        assert!(focused, "the DragValue lost the keyboard after Enter (value {v})");
        // the next value typed replaces the previous one
        frame(&ctx, vec![egui::Event::Text("5".into())], &mut v);
        frame(&ctx, vec![key(egui::Key::Enter)], &mut v);
        assert_eq!(v, 5.0, "typed after Enter: replaces the value");
    }
}
