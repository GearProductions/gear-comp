//! Gear Comp's dropdown menus: mouse over a closed menu, up / down arrow = previous / next
//! choice. Each menu goes through `show`, and its choices
//! through `value` / `label`: for an arrow, the menu list is re-read without being drawn (to
//! find the current choice), then re-read a second time to apply the neighbor.

use eframe::egui;
use std::cell::RefCell;

enum Probe {
    /// Choice survey: selected or not, in order.
    Scan(Vec<bool>),
    /// Apply: choice number `target` is taken; `at` counts the choices seen.
    Apply { target: usize, at: usize },
}

thread_local! {
    static PROBE: RefCell<Option<Probe>> = const { RefCell::new(None) };
}

/// During a survey: `Some(true)` if this choice must be taken (apply), `Some(false)`
/// otherwise; `None` normally (the choice is drawn).
fn probe(selected: bool) -> Option<bool> {
    PROBE.with(|p| match &mut *p.borrow_mut() {
        None => None,
        Some(Probe::Scan(v)) => {
            v.push(selected);
            Some(false)
        }
        Some(Probe::Apply { target, at }) => {
            let take = *at == *target;
            *at += 1;
            Some(take)
        }
    })
}

/// A menu choice (like `Ui::selectable_value`).
pub fn value<V: PartialEq>(ui: &mut egui::Ui, cur: &mut V, v: V, text: impl Into<egui::WidgetText>) -> egui::Response {
    match probe(*cur == v) {
        None => {
            let text: egui::WidgetText = text.into();
            let name = text.text().to_string();
            let r = ui.selectable_value(cur, v, text);
            crate::guide_ui::mark_response(ui, &name, &r);
            r
        }
        Some(take) => {
            if take {
                *cur = v;
            }
            ui.allocate_response(egui::Vec2::ZERO, egui::Sense::hover())
        }
    }
}

/// A menu choice (like `Ui::selectable_label(..).clicked()`): true if it is taken.
pub fn label(ui: &mut egui::Ui, selected: bool, text: impl Into<egui::WidgetText>) -> bool {
    match probe(selected) {
        None => {
            let text: egui::WidgetText = text.into();
            let name = text.text().to_string();
            let r = ui.selectable_label(selected, text);
            crate::guide_ui::mark_response(ui, &name, &r);
            r.clicked()
        }
        Some(take) => take,
    }
}

/// The chevron of a list (`chevron-bas`, 12 px, `ink_muted`), for `ComboBox::icon`.
pub fn chevron(ui: &egui::Ui, rect: egui::Rect, _v: &egui::style::WidgetVisuals, _open: bool) {
    let r = egui::Rect::from_center_size(rect.center(), egui::vec2(12.0, 12.0));
    crate::icons::paint(ui.painter(), r, "chevron-bas", crate::gear_theme::look().pal.ink_muted, egui::Color32::TRANSPARENT);
}

/// A dropdown menu (Gear: a fine chevron, a 1 px `line_control` outline), with the up / down
/// arrows when the mouse is over it (menu closed).
pub fn show<R>(ui: &mut egui::Ui, combo: egui::ComboBox, mut add: impl FnMut(&mut egui::Ui) -> R) -> egui::InnerResponse<Option<R>> {
    let mut r = combo.icon(chevron).show_ui(ui, &mut add);
    let l = crate::gear_theme::look();
    ui.painter().rect_stroke(r.response.rect, l.radius_control.min(8), egui::Stroke::new(1.0, l.pal.line_control), egui::StrokeKind::Inside);
    if r.inner.is_some() || !r.response.hovered() || crate::graph_ui::text_field_focused(ui.ctx()) {
        return r;
    }
    let dir = ui.input_mut(|i| {
        if i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowDown) {
            1
        } else if i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp) {
            -1
        } else {
            0
        }
    });
    if dir == 0 {
        return r;
    }
    let run = |probe: Probe, add: &mut dyn FnMut(&mut egui::Ui) -> R, ui: &mut egui::Ui| {
        PROBE.with(|p| *p.borrow_mut() = Some(probe));
        let mut child = ui.new_child(egui::UiBuilder::new().invisible());
        add(&mut child);
        PROBE.with(|p| p.borrow_mut().take())
    };
    let Some(Probe::Scan(items)) = run(Probe::Scan(Vec::new()), &mut add, ui) else { return r };
    if items.is_empty() {
        return r;
    }
    let n = items.len() as i32;
    let target = match items.iter().position(|&s| s) {
        Some(c) => (c as i32 + dir).clamp(0, n - 1),
        None if dir > 0 => 0,
        None => n - 1,
    } as usize;
    if items[target] {
        return r;
    }
    run(Probe::Apply { target, at: 0 }, &mut add, ui);
    r.response.mark_changed();
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Viewer layer menu: open, take "depth", open again: "rgba" still drawn and visible.
    #[test]
    fn rgba_reste_visible() {
        let ctx = egui::Context::default();
        let names = ["rgba", "depth", "P", "N", "forward"];
        let mut layer = "rgba".to_string();
        let mut rects: Vec<(String, egui::Rect, egui::Rect)> = Vec::new();
        let mut combo_rect = egui::Rect::NOTHING;
        let mut frame = |ev: Vec<egui::Event>, layer: &mut String, rects: &mut Vec<(String, egui::Rect, egui::Rect)>, combo_rect: &mut egui::Rect| {
            let mut raw = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 900.0))), events: ev, ..Default::default() };
            raw.time = Some(ctx.input(|i| i.time) + 0.1);
            rects.clear();
            let _ = crate::test_frame(&ctx, raw, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let r = show(ui, egui::ComboBox::from_id_salt("layer").selected_text(layer.as_str()), |ui| {
                        for n in names {
                            let resp = value(ui, layer, n.to_string(), format!("{n} [x]"));
                            rects.push((n.to_string(), resp.rect, ui.clip_rect()));
                        }
                    });
                    *combo_rect = r.response.rect;
                });
            });
        };
        let click = |p: egui::Pos2| {
            vec![
                egui::Event::PointerMoved(p),
                egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() },
                egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() },
            ]
        };
        frame(vec![], &mut layer, &mut rects, &mut combo_rect);
        let c = combo_rect.center();
        frame(click(c), &mut layer, &mut rects, &mut combo_rect);
        frame(vec![], &mut layer, &mut rects, &mut combo_rect);
        let depth = rects.iter().find(|r| r.0 == "depth").expect("menu open").1.center();
        frame(click(depth), &mut layer, &mut rects, &mut combo_rect);
        frame(vec![], &mut layer, &mut rects, &mut combo_rect);
        assert_eq!(layer, "depth");
        frame(click(c), &mut layer, &mut rects, &mut combo_rect);
        frame(vec![], &mut layer, &mut rects, &mut combo_rect);
        frame(vec![], &mut layer, &mut rects, &mut combo_rect);
        note!("{rects:?}");
        let rgba = rects.iter().find(|r| r.0 == "rgba").expect("rgba in the menu");
        assert!(rgba.2.contains_rect(rgba.1), "rgba outside the visible area: {rgba:?}");
    }
}
