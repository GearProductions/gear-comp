//! Gestures of the Properties panel's settings (the knob rows of `knob_ex`):
//! - ↑ / ↓ in a value field being typed in: the digit after the text cursor moves by one,
//!   Shift: ten times more, Alt: ten times less;
//! - the virtual slider (middle drag, or Alt + left drag, on the row): one step every 8 px.
//!   Shift: ten times faster, Alt: ten times finer (Alt + left drag is the fine one, Alt + Shift
//!   the normal one), Ctrl held: magnitude mode, moving the mouse up or down multiplies or divides
//!   the step by ten every 40 px, kept for the rest of the drag;
//! - a setting's label or key button dragged onto another setting of the panel: the value is
//!   copied; with Shift its animation (keys and expression); with Ctrl a link by expression.
//!
//! ↑ / ↓ are the value field's text-editing keys, like its cursor keys: kept out of the
//! rebindable shortcut table, handled in `handle_knob_field_keys`.

use crate::i18n::{t, t_dyn};
use adam_engine::knob_copy::CopyMode;
use eframe::egui;

/// Vertical motion that changes the virtual slider's step by a power of ten (magnitude mode).
pub const MAGNITUDE_PX: f32 = 40.0;
/// Horizontal motion of one virtual slider step.
pub const STEP_PX: f32 = 8.0;
/// The magnitude mode's powers of ten, either way.
const MAX_DECADES: i32 = 6;

/// How many units of the digit after the cursor ↑ / ↓ moves: Shift ten, Alt a tenth.
pub fn arrow_factor(m: egui::Modifiers) -> f32 {
    match (m.shift, m.alt) {
        (true, false) => 10.0,
        (false, true) => 0.1,
        _ => 1.0,
    }
}

/// ↑ / ↓ pressed in the value field being typed in: their sum, in units of the digit after the
/// cursor (Shift ×10, Alt ×0.1). The keys are taken from the input so the field does not move its
/// cursor (or select with Shift); with Ctrl they are left to the field.
pub fn handle_knob_field_keys(ui: &egui::Ui) -> Option<f32> {
    ui.ctx().input_mut(|i| {
        let mut sum: Option<f32> = None;
        i.events.retain(|e| match e {
            egui::Event::Key { key: key @ (egui::Key::ArrowUp | egui::Key::ArrowDown), pressed: true, modifiers, .. } if !modifiers.command && !modifiers.ctrl => {
                let dir = if *key == egui::Key::ArrowUp { 1.0 } else { -1.0 };
                *sum.get_or_insert(0.0) += dir * arrow_factor(*modifiers);
                false
            }
            _ => true,
        });
        sum
    })
}

/// A virtual slider being dragged: motion not yet turned into steps, where the cursor is held,
/// where it was last frame, and the magnitude mode's state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VSlide {
    pub acc: f32,
    pub start: egui::Pos2,
    pub last: egui::Pos2,
    /// Vertical motion not yet turned into a power of ten (up is positive).
    pub mag_acc: f32,
    /// The step is multiplied by 10^decade.
    pub decade: i32,
}

impl VSlide {
    pub fn new(p: egui::Pos2) -> VSlide {
        VSlide { acc: 0.0, start: p, last: p, mag_acc: 0.0, decade: 0 }
    }

    /// The step for this frame's modifiers: `base` (from the bar's range), Shift ×10, Alt ×0.1,
    /// times the magnitude mode's power of ten; a whole number of at least 1 for an integer setting.
    pub fn step(&self, base: f32, m: egui::Modifiers, int: bool) -> f32 {
        let mut s = base * 10f32.powi(self.decade);
        if m.shift {
            s *= 10.0;
        }
        if m.alt {
            s *= 0.1;
        }
        if int {
            s.round().max(1.0)
        } else {
            s
        }
    }

    /// One frame of mouse motion (`d`, y down): what to add to the value. With Ctrl held the
    /// vertical motion picks the power of ten (up: coarser).
    pub fn advance(&mut self, d: egui::Vec2, base: f32, m: egui::Modifiers, int: bool) -> f32 {
        if m.command || m.ctrl {
            self.mag_acc -= d.y;
            let n = (self.mag_acc / MAGNITUDE_PX).trunc();
            if n != 0.0 {
                self.decade = (self.decade + n as i32).clamp(-MAX_DECADES, MAX_DECADES);
                self.mag_acc -= n * MAGNITUDE_PX;
            }
        } else {
            self.mag_acc = 0.0;
        }
        self.acc += d.x;
        let n = (self.acc / STEP_PX).trunc();
        self.acc -= n * STEP_PX;
        if n == 0.0 {
            0.0
        } else {
            n * self.step(base, m, int)
        }
    }
}

/// A step written with the decimals it needs (0.01, 0.05, 20).
pub fn step_text(s: f32) -> String {
    let d = (-s.abs().max(1e-9).log10().floor()).max(0.0) as usize;
    format!("±{s:.d$}")
}

/// The virtual slider's step, shown just above the value field while it is dragged.
pub fn show_step(ui: &egui::Ui, field: egui::Rect, step: f32) {
    if crate::anim_ui::probing() {
        return;
    }
    let pal = crate::gear_theme::look().pal;
    let painter = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("knob_vslide_step")));
    let galley = painter.layout_no_wrap(step_text(step), egui::FontId::monospace(11.0), pal.ink);
    let r = egui::Rect::from_min_size(egui::pos2(field.right() - galley.size().x - 6.0, field.top() - galley.size().y - 6.0), galley.size() + egui::vec2(6.0, 4.0));
    painter.rect_filled(r, 3.0, pal.sunken);
    painter.rect_stroke(r, 3.0, egui::Stroke::new(1.0, pal.accent), egui::StrokeKind::Inside);
    painter.galley(r.min + egui::vec2(3.0, 2.0), galley, pal.ink);
}

/// A setting being dragged onto another (label or key button dragged with the left button), or
/// copied from its right-click menu: its node, its path, the settings its knob stands for (several
/// for one knob of r, g, b, a), its label.
#[derive(Clone, Debug, PartialEq)]
pub struct KnobDrag {
    pub node: usize,
    pub path: String,
    pub group: Vec<String>,
    pub label: String,
}

impl KnobDrag {
    fn of(path: &str, label: &str) -> Option<KnobDrag> {
        let node = crate::anim_ui::node()?;
        Some(KnobDrag { node, path: path.to_string(), group: crate::anim_ui::group_of(path), label: label.to_string() })
    }

    fn paste(&self, to: &str, mode: CopyMode) {
        crate::anim_ui::push(crate::anim_ui::Action::Paste { from_node: self.node, from: self.group.clone(), to: to.to_string(), mode });
    }
}

/// The setting copied from a right-click menu (« Copy this setting »).
const CLIPBOARD: &str = "knob_clipboard";

/// What a drop does, from the modifiers held when the button is released.
pub fn drop_mode(m: egui::Modifiers) -> CopyMode {
    if m.command || m.ctrl {
        CopyMode::Link
    } else if m.shift {
        CopyMode::Animation
    } else {
        CopyMode::Value
    }
}

fn mode_text(m: CopyMode) -> &'static str {
    match m {
        CopyMode::Value => t("Copy the value"),
        CopyMode::Animation => t("Copy the animation"),
        CopyMode::Link => t("Link by expression"),
    }
}

/// The label or the key button of setting `path` (its response senses dragging): a left drag
/// without Alt (Alt + drag is the virtual slider) carries the setting; while it is carried, a tag
/// by the pointer says what the drop will do.
pub fn drag_source(ui: &egui::Ui, r: &egui::Response, path: &str, label: &str) {
    let alt = ui.input(|i| i.modifiers.alt);
    if r.drag_started_by(egui::PointerButton::Primary) && !alt {
        if let Some(d) = KnobDrag::of(path, label) {
            egui::DragAndDrop::set_payload(ui.ctx(), d);
        }
    }
    let Some(p) = egui::DragAndDrop::payload::<KnobDrag>(ui.ctx()) else { return };
    if p.path != path || !r.dragged() || crate::anim_ui::probing() {
        return;
    }
    let (m, pos) = ui.input(|i| (i.modifiers, i.pointer.latest_pos()));
    let Some(pos) = pos else { return };
    let pal = crate::gear_theme::look().pal;
    let painter = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("knob_drag_tag")));
    let text = format!("{}  →  {}", t_dyn(label), mode_text(drop_mode(m)));
    let galley = painter.layout_no_wrap(text, egui::FontId::proportional(12.0), pal.ink);
    let r = egui::Rect::from_min_size(pos + egui::vec2(14.0, 10.0), galley.size() + egui::vec2(10.0, 6.0));
    painter.rect_filled(r, 4.0, pal.sunken);
    painter.rect_stroke(r, 4.0, egui::Stroke::new(1.0, pal.accent), egui::StrokeKind::Inside);
    painter.galley(r.min + egui::vec2(5.0, 3.0), galley, pal.ink);
    ui.ctx().set_cursor_icon(if drop_mode(m) == CopyMode::Link { egui::CursorIcon::Alias } else { egui::CursorIcon::Copy });
}

/// The row of setting `path`: a setting of the same panel carried over it is outlined, and
/// released on it, copied (the copy is made after the panel, by anim_ui).
pub fn drop_target(ui: &egui::Ui, row: egui::Rect, path: &str) {
    let Some(p) = egui::DragAndDrop::payload::<KnobDrag>(ui.ctx()) else { return };
    if p.path == path || crate::anim_ui::node() != Some(p.node) {
        return;
    }
    let (over, released, m) = ui.input(|i| (i.pointer.latest_pos().is_some_and(|q| row.contains(q)), i.pointer.primary_released(), i.modifiers));
    if !over {
        return;
    }
    ui.painter().rect_stroke(row.expand(2.0), 4.0, egui::Stroke::new(1.5, crate::gear_theme::look().pal.accent), egui::StrokeKind::Outside);
    if released {
        p.paste(path, drop_mode(m));
        egui::DragAndDrop::clear_payload(ui.ctx());
    }
}

/// The right-click menu's entries of setting `path`: copy it; paste the one copied (from this
/// node or another) as a value, an animation or an expression link — what the drops do.
pub fn menu(ui: &mut egui::Ui, path: &str, label: &str) {
    let Some(node) = crate::anim_ui::node() else { return };
    ui.separator();
    if ui.button(t("Copy this setting")).clicked() {
        if let Some(d) = KnobDrag::of(path, label) {
            ui.ctx().data_mut(|m| m.insert_temp(egui::Id::new(CLIPBOARD), d));
        }
        ui.close();
    }
    let clip = ui.ctx().data(|m| m.get_temp::<KnobDrag>(egui::Id::new(CLIPBOARD))).filter(|c| c.node != node || c.path != path);
    for (text, mode) in [("Paste the value", CopyMode::Value), ("Paste the animation", CopyMode::Animation), ("Paste as an expression link", CopyMode::Link)] {
        if ui.add_enabled(clip.is_some(), egui::Button::new(t(text))).clicked() {
            if let Some(c) = &clip {
                c.paste(path, mode);
            }
            ui.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::NodeKind;

    fn mods(shift: bool, alt: bool, ctrl: bool) -> egui::Modifiers {
        egui::Modifiers { shift, alt, ctrl, command: ctrl, ..Default::default() }
    }

    #[test]
    fn arrows_step_the_digit_with_coarse_and_fine() {
        assert_eq!(arrow_factor(mods(false, false, false)), 1.0);
        assert_eq!(arrow_factor(mods(true, false, false)), 10.0);
        assert_eq!(arrow_factor(mods(false, true, false)), 0.1);
        let ctx = egui::Context::default();
        let key = |k, m| egui::Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: m };
        let raw = egui::RawInput {
            events: vec![key(egui::Key::ArrowUp, mods(true, false, false)), key(egui::Key::ArrowDown, mods(false, false, false)), key(egui::Key::ArrowUp, mods(false, false, true)), key(egui::Key::A, mods(false, false, false))],
            ..Default::default()
        };
        let mut got = None;
        let mut left = 0;
        let _ = crate::test_frame(&ctx, raw, |ui| {
            got = handle_knob_field_keys(ui);
            left = ui.input(|i| i.events.iter().filter(|e| matches!(e, egui::Event::Key { .. })).count());
        });
        assert_eq!(got, Some(9.0), "Shift+↑ then ↓: 10 - 1");
        assert_eq!(left, 2, "Ctrl+↑ and the other key stay for the field");
    }

    #[test]
    fn virtual_slider_speeds() {
        let none = mods(false, false, false);
        let mut s = VSlide::new(egui::Pos2::ZERO);
        assert_eq!(s.advance(egui::vec2(16.0, 0.0), 0.01, none, false), 0.02);
        // Shift: coarse
        assert!((s.advance(egui::vec2(8.0, 0.0), 0.01, mods(true, false, false), false) - 0.1).abs() < 1e-6);
        // Alt (+ left drag): fine; Alt + Shift: normal
        assert!((s.advance(egui::vec2(8.0, 0.0), 0.01, mods(false, true, false), false) - 0.001).abs() < 1e-7);
        assert!((s.advance(egui::vec2(8.0, 0.0), 0.01, mods(true, true, false), false) - 0.01).abs() < 1e-7);
        // under a step: kept for the next frame
        assert_eq!(s.advance(egui::vec2(5.0, 0.0), 0.01, none, false), 0.0);
        assert_eq!(s.advance(egui::vec2(-1.0, 0.0), 0.01, none, false), 0.0);
        assert_eq!(s.advance(egui::vec2(4.0, 0.0), 0.01, none, false), 0.01);
        // an integer setting moves by whole numbers, 1 at least
        assert_eq!(s.step(1.0, mods(false, true, false), true), 1.0);
        assert_eq!(s.step(5.0, mods(true, false, false), true), 50.0);
    }

    #[test]
    fn magnitude_mode_by_powers_of_ten() {
        let ctrl = mods(false, false, true);
        let mut s = VSlide::new(egui::Pos2::ZERO);
        // up 40 px with Ctrl: ten times the step; the value does not move
        assert_eq!(s.advance(egui::vec2(0.0, -40.0), 0.01, ctrl, false), 0.0);
        assert_eq!(s.decade, 1);
        // kept once Ctrl is released
        assert!((s.advance(egui::vec2(8.0, 0.0), 0.01, mods(false, false, false), false) - 0.1).abs() < 1e-6);
        // vertical motion without Ctrl changes nothing
        s.advance(egui::vec2(0.0, -200.0), 0.01, mods(false, false, false), false);
        assert_eq!(s.decade, 1);
        // down 120 px: a hundredth of that
        s.advance(egui::vec2(0.0, 120.0), 0.01, ctrl, false);
        assert_eq!(s.decade, -2);
        assert!((s.step(0.01, mods(false, false, false), false) - 0.0001).abs() < 1e-8);
        // bounded
        s.advance(egui::vec2(0.0, -4000.0), 0.01, ctrl, false);
        assert_eq!(s.decade, MAX_DECADES);
        assert_eq!(step_text(0.01), "±0.01");
        assert_eq!(step_text(0.05), "±0.05");
        assert_eq!(step_text(20.0), "±20");
    }

    #[test]
    fn modes_of_a_drop() {
        assert_eq!(drop_mode(mods(false, false, false)), CopyMode::Value);
        assert_eq!(drop_mode(mods(true, false, false)), CopyMode::Animation);
        assert_eq!(drop_mode(mods(false, false, true)), CopyMode::Link);
        assert_eq!(drop_mode(mods(true, false, true)), CopyMode::Link);
    }

    /// Replays the gestures on a panel of two knobs: the label of « amount » dragged onto
    /// « angle » copies its value, with Shift its keys, with Ctrl links it by expression; ↑ with
    /// Shift in the field moves the digit ten times.
    #[test]
    fn drag_a_setting_onto_another() {
        const AMOUNT: &str = "/kind/Chromatic/amount";
        const ANGLE: &str = "/kind/Chromatic/angle";
        let ctx = egui::Context::default();
        // (a changed setting's label is bold)
        crate::theme::install_fonts(&ctx);
        let mut g = adam_engine::Graph::default();
        let id = g.add("C", NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        if let NodeKind::Chromatic(cp) = &mut g.get_mut(id).unwrap().kind {
            cp.amount = 0.5;
            cp.angle = 10.0;
        }
        let run = |g: &mut adam_engine::Graph, events: Vec<egui::Event>, m: egui::Modifiers| -> (egui::Rect, egui::Rect) {
            let f = g.frame as f32;
            g.apply_anim(f);
            let mut ev = vec![egui::Event::ModifiersChanged(m)];
            ev.extend(events);
            let mut raw = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0))), events: ev, ..Default::default() };
            raw.time = Some(ctx.input(|i| i.time) + 0.1);
            let mut rects = (egui::Rect::NOTHING, egui::Rect::NOTHING);
            let _ = crate::test_frame(&ctx, raw, |ui| {
                let _ = crate::anim_ui::begin(g, Some(id));
                let NodeKind::Chromatic(cp) = &mut g.get_mut(id).unwrap().kind else { panic!() };
                rects.0 = crate::knob(ui, &mut cp.amount, 0.0..=1.0, "amount", 0.1).rect;
                rects.1 = crate::knob(ui, &mut cp.angle, 0.0..=360.0, "angle", 0.0).rect;
                crate::anim_ui::end(g);
            });
            rects
        };
        let none = egui::Modifiers::NONE;
        let (a, b) = run(&mut g, vec![], none);
        run(&mut g, vec![], none);
        let drag = |g: &mut adam_engine::Graph, m: egui::Modifiers| {
            let from = egui::pos2(a.left() + 10.0, a.center().y);
            let to = egui::pos2(b.left() + 60.0, b.center().y);
            let btn = |p, pressed| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: m };
            run(g, vec![egui::Event::PointerMoved(from)], m);
            run(g, vec![btn(from, true)], m);
            for k in 1..=6 {
                run(g, vec![egui::Event::PointerMoved(from + (to - from) * (k as f32 / 6.0))], m);
            }
            run(g, vec![btn(to, false)], m);
            run(g, vec![], none);
        };
        let angle = |g: &adam_engine::Graph| match &g.get(id).unwrap().kind {
            NodeKind::Chromatic(cp) => cp.angle,
            _ => unreachable!(),
        };
        drag(&mut g, none);
        assert_eq!(angle(&g), 0.5, "value copied");
        // Shift: the keys
        {
            let c = g.get_mut(id).unwrap().anim.entry(AMOUNT.into()).or_default();
            c.set_key(1.0, 0.2);
            c.set_key(9.0, 0.8);
        }
        drag(&mut g, egui::Modifiers { shift: true, ..Default::default() });
        assert_eq!(g.get(id).unwrap().anim.get(ANGLE), g.get(id).unwrap().anim.get(AMOUNT), "animation copied");
        // Ctrl: an expression
        drag(&mut g, egui::Modifiers { ctrl: true, command: true, ..Default::default() });
        assert_eq!(g.get(id).unwrap().anim[ANGLE].expr, "C.amount");
        assert!(egui::DragAndDrop::payload::<KnobDrag>(&ctx).is_none());
        // ↑ with Shift in the field of « angle »: the unit digit ten times (the cursor at its end)
        g.get_mut(id).unwrap().anim.clear();
        if let NodeKind::Chromatic(cp) = &mut g.get_mut(id).unwrap().kind {
            cp.angle = 10.0;
        }
        let field = egui::pos2(b.right() - 40.0, b.center().y);
        let btn = |pressed| egui::Event::PointerButton { pos: field, button: egui::PointerButton::Primary, pressed, modifiers: none };
        run(&mut g, vec![egui::Event::PointerMoved(field)], none);
        run(&mut g, vec![btn(true)], none);
        run(&mut g, vec![btn(false)], none);
        // the cursor after « 10.0 »: the tenths digit
        let end = egui::Event::Key { key: egui::Key::End, physical_key: None, pressed: true, repeat: false, modifiers: none };
        run(&mut g, vec![end], none);
        let shift = egui::Modifiers { shift: true, ..Default::default() };
        let up = egui::Event::Key { key: egui::Key::ArrowUp, physical_key: None, pressed: true, repeat: false, modifiers: shift };
        run(&mut g, vec![up], shift);
        assert!((angle(&g) - 11.0).abs() < 1e-4, "Shift+↑ on the tenths: +1, got {}", angle(&g));
    }
}
