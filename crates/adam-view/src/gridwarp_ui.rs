//! GridWarp in the viewer: source (pink) and destination (blue) grids drawn as
//! Bézier curves; dragging a point moves it, the tangents of a lone selected point are dragged
//! by their handles. Several points: Shift+click adds or removes one, a drag in empty space draws
//! a selection rectangle (Shift: added to the selection), dragging a selected point moves them all.
//! Panel: divisions, output, morph, background, filter, grids.

use crate::i18n::t;
use adam_engine::{GridPoint, GridWarpParams, GRIDWARP_BACKGROUNDS, GRIDWARP_OUTPUTS};
use eframe::egui::{self, epaint::CubicBezierShape, Color32, Pos2, Stroke};

const HIT: f32 = 9.0;

#[derive(Clone, Copy, PartialEq)]
enum Grab {
    /// The selected points, together.
    Points,
    /// A tangent of the lone selected point.
    Tan(bool, usize, usize),
}

#[derive(Default)]
pub struct GridWarpEdit {
    /// Selected points: (destination grid?, index).
    sel: Vec<(bool, usize)>,
    drag: Option<Grab>,
    /// Corner where the selection rectangle started (screen).
    marquee: Option<Pos2>,
    last: [f32; 2],
}

fn col(dst: bool) -> Color32 {
    if dst {
        Color32::from_rgb(170, 170, 255)
    } else {
        Color32::from_rgb(255, 170, 170)
    }
}

impl GridWarpEdit {
    #[allow(clippy::too_many_arguments)]
    pub fn ui(&mut self, ctx: &egui::Context, resp: &egui::Response, painter: &egui::Painter, gp: &mut GridWarpParams, size: (u32, u32), to_img: &dyn Fn(Pos2) -> [f32; 2], to_scr: &dyn Fn([f32; 2]) -> Pos2) {
        if gp.src.len() != (gp.n() * gp.n()) as usize || gp.dst.len() != gp.src.len() {
            gp.ensure(size.0, size.1);
        }
        let n = gp.n() as usize;
        // a grid made smaller: its points beyond the new count are no longer selected
        self.sel.retain(|&(d, k)| k < if d { gp.dst.len() } else { gp.src.len() });
        // visible grids: the one used for the chosen output, plus those requested
        let show_src = gp.show_src || gp.output == 0;
        let show_dst = gp.show_dst || gp.output != 0;
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let (down, shift) = ctx.input(|i| (i.pointer.primary_down(), i.modifiers.shift));
        // picking: tangent handles of a lone selected point first, then the points
        if let (true, Some(pos)) = (resp.hovered() && ctx.input(|i| i.pointer.primary_pressed()), pointer) {
            self.drag = None;
            if let [(d, k)] = self.sel[..] {
                let g = if d { &gp.dst } else { &gp.src };
                if let Some(p) = g.get(k) {
                    for (ti, tv) in p.tan.iter().enumerate() {
                        if to_scr([p.pos[0] + tv[0], p.pos[1] + tv[1]]).distance(pos) < HIT {
                            self.drag = Some(Grab::Tan(d, k, ti));
                        }
                    }
                }
            }
            if self.drag.is_none() {
                let mut best: Option<(f32, bool, usize)> = None;
                for (d, on) in [(true, show_dst), (false, show_src)] {
                    if !on {
                        continue;
                    }
                    let g = if d { &gp.dst } else { &gp.src };
                    for (k, p) in g.iter().enumerate() {
                        let dist = to_scr(p.pos).distance(pos);
                        if dist < HIT && best.is_none_or(|b| dist < b.0) {
                            best = Some((dist, d, k));
                        }
                    }
                }
                match best {
                    Some((_, d, k)) => {
                        let at = self.sel.iter().position(|&s| s == (d, k));
                        match (shift, at) {
                            // Shift+click: adds / removes the point from the selection
                            (true, Some(i)) => {
                                self.sel.remove(i);
                            }
                            (true, None) => self.sel.push((d, k)),
                            // a point of the selection: they all move with it
                            (false, Some(_)) => {}
                            (false, None) => self.sel = vec![(d, k)],
                        }
                        if self.sel.contains(&(d, k)) {
                            self.drag = Some(Grab::Points);
                        }
                    }
                    None => {
                        // in empty space: selection rectangle
                        if !shift {
                            self.sel.clear();
                        }
                        self.marquee = Some(pos);
                    }
                }
            }
            self.last = to_img(pos);
        }
        if let (true, Some(pos), Some(grab)) = (down, pointer, self.drag) {
            let ip = to_img(pos);
            let (dx, dy) = (ip[0] - self.last[0], ip[1] - self.last[1]);
            self.last = ip;
            match grab {
                Grab::Points => {
                    for &(d, k) in &self.sel {
                        let g = if d { &mut gp.dst } else { &mut gp.src };
                        if let Some(p) = g.get_mut(k) {
                            p.pos[0] += dx;
                            p.pos[1] += dy;
                        }
                    }
                }
                Grab::Tan(d, k, ti) => {
                    let g = if d { &mut gp.dst } else { &mut gp.src };
                    if let Some(p) = g.get_mut(k) {
                        p.tan[ti][0] += dx;
                        p.tan[ti][1] += dy;
                    }
                }
            }
        }
        // selection rectangle: on release, the points inside (visible grids)
        if let (Some(a), Some(pos)) = (self.marquee, pointer) {
            let r = egui::Rect::from_two_pos(a, pos);
            if down {
                painter.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(120, 200, 255, 25));
                painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::from_rgb(120, 200, 255)), egui::StrokeKind::Middle);
            } else if r.width() > 3.0 || r.height() > 3.0 {
                for (d, on) in [(true, show_dst), (false, show_src)] {
                    let g = if d { &gp.dst } else { &gp.src };
                    for (k, p) in g.iter().enumerate() {
                        if on && r.contains(to_scr(p.pos)) && !self.sel.contains(&(d, k)) {
                            self.sel.push((d, k));
                        }
                    }
                }
            }
        }
        if !down {
            self.drag = None;
            self.marquee = None;
        }
        // Esc: no selected point anymore
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.sel.clear();
        }
        // drawing
        for (d, on) in [(false, show_src), (true, show_dst)] {
            if !on {
                continue;
            }
            let g = if d { &gp.dst } else { &gp.src };
            draw_grid(painter, g, n, col(d), to_scr);
        }
        for &(d, k) in &self.sel {
            let g = if d { &gp.dst } else { &gp.src };
            let Some(p) = g.get(k) else { continue };
            let c = to_scr(p.pos);
            if self.sel.len() == 1 {
                for tv in p.tan {
                    let e = to_scr([p.pos[0] + tv[0], p.pos[1] + tv[1]]);
                    painter.line_segment([c, e], Stroke::new(1.0, Color32::from_gray(220)));
                    painter.circle_filled(e, 3.5, Color32::from_gray(230));
                }
            }
            painter.rect_stroke(egui::Rect::from_center_size(c, egui::vec2(10.0, 10.0)), 0.0, Stroke::new(1.5, Color32::YELLOW), egui::StrokeKind::Middle);
        }
    }
}

fn draw_grid(painter: &egui::Painter, g: &[GridPoint], n: usize, c: Color32, to_scr: &dyn Fn([f32; 2]) -> Pos2) {
    let at = |r: usize, k: usize| &g[r * n + k];
    let add = |p: [f32; 2], t: [f32; 2]| [p[0] + t[0], p[1] + t[1]];
    let stroke = Stroke::new(1.0, c);
    for r in 0..n {
        for k in 0..n {
            let p = at(r, k);
            if k + 1 < n {
                let q = at(r, k + 1);
                let pts = [to_scr(p.pos), to_scr(add(p.pos, p.tan[2])), to_scr(add(q.pos, q.tan[3])), to_scr(q.pos)];
                painter.add(CubicBezierShape::from_points_stroke(pts, false, Color32::TRANSPARENT, stroke));
            }
            if r + 1 < n {
                let q = at(r + 1, k);
                let pts = [to_scr(p.pos), to_scr(add(p.pos, p.tan[0])), to_scr(add(q.pos, q.tan[1])), to_scr(q.pos)];
                painter.add(CubicBezierShape::from_points_stroke(pts, false, Color32::TRANSPARENT, stroke));
            }
            painter.rect_filled(egui::Rect::from_center_size(to_scr(p.pos), egui::vec2(6.0, 6.0)), 0.0, c);
        }
    }
}

/// Node panel (input image size for the grids).
pub fn panel(ui: &mut egui::Ui, gp: &mut GridWarpParams, size: (u32, u32)) {
    crate::sections::band(ui, "Grids");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "output");
        crate::combo::show(ui, egui::ComboBox::from_id_salt("gw_output").selected_text(t(GRIDWARP_OUTPUTS[(gp.output as usize).min(4)])), |ui| {
            for (k, name) in GRIDWARP_OUTPUTS.iter().enumerate() {
                crate::combo::value(ui, &mut gp.output, k as u32, t(name));
            }
        });
    });
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "grids");
        crate::guide_ui::checkbox(ui, &mut gp.show_src, "source");
        crate::guide_ui::checkbox(ui, &mut gp.show_dst, "destination");
    });
    let mut div = gp.divisions as f32;
    if crate::knob_int(ui, &mut div, 3.0..=20.0, t("divisions"), 5.0).changed() && div as u32 != gp.divisions {
        // new density: regular grids
        gp.divisions = (div as u32).clamp(3, 20);
        gp.src.clear();
        gp.dst.clear();
        gp.ensure(size.0, size.1);
    }
    ui.horizontal(|ui| {
        if crate::guide_ui::button(ui, "source → destination").on_hover_text(t("Copy the source grid into the destination grid")).clicked() {
            gp.ensure(size.0, size.1);
            gp.dst = gp.src.clone();
        }
        if crate::guide_ui::button(ui, "destination → source").on_hover_text(t("Copy the destination grid into the source grid")).clicked() {
            gp.ensure(size.0, size.1);
            gp.src = gp.dst.clone();
        }
        if crate::guide_ui::button(ui, "Reset the grids").clicked() {
            gp.src.clear();
            gp.dst.clear();
            gp.ensure(size.0, size.1);
        }
    });
    crate::sections::band(ui, "Render");
    if gp.output == 4 {
        crate::knob(ui, &mut gp.warp, 0.0..=1.0, "warp", 1.0);
        crate::knob(ui, &mut gp.morph_mix, 0.0..=1.0, t("morph mix"), 0.0);
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "background");
        crate::combo::show(ui, egui::ComboBox::from_id_salt("gw_bg").selected_text(t(GRIDWARP_BACKGROUNDS[(gp.background as usize).min(3)])), |ui| {
            for (k, name) in GRIDWARP_BACKGROUNDS.iter().enumerate() {
                crate::combo::value(ui, &mut gp.background, k as u32, t(name));
            }
        });
    });
    crate::knob(ui, &mut gp.background_mix, 0.0..=1.0, t("background mix"), 0.0);
    let mut rr = gp.render_res as f32;
    if crate::knob_int(ui, &mut rr, 1.0..=40.0, t("submesh resolution"), 10.0).changed() {
        gp.render_res = rr as u32;
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "filter");
        crate::combo::show(ui, egui::ComboBox::from_id_salt("gw_filter").selected_text(gp.filter.as_str()), |ui| {
            for f in adam_engine::warp::FILTERS {
                crate::combo::value(ui, &mut gp.filter, f.to_string(), f);
            }
        });
    });
    crate::sections::band(ui, "Mix");
    crate::knob(ui, &mut gp.mix, 0.0..=1.0, "mix", 1.0);
    crate::guide_ui::checkbox(ui, &mut gp.mask_invert, "invert mask");
    if crate::guide_ui::button(ui, "Reset (factory defaults)").clicked() {
        *gp = GridWarpParams::default();
        gp.ensure(size.0, size.1);
    }
    ui.weak(t("In the viewer: drag a point; the tangents of a lone selected point have handles. Several points: Shift+click, or drag a rectangle in empty space (Shift: add); dragging one moves them all. Esc: deselect."));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Clicks in a viewer drawn 1:1 over a 400 × 300 image (5 × 5 destination grid, a point every
    /// 100 × 75): Shift+click adds a point, dragging one of the selection moves them all, a
    /// rectangle in empty space selects the points inside it, Shift+click takes one off, Esc
    /// empties the selection.
    #[test]
    fn several_points_are_selected_and_moved_together() {
        let ctx = egui::Context::default();
        let mut gp = GridWarpParams::default();
        let ed = std::cell::RefCell::new(GridWarpEdit::default());
        let mut run = |gp: &mut GridWarpParams, events: Vec<egui::Event>, mods: egui::Modifiers| {
            let mut ev = vec![egui::Event::ModifiersChanged(mods)];
            ev.extend(events);
            let mut raw = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, egui::vec2(400.0, 300.0))), events: ev, ..Default::default() };
            raw.time = Some(ctx.input(|i| i.time) + 0.1);
            let _ = crate::test_frame(&ctx, raw, |ui| {
                let rect = egui::Rect::from_min_size(Pos2::ZERO, egui::vec2(400.0, 300.0));
                let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
                ed.borrow_mut().ui(&ctx, &resp, ui.painter(), gp, (400, 300), &|p: Pos2| [p.x, p.y], &|q: [f32; 2]| Pos2::new(q[0], q[1]));
            });
        };
        let button = |p: Pos2, pressed: bool, m: egui::Modifiers| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: m };
        let (none, shift) = (egui::Modifiers::NONE, egui::Modifiers::SHIFT);
        let mut drag = |gp: &mut GridWarpParams, a: Pos2, b: Pos2, m: egui::Modifiers| {
            run(gp, vec![egui::Event::PointerMoved(a)], m);
            run(gp, vec![button(a, true, m)], m);
            run(gp, vec![egui::Event::PointerMoved(b)], m);
            run(gp, vec![button(b, false, m)], m);
            run(gp, vec![], none);
        };
        let sel = |ed: &std::cell::RefCell<GridWarpEdit>| ed.borrow().sel.clone();
        let p = Pos2::new;
        drag(&mut gp, p(100.0, 75.0), p(100.0, 75.0), none);
        assert_eq!(sel(&ed), [(true, 6)]);
        drag(&mut gp, p(200.0, 75.0), p(200.0, 75.0), shift);
        assert_eq!(sel(&ed), [(true, 6), (true, 7)]);
        // dragging one of them moves both
        drag(&mut gp, p(100.0, 75.0), p(110.0, 80.0), none);
        assert_eq!(gp.dst[6].pos, [110.0, 80.0]);
        assert_eq!(gp.dst[7].pos, [210.0, 80.0]);
        assert_eq!(gp.dst[12].pos, [200.0, 150.0], "not selected, not moved");
        assert_eq!(sel(&ed), [(true, 6), (true, 7)]);
        // a rectangle in empty space: the points inside, the earlier selection dropped
        drag(&mut gp, p(150.0, 110.0), p(310.0, 160.0), none);
        assert_eq!(sel(&ed), [(true, 12), (true, 13)]);
        // Shift: the rectangle adds, Shift+click takes one off
        drag(&mut gp, p(250.0, 190.0), p(260.0, 240.0), shift);
        assert_eq!(sel(&ed), [(true, 12), (true, 13)], "an empty rectangle adds nothing");
        drag(&mut gp, p(50.0, 200.0), p(120.0, 240.0), shift);
        assert_eq!(sel(&ed), [(true, 12), (true, 13), (true, 16)]);
        drag(&mut gp, p(300.0, 150.0), p(300.0, 150.0), shift);
        assert_eq!(sel(&ed), [(true, 12), (true, 16)]);
        run(&mut gp, vec![egui::Event::Key { key: egui::Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: none }], none);
        assert!(sel(&ed).is_empty());
    }
}
