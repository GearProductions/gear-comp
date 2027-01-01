//! Ramp node editing in the viewer (graduated filter):
//! start (0) and end (1) handles, midpoint (where the gradient is 50 %), start,
//! middle and end lines visible across the whole image. Dragging a handle moves it, dragging the line
//! moves the whole gradient, dragging elsewhere draws a new gradient; Shift = angle in 45° steps.

use adam_engine::{FreeMode, RampParams, RampPoint, RampShape};
use crate::shortcuts::{self as keys, Act};
use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};

const HIT: f32 = 9.0;

#[derive(Clone, Copy)]
enum Drag {
    P0,
    P1,
    Mid,
    Move,
    /// New gradient from this point (taken into account after a few pixels of drag).
    New([f32; 2], Pos2),
}

#[derive(Default)]
pub struct RampEdit {
    drag: Option<Drag>,
    last: [f32; 2],
    /// Path: selected point, dragged point.
    pub sel: Option<usize>,
    path_drag: Option<usize>,
    /// Multiple selection of path points, rectangle in progress.
    pub multi: Vec<usize>,
    marquee: Option<Pos2>,
    /// Linear / radial gradient: last handle touched (0 start, 1 end), shown in the panel.
    pub handle: Option<u8>,
    /// Free shape: size circle being dragged (point, distance from start, starting sizes).
    ring_drag: Option<(usize, f32, Vec<(usize, f32)>)>,
}

fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// Shift: snaps the anchor → q vector to a multiple of 45° (length kept).
fn snap45(anchor: [f32; 2], q: [f32; 2]) -> [f32; 2] {
    let v = sub(q, anchor);
    let l = (v[0] * v[0] + v[1] * v[1]).sqrt();
    let a = v[1].atan2(v[0]);
    let s = std::f32::consts::FRAC_PI_4;
    let a = (a / s).round() * s;
    [anchor[0] + l * a.cos(), anchor[1] + l * a.sin()]
}

fn dist_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_sq().max(1e-6)).clamp(0.0, 1.0);
    (a + ab * t).distance(p)
}

impl RampEdit {
    pub fn ui(
        &mut self,
        ctx: &egui::Context,
        resp: &egui::Response,
        painter: &egui::Painter,
        rp: &mut RampParams,
        to_img: &dyn Fn(Pos2) -> [f32; 2],
        to_scr: &dyn Fn([f32; 2]) -> Pos2,
    ) {
        if rp.shape == RampShape::Path {
            self.path_ui(ctx, resp, painter, rp, to_img, to_scr);
            return;
        }
        let shift = ctx.input(|i| i.modifiers.shift);
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let mid_img = |rp: &RampParams| {
            let m = rp.midpoint.clamp(0.01, 0.99);
            [rp.p0[0] + (rp.p1[0] - rp.p0[0]) * m, rp.p0[1] + (rp.p1[1] - rp.p0[1]) * m]
        };

        // --- mouse ---
        if let (true, Some(pos)) = (resp.hovered() && ctx.input(|i| i.pointer.primary_pressed()), pointer) {
            let ip = to_img(pos);
            self.last = ip;
            let (s0, s1, sm) = (to_scr(rp.p0), to_scr(rp.p1), to_scr(mid_img(rp)));
            self.drag = Some(if s1.distance(pos) < HIT {
                self.handle = Some(1);
                Drag::P1
            } else if s0.distance(pos) < HIT {
                self.handle = Some(0);
                Drag::P0
            } else if sm.distance(pos) < HIT {
                Drag::Mid
            } else if dist_to_segment(pos, s0, s1) < HIT * 0.7 {
                Drag::Move
            } else {
                Drag::New(ip, pos)
            });
        }
        let down = ctx.input(|i| i.pointer.primary_down());
        if let (true, Some(pos), Some(d)) = (down, pointer, self.drag) {
            let ip = to_img(pos);
            match d {
                Drag::P0 => rp.p0 = if shift { snap45(rp.p1, ip) } else { ip },
                Drag::P1 => rp.p1 = if shift { snap45(rp.p0, ip) } else { ip },
                Drag::Mid => {
                    // the midpoint slides on the start → end axis
                    let d = sub(rp.p1, rp.p0);
                    let t = ((ip[0] - rp.p0[0]) * d[0] + (ip[1] - rp.p0[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-6);
                    rp.midpoint = t.clamp(0.02, 0.98);
                }
                Drag::Move => {
                    let dl = sub(ip, self.last);
                    rp.p0 = [rp.p0[0] + dl[0], rp.p0[1] + dl[1]];
                    rp.p1 = [rp.p1[0] + dl[0], rp.p1[1] + dl[1]];
                }
                Drag::New(start, at) => {
                    if at.distance(pos) > 4.0 {
                        rp.p0 = start;
                        rp.p1 = if shift { snap45(start, ip) } else { ip };
                    }
                }
            }
            self.last = ip;
        }
        if !down {
            self.drag = None;
        }

        // --- drawing ---
        let (s0, s1) = (to_scr(rp.p0), to_scr(rp.p1));
        let sm = to_scr(mid_img(rp));
        let dark = Stroke::new(3.0, Color32::from_black_alpha(150));
        let lite = Stroke::new(1.2, Color32::from_gray(235));
        let to_c32 = |c: [f32; 4]| Color32::from(egui::Rgba::from_rgba_unmultiplied(c[0], c[1], c[2], 1.0));
        match rp.shape {
            RampShape::Linear => {
                // start, middle and end lines across the whole image (perpendicular to the axis)
                let ax = s1 - s0;
                let n = if ax.length() > 1e-3 { Vec2::new(-ax.y, ax.x).normalized() } else { Vec2::X };
                let far = 20000.0;
                for (q, dashed) in [(s0, false), (s1, false), (sm, true)] {
                    let a = q - n * far;
                    let b = q + n * far;
                    if dashed {
                        painter.extend(egui::Shape::dashed_line(&[a, b], Stroke::new(1.0, Color32::from_gray(220)), 8.0, 6.0));
                    } else {
                        painter.line_segment([a, b], dark);
                        painter.line_segment([a, b], lite);
                    }
                }
            }
            RampShape::Path => {}
            RampShape::Radial => {
                let r = s0.distance(s1);
                painter.circle_stroke(s0, r, dark);
                painter.circle_stroke(s0, r, lite);
                let rm = s0.distance(sm);
                let pts: Vec<Pos2> = (0..=96).map(|k| s0 + Vec2::angled(k as f32 / 96.0 * std::f32::consts::TAU) * rm).collect();
                painter.extend(egui::Shape::dashed_line(&pts, Stroke::new(1.0, Color32::from_gray(220)), 8.0, 6.0));
            }
        }
        // axis and handles (filled with their color)
        painter.line_segment([s0, s1], dark);
        painter.line_segment([s0, s1], Stroke::new(1.2, Color32::from_rgb(255, 200, 60)));
        for (q, c, label) in [(s0, rp.color0, "0"), (s1, rp.color1, "1")] {
            painter.circle_filled(q, 7.0, to_c32(c));
            painter.circle_stroke(q, 7.0, Stroke::new(2.0, Color32::from_rgb(255, 200, 60)));
            painter.text(q + Vec2::new(11.0, -11.0), egui::Align2::LEFT_BOTTOM, label, egui::FontId::proportional(13.0), Color32::WHITE);
        }
        let dia = [sm + Vec2::new(0.0, -6.0), sm + Vec2::new(6.0, 0.0), sm + Vec2::new(0.0, 6.0), sm + Vec2::new(-6.0, 0.0)];
        painter.add(egui::Shape::convex_polygon(dia.to_vec(), Color32::from_rgb(255, 200, 60), Stroke::new(1.0, Color32::BLACK)));
        painter.text(
            sm + Vec2::new(9.0, 9.0),
            egui::Align2::LEFT_TOP,
            format!("{:.0} %", rp.midpoint * 100.0),
            egui::FontId::proportional(11.0),
            Color32::from_gray(230),
        );
        if resp.hovered() && self.drag.is_none() {
            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
        }
    }
}

/// Ramp path: at least two points (taken from the gradient's start / end).
pub fn ensure_path(rp: &mut RampParams) {
    if rp.points.len() >= 2 {
        return;
    }
    let (p0, p1) = if rp.p0 == rp.p1 { ([0.0, 0.0], [1000.0, 0.0]) } else { (rp.p0, rp.p1) };
    rp.points = vec![RampPoint { p: p0, color: rp.color0, ..Default::default() }, RampPoint { p: p1, color: rp.color1, ..Default::default() }];
}

impl RampEdit {
    /// Selected points (multiple selection, or the current point).
    fn selected_points(&self) -> Vec<usize> {
        let mut v = self.multi.clone();
        if let Some(k) = self.sel {
            if !v.contains(&k) {
                v.push(k);
            }
        }
        v
    }

    /// Path: dragging a point moves it; Ctrl+click adds a point on the line (or at the nearest
    /// end); Z: corner ↔ curve; Delete: removes the point (at least two remain).
    fn path_ui(
        &mut self,
        ctx: &egui::Context,
        resp: &egui::Response,
        painter: &egui::Painter,
        rp: &mut RampParams,
        to_img: &dyn Fn(Pos2) -> [f32; 2],
        to_scr: &dyn Fn([f32; 2]) -> Pos2,
    ) {
        ensure_path(rp);
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let ctrl = ctx.input(|i| i.modifiers.command);
        let lines = rp.free_mode == FreeMode::Lines;
        // on-screen radius of a point's size circle
        let ring_r = |q: &RampPoint| to_scr(q.p).distance(to_scr([q.p[0] + q.spread.max(1.0), q.p[1]]));
        // size circle: only those of the selected points (the only ones shown)
        let on_ring = |pos: Pos2, rp: &RampParams, sel: &[usize]| -> Option<usize> {
            rp.points
                .iter()
                .enumerate()
                .filter(|(k, q)| sel.contains(k) && (to_scr(q.p).distance(pos) - ring_r(q)).abs() < HIT * 0.8)
                .map(|(k, _)| k)
                .last()
        };
        if let (true, Some(pos)) = (resp.hovered() && ctx.input(|i| i.pointer.primary_pressed()), pointer) {
            let hit = rp.points.iter().position(|q| to_scr(q.p).distance(pos) < HIT);
            let shift = ctx.input(|i| i.modifiers.shift);
            let ring = if hit.is_none() && !ctrl { on_ring(pos, rp, &self.selected_points()) } else { None };
            if let Some(k) = ring {
                // circle dragged: point size (and of the other selected points, proportionally)
                let ip = to_img(pos);
                let c = rp.points[k].p;
                let d0 = ((ip[0] - c[0]).powi(2) + (ip[1] - c[1]).powi(2)).sqrt().max(1.0);
                let group: Vec<usize> = if self.multi.contains(&k) { self.multi.clone() } else { vec![k] };
                self.ring_drag = Some((k, d0, group.iter().map(|&m| (m, rp.points[m].spread)).collect()));
                if !self.multi.contains(&k) {
                    self.multi.clear();
                }
                self.sel = Some(k);
            }
            match hit {
                _ if ring.is_some() => {}
                Some(k) if shift => {
                    match self.multi.iter().position(|&m| m == k) {
                        Some(j) => {
                            self.multi.remove(j);
                        }
                        None => self.multi.push(k),
                    }
                    self.sel = Some(k);
                    self.path_drag = None;
                }
                Some(k) if self.multi.len() > 1 && self.multi.contains(&k) => {
                    self.sel = Some(k);
                    self.path_drag = Some(usize::MAX);
                    self.last = to_img(pos);
                }
                Some(k) => {
                    self.multi.clear();
                    self.sel = Some(k);
                    self.path_drag = Some(k);
                }
                None if ctrl && !lines => {
                    // single point: color and size of the nearest point
                    let ip = to_img(pos);
                    let near = rp
                        .points
                        .iter()
                        .min_by(|a, b| {
                            let da = ((a.p[0] - ip[0]).powi(2) + (a.p[1] - ip[1]).powi(2)).sqrt() / a.spread.max(1.0);
                            let db = ((b.p[0] - ip[0]).powi(2) + (b.p[1] - ip[1]).powi(2)).sqrt() / b.spread.max(1.0);
                            da.total_cmp(&db)
                        })
                        .cloned()
                        .unwrap_or_default();
                    rp.points.push(RampPoint { p: ip, color: near.color, spread: near.spread, ..Default::default() });
                    let at = rp.points.len() - 1;
                    self.multi.clear();
                    self.sel = Some(at);
                    self.path_drag = Some(at);
                }
                None if ctrl => {
                    // new point: on the nearest segment, color taken from the path
                    let ip = to_img(pos);
                    let poly = rp.path_polyline();
                    let mut color = rp.points[0].color;
                    let mut best = f32::MAX;
                    for w in poly.windows(2) {
                        let (a, b) = (Pos2::new(w[0][0], w[0][1]), Pos2::new(w[1][0], w[1][1]));
                        let ab = b - a;
                        let u = ((Pos2::new(ip[0], ip[1]) - a).dot(ab) / ab.length_sq().max(1e-6)).clamp(0.0, 1.0);
                        let d = (a + ab * u).distance(Pos2::new(ip[0], ip[1]));
                        if d < best {
                            best = d;
                            color = [0, 1, 2, 3].map(|c| w[0][2 + c] + (w[1][2 + c] - w[0][2 + c]) * u);
                        }
                    }
                    let mut at = rp.points.len();
                    let mut bd = f32::MAX;
                    for i in 0..rp.points.len() - 1 {
                        let (a, b) = (to_scr(rp.points[i].p), to_scr(rp.points[i + 1].p));
                        let d = dist_to_segment(pos, a, b);
                        if d < bd {
                            bd = d;
                            at = i + 1;
                        }
                    }
                    // beyond an end: the path is extended on that side
                    let (f, l) = (to_scr(rp.points[0].p), to_scr(rp.points[rp.points.len() - 1].p));
                    if pos.distance(f) < bd && pos.distance(f) < pos.distance(l) {
                        at = 0;
                    } else if pos.distance(l) < bd {
                        at = rp.points.len();
                    }
                    let spread = rp.points[at.min(rp.points.len() - 1)].spread;
                    rp.points.insert(at, RampPoint { p: ip, color, spread, ..Default::default() });
                    self.sel = Some(at);
                    self.path_drag = Some(at);
                }
                None => {
                    if !shift {
                        self.multi.clear();
                        self.sel = None;
                    }
                    self.marquee = Some(pos);
                }
            }
        }
        let down = ctx.input(|i| i.pointer.primary_down());
        if let (true, Some(pos), Some((k, d0, group))) = (down, pointer, &self.ring_drag) {
            let ip = to_img(pos);
            if let Some(c) = rp.points.get(*k).map(|q| q.p) {
                let d = ((ip[0] - c[0]).powi(2) + (ip[1] - c[1]).powi(2)).sqrt().max(1.0);
                for &(m, r0) in group {
                    if let Some(q) = rp.points.get_mut(m) {
                        q.spread = if m == *k { d } else { (r0 * d / d0).max(1.0) };
                    }
                }
            }
        }
        if let (true, Some(pos), Some(k)) = (down, pointer, self.path_drag) {
            let ip = to_img(pos);
            if k == usize::MAX {
                let d = sub(ip, self.last);
                for &m in &self.multi {
                    if let Some(q) = rp.points.get_mut(m) {
                        q.p = [q.p[0] + d[0], q.p[1] + d[1]];
                    }
                }
                self.last = ip;
            } else if let Some(q) = rp.points.get_mut(k) {
                q.p = ip;
            }
        }
        if let (Some(a), Some(pos)) = (self.marquee, pointer) {
            let r = egui::Rect::from_two_pos(a, pos);
            if down {
                painter.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(255, 200, 60, 25));
                painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::from_rgb(255, 200, 60)), egui::StrokeKind::Middle);
            } else {
                for (k, q) in rp.points.iter().enumerate() {
                    if r.contains(to_scr(q.p)) && !self.multi.contains(&k) {
                        self.multi.push(k);
                    }
                }
                self.sel = self.multi.first().copied();
                self.marquee = None;
            }
        }
        if !down {
            self.path_drag = None;
            self.marquee = None;
            self.ring_drag = None;
        }
        self.multi.retain(|&k| k < rp.points.len());
        // Ctrl+A (mouse over the image): all points
        if resp.hovered() && ctx.input(|i| keys::pressed(i, Act::SelectAll)) {
            self.multi = (0..rp.points.len()).collect();
            self.sel = self.sel.or(Some(0));
        }
        if resp.hovered() && self.multi.len() > 1 {
            if let Some(a) = ctx.input(crate::graph_ui::align_shortcut) {
                let mut pts: Vec<[f32; 2]> = self.multi.iter().map(|&k| rp.points[k].p).collect();
                let anchor = self.sel.and_then(|s| self.multi.iter().position(|&m| m == s));
                crate::graph_ui::align_points(&mut pts, a, anchor);
                for (&k, p) in self.multi.iter().zip(pts) {
                    rp.points[k].p = p;
                }
            }
        }
        if resp.hovered() {
            let (z, del) = ctx.input(|i| (keys::pressed(i, Act::RotoTangents), keys::pressed(i, Act::DeletePoints)));
            if let Some(k) = self.sel.filter(|&k| k < rp.points.len()) {
                if z && lines && self.multi.len() <= 1 {
                    rp.points[k].smooth = !rp.points[k].smooth;
                }
                if del && rp.points.len() > if lines { 2 } else { 1 } && self.multi.len() <= 1 {
                    rp.points.remove(k);
                    self.sel = None;
                }
            }
            if self.multi.len() > 1 {
                if z && lines {
                    for &m in &self.multi {
                        rp.points[m].smooth = !rp.points[m].smooth;
                    }
                }
                if del {
                    let mut ms = self.multi.clone();
                    ms.sort();
                    for &m in ms.iter().rev() {
                        if rp.points.len() > if lines { 2 } else { 1 } {
                            rp.points.remove(m);
                        }
                    }
                    self.multi.clear();
                    self.sel = None;
                }
            }
        }
        // drawing: size circles (dotted, to drag), the line, the points filled with their
        // color (round = curve or single point, square = corner)
        let hover_ring = if self.ring_drag.is_none() && self.path_drag.is_none() { pointer.filter(|_| resp.hovered()).and_then(|p| on_ring(p, rp, &self.selected_points())) } else { None };
        let dragged_ring = self.ring_drag.as_ref().map(|r| r.0);
        for (k, q) in rp.points.iter().enumerate() {
            let s = to_scr(q.p);
            let r = ring_r(q);
            let active = hover_ring == Some(k) || dragged_ring == Some(k);
            let on = self.sel == Some(k) || self.multi.contains(&k);
            // only the circle of the selected points is shown
            if !on && !active {
                continue;
            }
            let col = if active { Color32::WHITE } else if on { Color32::from_rgb(255, 200, 60) } else { Color32::from_white_alpha(140) };
            let pts: Vec<Pos2> = (0..=96).map(|i| s + Vec2::angled(i as f32 / 96.0 * std::f32::consts::TAU) * r).collect();
            painter.extend(egui::Shape::dashed_line(&pts, Stroke::new(if active { 2.5 } else { 2.0 }, Color32::from_black_alpha(120)), 7.0, 5.0));
            painter.extend(egui::Shape::dashed_line(&pts, Stroke::new(if active { 1.6 } else { 1.0 }, col), 7.0, 5.0));
            if active {
                let t = format!("{:.0} px", q.spread);
                let at = s + Vec2::new(r * std::f32::consts::FRAC_1_SQRT_2 + 6.0, -r * std::f32::consts::FRAC_1_SQRT_2 - 6.0);
                painter.text(at + Vec2::splat(1.0), egui::Align2::LEFT_BOTTOM, &t, egui::FontId::proportional(12.0), Color32::BLACK);
                painter.text(at, egui::Align2::LEFT_BOTTOM, &t, egui::FontId::proportional(12.0), Color32::WHITE);
            }
        }
        if lines {
            let poly: Vec<Pos2> = rp.path_polyline().iter().map(|v| to_scr([v[0], v[1]])).collect();
            painter.add(egui::Shape::line(poly.clone(), Stroke::new(3.0, Color32::from_black_alpha(150))));
            painter.add(egui::Shape::line(poly, Stroke::new(1.4, Color32::from_rgb(255, 200, 60))));
        }
        for (k, q) in rp.points.iter().enumerate() {
            let s = to_scr(q.p);
            let col = Color32::from(egui::Rgba::from_rgba_unmultiplied(q.color[0], q.color[1], q.color[2], 1.0));
            let ring = if self.sel == Some(k) || self.multi.contains(&k) { Stroke::new(2.5, Color32::WHITE) } else { Stroke::new(1.5, Color32::from_rgb(255, 200, 60)) };
            if q.smooth || !lines {
                painter.circle_filled(s, 7.0, col);
                painter.circle_stroke(s, 7.0, ring);
            } else {
                let r = egui::Rect::from_center_size(s, Vec2::splat(12.0));
                painter.rect_filled(r, 1.0, col);
                painter.rect_stroke(r, 1.0, ring, egui::StrokeKind::Middle);
            }
            // point number (the same as in the panel)
            let txt = format!("{}", k + 1);
            let at = s + Vec2::new(10.0, -10.0);
            painter.text(at + Vec2::splat(1.0), egui::Align2::LEFT_BOTTOM, &txt, egui::FontId::proportional(13.0), Color32::BLACK);
            painter.text(at, egui::Align2::LEFT_BOTTOM, &txt, egui::FontId::proportional(13.0), if self.sel == Some(k) { Color32::WHITE } else { Color32::from_rgb(255, 200, 60) });
        }
        if hover_ring.is_some() || dragged_ring.is_some() {
            ctx.set_cursor_icon(egui::CursorIcon::ResizeNeSw);
        } else if resp.hovered() && self.path_drag.is_none() {
            ctx.set_cursor_icon(if ctrl { egui::CursorIcon::Cell } else { egui::CursorIcon::Crosshair });
        }
    }
}
