//! Vignette node editing in the viewer, like the radial Ramp: centre handle, inner outline
//! (dashed, where the darkening starts: midpoint) and outer outline (where it is full:
//! midpoint + feather), each with its handle. The outlines follow the real shape (roundness,
//! image ratio), the same formula as `cg_vignette` (kernels.wgsl).

use adam_engine::GradeParams;
use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};

const HIT: f32 = 9.0;

#[derive(Clone, Copy)]
enum Drag {
    Center,
    Inner,
    Outer,
}

#[derive(Default)]
pub struct VignetteEdit {
    drag: Option<Drag>,
    /// Centre drag: offset between the pointer and the centre (image pixels).
    grab: [f32; 2],
}

/// Shape scale per axis and exponent (roundness), as in the kernel.
fn shape(gp: &GradeParams, w: f32, h: f32) -> (f32, f32, f32) {
    let round = gp.vig_roundness;
    let pn = (2.0 + 4.0 * round).max(1.0);
    let aspect = w / h.max(1.0);
    let (mut sx, mut sy) = (1.0, 1.0);
    if round > 0.0 {
        sx = (1.0 - round) + round * if aspect > 1.0 { 1.0 / aspect } else { 1.0 };
        sy = (1.0 - round) + round * if aspect > 1.0 { 1.0 } else { aspect };
    }
    (sx, sy, pn)
}

/// Distance of an image point (pixels, origin top left) in the vignette's measure.
fn dist_of(gp: &GradeParams, w: f32, h: f32, p: [f32; 2]) -> f32 {
    let (sx, sy, pn) = shape(gp, w, h);
    let cx = p[0] / w - gp.vig_center[0];
    let cy = (h - p[1]) / h - gp.vig_center[1];
    let dx = (cx * 2.0).abs() * sx;
    let dy = (cy * 2.0).abs() * sy;
    (dx.powf(pn) + dy.powf(pn)).powf(1.0 / pn)
}

/// Point of the outline at distance `d` in direction `a` (radians, 0 = right, counterclockwise
/// on the image), in image pixels (origin top left).
fn outline_point(gp: &GradeParams, w: f32, h: f32, d: f32, a: f32) -> [f32; 2] {
    let (sx, sy, pn) = shape(gp, w, h);
    let (c, s) = (a.cos(), a.sin());
    let n = (c.abs().powf(pn) + s.abs().powf(pn)).powf(1.0 / pn).max(1e-6);
    let (dx, dy) = (d * c / n, d * s / n);
    let x = (gp.vig_center[0] + dx / (2.0 * sx)) * w;
    let y_up = (gp.vig_center[1] + dy / (2.0 * sy)) * h;
    [x, h - y_up]
}

impl VignetteEdit {
    /// `size`: the image's size (pixels) the vignette is computed on.
    pub fn ui(
        &mut self,
        ctx: &egui::Context,
        resp: &egui::Response,
        painter: &egui::Painter,
        gp: &mut GradeParams,
        size: (u32, u32),
        to_img: &dyn Fn(Pos2) -> [f32; 2],
        to_scr: &dyn Fn([f32; 2]) -> Pos2,
    ) {
        let (w, h) = (size.0.max(1) as f32, size.1.max(1) as f32);
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let center = |gp: &GradeParams| [gp.vig_center[0] * w, (1.0 - gp.vig_center[1]) * h];
        let inner = |gp: &GradeParams| outline_point(gp, w, h, gp.vig_midpoint.max(0.0), 0.0);
        let outer = |gp: &GradeParams| outline_point(gp, w, h, gp.vig_midpoint.max(0.0) + gp.vig_feather.max(0.001), 0.0);

        // --- mouse ---
        if let (true, Some(pos)) = (resp.hovered() && ctx.input(|i| i.pointer.primary_pressed()), pointer) {
            let (sc, si, so) = (to_scr(center(gp)), to_scr(inner(gp)), to_scr(outer(gp)));
            self.drag = if so.distance(pos) < HIT {
                Some(Drag::Outer)
            } else if si.distance(pos) < HIT {
                Some(Drag::Inner)
            } else if sc.distance(pos) < HIT * 1.4 {
                let (ip, c) = (to_img(pos), center(gp));
                self.grab = [c[0] - ip[0], c[1] - ip[1]];
                Some(Drag::Center)
            } else {
                None
            };
        }
        let down = ctx.input(|i| i.pointer.primary_down());
        if let (true, Some(pos), Some(d)) = (down, pointer, self.drag) {
            let ip = to_img(pos);
            match d {
                Drag::Center => {
                    let c = [ip[0] + self.grab[0], ip[1] + self.grab[1]];
                    gp.vig_center = [c[0] / w, 1.0 - c[1] / h];
                }
                // the outer outline keeps its distance from the inner one when the inner moves
                Drag::Inner => gp.vig_midpoint = dist_of(gp, w, h, ip).clamp(0.0, 3.0),
                Drag::Outer => gp.vig_feather = (dist_of(gp, w, h, ip) - gp.vig_midpoint).clamp(0.001, 3.0),
            }
        }
        if !down {
            self.drag = None;
        }

        // --- drawing ---
        let dark = Stroke::new(3.0, Color32::from_black_alpha(150));
        let lite = Stroke::new(1.2, Color32::from_gray(235));
        let ring = |d: f32| -> Vec<Pos2> { (0..=128).map(|k| to_scr(outline_point(gp, w, h, d, k as f32 / 128.0 * std::f32::consts::TAU))).collect() };
        let d0 = gp.vig_midpoint.max(0.0);
        let d1 = d0 + gp.vig_feather.max(0.001);
        let outer_pts = ring(d1);
        painter.add(egui::Shape::line(outer_pts.clone(), dark));
        painter.add(egui::Shape::line(outer_pts, lite));
        painter.extend(egui::Shape::dashed_line(&ring(d0), Stroke::new(1.0, Color32::from_gray(220)), 8.0, 6.0));
        let gold = Color32::from_rgb(255, 200, 60);
        let (sc, si, so) = (to_scr(center(gp)), to_scr(inner(gp)), to_scr(outer(gp)));
        // centre: a cross in a circle
        painter.circle_stroke(sc, 7.0, Stroke::new(3.0, Color32::from_black_alpha(150)));
        painter.circle_stroke(sc, 7.0, Stroke::new(1.5, gold));
        painter.line_segment([sc - Vec2::X * 4.0, sc + Vec2::X * 4.0], Stroke::new(1.5, gold));
        painter.line_segment([sc - Vec2::Y * 4.0, sc + Vec2::Y * 4.0], Stroke::new(1.5, gold));
        // inner (midpoint): diamond, as the Ramp's midpoint; outer (feather): round handle
        let dia = [si + Vec2::new(0.0, -6.0), si + Vec2::new(6.0, 0.0), si + Vec2::new(0.0, 6.0), si + Vec2::new(-6.0, 0.0)];
        painter.add(egui::Shape::convex_polygon(dia.to_vec(), gold, Stroke::new(1.0, Color32::BLACK)));
        painter.circle_filled(so, 6.0, Color32::from_gray(30));
        painter.circle_stroke(so, 6.0, Stroke::new(2.0, gold));
        let font = egui::FontId::proportional(11.0);
        painter.text(si + Vec2::new(9.0, 9.0), egui::Align2::LEFT_TOP, format!("{:.2}", gp.vig_midpoint), font.clone(), Color32::from_gray(230));
        painter.text(so + Vec2::new(9.0, -9.0), egui::Align2::LEFT_BOTTOM, format!("+{:.2}", gp.vig_feather), font, Color32::from_gray(230));
        if resp.hovered() {
            let near = pointer.is_some_and(|p| [sc, si, so].iter().any(|q| q.distance(p) < HIT));
            if self.drag.is_some() || near {
                ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
            }
        }
    }
}
