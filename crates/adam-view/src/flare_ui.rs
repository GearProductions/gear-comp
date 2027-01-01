//! Flare node rig in the viewer, like GearFlare: A = the light source (sun),
//! B = the optical center. Ghosts line up on the A → B axis, extended beyond B.
//! Drag A or B; Shift+click places A under the cursor; Ctrl+click places B.

use adam_engine::FlareParams;
use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};

const HIT: f32 = 10.0;

#[derive(Clone, Copy, PartialEq)]
enum Drag {
    A,
    B,
}

#[derive(Default)]
pub struct FlareEdit {
    drag: Option<Drag>,
}

impl FlareEdit {
    pub fn ui(
        &mut self,
        ctx: &egui::Context,
        resp: &egui::Response,
        painter: &egui::Painter,
        fp: &mut FlareParams,
        to_img: &dyn Fn(Pos2) -> [f32; 2],
        to_scr: &dyn Fn([f32; 2]) -> Pos2,
    ) {
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let (shift, ctrl) = ctx.input(|i| (i.modifiers.shift, i.modifiers.command));
        if let (true, Some(pos)) = (resp.hovered() && ctx.input(|i| i.pointer.primary_pressed()), pointer) {
            let (sa, sb) = (to_scr(fp.hotspot), to_scr(fp.aim));
            self.drag = if shift {
                fp.hotspot = to_img(pos);
                Some(Drag::A)
            } else if ctrl {
                fp.aim = to_img(pos);
                Some(Drag::B)
            } else if sa.distance(pos) < HIT {
                Some(Drag::A)
            } else if sb.distance(pos) < HIT {
                Some(Drag::B)
            } else {
                None
            };
        }
        let down = ctx.input(|i| i.pointer.primary_down());
        if let (true, Some(pos), Some(d)) = (down, pointer, self.drag) {
            match d {
                Drag::A => fp.hotspot = to_img(pos),
                Drag::B => fp.aim = to_img(pos),
            }
        }
        if !down {
            self.drag = None;
        }

        // ghost axis: from A to B, extended beyond B (×2.3 like the prescription)
        let (sa, sb) = (to_scr(fp.hotspot), to_scr(fp.aim));
        let far = sa + (sb - sa) * 2.3;
        painter.extend(egui::Shape::dashed_line(&[sa, far], Stroke::new(1.0, Color32::from_gray(200)), 8.0, 6.0));
        // A: sun
        let gold = Color32::from_rgb(255, 200, 60);
        painter.circle_stroke(sa, 9.0, Stroke::new(3.0, Color32::from_black_alpha(150)));
        painter.circle_filled(sa, 7.0, gold);
        for k in 0..8 {
            let d = Vec2::angled(k as f32 * std::f32::consts::FRAC_PI_4);
            painter.line_segment([sa + d * 11.0, sa + d * 16.0], Stroke::new(2.0, gold));
        }
        painter.text(sa + Vec2::new(18.0, -14.0), egui::Align2::LEFT_BOTTOM, "A", egui::FontId::proportional(13.0), Color32::WHITE);
        // B: optical center
        painter.circle_stroke(sb, 8.0, Stroke::new(3.0, Color32::from_black_alpha(150)));
        painter.circle_stroke(sb, 8.0, Stroke::new(1.5, Color32::WHITE));
        painter.line_segment([sb - Vec2::X * 12.0, sb + Vec2::X * 12.0], Stroke::new(1.2, Color32::WHITE));
        painter.line_segment([sb - Vec2::Y * 12.0, sb + Vec2::Y * 12.0], Stroke::new(1.2, Color32::WHITE));
        painter.text(sb + Vec2::new(14.0, -12.0), egui::Align2::LEFT_BOTTOM, "B", egui::FontId::proportional(13.0), Color32::WHITE);
        if resp.hovered() {
            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
        }
    }
}
