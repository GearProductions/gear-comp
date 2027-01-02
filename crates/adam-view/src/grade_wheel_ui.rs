//! The Grade's (GradeClassic) "Wheels" tab: its black point, white point, lift, gamma, gain and offset
//! as six colour wheels (r, g, b; the sliders tab shows the same values). The point's direction
//! is the colour pushed away from the setting's neutral value, its distance the strength; the
//! rail beside moves the wheel's lightness (the same amount on R, G and B). The black and white points also have
//! their colour, to set in the picker or to pick in the image (the point that should be black,
//! or white). Drag moves the point from where it is (Shift: finer), a
//! press away from it puts it there first; double-click: neutral. In the panel the wheels are
//! small; "Large window" shows them side by side, larger, with their values to type.

use crate::color_picker::{dir_hue, hue_color, hue_dir, marker};
use crate::i18n::t;
use adam_engine::GradeClassicParams;
use eframe::egui;

const SQRT3: f32 = 1.732_050_8;

/// The wheels: name, edge strength (the rail's ends: ± the same), neutral value and whether its
/// colour can be picked (the black and white points).
const WHEELS: [(&str, f32, f32, bool); 6] = [
    ("Black point", 0.1, 0.0, true),
    ("White point", 0.5, 1.0, true),
    ("Lift", 0.25, 0.0, false),
    ("Gamma", 0.5, 1.0, false),
    ("Gain", 0.5, 1.0, false),
    ("Offset", 0.1, 0.0, false),
];

/// RGB amount → (u, v) chroma (u toward red, v toward green-blue) and lightness.
fn split(o: [f32; 3]) -> (f32, f32, f32) {
    let l = (o[0] + o[1] + o[2]) / 3.0;
    (o[0] - (o[1] + o[2]) * 0.5, (o[1] - o[2]) * SQRT3 * 0.5, l)
}

fn join(u: f32, v: f32, l: f32) -> [f32; 3] {
    [l + u * 2.0 / 3.0, l - u / 3.0 + v / SQRT3, l - u / 3.0 - v / SQRT3]
}

fn wheels_mut(p: &mut GradeClassicParams) -> [&mut [f32; 4]; 6] {
    [&mut p.blackpoint, &mut p.whitepoint, &mut p.lift, &mut p.gamma, &mut p.gain, &mut p.offset]
}

/// The disc: vivid hues at the edge, grey toward the centre.
fn paint_disc(p: &egui::Painter, c: egui::Pos2, r: f32) {
    let grey = egui::Color32::from_gray(150);
    let (n, rings) = (96, 12);
    let mut mesh = egui::Mesh::default();
    for ring in 0..=rings {
        let s = ring as f32 / rings as f32;
        for k in 0..=n {
            let a = k as f32 / n as f32;
            mesh.colored_vertex(c + hue_dir(a) * r * s, grey.lerp_to_gamma(hue_color(a), s.powf(1.3)));
            if ring > 0 && k > 0 {
                let i = (ring * (n + 1) + k) as u32;
                let j = ((ring - 1) * (n + 1) + k) as u32;
                mesh.add_triangle(i - 1, i, j - 1);
                mesh.add_triangle(i, j, j - 1);
            }
        }
    }
    p.add(egui::Shape::mesh(mesh));
    let faint = egui::Stroke::new(1.0, egui::Color32::from_black_alpha(40));
    p.line_segment([c - egui::vec2(r * 0.8, 0.0), c + egui::vec2(r * 0.8, 0.0)], faint);
    p.line_segment([c - egui::vec2(0.0, r * 0.8), c + egui::vec2(0.0, r * 0.8)], faint);
    p.circle_stroke(c, r, egui::Stroke::new(1.0, egui::Color32::from_black_alpha(200)));
}

/// One wheel: title and reset, the wheel and its rail, the hue / strength / lightness values.
/// `o`: the amount away from neutral. `max`: the wheel's largest diameter (it fits the width);
/// `scale`: strength at the edge; `pick`: the neutral value of a wheel whose colour can be set
/// in the picker or picked in the image (the colour is that value plus `o`).
fn wheel(ui: &mut egui::Ui, name: &'static str, o: &mut [f32; 3], max: f32, scale: f32, pick: Option<f32>) -> bool {
    let full = ui.available_width();
    // the wheel, the gap and the rail beside it, with room to tell the columns apart
    let size = (full - 40.0).clamp(60.0, max);
    let mut changed = false;
    let (mut u, mut v, mut l) = split(*o);
    ui.vertical_centered(|ui| {
        ui.horizontal(|ui| {
            ui.add_space(((ui.available_width() - size - 22.0) * 0.5).max(0.0));
            ui.label(egui::RichText::new(t(name)).size(11.0).strong());
            if let Some(n) = pick {
                let mut c = [n + o[0], n + o[1], n + o[2], 1.0];
                if crate::color_picker::button(ui, egui::Id::new(("grade_wheel_pick", name, max as u32)), &mut c, 2.0, false, t(name)) {
                    (u, v, l) = split([c[0] - n, c[1] - n, c[2] - n]);
                    changed = true;
                }
            }
            let neutral = o.iter().all(|x| x.abs() < 1e-6);
            if ui.add_enabled(!neutral, egui::Button::new(egui::RichText::new("↺").size(11.0)).frame(false)).on_hover_text(t("Back to neutral")).clicked() {
                (u, v, l) = (0.0, 0.0, 0.0);
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.add_space(((ui.available_width() - size - 22.0) * 0.5).max(0.0));
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::click_and_drag());
            let c = rect.center();
            let r = size * 0.5 - 2.0;
            let p = ui.painter_at(rect.expand(4.0));
            paint_disc(&p, c, r);
            let at = |u: f32, v: f32| {
                let d = egui::vec2(u, -v) / scale;
                c + if d.length() > 1.0 { d.normalized() } else { d } * r
            };
            let fine = if ui.input(|i| i.modifiers.shift) { 0.1 } else { 1.0 };
            if resp.drag_started() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    if (pos - at(u, v)).length() > 10.0 {
                        let d = (pos - c) / r * scale;
                        (u, v) = (d.x, -d.y);
                    }
                }
            }
            if resp.dragged() {
                let d = resp.drag_delta() / r * scale * fine;
                u += d.x;
                v -= d.y;
                changed = true;
            }
            if resp.double_clicked() {
                (u, v) = (0.0, 0.0);
                changed = true;
            }
            let shown = join(u / scale * 0.5, v / scale * 0.5, 0.0);
            marker(&p, at(u, v), 4.5, crate::color_picker::display([0.5 + shown[0], 0.5 + shown[1], 0.5 + shown[2]]));
            resp.on_hover_text(t("Drag: push toward a colour (Shift: finer). Double-click: neutral."));
            // lightness rail
            ui.add_space(6.0);
            let (rr, rresp) = ui.allocate_exact_size(egui::vec2(14.0, size), egui::Sense::click_and_drag());
            let rail = egui::Rect::from_center_size(rr.center(), egui::vec2(4.0, size - 14.0));
            let mut mesh = egui::Mesh::default();
            for k in 0..=1 {
                let g = if k == 0 { egui::Color32::from_gray(20) } else { egui::Color32::from_gray(200) };
                let y = if k == 0 { rail.bottom() } else { rail.top() };
                mesh.colored_vertex(egui::pos2(rail.left(), y), g);
                mesh.colored_vertex(egui::pos2(rail.right(), y), g);
            }
            mesh.add_triangle(0, 1, 2);
            mesh.add_triangle(1, 3, 2);
            ui.painter().add(egui::Shape::mesh(mesh));
            let k = (0.5 + l / (2.0 * scale)).clamp(0.0, 1.0);
            marker(ui.painter(), egui::pos2(rail.center().x, rail.bottom() - k * rail.height()), 6.0, egui::Color32::from_gray(225));
            if rresp.dragged() {
                l -= rresp.drag_delta().y / rail.height() * 2.0 * scale * fine;
                changed = true;
            }
            if rresp.double_clicked() {
                l = 0.0;
                changed = true;
            }
            rresp.on_hover_text(t("Lightness of the wheel. Double-click: 0."));
        });
        let mut hue = dir_hue(egui::vec2(u, -v)) * 360.0;
        let mut sat = (u * u + v * v).sqrt();
        let gap = ui.spacing().item_spacing.x;
        if full < 3.0 * 58.0 + 2.0 * gap {
            // narrow: the values on one line, typed in the large window
            ui.label(egui::RichText::new(format!("{hue:.0}°  {sat:.3}  {l:+.3}")).monospace().size(10.0).color(ui.visuals().weak_text_color()))
                .on_hover_text(t("Hue, strength, lightness. To type them: the large window."));
        } else {
            ui.horizontal(|ui| {
                let fw = 58.0;
                ui.add_space(((ui.available_width() - 3.0 * fw - 2.0 * gap) * 0.5).max(0.0));
                let mut edit = false;
                ui.vertical(|ui| {
                    ui.weak(egui::RichText::new(t("Hue")).size(9.0));
                    let r = crate::numfield::add_sized(ui, [fw, 16.0], egui::DragValue::new(&mut hue).speed(1.0).max_decimals(0).suffix("°"));
                    edit |= r.changed();
                });
                ui.vertical(|ui| {
                    ui.weak(egui::RichText::new(t("Strength")).size(9.0));
                    let r = crate::numfield::add_sized(ui, [fw, 16.0], egui::DragValue::new(&mut sat).speed(0.002).max_decimals(3).range(0.0..=f32::MAX));
                    edit |= crate::slider_reset(r, ui, &mut sat, 0.0).changed();
                });
                ui.vertical(|ui| {
                    ui.weak(egui::RichText::new(t("Lightness")).size(9.0));
                    let r = crate::numfield::add_sized(ui, [fw, 16.0], egui::DragValue::new(&mut l).speed(0.002).max_decimals(3));
                    changed |= crate::slider_reset(r, ui, &mut l, 0.0).changed();
                });
                if edit {
                    let d = hue_dir(hue.rem_euclid(360.0) / 360.0) * sat;
                    (u, v) = (d.x, -d.y);
                    changed = true;
                }
            });
        }
    });
    if changed {
        *o = join(u, v, l);
    }
    changed
}

/// The wheels side by side in `cols` columns, as many rows as needed. `max`: wheel diameter.
fn wheels(ui: &mut egui::Ui, np: &mut GradeClassicParams, cols: usize, max: f32) {
    // the panel's marking pass (anim_ui) puts markers in every setting: wheels drawn neutral
    // then, never written
    let probing = crate::anim_ui::probing();
    let mut shown = if probing { GradeClassicParams::default() } else { np.clone() };
    // the panel can be wider than what shows of it: the wheels fit in what shows
    // (and never wider than the wheels need: a new window's first pass offers no bound)
    let w = ui.available_width().min(ui.clip_rect().right() - ui.cursor().left() - 6.0).min(cols as f32 * (max + 60.0));
    ui.scope(|ui| {
        ui.set_max_width(w.max(120.0));
        let ws = wheels_mut(&mut shown);
        let mut ws = ws.into_iter().enumerate();
        for _ in 0..WHEELS.len().div_ceil(cols) {
            ui.columns(cols, |cs| {
                for col in cs.iter_mut() {
                    if let Some((k, o)) = ws.next() {
                        let (name, scale, n, pick) = WHEELS[k];
                        // the wheel works on r, g, b's distance from the neutral value (alpha
                        // stays as the sliders set it)
                        let mut off = [o[0] - n, o[1] - n, o[2] - n];
                        if wheel(col, name, &mut off, max, scale, pick.then_some(n)) {
                            for c in 0..3 {
                                o[c] = off[c] + n;
                            }
                        }
                    }
                }
            });
            ui.add_space(4.0);
        }
    });
    if !probing {
        *np = shown;
    }
}

/// The "Wheels" tab: the wheels in the panel, and a larger window of them on request.
pub fn tab(ui: &mut egui::Ui, np: &mut GradeClassicParams) {
    let id = egui::Id::new("grade_wheels");
    let open_id = id.with("large");
    // GEAR_COMP_TEST_WHEELS=gw: the large window open at once (test screenshots)
    let mut open = ui.data(|d| d.get_temp::<bool>(open_id)).unwrap_or_else(|| std::env::var("GEAR_COMP_TEST_WHEELS").is_ok_and(|v| v == "gw"));
    let button = ui.add(egui::Button::new(t("Large window…")).selected(open)).on_hover_text(t("The wheels side by side, larger, with their values to type"));
    // the window opens beside the panel, to its left, at the button's height
    let at = button.rect.left_top() - egui::vec2(880.0 + 16.0, 0.0);
    let at_id = id.with("at");
    if open && ui.data(|d| d.get_temp::<bool>(open_id)).is_none() {
        ui.data_mut(|d| d.insert_temp(at_id, at));
    }
    if button.clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_temp(at_id, at));
    }
    ui.add_space(4.0);
    wheels(ui, np, 2, 200.0);
    if open && !crate::anim_ui::probing() {
        let mut win = egui::Window::new(t("Grade")).id(egui::Id::new("grade_wheels_win")).open(&mut open).resizable(true).default_pos(at).default_size([880.0, 620.0]);
        let opening = ui.data_mut(|d| d.remove_temp::<egui::Pos2>(at_id));
        if let Some(p) = opening {
            win = win.current_pos(p);
        }
        let shown = win.show(ui.ctx(), |ui| wheels(ui, np, 3, 240.0));
        // just opened: above the panels (a viewer drawn later would cover it)
        if let (Some(_), Some(s)) = (opening, shown) {
            ui.ctx().move_to_top(s.response.layer_id);
        }
    }
    ui.data_mut(|d| d.insert_temp(open_id, open));
}
