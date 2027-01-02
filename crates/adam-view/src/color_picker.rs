//! Gear Comp's color picker, classic picker (Ctrl + click on the wheel):
//! hue ring around a saturation / value square, R G B A, H S V and T M I bars painted with
//! what each one does (temperature, magenta, intensity), before / after (click: back to before).
//! Linear values, above 1 allowed. Shared by all nodes that have a color.
//! Each color has its eyedropper (💧, next to the swatch and in the window):
//! Ctrl + click in the image picks the pixel (Ctrl held while dragging, the color follows), Ctrl + Shift
//! + drag picks the average of the area.

use crate::i18n::t;
use eframe::egui;

/// Channel colors (r, g, b, a bars).
pub const CHANNEL_COLORS: [egui::Color32; 4] = [
    egui::Color32::from_rgb(225, 80, 80),
    egui::Color32::from_rgb(90, 200, 90),
    egui::Color32::from_rgb(90, 140, 240),
    egui::Color32::from_rgb(200, 200, 200),
];

pub fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let f = |n: f32| {
        let k = (n + h.rem_euclid(1.0) * 6.0) % 6.0;
        v - v * s * (k.min(4.0 - k).min(1.0)).max(0.0)
    };
    [f(5.0), f(3.0), f(1.0)]
}

pub fn rgb_to_hsv(c: [f32; 3]) -> (f32, f32, f32) {
    let mx = c[0].max(c[1]).max(c[2]);
    let mn = c[0].min(c[1]).min(c[2]);
    let d = mx - mn;
    let h = if d <= 1e-9 {
        0.0
    } else if mx == c[0] {
        ((c[1] - c[2]) / d).rem_euclid(6.0) / 6.0
    } else if mx == c[1] {
        ((c[2] - c[0]) / d + 2.0) / 6.0
    } else {
        ((c[0] - c[1]) / d + 4.0) / 6.0
    };
    let s = if mx > 1e-9 { d / mx } else { 0.0 };
    (h, s, mx)
}

/// Temperature / magenta / intensity (TMI model): I mean, T blue − red, M (red + blue) / 2 − green.
fn rgb_to_tmi(c: [f32; 3]) -> [f32; 3] {
    [(c[2] - c[0]) * 0.5, (c[0] + c[2]) * 0.5 - c[1], (c[0] + c[1] + c[2]) / 3.0]
}

fn tmi_to_rgb(t: [f32; 3]) -> [f32; 3] {
    let (tt, m, i) = (t[0], t[1], t[2]);
    [i + m / 3.0 - tt, i - 2.0 * m / 3.0, i + m / 3.0 + tt]
}

/// Display color of a linear value (sRGB encoding, clamped).
pub fn display(c: [f32; 3]) -> egui::Color32 {
    egui::Color32::from(egui::Rgba::from_rgb(c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)))
}

/// Vivid display color of a hue (0..1), for the hue rings and wheels.
pub fn hue_color(h: f32) -> egui::Color32 {
    let c = hsv_to_rgb(h, 1.0, 1.0);
    egui::Color32::from(egui::Rgba::from_rgb(c[0], c[1], c[2]))
}

/// Direction of a hue on screen: red to the right, then counter-clockwise (y down).
pub fn hue_dir(h: f32) -> egui::Vec2 {
    let a = h * std::f32::consts::TAU;
    egui::vec2(a.cos(), -a.sin())
}

/// Hue of the direction `d` (screen, y down), 0..1.
pub fn dir_hue(d: egui::Vec2) -> f32 {
    ((-d.y).atan2(d.x) / std::f32::consts::TAU).rem_euclid(1.0)
}

/// The round marker on a wheel or a bar: filled with `fill`, white ring, dark outline.
pub fn marker(p: &egui::Painter, at: egui::Pos2, r: f32, fill: egui::Color32) {
    p.circle_filled(at, r + 1.5, egui::Color32::from_black_alpha(180));
    p.circle_filled(at, r, egui::Color32::WHITE);
    p.circle_filled(at, r - 2.0, fill);
}

/// Hue ring around a saturation / value square. `size`: the side of the whole. Returns true if
/// the color changed. The hue is kept while the color is grey or black (it has none).
fn ring_square(ui: &mut egui::Ui, id: egui::Id, rgb: &mut [f32; 3], size: f32) -> bool {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::click_and_drag());
    let c = rect.center();
    let ro = size * 0.5 - 2.0;
    let ri = ro - 14.0;
    let half = ri * std::f32::consts::FRAC_1_SQRT_2 - 6.0;
    let sq = egui::Rect::from_center_size(c, egui::vec2(half * 2.0, half * 2.0));
    let (h0, s, v) = rgb_to_hsv(*rgb);
    let h = if s > 1e-4 && v > 1e-6 { h0 } else { ui.data(|d| d.get_temp::<f32>(id.with("hue"))).unwrap_or(h0) };
    ui.data_mut(|d| d.insert_temp(id.with("hue"), h));
    // the square's top: 1, or the value when it is above (intensities above 1), fixed while dragging
    let vtop = if resp.dragged() { ui.data(|d| d.get_temp::<f32>(id.with("vtop"))).unwrap_or(v.max(1.0)) } else { v.max(1.0) };
    let p = ui.painter_at(rect.expand(2.0));
    // ring
    let n = 120;
    let mut mesh = egui::Mesh::default();
    for k in 0..=n {
        let a = k as f32 / n as f32;
        let d = hue_dir(a);
        let col = hue_color(a);
        mesh.colored_vertex(c + d * ro, col);
        mesh.colored_vertex(c + d * ri, col);
        if k > 0 {
            let i = (2 * k) as u32;
            mesh.add_triangle(i - 2, i - 1, i);
            mesh.add_triangle(i - 1, i + 1, i);
        }
    }
    p.add(egui::Shape::mesh(mesh));
    let dark = egui::Stroke::new(1.0, egui::Color32::from_black_alpha(200));
    p.circle_stroke(c, ro, dark);
    p.circle_stroke(c, ri, dark);
    // square: saturation across, value up, at this hue
    let g = 16;
    let mut mesh = egui::Mesh::default();
    for y in 0..=g {
        for x in 0..=g {
            let (fx, fy) = (x as f32 / g as f32, y as f32 / g as f32);
            let col = hsv_to_rgb(h, fx, 1.0 - fy);
            mesh.colored_vertex(egui::pos2(sq.left() + fx * sq.width(), sq.top() + fy * sq.height()), display(col));
            if x > 0 && y > 0 {
                let i = (y * (g + 1) + x) as u32;
                let up = i - (g + 1) as u32;
                mesh.add_triangle(up - 1, up, i - 1);
                mesh.add_triangle(up, i, i - 1);
            }
        }
    }
    p.add(egui::Shape::mesh(mesh));
    p.rect_stroke(sq, 0.0, dark, egui::StrokeKind::Outside);
    // markers: the hue on the ring, the color in the square
    let hm = c + hue_dir(h) * (ro + ri) * 0.5;
    p.circle_stroke(hm, 6.0, egui::Stroke::new(3.0, egui::Color32::from_black_alpha(180)));
    p.circle_stroke(hm, 6.0, egui::Stroke::new(2.0, egui::Color32::WHITE));
    let sm = egui::pos2(sq.left() + s.clamp(0.0, 1.0) * sq.width(), sq.bottom() - (v / vtop).clamp(0.0, 1.0) * sq.height());
    marker(&p, sm, 6.0, display(*rgb));
    // what the press started on decides what the drag moves: the ring or the square
    let Some(pos) = resp.interact_pointer_pos() else { return false };
    if resp.drag_started() || resp.clicked() {
        let on_ring = (pos - c).length() >= ri - 4.0;
        ui.data_mut(|d| {
            d.insert_temp(id.with("ring"), on_ring);
            d.insert_temp(id.with("vtop"), v.max(1.0));
        });
    }
    if !(resp.dragged() || resp.clicked()) {
        return false;
    }
    if ui.data(|d| d.get_temp::<bool>(id.with("ring"))).unwrap_or(false) {
        let nh = dir_hue(pos - c);
        ui.data_mut(|d| d.insert_temp(id.with("hue"), nh));
        // grey or black: the new hue shows once there is saturation
        *rgb = hsv_to_rgb(nh, s, v);
    } else {
        let ns = ((pos.x - sq.left()) / sq.width()).clamp(0.0, 1.0);
        let nv = ((sq.bottom() - pos.y) / sq.height()).clamp(0.0, 1.0) * vtop;
        *rgb = hsv_to_rgb(h, ns, nv);
    }
    true
}

/// One channel: label, a thin rail painted with what the channel does (`grad`: the color at a
/// value), its round marker and the value. Drag or click on the rail (Shift: finer);
/// double-click: its value in the starting color (`default`).
#[allow(clippy::too_many_arguments)]
fn bar(ui: &mut egui::Ui, v: &mut f32, range: std::ops::RangeInclusive<f32>, label: &str, col: egui::Color32, default: f32, grad: &dyn Fn(f32) -> [f32; 3], speed: f64) -> bool {
    let mut changed = false;
    let (lo, hi) = (*range.start(), *range.end());
    ui.horizontal(|ui| {
        ui.add_sized([12.0, 18.0], egui::Label::new(egui::RichText::new(label).color(col).strong().size(11.0)));
        // fixed: a width read from the row would follow the field's text and widen the window
        let w = 280.0 - 12.0 - 48.0 - 2.0 * ui.spacing().item_spacing.x;
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 18.0), egui::Sense::click_and_drag());
        let rail = egui::Rect::from_center_size(rect.center(), egui::vec2(rect.width() - 12.0, 6.0));
        let p = ui.painter();
        let n = 32;
        let mut mesh = egui::Mesh::default();
        for k in 0..=n {
            let f = k as f32 / n as f32;
            let cc = display(grad(lo + f * (hi - lo)));
            let x = rail.left() + f * rail.width();
            mesh.colored_vertex(egui::pos2(x, rail.top()), cc);
            mesh.colored_vertex(egui::pos2(x, rail.bottom()), cc);
            if k > 0 {
                let i = (2 * k) as u32;
                mesh.add_triangle(i - 2, i - 1, i);
                mesh.add_triangle(i - 1, i + 1, i);
            }
        }
        // round ends
        p.circle_filled(rail.left_center(), 3.0, display(grad(lo)));
        p.circle_filled(rail.right_center(), 3.0, display(grad(hi)));
        p.add(egui::Shape::mesh(mesh));
        let k = ((*v - lo) / (hi - lo)).clamp(0.0, 1.0);
        marker(p, egui::pos2(rail.left() + k * rail.width(), rail.center().y), 5.5, display(grad(*v)));
        if resp.dragged() || resp.clicked() {
            let fine = ui.input(|i| i.modifiers.shift);
            if fine && resp.dragged() {
                *v += resp.drag_delta().x / rail.width() * (hi - lo) * 0.1;
            } else if let Some(pos) = resp.interact_pointer_pos() {
                *v = lo + ((pos.x - rail.left()) / rail.width()).clamp(0.0, 1.0) * (hi - lo);
            }
            changed = true;
        }
        if resp.double_clicked() {
            *v = default;
            changed = true;
        }
        let f = crate::numfield::add_sized(ui, [48.0, 18.0], egui::DragValue::new(v).speed(speed).max_decimals(if hi >= 360.0 { 1 } else { 3 }));
        changed |= crate::slider_reset(f, ui, v, default).changed();
    });
    changed
}

/// A small heading over a group of bars.
fn group(ui: &mut egui::Ui, name: &str) {
    ui.add_space(2.0);
    ui.label(egui::RichText::new(name).size(10.0).strong().color(ui.visuals().weak_text_color()));
}

/// Before / after: two swatches side by side, a click on "before" goes back to it.
fn before_after(ui: &mut egui::Ui, c: &mut [f32; 4], before: [f32; 4]) -> bool {
    let (r, _) = ui.allocate_exact_size(egui::vec2(60.0, 18.0), egui::Sense::hover());
    let b = egui::Rect::from_min_max(r.min, egui::pos2(r.center().x, r.max.y));
    let a = egui::Rect::from_min_max(egui::pos2(r.center().x, r.min.y), r.max);
    let p = ui.painter();
    p.rect_filled(b, egui::CornerRadius { nw: 4, sw: 4, ne: 0, se: 0 }, display([before[0], before[1], before[2]]));
    p.rect_filled(a, egui::CornerRadius { nw: 0, sw: 0, ne: 4, se: 4 }, display([c[0], c[1], c[2]]));
    p.rect_stroke(r, 4.0, egui::Stroke::new(1.0, egui::Color32::from_black_alpha(200)), egui::StrokeKind::Outside);
    let click = ui.interact(b, ui.id().with("before"), egui::Sense::click()).on_hover_text(t("Before: click to go back to the starting colour"));
    if click.clicked() {
        *c = before;
        return true;
    }
    false
}

/// The picker panel; `max`: upper bound of the bars (intensities above 1). `tools`: drawn at the
/// right of the top row (the eyedropper).
pub fn panel(ui: &mut egui::Ui, c: &mut [f32; 4], before: [f32; 4], max: f32, alpha: bool, tools: &mut dyn FnMut(&mut egui::Ui)) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        // as wide as the wheel and the bars below: the tools at its right end
        ui.set_width(220.0 + 10.0 + 280.0 + 2.0 * ui.spacing().item_spacing.x);
        changed |= before_after(ui, c, before);
        let d = display([c[0], c[1], c[2]]);
        ui.label(egui::RichText::new(format!("{:02X}{:02X}{:02X}", d.r(), d.g(), d.b())).monospace().size(11.0));
        ui.weak(egui::RichText::new(format!("{} {:.3}", t("intensity"), c[0].max(c[1]).max(c[2]))).size(10.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| tools(ui));
    });
    ui.add_space(6.0);
    ui.horizontal_top(|ui| {
        let mut rgb = [c[0], c[1], c[2]];
        let ring_id = ui.id().with("ring");
        // the hue kept by the ring: a grey or black has none of its own
        let hue_id = ring_id.with("hue");
        if ring_square(ui, ring_id, &mut rgb, 220.0) {
            c[..3].copy_from_slice(&rgb);
            changed = true;
        }
        ui.add_space(10.0);
        ui.vertical(|ui| {
            ui.set_width(280.0);
            let cur = [c[0], c[1], c[2]];
            group(ui, "RGB");
            for k in 0..3 {
                let grad = |x: f32| {
                    let mut g = cur;
                    g[k] = x;
                    g
                };
                changed |= bar(ui, &mut c[k], 0.0..=max, ["R", "G", "B"][k], CHANNEL_COLORS[k], before[k], &grad, 0.005);
            }
            if alpha {
                let grad = |x: f32| [cur[0] * x + 0.15 * (1.0 - x), cur[1] * x + 0.15 * (1.0 - x), cur[2] * x + 0.15 * (1.0 - x)];
                changed |= bar(ui, &mut c[3], 0.0..=1.0, "A", CHANNEL_COLORS[3], before[3], &grad, 0.005);
            }
            group(ui, "HSV");
            let (mut h, mut s, mut v) = rgb_to_hsv(cur);
            if s <= 1e-4 || v <= 1e-6 {
                h = ui.data(|d| d.get_temp::<f32>(hue_id)).unwrap_or(h);
            }
            let (h0, s0, v0) = rgb_to_hsv([before[0], before[1], before[2]]);
            let mut deg = h * 360.0;
            let grey = egui::Color32::from_gray(190);
            let vv = v.clamp(0.2, 1.0);
            let mut hsv_changed = bar(ui, &mut deg, 0.0..=360.0, "H", grey, h0 * 360.0, &|x| hsv_to_rgb(x / 360.0, 1.0, 1.0), 0.5);
            hsv_changed |= bar(ui, &mut s, 0.0..=1.0, "S", grey, s0, &|x| hsv_to_rgb(h, x, vv), 0.005);
            hsv_changed |= bar(ui, &mut v, 0.0..=max, "V", grey, v0, &|x| hsv_to_rgb(h, s, x), 0.005);
            if hsv_changed {
                h = deg / 360.0;
                ui.data_mut(|d| d.insert_temp(hue_id, h));
                c[..3].copy_from_slice(&hsv_to_rgb(h, s.clamp(0.0, 1.0), v));
                changed = true;
            }
            group(ui, "TMI");
            let mut tmi = rgb_to_tmi(cur);
            let tmi0 = rgb_to_tmi([before[0], before[1], before[2]]);
            let base = tmi;
            let at = |k: usize, x: f32| {
                let mut q = base;
                q[k] = x;
                // a readable rail around a grey of the same intensity
                if k < 2 {
                    q[2] = base[2].clamp(0.3, 0.7);
                }
                tmi_to_rgb(q)
            };
            let mut tmi_changed = bar(ui, &mut tmi[0], -max..=max, "T", egui::Color32::from_rgb(120, 160, 240), tmi0[0], &|x| at(0, x), 0.005);
            tmi_changed |= bar(ui, &mut tmi[1], -max..=max, "M", egui::Color32::from_rgb(220, 90, 200), tmi0[1], &|x| at(1, x), 0.005);
            tmi_changed |= bar(ui, &mut tmi[2], 0.0..=max, "I", grey, tmi0[2], &|x| at(2, x), 0.005);
            if tmi_changed {
                c[..3].copy_from_slice(&tmi_to_rgb(tmi));
                changed = true;
            }
        });
    });
    changed
}

/// Generic eyedropper: the color picked in the image goes back to the button that armed it.
pub const PIP_ANY: u8 = 255;

/// Eyedropper button of a color: `pip` = PIP_ANY (generic) or a lib.rs field whose
/// pick has a special meaning (ChromaKeyer source, normalized tint…).
fn pipette(ui: &mut egui::Ui, id: egui::Id, pip: u8) {
    if pip != PIP_ANY {
        crate::pipette_button(ui, pip);
        return;
    }
    let target = egui::Id::new("pipette_target");
    let on = crate::pipette_get(ui.ctx()) == PIP_ANY && ui.data(|d| d.get_temp::<egui::Id>(target)) == Some(id);
    let r = crate::icons::button_ex(ui, "pipette", 12.0, t("Eyedropper: Ctrl+click in the image picks the color, hold Ctrl and drag to vary it; Ctrl+Shift+drag: average of an area (Esc or 💧: off)"), true, on);
    if r.clicked() {
        crate::pipette_set(ui.ctx(), if on { 0 } else { PIP_ANY });
        ui.data_mut(|d| d.insert_temp(target, id));
    }
}

/// Color picked by the generic eyedropper (called by lib.rs): returned to the armed button.
pub fn deliver_pick(ctx: &egui::Context, rgb: [f32; 3]) -> bool {
    let Some(id) = ctx.data(|d| d.get_temp::<egui::Id>(egui::Id::new("pipette_target"))) else {
        return false;
    };
    ctx.data_mut(|d| d.insert_temp(id.with("picked"), rgb));
    ctx.request_repaint();
    true
}

/// Swatch button that opens the picker in a floating window (one per `id`), followed by
/// its generic eyedropper.
pub fn button(ui: &mut egui::Ui, id: egui::Id, c: &mut [f32; 4], max: f32, alpha: bool, title: &str) -> bool {
    button_pip(ui, id, c, max, alpha, title, PIP_ANY)
}

/// Like `button`, with a chosen eyedropper (`PIP_ANY` or a lib.rs field).
pub fn button_pip(ui: &mut egui::Ui, id: egui::Id, c: &mut [f32; 4], max: f32, alpha: bool, title: &str, pip: u8) -> bool {
    let mut changed = false;
    if let Some(rgb) = ui.data_mut(|d| d.remove_temp::<[f32; 3]>(id.with("picked"))) {
        c[..3].copy_from_slice(&rgb);
        changed = true;
    }
    let open_id = id.with("open");
    let before_id = id.with("before");
    // Gear: a 20 x 16 swatch
    let (r, resp) = ui.allocate_exact_size(egui::vec2(20.0, 16.0), egui::Sense::click());
    ui.painter().rect_filled(r, 3.0, display([c[0], c[1], c[2]]));
    ui.painter().rect_stroke(r, 3.0, egui::Stroke::new(1.0, egui::Color32::from_gray(120)), egui::StrokeKind::Inside);
    let resp = resp.on_hover_text(t("Colour picker"));
    pipette(ui, id, pip);
    // GEAR_COMP_TEST_PICKER=<title>: picker open right away (test screenshots)
    let mut open = ui.data(|d| d.get_temp::<bool>(open_id)).unwrap_or_else(|| std::env::var("GEAR_COMP_TEST_PICKER").is_ok_and(|v| v == title));
    let at_id = id.with("at");
    if resp.clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_temp(before_id, *c));
        // opened next to the click (kept on screen by the window)
        if let Some(p) = resp.interact_pointer_pos() {
            ui.data_mut(|d| d.insert_temp(at_id, p + egui::vec2(16.0, -40.0)));
        }
    }
    if open {
        let before = ui.data(|d| d.get_temp::<[f32; 4]>(before_id)).unwrap_or(*c);
        crate::guide_ui::close_on_esc(ui.ctx(), &mut open);
        let mut win = egui::Window::new(title).id(id.with("win")).open(&mut open).collapsible(false).resizable(false);
        if let Some(p) = ui.data_mut(|d| d.remove_temp::<egui::Pos2>(at_id)) {
            win = win.current_pos(p);
        }
        win.show(ui.ctx(), |ui| {
            changed |= panel(ui, c, before, max, alpha, &mut |ui| pipette(ui, id, pip));
        });
    }
    ui.data_mut(|d| d.insert_temp(open_id, open));
    changed
}

/// An rgb color (tint, brush color…) with the picker; identifier derived from
/// the value's address (stable as long as the setting exists).
pub fn rgb_button(ui: &mut egui::Ui, c: &mut [f32; 3]) -> bool {
    rgb_button_pip(ui, c, PIP_ANY)
}

/// Like `rgb_button`, with a chosen eyedropper.
pub fn rgb_button_pip(ui: &mut egui::Ui, c: &mut [f32; 3], pip: u8) -> bool {
    let id = egui::Id::new(("adam_color", c as *const [f32; 3] as usize));
    let mut v = [c[0], c[1], c[2], 1.0];
    let changed = button_pip(ui, id, &mut v, 1.0, false, t("Colour"), pip);
    if changed {
        c.copy_from_slice(&v[..3]);
    }
    changed
}

/// An rgba color (Ramp…) with the picker.
pub fn rgba_button(ui: &mut egui::Ui, c: &mut [f32; 4]) -> bool {
    rgba_button_pip(ui, c, PIP_ANY)
}

/// Like `rgba_button`, with a chosen eyedropper.
pub fn rgba_button_pip(ui: &mut egui::Ui, c: &mut [f32; 4], pip: u8) -> bool {
    let id = egui::Id::new(("adam_color4", c as *const [f32; 4] as usize));
    button_pip(ui, id, c, 1.0, true, t("Colour"), pip)
}
