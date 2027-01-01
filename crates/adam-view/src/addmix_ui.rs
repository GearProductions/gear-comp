//! The AddMix node's panel: its two curves (A's weight and B's weight along A's alpha), drawn
//! and edited in small boxes, then its options.

use crate::i18n::t;
use adam_engine::AddMixParams;
use eframe::egui::{self, Color32, Pos2, Sense, Stroke, Vec2};

/// The panel of an AddMix.
pub fn panel(ui: &mut egui::Ui, ap: &mut AddMixParams) {
    crate::sections::band(ui, "Curves");
    ui.weak(t("x: the alpha of A · y: the weight of the input · drag a point, click to add one, double-click a point to remove it"));
    let defaults = AddMixParams::default();
    for (salt, en, pts, default, col) in [
        ("addmix_a", "colour A", &mut ap.curve_a, &defaults.curve_a, Color32::from_rgb(235, 170, 70)),
        ("addmix_b", "colour B", &mut ap.curve_b, &defaults.curve_b, Color32::from_rgb(90, 170, 235)),
    ] {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, en);
            if crate::guide_ui::button(ui, "Reset").clicked() {
                *pts = default.clone();
            }
        });
        curve_box(ui, salt, pts, col);
    }
    crate::guide_ui::checkbox(ui, &mut ap.premultiplied, "A premultiplied");
    crate::guide_ui::checkbox(ui, &mut ap.clamp_alpha, "clamp the alpha to 0-1");
    crate::sections::band(ui, "Mix");
    crate::knob(ui, &mut ap.mix, 0.0..=1.0, "mix", 1.0);
    crate::guide_ui::checkbox(ui, &mut ap.mask_invert, "invert mask");
}

/// Points kept in order of x, within the box (0 to 1 both ways), at least two.
fn tidy(pts: &mut Vec<[f32; 2]>) {
    for p in pts.iter_mut() {
        p[0] = p[0].clamp(0.0, 1.0);
        p[1] = p[1].clamp(0.0, 1.0);
    }
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
    if pts.len() < 2 {
        *pts = vec![[0.0, pts.first().map_or(0.0, |p| p[1])], [1.0, pts.first().map_or(1.0, |p| p[1])]];
    }
}

/// A curve in a box: drag a point (between its neighbours), click on the box to add one,
/// double-click a point to remove it (two stay). Returns whether it changed.
fn curve_box(ui: &mut egui::Ui, salt: &str, pts: &mut Vec<[f32; 2]>, col: Color32) -> bool {
    let w = ui.available_width().clamp(120.0, 280.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, w * 0.62), Sense::click_and_drag());
    let inner = rect.shrink(6.0);
    let to_screen = |p: [f32; 2]| Pos2::new(inner.left() + p[0] * inner.width(), inner.bottom() - p[1] * inner.height());
    let to_curve = |s: Pos2| [((s.x - inner.left()) / inner.width()).clamp(0.0, 1.0), ((inner.bottom() - s.y) / inner.height()).clamp(0.0, 1.0)];
    let pal = crate::gear_theme::look().pal;
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, pal.sunken);
    for k in 0..=4 {
        let f = k as f32 / 4.0;
        let x = inner.left() + f * inner.width();
        let y = inner.bottom() - f * inner.height();
        painter.line_segment([Pos2::new(x, inner.top()), Pos2::new(x, inner.bottom())], Stroke::new(1.0, pal.line));
        painter.line_segment([Pos2::new(inner.left(), y), Pos2::new(inner.right(), y)], Stroke::new(1.0, pal.line));
    }
    let drag_id = ui.id().with((salt, "drag"));
    let mut dragging: Option<usize> = ui.data(|d| d.get_temp(drag_id));
    let near = |pts: &[[f32; 2]], s: Pos2| pts.iter().enumerate().map(|(k, p)| (k, to_screen(*p).distance(s))).filter(|(_, d)| *d < 9.0).min_by(|a, b| a.1.total_cmp(&b.1)).map(|(k, _)| k);
    let mut changed = false;
    if let Some(s) = resp.interact_pointer_pos() {
        if resp.double_clicked() {
            if let Some(k) = near(pts, s).filter(|_| pts.len() > 2) {
                pts.remove(k);
                changed = true;
            }
        } else if resp.drag_started() || (resp.clicked() && near(pts, s).is_none()) {
            dragging = near(pts, s);
            if dragging.is_none() {
                // a new point where the box was clicked
                let c = to_curve(s);
                let at = pts.iter().position(|p| p[0] > c[0]).unwrap_or(pts.len());
                pts.insert(at, c);
                dragging = Some(at);
                changed = true;
            }
        }
        if let Some(k) = dragging.filter(|_| resp.dragged() && k_ok(pts, dragging)) {
            let c = to_curve(s);
            let lo = if k > 0 { pts[k - 1][0] + 0.001 } else { 0.0 };
            let hi = if k + 1 < pts.len() { pts[k + 1][0] - 0.001 } else { 1.0 };
            pts[k] = [c[0].clamp(lo, hi.max(lo)), c[1]];
            changed = true;
        }
    }
    if resp.drag_stopped() || !resp.is_pointer_button_down_on() {
        dragging = None;
    }
    ui.data_mut(|d| d.insert_temp(drag_id, dragging));
    if changed {
        tidy(pts);
    }
    // the curve as the kernel reads it (its table), and its points
    let table = adam_engine::curve_table(pts);
    let n = adam_engine::CURVE_SAMPLES;
    let line: Vec<Pos2> = (0..=64)
        .map(|k| {
            let x = k as f32 / 64.0;
            let y = table[((x * (n - 1) as f32).round() as usize).min(n - 1)];
            to_screen([x, y.clamp(-0.05, 1.05)])
        })
        .collect();
    let clip = ui.painter_at(inner.expand(3.0));
    clip.add(egui::Shape::line(line, Stroke::new(2.0, col)));
    for p in pts.iter() {
        painter.circle_filled(to_screen(*p), 4.0, col);
        painter.circle_stroke(to_screen(*p), 4.0, Stroke::new(1.0, Color32::BLACK));
    }
    painter.rect_stroke(rect, 3.0, Stroke::new(1.0, pal.line), egui::StrokeKind::Inside);
    changed
}

/// The dragged point still exists.
fn k_ok(pts: &[[f32; 2]], k: Option<usize>) -> bool {
    k.is_some_and(|k| k < pts.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_stay_in_the_box_and_in_order() {
        let mut p = vec![[0.8, 1.4], [0.2, -0.3]];
        tidy(&mut p);
        assert_eq!(p, vec![[0.2, 0.0], [0.8, 1.0]]);
        let mut one = vec![[0.5, 0.3]];
        tidy(&mut one);
        assert_eq!(one.len(), 2);
    }

    /// The card's kernel computes what `AddMixParams::apply` says, on two Constants (A half
    /// transparent): the default (A over B), bent curves, A not premultiplied and alpha unclamped,
    /// half mixed.
    #[test]
    fn the_kernel_follows_the_formula() {
        use adam_engine::{ConstantParams, NodeKind};
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        let (ca, cb) = ([0.6, 0.3, 0.1, 0.5], [0.2, 0.4, 0.8, 1.0]);
        let constant = |c: [f32; 4]| NodeKind::Constant(Box::new(ConstantParams { color: c, width: 32, height: 32 }));
        let a = e.graph.add("A", constant(ca), vec![], [0.0, 0.0]);
        let b = e.graph.add("B", constant(cb), vec![], [200.0, 0.0]);
        let cases = [
            AddMixParams::default(),
            AddMixParams { curve_a: vec![[0.0, 0.2], [0.5, 0.9], [1.0, 1.0]], curve_b: vec![[0.0, 1.0], [0.3, 0.8], [1.0, 0.0]], ..Default::default() },
            AddMixParams { curve_b: vec![[0.0, 1.5], [1.0, 1.5]], premultiplied: false, clamp_alpha: false, ..Default::default() },
            AddMixParams { mix: 0.5, ..Default::default() },
        ];
        let cat = crate::graph_ui::agent_catalog(&e);
        for p in cases {
            let m = e.graph.add("AddMix", NodeKind::AddMix(Box::new(p.clone())), vec![Some(a), Some(b), None], [0.0, 200.0]);
            let got = adam_engine::agent::call(&mut e, &cat, "pick_pixel", &serde_json::json!({"id": m, "x": 5, "y": 5})).unwrap();
            let got: Vec<f32> = got["value"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let want = p.apply(ca, cb);
            for k in 0..4 {
                assert!((got[k] - want[k]).abs() < 2e-3, "{p:?}: channel {k}: {} instead of {}", got[k], want[k]);
            }
        }
        // the default is A over B
        let over = AddMixParams::default().apply(ca, cb);
        for k in 0..4 {
            assert!((over[k] - (ca[k] + cb[k] * (1.0 - ca[3]))).abs() < 1e-4);
        }
    }
}
