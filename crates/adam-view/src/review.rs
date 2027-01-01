//! Viewer review tools: display gamma, clipping zebras and false colour. Display only: nothing
//! here changes the scene or what is exported. (The A/B compare is compare.rs.)
//!
//! The shader side lives in `viewer.wgsl` (`fs_main`); the values it needs travel in
//! `gpu::Params`.

use crate::gpu::Params;
use crate::i18n::t;
use eframe::egui::{self, Color32, Rect};

/// Luminance of scene value 1.0, in stops from 18 % grey (log2(1 / 0.18)).
pub const STOPS_AT_ONE: f32 = 2.473_931_2;

/// False colour ramp: luminance bands in stops from 18 % grey, each up to its bound (the last one
/// has none), with its display colour. The usual reading of camera false colour: purple for
/// crushed blacks, blues for shadows, green on middle grey, pink one stop over (skin), yellow from
/// scene white (1.0) up, orange then red for the brightest highlights; the bands in between are
/// neutral greys so the picture still reads.
pub const FALSE_COLOUR: [(f32, [f32; 3]); 11] = [
    (-6.5, [0.42, 0.00, 0.55]),          // purple: black, more than 6.5 stops under
    (-4.5, [0.05, 0.15, 0.85]),          // blue: deep shadows
    (-2.5, [0.00, 0.55, 0.70]),          // teal: shadows
    (-0.5, [0.25, 0.25, 0.25]),          // dark grey: low midtones
    (0.5, [0.10, 0.72, 0.15]),           // green: 18 % grey, ± half a stop
    (1.0, [0.45, 0.45, 0.45]),           // grey
    (1.5, [0.90, 0.50, 0.65]),           // pink: one stop over grey (skin)
    (STOPS_AT_ONE, [0.68, 0.68, 0.68]),  // light grey: highlights below scene white
    (4.0, [0.95, 0.88, 0.10]),           // yellow: above scene white (1.0)
    (6.0, [1.00, 0.50, 0.05]),           // orange: very bright
    (f32::INFINITY, [0.92, 0.06, 0.06]), // red: over 6 stops (specular, sources)
];

/// False colour of a luminance `stops` from 18 % grey (the shader's `false_colour`, on the CPU).
#[cfg(test)]
pub fn false_colour(stops: f32) -> [f32; 3] {
    FALSE_COLOUR.iter().find(|(hi, _)| stops < *hi).map_or(FALSE_COLOUR[FALSE_COLOUR.len() - 1].1, |b| b.1)
}

/// The WGSL of `false_colour`, generated from FALSE_COLOUR.
pub fn false_colour_wgsl() -> String {
    let mut s = String::from("fn false_colour(stops: f32) -> vec3<f32> {\n");
    let col = |c: [f32; 3]| format!("vec3<f32>({:.4}, {:.4}, {:.4})", c[0], c[1], c[2]);
    for (hi, c) in FALSE_COLOUR.iter().filter(|(hi, _)| hi.is_finite()) {
        s.push_str(&format!("    if (stops < {hi:.4}) {{ return {}; }}\n", col(*c)));
    }
    s.push_str(&format!("    return {};\n}}\n", col(FALSE_COLOUR[FALSE_COLOUR.len() - 1].1)));
    s
}

/// Overlays of the viewer bar (0: none).
pub const OVERLAY_ZEBRA: u32 = 1;
pub const OVERLAY_FALSE_COLOUR: u32 = 2;

/// The viewer's review settings (session only, like the exposure).
pub struct Review {
    /// Display gamma, after the display transform.
    pub gamma: f32,
    /// 0 none, OVERLAY_ZEBRA, OVERLAY_FALSE_COLOUR.
    pub overlay: u32,
}

impl Default for Review {
    fn default() -> Self {
        Review { gamma: 1.0, overlay: 0 }
    }
}

impl Review {
    /// The shader's review values (the A/B compare is compare.rs's).
    pub fn fill_params(&self, p: &mut Params) {
        p.gamma = self.gamma.max(0.01);
        p.overlay = self.overlay;
    }

    /// Viewer bar: display gamma (next to the exposure), double-click on the bar: back to 1.
    /// Viewer bar: zebras and false colour (one at a time).
    pub fn overlay_bar(&mut self, ui: &mut egui::Ui) {
        for (k, name, tip) in [
            (OVERLAY_ZEBRA, "zebras", "Stripes on the pixels whose scene values (viewer exposure applied, before the display transform) go above 1 (red) or below 0 (blue)."),
            (OVERLAY_FALSE_COLOUR, "false colour", "False colour: the luminance in stops from 18 % grey. Purple: black; blues: shadows; green: middle grey; pink: one stop over (skin); yellow from scene white (1.0); orange, red: brightest."),
        ] {
            let r = ui.selectable_label(self.overlay == k, t(name)).on_hover_text(t(tip));
            crate::guide_ui::mark_response(ui, t(name), &r);
            if r.clicked() {
                self.overlay = if self.overlay == k { 0 } else { k };
            }
        }
    }

    /// Over the image: the false colour legend.
    pub fn draw(&self, painter: &egui::Painter, rect: Rect) {
        if self.overlay == OVERLAY_FALSE_COLOUR {
            self.legend(painter, rect);
        }
    }

    /// False colour legend at the bottom left of the viewer: the bands and their bounds in stops.
    fn legend(&self, painter: &egui::Painter, rect: Rect) {
        let bands = &FALSE_COLOUR;
        let w = 26.0;
        let h = 12.0;
        let x0 = rect.left() + 10.0;
        let y0 = rect.bottom() - 34.0;
        let back = Rect::from_min_size(egui::pos2(x0 - 6.0, y0 - 18.0), egui::vec2(w * bands.len() as f32 + 12.0, 46.0));
        painter.rect_filled(back, 4.0, Color32::from_black_alpha(170));
        painter.text(egui::pos2(x0, y0 - 4.0), egui::Align2::LEFT_BOTTOM, t("stops from 18 % grey"), egui::FontId::proportional(10.0), Color32::from_gray(210));
        for (k, (hi, c)) in bands.iter().enumerate() {
            let r = Rect::from_min_size(egui::pos2(x0 + w * k as f32, y0), egui::vec2(w, h));
            painter.rect_filled(r, 0.0, egui::Rgba::from_rgb(c[0], c[1], c[2]));
            if hi.is_finite() && k + 1 < bands.len() {
                let txt = if (*hi - STOPS_AT_ONE).abs() < 1e-3 { "1.0".to_string() } else { format!("{hi:+}") };
                painter.text(egui::pos2(r.right(), r.bottom() + 1.0), egui::Align2::CENTER_TOP, txt, egui::FontId::proportional(9.0), Color32::from_gray(200));
            }
        }
    }

    /// The assistant's view of these settings (the comparison adds its own, compare.rs).
    pub fn to_json(&self) -> serde_json::Value {
        let overlay = ["none", "zebra", "false_colour"][self.overlay.min(2) as usize];
        serde_json::json!({ "gamma": self.gamma, "overlay": overlay })
    }

    /// Applies the assistant's `viewer_settings` arguments that are review settings.
    pub fn apply_json(&mut self, a: &serde_json::Value) -> Result<(), String> {
        if let Some(v) = a.get("gamma").and_then(serde_json::Value::as_f64) {
            self.gamma = (v as f32).clamp(0.05, 10.0);
        }
        if let Some(s) = a.get("overlay").and_then(serde_json::Value::as_str) {
            self.overlay = match s {
                "none" => 0,
                "zebra" | "zebras" => OVERLAY_ZEBRA,
                "false_colour" | "false_color" => OVERLAY_FALSE_COLOUR,
                o => return Err(format!("unknown overlay “{o}” (none, zebra, false_colour)")),
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn false_colour_bands() {
        // middle grey is green, one stop over is pink, scene white and above yellow, far over red
        assert_eq!(false_colour(0.0), [0.10, 0.72, 0.15]);
        assert_eq!(false_colour((0.36f32 / 0.18).log2() + 0.01), [0.90, 0.50, 0.65]);
        assert_eq!(false_colour(STOPS_AT_ONE), [0.95, 0.88, 0.10]);
        assert_eq!(false_colour(STOPS_AT_ONE - 0.01), [0.68, 0.68, 0.68]);
        assert_eq!(false_colour(9.0), [0.92, 0.06, 0.06]);
        assert_eq!(false_colour(f32::INFINITY), [0.92, 0.06, 0.06]);
        assert_eq!(false_colour(-20.0), [0.42, 0.00, 0.55]);
        // bounds increase, scene white is where it should be
        let finite: Vec<f32> = FALSE_COLOUR.iter().map(|b| b.0).filter(|b| b.is_finite()).collect();
        assert!(finite.windows(2).all(|w| w[0] < w[1]));
        assert!((STOPS_AT_ONE - (1.0f32 / 0.18).log2()).abs() < 1e-5);
    }

    #[test]
    fn false_colour_shader_matches() {
        let s = false_colour_wgsl();
        assert!(s.starts_with("fn false_colour(stops: f32) -> vec3<f32> {"));
        // one test per finite bound, then the last colour
        assert_eq!(s.matches("if (stops < ").count(), FALSE_COLOUR.iter().filter(|b| b.0.is_finite()).count());
        assert!(s.contains("if (stops < 0.5000) { return vec3<f32>(0.1000, 0.7200, 0.1500); }"));
        assert!(s.contains("if (stops < -6.5000)"));
        assert!(s.trim_end().ends_with("return vec3<f32>(0.9200, 0.0600, 0.0600);\n}"));
    }

    #[test]
    fn review_settings_for_the_assistant() {
        let mut r = Review::default();
        r.apply_json(&serde_json::json!({"overlay": "false_colour", "gamma": 2.2})).unwrap();
        assert_eq!(r.overlay, OVERLAY_FALSE_COLOUR);
        assert!((r.gamma - 2.2).abs() < 1e-6);
        assert!(r.apply_json(&serde_json::json!({"overlay": "stripes"})).is_err());
        assert_eq!(r.to_json()["overlay"], "false_colour");
    }
}
