//! Scopes of the displayed image: waveform (luma, or RGB parade) and vectorscope, in a dockable
//! panel. Counted on the graphics card from the tiles the viewer displays (display values, during
//! playback too, nothing copied back: viewer.wgsl `scope_accum`), drawn by scope_draw.wgsl. The
//! CPU versions below are the reference the shaders follow (their tests).

#[cfg(test)]
use crate::histogram::Reduced;
use crate::i18n::t;
use eframe::egui::{self, Color32, Rect, Stroke};

/// Waveform columns (image width folded into them) and value rows (0 at the bottom, 1 at the top).
pub const COLS: usize = 256;
pub const ROWS: usize = 200;
/// Vectorscope grid (square).
pub const VS: usize = 200;

/// By index (kept: saved choices and tests use 0 waveform, 1 parade, 2 vectorscope); 3 is the RGB
/// overlay: the parade's three waveforms over each other, added (white where they meet).
pub const MODES: [&str; 4] = ["Waveform", "RGB parade", "Vectorscope", "RGB overlay"];
/// The order of the buttons.
const ORDER: [usize; 4] = [0, 1, 3, 2];

/// Rec.709 luma of display values.
fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Rec.709 colour difference (Cb, Cr) of display values, each in -0.5..0.5.
pub fn cbcr(r: f32, g: f32, b: f32) -> (f32, f32) {
    let y = luma(r, g, b);
    ((b - y) / 1.8556, (r - y) / 1.5748)
}

/// Row of value `v` (0..1, clamped): row 0 is the top (1.0).
#[cfg(test)]
fn row_of(v: f32, rows: usize) -> usize {
    ((1.0 - v.clamp(0.0, 1.0)) * (rows - 1) as f32 + 0.5) as usize
}

/// Waveform of one channel picked by `pick` from each pixel: `cols` × `rows` counts, by row.
#[cfg(test)]
fn waveform_of(img: &Reduced, cols: usize, rows: usize, pick: impl Fn(&[f32]) -> f32) -> Vec<u32> {
    let mut out = vec![0u32; cols * rows];
    if img.w == 0 {
        return out;
    }
    for y in 0..img.h {
        for x in 0..img.w {
            let px = &img.rgba[(y * img.w + x) * 4..][..4];
            let c = x * cols / img.w;
            out[row_of(pick(px), rows) * cols + c] += 1;
        }
    }
    out
}

/// Luma waveform (counts, `cols` × `rows`, row 0 at the top).
#[cfg(test)]
pub fn waveform(img: &Reduced, cols: usize, rows: usize) -> Vec<u32> {
    waveform_of(img, cols, rows, |p| luma(p[0], p[1], p[2]))
}

/// RGB parade: one waveform per channel.
#[cfg(test)]
pub fn parade(img: &Reduced, cols: usize, rows: usize) -> [Vec<u32>; 3] {
    [0, 1, 2].map(|c| waveform_of(img, cols, rows, |p| p[c]))
}

/// Grid cell of a (Cb, Cr): +Cb to the right, +Cr up, ±0.5 at the edges.
#[cfg(test)]
pub fn vs_cell(cb: f32, cr: f32, n: usize) -> (usize, usize) {
    let f = |v: f32| ((v + 0.5).clamp(0.0, 1.0) * (n - 1) as f32 + 0.5) as usize;
    (f(cb), n - 1 - f(cr))
}

/// Vectorscope: `n` × `n` counts of (Cb, Cr), by row.
#[cfg(test)]
pub fn vectorscope(img: &Reduced, n: usize) -> Vec<u32> {
    let mut out = vec![0u32; n * n];
    for px in img.rgba.chunks_exact(4) {
        let (r, g, b) = (px[0].clamp(0.0, 1.0), px[1].clamp(0.0, 1.0), px[2].clamp(0.0, 1.0));
        let (cb, cr) = cbcr(r, g, b);
        let (x, y) = vs_cell(cb, cr, n);
        out[y * n + x] += 1;
    }
    out
}

#[derive(Default)]
pub struct Scopes {
    pub mode: usize,
    /// The frame the panel was last drawn in: the viewer counts the scope only while it shows.
    drawn: Option<u64>,
}

impl Scopes {
    /// The scope the viewer should count this frame: the panel was drawn the frame before.
    pub fn wanted(&self, ctx: &egui::Context) -> Option<u32> {
        let now = ctx.cumulative_frame_nr();
        self.drawn.filter(|d| now <= d + 1).map(|_| self.mode as u32)
    }

    /// The panel: the scope choice, then the scope over the rest of the panel (drawn on the card
    /// from what the viewer counted, see `gpu::ScopeCallback`).
    pub fn ui(&mut self, ui: &mut egui::Ui, has_image: bool) {
        let now = ui.ctx().cumulative_frame_nr();
        // just shown, or another scope picked: one more frame, so the viewer counts it
        let mut again = self.drawn.is_none_or(|d| now > d + 1);
        self.drawn = Some(now);
        ui.horizontal(|ui| {
            for k in ORDER {
                let name = MODES[k];
                let r = ui.selectable_label(self.mode == k, t(name));
                crate::guide_ui::mark_response(ui, t(name), &r);
                if r.clicked() && self.mode != k {
                    self.mode = k;
                    again = true;
                }
            }
        });
        if again {
            ui.ctx().request_repaint();
        }
        if !has_image {
            ui.weak(t("No image viewed."));
            return;
        }
        let avail = ui.available_size();
        let (rect, _) = ui.allocate_exact_size(egui::vec2(avail.x, avail.y.max(120.0)), egui::Sense::hover());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 2.0, Color32::from_rgb(18, 18, 20));
        let plot = if self.mode == 2 {
            let side = (rect.width().min(rect.height()) - 12.0).max(40.0);
            Rect::from_center_size(rect.center(), egui::vec2(side, side))
        } else {
            Rect::from_min_max(rect.min + egui::vec2(30.0, 6.0), rect.max - egui::vec2(6.0, 6.0))
        };
        p.rect_filled(plot, 0.0, Color32::BLACK);
        let ppp = ui.ctx().pixels_per_point();
        let px = [plot.min.x * ppp, plot.min.y * ppp, plot.width() * ppp, plot.height() * ppp];
        p.add(eframe::egui_wgpu::Callback::new_paint_callback(plot, crate::gpu::ScopeCallback { mode: self.mode as u32, rect: px }));
        if self.mode == 2 {
            vectorscope_graticule(&p, plot);
        } else {
            waveform_graticule(&p, plot, if self.mode == 1 { 3 } else { 1 });
        }
    }
}

/// Lines at 0, 25, 50, 75 and 100 % (labelled on the left), `panels` side by side.
fn waveform_graticule(p: &egui::Painter, r: Rect, panels: usize) {
    let grid = Stroke::new(1.0, Color32::from_white_alpha(40));
    for k in 0..=4 {
        let y = r.bottom() - r.height() * k as f32 / 4.0;
        p.line_segment([egui::pos2(r.left(), y), egui::pos2(r.right(), y)], grid);
        p.text(egui::pos2(r.left() - 4.0, y), egui::Align2::RIGHT_CENTER, format!("{}", k * 25), egui::FontId::proportional(9.0), Color32::from_gray(160));
    }
    for k in 1..panels {
        let x = r.left() + r.width() * k as f32 / panels as f32;
        p.line_segment([egui::pos2(x, r.top()), egui::pos2(x, r.bottom())], Stroke::new(1.0, Color32::from_gray(90)));
    }
}

/// The vectorscope's circle, centre cross, 75 % colour bar targets and skin tone line.
fn vectorscope_graticule(p: &egui::Painter, r: Rect) {
    let at = |cb: f32, cr: f32| egui::pos2(r.center().x + cb * r.width(), r.center().y - cr * r.height());
    let grid = Stroke::new(1.0, Color32::from_white_alpha(45));
    p.circle_stroke(r.center(), r.width() * 0.5, grid);
    p.line_segment([at(-0.5, 0.0), at(0.5, 0.0)], grid);
    p.line_segment([at(0.0, -0.5), at(0.0, 0.5)], grid);
    // skin tone line (the "I" line, 123° from +Cb)
    let a = 123f32.to_radians();
    p.line_segment([r.center(), at(0.5 * a.cos(), 0.5 * a.sin())], Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 190, 140, 90)));
    for (name, c) in [("R", [0.75, 0.0, 0.0]), ("Mg", [0.75, 0.0, 0.75]), ("B", [0.0, 0.0, 0.75]), ("Cy", [0.0, 0.75, 0.75]), ("G", [0.0, 0.75, 0.0]), ("Yl", [0.75, 0.75, 0.0])] {
        let (cb, cr) = cbcr(c[0], c[1], c[2]);
        let q = at(cb, cr);
        p.rect_stroke(Rect::from_center_size(q, egui::vec2(9.0, 9.0)), 0.0, Stroke::new(1.0, Color32::from_white_alpha(110)), egui::StrokeKind::Middle);
        let out = (q - r.center()).normalized() * 12.0;
        p.text(q + out, egui::Align2::CENTER_CENTER, name, egui::FontId::proportional(10.0), Color32::from_gray(170));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(px: &[[f32; 4]], w: usize) -> Reduced {
        Reduced { w, h: px.len() / w, rgba: px.iter().flatten().copied().collect() }
    }

    #[test]
    fn waveform_columns_and_rows() {
        // black on the left, white on the right, a 50 % grey row below
        let i = img(&[[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 1.0]], 2);
        let w = waveform(&i, 4, 11);
        assert_eq!(w.iter().sum::<u32>(), 4);
        // column of x = 0 is 0, of x = 1 is 2 (two image columns folded into four)
        assert_eq!(w[10 * 4], 1); // black: bottom row
        assert_eq!(w[5 * 4], 1); // grey: middle row
        assert_eq!(w[2], 1); // white: top row, column 2
        assert_eq!(w[5 * 4 + 2], 1);
        // out of range values sit on the edges
        let o = img(&[[4.0, 4.0, 4.0, 1.0], [-1.0, -1.0, -1.0, 1.0]], 2);
        let w = waveform(&o, 2, 5);
        assert_eq!((w[0], w[4 * 2 + 1]), (1, 1));
    }

    #[test]
    fn parade_keeps_channels_apart() {
        let i = img(&[[1.0, 0.5, 0.0, 1.0]], 1);
        let [r, g, b] = parade(&i, 1, 3);
        assert_eq!((r[0], g[1], b[2]), (1, 1, 1));
        assert_eq!(r.iter().sum::<u32>() + g.iter().sum::<u32>() + b.iter().sum::<u32>(), 3);
    }

    #[test]
    fn vectorscope_positions() {
        // greys at the centre, whatever their level
        for v in [0.0, 0.18, 1.0] {
            let (cb, cr) = cbcr(v, v, v);
            assert!(cb.abs() < 1e-6 && cr.abs() < 1e-6);
            assert_eq!(vs_cell(cb, cr, 101), (50, 50));
        }
        // red: +Cr (up), a little -Cb (left); blue: +Cb (right), a little -Cr (down)
        let (cb, cr) = cbcr(1.0, 0.0, 0.0);
        assert!(cr > 0.49 && cb < 0.0);
        let (cb, cr) = cbcr(0.0, 0.0, 1.0);
        assert!(cb > 0.49 && cr < 0.0);
        let (x, y) = vs_cell(0.5, 0.5, 101);
        assert_eq!((x, y), (100, 0));
        let i = img(&[[0.5, 0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 1.0], [1.0, 0.0, 0.0, 1.0]], 3);
        let v = vectorscope(&i, 101);
        assert_eq!(v[50 * 101 + 50], 2);
        let (rx, ry) = { let (cb, cr) = cbcr(1.0, 0.0, 0.0); vs_cell(cb, cr, 101) };
        assert_eq!(v[ry * 101 + rx], 1);
    }
}
