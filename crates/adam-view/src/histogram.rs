//! Histogram of the displayed image (like GearFilm): R, G, B over 256 bins, and the share of
//! crushed blacks (max channel ≤ 2) and clipped whites (max channel ≥ 253), in 8 bits after the
//! viewer's display transform. Computed on a reduction (≈ 512 px) of the viewed node.

use crate::i18n::{fill, t};
use adam_core::{level_count, level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Engine, NONE, RGBA};
use eframe::egui::{self, Color32};
use std::time::{Duration, Instant};

struct Hist {
    rgb: [[u32; 256]; 3],
    /// Displayed luminance (Rec.709), for the grey background area.
    luma: [u32; 256],
    low: f32,
    high: f32,
}

#[derive(Default)]
pub struct Histogram {
    /// Readback generation the bins come from.
    gen: u64,
    data: Option<Hist>,
}

/// The viewed node reduced to ≈ 512 px, in display values (after the viewer's exposure and
/// display transform, not clamped), RGBA by row. The histogram's (the scopes' CPU reference reads
/// its size in their tests).
pub struct Reduced {
    #[cfg_attr(not(test), allow(dead_code))]
    pub w: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    pub h: usize,
    pub rgba: Vec<f32>,
}

/// The reduced readback of the viewed node, redone when the node or the display changes (at most
/// four times per second, never during playback), whichever panel asks first.
#[derive(Default)]
pub struct Readback {
    key: u64,
    last: Option<Instant>,
    /// Changes each time `img` does.
    pub gen: u64,
    pub img: Option<std::sync::Arc<Reduced>>,
}

impl Readback {
    pub fn update(&mut self, engine: &mut Engine, node: Option<usize>, d: &Display, playing: bool) {
        let Some(n) = node else {
            if self.img.take().is_some() {
                self.gen += 1;
            }
            self.key = 0;
            return;
        };
        let nh = engine.graph.get(n).map_or(0, |x| x.hash);
        use std::hash::{Hash, Hasher};
        let mut hs = std::collections::hash_map::DefaultHasher::new();
        (nh, d.mode, d.exposure.to_bits(), d.display, d.view).hash(&mut hs);
        let key = hs.finish();
        if key == self.key || playing || self.last.is_some_and(|t| t.elapsed() < Duration::from_millis(250)) {
            return;
        }
        self.last = Some(Instant::now());
        if let Some(r) = readback(engine, n, d) {
            self.key = key;
            self.img = Some(std::sync::Arc::new(r));
            self.gen += 1;
        }
    }
}

/// Viewer display settings (mode 0 linear, 1 sRGB, 2 OCIO).
pub struct Display<'a> {
    pub mode: u32,
    pub exposure: f32,
    pub ocio: Option<&'a adam_ocio::OcioDisplay>,
    pub display: &'a str,
    pub view: &'a str,
}

impl Histogram {
    /// Recomputes the bins when the readback changed.
    pub fn update(&mut self, rb: &Readback) {
        if rb.gen == self.gen {
            return;
        }
        self.gen = rb.gen;
        self.data = rb.img.as_deref().map(bins);
    }

    /// Thin smoothed curves per channel, luminance as a soft grey area,
    /// subtle grid.
    pub fn draw(&self, ui: &mut egui::Ui) {
        // the plot fills its card, 96 px at least: at a fixed 96 the card kept 21 empty px under
        // it (4 on its other sides), and a taller card only added to them
        let room = ui.available_height();
        let height = if room.is_finite() { room.max(96.0) } else { 96.0 };
        let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), height), egui::Sense::hover());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 2.0, Color32::from_rgb(30, 30, 32));
        let plot = egui::Rect::from_min_max(rect.min + egui::vec2(2.0, 4.0), egui::pos2(rect.max.x - 2.0, rect.max.y - 16.0));
        // grid: quarters in width, halves in height
        let grid = egui::Stroke::new(1.0, Color32::from_gray(48));
        for k in 1..4 {
            let x = plot.left() + plot.width() * k as f32 / 4.0;
            p.line_segment([egui::pos2(x, plot.top()), egui::pos2(x, plot.bottom())], grid);
        }
        for k in 1..3 {
            let y = plot.top() + plot.height() * k as f32 / 3.0;
            p.line_segment([egui::pos2(plot.left(), y), egui::pos2(plot.right(), y)], grid);
        }
        let Some(h) = &self.data else {
            // on the plot's own dark ground whatever the theme: the light themes' muted ink is dark too
            p.text(plot.center(), egui::Align2::CENTER_CENTER, t("No image in the viewer"), egui::FontId::proportional(13.0), Color32::from_gray(160));
            return;
        };
        // light smoothing (Gaussian over 7 bins), common peak excluding extremes
        let smooth = |c: &[u32; 256]| -> Vec<f32> {
            let k = [0.04f32, 0.11, 0.21, 0.28, 0.21, 0.11, 0.04];
            (0..256)
                .map(|x| (0..7).map(|d| k[d] * c[(x as i32 + d as i32 - 3).clamp(0, 255) as usize] as f32).sum())
                .collect()
        };
        let curves: Vec<Vec<f32>> = h.rgb.iter().map(smooth).collect();
        let luma = smooth(&h.luma);
        let peak = curves.iter().chain(std::iter::once(&luma)).map(|c| c[3..253].iter().copied().fold(1.0f32, f32::max)).fold(1.0f32, f32::max);
        let pt = |x: usize, v: f32| egui::pos2(plot.left() + x as f32 * plot.width() / 255.0, plot.bottom() - (v / peak).min(1.0) * plot.height());
        // luminance: grey area
        let mut mesh = egui::Mesh::default();
        let luma_col = Color32::from_rgba_unmultiplied(150, 150, 155, 70);
        for x in 0..255 {
            let (a, b) = (pt(x, luma[x]), pt(x + 1, luma[x + 1]));
            let i = mesh.vertices.len() as u32;
            for q in [a, b, egui::pos2(b.x, plot.bottom()), egui::pos2(a.x, plot.bottom())] {
                mesh.colored_vertex(q, luma_col);
            }
            mesh.add_triangle(i, i + 1, i + 2);
            mesh.add_triangle(i, i + 2, i + 3);
        }
        p.add(mesh);
        // R, G, B curves
        let cols = [Color32::from_rgb(235, 80, 80), Color32::from_rgb(110, 220, 110), Color32::from_rgb(110, 130, 255)];
        for (c, col) in curves.iter().zip(cols) {
            let pts: Vec<egui::Pos2> = (0..256).map(|x| pt(x, c[x])).collect();
            p.add(egui::Shape::line(pts, egui::Stroke::new(1.4, col)));
        }
        let font = egui::FontId::proportional(11.0);
        let txt = Color32::from_gray(200);
        p.text(egui::pos2(rect.left() + 4.0, rect.bottom() - 2.0), egui::Align2::LEFT_BOTTOM, fill(t("Crushed blacks {} %"), &[&format!("{:.1}", h.low * 100.0)]), font.clone(), txt);
        p.text(egui::pos2(rect.right() - 4.0, rect.bottom() - 2.0), egui::Align2::RIGHT_BOTTOM, fill(t("Clipped whites {} %"), &[&format!("{:.1}", h.high * 100.0)]), font, txt);
    }
}

fn readback(engine: &mut Engine, n: usize, d: &Display) -> Option<Reduced> {
    let (w, h) = engine.graph.size(n, &engine.sources);
    if w <= 1 || h <= 1 {
        return None;
    }
    let top = level_count(w, h) - 1;
    let level = (0..=top).find(|&l| {
        let (a, b) = level_size(w, h, l);
        a.max(b) <= 512
    })?;
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    engine.begin_frame();
    let refs = engine.eval(n, RGBA, level, &tiles);
    engine.end_frame();
    if refs.iter().any(|r| r[0] == NONE) {
        return None;
    }
    let words = engine.read_tiles_half(&refs);
    let t = TILE as usize;
    let (lw, lh) = (lw as usize, lh as usize);
    let gain = 2f32.powf(d.exposure);
    let hf = |b: u32| half::f16::from_bits(b as u16).to_f32();
    let mut rgba = vec![0f32; lw * lh * 4];
    for (tc, wd) in tiles.iter().zip(&words) {
        let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
        for py in 0..t.min(lh - y0) {
            for px in 0..t.min(lw - x0) {
                let i = (py * t + px) * 2;
                let o = ((y0 + py) * lw + x0 + px) * 4;
                rgba[o] = hf(wd[i]) * gain;
                rgba[o + 1] = hf(wd[i] >> 16) * gain;
                rgba[o + 2] = hf(wd[i + 1]) * gain;
                rgba[o + 3] = hf(wd[i + 1] >> 16);
            }
        }
    }
    let ocio_ok = d.mode == 2 && d.ocio.is_some_and(|o| o.apply(d.display, d.view, &mut rgba).is_ok());
    if !ocio_ok && d.mode == 1 {
        for px in rgba.chunks_exact_mut(4) {
            for v in &mut px[..3] {
                let x = v.max(0.0);
                *v = if x <= 0.003_130_8 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
            }
        }
    }
    Some(Reduced { w: lw, h: lh, rgba })
}

fn bins(img: &Reduced) -> Hist {
    let rgba = &img.rgba;
    let mut hist = Hist { rgb: [[0; 256]; 3], luma: [0; 256], low: 0.0, high: 0.0 };
    let (mut low, mut high) = (0u32, 0u32);
    for px in rgba.chunks_exact(4) {
        let mut mx = 0u8;
        let mut y = 0.0f32;
        for c in 0..3 {
            let v = px[c];
            let b = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            hist.rgb[c][b as usize] += 1;
            mx = mx.max(b);
            y += [0.2126, 0.7152, 0.0722][c] * v.clamp(0.0, 1.0);
        }
        hist.luma[(y * 255.0 + 0.5) as usize] += 1;
        low += (mx <= 2) as u32;
        high += (mx >= 253) as u32;
    }
    let n = (rgba.len() / 4).max(1) as f32;
    hist.low = low as f32 / n;
    hist.high = high as f32 / n;
    hist
}
