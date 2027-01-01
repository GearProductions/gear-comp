//! Render region of the viewer, to spare the graphics card: region on, only the rectangle is
//! computed; around it the image stays as it was when the region was turned on, darkened. The
//! rectangle is drawn by dragging on the image, moved by dragging inside it, resized by its edges
//! and corners. It is kept as a share of the image (0 to 1), so it follows any image viewed.

use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};

/// Width of the strip along an edge that grabs it, in screen points.
const GRAB: f32 = 7.0;
/// Smallest side of the region, in pixels of the image.
const MIN_SIDE: f32 = 8.0;
/// The region's colour (its frame, handles and tag).
const COLOUR: egui::Color32 = egui::Color32::from_rgb(255, 170, 60);

#[derive(Clone, Copy, PartialEq, Debug)]
enum Grab {
    /// A new rectangle from this corner.
    New,
    Move,
    /// Edges taken along: left, top, right, bottom.
    Edges([bool; 4]),
}

#[derive(Default)]
pub struct Region {
    /// Region on: only the rectangle is computed; it is shown and edited in the viewer (it takes
    /// the left button there).
    pub on: bool,
    /// x0, y0, x1, y1 as shares of the image's width and height (0 to 1).
    pub rect: Option<[f32; 4]>,
    drag: Option<(Grab, [f32; 2], [f32; 4])>,
}

impl Region {
    /// The rectangle laid on an image of `size`, in its pixels, clamped to it.
    fn pixels(&self, size: (u32, u32)) -> Option<[f32; 4]> {
        let r = self.rect?;
        let (w, h) = (size.0 as f32, size.1 as f32);
        let c = [safe_clamp(r[0], 0.0, 1.0) * w, safe_clamp(r[1], 0.0, 1.0) * h, safe_clamp(r[2], 0.0, 1.0) * w, safe_clamp(r[3], 0.0, 1.0) * h];
        (c[2] > c[0] && c[3] > c[1]).then_some(c.map(|v| v.round()))
    }

    /// The region that limits the computation: on, and a rectangle drawn.
    pub fn active(&self, size: (u32, u32)) -> Option<[f32; 4]> {
        self.pixels(size).filter(|_| self.on)
    }

    /// Region on or off (the rectangle stays for the next time).
    pub fn toggle(&mut self) {
        self.on = !self.on;
        self.drag = None;
    }

    /// The tiles of a level that the region touches (all of them when it is off).
    pub fn keep_tiles(&self, tiles: Vec<adam_core::TileCoord>, size: (u32, u32), level: u32) -> Vec<adam_core::TileCoord> {
        let Some(r) = self.active(size) else { return tiles };
        let d = (1u32 << level) as f32;
        let tile = adam_core::TILE as f32;
        tiles
            .into_iter()
            .filter(|c| {
                let (x0, y0) = (c.tx as f32 * tile * d, c.ty as f32 * tile * d);
                x0 < r[2] && x0 + tile * d > r[0] && y0 < r[3] && y0 + tile * d > r[1]
            })
            .collect()
    }

    /// The button of the viewer bar.
    pub fn bar(&mut self, ui: &mut egui::Ui) {
        let r = ui.selectable_label(self.on, t("▭ Region")).on_hover_text(t(
            "Render region (Alt+R), to spare the graphics card: only the rectangle is computed, the rest of the image stays as it was, darkened. Drag on the image to draw it, inside it to move it, its edges or corners to resize it.",
        ));
        crate::guide_ui::mark_response(ui, "Render region", &r);
        if r.clicked() {
            self.toggle();
        }
    }

    /// Alt+R (by default) over the viewer.
    pub fn shortcut(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| keys::pressed(i, Act::Region)) {
            self.toggle();
        }
    }

    /// Draws the region on the viewer; region mode on, the left button draws, moves and resizes it
    /// (`resp`: the viewer's own response, which the other tools do not get meanwhile).
    pub fn ui(&mut self, ctx: &egui::Context, resp: &egui::Response, painter: &egui::Painter, size: (u32, u32), to_img: &dyn Fn(egui::Pos2) -> [f32; 2], to_scr: &dyn Fn([f32; 2]) -> egui::Pos2) {
        let (w, h) = (size.0.max(1) as f32, size.1.max(1) as f32);
        let r = self.pixels(size);
        let scr = r.map(|r| egui::Rect::from_two_pos(to_scr([r[0], r[1]]), to_scr([r[2], r[3]])));
        if !self.on {
            self.drag = None;
            return;
        }
        let pointer = ctx.input(|i| i.pointer.hover_pos());
        let grab_at = |p: egui::Pos2| -> Grab {
            let Some(s) = scr else { return Grab::New };
            if s.expand(GRAB).contains(p) {
                let e = [(p.x - s.left()).abs() < GRAB, (p.y - s.top()).abs() < GRAB, (p.x - s.right()).abs() < GRAB, (p.y - s.bottom()).abs() < GRAB];
                if e.iter().any(|&b| b) {
                    return Grab::Edges(e);
                }
            }
            if s.contains(p) { Grab::Move } else { Grab::New }
        };
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(p) = ctx.input(|i| i.pointer.press_origin()) {
                let q = to_img(p);
                let start = [safe_clamp(q[0], 0.0, w), safe_clamp(q[1], 0.0, h)];
                self.drag = Some((grab_at(p), start, r.unwrap_or([start[0], start[1], start[0], start[1]])));
            }
        }
        if let Some((g, start, r0)) = self.drag {
            if resp.dragged_by(egui::PointerButton::Primary) {
                if let Some(p) = pointer {
                    let q = to_img(p);
                    let (dx, dy) = (q[0] - start[0], q[1] - start[1]);
                    let m = MIN_SIDE.min(w * 0.5).min(h * 0.5);
                    let n = match g {
                        Grab::New => {
                            let (x, y) = (safe_clamp(q[0], 0.0, w), safe_clamp(q[1], 0.0, h));
                            [start[0].min(x), start[1].min(y), start[0].max(x), start[1].max(y)]
                        }
                        Grab::Move => {
                            let dx = safe_clamp(dx, -r0[0], w - r0[2]);
                            let dy = safe_clamp(dy, -r0[1], h - r0[3]);
                            [r0[0] + dx, r0[1] + dy, r0[2] + dx, r0[3] + dy]
                        }
                        Grab::Edges(e) => {
                            let mut n = r0;
                            if e[0] {
                                n[0] = safe_clamp(r0[0] + dx, 0.0, r0[2] - m);
                            }
                            if e[1] {
                                n[1] = safe_clamp(r0[1] + dy, 0.0, r0[3] - m);
                            }
                            if e[2] {
                                n[2] = safe_clamp(r0[2] + dx, r0[0] + m, w);
                            }
                            if e[3] {
                                n[3] = safe_clamp(r0[3] + dy, r0[1] + m, h);
                            }
                            n
                        }
                    };
                    // a new rectangle counts once it has some size: a stray click keeps the old one
                    if g != Grab::New || (n[2] - n[0] >= m && n[3] - n[1] >= m) {
                        let n = n.map(|v| v.round());
                        self.rect = Some([n[0] / w, n[1] / h, n[2] / w, n[3] / h]);
                    }
                }
            } else {
                self.drag = None;
            }
        }
        // over an edge or a corner, the cursor says which way it resizes
        if let Some(Grab::Edges(e)) = self.drag.map(|d| d.0).or_else(|| pointer.filter(|p| resp.rect.contains(*p)).map(grab_at)) {
            ctx.set_cursor_icon(match e {
                [true, true, _, _] | [_, _, true, true] => egui::CursorIcon::ResizeNwSe,
                [true, _, _, true] | [_, true, true, _] => egui::CursorIcon::ResizeNeSw,
                [true, _, _, _] | [_, _, true, _] => egui::CursorIcon::ResizeHorizontal,
                _ => egui::CursorIcon::ResizeVertical,
            });
        }
        let Some(r) = self.pixels(size) else {
            // nothing drawn yet: how to draw it
            let at = resp.rect.center_top() + egui::vec2(0.0, 40.0);
            let galley = painter.layout_no_wrap(t("Drag on the image to draw the region").to_string(), egui::FontId::proportional(13.0), egui::Color32::BLACK);
            let tag = egui::Rect::from_center_size(at, galley.size() + egui::vec2(16.0, 8.0));
            painter.rect_filled(tag, 4.0, COLOUR);
            painter.galley(tag.min + egui::vec2(8.0, 4.0), galley, egui::Color32::BLACK);
            return;
        };
        let scr = egui::Rect::from_two_pos(to_scr([r[0], r[1]]), to_scr([r[2], r[3]]));
        // around it, the image not computed: darkened
        let v = resp.rect;
        let shade = egui::Color32::from_black_alpha(140);
        for band in [
            egui::Rect::from_min_max(v.min, egui::pos2(v.max.x, scr.top())),
            egui::Rect::from_min_max(egui::pos2(v.min.x, scr.bottom()), v.max),
            egui::Rect::from_min_max(egui::pos2(v.min.x, scr.top()), egui::pos2(scr.left(), scr.bottom())),
            egui::Rect::from_min_max(egui::pos2(scr.right(), scr.top()), egui::pos2(v.max.x, scr.bottom())),
        ] {
            let b = band.intersect(v);
            if b.is_positive() {
                painter.rect_filled(b, 0.0, shade);
            }
        }
        // the frame, its corners, the tag with its size
        painter.rect_stroke(scr, 0.0, egui::Stroke::new(1.5, COLOUR), egui::StrokeKind::Outside);
        for c in [scr.left_top(), scr.right_top(), scr.left_bottom(), scr.right_bottom()] {
            painter.rect_filled(egui::Rect::from_center_size(c, egui::vec2(7.0, 7.0)), 1.0, COLOUR);
        }
        // what it spares: the share of the image still computed
        let share = ((r[2] - r[0]) * (r[3] - r[1]) / (w * h) * 100.0).round().max(1.0) as u32;
        let text = fill(t("Region {}×{} · {} % of the image computed"), &[&((r[2] - r[0]).round() as u32), &((r[3] - r[1]).round() as u32), &share]);
        let galley = painter.layout_no_wrap(text, egui::FontId::proportional(12.0), egui::Color32::BLACK);
        let tag = egui::Rect::from_min_size(scr.left_top() - egui::vec2(0.0, galley.size().y + 6.0), galley.size() + egui::vec2(10.0, 6.0));
        painter.rect_filled(tag, 3.0, COLOUR);
        painter.galley(tag.min + egui::vec2(5.0, 3.0), galley, egui::Color32::BLACK);
    }

}

/// `v` between `lo` and `hi`, never a panic: when `hi` is below `lo`, `lo` wins.
fn safe_clamp(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_nan() {
        return lo;
    }
    v.min(hi).max(lo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_core::TileCoord;

    #[test]
    fn only_the_tiles_the_region_touches_are_computed() {
        let mut r = Region::default();
        let all: Vec<TileCoord> = (0..4).flat_map(|ty| (0..4).map(move |tx| TileCoord { tx, ty })).collect();
        r.rect = Some([300.0 / 1024.0, 10.0 / 1024.0, 520.0 / 1024.0, 200.0 / 1024.0]);
        assert_eq!(r.keep_tiles(all.clone(), (1024, 1024), 0).len(), 16, "off: the whole image");
        r.toggle();
        let kept = r.keep_tiles(all.clone(), (1024, 1024), 0);
        assert_eq!(kept, vec![TileCoord { tx: 1, ty: 0 }, TileCoord { tx: 2, ty: 0 }]);
        // half resolution: a tile covers 512 pixels of the image
        let kept = r.keep_tiles(all, (1024, 1024), 1);
        assert_eq!(kept, vec![TileCoord { tx: 0, ty: 0 }, TileCoord { tx: 1, ty: 0 }]);
    }

    #[test]
    fn the_region_is_drawn_by_hand_and_follows_the_image() {
        let mut r = Region::default();
        r.toggle();
        assert!(r.on && r.rect.is_none(), "drawn by the user, no rectangle of its own");
        assert_eq!(r.active((2000, 1000)), None, "nothing drawn: the whole image");
        r.rect = Some([0.25, 0.25, 0.75, 0.75]);
        assert_eq!(r.active((2000, 1000)), Some([500.0, 250.0, 1500.0, 750.0]));
        assert_eq!(r.active((4000, 2000)), Some([1000.0, 500.0, 3000.0, 1500.0]), "follows the image viewed");
        r.toggle();
        assert_eq!(r.active((2000, 1000)), None);
        assert!(r.rect.is_some(), "kept for the next time");
    }

    #[test]
    fn clamps_never_panic() {
        assert_eq!(safe_clamp(5.0, 0.0, -0.25), 0.0);
        assert_eq!(safe_clamp(f32::NAN, 1.0, 2.0), 1.0);
        assert_eq!(safe_clamp(1.5, 1.0, 2.0), 1.5);
    }
}
