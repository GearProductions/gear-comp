//! The layer panel of a PSD Read: folders that open and close, an
//! eye per layer and folder (Alt+click: this one alone), the layer's and its mask's thumbnails
//! (a click on the mask turns it off or on), clipped layers, blend mode and opacity.
//!
//! Thumbnails are read from the file in the background, one layer after another, once per file.

use crate::i18n::{fill, t, t_dyn};
use adam_engine::psd::{self, LayerInfo, PsdView, Thumb};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

const ROW: f32 = 36.0;
const THUMB: f32 = 30.0;

/// Thumbnails of one file, filled by a background thread.
#[derive(Default)]
struct Job {
    items: Mutex<HashMap<u32, (Option<Thumb>, Option<Thumb>)>>,
    done: Mutex<Option<Result<(), String>>>,
}

struct Entry {
    stamp: String,
    job: Arc<Job>,
    tex: HashMap<(u32, bool), egui::TextureHandle>,
}

fn cache() -> &'static Mutex<HashMap<String, Entry>> {
    static C: OnceLock<Mutex<HashMap<String, Entry>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// Size and date of a file: its thumbnails are read again when it changes.
fn stamp(path: &str) -> String {
    std::fs::metadata(path).map(|m| format!("{}|{:?}", m.len(), m.modified().ok())).unwrap_or_default()
}

/// The texture of layer `id`'s thumbnail (`mask`: its mask's), started or uploaded as needed.
fn thumb(ctx: &egui::Context, path: &str, id: u32, mask: bool) -> Option<egui::TextureHandle> {
    let mut c = cache().lock().ok()?;
    let st = stamp(path);
    if c.get(path).is_none_or(|e| e.stamp != st) {
        let job = Arc::new(Job::default());
        let (j, p, ctx2) = (job.clone(), path.to_string(), ctx.clone());
        std::thread::Builder::new()
            .name("psd-thumbs".into())
            .spawn(move || {
                let r = psd::thumbnails(std::path::Path::new(&p), 64, |id, pic, m| {
                    if let Ok(mut items) = j.items.lock() {
                        items.insert(id, (pic, m));
                    }
                    ctx2.request_repaint();
                    true
                });
                if let Ok(mut d) = j.done.lock() {
                    *d = Some(r.map_err(|e| e.to_string()));
                }
                ctx2.request_repaint();
            })
            .ok()?;
        c.insert(path.to_string(), Entry { stamp: st, job, tex: HashMap::new() });
    }
    let e = c.get_mut(path)?;
    if let Some(t) = e.tex.get(&(id, mask)) {
        return Some(t.clone());
    }
    let items = e.job.items.lock().ok()?;
    let (pic, m) = items.get(&id)?;
    let th = if mask { m.as_ref() } else { pic.as_ref() }?;
    let img = egui::ColorImage::from_rgba_unmultiplied([th.width as usize, th.height as usize], &th.rgba);
    let tex = ctx.load_texture(format!("psd-thumb-{path}-{id}-{mask}"), img, egui::TextureOptions::LINEAR);
    drop(items);
    e.tex.insert((id, mask), tex.clone());
    Some(tex)
}

/// The thumbnails of `path` leave memory (their textures with them); read again if the panel
/// shows again.
pub fn forget(path: &str) {
    if let Ok(mut c) = cache().lock() {
        c.remove(path);
    }
}

/// (thumbnails read, finished, error) for the panel's status line.
fn progress(path: &str) -> Option<(usize, bool, Option<String>)> {
    let c = cache().lock().ok()?;
    let e = c.get(path)?;
    let n = e.job.items.lock().ok()?.len();
    let done = e.job.done.lock().ok()?.clone();
    Some((n, done.is_some(), done.and_then(|d| d.err())))
}

/// An eye, open (shown) or closed (a line).
fn paint_eye(p: &egui::Painter, c: egui::Pos2, on: bool, col: egui::Color32) {
    let stroke = egui::Stroke::new(1.3, col);
    if on {
        p.add(egui::Shape::ellipse_stroke(c, egui::vec2(7.0, 4.2), stroke));
        p.circle_filled(c, 2.2, col);
    } else {
        p.line_segment([c + egui::vec2(-6.0, 0.0), c + egui::vec2(6.0, 0.0)], egui::Stroke::new(1.0, col.gamma_multiply(0.5)));
    }
}

/// A folder icon in `r`.
fn paint_folder(p: &egui::Painter, r: egui::Rect, col: egui::Color32) {
    let body = egui::Rect::from_min_max(r.left_top() + egui::vec2(2.0, 8.0), r.right_bottom() - egui::vec2(2.0, 6.0));
    let tab = egui::Rect::from_min_size(body.left_top() - egui::vec2(0.0, 3.0), egui::vec2(body.width() * 0.4, 4.0));
    p.rect_filled(tab, 1.0, col);
    p.rect_filled(body, 2.0, col);
}

/// The thumbnail `tex` fitted in `r`, or a placeholder while it is read.
fn paint_thumb(p: &egui::Painter, r: egui::Rect, tex: Option<egui::TextureHandle>, dim: f32) {
    p.rect_filled(r, 2.0, egui::Color32::from_gray(45));
    if let Some(t) = tex {
        let s = t.size_vec2();
        let k = (r.width() / s.x).min(r.height() / s.y);
        let fit = egui::Rect::from_center_size(r.center(), s * k);
        p.image(t.id(), fit, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE.gamma_multiply(dim));
    }
}

/// The view with layer `k` of `list` alone shown (with the folders it is in; a folder keeps its
/// layers as they are), or back to the file's visibility when it already is.
fn solo(list: &[LayerInfo], view: &PsdView, k: usize) -> PsdView {
    let mut keep = vec![false; list.len()];
    keep[k] = true;
    let mut d = list[k].depth;
    for j in (0..k).rev() {
        if list[j].folder && list[j].depth < d {
            keep[j] = true;
            d = list[j].depth;
        }
    }
    let inside = |j: usize| list[k].folder && j > k && (k + 1..=j).all(|m| list[m].depth > list[k].depth);
    let already = list.iter().enumerate().filter(|(j, _)| !inside(*j)).all(|(j, l)| view.is_shown(l) == keep[j]);
    let mut v = PsdView { masks: view.masks.clone(), ..Default::default() };
    if already {
        return v;
    }
    for (j, l) in list.iter().enumerate() {
        if inside(j) {
            v.shown.extend(view.shown.iter().find(|x| x.0 == l.id));
        } else {
            v.shown.push((l.id, keep[j]));
        }
    }
    v
}

/// The panel; returns the new view when the user changed it.
pub fn show(ui: &mut egui::Ui, node: usize, path: &str, list: &[LayerInfo], view: &PsdView) -> Option<PsdView> {
    let mut out = None;
    let ctx = ui.ctx().clone();
    match progress(path) {
        Some((n, false, _)) => {
            ui.weak(fill(t("Thumbnails: {} / {}"), &[&n, &list.len()]));
        }
        Some((_, true, Some(e))) => {
            ui.weak(fill(t("Thumbnails: {}"), &[&e]));
        }
        _ => {}
    }
    let open_id = |l: &LayerInfo| egui::Id::new(("psd_open", node, l.id));
    let alt = ui.input(|i| i.modifiers.alt);
    let text = ui.visuals().text_color();
    // depth of the closed folder the next rows are in, and of the hidden one
    let (mut closed_in, mut hidden_in): (Option<usize>, Option<usize>) = (None, None);
    for (k, l) in list.iter().enumerate() {
        if closed_in.is_some_and(|d| l.depth <= d) {
            closed_in = None;
        }
        if hidden_in.is_some_and(|d| l.depth <= d) {
            hidden_in = None;
        }
        let on = view.is_shown(l);
        let open = l.folder && ui.data(|d| d.get_temp::<bool>(open_id(l))).unwrap_or(l.open);
        if closed_in.is_none() {
            let dim = if hidden_in.is_some() || !on { 0.45 } else { 1.0 };
            let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), ROW), egui::Sense::hover());
            let p = ui.painter_at(rect);
            if ui.rect_contains_pointer(rect) {
                p.rect_filled(rect, 3.0, ui.visuals().widgets.hovered.weak_bg_fill);
            }
            // eye
            let eye = egui::Rect::from_min_size(rect.min, egui::vec2(24.0, ROW));
            let er = ui.interact(eye, ui.id().with(("psd_eye", node, l.id)), egui::Sense::click());
            paint_eye(&p, eye.center(), on, text);
            if er.clicked() {
                out = Some(if alt { solo(list, view, k) } else { view.clone().with_shown(l.id, !on) });
            }
            er.on_hover_text(t("Shows or hides (Alt+click: this one alone)"));
            let mut x = eye.right() + 4.0 + l.depth as f32 * 14.0;
            // folder arrow
            if l.folder {
                let ar = egui::Rect::from_min_size(egui::pos2(x, rect.top()), egui::vec2(14.0, ROW));
                let resp = ui.interact(ar, ui.id().with(("psd_arrow", node, l.id)), egui::Sense::click());
                let c = ar.center();
                let tri = if open {
                    vec![c + egui::vec2(-4.0, -2.0), c + egui::vec2(4.0, -2.0), c + egui::vec2(0.0, 3.0)]
                } else {
                    vec![c + egui::vec2(-2.0, -4.0), c + egui::vec2(3.0, 0.0), c + egui::vec2(-2.0, 4.0)]
                };
                p.add(egui::Shape::convex_polygon(tri, text.gamma_multiply(0.8), egui::Stroke::NONE));
                if resp.clicked() {
                    ui.data_mut(|d| d.insert_temp(open_id(l), !open));
                }
            } else if l.clipped {
                // clipped to the layer below: a bent arrow
                let c = egui::pos2(x + 7.0, rect.center().y);
                let s = egui::Stroke::new(1.2, text.gamma_multiply(0.7));
                p.line_segment([c + egui::vec2(-3.0, -6.0), c + egui::vec2(-3.0, 3.0)], s);
                p.line_segment([c + egui::vec2(-3.0, 3.0), c + egui::vec2(3.0, 3.0)], s);
                p.line_segment([c + egui::vec2(1.0, 1.0), c + egui::vec2(3.0, 3.0)], s);
                p.line_segment([c + egui::vec2(1.0, 5.0), c + egui::vec2(3.0, 3.0)], s);
            }
            x += 16.0;
            // layer thumbnail, or folder
            let tr = egui::Rect::from_min_size(egui::pos2(x, rect.center().y - THUMB / 2.0), egui::vec2(THUMB * 1.4, THUMB));
            if l.folder {
                paint_folder(&p, tr.shrink2(egui::vec2(10.0, 2.0)), egui::Color32::from_rgb(200, 170, 90).gamma_multiply(dim));
            } else {
                paint_thumb(&p, tr, if l.rendered { thumb(&ctx, path, l.id, false) } else { None }, dim);
            }
            x = tr.right() + 4.0;
            // mask thumbnail: a click turns it off or on
            if let Some(_) = l.mask {
                let mr = egui::Rect::from_min_size(egui::pos2(x, tr.top()), tr.size());
                let mon = view.mask_on(l);
                paint_thumb(&p, mr, thumb(&ctx, path, l.id, true), dim);
                if !mon {
                    let s = egui::Stroke::new(2.0, egui::Color32::from_rgb(220, 60, 60));
                    p.line_segment([mr.left_top(), mr.right_bottom()], s);
                    p.line_segment([mr.right_top(), mr.left_bottom()], s);
                }
                let resp = ui.interact(mr, ui.id().with(("psd_mask", node, l.id)), egui::Sense::click());
                if resp.clicked() {
                    out = Some(view.clone().with_mask(l.id, !mon));
                }
                resp.on_hover_text(if mon { t("Layer mask: click to turn it off") } else { t("Layer mask turned off: click to turn it on") });
                x = mr.right() + 4.0;
            }
            x += 4.0;
            // name, then blend mode and opacity when not the default
            let mut info = Vec::new();
            let normal = if l.folder { &l.blend == b"pass" } else { &l.blend == b"norm" };
            if !normal {
                info.push(t_dyn(psd::blend_name(&l.blend)));
            }
            if l.opacity < 255 {
                info.push(fill(t("opacity {} %"), &[&((l.opacity as f32 / 2.55).round() as i32)]));
            }
            if l.fill < 255 {
                info.push(fill(t("fill {} %"), &[&((l.fill as f32 / 2.55).round() as i32)]));
            }
            if !l.rendered {
                info.push(t("not rendered").to_string());
            }
            let name_col = text.gamma_multiply(dim);
            let font = egui::TextStyle::Body.resolve(ui.style());
            let small = egui::TextStyle::Small.resolve(ui.style());
            let y = if info.is_empty() { rect.center().y } else { rect.center().y - 7.0 };
            let galley = ui.painter().layout(l.name.clone(), font, name_col, (rect.right() - x - 4.0).max(10.0));
            let name_pos = egui::pos2(x, y - galley.size().y / 2.0);
            if l.folder {
                // bold: drawn twice, a hair apart
                p.galley(name_pos + egui::vec2(0.4, 0.0), galley.clone(), name_col);
            }
            p.galley(name_pos, galley, name_col);
            if !info.is_empty() {
                p.text(egui::pos2(x, rect.center().y + 8.0), egui::Align2::LEFT_CENTER, info.join(" · "), small, text.gamma_multiply(0.55 * dim));
            }
        }
        if l.folder && !open && closed_in.is_none() {
            closed_in = Some(l.depth);
        }
        if l.folder && !on && hidden_in.is_none() {
            hidden_in = Some(l.depth);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l(id: u32, depth: usize, folder: bool) -> LayerInfo {
        LayerInfo {
            id,
            name: format!("L{id}"),
            depth,
            folder,
            open: true,
            visible: true,
            rendered: true,
            blend: *b"norm",
            opacity: 255,
            fill: 255,
            clipped: false,
            mask: None,
            mask_density: None,
            mask_feather: None,
            vector_mask_density: None,
            vector_mask_feather: None,
            adjustment: None,
            drop_shadow: None,
            color_overlay: None,
            color: 0,
            vector_mask: None,
            lock: 0,
        }
    }

    #[test]
    fn alt_click_shows_one_layer_alone_then_restores() {
        // Group(1) { A(2), B(3) }, C(4)
        let list = vec![l(1, 0, true), l(2, 1, false), l(3, 1, false), l(4, 0, false)];
        let v = solo(&list, &PsdView::default(), 2);
        let shown: Vec<bool> = list.iter().map(|x| v.is_shown(x)).collect();
        assert_eq!(shown, vec![true, false, true, false], "B and its folder");
        let back = solo(&list, &v, 2);
        assert!(back.shown.is_empty(), "again: as in the file");
        // a folder alone keeps its layers as they are
        let v = solo(&list, &PsdView::default(), 0);
        let shown: Vec<bool> = list.iter().map(|x| v.is_shown(x)).collect();
        assert_eq!(shown, vec![true, true, true, false]);
    }
}
