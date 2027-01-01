//! The Gear icons (`assets/icons/gear-icons.json`, from the interface mock-ups), embedded and
//! drawn with egui's painter in the theme's colours: rounded strokes, the playback ones filled.
//! Each icon is flattened once into polylines in its viewBox units, then scaled to the box.

use eframe::egui::{self, Color32, Pos2, Rect, Shape, Stroke};
use std::collections::HashMap;
use std::sync::OnceLock;

const SET: &str = include_str!("../assets/icons/gear-icons.json");

/// One drawn piece: a polyline, stroked and/or filled.
struct Part {
    pts: Vec<Pos2>,
    closed: bool,
    /// Stroke width (viewBox units) and opacity.
    stroke: Option<(f32, f32)>,
    fill: bool,
    /// Dashes (on, off), viewBox units.
    dash: Option<(f32, f32)>,
}

struct Icon {
    vb: Rect,
    parts: Vec<Part>,
    /// A rounded square in the accent under the strokes (the app logos): (rect, radius).
    badge: Option<(Rect, f32)>,
}

fn set() -> &'static HashMap<String, Icon> {
    static SET_PARSED: OnceLock<HashMap<String, Icon>> = OnceLock::new();
    SET_PARSED.get_or_init(|| {
        let v: serde_json::Value = serde_json::from_str(SET).unwrap_or_default();
        let mut out = HashMap::new();
        if let Some(icons) = v["icons"].as_object() {
            for (name, i) in icons {
                if let Some(icon) = parse_icon(i) {
                    out.insert(name.clone(), icon);
                }
            }
        }
        out
    })
}

fn parse_icon(i: &serde_json::Value) -> Option<Icon> {
    let vb: Vec<f32> = i["viewBox"].as_str()?.split_whitespace().filter_map(|s| s.parse().ok()).collect();
    if vb.len() != 4 {
        return None;
    }
    let vb = Rect::from_min_size(egui::pos2(vb[0], vb[1]), egui::vec2(vb[2], vb[3]));
    let stroke = i["stroke"].as_f64().map(|w| (w as f32, 1.0));
    let fill = i["fill"].as_bool().unwrap_or(false);
    let mut parts = Vec::new();
    if let Some(d) = i["d"].as_str().filter(|d| !d.trim().is_empty()) {
        add_path(&mut parts, d, stroke, fill, None);
    }
    let mut badge = None;
    if let Some(extra) = i["extra_svg"].as_str() {
        // a <g fill="currentColor"> fills what it holds
        let group_fill = extra.contains("<g fill=\"currentColor\"");
        for tag in extra.split('<').skip(1) {
            let kind = tag.split(|c: char| c.is_whitespace() || c == '>' || c == '/').next().unwrap_or("");
            let num = |n: &str| attr(tag, n).and_then(|v| v.parse::<f32>().ok());
            let filled = group_fill || attr(tag, "fill") == Some("currentColor");
            let stroked = attr(tag, "stroke") == Some("currentColor");
            let st = stroked.then(|| (num("stroke-width").or(stroke.map(|s| s.0)).unwrap_or(1.4), num("stroke-opacity").unwrap_or(1.0)));
            let dash = attr(tag, "stroke-dasharray").and_then(|v| {
                let d: Vec<f32> = v.split(|c: char| c == ' ' || c == ',').filter_map(|s| s.parse().ok()).collect();
                (d.len() == 2).then(|| (d[0], d[1]))
            });
            match kind {
                "circle" => {
                    let (Some(cx), Some(cy), Some(r)) = (num("cx"), num("cy"), num("r")) else { continue };
                    let pts = (0..32).map(|k| {
                        let a = k as f32 / 32.0 * std::f32::consts::TAU;
                        egui::pos2(cx + r * a.cos(), cy + r * a.sin())
                    });
                    parts.push(Part { pts: pts.collect(), closed: true, stroke: st, fill: filled, dash });
                }
                "path" => {
                    if let Some(d) = attr(tag, "d") {
                        add_path(&mut parts, d, st, filled, dash);
                    }
                }
                "rect" => {
                    let (Some(x), Some(y), Some(w), Some(h)) = (num("x"), num("y"), num("width"), num("height")) else { continue };
                    // the logos' square, in the accent
                    if attr(tag, "fill").is_some_and(|f| f.contains("--accent")) {
                        badge = Some((Rect::from_min_size(egui::pos2(x, y), egui::vec2(w, h)), num("rx").unwrap_or(0.0)));
                    }
                }
                _ => {}
            }
        }
    }
    Some(Icon { vb, parts, badge })
}

/// The value of attribute `name` in an SVG tag.
fn attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let key = format!(" {name}=\"");
    let at = tag.find(&key)? + key.len();
    let end = tag[at..].find('"')?;
    Some(&tag[at..at + end])
}

/// An SVG path flattened into polylines, one per subpath.
fn add_path(parts: &mut Vec<Part>, d: &str, stroke: Option<(f32, f32)>, fill: bool, dash: Option<(f32, f32)>) {
    let Ok(path) = kurbo::BezPath::from_svg(d) else {
        return;
    };
    let mut cur: Vec<Pos2> = Vec::new();
    let flush = |cur: &mut Vec<Pos2>, closed: bool, parts: &mut Vec<Part>| {
        if cur.len() > 1 {
            parts.push(Part { pts: std::mem::take(cur), closed, stroke, fill, dash });
        }
        cur.clear();
    };
    kurbo::flatten(path, 0.02, |el| match el {
        kurbo::PathEl::MoveTo(p) => {
            flush(&mut cur, false, parts);
            cur.push(egui::pos2(p.x as f32, p.y as f32));
        }
        kurbo::PathEl::LineTo(p) => cur.push(egui::pos2(p.x as f32, p.y as f32)),
        kurbo::PathEl::ClosePath => flush(&mut cur, true, parts),
        _ => {}
    });
    flush(&mut cur, false, parts);
}

/// Select the gear for the menu background and pixel density: white on a dark menu,
/// charcoal on a light one, its working part in the same mint colour on both.
pub fn app_logo(ui: &mut egui::Ui, height: f32) -> Rect {
    let big = height * ui.ctx().pixels_per_point() > 24.0;
    let look = crate::gear_theme::look();
    let id = egui::Id::new(("adam_app_logo", big, look.dark));
    let tex = ui.ctx().data(|d| d.get_temp::<egui::TextureHandle>(id)).or_else(|| {
        let bytes: &[u8] = match (look.dark, big) {
            (true, false) => include_bytes!("../assets/logo_24.png"),
            (true, true) => include_bytes!("../assets/logo_48.png"),
            (false, false) => include_bytes!("../assets/logo_light_24.png"),
            (false, true) => include_bytes!("../assets/logo_light_48.png"),
        };
        let mut r = png::Decoder::new(std::io::Cursor::new(bytes)).read_info().ok()?;
        let mut buf = vec![0; r.output_buffer_size()?];
        let info = r.next_frame(&mut buf).ok()?;
        if info.color_type != png::ColorType::Rgba {
            return None;
        }
        let rgba = &buf[..info.buffer_size()];
        let img = egui::ColorImage::from_rgba_unmultiplied([info.width as usize, info.height as usize], rgba);
        let t = ui.ctx().load_texture("adam_app_logo", img, egui::TextureOptions::LINEAR);
        ui.ctx().data_mut(|d| d.insert_temp(id, t.clone()));
        Some(t)
    });
    if let Some(t) = tex {
        let s = t.size_vec2();
        let (rect, _) = ui.allocate_exact_size(egui::vec2(height * s.x / s.y, height), egui::Sense::hover());
        ui.painter().image(t.id(), rect, Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)), Color32::WHITE);
        return rect;
    }
    Rect::NOTHING
}

/// The icon `name` drawn in `rect` (kept square, centred) in `color`; `badge` colours the logos'
/// square (the strokes on it then take `color`). Unknown name: nothing drawn.
pub fn paint(painter: &egui::Painter, rect: Rect, name: &str, color: Color32, badge: Color32) {
    let Some(icon) = set().get(name) else {
        return;
    };
    let s = (rect.width() / icon.vb.width()).min(rect.height() / icon.vb.height());
    let o = rect.center() - icon.vb.center().to_vec2() * s;
    let map = |p: Pos2| egui::pos2(o.x + p.x * s, o.y + p.y * s);
    if let Some((r, rx)) = icon.badge {
        painter.rect_filled(Rect::from_min_max(map(r.min), map(r.max)), rx * s, badge);
    }
    for part in &icon.parts {
        let pts: Vec<Pos2> = part.pts.iter().map(|p| map(*p)).collect();
        if part.fill && part.pts.len() > 2 {
            painter.add(fill_polygon(&pts, color));
        }
        if let Some((w, a)) = part.stroke {
            let st = Stroke::new(w * s, color.gamma_multiply(a));
            match part.dash {
                Some((on, off)) => {
                    let mut line = pts.clone();
                    if part.closed {
                        line.push(pts[0]);
                    }
                    painter.extend(Shape::dashed_line(&line, st, on * s, off * s));
                }
                None if part.closed => {
                    painter.add(Shape::closed_line(pts, st));
                }
                None => {
                    painter.add(Shape::line(pts, st));
                    // round caps, as in the mock-ups
                    for p in [part.pts[0], part.pts[part.pts.len() - 1]] {
                        painter.circle_filled(map(p), w * s * 0.5, st.color);
                    }
                }
            }
        }
    }
}

/// A filled polygon, convex or not (ear clipping: the icons' outlines are small and simple).
fn fill_polygon(pts: &[Pos2], color: Color32) -> Shape {
    let mut idx: Vec<usize> = (0..pts.len()).collect();
    // drop a closing point equal to the first
    if pts.len() > 3 && pts[0].distance(pts[pts.len() - 1]) < 1e-3 {
        idx.pop();
    }
    let area: f32 = idx.iter().enumerate().map(|(k, &i)| {
        let j = idx[(k + 1) % idx.len()];
        pts[i].x * pts[j].y - pts[j].x * pts[i].y
    }).sum();
    let ccw = area > 0.0;
    let cross = |a: Pos2, b: Pos2, c: Pos2| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let mut mesh = egui::Mesh::default();
    for p in pts {
        mesh.colored_vertex(*p, color);
    }
    let mut guard = 0;
    while idx.len() > 3 && guard < 10_000 {
        guard += 1;
        let n = idx.len();
        let mut cut = None;
        for k in 0..n {
            let (a, b, c) = (idx[(k + n - 1) % n], idx[k], idx[(k + 1) % n]);
            let turn = cross(pts[a], pts[b], pts[c]);
            if (turn > 0.0) != ccw || turn.abs() < 1e-6 {
                continue;
            }
            let inside = idx.iter().any(|&q| {
                q != a && q != b && q != c && {
                    let (d1, d2, d3) = (cross(pts[a], pts[b], pts[q]), cross(pts[b], pts[c], pts[q]), cross(pts[c], pts[a], pts[q]));
                    if ccw { d1 > 0.0 && d2 > 0.0 && d3 > 0.0 } else { d1 < 0.0 && d2 < 0.0 && d3 < 0.0 }
                }
            });
            if !inside {
                cut = Some(k);
                break;
            }
        }
        let Some(k) = cut else { break };
        let n = idx.len();
        mesh.add_triangle(idx[(k + n - 1) % n] as u32, idx[k] as u32, idx[(k + 1) % n] as u32);
        idx.remove(k);
    }
    if idx.len() == 3 {
        mesh.add_triangle(idx[0] as u32, idx[1] as u32, idx[2] as u32);
    }
    Shape::mesh(mesh)
}

/// A small icon button (`size` points square): `ink_muted`, `ink` with a soft pill on hover.
pub fn button(ui: &mut egui::Ui, name: &str, size: f32, tip: &str) -> egui::Response {
    button_ex(ui, name, size, tip, true, false)
}

/// An icon button that may be greyed (`enabled` false: nothing to go to) or on (`on`: an accent
/// pill, the icon in `on_accent`, like the active option of a group).
pub fn button_ex(ui: &mut egui::Ui, name: &str, size: f32, tip: &str, enabled: bool, on: bool) -> egui::Response {
    let pal = crate::gear_theme::look().pal;
    let sense = if enabled { egui::Sense::click() } else { egui::Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(size + 8.0, size + 8.0), sense);
    if on {
        ui.painter().rect_filled(rect, egui::CornerRadius::same(255), pal.accent);
    } else if enabled && resp.hovered() {
        ui.painter().rect_filled(rect, egui::CornerRadius::same(255), pal.hover);
    }
    let col = match (enabled, on, resp.hovered()) {
        (_, true, _) => pal.on_accent,
        (false, _, _) => pal.ink_muted.gamma_multiply(0.45),
        (true, _, true) => pal.ink,
        _ => pal.ink_muted,
    };
    paint(ui.painter(), Rect::from_center_size(rect.center(), egui::vec2(size, size)), name, col, pal.accent);
    if tip.is_empty() { resp } else { resp.on_hover_text(tip) }
}

#[cfg(test)]
mod tests {
    use super::egui;

    #[test]
    fn every_icon_of_the_set_is_read() {
        let set = super::set();
        assert!(set.len() >= 69, "{}", set.len());
        for (name, icon) in set {
            assert!(!icon.parts.is_empty() || icon.badge.is_some(), "{name}");
        }
        for name in ["grip", "detacher", "agrandir", "fermer", "lecture", "pause", "logo-adam", "theme", "assistant"] {
            assert!(set.contains_key(name), "{name}");
        }
    }

    #[test]
    fn a_star_is_filled_whole() {
        // the assistant's sparkle: non-convex, 8 points → 6 triangles
        let pts: Vec<egui::Pos2> = [(10.0, 7.0), (10.7, 9.0), (12.7, 9.7), (10.7, 10.4), (10.0, 12.4), (9.3, 10.4), (7.3, 9.7), (9.3, 9.0)].iter().map(|&(x, y)| egui::pos2(x, y)).collect();
        let egui::Shape::Mesh(m) = super::fill_polygon(&pts, egui::Color32::WHITE) else { panic!() };
        assert_eq!(m.indices.len(), 6 * 3);
    }
}
