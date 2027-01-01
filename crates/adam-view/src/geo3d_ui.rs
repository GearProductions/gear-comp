//! 3D nodes: panels (Camera with its USD / .chan / EXR metadata import, Card, Scene, Render3D) and the
//! outline of the cards drawn over a viewed Render3D.

use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};
use crate::view3d_tools::{HandleMode, Ortho, View3dSettings};
use crate::{knob, knob_dec};
use adam_engine::geo3d::{self, ROT_ORDERS};
use adam_engine::{AxisParams, CameraParams, CardParams, NodeKind, ProjectParams, ReadGeoParams, Render3DParams};
use eframe::egui::{self, Color32, Stroke};

/// Panel state of the Camera import (cameras found in the chosen USD file).
#[derive(Default)]
pub struct Geo3dEdit {
    usd: String,
    cameras: Vec<String>,
    range: (i32, i32),
    pub(crate) message: String,
    /// ReadGeo: meshes of each USD file (listed once per session), search text of the outliner.
    meshes: std::collections::HashMap<String, Result<std::sync::Arc<geo3d::MeshList>, String>>,
    filter: String,
    /// Unfolded groups of the outliner, and the files already shown (first level unfolded once).
    expanded: std::collections::HashSet<String>,
    outline_init: std::collections::HashSet<String>,
    /// "from the render" asked (handled by the app, which sees the graph), and the USD
    /// scenes found when there are several: (scene, Reads that come from it).
    pub(crate) from_render: bool,
    pub(crate) usd_choices: Vec<(String, String)>,
    /// Camera "From EXR…" asked (handled by the app, which sees the graph); the Reads whose EXR
    /// carries a camera when there are several (id, name); the one chosen (None: a file on disk).
    pub(crate) from_exr: bool,
    pub(crate) exr_choices: Vec<(usize, String)>,
    pub(crate) exr_pick: Option<Option<usize>>,
    /// A prim picked in the 3D view: to show in the outliner (groups unfolded, scrolled to),
    /// then kept lit.
    pub(crate) reveal: Option<String>,
    lit: Option<String>,
}

/// "⤓ from the render" button.
fn from_render_ui(ui: &mut egui::Ui, ed: &mut Geo3dEdit) {
    if crate::guide_ui::button(ui, "⤓ from the render").on_hover_text(t("The USD scene the render comes from (husk:usd_file metadata): the render connected first, else the Reads of the graph.")).clicked() {
        ed.from_render = true;
    }
}

/// The list to choose from when the renders of the graph come from several USD scenes:
/// the scene chosen.
fn usd_choice_list(ui: &mut egui::Ui, ed: &mut Geo3dEdit) -> Option<String> {
    if ed.usd_choices.is_empty() {
        return None;
    }
    let mut chosen = None;
    crate::guide_ui::label(ui, "USD scenes of the renders:");
    for (usd, reads) in &ed.usd_choices {
        let name = std::path::Path::new(usd).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| usd.clone());
        if ui.button(&name).on_hover_text(format!("{usd}\n{reads}")).clicked() {
            chosen = Some(usd.clone());
        }
    }
    if chosen.is_some() {
        ed.usd_choices.clear();
    }
    chosen
}

/// The list to choose from when several Reads of the graph show a render with a camera.
fn exr_choice_list(ui: &mut egui::Ui, ed: &mut Geo3dEdit) {
    if ed.exr_choices.is_empty() {
        return;
    }
    crate::guide_ui::label(ui, "Renders with a camera:");
    ui.horizontal_wrapped(|ui| {
        for (id, name) in &ed.exr_choices {
            if ui.button(name).clicked() {
                ed.exr_pick = Some(Some(*id));
            }
        }
        if ui.button(t("Other EXR file…")).clicked() {
            ed.exr_pick = Some(None);
        }
    });
    if ed.exr_pick.is_some() {
        ed.exr_choices.clear();
    }
}
/// One line for a camera made from EXR metadata: frames found, skipped, where the focal length
/// came from.
pub fn exr_camera_line(r: &adam_engine::exr_camera::ExrCameraReport) -> String {
    use adam_engine::exr_camera as x;
    let name = |k: &str| match k {
        x::METADATA => t("metadata"),
        x::PROJECTION => t("derived from the projection"),
        x::FIELD_OF_VIEW => t("derived from the field of view"),
        x::SETTINGS => t("the Camera's setting"),
        _ => t("unknown"),
    };
    let focal = r
        .focal
        .iter()
        .map(|(k, n)| if r.focal.len() == 1 { name(k).to_string() } else { format!("{} ({n})", name(k)) })
        .collect::<Vec<_>>()
        .join(", ");
    let skipped = r.skipped.len() + r.unreadable.len();
    if skipped > 0 {
        fill(t("{} frames read from the EXR metadata, {} without a camera skipped; focal length: {}"), &[&r.frames, &skipped, &focal])
    } else {
        fill(t("{} frames read from the EXR metadata; focal length: {}"), &[&r.frames, &focal])
    }
}
/// The ReadGeo reads `path`: the proxies chosen when the scene has some (light to display),
/// else everything.
pub fn readgeo_set_usd(gp: &mut ReadGeoParams, ed: &mut Geo3dEdit, path: String) {
    match geo3d::usd_meshes(&path) {
        Ok(m) => {
            let root = Outline::build(&m.meshes, &m.proxy);
            let mut prims = Vec::new();
            root.proxy_selection("", &mut prims);
            if prims.iter().any(|p| p == "/") {
                prims.clear();
            }
            let n_px = root.proxies;
            ed.message = if n_px > 0 { fill(t("{} meshes, {} proxies chosen"), &[&m.meshes.len(), &n_px]) } else { fill(t("{} meshes"), &[&m.meshes.len()]) };
            gp.file = path.clone();
            gp.zup = m.zup;
            gp.prims = prims;
            gp.proxy_only = n_px > 0;
            ed.meshes.insert(path, Ok(m));
        }
        Err(e) => ed.message = e,
    }
}

/// The Camera takes its animation from the USD scene `path` (at once when it has one camera).
pub fn camera_set_usd(cp: &mut CameraParams, ed: &mut Geo3dEdit, path: String) {
    match geo3d::usd_cameras(&path) {
        Ok((cams, _, _)) if cams.is_empty() => {
            ed.message = fill(t("No camera in {}"), &[&path]);
        }
        Ok((cams, a, b)) => {
            ed.usd = path;
            ed.range = (a, b);
            // a single camera: read at once
            if cams.len() == 1 {
                read_usd(cp, ed, &cams[0]);
            } else {
                ed.message = fill(t("{} cameras: choose one"), &[&cams.len()]);
            }
            ed.cameras = cams;
        }
        Err(e) => ed.message = e,
    }
}

/// USD hierarchy of the meshes, for the outliner.
#[derive(Default)]
struct Outline {
    children: std::collections::BTreeMap<String, Outline>,
    /// Number of meshes at or below this prim, and of proxies among them.
    count: usize,
    proxies: usize,
    mesh: bool,
    proxy: bool,
}

impl Outline {
    fn build(paths: &[String], proxy: &[bool]) -> Outline {
        let mut root = Outline::default();
        for (i, p) in paths.iter().enumerate() {
            let px = proxy.get(i).copied().unwrap_or(false);
            let mut node = &mut root;
            node.count += 1;
            node.proxies += px as usize;
            for part in p.split('/').filter(|s| !s.is_empty()) {
                node = node.children.entry(part.to_string()).or_default();
                node.count += 1;
                node.proxies += px as usize;
            }
            node.mesh = true;
            node.proxy = px;
        }
        root
    }

    /// Shortest selection of all the proxies: whole groups when all their meshes are proxies.
    fn proxy_selection(&self, path: &str, out: &mut Vec<String>) {
        if self.proxies == 0 {
            return;
        }
        if self.proxies == self.count || (self.mesh && self.proxy) {
            out.push(if path.is_empty() { "/".into() } else { path.to_string() });
            return;
        }
        for (k, c) in &self.children {
            c.proxy_selection(&format!("{path}/{k}"), out);
        }
    }
}

/// The selection as a set: a prim is chosen when itself or one of its parents is in it
/// (empty list: everything).
struct Sel<'a> {
    all: bool,
    set: std::collections::HashSet<&'a str>,
}

impl<'a> Sel<'a> {
    fn new(prims: &'a [String]) -> Self {
        Sel { all: prims.is_empty() || prims.iter().any(|p| p == "/"), set: prims.iter().map(|s| s.as_str()).collect() }
    }

    fn has(&self, path: &str) -> bool {
        if self.all {
            return true;
        }
        let mut p = path;
        loop {
            if self.set.contains(p) {
                return true;
            }
            match p.rfind('/') {
                Some(i) if i > 0 => p = &p[..i],
                _ => return false,
            }
        }
    }

    /// Meshes chosen at or below `path`.
    fn below(&self, o: &Outline, path: &str) -> usize {
        if self.has(path) {
            return o.count;
        }
        o.children.iter().map(|(k, c)| self.below(c, &format!("{path}/{k}"))).sum::<usize>()
    }
}

#[cfg(test)]
fn chosen(prims: &[String], path: &str) -> bool {
    Sel::new(prims).has(path)
}

/// Meshes chosen at or below `path`.
fn chosen_below(o: &Outline, prims: &[String], path: &str) -> usize {
    Sel::new(prims).below(o, path)
}

/// Chooses `path` (and everything below it).
fn choose(prims: &mut Vec<String>, path: &str) {
    prims.retain(|p| !(p == path || p.starts_with(&format!("{path}/"))));
    prims.push(path.to_string());
}

/// Leaves out `path`: a chosen parent is replaced by its other branches.
fn leave_out(root: &Outline, prims: &mut Vec<String>, path: &str) {
    // "/" is the whole scene, like the empty list
    if prims.iter().any(|p| p == "/") {
        prims.clear();
    }
    prims.retain(|p| !(p == path || p.starts_with(&format!("{path}/"))));
    // the chosen ancestor (the whole scene when the list is empty)
    let anc = if prims.is_empty() { Some(String::new()) } else { prims.iter().find(|p| path.starts_with(&format!("{p}/"))).cloned() };
    let Some(anc) = anc else { return };
    prims.retain(|p| *p != anc);
    // walk down from the ancestor to `path`, keeping the branches beside it
    let mut node = root;
    for part in anc.split('/').filter(|s| !s.is_empty()) {
        match node.children.get(part) {
            Some(n) => node = n,
            None => return,
        }
    }
    let mut cur = anc;
    let rest: Vec<String> = path[cur.len()..].split('/').filter(|s| !s.is_empty()).map(String::from).collect();
    for part in rest {
        for (k, _) in node.children.iter().filter(|(k, _)| **k != part) {
            prims.push(format!("{cur}/{k}"));
        }
        cur = format!("{cur}/{part}");
        match node.children.get(&part) {
            Some(n) => node = n,
            None => return,
        }
    }
    if prims.is_empty() {
        // nothing left: an impossible path keeps the list from meaning "everything"
        prims.push("/-".into());
    }
}

/// A visible row of the outliner.
struct Row<'a> {
    node: &'a Outline,
    path: String,
    name: String,
    depth: usize,
}

/// Rows shown: expanded branches only; while searching, every branch leading to a match.
fn rows<'a>(o: &'a Outline, path: &str, depth: usize, expanded: &std::collections::HashSet<String>, filter: &str, out: &mut Vec<Row<'a>>) {
    for (k, c) in &o.children {
        let p = format!("{path}/{k}");
        if !filter.is_empty() && !matches_below(c, &p, filter) {
            continue;
        }
        out.push(Row { node: c, path: p.clone(), name: k.clone(), depth });
        let open = if filter.is_empty() { expanded.contains(&p) } else { true };
        if open && !c.children.is_empty() {
            rows(c, &p, depth + 1, expanded, filter, out);
        }
    }
}

fn matches_below(o: &Outline, path: &str, filter: &str) -> bool {
    path.to_lowercase().contains(filter) || o.children.iter().any(|(k, c)| matches_below(c, &format!("{path}/{k}"), filter))
}

fn all_groups(o: &Outline, path: &str, out: &mut Vec<String>) {
    for (k, c) in &o.children {
        if !c.children.is_empty() {
            let p = format!("{path}/{k}");
            out.push(p.clone());
            all_groups(c, &p, out);
        }
    }
}

/// The outliner: one row per group or mesh — fold arrow, check box (partial: a dash), icon,
/// name, mesh count — striped, highlighted under the mouse; full path on hover.
#[allow(clippy::too_many_arguments)]
fn outliner(ui: &mut egui::Ui, root: &Outline, prims: &mut Vec<String>, expanded: &mut std::collections::HashSet<String>, filter: &str, reveal: Option<String>, lit: &Option<String>) {
    // a prim to show: its groups unfolded
    if let Some(p) = &reveal {
        let mut at = 0;
        while let Some(i) = p[at + 1..].find('/') {
            at += 1 + i;
            expanded.insert(p[..at].to_string());
        }
    }
    let mut list = Vec::new();
    rows(root, "", 0, expanded, filter, &mut list);
    let sel = Sel::new(prims);
    let v = ui.visuals().clone();
    let row_h = 22.0;
    let accent = Color32::from_rgb(255, 196, 64);
    let text = v.strong_text_color();
    let dim = v.weak_text_color();
    let mut toggle_sel: Option<(String, bool)> = None;
    let mut toggle_open: Option<String> = None;
    // rows as wide as the longest name needs (never cut: the outliner scrolls sideways)
    let bold = egui::FontId::new(13.0, crate::theme::bold_family());
    let need = list
        .iter()
        .map(|r| {
            let font = if r.node.children.is_empty() { egui::FontId::proportional(13.0) } else { bold.clone() };
            let tw = ui.painter().layout_no_wrap(r.name.clone(), font, Color32::WHITE).size().x;
            6.0 + r.depth as f32 * 16.0 + 52.0 + tw + 70.0
        })
        .fold(0.0f32, f32::max);
    let mut area = egui::ScrollArea::both().id_salt("rg_outline").max_height(360.0).auto_shrink([false, true]);
    if let Some(i) = reveal.and_then(|p| list.iter().position(|r| r.path == p)) {
        area = area.vertical_scroll_offset((i as f32 * row_h - 150.0).max(0.0));
    }
    area.show_rows(ui, row_h, list.len(), |ui, range| {
        let width = ui.available_width().max(need);
        for i in range {
            let r = &list[i];
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, row_h), egui::Sense::click());
            let p = ui.painter_at(rect);
            // stripes and hover
            if i % 2 == 1 {
                p.rect_filled(rect, 0.0, v.faint_bg_color);
            }
            if resp.hovered() {
                p.rect_filled(rect, 3.0, v.widgets.hovered.weak_bg_fill);
            }
            // the prim picked in the 3D view
            if lit.as_deref() == Some(r.path.as_str()) {
                p.rect_filled(rect, 3.0, accent.gamma_multiply(0.18));
                p.rect_stroke(rect.shrink(1.0), 3.0, Stroke::new(1.2, accent), egui::StrokeKind::Inside);
            }
            let total = r.node.count;
            let on = sel.below(r.node, &r.path);
            let group = !r.node.children.is_empty();
            let x0 = rect.left() + 6.0 + r.depth as f32 * 16.0;
            let cy = rect.center().y;
            // indentation guides
            for d in 0..r.depth {
                let x = rect.left() + 6.0 + d as f32 * 16.0 + 6.0;
                p.line_segment([egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())], Stroke::new(1.0, v.widgets.noninteractive.bg_stroke.color.gamma_multiply(0.6)));
            }
            // fold arrow
            let arrow = egui::Rect::from_center_size(egui::pos2(x0 + 6.0, cy), egui::vec2(14.0, 14.0));
            let open = !filter.is_empty() || expanded.contains(&r.path);
            if group {
                let pts = if open {
                    vec![egui::pos2(arrow.left() + 2.0, cy - 3.0), egui::pos2(arrow.right() - 2.0, cy - 3.0), egui::pos2(arrow.center().x, cy + 4.0)]
                } else {
                    vec![egui::pos2(arrow.left() + 3.0, cy - 5.0), egui::pos2(arrow.left() + 3.0, cy + 5.0), egui::pos2(arrow.right() - 2.0, cy)]
                };
                p.add(egui::Shape::convex_polygon(pts, dim, Stroke::NONE));
            }
            // check box: filled when chosen, a dash when partly
            let cb = egui::Rect::from_center_size(egui::pos2(x0 + 22.0, cy), egui::vec2(13.0, 13.0));
            if on == total {
                p.rect_filled(cb, 3.0, accent);
                p.add(egui::Shape::line(vec![egui::pos2(cb.left() + 3.0, cy), egui::pos2(cb.left() + 5.5, cy + 3.0), egui::pos2(cb.right() - 2.5, cy - 3.5)], Stroke::new(1.8, Color32::from_gray(30))));
            } else {
                p.rect_stroke(cb, 3.0, Stroke::new(1.2, if on > 0 { accent } else { dim }), egui::StrokeKind::Inside);
                if on > 0 {
                    p.line_segment([egui::pos2(cb.left() + 3.0, cy), egui::pos2(cb.right() - 3.0, cy)], Stroke::new(2.0, accent));
                }
            }
            // icon: folder for a group, a small diamond for a mesh
            let ic = egui::pos2(x0 + 40.0, cy);
            if group {
                let body = egui::Rect::from_min_max(egui::pos2(ic.x - 6.0, cy - 3.5), egui::pos2(ic.x + 6.0, cy + 5.0));
                p.rect_filled(egui::Rect::from_min_max(egui::pos2(ic.x - 6.0, cy - 5.5), egui::pos2(ic.x - 1.0, cy - 2.5)), 1.0, Color32::from_rgb(200, 160, 90));
                p.rect_filled(body, 1.5, Color32::from_rgb(200, 160, 90));
            } else {
                let c = Color32::from_rgb(110, 190, 200);
                p.add(egui::Shape::convex_polygon(vec![egui::pos2(ic.x, cy - 5.5), egui::pos2(ic.x + 5.5, cy), egui::pos2(ic.x, cy + 5.5), egui::pos2(ic.x - 5.5, cy)], c, Stroke::NONE));
            }
            // name, count
            let col = if on > 0 { text } else { dim };
            let font = egui::FontId::proportional(13.0);
            let name_rect = p.text(egui::pos2(x0 + 52.0, cy), egui::Align2::LEFT_CENTER, &r.name, if group { egui::FontId::new(13.0, crate::theme::bold_family()) } else { font.clone() }, col);
            if r.node.mesh && r.node.proxy {
                // proxy tag after the name
                let tag = p.layout_no_wrap("proxy".into(), egui::FontId::proportional(10.0), Color32::from_rgb(30, 30, 30));
                let tr = egui::Rect::from_min_size(egui::pos2(name_rect.right() + 6.0, cy - tag.size().y / 2.0 - 1.0), tag.size() + egui::vec2(8.0, 2.0));
                p.rect_filled(tr, 3.0, Color32::from_rgb(110, 190, 200).gamma_multiply(if on > 0 { 1.0 } else { 0.5 }));
                p.galley(tr.min + egui::vec2(4.0, 1.0), tag, Color32::from_rgb(30, 30, 30));
            }
            if group {
                let s = if on > 0 && on < total { format!("{on} / {total}") } else { format!("{total}") };
                let badge = p.text(egui::pos2(rect.right() - 8.0, cy), egui::Align2::RIGHT_CENTER, s, egui::FontId::proportional(11.0), dim);
                let _ = (badge, name_rect);
            }
            let resp = resp.on_hover_text(&r.path);
            if resp.clicked() {
                let pos = resp.interact_pointer_pos().unwrap_or_default();
                if group && (arrow.expand(3.0).contains(pos) || pos.x > cb.right() + 4.0) {
                    // the arrow or the name of a group: fold / unfold
                    toggle_open = Some(r.path.clone());
                } else {
                    toggle_sel = Some((r.path.clone(), on != total));
                }
            }
            if group && resp.double_clicked() {
                toggle_sel = Some((r.path.clone(), on != total));
                toggle_open = None;
            }
        }
    });
    if let Some(p) = toggle_open {
        if !expanded.remove(&p) {
            expanded.insert(p);
        }
    }
    if let Some((p, on)) = toggle_sel {
        if on {
            choose(prims, &p);
        } else {
            leave_out(root, prims, &p);
        }
    }
}

fn xyz(ui: &mut egui::Ui, v: &mut [f32; 3], name: &'static str, range: f32, default: f32) {
    for (i, a) in ["x", "y", "z"].iter().enumerate() {
        knob(ui, &mut v[i], -range..=range, &format!("{} {a}", t(name)), default);
    }
}

fn order_combo(ui: &mut egui::Ui, id: &str, order: &mut String) {
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "rotation order");
        crate::combo::show(ui, egui::ComboBox::from_id_salt(id).selected_text(order.as_str()), |ui| {
            for o in ROT_ORDERS {
                crate::combo::value(ui, order, o.to_string(), o);
            }
        });
    });
}

pub fn camera_panel(ui: &mut egui::Ui, cp: &mut CameraParams, ed: &mut Geo3dEdit, frame: i32) {
    crate::theme::section(ui, t("File"), true, |ui| {
        ui.horizontal_wrapped(|ui| {
            if crate::guide_ui::button(ui, "Import USD…").on_hover_text(t("Camera of a USD scene (any software): placement and lens at every frame.")).clicked() {
                if let Some(p) = rfd::FileDialog::new().set_title(t("USD scene")).add_filter("USD", &crate::any_case(&["usd", "usda", "usdc", "usdz"])).pick_file() {
                    camera_set_usd(cp, ed, p.to_string_lossy().replace('\\', "/"));
                }
            }
            from_render_ui(ui, ed);
            if crate::guide_ui::button(ui, "From EXR…")
                .on_hover_text(t("The camera a 3D render writes in its EXR metadata, at every frame: the Read of the graph whose render carries one, else an EXR chosen on disk."))
                .clicked()
            {
                ed.from_exr = true;
            }
            if crate::guide_ui::button(ui, "Import .chan…").on_hover_text(t("Text file: frame, translate x y z, rotate x y z, [vertical field of view] per line; rotation order of the settings.")).clicked() {
                if let Some(p) = rfd::FileDialog::new().set_title(t(".chan file")).add_filter("chan", &crate::any_case(&["chan", "txt"])).pick_file() {
                    match std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|s| geo3d::chan_samples(&s, &cp.rot_order, cp)) {
                        Ok(s) => {
                            ed.message = fill(t("{} frames read"), &[&s.len()]);
                            cp.samples = s;
                            cp.file = p.to_string_lossy().replace('\\', "/");
                            cp.prim.clear();
                            cp.use_file = true;
                        }
                        Err(e) => ed.message = e,
                    }
                }
            }
        });
        if let Some(p) = usd_choice_list(ui, ed) {
            camera_set_usd(cp, ed, p);
        }
        exr_choice_list(ui, ed);
        if !ed.cameras.is_empty() && ed.cameras.len() > 1 {
            let mut chosen = None;
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "camera");
                let shown = if cp.prim.is_empty() { t("choose…").to_string() } else { cp.prim.clone() };
                crate::combo::show(ui, egui::ComboBox::from_id_salt("cam_prim").selected_text(shown), |ui| {
                    for c in &ed.cameras {
                        if ui.selectable_label(cp.prim == *c, c).clicked() {
                            chosen = Some(c.clone());
                        }
                    }
                });
            });
            if let Some(c) = chosen {
                read_usd(cp, ed, &c);
            }
        }
        if !cp.file.is_empty() {
            ui.weak(if cp.prim.is_empty() { cp.file.clone() } else { format!("{}  {}", cp.file, cp.prim) });
            ui.horizontal(|ui| {
                crate::guide_ui::checkbox(ui, &mut cp.use_file, "use the file");
                if let (Some(a), Some(b)) = (cp.samples.keys().next(), cp.samples.keys().next_back()) {
                    ui.weak(if a == b { t("fixed camera").to_string() } else { fill(t("frames {} to {}"), &[a, b]) });
                }
            });
            ui.horizontal(|ui| {
                if !cp.prim.is_empty() && crate::guide_ui::button(ui, "Reload").on_hover_text(t("Reads the camera from the file again (after a new export).")).clicked() {
                    let (file, prim) = (cp.file.clone(), cp.prim.clone());
                    ed.usd = file;
                    read_usd(cp, ed, &prim);
                }
                if cp.from_file() && crate::guide_ui::button(ui, "This frame into the settings").on_hover_text(t("Copies the file camera at this frame into the settings below (to adjust it by hand), then stops using the file.")).clicked() {
                    let s = file_settings(cp, frame);
                    (cp.translate, cp.rotate, cp.focal, cp.haperture, cp.vaperture) = (s.translate, s.rotate, s.focal, s.haperture, s.vaperture);
                    (cp.hoffset, cp.voffset, cp.near, cp.far) = (s.hoffset, s.voffset, s.near, s.far);
                    (cp.fstop, cp.focus_distance) = (s.fstop, s.focus_distance);
                    cp.use_file = false;
                }
            });
        }
        if !ed.message.is_empty() {
            ui.weak(crate::i18n::t_dyn(&ed.message));
        }
    });
    let from_file = cp.from_file();
    if from_file {
        ui.weak(t("Transform and lens come from the file (greyed, at this frame). To change them: “This frame into the settings”, or uncheck “use the file”."));
    }
    // from the file: its values at this frame, shown greyed
    let mut file_view = from_file.then(|| file_settings(cp, frame));
    let shown: &mut CameraParams = match file_view.as_mut() {
        Some(v) => v,
        None => cp,
    };
    ui.add_enabled_ui(!from_file, |ui| {
        crate::theme::section(ui, t("Transform"), true, |ui| {
            xyz(ui, &mut shown.translate, "translate", 100.0, 0.0);
            xyz(ui, &mut shown.rotate, "rotate", 180.0, 0.0);
            order_combo(ui, "cam_order", &mut shown.rot_order);
        });
        crate::theme::section(ui, t("Lens"), true, |ui| {
            knob(ui, &mut shown.focal, 1.0..=300.0, &t("focal length"), 50.0);
            // read by a Bokeh linked to this camera (its camera input); 0: unknown
            let lens_tip = t("0: unknown. A Bokeh whose camera input is this camera then keeps its own.");
            knob_dec(ui, &mut shown.fstop, 0.0..=32.0, &t("f-stop"), 0.0, 2).on_hover_text(lens_tip);
            knob_dec(ui, &mut shown.focus_distance, 0.0..=10000.0, &t("focus distance"), 0.0, 3).on_hover_text(lens_tip);
            knob(ui, &mut shown.haperture, 1.0..=100.0, &t("horizontal aperture"), 24.576);
            knob(ui, &mut shown.vaperture, 1.0..=100.0, &t("vertical aperture"), 18.672);
            knob(ui, &mut shown.hoffset, -50.0..=50.0, &t("horizontal offset"), 0.0);
            knob(ui, &mut shown.voffset, -50.0..=50.0, &t("vertical offset"), 0.0);
            knob_dec(ui, &mut shown.near, 0.0..=100.0, &t("near"), 0.1, 3);
            knob_dec(ui, &mut shown.far, 1.0..=100000.0, &t("far"), 10000.0, 0);
        });
    });
    crate::theme::section(ui, t("Film"), false, |ui| {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "fit");
            ui.selectable_value(&mut cp.fit, "horizontal".to_string(), t("horizontal")).on_hover_text(t("The horizontal aperture spans the image width."));
            ui.selectable_value(&mut cp.fit, "vertical".to_string(), t("vertical")).on_hover_text(t("The vertical aperture spans the image height."));
        });
        knob(ui, &mut cp.win_translate[0], -2.0..=2.0, &t("window translate x"), 0.0);
        knob(ui, &mut cp.win_translate[1], -2.0..=2.0, &t("window translate y"), 0.0);
        knob(ui, &mut cp.win_scale[0], 0.01..=4.0, &t("window scale x"), 1.0);
        knob(ui, &mut cp.win_scale[1], 0.01..=4.0, &t("window scale y"), 1.0);
    });
}

/// The file camera at `frame` as settings (placement in the node's rotation order).
fn file_settings(cp: &CameraParams, frame: i32) -> CameraParams {
    let c = cp.at(frame);
    let (translate, rotate) = geo3d::decompose(&c.world, &cp.rot_order);
    CameraParams {
        translate,
        rotate,
        focal: c.focal as f32,
        haperture: c.haperture as f32,
        vaperture: c.vaperture as f32,
        hoffset: c.hoffset as f32,
        voffset: c.voffset as f32,
        near: c.near as f32,
        far: c.far as f32,
        fstop: c.fstop as f32,
        focus_distance: c.focus_distance as f32,
        rot_order: cp.rot_order.clone(),
        ..Default::default()
    }
}

fn read_usd(cp: &mut CameraParams, ed: &mut Geo3dEdit, prim: &str) {
    match geo3d::usd_camera_samples(&ed.usd, prim) {
        Ok(s) => {
            ed.message = fill(t("{}: {} frames read"), &[&prim, &s.len()]);
            cp.samples = s;
            cp.file = ed.usd.clone();
            cp.prim = prim.to_string();
            cp.use_file = true;
        }
        Err(e) => ed.message = e,
    }
}

pub fn card_panel(ui: &mut egui::Ui, cp: &mut CardParams) {
    crate::theme::section(ui, t("Transform"), true, |ui| {
        xyz(ui, &mut cp.translate, "translate", 100.0, 0.0);
        xyz(ui, &mut cp.rotate, "rotate", 180.0, 0.0);
        xyz(ui, &mut cp.scale, "scale", 10.0, 1.0);
        knob(ui, &mut cp.uniform_scale, 0.0..=10.0, &t("uniform scale"), 1.0);
        order_combo(ui, "card_order", &mut cp.rot_order);
    });
    crate::theme::section(ui, t("Pivot"), false, |ui| xyz(ui, &mut cp.pivot, "pivot", 100.0, 0.0));
    ui.weak(t("One unit wide, height from the image's aspect, facing +z."));
}

pub fn axis_panel(ui: &mut egui::Ui, ap: &mut AxisParams) {
    crate::theme::section(ui, t("Transform"), true, |ui| {
        xyz(ui, &mut ap.translate, "translate", 100.0, 0.0);
        xyz(ui, &mut ap.rotate, "rotate", 180.0, 0.0);
        xyz(ui, &mut ap.scale, "scale", 10.0, 1.0);
        knob(ui, &mut ap.uniform_scale, 0.0..=10.0, &t("uniform scale"), 1.0);
        order_combo(ui, "axis_order", &mut ap.rot_order);
    });
    crate::theme::section(ui, t("Pivot"), false, |ui| xyz(ui, &mut ap.pivot, "pivot", 100.0, 0.0));
    ui.weak(t("Moves what arrives at its input (cards, scenes); plugged into a Camera's “axis” input, it carries the camera."));
}

pub fn project_panel(ui: &mut egui::Ui, pp: &mut ProjectParams, frame: i32) {
    crate::sections::band(ui, "Projection");
    crate::guide_ui::checkbox(ui, &mut pp.crop, "crop to the image").on_hover_text(t("Projects only inside the image's frame (otherwise its edges are extended)."));
    crate::guide_ui::checkbox(ui, &mut pp.occlusion, "occlusion").on_hover_text(t("Only the surfaces the projector sees first receive the image (no projection through a card)."));
    ui.horizontal(|ui| {
        crate::guide_ui::checkbox(ui, &mut pp.freeze, "projector frozen at frame");
        crate::numfield::add_enabled(ui, pp.freeze, egui::DragValue::new(&mut pp.frame).speed(0.2));
        if crate::guide_ui::button_enabled(ui, pp.freeze, "this frame").clicked() {
            pp.frame = frame;
        }
    })
    .response
    .on_hover_text(t("For a patch: the camera of that frame projects, whatever the current frame (freeze the image too, e.g. with a frame hold)."));
    ui.weak(t("Inputs: img (projected image), cam (projector). Plug it into a Card's “img” input."));
}

/// Position to Points panel. `layers`: its input's; `read`: the number of points of the cloud
/// last read and the step it used (None before the points are first drawn).
pub fn points_panel(ui: &mut egui::Ui, pp: &mut adam_engine::PositionToPointsParams, layers: &[adam_engine::LayerDesc], read: Option<(usize, u32)>) {
    crate::sections::band(ui, "Points");
    let choice = |ui: &mut egui::Ui, id: &str, v: &mut String, with_none: bool| {
        let shown = if v.is_empty() { t("none").to_string() } else { v.clone() };
        crate::combo::show(ui, egui::ComboBox::from_id_salt(id).selected_text(shown), |ui| {
            if with_none {
                crate::combo::value(ui, v, String::new(), t("none"));
            }
            for l in layers {
                crate::combo::value(ui, v, l.name.clone(), l.name.as_str());
            }
        });
    };
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "position pass");
        choice(ui, "p2p_position", &mut pp.position, false);
    });
    match pp.position_layer(layers) {
        None => {
            ui.colored_label(crate::theme::accent(), t("No position layer in the image: no points."));
        }
        Some(l) if l != pp.position => {
            ui.weak(fill(t("Read from {} (the image has no {})."), &[&l, &pp.position]));
        }
        _ => {}
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "normal pass");
        choice(ui, "p2p_normal", &mut pp.normal, true);
    })
    .response
    .on_hover_text(t("Shades the points that have no colour, facing the camera."));
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "colour");
        choice(ui, "p2p_colour", &mut pp.colour, true);
    })
    .response
    .on_hover_text(t("None: white points."));
    let mut step = pp.step as f32;
    if crate::knob_int(ui, &mut step, 1.0..=16.0, t("step"), 4.0).on_hover_text(t("One pixel kept in step × step.")).changed() {
        pp.step = step.max(1.0) as u32;
    }
    let mut max = pp.max_points as f32;
    if crate::knob_int(ui, &mut max, 100_000.0..=10_000_000.0, t("max points"), 2_000_000.0).on_hover_text(t("Past this count, the step grows on its own.")).changed() {
        pp.max_points = max.max(1.0) as u32;
    }
    if pp.size_in_world {
        knob_dec(ui, &mut pp.point_size, 0.0..=1.0, t("point size"), 0.02, 3).on_hover_text(t("Width of a point in scene units: smaller with distance."));
    } else {
        knob(ui, &mut pp.point_size, 1.0..=10.0, t("point size"), 2.0).on_hover_text(t("Width of a point in pixels of the render (of the view, in the 3D view)."));
    }
    crate::guide_ui::checkbox(ui, &mut pp.size_in_world, "size in scene units").on_hover_text(t("The point size is in scene units, so far points are smaller; below a pixel they fade instead of flickering."));
    crate::guide_ui::checkbox(ui, &mut pp.skip_empty, "skip empty pixels").on_hover_text(t("Leaves out the pixels whose alpha is 0 or whose position is (0, 0, 0)."));
    if let Some((n, s)) = read {
        ui.weak(fill(t("{} points, one pixel in {} × {}."), &[&n, &s, &s]));
    }
    ui.weak(t("Plug it into a Scene, an Axis or a Render3D like a mesh; Tab shows the points in the 3D view."));
}

/// Scatter Points panel.
pub fn scatter_panel(ui: &mut egui::Ui, sp: &mut adam_engine::ScatterPointsParams) {
    crate::sections::band(ui, "Points");
    let mut count = sp.count as f32;
    if crate::knob_int(ui, &mut count, 0.0..=100_000.0, t("count"), 2000.0).on_hover_text(t("Number of points (at most 5 million).")).changed() {
        sp.count = count.clamp(0.0, adam_engine::points3d::MAX_SCATTER as f32) as u32;
    }
    let mut seed = sp.seed as f32;
    if crate::knob_int(ui, &mut seed, 0.0..=1000.0, t("seed"), 1.0).on_hover_text(t("Another seed, other points; the same seed gives the same points on every machine.")).changed() {
        sp.seed = seed.max(0.0) as u32;
    }
    knob_dec(ui, &mut sp.point_size, 0.0..=1.0, t("point size"), 0.02, 3).on_hover_text(t("Width of a point in scene units: smaller with distance."));
    knob(ui, &mut sp.size_variation, 0.0..=1.0, t("size variation"), 0.0).on_hover_text(t("Each point's width × a random factor between 1 − variation and 1."));
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "colour");
        let mut c = [sp.colour[0], sp.colour[1], sp.colour[2], 1.0];
        if crate::color_picker::button(ui, egui::Id::new("scatter_colour"), &mut c, 1.0, false, t("Colour of the points")) {
            sp.colour = [c[0], c[1], c[2]];
        }
    });
    knob(ui, &mut sp.brightness_variation, 0.0..=1.0, t("brightness variation"), 0.0).on_hover_text(t("Each point's colour × a random factor between 1 − variation and 1."));
    knob(ui, &mut sp.opacity, 0.0..=1.0, t("opacity"), 1.0);
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "shape");
        crate::combo::show(ui, egui::ComboBox::from_id_salt("scatter_shape").selected_text(if sp.disc() { t("disc") } else { t("square") }), |ui| {
            crate::combo::value(ui, &mut sp.shape, "disc".to_string(), t("disc"));
            crate::combo::value(ui, &mut sp.shape, "square".to_string(), t("square"));
        });
    })
    .response
    .on_hover_text(t("Disc: soft and round. Square: hard edged."));
    crate::theme::section(ui, t("Volume"), true, |ui| {
        xyz(ui, &mut sp.center, "centre", 100.0, 0.0);
        xyz(ui, &mut sp.size, "size", 100.0, 10.0);
    });
    crate::theme::section(ui, t("Motion"), true, |ui| {
        xyz(ui, &mut sp.velocity, "velocity", 1.0, 0.0);
        knob_dec(ui, &mut sp.drift, 0.0..=1.0, t("drift"), 0.0, 3).on_hover_text(t("Scene units per frame each point also moves, in a direction of its own."));
        let mut start = sp.start_frame as f32;
        if crate::knob_int(ui, &mut start, 1.0..=1000.0, t("start frame"), 1.0).on_hover_text(t("The frame the points are at their first places.")).changed() {
            sp.start_frame = start as i32;
        }
        ui.weak(t("Velocity in scene units per frame; points leaving the box come back on the other side."));
    });
    ui.weak(t("Dust or particles in a box, each sized in scene units and hidden by what is in front. Plug it into a Scene, an Axis or a Render3D; an Axis in its “axis” input carries it."));
}

/// ReadGeo panel. `info`: triangle count, None while reading, or the error.
pub fn readgeo_panel(ui: &mut egui::Ui, gp: &mut ReadGeoParams, ed: &mut Geo3dEdit, frame: i32, info: Result<Option<usize>, String>, reload: &mut bool) {
    ui.horizontal_wrapped(|ui| {
        if crate::guide_ui::button(ui, "Choose USD…").clicked() {
            if let Some(p) = rfd::FileDialog::new().set_title(t("USD scene")).add_filter("USD", &crate::any_case(&["usd", "usda", "usdc", "usdz"])).pick_file() {
                readgeo_set_usd(gp, ed, p.to_string_lossy().replace('\\', "/"));
            }
        }
        from_render_ui(ui, ed);
        if !gp.file.is_empty() && crate::guide_ui::button(ui, "Reload").on_hover_text(t("Reads the meshes from the file again (after a new export).")).clicked() {
            *reload = true;
        }
    });
    if let Some(p) = usd_choice_list(ui, ed) {
        readgeo_set_usd(gp, ed, p);
    }
    if gp.file.is_empty() {
        ui.weak(t("Choose a USD scene; its meshes are textured by the “img” input (by their UVs, or by a Project)."));
        return;
    }
    ui.weak(&gp.file);
    // outliner of the file's meshes (listed once per session, also for a reopened scene)
    if !ed.meshes.contains_key(&gp.file) {
        let l = geo3d::usd_meshes(&gp.file);
        ed.meshes.insert(gp.file.clone(), l);
    }
    match ed.meshes.get(&gp.file) {
        Some(Ok(list)) if !list.meshes.is_empty() => {
            let has_px = list.proxy.iter().any(|p| *p);
            if has_px {
                crate::guide_ui::checkbox(ui, &mut gp.proxy_only, "Proxies only").on_hover_text(t("The outliner shows only the proxy meshes, and a chosen group gives only its proxies."));
            }
            let root = if gp.proxy_only && has_px {
                let (m, p): (Vec<String>, Vec<bool>) = list.meshes.iter().zip(&list.proxy).filter(|(_, p)| **p).map(|(m, p)| (m.clone(), *p)).unzip();
                Outline::build(&m, &p)
            } else {
                Outline::build(&list.meshes, &list.proxy)
            };
            let on = chosen_below(&root, &gp.prims, "");
            // first time this file is shown: its first level unfolded
            if ed.outline_init.insert(gp.file.clone()) {
                for k in root.children.keys() {
                    ed.expanded.insert(format!("/{k}"));
                }
            }
            ui.horizontal(|ui| {
                ui.strong(fill(t("{} / {} meshes"), &[&on, &root.count]));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("⊟").on_hover_text(t("Fold everything")).clicked() {
                        ed.expanded.clear();
                    }
                    if ui.small_button("⊞").on_hover_text(t("Unfold everything")).clicked() {
                        let mut g = Vec::new();
                        all_groups(&root, "", &mut g);
                        ed.expanded.extend(g);
                    }
                    if crate::guide_ui::small_button(ui, "none").clicked() {
                        gp.prims = vec!["/-".into()];
                    }
                    if crate::guide_ui::small_button(ui, "all").clicked() {
                        gp.prims.clear();
                    }
                    if root.proxies > 0 && crate::guide_ui::small_button(ui, "proxies").on_hover_text(t("Only the proxy meshes (light, quick to display)")).clicked() {
                        let mut prims = Vec::new();
                        root.proxy_selection("", &mut prims);
                        // every mesh shown is a proxy: the whole list
                        if prims.iter().any(|p| p == "/") {
                            prims.clear();
                        }
                        gp.prims = prims;
                    }
                });
            });
            ui.add(egui::TextEdit::singleline(&mut ed.filter).hint_text(format!("🔍 {}", t("search"))).desired_width(f32::INFINITY));
            let reveal = ed.reveal.take();
            if let Some(p) = &reveal {
                // shown even if the search hides it
                if !p.to_lowercase().contains(ed.filter.trim().to_lowercase().as_str()) {
                    ed.filter.clear();
                }
                ed.lit = Some(p.clone());
            }
            let f = ed.filter.trim().to_lowercase();
            egui::Frame::group(ui.style()).inner_margin(egui::Margin::same(2)).show(ui, |ui| {
                outliner(ui, &root, &mut gp.prims, &mut ed.expanded, &f, reveal, &ed.lit);
            });
            ui.weak(t("Click: choose · arrow or group name: unfold · double click on a group: choose it"));
        }
        Some(Err(e)) => {
            ui.colored_label(crate::theme::warn(), e.as_str());
        }
        _ => {}
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "UV set");
        ui.add(egui::TextEdit::singleline(&mut gp.uv_set).desired_width(80.0));
    });
    ui.horizontal(|ui| {
        crate::guide_ui::checkbox(ui, &mut gp.animated, "animated").on_hover_text(t("Reads the meshes at every frame (deforming geometry). Each new frame is read once, then kept on disk."));
        if !gp.animated {
            crate::guide_ui::label(ui, "frame");
            crate::numfield::add(ui, egui::DragValue::new(&mut gp.frame).speed(0.2));
            if crate::guide_ui::button(ui, "this frame").clicked() {
                gp.frame = frame;
            }
        }
    });
    crate::guide_ui::checkbox(ui, &mut gp.zup, "Z up scene").on_hover_text(t("Turned Y up (found when the file is chosen)."));
    match info {
        Ok(Some(n)) => ui.weak(fill(t("{} triangles"), &[&n])),
        Ok(None) => ui.weak(t("Reading the meshes…")),
        Err(e) if e == geo3d::NO_MESH => ui.weak(t("No mesh chosen.")),
        Err(e) => ui.colored_label(crate::theme::warn(), crate::i18n::t_dyn(&e)),
    };
    if !ed.message.is_empty() {
        ui.weak(crate::i18n::t_dyn(&ed.message));
    }
}

pub fn render3d_panel(ui: &mut egui::Ui, rp: &mut Render3DParams) {
    crate::sections::band(ui, "Render");
    crate::geo_ui::filter_combo(ui, "r3_filter", &mut rp.filter);
    let mut aa = rp.antialiasing as f32;
    if crate::knob_int(ui, &mut aa, 1.0..=8.0, &t("antialiasing"), 4.0).on_hover_text(t("Samples per pixel side for the card edges.")).changed() {
        rp.antialiasing = aa.round().clamp(1.0, 8.0) as u32;
    }
    crate::sections::band(ui, "Motion blur");
    let mut ms = rp.motion_samples as f32;
    if crate::knob_int(ui, &mut ms, 1.0..=32.0, &t("samples"), 1.0).on_hover_text(t("Instants rendered over the shutter and averaged (1: no motion blur).")).changed() {
        rp.motion_samples = ms.round().clamp(1.0, 64.0) as u32;
    }
    if rp.motion_samples > 1 {
        knob(ui, &mut rp.shutter, 0.0..=2.0, &t("shutter"), 0.5).on_hover_text(t("Shutter length in frames (0.5 = 180°)."));
        const MODES: [&str; 4] = ["centred", "start", "end", "custom"];
        let cur = MODES.iter().find(|m| **m == rp.shutter_mode).map_or("centred", |m| *m);
        egui::ComboBox::from_id_salt("r3_shutter_mode").selected_text(t(cur)).icon(crate::combo::chevron).show_ui(ui, |ui| {
            for m in MODES {
                ui.selectable_value(&mut rp.shutter_mode, m.to_string(), t(m));
            }
        });
        if rp.shutter_mode == "custom" {
            knob(ui, &mut rp.shutter_offset, -2.0..=1.0, &t("shutter offset"), -0.25).on_hover_text(t("Shutter start in frames from the frame (−0.25 with 0.5: centred)."));
        }
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "depth");
        ui.selectable_value(&mut rp.depth_style, "real".to_string(), t("real")).on_hover_text(t("Distance along the camera axis (like Karma)."));
        ui.selectable_value(&mut rp.depth_style, "inverse".to_string(), t("inverse (1/z)")).on_hover_text(t("1 / distance, the usual convention of compositing renders."));
    });
    crate::theme::section(ui, t("Lighting"), rp.lighting, |ui| {
        crate::guide_ui::checkbox(ui, &mut rp.lighting, "lit by the scene's Light nodes").on_hover_text(t("Off: the cards and meshes show their images as they are."));
        if rp.lighting {
            knob_dec(ui, &mut rp.ambient, 0.0..=1.0, &t("ambient light"), 0.1, 2);
            crate::guide_ui::checkbox(ui, &mut rp.shadows, "shadows (cast by the cards and meshes)");
            ui.weak(t("Plug Light nodes into the Scene, next to the cards and meshes."));
        }
    });
    ui.weak(t("Layers: rgba, depth, P, N, forward (motion vectors for VectorBlur, standard preset)."));
    ui.weak(t("Inputs: bg (format and background), scene (Card or Scene), cam (Camera)."));
}

pub fn light_panel(ui: &mut egui::Ui, lp: &mut geo3d::LightParams) {
    crate::sections::band(ui, "Light");
    use adam_engine::LightType;
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "light");
        ui.selectable_value(&mut lp.light, LightType::Directional, t("directional"));
        ui.selectable_value(&mut lp.light, LightType::Point, t("point"));
        ui.selectable_value(&mut lp.light, LightType::Spot, t("spot"));
    });
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "color");
        let mut c = [lp.color[0], lp.color[1], lp.color[2], 1.0];
        if crate::color_picker::button(ui, egui::Id::new("light3d_color"), &mut c, 1.0, false, &t("Light color")) {
            lp.color = [c[0], c[1], c[2]];
        }
    });
    knob_dec(ui, &mut lp.exposure, -10.0..=10.0, &t("exposure (stops)"), 0.0, 2);
    crate::theme::section(ui, t("Transform"), true, |ui| {
        xyz(ui, &mut lp.translate, "translate", 100.0, 0.0);
        xyz(ui, &mut lp.rotate, "rotate", 180.0, 0.0);
        order_combo(ui, "light_order", &mut lp.rot_order);
    });
    if lp.light != LightType::Directional {
        knob_dec(ui, &mut lp.falloff_ref, 0.0..=10000.0, &t("full strength distance (0: no falloff)"), 5.0, 2);
    }
    if lp.light == LightType::Spot {
        knob_dec(ui, &mut lp.cone, 1.0..=179.0, &t("cone (degrees)"), 40.0, 1);
        knob_dec(ui, &mut lp.softness, 0.0..=90.0, &t("soft edge (degrees)"), 10.0, 1);
    }
    ui.weak(match lp.light {
        LightType::Directional => t("Light from its +z side, everywhere the same (the sun)."),
        LightType::Point => t("Light all around from its position."),
        LightType::Spot => t("Light along its −z, in a cone."),
    });
    ui.weak(t("Plugged into a Scene, it lights a Render3D whose lighting is on; its “axis” input carries it."));
}

pub fn scene_panel(ui: &mut egui::Ui) {
    ui.weak(t("Gathers the cards and scenes connected to inputs 1 to 6."));
}

/// Outline of the cards of a viewed Render3D (the selected card highlighted), seen through
/// its camera.
pub fn overlay(painter: &egui::Painter, g: &adam_engine::Graph, sources: &[std::sync::Arc<adam_engine::Source>], viewed: usize, selected: Option<usize>, to_scr: &dyn Fn([f32; 2]) -> egui::Pos2) {
    let Some(n) = g.get(viewed) else { return };
    let NodeKind::Render3D(_) = &n.kind else { return };
    let (Some(scn), Some(camn)) = (n.inputs.get(1).copied().flatten(), n.inputs.get(2).copied().flatten()) else { return };
    let Some(cam) = geo3d::camera_of(g, camn) else { return };
    let (w, h) = g.size(viewed, sources);
    // the selected card's world matrix, to recognize it
    let sel = selected.and_then(|s| match &g.get(s)?.kind {
        NodeKind::Card(cp) => Some(cp.matrix()),
        _ => None,
    });
    for c in geo3d::scene_of(g, sources, scn) {
        let pts: Vec<Option<egui::Pos2>> = c.corners().iter().map(|p| cam.project(*p, w, h).map(|(q, _)| to_scr([q[0] as f32, h as f32 - q[1] as f32]))).collect();
        let is_sel = sel.is_some_and(|m| m == c.world);
        let col = if is_sel { Color32::from_rgb(255, 210, 60) } else { Color32::from_rgb(120, 200, 150).gamma_multiply(0.7) };
        for i in 0..4 {
            if let (Some(a), Some(b)) = (pts[i], pts[(i + 1) % 4]) {
                painter.line_segment([a, b], Stroke::new(if is_sel { 1.6 } else { 1.0 }, col));
            }
        }
    }
}

/// The viewer's 3D view (Tab over the viewer): a free camera orbiting around a target.
/// Left drag: orbit; middle drag (or Shift + left): pan; Ctrl+Shift + left: roll; wheel or
/// right drag: zoom; F: frame the scene. Or seen through a Camera node of the graph
/// (`through`), until the next move, which goes on freely from where that camera stands;
/// locked to it (Ctrl+L), the moves move that camera.
pub struct View3d {
    pub target: [f64; 3],
    pub dist: f64,
    /// Degrees: turn around the vertical axis, tilt, roll around the way the view looks.
    pub yaw: f64,
    pub pitch: f64,
    pub roll: f64,
    /// The Camera node looked through.
    pub through: Option<usize>,
    /// The view is locked to the camera looked through: moving the view moves the camera.
    pub lock: bool,
    /// Orthographic view (C, X, Z and with Shift), and the perspective angles V gives back.
    pub ortho: Option<Ortho>,
    pub persp: Option<(f64, f64, f64)>,
    /// Selection (S): a click picks what is under the mouse; the object picked (its box drawn).
    pub select: bool,
    pub picked: Option<geo3d::Pick3d>,
    /// Transform handle of the selected object (W, E, R), the part under the mouse and the
    /// drag in progress.
    pub handle: HandleMode,
    pub hover: Option<crate::view3d_tools::Part>,
    pub drag: Option<crate::view3d_tools::HandleDrag>,
    /// Settings (grid, lens, background, soft selection…), their window (Shift+S).
    pub opts: View3dSettings,
    pub settings_open: bool,
    /// The soft selection's key went down over the view (`n_armed`), and while held it went
    /// into a drag (the radius): its release then does not toggle.
    pub n_armed: bool,
    pub n_used: bool,
}

impl Default for View3d {
    fn default() -> Self {
        View3d {
            target: [0.0; 3],
            dist: 6.0,
            yaw: 30.0,
            pitch: -20.0,
            roll: 0.0,
            through: None,
            lock: false,
            ortho: None,
            persp: None,
            select: false,
            picked: None,
            handle: HandleMode::default(),
            hover: None,
            drag: None,
            opts: View3dSettings::default(),
            settings_open: false,
            n_armed: false,
            n_used: false,
        }
    }
}

/// Room left around the gate of the camera looked through.
const GATE_MARGIN: f64 = 1.1;

/// An orthographic view is a far camera with a long lens: this many times the view distance
/// away (sizes change by less than a third of a percent across the view's depth).
const ORTHO_BACK: f64 = 400.0;

/// The pointer's moves over the 3D view this frame.
#[derive(Default)]
struct Nav {
    orbit: [f64; 2],
    pan: [f64; 2],
    roll: f64,
    /// Log of the distance factor.
    zoom: f64,
    frame: bool,
}

impl Nav {
    fn read(ctx: &egui::Context, resp: &egui::Response, drags: bool) -> Nav {
        let mut n = Nav::default();
        let d = resp.drag_delta();
        let (shift, ctrl) = ctx.input(|i| (i.modifiers.shift, i.modifiers.command));
        if drags {
            if shift && ctrl && resp.dragged_by(egui::PointerButton::Primary) {
                n.roll = d.x as f64 * 0.3;
            } else if resp.dragged_by(egui::PointerButton::Middle) || (shift && resp.dragged_by(egui::PointerButton::Primary)) {
                n.pan = [d.x as f64, d.y as f64];
            } else if resp.dragged_by(egui::PointerButton::Primary) {
                n.orbit = [d.x as f64, d.y as f64];
            } else if resp.dragged_by(egui::PointerButton::Secondary) {
                // dragging right moves closer
                n.zoom = -d.x as f64 * 0.005;
            }
        }
        if resp.hovered() {
            n.zoom += -ctx.input(|i| i.smooth_scroll_delta.y) as f64 * 0.002;
            n.frame = ctx.input(|i| keys::pressed(i, Act::Frame3d));
        }
        n
    }

    fn any(&self) -> bool {
        self.orbit != [0.0; 2] || self.pan != [0.0; 2] || self.roll != 0.0 || self.zoom != 0.0 || self.frame
    }
}

impl View3d {
    fn rot(&self) -> geo3d::M4 {
        geo3d::mul4(&geo3d::mul4(&geo3d::rot4(1, self.yaw), &geo3d::rot4(0, self.pitch)), &geo3d::rot4(2, self.roll))
    }

    /// Where the view camera stands and how it is turned (perspective), as a world matrix.
    pub fn cam_world(&self) -> geo3d::M4 {
        self.world_at(self.dist)
    }

    fn world_at(&self, back: f64) -> geo3d::M4 {
        let r = self.rot();
        let mut world = r;
        let b = geo3d::apply4(&r, [0.0, 0.0, back]);
        for i in 0..3 {
            world[i][3] = self.target[i] + b[i];
        }
        world
    }

    /// The free view standing where `world` stands, looking the same way, its target `dist`
    /// ahead.
    pub fn from_world(world: &geo3d::M4, dist: f64) -> View3d {
        let pos = geo3d::apply4(world, [0.0; 3]);
        let col = |i: usize| {
            let c = [world[0][i], world[1][i], world[2][i]];
            let n = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-12);
            c.map(|v| v / n)
        };
        let f = col(2).map(|v| -v);
        let pitch = f[1].clamp(-1.0, 1.0).asin().to_degrees();
        let yaw = (-f[0]).atan2(-f[2]).to_degrees();
        // the roll: what turns the view's x axis away from the level one
        let level = geo3d::mul4(&geo3d::rot4(1, yaw), &geo3d::rot4(0, pitch));
        let x = col(0);
        let (lx, ly) = ([level[0][0], level[1][0], level[2][0]], [level[0][1], level[1][1], level[2][1]]);
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let roll = dot(x, ly).atan2(dot(x, lx)).to_degrees();
        View3d { target: [0, 1, 2].map(|i| pos[i] + f[i] * dist), dist, yaw, pitch, roll, ..Default::default() }
    }

    /// The view camera: perspective, or orthographic (C, X, Z): a far camera with a long lens
    /// showing as much as the perspective view at its target.
    pub fn cam(&self) -> geo3d::Cam {
        let k = if self.ortho.is_some() { ORTHO_BACK } else { 1.0 };
        let world = self.world_at(self.dist * k);
        let o = &self.opts;
        let (near, far) = if self.ortho.is_some() {
            (self.dist * k * 1e-3, self.dist * (k + 1e4))
        } else {
            let near = if o.near > 0.0 { o.near as f64 } else { (self.dist * 1e-3).max(1e-4) };
            let far = if o.far > 0.0 { (o.far as f64).max(near * 2.0) } else { self.dist * 1e4 };
            (near, far)
        };
        let focal = o.focal.clamp(2.0, 1000.0) as f64 * k;
        let p = CameraParams { focal: focal as f32, haperture: 36.0, vaperture: 24.0, near: near as f32, far: far as f32, ..Default::default() };
        let mut c = p.at(0);
        c.world = world;
        c
    }

    /// An orthographic view (from where the view is; out of the camera looked through), or
    /// back to the perspective view as it was (None).
    pub fn set_ortho(&mut self, o: Option<Ortho>, g: &adam_engine::Graph) {
        match o {
            Some(o) => {
                if self.through.is_some() {
                    self.leave_through(g);
                }
                self.lock = false;
                if self.ortho.is_none() {
                    self.persp = Some((self.yaw, self.pitch, self.roll));
                }
                (self.yaw, self.pitch) = o.angles();
                self.roll = 0.0;
                self.ortho = Some(o);
            }
            None => {
                if self.ortho.take().is_some() {
                    if let Some((y, p, r)) = self.persp.take() {
                        (self.yaw, self.pitch, self.roll) = (y, p, r);
                    }
                }
            }
        }
    }

    fn navigate(&mut self, n: &Nav, frame: &[[f64; 3]]) {
        if n.pan != [0.0; 2] {
            let r = self.rot();
            let k = self.dist * 0.0015;
            let right = geo3d::apply4(&r, [1.0, 0.0, 0.0]);
            let up = geo3d::apply4(&r, [0.0, 1.0, 0.0]);
            for i in 0..3 {
                self.target[i] += (-n.pan[0] * right[i] + n.pan[1] * up[i]) * k;
            }
        }
        if n.orbit != [0.0; 2] {
            // turning leaves the orthographic view, from its angle
            if self.ortho.take().is_some() {
                self.persp = None;
            }
            self.yaw -= n.orbit[0] * 0.3;
            self.pitch = (self.pitch - n.orbit[1] * 0.3).clamp(-89.0, 89.0);
        }
        if n.roll != 0.0 {
            self.roll = (self.roll + n.roll + 180.0).rem_euclid(360.0) - 180.0;
        }
        if n.zoom != 0.0 {
            self.dist = (self.dist * n.zoom.exp()).clamp(1e-3, 1e6);
        }
        if n.frame && !frame.is_empty() {
            let pts = frame;
            let c = pts.len() as f64;
            self.target = [0, 1, 2].map(|i| pts.iter().map(|p| p[i]).sum::<f64>() / c);
            let rad = pts.iter().map(|p| (0..3).map(|i| (p[i] - self.target[i]).powi(2)).sum::<f64>().sqrt()).fold(0.0, f64::max);
            self.dist = (rad * 2.4).max(0.1);
        }
    }

    /// The camera the view is rendered with, at `view` pixels, and the gate of the camera looked
    /// through in those pixels (x0, y0, x1, y1). That camera keeps its lens, widened so that its
    /// whole frame (`project` size) shows with a margin.
    pub fn view_cam(&self, g: &adam_engine::Graph, view: (u32, u32), project: (u32, u32)) -> (geo3d::Cam, Option<[f64; 4]>) {
        let Some(mut c) = self.through.and_then(|id| geo3d::camera_of(g, id)) else { return (self.cam(), None) };
        let (w, h) = (view.0.max(1) as f64, view.1.max(1) as f64);
        let (pw, ph) = (project.0.max(1) as f64, project.1.max(1) as f64);
        // the gate's extent (film units), as the render fits it
        let (ex, ey) = if c.vertical_fit { (c.vaperture * pw / ph, c.vaperture) } else { (c.haperture, c.haperture * ph / pw) };
        // the view's extent: the viewer's shape, holding the gate
        let vx = (ex * GATE_MARGIN).max(ey * GATE_MARGIN * w / h);
        let (rx, ry) = (ex / vx, ey / (vx * h / w));
        c.vertical_fit = false;
        c.haperture = vx;
        c.win_translate = [c.win_translate[0] * rx, c.win_translate[1] * ry];
        let gate = [w / 2.0 * (1.0 - rx), h / 2.0 * (1.0 - ry), w / 2.0 * (1.0 + rx), h / 2.0 * (1.0 + ry)];
        (c, Some(gate))
    }

    /// Leaves the camera looked through: the free view goes on from where it stands, looking
    /// the same way (its roll kept).
    fn leave_through(&mut self, g: &adam_engine::Graph) {
        self.lock = false;
        let Some(c) = self.through.take().and_then(|id| geo3d::camera_of(g, id)) else { return };
        let v = View3d::from_world(&c.world, self.dist);
        (self.target, self.yaw, self.pitch, self.roll) = (v.target, v.yaw, v.pitch, v.roll);
        self.ortho = None;
    }

    /// Mouse and keys over the viewer. `frame`: the points F frames (cards and meshes of the
    /// viewed scene); `drags`: the drags are the view's (not a handle's). Locked to the camera
    /// looked through: where that camera goes (its world matrix), to write into it.
    pub fn input(&mut self, ctx: &egui::Context, resp: &egui::Response, frame: &[[f64; 3]], g: &adam_engine::Graph, drags: bool) -> Option<geo3d::M4> {
        let n = Nav::read(ctx, resp, drags);
        if let Some(id) = self.through {
            if self.lock {
                if !n.any() {
                    return None;
                }
                let c = geo3d::camera_of(g, id)?;
                let mut v = View3d::from_world(&c.world, self.dist);
                v.navigate(&n, frame);
                self.dist = v.dist;
                return Some(v.cam_world());
            }
            if n.any() {
                self.leave_through(g);
            }
        }
        self.navigate(&n, frame);
        None
    }

    /// Ground grid, card outlines (the selected one highlighted) and the cameras of the graph.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&self, painter: &egui::Painter, g: &adam_engine::Graph, sources: &[std::sync::Arc<adam_engine::Source>], cards: &[geo3d::CardInst], selected: Option<usize>, rect: egui::Rect, ppp: f32, size: (u32, u32)) {
        let (cam, gate) = self.view_cam(g, size, g.project_size(sources));
        let Some(view) = geo3d::inv4(&cam.world) else { return };
        let k = cam.k(size.0, size.1);
        let near = cam.near.max(1e-4);
        // segment in the world → screen, clipped at the near plane
        let seg = |a: [f64; 3], b: [f64; 3]| -> Option<[egui::Pos2; 2]> {
            let (mut p, mut q) = (geo3d::apply4(&view, a), geo3d::apply4(&view, b));
            if p[2] > -near && q[2] > -near {
                return None;
            }
            if p[2] > -near {
                let t = (-near - q[2]) / (p[2] - q[2]);
                p = [q[0] + (p[0] - q[0]) * t, q[1] + (p[1] - q[1]) * t, -near];
            } else if q[2] > -near {
                let t = (-near - p[2]) / (q[2] - p[2]);
                q = [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, -near];
            }
            let s = |c: [f64; 3]| {
                let r = adam_engine::warp::apply(&k, [c[0] / -c[2], c[1] / -c[2]]);
                egui::pos2(rect.min.x + r[0] as f32 / ppp, rect.min.y + r[1] as f32 / ppp)
            };
            Some([s(p), s(q)])
        };
        let line = |a: [f64; 3], b: [f64; 3], st: Stroke| {
            if let Some(l) = seg(a, b) {
                painter.line_segment(l, st);
            }
        };
        // grid: on the ground (y = 0), or across the axis an orthographic view looks along; the
        // axes through the origin in their colours (x red, y green, z blue)
        let o = &self.opts;
        if o.grid {
            let normal = self.ortho.map_or(1, |v| v.normal_axis());
            for (a, b, axis) in crate::view3d_tools::grid_lines(o.grid_spacing.max(1e-3) as f64, o.grid_lines.clamp(1, 200) as i32, normal) {
                let st = match axis {
                    Some(k) => Stroke::new(1.2, crate::view3d_tools::axis_colour(k).gamma_multiply(0.85)),
                    None => Stroke::new(1.0, Color32::from_gray(55)),
                };
                line(a, b, st);
            }
        }
        let sel = selected.and_then(|s| match &g.get(s)?.kind {
            NodeKind::Card(cp) => Some(cp.matrix()),
            _ => None,
        });
        for c in cards.iter().filter(|_| o.show_cards) {
            let is_sel = sel.is_some_and(|m| m == c.world);
            let col = if is_sel { Color32::from_rgb(255, 210, 60) } else { Color32::from_rgb(120, 200, 150) };
            let q = c.corners();
            for i in 0..4 {
                line(q[i], q[(i + 1) % 4], Stroke::new(if is_sel { 1.6 } else { 1.0 }, col));
            }
        }
        // cameras of the graph: a pyramid towards their image (length: a sixth of the view
        // distance), a small triangle on top
        let (pw, ph) = g.project_size(sources);
        for id in g.ids().collect::<Vec<_>>() {
            let Some(nd) = g.get(id) else { continue };
            let NodeKind::Camera(_) = &nd.kind else { continue };
            if self.through == Some(id) || !o.show_cameras {
                continue;
            }
            let Some(c) = geo3d::camera_of(g, id) else { continue };
            let l = self.dist * 0.15;
            let (ex, ey) = if c.vertical_fit { (c.vaperture * pw as f64 / ph.max(1) as f64, c.vaperture) } else { (c.haperture, c.haperture * ph as f64 / pw.max(1) as f64) };
            let corner = |sx: f64, sy: f64| geo3d::apply4(&c.world, [(sx * ex / 2.0 + c.hoffset) / c.focal * l, (sy * ey / 2.0 + c.voffset) / c.focal * l, -l]);
            let apex = geo3d::apply4(&c.world, [0.0; 3]);
            let q = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)];
            let col = if selected == Some(id) { Color32::from_rgb(255, 210, 60) } else { Color32::from_rgb(200, 120, 220) };
            let st = Stroke::new(1.2, col);
            for i in 0..4 {
                line(apex, q[i], st);
                line(q[i], q[(i + 1) % 4], st);
            }
            let top = geo3d::apply4(&c.world, [c.hoffset / c.focal * l, (ey / 2.0 * 1.35 + c.voffset) / c.focal * l, -l]);
            line(q[2], top, st);
            line(top, q[3], st);
        }
        // Light nodes: a small star where they are, a line along the way they shine
        for id in g.ids().collect::<Vec<_>>() {
            let Some(nd) = g.get(id) else { continue };
            let NodeKind::Light(lp) = &nd.kind else { continue };
            if !o.show_lights {
                continue;
            }
            let l = geo3d::LightInst::of(id, lp, &light_world(g, id, lp));
            let col = if selected == Some(id) { Color32::from_rgb(255, 210, 60) } else { Color32::from_rgb(255, 235, 150) };
            let st = Stroke::new(1.4, col);
            let r = self.dist * 0.02;
            for d in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
                line([0, 1, 2].map(|i| l.pos[i] - d[i] * r), [0, 1, 2].map(|i| l.pos[i] + d[i] * r), st);
            }
            let way = match l.kind {
                adam_engine::LightType::Directional => l.dir.map(|v| -v),
                adam_engine::LightType::Spot => l.dir,
                adam_engine::LightType::Point => [0.0; 3],
            };
            line(l.pos, [0, 1, 2].map(|i| l.pos[i] + way[i] * self.dist * 0.12), st);
        }
        // CameraTracker nodes: their solved points (small crosses; the selected node's brighter)
        for id in g.ids().collect::<Vec<_>>() {
            let Some(nd) = g.get(id) else { continue };
            let NodeKind::CameraTracker(cp) = &nd.kind else { continue };
            if !o.show_points {
                continue;
            }
            let col = if selected == Some(id) { Color32::from_rgb(255, 120, 90) } else { Color32::from_rgb(200, 110, 90) };
            let st = Stroke::new(1.0, col);
            let r = self.dist * 0.004;
            for (_, p) in cp.world_points() {
                line([p[0] - r, p[1], p[2]], [p[0] + r, p[1], p[2]], st);
                line([p[0], p[1] - r, p[2]], [p[0], p[1] + r, p[2]], st);
            }
        }
        // Axis nodes: a small tripod (x red, y green, z blue) where they place things
        for id in g.ids().collect::<Vec<_>>() {
            let Some(nd) = g.get(id) else { continue };
            if !matches!(nd.kind, NodeKind::Axis(_)) || !o.show_axes {
                continue;
            }
            let m = geo3d::axis_of(g, Some(id));
            let o = geo3d::apply4(&m, [0.0; 3]);
            let l = self.dist * 0.05;
            let w = if selected == Some(id) { 2.2 } else { 1.4 };
            line(o, geo3d::apply4(&m, [l, 0.0, 0.0]), Stroke::new(w, Color32::from_rgb(220, 80, 80)));
            line(o, geo3d::apply4(&m, [0.0, l, 0.0]), Stroke::new(w, Color32::from_rgb(90, 200, 90)));
            line(o, geo3d::apply4(&m, [0.0, 0.0, l]), Stroke::new(w, Color32::from_rgb(90, 130, 230)));
        }
        // the prim picked (S): its box
        if let Some(c) = self.picked.as_ref().and_then(|p| p.corners) {
            let st = Stroke::new(1.6, Color32::from_rgb(255, 210, 60));
            for (a, b) in [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)] {
                line(c[a], c[b], st);
            }
        }
        // the gate of the camera looked through, the outside darkened
        if let Some([x0, y0, x1, y1]) = gate {
            let p = |x: f64, y: f64| egui::pos2(rect.min.x + x as f32 / ppp, rect.min.y + y as f32 / ppp);
            let r = egui::Rect::from_min_max(p(x0, y0), p(x1, y1));
            let shade = Color32::from_black_alpha(110);
            for band in [
                egui::Rect::from_min_max(rect.min, egui::pos2(rect.max.x, r.min.y)),
                egui::Rect::from_min_max(egui::pos2(rect.min.x, r.max.y), rect.max),
                egui::Rect::from_min_max(egui::pos2(rect.min.x, r.min.y), egui::pos2(r.min.x, r.max.y)),
                egui::Rect::from_min_max(egui::pos2(r.max.x, r.min.y), egui::pos2(rect.max.x, r.max.y)),
            ] {
                painter.rect_filled(band, 0.0, shade);
            }
            painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::from_rgb(200, 120, 220)), egui::StrokeKind::Outside);
        }
    }
}

/// What a click at `px` (pixels from the view's top left, y down) picks in the 3D view of
/// size `size`: a Camera or an Axis near the mouse (12 px, on screen), else the nearest card
/// or mesh of the viewed scene.
pub fn pick(engine: &mut adam_engine::Engine, v: &View3d, viewed: Option<usize>, size: (u32, u32), px: [f64; 2], ppp: f64) -> Option<geo3d::Pick3d> {
    let project = engine.graph.project_size(&engine.sources);
    let (cam, _) = v.view_cam(&engine.graph, size, project);
    let g = &engine.graph;
    let near = |p: [f64; 3]| cam.project(p, size.0, size.1).map(|(q, _)| ((q[0] - px[0]).powi(2) + ((size.1 as f64 - q[1]) - px[1]).powi(2)).sqrt());
    let mut best: Option<(f64, usize)> = None;
    for id in g.ids() {
        let Some(n) = g.get(id) else { continue };
        let at = match &n.kind {
            NodeKind::Camera(_) if v.through != Some(id) => geo3d::camera_of(g, id).map(|c| geo3d::apply4(&c.world, [0.0; 3])),
            NodeKind::Axis(_) => Some(geo3d::apply4(&geo3d::axis_of(g, Some(id)), [0.0; 3])),
            NodeKind::Light(lp) => Some(geo3d::apply4(&light_world(g, id, lp), [0.0; 3])),
            _ => None,
        };
        if let Some(d) = at.and_then(near) {
            if d <= 12.0 * ppp && best.is_none_or(|b| d < b.0) {
                best = Some((d, id));
            }
        }
    }
    if let Some((_, id)) = best {
        return Some(geo3d::Pick3d { node: id, prim: None, corners: None });
    }
    let scene = scene_for_view(&engine.graph, viewed)?;
    engine.pick_3d(scene, &cam, size, px)
}

/// Where a Light node stands: under its own "axis" input (the Scene's axes are not known here).
fn light_world(g: &adam_engine::Graph, id: usize, lp: &geo3d::LightParams) -> geo3d::M4 {
    geo3d::mul4(&geo3d::axis_of(g, g.get(id).and_then(|n| n.inputs.first().copied().flatten())), &lp.matrix())
}

/// The 3D scene shown for the viewed node: a Render3D's scene, or a Card / Scene itself.
pub fn scene_for_view(g: &adam_engine::Graph, viewed: Option<usize>) -> Option<usize> {
    let v = viewed?;
    match &g.get(v)?.kind {
        NodeKind::Render3D(_) => g.get(v)?.inputs.get(1).copied().flatten(),
        NodeKind::Card(_) | NodeKind::Scene | NodeKind::Axis(_) | NodeKind::ReadGeo(_) | NodeKind::PositionToPoints(_) | NodeKind::ScatterPoints(_) => Some(v),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// S in the 3D view: a click on a card picks its node, near a camera picks the camera,
    /// in the void nothing.
    #[test]
    fn choisir_dans_la_vue_3d() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        e.sources.push(adam_engine::Source::synthetic(256, 256));
        let rd = e.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let card = e.graph.add("Card1", NodeKind::Card(Box::default()), vec![Some(rd)], [0.0, 0.0]);
        let cp = CameraParams { translate: [1.5, 0.0, 0.0], ..Default::default() };
        let cam = e.graph.add("Camera1", NodeKind::Camera(Box::new(cp)), vec![None], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        // seen from the front, 3 units away
        let v = View3d { target: [0.0; 3], dist: 3.0, yaw: 0.0, pitch: 0.0, select: true, ..Default::default() };
        let size = (800, 600);
        let vc = v.cam();
        let px = |p: [f64; 3]| {
            let (q, _) = vc.project(p, size.0, size.1).unwrap();
            [q[0], size.1 as f64 - q[1]]
        };
        let got = pick(&mut e, &v, Some(card), size, px([0.1, 0.1, 0.0]), 1.0);
        assert_eq!(got.map(|p| p.node), Some(card));
        let got = pick(&mut e, &v, Some(card), size, px([1.5, 0.0, 0.0]), 1.0);
        assert_eq!(got.map(|p| p.node), Some(cam));
        assert_eq!(pick(&mut e, &v, Some(card), size, px([-1.2, 0.9, 0.0]), 1.0), None);
    }

    /// Through a camera: its frame's corner lands on the gate drawn, whatever the viewer's
    /// shape; leaving it, the free view looks the same way from the same place.
    #[test]
    fn a_travers_la_camera() {
        let mut g = adam_engine::Graph::default();
        let cp = CameraParams { translate: [1.0, 2.0, 8.0], rotate: [-10.0, 25.0, 0.0], ..Default::default() };
        let cam = g.add("Camera1", NodeKind::Camera(Box::new(cp)), vec![None], [0.0, 0.0]);
        let own = geo3d::camera_of(&g, cam).unwrap();
        let project = (1920, 1080);
        // a point seen at the frame's top right corner by the camera itself
        let c = geo3d::apply4(&own.world, [0.0; 3]);
        let k = own.k(project.0, project.1);
        let ki = adam_engine::warp::inv(&k).unwrap();
        let d = adam_engine::warp::apply(&ki, [1920.0, 0.0]);
        let p = geo3d::apply4(&own.world, [d[0] * 5.0, d[1] * 5.0, -5.0]);
        let _ = c;
        let mut v = View3d { through: Some(cam), ..Default::default() };
        for view in [(1600, 700), (800, 900)] {
            let (vc, gate) = v.view_cam(&g, view, project);
            let gate = gate.unwrap();
            let (q, _) = vc.project(p, view.0, view.1).unwrap();
            // project gives y up: the top right corner is (x1, y0) in pixels from the top
            assert!((q[0] - gate[2]).abs() < 1e-6 && ((view.1 as f64 - q[1]) - gate[1]).abs() < 1e-6, "{view:?}: {q:?} / {gate:?}");
            assert!(gate[0] >= 0.0 && gate[1] >= 0.0 && gate[2] <= view.0 as f64 && gate[3] <= view.1 as f64);
        }
        v.leave_through(&g);
        assert!(v.through.is_none());
        let free = v.cam();
        let ahead = |m: &geo3d::M4| {
            let (o, a) = (geo3d::apply4(m, [0.0; 3]), geo3d::apply4(m, [0.0, 0.0, -1.0]));
            (o, [a[0] - o[0], a[1] - o[1], a[2] - o[2]])
        };
        let ((o1, f1), (o2, f2)) = (ahead(&own.world), ahead(&free.world));
        for i in 0..3 {
            assert!((o1[i] - o2[i]).abs() < 1e-9 && (f1[i] - f2[i]).abs() < 1e-9, "{o1:?} {f1:?} / {o2:?} {f2:?}");
        }
    }

    /// "Proxies only": every mesh shown is a proxy, the "proxies" button chooses them all,
    /// then a group can still be left out and chosen again.
    #[test]
    fn proxies_puis_cases() {
        let list: Vec<String> = ["/set/wall_proxy", "/set/props/chair_proxy", "/hero/body_proxy"].iter().map(|s| s.to_string()).collect();
        let root = Outline::build(&list, &[true, true, true]);
        let mut prims = Vec::new();
        root.proxy_selection("", &mut prims);
        assert_eq!(prims, vec!["/".to_string()]);
        leave_out(&root, &mut prims, "/set/props");
        assert_eq!(chosen_below(&root, &prims, ""), 2);
        assert!(!chosen(&prims, "/set/props/chair_proxy") && chosen(&prims, "/set/wall_proxy"));
        choose(&mut prims, "/set/props");
        assert_eq!(chosen_below(&root, &prims, ""), 3);
        leave_out(&root, &mut prims, "/hero");
        assert_eq!(chosen_below(&root, &prims, ""), 2);
    }

    #[test]
    fn selection_de_l_outliner() {
        let list: Vec<String> = ["/set/wall", "/set/floor", "/set/props/chair", "/set/props/lamp", "/hero/body"].iter().map(|s| s.to_string()).collect();
        let root = Outline::build(&list, &[]);
        assert_eq!(root.count, 5);
        // everything, then the chair left out: the other branches stay chosen
        let mut prims: Vec<String> = Vec::new();
        leave_out(&root, &mut prims, "/set/props/chair");
        assert_eq!(chosen_below(&root, &prims, ""), 4);
        assert!(!chosen(&prims, "/set/props/chair") && chosen(&prims, "/set/props/lamp") && chosen(&prims, "/hero/body"));
        // the group chosen again: all five
        choose(&mut prims, "/set");
        assert_eq!(chosen_below(&root, &prims, ""), 5);
        // only the props
        let mut prims = vec!["/-".to_string()];
        choose(&mut prims, "/set/props");
        assert_eq!(chosen_below(&root, &prims, ""), 2);
        assert_eq!(chosen_below(&root.children["set"], &prims, "/set"), 2);
        // the last one left out: nothing (never "everything")
        leave_out(&root, &mut prims, "/set/props");
        assert_eq!(chosen_below(&root, &prims, ""), 0);
    }

    #[test]
    fn selection_des_proxies() {
        let list: Vec<String> = ["/car/body/render", "/car/body/proxy", "/car/wheel/proxyShape", "/car/wheel/proxyShape/bolt", "/set/floor"].iter().map(|s| s.to_string()).collect();
        let px = [false, true, true, true, false];
        let root = Outline::build(&list, &px);
        assert_eq!(root.proxies, 3);
        let mut prims = Vec::new();
        root.proxy_selection("", &mut prims);
        assert_eq!(prims, vec!["/car/body/proxy".to_string(), "/car/wheel".to_string()]);
        assert_eq!(chosen_below(&root, &prims, ""), 3);
        // the same meshes as the engine reads
        let ml = geo3d::MeshList { meshes: list.clone(), proxy: px.to_vec(), zup: false };
        assert_eq!(ml.chosen(&prims, false).len(), 3);
        assert_eq!(ml.chosen(&[], false).len(), 5);
        // proxies only: a group (or everything) gives its proxies
        assert_eq!(ml.chosen(&[], true).len(), 3);
        assert_eq!(ml.chosen(&["/car".to_string()], true), vec!["/car/body/proxy".to_string(), "/car/wheel/proxyShape".to_string(), "/car/wheel/proxyShape/bolt".to_string()]);
        let only: Vec<String> = list.iter().zip(&px).filter(|(_, p)| **p).map(|(m, _)| m.clone()).collect();
        assert_eq!(Outline::build(&only, &[true; 3]).count, 3);
    }
}
