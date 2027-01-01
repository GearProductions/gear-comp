//! Linked nodes in the interface (engine side: adam_engine::links): the node menu
//! (Duplicate as linked, Link to…, Unlink, Duplicate for another shot…), the chain mark and
//! the dashed line to the master in the graph, the Properties banner, and the shot dialog.

use crate::gutter::Gutter;
use crate::graph_ui::GraphUi;
use crate::i18n::{fill, t};
use adam_engine::links::{linkable, sequence_of, ShotMatch, ShotPath};
use adam_engine::{Engine, NodeKind};
use egui::{Color32, Pos2, Stroke, Vec2};

/// Link colour (chain mark, dashed line, banner).
pub const LINK: Color32 = Color32::from_rgb(110, 190, 255);
/// Overridden setting (dot beside the knob).
pub const OVERRIDE: Color32 = Color32::from_rgb(255, 170, 60);
/// Clone colour (chain mark of a node sharing its settings both ways).
pub const CLONE: Color32 = Color32::from_rgb(240, 205, 90);

/// Right-click on a node.
pub fn node_menu(ui: &mut egui::Ui, gui: &mut GraphUi, engine: &mut Engine, id: usize) {
    let Some(n) = engine.graph.get(id) else { return };
    let can_link = linkable(&n.kind);
    let linked = n.link.is_some();
    if ui.add_enabled(can_link, egui::Button::new(t("Duplicate as linked")).shortcut_text("Alt+D")).clicked() {
        duplicate_linked(gui, engine);
        ui.close();
    }
    let cands = engine.graph.link_candidates(id);
    ui.add_enabled_ui(can_link && !cands.is_empty(), |ui| {
        ui.menu_button(t("Link to…"), |ui| {
            egui::ScrollArea::vertical().max_height(360.0).show_gutter(ui, |ui| {
                for m in cands {
                    let Some(mn) = engine.graph.get(m) else { continue };
                    let cur = engine.graph.master_of(id) == Some(m);
                    if ui.selectable_label(cur, &mn.name).clicked() {
                        let name = mn.name.clone();
                        gui.notice = Some(match engine.graph.link_to(id, m) {
                            Ok(()) => fill(t("{} linked to {}"), &[&engine.graph.get(id).map(|n| n.name.clone()).unwrap_or_default(), &name]),
                            Err(e) => t(e).to_string(),
                        });
                        gui.acted = true;
                        ui.close();
                    }
                }
            });
        });
    });
    if ui.add_enabled(linked, egui::Button::new(t("Unlink"))).on_hover_text(t("The node keeps its current settings and becomes independent")).clicked() {
        engine.graph.unlink(id);
        gui.acted = true;
        ui.close();
    }
    if let Some(m) = engine.graph.master_of(id) {
        if crate::guide_ui::button(ui, "Select the master").clicked() {
            gui.focus_node(m);
            ui.close();
        }
    }
    ui.separator();
    // groups, gizmos, Precomp and clones
    crate::groups_ui::node_menu(ui, gui, engine, id);
    ui.separator();
    if crate::guide_ui::button(ui, "Duplicate for another shot…").on_hover_text(t("Select a shot's branch (Read, compositing, Write): each chosen shot gets a copy reading its own render, the other nodes linked to these ones")).clicked() {
        open_shot_dialog(gui, engine);
        ui.close();
    }
}

/// Alt+D: a linked copy of each selected node, beside it, selected.
pub fn duplicate_linked(gui: &mut GraphUi, engine: &mut Engine) {
    let mut src: Vec<usize> = gui.selection.iter().copied().collect();
    if src.is_empty() {
        src.extend(gui.selected);
    }
    src.sort();
    let mut made = Vec::new();
    for s in src {
        if let Some(c) = engine.graph.duplicate_linked(s, [170.0, 30.0]) {
            made.push(c);
        }
    }
    if made.is_empty() {
        gui.notice = Some(t("Duplicate as linked: select nodes other than a Read").into());
        return;
    }
    engine.graph.sync_links();
    gui.selection = made.iter().copied().collect();
    gui.selected = made.last().copied();
    gui.notice = Some(fill(t("{} linked node(s) created"), &[&made.len()]));
    gui.acted = true;
}

/// Small chain (two rings) at the top left of a node.
fn chain(p: &egui::Painter, at: Pos2, s: f32, col: Color32) {
    let st = Stroke::new((1.4 * s).max(1.0), col);
    let r = 3.2 * s;
    p.circle_stroke(at + Vec2::new(-r * 0.7, r * 0.35), r, st);
    p.circle_stroke(at + Vec2::new(r * 0.7, -r * 0.35), r, st);
}

/// Graph overlay: chain mark on linked nodes (outline mark on masters), and a dashed line from a
/// linked node to its master while either is selected.
pub fn draw_marks(gui: &GraphUi, painter: &egui::Painter, engine: &Engine, origin: Pos2, z: f32) {
    let g = &engine.graph;
    let masters: std::collections::HashSet<u64> = g.nodes.iter().flatten().filter_map(|n| n.link).collect();
    let s = z.clamp(0.5, 1.5);
    // the nodes of the group shown
    for id in gui.view_ids(engine) {
        let n = g.get(id).unwrap();
        let r = gui.rect_for(origin, n);
        let at = r.left_top() + Vec2::new(-1.0, -1.0) * s * 4.0;
        if n.link.is_some() {
            painter.circle_filled(at, 7.5 * s, Color32::from_black_alpha(170));
            chain(painter, at, s, if n.is_clone { CLONE } else { LINK });
        } else if masters.contains(&n.uid) {
            painter.circle_filled(at, 7.5 * s, Color32::from_black_alpha(120));
            chain(painter, at, s, Color32::from_gray(200));
        }
        if let Some(m) = g.master_of(id).filter(|&m| gui.in_view(engine, m)) {
            if gui.selection.contains(&id) || gui.selection.contains(&m) {
                let mr = gui.rect_for(origin, g.get(m).unwrap());
                // from border to border: the line never crosses the node names
                let (a, b) = (edge(r, mr.center()), edge(mr, r.center()));
                let shapes = egui::Shape::dashed_line(&[a, b], Stroke::new(1.2, LINK.gamma_multiply(0.85)), 6.0 * s, 4.0 * s);
                painter.extend(shapes);
            }
        }
    }
}

/// Point where the segment from the centre of `r` towards `to` leaves `r`.
fn edge(r: egui::Rect, to: Pos2) -> Pos2 {
    let c = r.center();
    let d = to - c;
    let k = [(r.width() * 0.5 / d.x.abs().max(1e-3)), (r.height() * 0.5 / d.y.abs().max(1e-3))].into_iter().fold(1.0f32, f32::min);
    c + d * k
}

/// Properties: banner of a linked node (or of a master).
pub fn banner(ui: &mut egui::Ui, engine: &mut Engine, gui: &mut GraphUi) {
    let Some(id) = gui.selected else { return };
    let Some(n) = engine.graph.get(id) else { return };
    let master = engine.graph.master_of(id);
    let followers = engine.graph.linked_to(id);
    if master.is_none() && followers.is_empty() {
        return;
    }
    let n_over = n.overrides.len();
    egui::Frame::new().fill(LINK.gamma_multiply(0.18)).stroke(Stroke::new(1.0, LINK.gamma_multiply(0.7))).corner_radius(4.0).inner_margin(6.0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if let Some(m) = master {
            let mname = engine.graph.get(m).map(|n| n.name.clone()).unwrap_or_default();
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(LINK, egui::RichText::new(fill(t("Linked to {} · {} overrides"), &[&mname, &n_over])).strong());
            });
            ui.horizontal_wrapped(|ui| {
                if crate::guide_ui::small_button(ui, "Select the master").clicked() {
                    gui.focus_node(m);
                }
                if ui.add_enabled(n_over > 0, egui::Button::new(t("Revert all to master")).small()).clicked() {
                    engine.graph.revert_all_overrides(id);
                    gui.acted = true;
                }
                if crate::guide_ui::small_button(ui, "Unlink").on_hover_text(t("The node keeps its current settings and becomes independent")).clicked() {
                    engine.graph.unlink(id);
                    gui.acted = true;
                }
            });
            if n_over > 0 {
                ui.weak(t("Settings changed here are kept (orange dot); right-click a knob's label: Revert to master"));
            }
        } else {
            ui.colored_label(LINK, egui::RichText::new(fill(t("Master of {} linked node(s)"), &[&followers.len()])).strong());
            ui.weak(t("Its changes reach every linked node, except their overridden settings"));
        }
    });
    ui.add_space(4.0);
}

/// "Duplicate for another shot…" dialog.
pub struct ShotDialog {
    ids: Vec<usize>,
    read: usize,
    shot: String,
    version: String,
    shots: Vec<(ShotMatch, bool)>,
    filter: String,
}

pub fn open_shot_dialog(gui: &mut GraphUi, engine: &mut Engine) {
    let mut ids: Vec<usize> = gui.selection.iter().copied().filter(|&i| engine.graph.get(i).is_some()).collect();
    if ids.is_empty() {
        ids.extend(gui.selected);
    }
    ids.sort();
    let is_read = |i: usize| matches!(engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { path, .. }) if !path.is_empty());
    let read = gui.selected.filter(|&s| ids.contains(&s) && is_read(s)).or_else(|| ids.iter().copied().find(|&i| is_read(i)));
    let Some(read) = read else {
        gui.notice = Some(t("Duplicate for another shot: select the shot's branch, with its Read").into());
        return;
    };
    let Some(NodeKind::Read { path, .. }) = engine.graph.get(read).map(|n| n.kind.clone()) else { return };
    let Some(sp) = ShotPath::parse(&path) else {
        gui.notice = Some(fill(t("No sibling shot folders found next to {}"), &[&path]));
        return;
    };
    let shots: Vec<(ShotMatch, bool)> = sp.siblings().into_iter().map(|s| (s, false)).collect();
    let version = sp.version.map(|v| sp.parts[v].clone()).unwrap_or_default();
    gui.shot_dialog = Some(ShotDialog { ids, read, shot: sp.shot_name().to_string(), version, filter: sequence_of(sp.shot_name()).to_string(), shots });
}

pub fn shot_dialog(ctx: &egui::Context, gui: &mut GraphUi, engine: &mut Engine) {
    let Some(mut d) = gui.shot_dialog.take() else { return };
    let mut open = true;
    let mut go = false;
    let mut cancel = false;
    crate::guide_ui::floating(ctx, egui::Window::new(t("Duplicate for another shot")), [460.0, 320.0]).open(&mut open).collapsible(false).resizable(true).default_width(460.0).show(ctx, |ui| {
        ui.label(fill(t("Branch of {} node(s) from {} {}: each ticked shot gets a copy reading its render, the other nodes linked to these ones."), &[&d.ids.len(), &d.shot, &d.version]));
        ui.horizontal(|ui| {
            ui.label(t("Filter"));
            ui.add(egui::TextEdit::singleline(&mut d.filter).desired_width(140.0));
            let f = d.filter.to_lowercase();
            if crate::guide_ui::small_button(ui, "Select all").clicked() {
                for (s, on) in &mut d.shots {
                    *on = s.file.is_some() && s.shot.to_lowercase().contains(&f);
                }
            }
            if crate::guide_ui::small_button(ui, "Select none").clicked() {
                d.shots.iter_mut().for_each(|(_, on)| *on = false);
            }
        });
        ui.separator();
        let f = d.filter.to_lowercase();
        egui::ScrollArea::vertical().max_height(340.0).auto_shrink([false, true]).show_gutter(ui, |ui| {
            for (s, on) in d.shots.iter_mut().filter(|(s, _)| s.shot.to_lowercase().contains(&f)) {
                ui.horizontal(|ui| {
                    ui.add_enabled(s.file.is_some(), egui::Checkbox::new(on, &s.shot));
                    match &s.file {
                        None => {
                            ui.weak(t("no matching render"));
                        }
                        Some(_) if s.same_version => {
                            ui.label(&s.version);
                        }
                        Some(_) => {
                            ui.colored_label(OVERRIDE, fill(t("{} (no {}: highest version used)"), &[&s.version, &d.version]));
                        }
                    }
                });
            }
        });
        ui.separator();
        let n = d.shots.iter().filter(|(_, on)| *on).count();
        ui.horizontal(|ui| {
            if ui.add_enabled(n > 0, egui::Button::new(fill(t("Duplicate ({})"), &[&n]))).clicked() {
                go = true;
            }
            if crate::guide_ui::button(ui, "Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                cancel = true;
            }
        });
    });
    if go {
        let mut made = Vec::new();
        let mut errors = Vec::new();
        for (s, _) in d.shots.iter().filter(|(_, on)| *on) {
            let Some(file) = &s.file else { continue };
            match engine.duplicate_branch_for_shot(&d.ids, d.read, file, &s.shot) {
                Ok(c) => made.extend(c),
                Err(e) => errors.push(format!("{}: {e}", s.shot)),
            }
        }
        if !made.is_empty() {
            gui.selection = made.iter().copied().collect();
            gui.selected = made.first().copied();
        }
        gui.notice = Some(if errors.is_empty() {
            fill(t("{} node(s) created for the other shots (linked to this branch)"), &[&made.len()])
        } else {
            fill(t("{} node(s) created; {}"), &[&made.len(), &errors.join(", ")])
        });
        gui.acted = true;
        return;
    }
    if open && !cancel {
        gui.shot_dialog = Some(d);
    }
}
