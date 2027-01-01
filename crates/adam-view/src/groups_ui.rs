//! Groups in the graph (adam_engine::groups): Ctrl+G puts the selection into a Group node,
//! Ctrl+Enter opens it (the graph then shows its nodes, a breadcrumb leads back up; Ctrl+Enter
//! again, or a click on the breadcrumb, comes back out), Ctrl+Alt+G gives its nodes back.
//! A group's panel shows the settings of its nodes picked for it, under their own names.
//! Gizmos: a group saved as a file, inserted from the Node menu or the Tab search; an instance
//! follows its file until Convert to group (Ctrl+Shift+G). Ctrl+Alt+Shift+G puts copies of the
//! selection into a new group, the nodes themselves staying as they were. LiveGroup (Ctrl+L): a group whose nodes come from
//! a group file, read again when the file changes; Make editable, then Publish writes it back.
//! Precomp (Ctrl+Shift+P): the selected nodes go into a scene of their own that writes their
//! image, and a Precomp group reading those frames takes their place (Render runs it again).
//! Clones: Ctrl+K copies the selection as clones (Ctrl+V pastes them: their settings shared
//! both ways with the originals), Ctrl+Alt+Shift+K a Read too, Alt+Shift+K declones.

use crate::graph_ui::GraphUi;
use crate::i18n::{fill, t, t_dyn};
use adam_engine::groups::{file_stamp, knob_candidates, precomp_paths, GroupSource};
use adam_engine::{Engine, NodeKind};
use eframe::egui;
use std::path::{Path, PathBuf};

/// A group action of the menus (GraphCmd::Group).
#[derive(Clone, Debug, PartialEq)]
pub enum GroupCmd {
    Collapse,
    /// Copies of the selection into a new group (the nodes stay).
    CopyToGroup,
    /// The selected gizmos become ordinary groups.
    GizmoToGroup,
    Expand,
    Enter,
    Leave,
    LiveGroup,
    Precomp,
    /// Copy as clones; `true`: Reads too (force clone).
    CopyClones(bool),
    Declone,
    SaveGizmo,
    Gizmo(crate::toolsets::Toolset),
}

/// What a group action needs from the window: a file to choose, the scene's place, a render.
#[derive(Clone, Debug, PartialEq)]
pub enum GroupReq {
    LiveGroup(Vec<usize>),
    Publish(usize),
    Precomp(Vec<usize>),
    RenderPrecomp(usize),
    SaveGizmo(usize),
}

/// The nodes an action works on: the selection, else the last clicked node, in the graph shown.
fn targets(gui: &GraphUi, engine: &Engine) -> Vec<usize> {
    let mut v: Vec<usize> = gui.selection.iter().copied().collect();
    if v.is_empty() {
        v.extend(gui.selected);
    }
    v.retain(|&i| gui.in_view(engine, i));
    v.sort_unstable();
    v
}

fn group_source(engine: &Engine, id: usize) -> Option<&GroupSource> {
    match engine.graph.get(id).map(|n| &n.kind) {
        Some(NodeKind::Group(gp)) => Some(&gp.source),
        _ => None,
    }
}

/// Every frame, before the graph is drawn: the groups opened are still there (an undo, a
/// deletion), none of them locked (a gizmo's nodes are its file's); a node selected elsewhere
/// (the search, an agent) inside a group opens it; new nodes and notes go into the group shown.
pub fn settle_view(gui: &mut GraphUi, engine: &mut Engine) {
    let mut parent = 0u64;
    let mut keep = 0;
    for &u in &gui.group_path {
        let ok = engine.graph.find_uid(u).and_then(|i| engine.graph.get(i)).is_some_and(|n| n.group == parent && matches!(&n.kind, NodeKind::Group(gp) if !gp.source.locked()));
        if !ok {
            break;
        }
        parent = u;
        keep += 1;
    }
    if keep < gui.group_path.len() {
        gui.group_path.truncate(keep);
        gui.frame_all_pending = true;
    }
    // a node to be framed (Ctrl+F, an agent) inside a group: its group opened
    if gui.frame_pending {
        if let Some(n) = gui.selected.and_then(|s| engine.graph.get(s)).filter(|n| n.group != gui.open_group()) {
            let path = engine.graph.group_path(n.group);
            let open = path.iter().all(|&u| engine.graph.find_uid(u).and_then(|i| group_source(engine, i)).is_some_and(|s| !s.locked()));
            if open {
                gui.group_path = path;
            }
        }
    }
    engine.graph.open_group = gui.open_group();
    gui.notes.group = gui.open_group();
}

/// The keys of groups, clones, LiveGroup and Precomp, the graph hovered and no text typed.
pub fn handle_group_keys(gui: &mut GraphUi, ui: &egui::Ui, engine: &mut Engine, at: [f32; 2]) {
    use crate::shortcuts::{pressed, Act};
    // (the actions of the Node Graph context of the key table: keys set in the Settings)
    let cmd = ui.input(|i| {
        [
            (Act::GroupSelection, GroupCmd::Collapse),
            (Act::ExpandGroup, GroupCmd::Expand),
            (Act::OpenGroup, GroupCmd::Enter),
            (Act::LiveGroup, GroupCmd::LiveGroup),
            (Act::Precomp, GroupCmd::Precomp),
            (Act::CopyAsClones, GroupCmd::CopyClones(false)),
            (Act::ForceClone, GroupCmd::CopyClones(true)),
            (Act::Declone, GroupCmd::Declone),
            (Act::GizmoToGroup, GroupCmd::GizmoToGroup),
            (Act::CopyToGroup, GroupCmd::CopyToGroup),
        ]
        .into_iter()
        .find(|(a, _)| pressed(i, *a))
        .map(|(_, c)| c)
    });
    if let Some(c) = cmd {
        // Ctrl+Enter: opens the selected group, else comes back out of the one shown
        let c = match c {
            GroupCmd::Enter if selected_group(gui, engine).is_none() && !gui.group_path.is_empty() => GroupCmd::Leave,
            c => c,
        };
        command(gui, ui.ctx(), engine, c, at);
    }
}

/// The Group node selected in the graph shown.
fn selected_group(gui: &GraphUi, engine: &Engine) -> Option<usize> {
    gui.selected.filter(|&s| gui.in_view(engine, s) && matches!(engine.graph.get(s).map(|n| &n.kind), Some(NodeKind::Group(_))))
}

/// Runs a group action (keys, menus). `at`: where a gizmo goes (graph point) without a selected
/// node to put it under.
pub fn command(gui: &mut GraphUi, ctx: &egui::Context, engine: &mut Engine, c: GroupCmd, at: [f32; 2]) {
    let ids = targets(gui, engine);
    match c {
        GroupCmd::Collapse => match engine.graph.collapse_to_group(&ids) {
            Ok(g) => {
                gui.selection = [g].into_iter().collect();
                gui.selected = Some(g);
                gui.notice = Some(fill(t("{} node(s) grouped (Ctrl+Enter: open the group)"), &[&ids.len()]));
                gui.acted = true;
            }
            Err(e) => gui.notice = Some(t_dyn(&e)),
        },
        GroupCmd::CopyToGroup => match engine.graph.copy_to_group(&ids) {
            Ok(g) => {
                engine.resolve_reads();
                gui.selection = [g].into_iter().collect();
                gui.selected = Some(g);
                gui.notice = Some(fill(t("{} node(s) copied into a new group (Ctrl+Enter: open it)"), &[&ids.len()]));
                gui.acted = true;
            }
            Err(e) => gui.notice = Some(t_dyn(&e)),
        },
        GroupCmd::GizmoToGroup => {
            let n = convert_gizmos(engine, &ids);
            gui.notice = Some(if n == 0 { t("Convert to group: select a gizmo").into() } else { fill(t("{} gizmo(s) converted to groups: their nodes are the scene's now"), &[&n]) });
            gui.acted |= n > 0;
        }
        GroupCmd::Expand => {
            let groups: Vec<usize> = ids.iter().copied().filter(|&i| matches!(engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Group(_)))).collect();
            if groups.is_empty() {
                gui.notice = Some(t("Expand group: select a group").into());
                return;
            }
            let mut back = Vec::new();
            for g in groups {
                match engine.graph.expand_group(g) {
                    Ok(v) => back.extend(v),
                    Err(e) => gui.notice = Some(t_dyn(&e)),
                }
            }
            if !back.is_empty() {
                engine.resolve_reads();
                gui.selection = back.iter().copied().collect();
                gui.selected = back.last().copied();
                gui.notice = Some(fill(t("{} node(s) taken out of their group"), &[&back.len()]));
                gui.acted = true;
            }
        }
        GroupCmd::Enter => {
            let Some(g) = selected_group(gui, engine) else {
                gui.notice = Some(t("Open group: select a group").into());
                return;
            };
            match group_source(engine, g) {
                Some(GroupSource::Gizmo { .. }) => gui.notice = Some(t("A gizmo's nodes are its file's: Convert to group (its panel) to edit them").into()),
                Some(GroupSource::Live { editable: false, .. }) => gui.notice = Some(t("A LiveGroup's nodes are its file's: Make editable (its panel) to edit them").into()),
                Some(GroupSource::Precomp { .. }) => gui.notice = Some(t("A Precomp reads the frames of its own scene: open that scene to change it").into()),
                _ => {
                    let uid = engine.graph.get(g).map(|n| n.uid).unwrap_or(0);
                    gui.group_path.push(uid);
                    gui.selection.clear();
                    gui.selected = None;
                    gui.frame_all_pending = true;
                    engine.graph.open_group = uid;
                }
            }
        }
        GroupCmd::Leave => leave_to(gui, engine, gui.group_path.len().saturating_sub(1)),
        GroupCmd::LiveGroup => gui.group_request = Some(GroupReq::LiveGroup(ids)),
        GroupCmd::Precomp => {
            if ids.is_empty() {
                gui.notice = Some(t("Precomp: select the nodes to precompose first").into());
            } else {
                gui.group_request = Some(GroupReq::Precomp(ids));
            }
        }
        GroupCmd::CopyClones(force) => match engine.graph.copy_as_clones(&ids, force) {
            Some(text) => {
                ctx.copy_text(text);
                gui.notice = Some(fill(t("{} node(s) copied as clones (Ctrl+V: paste them)"), &[&ids.len()]));
            }
            None => gui.notice = Some(t("Copy as clones: select nodes first").into()),
        },
        GroupCmd::Declone => {
            let clones: Vec<usize> = ids.iter().copied().filter(|&i| engine.graph.get(i).is_some_and(|n| n.link.is_some())).collect();
            for &i in &clones {
                engine.graph.unlink(i);
            }
            gui.notice = Some(if clones.is_empty() { t("Declone: select clones").into() } else { fill(t("{} node(s) made independent"), &[&clones.len()]) });
            gui.acted |= !clones.is_empty();
        }
        GroupCmd::SaveGizmo => match selected_group(gui, engine) {
            Some(g) => gui.group_request = Some(GroupReq::SaveGizmo(g)),
            None => gui.notice = Some(t("Save as gizmo: select a group").into()),
        },
        GroupCmd::Gizmo(ts) => {
            let prev = gui.selected;
            if let Some(g) = insert_gizmo(gui, engine, &ts, at) {
                gui.put_under(engine, prev, &[g]);
            }
        }
    }
}

/// The gizmos among `ids` become ordinary groups: their nodes are the scene's, no longer their
/// file's (the key, the menu and the gizmo panel's button). Returns how many.
pub fn convert_gizmos(engine: &mut Engine, ids: &[usize]) -> usize {
    let mut n = 0;
    for &i in ids {
        if let Some(NodeKind::Group(gp)) = engine.graph.get_mut(i).map(|n| &mut n.kind) {
            if matches!(gp.source, GroupSource::Gizmo { .. }) {
                gp.source = GroupSource::Local;
                n += 1;
            }
        }
    }
    n
}

/// Back up to level `depth` of the groups opened (0: the top level), the group left selected.
fn leave_to(gui: &mut GraphUi, engine: &mut Engine, depth: usize) {
    if depth >= gui.group_path.len() {
        return;
    }
    let left = gui.group_path[depth];
    gui.group_path.truncate(depth);
    engine.graph.open_group = gui.open_group();
    let g = engine.graph.find_uid(left);
    gui.selection = g.into_iter().collect();
    gui.selected = g;
    gui.frame_pending = true;
}

/// A gizmo inserted into the graph shown, its top-left corner at `at`. Returns its node (None: the
/// notice says why).
pub fn insert_gizmo(gui: &mut GraphUi, engine: &mut Engine, ts: &crate::toolsets::Toolset, at: [f32; 2]) -> Option<usize> {
    let file = match adam_engine::Graph::load(&ts.path) {
        Ok(f) => f,
        Err(e) => {
            gui.notice = Some(fill(t("{}: {}"), &[&ts.path.display(), &e]));
            return None;
        }
    };
    engine.graph.open_group = gui.open_group();
    let Some(g) = engine.graph.insert_group_file(&file, at) else {
        gui.notice = Some(fill(t("{}: this file holds no group"), &[&ts.path.display()]));
        return None;
    };
    let path = ts.path.to_string_lossy().to_string();
    let stamp = file_stamp(&ts.path).unwrap_or_default();
    if let Some(n) = engine.graph.get_mut(g) {
        n.name = ts.name.clone();
        if let NodeKind::Group(gp) = &mut n.kind {
            gp.source = GroupSource::Gizmo { name: ts.name.clone(), path, stamp };
        }
    }
    let name = engine.graph.unique_name(&ts.name);
    if let Some(n) = engine.graph.get_mut(g) {
        n.name = name;
    }
    engine.resolve_reads();
    gui.selection = [g].into_iter().collect();
    gui.selected = Some(g);
    gui.acted = true;
    Some(g)
}

/// The group entries of a node's right-click menu.
pub fn node_menu(ui: &mut egui::Ui, gui: &mut GraphUi, engine: &mut Engine, id: usize) {
    let is_group = matches!(engine.graph.get(id).map(|n| &n.kind), Some(NodeKind::Group(_)));
    let is_clone = engine.graph.get(id).is_some_and(|n| n.link.is_some());
    let mut cmd = None;
    if ui.add(egui::Button::new(t("Group selection")).shortcut_text(crate::shortcuts::menu_label(crate::shortcuts::Act::GroupSelection))).clicked() {
        cmd = Some(GroupCmd::Collapse);
    }
    if is_group {
        if ui.add(egui::Button::new(t("Open group")).shortcut_text(crate::shortcuts::menu_label(crate::shortcuts::Act::OpenGroup))).clicked() {
            cmd = Some(GroupCmd::Enter);
        }
        if ui.add(egui::Button::new(t("Expand group")).shortcut_text(crate::shortcuts::menu_label(crate::shortcuts::Act::ExpandGroup))).clicked() {
            cmd = Some(GroupCmd::Expand);
        }
        if crate::guide_ui::button(ui, "Save as gizmo…").clicked() {
            cmd = Some(GroupCmd::SaveGizmo);
        }
    }
    if ui.add(egui::Button::new(t("Copy as clones")).shortcut_text(crate::shortcuts::menu_label(crate::shortcuts::Act::CopyAsClones))).clicked() {
        cmd = Some(GroupCmd::CopyClones(false));
    }
    if is_clone && ui.add(egui::Button::new(t("Declone")).shortcut_text(crate::shortcuts::menu_label(crate::shortcuts::Act::Declone))).clicked() {
        cmd = Some(GroupCmd::Declone);
    }
    if let Some(c) = cmd {
        // the menu's node selected with the rest
        if !gui.selection.contains(&id) {
            gui.selection = [id].into_iter().collect();
        }
        gui.selected = Some(id);
        let at = engine.graph.get(id).map(|n| n.pos).unwrap_or_default();
        command(gui, ui.ctx(), engine, c, at);
        ui.close();
    }
}

/// Inside a group: the way back up (Top › group › group), each name a button, on the top
/// left of the graph, and a frame round it in the group colour.
pub fn breadcrumb(gui: &mut GraphUi, ui: &mut egui::Ui, engine: &mut Engine, rect: egui::Rect) {
    if gui.group_path.is_empty() {
        return;
    }
    ui.painter().rect_stroke(rect.shrink(1.0), 0.0, egui::Stroke::new(2.0, GROUP_COLOR), egui::StrokeKind::Inside);
    let names: Vec<String> = gui.group_path.iter().map(|&u| engine.graph.find_uid(u).and_then(|i| engine.graph.get(i)).map(|n| n.name.clone()).unwrap_or_default()).collect();
    let mut go: Option<usize> = None;
    egui::Area::new(ui.id().with("group_breadcrumb")).fixed_pos(rect.left_top() + egui::vec2(8.0, 8.0)).show(ui.ctx(), |ui| {
        egui::Frame::popup(ui.style()).show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.small_button(t("Top level")).on_hover_text(t("Back to the top level of the scene")).clicked() {
                    go = Some(0);
                }
                for (k, name) in names.iter().enumerate() {
                    ui.weak("›");
                    let last = k + 1 == names.len();
                    let r = ui.add_enabled(!last, egui::Button::new(egui::RichText::new(name).color(GROUP_COLOR)).small());
                    if r.clicked() {
                        go = Some(k + 1);
                    }
                }
                ui.weak(t("(Ctrl+Enter: back up)"));
            });
        });
    });
    if let Some(d) = go {
        leave_to(gui, engine, d);
    }
}

/// The colour of groups (frame of an opened group, its breadcrumb).
pub const GROUP_COLOR: egui::Color32 = egui::Color32::from_rgb(120, 190, 235);

/// The panel of a Group, Input or Output node (after its common settings).
pub fn panel(app: &mut crate::App, ui: &mut egui::Ui, id: usize) {
    let Some(n) = app.engine.graph.get(id) else { return };
    match &n.kind {
        NodeKind::GroupInput(ip) => {
            ui.label(fill(t("Input {} of the group: brings in what its input {} receives."), &[&(ip.number + 1), &(ip.number + 1)]));
            return;
        }
        NodeKind::GroupOutput => {
            crate::guide_ui::label(ui, "Output of the group: its image is the group's.");
            return;
        }
        NodeKind::Group(_) => {}
        _ => return,
    }
    let NodeKind::Group(gp) = &n.kind else { return };
    let source = gp.source.clone();
    let inputs = gp.inputs;
    let count = app.engine.graph.children(n.uid).len();
    ui.label(fill(t("Group: {} node(s), {} input(s)"), &[&count, &inputs]));
    let mut req: Option<GroupReq> = None;
    ui.horizontal_wrapped(|ui| {
        match &source {
            GroupSource::Local => {}
            GroupSource::Gizmo { name, path, .. } => {
                ui.label(fill(t("Gizmo: {}"), &[name])).on_hover_text(path.as_str());
                let tip = format!("{} ({})", t("Its nodes become the scene's, to edit: it no longer follows the gizmo file"), crate::shortcuts::menu_label(crate::shortcuts::Act::GizmoToGroup));
                if crate::guide_ui::button(ui, "Convert to group").on_hover_text(tip).clicked() {
                    convert_gizmos(&mut app.engine, &[id]);
                }
            }
            GroupSource::Live { path, editable, .. } => {
                ui.label(fill(t("LiveGroup: {}"), &[path]));
                if *editable {
                    if crate::guide_ui::button(ui, "Publish").on_hover_text(t("Writes its nodes into its file, which it follows again")).clicked() {
                        req = Some(GroupReq::Publish(id));
                    }
                } else if crate::guide_ui::button(ui, "Make editable").on_hover_text(t("Its nodes can be edited in the scene; Publish writes them back into its file")).clicked() {
                    if let Some(NodeKind::Group(gp)) = app.engine.graph.get_mut(id).map(|n| &mut n.kind) {
                        if let GroupSource::Live { editable, .. } = &mut gp.source {
                            *editable = true;
                        }
                    }
                }
                if crate::guide_ui::button(ui, "Reload").clicked() {
                    let p = PathBuf::from(path);
                    app.message = match app.engine.graph.reload_group_file(id, &p) {
                        Ok(()) => {
                            app.engine.resolve_reads();
                            fill(t("Reloaded: {}"), &[&p.display()])
                        }
                        Err(e) => t_dyn(&e),
                    };
                }
            }
            GroupSource::Precomp { scene, first, last, .. } => {
                ui.label(fill(t("Precomp: {} (frames {}-{})"), &[scene, first, last]));
                if crate::guide_ui::button(ui, "Render").on_hover_text(t("Renders its scene again in the background (see the Renders panel)")).clicked() {
                    req = Some(GroupReq::RenderPrecomp(id));
                }
                if crate::guide_ui::button(ui, "Reload frames").clicked() {
                    let reads: Vec<usize> = app.engine.graph.descendants(id).into_iter().filter(|&i| matches!(app.engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. }))).collect();
                    for r in reads {
                        app.engine.reload_read(r);
                    }
                }
            }
        }
    });
    ui.horizontal_wrapped(|ui| {
        let locked = source.locked();
        if crate::guide_ui::button_enabled(ui, !locked, "Open group").on_hover_text(crate::shortcuts::menu_label(crate::shortcuts::Act::OpenGroup)).clicked() {
            app.graph_ui.selected = Some(id);
            command(&mut app.graph_ui, ui.ctx(), &mut app.engine, GroupCmd::Enter, [0.0, 0.0]);
        }
        if crate::guide_ui::button(ui, "Expand group").on_hover_text(crate::shortcuts::menu_label(crate::shortcuts::Act::ExpandGroup)).clicked() {
            app.graph_ui.selection = [id].into_iter().collect();
            app.graph_ui.selected = Some(id);
            command(&mut app.graph_ui, ui.ctx(), &mut app.engine, GroupCmd::Expand, [0.0, 0.0]);
        }
        if crate::guide_ui::button(ui, "Save as gizmo…").clicked() {
            req = Some(GroupReq::SaveGizmo(id));
        }
    });
    if req.is_some() {
        app.graph_ui.group_request = req;
    }
    knobs_editor(app, ui, id, source.locked());
}

fn set_source(app: &mut crate::App, id: usize, s: GroupSource) {
    if let Some(NodeKind::Group(gp)) = app.engine.graph.get_mut(id).map(|n| &mut n.kind) {
        gp.source = s;
    }
}

/// The settings of the group's nodes shown on its panel: their values, names, removal, and the
/// list to add more from.
fn knobs_editor(app: &mut crate::App, ui: &mut egui::Ui, id: usize, locked: bool) {
    use serde_json::Value;
    ui.separator();
    crate::guide_ui::label(ui, "Settings shown on the group");
    let knobs = app.engine.graph.group_knobs(id);
    if knobs.is_empty() {
        ui.weak(t("(none: add some below, from the group's nodes)"));
    }
    let mut remove: Option<usize> = None;
    let mut renamed: Option<(usize, String)> = None;
    let mut set: Option<(adam_engine::groups::GroupKnob, Value)> = None;
    for (k, (knob, node)) in knobs.iter().enumerate() {
        let Some(v) = app.engine.graph.knob_value(knob) else { continue };
        let node_name = app.engine.graph.get(*node).map(|n| n.name.clone()).unwrap_or_default();
        ui.horizontal(|ui| {
            let mut label = knob.label.clone();
            let r = ui.add(egui::TextEdit::singleline(&mut label).desired_width(110.0)).on_hover_text(fill(t("{} of {}"), &[&knob.path, &node_name]));
            if r.changed() {
                renamed = Some((k, label));
            }
            match &v {
                Value::Number(x) => {
                    let mut f = x.as_f64().unwrap_or(0.0);
                    let whole = x.is_i64() || x.is_u64();
                    let r = if whole { ui.add(egui::DragValue::new(&mut f).speed(1.0).fixed_decimals(0)) } else { ui.add(egui::DragValue::new(&mut f).speed(0.01)) };
                    if r.changed() {
                        let nv = if whole { Value::from(f.round() as i64) } else { serde_json::Number::from_f64(f).map(Value::Number).unwrap_or(Value::Null) };
                        set = Some((knob.clone(), nv));
                    }
                }
                Value::Bool(bv) => {
                    let mut b = *bv;
                    if ui.checkbox(&mut b, "").changed() {
                        set = Some((knob.clone(), Value::Bool(b)));
                    }
                }
                Value::String(s) => {
                    let mut s = s.clone();
                    if ui.add(egui::TextEdit::singleline(&mut s).desired_width(160.0)).changed() {
                        set = Some((knob.clone(), Value::String(s)));
                    }
                }
                other => {
                    ui.weak(other.to_string());
                }
            }
            if ui.small_button("✕").on_hover_text(t("Remove from the group's panel")).clicked() {
                remove = Some(k);
            }
        });
    }
    if let Some((k, v)) = set {
        app.engine.graph.set_knob_value(&k, v);
    }
    if let Some(NodeKind::Group(gp)) = app.engine.graph.get_mut(id).map(|n| &mut n.kind) {
        // (by place among those whose node is still there, as listed)
        let live: Vec<usize> = gp.knobs.iter().enumerate().filter(|(_, kn)| knobs.iter().any(|(k2, _)| k2 == *kn)).map(|(i, _)| i).collect();
        if let Some((k, label)) = renamed {
            if let Some(&i) = live.get(k) {
                gp.knobs[i].label = label;
            }
        }
        if let Some(k) = remove {
            if let Some(&i) = live.get(k) {
                gp.knobs.remove(i);
            }
        }
    }
    // add: a node of the group, then one of its settings (a gizmo's too: its panel is the way to set it)
    let uid = app.engine.graph.get(id).map(|n| n.uid).unwrap_or(0);
    let nodes: Vec<usize> = app.engine.graph.children(uid).into_iter().filter(|&i| app.engine.graph.get(i).is_some_and(|n| !n.kind.is_group_route())).collect();
    let mut add: Option<(usize, String)> = None;
    ui.add_enabled_ui(!nodes.is_empty(), |ui| {
        crate::guide_ui::menu_button(ui, "Add a setting", |ui| {
            for &i in &nodes {
                let Some(n) = app.engine.graph.get(i) else { continue };
                let cands = knob_candidates(n);
                ui.menu_button(n.name.clone(), |ui| {
                    egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
                        for c in cands.iter().take(400) {
                            if ui.button(c.as_str()).clicked() {
                                add = Some((i, c.clone()));
                                ui.close();
                            }
                        }
                    });
                });
            }
        });
    });
    if locked {
        ui.weak(t("A gizmo or LiveGroup keeps the values set here when its file is read again."));
    }
    if let Some((node, path)) = add {
        app.engine.graph.expose_knob(node, &path, "");
    }
}

impl crate::App {
    /// Every frame: the group actions waiting for the window (a file to choose, a render),
    /// and the gizmos and LiveGroups whose file changed, read again (checked once a second).
    pub(crate) fn groups_tick(&mut self, ctx: &egui::Context) {
        if let Some(r) = self.graph_ui.group_request.take() {
            match r {
                GroupReq::LiveGroup(ids) => self.make_live_group(ids),
                GroupReq::Publish(id) => self.publish_live_group(id),
                GroupReq::Precomp(ids) => self.make_precomp(ids),
                GroupReq::RenderPrecomp(id) => self.render_precomp(id),
                GroupReq::SaveGizmo(id) => self.save_gizmo(id),
            }
        }
        let now = ctx.input(|i| i.time);
        if now - self.groups_checked < 1.0 {
            return;
        }
        self.groups_checked = now;
        let follow: Vec<(usize, PathBuf)> = self
            .engine
            .graph
            .ids()
            .filter_map(|i| {
                let (path, stamp) = group_source(&self.engine, i)?.followed_file()?;
                let p = PathBuf::from(path);
                let now = file_stamp(&p)?;
                (now != stamp).then_some((i, p))
            })
            .collect();
        for (i, p) in follow {
            match self.engine.graph.reload_group_file(i, &p) {
                Ok(()) => {
                    self.engine.resolve_reads();
                    let name = self.engine.graph.get(i).map(|n| n.name.clone()).unwrap_or_default();
                    self.message = fill(t("{}: its file changed, read again"), &[&name]);
                }
                Err(e) => {
                    // (not read again until the file changes once more)
                    if let Some(NodeKind::Group(gp)) = self.engine.graph.get_mut(i).map(|n| &mut n.kind) {
                        if let GroupSource::Gizmo { stamp, .. } | GroupSource::Live { stamp, .. } = &mut gp.source {
                            *stamp = file_stamp(&p).unwrap_or_default();
                        }
                    }
                    self.message = t_dyn(&e);
                }
            }
        }
    }

    /// The folder files of the scene go into by default: beside the scene, else the user's.
    fn scene_dir(&self) -> PathBuf {
        self.graph_path.as_deref().and_then(Path::parent).map(Path::to_path_buf).unwrap_or_else(adam_core::platform::config_dir)
    }

    /// Ctrl+L: the selected group (or the selection put into one) becomes a LiveGroup, its
    /// nodes written into a group file chosen now.
    fn make_live_group(&mut self, ids: Vec<usize>) {
        let single = (ids.len() == 1).then(|| ids[0]).filter(|&i| matches!(self.engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Group(gp)) if gp.source.is_local()));
        let name = single.and_then(|g| self.engine.graph.get(g)).map(|n| n.name.clone()).unwrap_or_else(|| "LiveGroup".into());
        let dialog = rfd::FileDialog::new()
            .set_title(t("LiveGroup file"))
            .set_directory(self.scene_dir())
            .set_file_name(format!("{name}.{}", adam_core::scene::EXT))
            .add_filter(t("Gear Comp scene"), &crate::any_case(&adam_core::scene::EXTENSIONS));
        let Some(path) = dialog.save_file() else { return };
        let path = match adam_core::scene::destination(&path) {
            Ok(p) => p,
            Err(there) => {
                self.message = fill(t("{} already exists: not overwritten"), &[&there.display()]);
                return;
            }
        };
        let g = match single {
            Some(g) => g,
            None => match self.engine.graph.collapse_to_group(&ids) {
                Ok(g) => g,
                Err(e) => {
                    self.message = t_dyn(&e);
                    return;
                }
            },
        };
        if let Err(e) = self.engine.graph.save_group_file(g, &path) {
            self.message = t_dyn(&e);
            return;
        }
        let stamp = file_stamp(&path).unwrap_or_default();
        set_source(self, g, GroupSource::Live { path: path.to_string_lossy().to_string(), editable: false, stamp });
        self.graph_ui.selection = [g].into_iter().collect();
        self.graph_ui.selected = Some(g);
        self.message = fill(t("LiveGroup: its nodes are read from {}"), &[&path.display()]);
    }

    /// Publish: an editable LiveGroup's nodes written into its file, which it follows again.
    fn publish_live_group(&mut self, id: usize) {
        let Some(GroupSource::Live { path, .. }) = group_source(&self.engine, id).cloned() else { return };
        let p = PathBuf::from(&path);
        match self.engine.graph.save_group_file(id, &p) {
            Ok(()) => {
                let stamp = file_stamp(&p).unwrap_or_default();
                set_source(self, id, GroupSource::Live { path, editable: false, stamp });
                self.message = fill(t("Published: {}"), &[&p.display()]);
            }
            Err(e) => self.message = t_dyn(&e),
        }
    }

    /// Save as gizmo: the group written into the user's gizmo folder (the name chosen now);
    /// it becomes an instance of that gizmo.
    fn save_gizmo(&mut self, id: usize) {
        let name = self.engine.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
        let dir = self.graph_ui.gizmos.user_dir();
        let _ = std::fs::create_dir_all(dir);
        let exts = adam_core::scene::GIZMO_EXTENSIONS;
        let suggested = self.graph_ui.gizmos.user_path(&name);
        let dialog = rfd::FileDialog::new()
            .set_title(t("Save as gizmo"))
            .set_directory(dir)
            .set_file_name(suggested.file_name().unwrap_or_default().to_string_lossy())
            .add_filter(t("Gizmo"), &crate::any_case(&exts));
        let Some(mut path) = dialog.save_file() else { return };
        let existing = path.is_file();
        if !existing || !path.extension().is_some_and(|x| exts.iter().any(|e| x.eq_ignore_ascii_case(e))) {
            path.set_extension(exts[0]);
            // Only replace an existing gizmo if it was selected in the dialog.
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            let other = self.graph_ui.gizmos.user_path(&stem);
            if path.exists() || (path.parent() == Some(dir) && other.exists()) {
                self.message = fill(t("{} already exists: not overwritten"), &[&stem]);
                return;
            }
        }
        match self.engine.graph.save_group_file(id, &path) {
            Ok(()) => {
                let gname = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or(name);
                let stamp = file_stamp(&path).unwrap_or_default();
                set_source(self, id, GroupSource::Gizmo { name: gname.clone(), path: path.to_string_lossy().to_string(), stamp });
                self.graph_ui.gizmos.refresh();
                self.message = fill(t("Gizmo saved: {} (Node menu › Gizmos, and the Tab search)"), &[&gname]);
            }
            Err(e) => self.message = t_dyn(&e),
        }
    }

    /// Ctrl+Shift+P: the selected nodes written into a scene of their own (beside this one,
    /// in precomp/<name>) with a Write, replaced by a Precomp group reading its frames; its
    /// render starts in the background.
    fn make_precomp(&mut self, ids: Vec<usize>) {
        if self.graph_path.is_none() && !self.save_scene(false) {
            self.message = t("Precomp: save the scene first (its precomp goes beside it)").into();
            return;
        }
        let Some(main) = self.graph_path.clone() else { return };
        let (scene, write, end) = match self.engine.graph.precomp_scene(&ids, "") {
            Ok(r) => r,
            Err(e) => {
                self.message = t_dyn(&e);
                return;
            }
        };
        let end_name = self.engine.graph.get(end).map(|n| n.name.clone()).unwrap_or_default();
        let name = format!("Precomp_{}", end_name.replace(|c: char| !c.is_ascii_alphanumeric() && c != '_', "_"));
        let (file, frames) = precomp_paths(&main, &name);
        let mut scene = scene;
        let w = scene.ids().find(|&i| scene.get(i).is_some_and(|n| n.name == write));
        if let Some(w) = w {
            if let Some(NodeKind::Write { path, .. }) = scene.get_mut(w).map(|n| &mut n.kind) {
                *path = frames.clone();
            }
        }
        let range = self.engine.frame_range_of(end).or(self.engine.graph.in_out).or(self.engine.graph.anim_range).unwrap_or((self.engine.graph.frame.max(1), self.engine.graph.frame.max(1)));
        if let Some(d) = file.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Err(e) = scene.save(&file) {
            self.message = fill(t("{}: {}"), &[&file.display(), &e]);
            return;
        }
        match self.engine.graph.replace_by_precomp(&ids, end, &file.to_string_lossy(), &write, &frames, range) {
            Ok(g) => {
                self.engine.resolve_reads();
                self.graph_ui.selection = [g].into_iter().collect();
                self.graph_ui.selected = Some(g);
                self.render_precomp(g);
            }
            Err(e) => self.message = t_dyn(&e),
        }
    }

    /// A Precomp's scene rendered in the background, as its Write would be.
    fn render_precomp(&mut self, id: usize) {
        let Some(GroupSource::Precomp { scene, write, first, last }) = group_source(&self.engine, id).cloned() else { return };
        let scene = PathBuf::from(scene);
        let g = match adam_engine::Graph::load(&scene) {
            Ok(g) => g,
            Err(e) => {
                self.message = fill(t("{}: {}"), &[&scene.display(), &e]);
                return;
            }
        };
        let output = g.ids().find_map(|i| g.get(i).filter(|n| n.name == write)).and_then(|n| match &n.kind {
            NodeKind::Write { path, .. } => Some(path.clone()),
            _ => None,
        });
        let Some(output) = output else {
            self.message = fill(t("Precomp: its scene has no Write {}"), &[&write]);
            return;
        };
        let copy = crate::render_queue::copy_path(&scene, |p| p.exists());
        if let Err(e) = g.save(&copy) {
            self.message = fill(t("Background render: the scene copy could not be written: {}"), &[&e]);
            return;
        }
        let (first, last) = (first.min(last), first.max(last));
        let args = crate::render_queue::job_args(&copy, &scene, &write, first, last, false);
        self.render_queue.enqueue(write, output, first, last, copy, args);
        self.show_tab(crate::Tab::Renders);
        self.message = t("Precomp: its render is queued (Renders panel); Reload frames on its panel when it is done").into();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::Graph;

    fn gui() -> GraphUi {
        let mut g = GraphUi::new(None);
        g.gizmos = crate::toolsets::Library::gizmos(std::env::temp_dir().join("adam_no_gizmos"), Vec::new());
        g
    }

    /// Opening a group shows its nodes; an undo that removes the group brings the view back up.
    #[test]
    fn opened_group_follows_the_graph() {
        let Ok((mut engine, _, _)) = adam_render::headless_engine(64) else { return };
        let r = engine.graph.add("Read1", NodeKind::read(usize::MAX, String::new()), vec![], [0.0, 0.0]);
        let b = engine.graph.add("Blur1", NodeKind::Blur, vec![Some(r)], [0.0, 100.0]);
        let g = engine.graph.collapse_to_group(&[b]).unwrap();
        let mut ui = gui();
        ui.selected = Some(g);
        let ctx = egui::Context::default();
        command(&mut ui, &ctx, &mut engine, GroupCmd::Enter, [0.0, 0.0]);
        settle_view(&mut ui, &mut engine);
        let shown = ui.view_ids(&engine);
        assert!(shown.contains(&b) && !shown.contains(&r) && !shown.contains(&g));
        // a node made now goes into the group
        let n = engine.graph.add("Grade1", NodeKind::Grade, vec![None], [0.0, 0.0]);
        assert_eq!(engine.graph.get(n).unwrap().group, engine.graph.get(g).unwrap().uid);
        // the group gone (an undo): back at the top
        engine.graph.remove(g);
        settle_view(&mut ui, &mut engine);
        assert!(ui.group_path.is_empty());
        assert_eq!(engine.graph.open_group, 0);
    }

    /// A gizmo cannot be opened; Convert to group (source Local) lets it.
    #[test]
    fn gizmos_are_not_opened() {
        let Ok((mut engine, _, _)) = adam_render::headless_engine(64) else { return };
        let b = engine.graph.add("Blur1", NodeKind::Blur, vec![None], [0.0, 100.0]);
        let g = engine.graph.collapse_to_group(&[b]).unwrap();
        if let Some(NodeKind::Group(gp)) = engine.graph.get_mut(g).map(|n| &mut n.kind) {
            gp.source = GroupSource::Gizmo { name: "G".into(), path: String::new(), stamp: String::new() };
        }
        let mut ui = gui();
        ui.selected = Some(g);
        let ctx = egui::Context::default();
        command(&mut ui, &ctx, &mut engine, GroupCmd::Enter, [0.0, 0.0]);
        assert!(ui.group_path.is_empty());
        if let Some(NodeKind::Group(gp)) = engine.graph.get_mut(g).map(|n| &mut n.kind) {
            gp.source = GroupSource::Local;
        }
        command(&mut ui, &ctx, &mut engine, GroupCmd::Enter, [0.0, 0.0]);
        assert_eq!(ui.group_path.len(), 1);
        command(&mut ui, &ctx, &mut engine, GroupCmd::Leave, [0.0, 0.0]);
        assert!(ui.group_path.is_empty());
        assert_eq!(ui.selected, Some(g));
    }

    /// A grouped chain renders the image of the same chain ungrouped.
    #[test]
    fn a_group_renders_as_its_nodes() {
        let Ok((mut engine, _, _)) = adam_render::headless_engine(256) else { return };
        let cp = adam_engine::ConstantParams { color: [0.2, 0.4, 0.6, 1.0], width: 64, height: 64 };
        let src = engine.graph.add("Const", NodeKind::Constant(Box::new(cp)), vec![], [0.0, 0.0]);
        let gr = engine.graph.add("Grade1", NodeKind::Grade, vec![Some(src)], [0.0, 100.0]);
        let bl = engine.graph.add("Blur1", NodeKind::Blur, vec![Some(gr)], [0.0, 200.0]);
        engine.graph.rehash(&engine.sources);
        let before = engine.read_pixels(bl, "rgba", 0, 0, 8, 8).2;
        assert!(before.iter().any(|p| p[0] > 0.0));
        let g = engine.graph.collapse_to_group(&[gr, bl]).unwrap();
        engine.graph.rehash(&engine.sources);
        assert_eq!(engine.read_pixels(g, "rgba", 0, 0, 8, 8).2, before);
        // saved and read back: the same image
        let text = engine.graph.file_text().unwrap();
        engine.graph = Graph::from_ron_str(&text).unwrap();
        engine.graph.rehash(&engine.sources);
        assert_eq!(engine.read_pixels(g, "rgba", 0, 0, 8, 8).2, before);
    }
}
