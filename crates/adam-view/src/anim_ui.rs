//! Link between panel knobs and animation: the key button (a dot) at the end of each knob (or
//! Alt + click on its label) sets / removes a key at the current frame, the arrows on each side
//! of it go to the previous / next key, its right-click menu has every animation action (also
//! Ctrl + Shift + click on the label: remove all the animation); an animated knob is green
//! (brighter on a key), and changing it sets a key.
//!
//! Each knob must know which setting it represents (its path, see adam_engine::anim),
//! without rewriting the panels: when the selected node changes (or its panel changes
//! shape), the panel is drawn once, invisible, each setting tagged with a unique marker
//! value; each knob reads its marker there and the panel remembers "n-th knob = this path".
//!
//! Right-click on a knob: add, edit or remove an expression (knob_expr.rs); the expression
//! editor is a small window (`expr_window`).

use crate::i18n::{fill, t, t_dyn};
use adam_engine::anim::{get_path, node_value, set_node_value, set_path, Interp};
use adam_engine::knob_expr;
use eframe::egui;
use std::cell::RefCell;
use std::collections::HashMap;

/// Marker values: very large and negative, never those of a real setting.
const BASE: f32 = -1.0e37;
const STEP: f32 = 4.0e30;

fn sentinel(k: usize) -> f32 {
    BASE - k as f32 * STEP
}

fn decode(v: f32) -> Option<usize> {
    (v <= BASE * 0.99 && v.is_finite()).then(|| ((-v + BASE) / STEP).round() as usize)
}

pub enum Action {
    Toggle(String),
    Delete(String),
    Changed(String, f32),
    /// Linked node: the setting takes the master's value again (links).
    Revert(String),
    /// Open the expression editor on this setting.
    EditExpr(String),
    RemoveExpr(String),
    /// Go to this frame (previous / next key).
    Goto(f32),
    /// Shape of the segment leaving the key at the current frame.
    Interp(String, Interp),
    /// A setting dropped or pasted onto another (knob_gestures.rs): its value, its animation or
    /// a link. `from`: the source's settings (several for one knob of r, g, b, a).
    Paste { from_node: usize, from: Vec<String>, to: String, mode: adam_engine::knob_copy::CopyMode },
    /// Copy the setting's curve (0), expression (1) or a link to it (2), for another setting
    /// (anim_copy.rs).
    Copy(String, u8),
    /// Paste what was copied (keys, curve, expression, link) on this setting.
    PasteCopied(String),
    /// The setting gets a value of its own in this view of the scene (split off).
    SplitView(String, String),
    /// The setting takes the shared value again in this view (None: in every view).
    UnsplitView(String, Option<String>),
}

/// Colour of a knob driven by an expression (field background), and of one whose expression fails.
pub const EXPR_COLOR: egui::Color32 = egui::Color32::from_rgb(44, 62, 112);
pub const EXPR_ERROR_COLOR: egui::Color32 = egui::Color32::from_rgb(112, 40, 40);

/// The expression editor: node, setting, text being written, whether the setting had one.
struct Editor {
    node: usize,
    path: String,
    text: String,
    existed: bool,
    focus: bool,
}

#[derive(Default)]
struct State {
    /// Node of the current panel, and marking pass.
    node: Option<usize>,
    probing: bool,
    /// Marking: (path, real value) per marker.
    leaves: Vec<(String, f32)>,
    /// Marking result: n-th knob → (label, path).
    map: Vec<(String, String)>,
    map_node: Option<usize>,
    /// Current frame: knobs drawn (labels), counter.
    drawn: Vec<(String, String)>,
    idx: usize,
    /// Path → (animated, key at the current frame).
    states: HashMap<String, (bool, bool)>,
    /// Path → (expression, why it fails).
    exprs: HashMap<String, (String, Option<String>)>,
    actions: Vec<Action>,
    /// Marking must be redone (node changed, panel of a different shape).
    stale: bool,
    /// Linked node: its overridden settings (paths).
    overrides: Vec<String>,
    /// The next knob drives this many following settings too (`group_next`).
    group: usize,
    /// Path → the settings keyed with it (one knob for r, g, b, a: keyed together).
    siblings: HashMap<String, Vec<String>>,
    /// Current frame; path → frames of its keys, shape of its key at the current frame.
    frame: f32,
    keys: HashMap<String, Vec<f32>>,
    interps: HashMap<String, Interp>,
    /// Frame asked by a knob's arrows (taken by the application after the panel).
    goto: Option<f32>,
    /// Why the last paste on a knob was refused (taken by the application after the panel).
    paste_error: Option<String>,
    /// The scene's views; path → the views where the setting has a value of its own.
    views: Vec<String>,
    split: HashMap<String, Vec<String>>,
}

thread_local! {
    static S: RefCell<State> = RefCell::new(State::default());
    static ED: RefCell<Option<Editor>> = const { RefCell::new(None) };
}

/// Before the panel of node `id`: returns true if this pass is a marking pass (the panel must
/// then be drawn invisible). The node's settings are tagged during this pass.
/// Marking pass in progress (values replaced by markers): a panel whose shape
/// depends on the values must then keep the one from the last normal pass.
pub fn probing() -> bool {
    S.with(|s| s.borrow().probing)
}

pub fn begin(graph: &mut adam_engine::Graph, id: Option<usize>) -> bool {
    let frame = graph.frame as f32;
    S.with(|s| {
        let mut s = s.borrow_mut();
        s.node = id;
        s.idx = 0;
        s.drawn.clear();
        s.actions.clear();
        s.states.clear();
        s.exprs.clear();
        s.group = 0;
        s.siblings.clear();
        s.keys.clear();
        s.interps.clear();
        s.frame = frame;
        let Some(id) = id else {
            s.probing = false;
            return false;
        };
        s.overrides = graph.get(id).filter(|n| n.link.is_some()).map(|n| n.overrides.iter().cloned().collect()).unwrap_or_default();
        s.views = graph.views.clone();
        s.split = graph.get(id).map(|n| n.split_views.iter().map(|(p, sv)| (p.clone(), sv.views.keys().cloned().collect())).collect()).unwrap_or_default();
        if let Some(n) = graph.get(id) {
            for (p, c) in &n.anim {
                if !c.keys.is_empty() {
                    s.states.insert(p.clone(), (true, c.key_at(frame).is_some()));
                    s.keys.insert(p.clone(), c.keys.iter().map(|k| k.frame).collect());
                    if let Some(i) = c.key_at(frame) {
                        s.interps.insert(p.clone(), c.keys[i].interp);
                    }
                }
                if c.has_expr() {
                    s.exprs.insert(p.clone(), (c.expr.clone(), graph.expr_error(id, p).cloned()));
                }
            }
        }
        s.probing = s.stale || s.map_node != Some(id);
        if !s.probing {
            return false;
        }
        if std::env::var_os("GEAR_COMP_PROBE_LOG").is_some() {
            note!("panel located (node {id})");
        }
        // marking: each float of the node gets a marker value
        let Some(n) = graph.get_mut(id) else { return false };
        let mut v = node_value(n);
        let mut leaves = Vec::new();
        collect(&v, String::new(), &mut leaves);
        for (k, (p, _)) in leaves.iter().enumerate() {
            set_path(&mut v, p, sentinel(k));
        }
        if !set_node_value(n, &v) {
            s.probing = false;
            return false;
        }
        s.leaves = leaves;
        true
    })
}

/// Floats of a JSON value (integers — lists, indices, counters — are not animated).
fn collect(v: &serde_json::Value, path: String, out: &mut Vec<(String, f32)>) {
    match v {
        serde_json::Value::Number(x) if x.is_f64() => out.push((path, x.as_f64().unwrap_or(0.0) as f32)),
        serde_json::Value::Array(a) => {
            for (i, x) in a.iter().enumerate() {
                collect(x, format!("{path}/{i}"), out);
            }
        }
        serde_json::Value::Object(m) => {
            for (k, x) in m {
                // tracked or imported samples are data, not settings
                if k == "samples" {
                    continue;
                }
                collect(x, format!("{path}/{}", k.replace('~', "~0").replace('/', "~1")), out);
            }
        }
        _ => {}
    }
}

/// Called by a knob at the start of its drawing: restores the real value (marking) and returns its
/// path, if known, with its state (animated, key here).
pub fn knob(label: &str, v: &mut f32) -> Option<(String, bool, bool)> {
    S.with(|s| {
        let mut s = s.borrow_mut();
        let group = std::mem::take(&mut s.group);
        s.node?;
        let idx = s.idx;
        s.idx += 1;
        let path = if s.probing {
            // knob without marker (setting outside the node: brush, viewer…): kept without a path
            let found = decode(*v).and_then(|k| s.leaves.get(k).cloned());
            let p = match found {
                Some((p, real)) => {
                    *v = real;
                    p
                }
                None => String::new(),
            };
            s.drawn.push((label.to_string(), p.clone()));
            if p.is_empty() {
                return None;
            }
            p
        } else {
            s.drawn.push((label.to_string(), String::new()));
            let (l, p) = s.map.get(idx)?;
            if l != label || p.is_empty() {
                return None;
            }
            p.clone()
        };
        // one knob for several channels (`…/0` then `…/1`, `…/2`…): keyed together
        if group > 0 {
            if let Some((base, k)) = path.rsplit_once('/').and_then(|(b, k)| Some((b, k.parse::<usize>().ok()?))) {
                let sib = (k + 1..=k + group).map(|j| format!("{base}/{j}")).collect();
                s.siblings.insert(path.clone(), sib);
            }
        }
        let (a, k) = s.states.get(&path).copied().unwrap_or((false, false));
        Some((path, a, k))
    })
}

/// The node whose panel is being drawn (not during the marking pass).
pub fn node() -> Option<usize> {
    S.with(|s| {
        let s = s.borrow();
        s.node.filter(|_| !s.probing)
    })
}

/// The settings the knob of `path` stands for: its own, then those keyed with it (`group_next`).
pub fn group_of(path: &str) -> Vec<String> {
    S.with(|s| std::iter::once(path.to_string()).chain(s.borrow().siblings.get(path).into_iter().flatten().cloned()).collect())
}

/// Frames of the keys before and after the current frame (closest ones) of setting `path`.
pub fn neighbours(path: &str) -> (Option<f32>, Option<f32>) {
    S.with(|s| {
        let s = s.borrow();
        let f = s.frame;
        let k = s.keys.get(path).map(|v| v.as_slice()).unwrap_or(&[]);
        let prev = k.iter().copied().filter(|&x| x < f - 0.5).max_by(|a, b| a.total_cmp(b));
        let next = k.iter().copied().filter(|&x| x > f + 0.5).min_by(|a, b| a.total_cmp(b));
        (prev, next)
    })
}

/// Shape of the segment leaving the key of `path` at the current frame, if there is one.
pub fn interp_here(path: &str) -> Option<Interp> {
    S.with(|s| s.borrow().interps.get(path).copied())
}

/// The frame a knob's arrows asked for (once).
pub fn take_goto() -> Option<i32> {
    S.with(|s| s.borrow_mut().goto.take()).map(|f| f.round() as i32)
}

/// Why the last paste on a knob was refused (once).
pub fn take_paste_error() -> Option<String> {
    S.with(|s| s.borrow_mut().paste_error.take())
}

/// The next knob stands for `n` more settings that follow its own (the r knob of a collapsed
/// r, g, b, a setting): its keys are set and removed on all of them, so the channels stay equal.
pub fn group_next(n: usize) {
    S.with(|s| s.borrow_mut().group = n);
}

/// The expression driving the knob of setting `path` (current panel), and why it fails.
pub fn expr_state(path: &str) -> Option<(String, Option<String>)> {
    S.with(|s| s.borrow().exprs.get(path).cloned())
}

/// Is this setting overridden on the panel's linked node?
pub fn overridden(path: &str) -> bool {
    S.with(|s| s.borrow().overrides.iter().any(|o| adam_engine::links::path_overlaps(o, path)))
}

/// The scene's views (empty: a scene without views).
pub fn scene_views() -> Vec<String> {
    S.with(|s| s.borrow().views.clone())
}

/// The views where the setting at `path` has a value of its own (empty: not split).
pub fn split_views(path: &str) -> Vec<String> {
    S.with(|s| s.borrow().split.get(path).cloned().unwrap_or_default())
}

pub fn push(a: Action) {
    S.with(|s| s.borrow_mut().actions.push(a));
}

/// After the panel: end of marking (real values everywhere), panel shape checked,
/// knob actions applied (keys).
pub fn end(graph: &mut adam_engine::Graph) {
    let (node, probing, leaves, actions) = S.with(|s| {
        let mut s = s.borrow_mut();
        let node = s.node.take();
        if s.probing {
            s.map = std::mem::take(&mut s.drawn);
            s.map_node = node;
            s.stale = false;
        } else if node.is_some() && s.map_node == node {
            // panel of a different shape (section collapsed, mode changed): new marking
            let same = s.drawn.len() == s.map.len() && s.drawn.iter().zip(&s.map).all(|(a, b)| a.0 == b.0);
            if !same {
                s.stale = true;
            }
        }
        (node, s.probing, std::mem::take(&mut s.leaves), std::mem::take(&mut s.actions))
    });
    let Some(id) = node else { return };
    let frame = graph.frame as f32;
    if probing {
        // all settings get their real value back (including those of other widgets)
        if let Some(n) = graph.get_mut(id) {
            let mut v = node_value(n);
            for (p, real) in &leaves {
                set_path(&mut v, p, *real);
            }
            set_node_value(n, &v);
        }
        return;
    }
    let mut removed = Vec::new();
    let mut pastes = Vec::new();
    for a in &actions {
        match a {
            Action::Revert(p) => graph.revert_override(id, p),
            Action::Copy(p, what) => {
                let _ = match what {
                    0 => crate::anim_copy::copy_curve(graph, id, p),
                    1 => crate::anim_copy::copy_expr(graph, id, p),
                    _ => crate::anim_copy::copy_link(graph, id, p),
                };
            }
            Action::PasteCopied(p) => {
                if let Err(e) = crate::anim_copy::paste_setting(graph, id, p, frame) {
                    S.with(|s| s.borrow_mut().paste_error = Some(e));
                }
            }
            Action::SplitView(p, v) => {
                graph.split_view(id, p, v);
            }
            Action::UnsplitView(p, v) => graph.unsplit_view(id, p, v.as_deref()),
            _ => {}
        }
    }
    let siblings = S.with(|s| s.borrow().siblings.clone());
    let Some(n) = graph.get_mut(id) else { return };
    let with_siblings = |p: &String| std::iter::once(p.clone()).chain(siblings.get(p).into_iter().flatten().cloned()).collect::<Vec<String>>();
    for a in actions {
        match a {
            Action::Toggle(p) => {
                // the knob's own setting decides: key here → removed everywhere, else set everywhere
                let remove = n.anim.get(&p).is_some_and(|c| c.key_at(frame).is_some());
                let v = node_value(n);
                for q in with_siblings(&p) {
                    let cur = get_path(&v, &q).unwrap_or(0.0);
                    let c = n.anim.entry(q.clone()).or_default();
                    if remove {
                        c.remove_key(frame);
                        if c.keys.is_empty() && !c.has_expr() {
                            n.anim.remove(&q);
                        }
                    } else {
                        c.set_key(frame, cur);
                    }
                }
            }
            Action::Delete(p) => {
                for q in with_siblings(&p) {
                    n.anim.remove(&q);
                }
            }
            Action::Revert(_) | Action::Copy(..) | Action::PasteCopied(_) | Action::SplitView(..) | Action::UnsplitView(..) => {}
            Action::Changed(p, x) => {
                // animated setting changed: key at the current frame (auto-key); an
                // expression gives the value, the knob does not
                for q in with_siblings(&p) {
                    if let Some(c) = n.anim.get_mut(&q).filter(|c| !c.has_expr()) {
                        c.set_key(frame, x);
                    }
                }
            }
            Action::Goto(f) => S.with(|s| s.borrow_mut().goto = Some(f)),
            Action::Interp(p, it) => {
                for q in with_siblings(&p) {
                    if let Some(c) = n.anim.get_mut(&q) {
                        if let Some(i) = c.key_at(frame) {
                            c.keys[i].interp = it;
                        }
                    }
                }
            }
            Action::EditExpr(p) => {
                let (text, existed) = n.anim.get(&p).filter(|c| c.has_expr()).map_or((String::new(), false), |c| (c.expr.clone(), true));
                ED.with(|e| *e.borrow_mut() = Some(Editor { node: id, path: p, text, existed, focus: true }));
            }
            Action::RemoveExpr(p) => removed.push(p),
            Action::Paste { from_node, from, to, mode } => pastes.push((from_node, from, with_siblings(&to), mode)),
        }
    }
    // the setting keeps the value it shows
    for p in &removed {
        let _ = graph.set_expression(id, p, "");
    }
    for (from_node, from, to, mode) in pastes {
        paste(graph, from_node, &from, id, &to, mode);
    }
}

/// Settings `from` of node `from_node` dropped or pasted onto settings `to` of node `id`. One knob
/// standing for several channels (r, g, b, a) gives each channel to the same one of the target
/// when both have as many, else its own to all of them. A refused link opens the expression
/// editor on it, which says why.
fn paste(graph: &mut adam_engine::Graph, from_node: usize, from: &[String], id: usize, to: &[String], mode: adam_engine::knob_copy::CopyMode) {
    for (k, dst) in to.iter().enumerate() {
        let Some(src) = (if from.len() == to.len() { from.get(k) } else { from.first() }) else { return };
        if from_node == id && src == dst {
            continue;
        }
        if graph.copy_setting(from_node, src, id, dst, mode).is_err() && mode == adam_engine::knob_copy::CopyMode::Link {
            let text = knob_expr::knob_name(graph, from_node, src);
            ED.with(|e| *e.borrow_mut() = Some(Editor { node: id, path: dst.clone(), text, existed: false, focus: true }));
            return;
        }
    }
}

/// Another node is selected, or the graph changed shape: marking at the next panel.
pub fn invalidate() {
    S.with(|s| s.borrow_mut().stale = true);
}

/// The expression editor (right-click on a knob > Add / Edit expression…), drawn every frame
/// while open: the text, its result at the current frame or why it fails, Apply / Remove.
pub fn expr_window(ctx: &egui::Context, graph: &mut adam_engine::Graph) {
    let Some(mut ed) = ED.with(|e| e.borrow_mut().take()) else { return };
    // node deleted, other scene: closed
    if graph.get(ed.node).is_none_or(|n| get_path(&node_value(n), &ed.path).is_none()) {
        return;
    }
    let name = knob_expr::knob_name(graph, ed.node, &ed.path);
    let frame = graph.frame;
    let (mut open, mut apply, mut remove, mut close) = (true, false, false, false);
    crate::guide_ui::floating(ctx, egui::Window::new(t("Expression")).id(egui::Id::new("adam_knob_expr")), [460.0, 280.0]).collapsible(false).resizable(true).default_width(460.0).open(&mut open).show(ctx, |ui| {
        ui.label(egui::RichText::new(&name).strong());
        let r = ui.add(egui::TextEdit::multiline(&mut ed.text).code_editor().desired_rows(3).desired_width(f32::INFINITY).hint_text("Transform1.translate.x * 2"));
        if ed.focus {
            r.request_focus();
            ed.focus = false;
        }
        // Ctrl+Enter: apply
        if r.has_focus() && ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Enter)) {
            apply = true;
        }
        // its result at the current frame, or why there is none
        if !ed.text.trim().is_empty() {
            match knob_expr::preview(graph, ed.node, &ed.path, &ed.text, frame as f32) {
                Ok(x) => ui.label(fill(t("= {} at frame {}"), &[&format!("{x:.4}"), &frame])),
                Err(e) => ui.colored_label(crate::theme::error(), t_dyn(&e)),
            };
        }
        ui.add_space(4.0);
        ui.weak(t("One expression, with the operators and functions of the Expression node. It reads frame, fps, time (frame / fps), curve (this setting's keys), pi, e, and other settings as Node.setting: Transform1.translate.x, Grade1.white[0], Merge1.params[0]; a setting of this node by its name alone."));
        ui.horizontal(|ui| {
            ui.weak(t("This setting in other expressions:"));
            ui.add(egui::Label::new(egui::RichText::new(&name).monospace()).selectable(true));
        });
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if crate::guide_ui::button(ui, "Apply").clicked() {
                apply = true;
            }
            if ed.existed && crate::guide_ui::button(ui, "Remove expression").clicked() {
                remove = true;
            }
            if crate::guide_ui::button(ui, "Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                close = true;
            }
        });
    });
    if apply || remove {
        // an empty text removes it too; a failing one is kept, shown in red on the knob
        let _ = graph.set_expression(ed.node, &ed.path, if remove { "" } else { &ed.text });
        graph.apply_anim(frame as f32);
        return;
    }
    if open && !close {
        ED.with(|e| *e.borrow_mut() = Some(ed));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The assistant links a setting to another node's by expression: the dependent node's value,
    /// hash and image follow when the setting it reads changes; a cycle is refused.
    #[test]
    fn expression_par_l_assistant() {
        use adam_engine::{Engine, NodeKind};
        use serde_json::json;
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        e.sources.push(adam_engine::Source::synthetic(256, 256));
        let rd = e.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let cat = crate::graph_ui::agent_catalog(&e);
        let call = |e: &mut Engine, name: &str, a: serde_json::Value| adam_engine::agent::call(e, &cat, name, &a);
        let id = |v: serde_json::Value| v["id"].as_u64().unwrap() as usize;
        let k = id(call(&mut e, "insert_node", json!({"after": rd, "type": "Exposure", "name": "Key"})).unwrap());
        let r = call(&mut e, "insert_node", json!({"after": k, "type": "Exposure"})).unwrap();
        let (d, d_name) = (id(r.clone()), r["name"].as_str().unwrap().to_string());
        const EXPO: &str = "/kind/ColorOp/grade/exposure";
        let r = call(&mut e, "set_expression", json!({"id": d, "path": "exposure", "expression": "Key.exposure * 2"})).unwrap();
        assert_eq!(r["path"], EXPO);
        assert_eq!(r["name"], format!("{d_name}.grade.exposure"));
        let before = call(&mut e, "image_stats", json!({"id": d})).unwrap();
        let h0 = e.graph.get(d).unwrap().hash;
        call(&mut e, "set_params", json!({"id": k, "changes": [{"path": EXPO, "value": 1.0}]})).unwrap();
        let after = call(&mut e, "image_stats", json!({"id": d})).unwrap();
        assert_ne!(e.graph.get(d).unwrap().hash, h0);
        assert_ne!(before, after);
        let det = call(&mut e, "node_details", json!({"id": d})).unwrap();
        assert_eq!(det["value"].pointer(EXPO), Some(&json!(2.0)));
        assert_eq!(det["expressions"][EXPO]["expression"], "Key.exposure * 2");
        // a cycle is refused, the setting stays as it was
        let err = call(&mut e, "set_expression", json!({"id": k, "path": EXPO, "expression": format!("{d_name}.exposure")})).unwrap_err();
        assert!(err.contains("cycle"), "{err}");
        assert!(e.graph.get(k).unwrap().anim.is_empty());
        // an unknown name is refused before anything changes
        assert!(call(&mut e, "set_expression", json!({"id": k, "path": EXPO, "expression": "Nobody.exposure"})).unwrap_err().contains("Nobody"));
        // removed: the setting keeps its value
        call(&mut e, "set_expression", json!({"id": d, "path": EXPO, "expression": ""})).unwrap();
        assert!(e.graph.get(d).unwrap().anim.is_empty());
    }

    /// Replays the gesture: right-click on a knob, click "Add expression…" in its menu: the
    /// editor opens on that setting.
    #[test]
    fn clic_droit_sur_un_reglage() {
        use adam_engine::NodeKind;
        let ctx = egui::Context::default();
        let mut g = adam_engine::Graph::default();
        let id = g.add("C", NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        let run = |g: &mut adam_engine::Graph, events: Vec<egui::Event>| -> egui::Rect {
            let mut raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0))),
                events,
                ..Default::default()
            };
            raw.time = Some(ctx.input(|i| i.time) + 0.1);
            let mut rect = egui::Rect::NOTHING;
            let _ = crate::test_frame(&ctx, raw, |ui| {
                let _ = begin(g, Some(id));
                let NodeKind::Chromatic(cp) = &mut g.get_mut(id).unwrap().kind else { panic!() };
                rect = crate::knob(ui, &mut cp.amount, 0.0..=1.0, "amount", 0.1).rect;
                end(g);
            });
            rect
        };
        let click = |g: &mut adam_engine::Graph, p: egui::Pos2, button: egui::PointerButton| {
            let m = egui::Modifiers::NONE;
            run(g, vec![egui::Event::PointerMoved(p)]);
            run(g, vec![egui::Event::PointerButton { pos: p, button, pressed: true, modifiers: m }]);
            run(g, vec![egui::Event::PointerButton { pos: p, button, pressed: false, modifiers: m }]);
            run(g, vec![]);
        };
        let r = run(&mut g, vec![]);
        run(&mut g, vec![]);
        click(&mut g, egui::pos2(r.right() - 20.0, r.center().y), egui::PointerButton::Secondary);
        let (_, entry, exact) = crate::guide_ui::locate("Add expression…").expect("menu entry drawn");
        assert!(exact);
        click(&mut g, entry.center(), egui::PointerButton::Primary);
        let open = ED.with(|e| e.borrow().as_ref().map(|ed| (ed.node, ed.path.clone())));
        assert_eq!(open, Some((id, "/kind/Chromatic/amount".to_string())));
        ED.with(|e| *e.borrow_mut() = None);
    }

    /// Right-click on a knob > Add expression… opens the editor; Apply sets the expression; the
    /// knob then ignores changes by hand.
    #[test]
    fn menu_et_editeur() {
        use adam_engine::NodeKind;
        let ctx = egui::Context::default();
        let mut g = adam_engine::Graph::default();
        let id = g.add("C", NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        const AMOUNT: &str = "/kind/Chromatic/amount";
        // Action::EditExpr, as the menu pushes it, opens the editor on that setting
        let _ = begin(&mut g, Some(id));
        end(&mut g);
        let _ = begin(&mut g, Some(id));
        push(Action::EditExpr(AMOUNT.into()));
        end(&mut g);
        ED.with(|e| {
            let mut e = e.borrow_mut();
            let ed = e.as_mut().expect("editor open");
            assert_eq!((ed.node, ed.path.as_str(), ed.existed), (id, AMOUNT, false));
            ed.text = "frame / 10".into();
        });
        // drawn once (open), the text is set as the expression by the engine call Apply makes
        let _ = crate::test_frame(&ctx, egui::RawInput::default(), |ui| expr_window(ui.ctx(), &mut g));
        assert!(ED.with(|e| e.borrow().is_some()));
        g.set_expression(id, AMOUNT, "frame / 10").unwrap();
        g.frame = 5;
        g.apply_anim(5.0);
        let _ = begin(&mut g, Some(id));
        assert_eq!(expr_state(AMOUNT).map(|s| s.0), Some("frame / 10".to_string()));
        // a change by hand: no key on an expression knob
        push(Action::Changed(AMOUNT.into(), 3.0));
        end(&mut g);
        assert!(g.get(id).unwrap().anim[AMOUNT].keys.is_empty());
        // Remove expression
        let _ = begin(&mut g, Some(id));
        push(Action::RemoveExpr(AMOUNT.into()));
        end(&mut g);
        assert!(!g.get(id).unwrap().anim.contains_key(AMOUNT));
        ED.with(|e| *e.borrow_mut() = None);
    }

    /// A setting pasted from another node (right-click menu): its value, a link by expression;
    /// one knob of several channels gives each channel to the same one; a refused link opens the
    /// editor on the target.
    #[test]
    fn paste_between_nodes_and_channels() {
        use adam_engine::knob_copy::CopyMode;
        use adam_engine::NodeKind;
        let mut g = adam_engine::Graph::default();
        let a = g.add("A", NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        let b = g.add("B", NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        if let NodeKind::Chromatic(cp) = &mut g.get_mut(a).unwrap().kind {
            cp.amount = 0.3;
            cp.chan_amount = [1.0, 2.0, 3.0];
        }
        let get = |g: &adam_engine::Graph, id: usize, p: &str| get_path(&node_value(g.get(id).unwrap()), p).unwrap();
        let _ = begin(&mut g, Some(b));
        end(&mut g);
        let _ = begin(&mut g, Some(b));
        assert_eq!(node(), Some(b));
        push(Action::Paste { from_node: a, from: vec!["/kind/Chromatic/amount".into()], to: "/kind/Chromatic/angle".into(), mode: CopyMode::Value });
        end(&mut g);
        assert_eq!(get(&g, b, "/kind/Chromatic/angle"), 0.3);
        let chans = |k: &str| (0..3).map(|i| format!("/kind/Chromatic/{k}/{i}")).collect::<Vec<_>>();
        paste(&mut g, a, &chans("chan_amount"), b, &chans("chan_angle"), CopyMode::Value);
        assert_eq!(chans("chan_angle").iter().map(|p| get(&g, b, p)).collect::<Vec<_>>(), vec![1.0, 2.0, 3.0]);
        paste(&mut g, a, &chans("chan_amount")[2..], b, &chans("chan_angle"), CopyMode::Link);
        assert_eq!(chans("chan_angle").iter().map(|p| get(&g, b, p)).collect::<Vec<_>>(), vec![3.0, 3.0, 3.0]);
        assert_eq!(g.get(b).unwrap().anim["/kind/Chromatic/chan_angle/1"].expr, "A.chan_amount[2]");
        // the link back would close a cycle: refused, the editor opens on it
        paste(&mut g, b, &chans("chan_angle")[..1], a, &chans("chan_amount")[2..], CopyMode::Link);
        assert!(!g.get(a).unwrap().anim.contains_key("/kind/Chromatic/chan_amount/2"));
        let open = ED.with(|e| e.borrow_mut().take().map(|ed| (ed.node, ed.path, ed.text)));
        assert_eq!(open, Some((a, "/kind/Chromatic/chan_amount/2".to_string(), "B.chan_angle[0]".to_string())));
    }

    #[test]
    fn reperes() {
        for k in [0usize, 1, 7, 100, 2000] {
            assert_eq!(decode(sentinel(k)), Some(k));
        }
        assert_eq!(decode(0.5), None);
        assert_eq!(decode(-1.0e30), None);
    }
}
