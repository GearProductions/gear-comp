//! OpenFX plug-ins in the window: the scan of the plug-in folders at startup (on a thread of its
//! own, each binary described by `gear-comp-ofx-host` beside the program, the results cached in the
//! data folder), the plug-ins as catalogue entries (Node > OFX, Tab search), their nodes' tag and
//! panel (the plug-in's parameters, editable and animatable). Plug-ins that failed to describe
//! are listed in the session log only. The plug-ins render in `gear-comp-ofx-host` processes too
//! (adam-engine's ofx_node.rs), never in the window's.

use crate::i18n::{fill, t, t_dyn};
use adam_engine::{NodeKind, OfxParams, OfxValue};
use adam_ofx::{ParamDesc, PluginDesc};
use eframe::egui;
use std::sync::{Arc, Mutex};

/// The window, refreshed when the scan ends (its plug-ins in the menus, the OFX nodes that
/// waited for it evaluated again).
static WINDOW: std::sync::OnceLock<egui::Context> = std::sync::OnceLock::new();

/// Gives the scan the window to refresh when it ends.
pub fn repaint_on_scan(ctx: &egui::Context) {
    let _ = WINDOW.set(ctx.clone());
}

/// The cache of descriptions, in the machine's data folder.
pub fn cache_file() -> std::path::PathBuf {
    adam_core::platform::data_dir().join("ofx_plugins.json")
}

/// Starts the scan on a thread of its own (startup is not slowed); `GEAR_COMP_NO_OFX=1` leaves the
/// plug-ins out.
pub fn start_scan() {
    // the add-ons' bundles join the folders searched, and their programs' nodes the plug-ins
    adam_engine::addons::start();
    if std::env::var("GEAR_COMP_NO_OFX").is_ok_and(|v| v == "1") {
        adam_core::session_log::line("ofx", "OpenFX plug-ins left out (GEAR_COMP_NO_OFX=1)");
        adam_ofx::registry::set(Arc::default());
        return;
    }
    let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf())) else { return };
    // the nodes' renders wait for this scan rather than scan again
    adam_ofx::registry::mark_scanning();
    let spawned = std::thread::Builder::new().name("ofx-scan".into()).spawn(move || {
        adam_core::platform::lower_thread_priority();
        let t0 = std::time::Instant::now();
        let opts = adam_ofx::ScanOptions::standard(&dir, Some(cache_file()));
        let r = adam_ofx::scan(&opts);
        for n in &r.notes {
            adam_core::session_log::line("ofx", n);
        }
        for f in &r.failures {
            let which = match f.index {
                Some(i) if f.id.is_empty() => format!("{} (plug-in {i})", f.binary),
                Some(i) => format!("{} (plug-in {i}, {})", f.binary, f.id),
                None => f.binary.clone(),
            };
            adam_core::session_log::line("ofx", &format!("not available: {which}: {}", f.reason));
        }
        if r.binaries > 0 {
            adam_core::session_log::line(
                "ofx",
                &format!(
                    "{} plug-in(s) from {} binary(ies), {} from the cache, {} failed, in {:.1} s",
                    r.plugins.len(),
                    r.binaries,
                    r.from_cache,
                    r.failures.len(),
                    t0.elapsed().as_secs_f64()
                ),
            );
        }
        adam_ofx::registry::set(Arc::new(r.plugins));
        if let Some(ctx) = WINDOW.get() {
            ctx.request_repaint();
        }
    });
    if let Err(e) = spawned {
        adam_core::session_log::line("ofx", &format!("scan not started: {e}"));
        adam_ofx::registry::set(Arc::default());
    }
}

/// The plug-ins found so far. While the scan runs, and in a program that makes none, the add-ons'
/// nodes alone: their manifests describe them.
pub fn plugins() -> Arc<Vec<PluginDesc>> {
    adam_ofx::registry::get().unwrap_or_else(|| {
        adam_engine::addons::start();
        adam_ofx::registry::added()
    })
}

/// Names given to the catalogue, kept for the session (the catalogue holds `&'static str`).
static NAMES: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

fn intern(name: &str) -> &'static str {
    let mut v = NAMES.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(s) = v.iter().find(|s| **s == name) {
        return s;
    }
    let s: &'static str = Box::leak(name.to_string().into_boxed_str());
    v.push(s);
    s
}

/// A new node of plug-in `p`: in its first context Gear Comp hosts, one input per input clip.
pub fn node_kind(p: &PluginDesc) -> NodeKind {
    let kind = if adam_engine::addon_programs::is_addon(p) { NodeKind::Addon } else { NodeKind::Ofx };
    kind(Box::new(OfxParams {
        plugin: p.id.clone(),
        version: [p.version_major, p.version_minor],
        label: p.label.clone(),
        context: p.context.clone(),
        inputs: p.clips.iter().filter(|c| c.name != "Output").map(|c| c.name.clone()).collect(),
        ..Default::default()
    }))
}

/// The catalogue name of each plug-in: its label, "label (OFX)" or "label (add-on)" when a node or another entry
/// has that name, "label (id)" when even that is taken.
fn named(plugins: &[PluginDesc], taken: &[&str]) -> Vec<(&'static str, usize)> {
    let mut used: Vec<String> = taken.iter().map(|s| s.to_lowercase()).collect();
    let mut out = Vec::new();
    for (i, p) in plugins.iter().enumerate() {
        let label = p.label.trim();
        let candidates = [
            label.to_string(),
            format!("{label} ({})", if adam_engine::addon_programs::is_addon(p) { "add-on" } else { "OFX" }),
            format!("{label} ({})", p.id),
            format!("{label} ({} v{}.{})", p.id, p.version_major, p.version_minor),
        ];
        if let Some(name) = candidates.into_iter().find(|c| !c.is_empty() && !used.contains(&c.to_lowercase())) {
            used.push(name.to_lowercase());
            out.push((intern(&name), i));
        }
    }
    let mut known = ENTRY_PLUGIN.lock().unwrap_or_else(|p| p.into_inner());
    for &(name, i) in &out {
        if !known.iter().any(|(n, id)| *n == name && *id == plugins[i].id) {
            known.retain(|(n, _)| *n != name);
            known.push((name, plugins[i].id.clone()));
        }
    }
    out
}

/// The plug-ins as catalogue entries (Node menu, Tab search, the agents' node types).
pub fn catalog_entries(taken: &[&str]) -> Vec<(&'static str, NodeKind)> {
    let plugins = plugins();
    named(plugins.as_slice(), taken).into_iter().map(|(n, i)| (n, node_kind(&plugins[i]))).collect()
}

/// The Node > OFX menu: the catalogue's OFX entries (`entries`: name and colour, as the Node
/// menu has them) by their plug-in's grouping: (grouping, its entries), the groupings in
/// alphabetical order, the plug-ins without one first; each entry with its plug-in's
/// "id vX.Y" for its hover text.
pub fn menu_groups<C: Copy>(entries: &[(&'static str, C)]) -> Vec<(String, Vec<(&'static str, C, String)>)> {
    let plugins = plugins();
    let taken = ENTRY_PLUGIN.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let mut groups: std::collections::BTreeMap<String, Vec<(&'static str, C, String)>> = Default::default();
    for &(name, c) in entries {
        let p = taken.iter().find(|(n, _)| *n == name).and_then(|(_, id)| plugins.iter().find(|p| &p.id == id));
        let (group, idv) = p.map(|p| (p.group_path().join(" / "), p.id_version())).unwrap_or_default();
        groups.entry(group).or_default().push((name, c, idv));
    }
    groups.into_iter().collect()
}

/// The plug-in of each catalogue name given (`named`).
static ENTRY_PLUGIN: Mutex<Vec<(&'static str, String)>> = Mutex::new(Vec::new());

/// Where a node's plug-in is from: an add-on's program, or an OpenFX plug-in.
fn origin(op: &OfxParams, addon: bool) -> String {
    fill(if addon { t("Add-on: {}") } else { t("OpenFX plug-in: {}") }, &[&op.id_version()])
}

/// The text of an OFX node's tag, or an add-on's: which one, and whether this computer has it.
pub fn tag_text(op: &OfxParams, addon: bool) -> String {
    let found = plugins().iter().any(|p| p.id == op.plugin);
    let mut s = origin(op, addon);
    if !found {
        s.push('\n');
        s.push_str(t("Not found on this computer."));
    }
    s
}

/// An OFX or add-on's node's base name: its plug-in's label without spaces (Gain3).
pub fn node_base_name(kind: &NodeKind) -> Option<String> {
    let (NodeKind::Ofx(op) | NodeKind::Addon(op)) = kind else { return None };
    let base: String = op.label.chars().filter(|c| c.is_alphanumeric()).collect();
    (!base.is_empty()).then_some(base)
}

/// The Properties panel of an OFX node, or of an add-on's (`addon`): the plug-in, why it passes its input through when it
/// does (`error`), and its parameters as it describes them, editable (numbers animatable like
/// any setting, colours with the colour picker, a double-click back to the default).
pub fn panel(ui: &mut egui::Ui, node: usize, op: &mut OfxParams, addon: bool, error: Option<&str>) {
    let all = plugins();
    let desc = adam_ofx::registry::find(&all, &op.plugin, op.version[0]);
    ui.label(egui::RichText::new(if op.label.is_empty() { op.plugin.clone() } else { op.label.clone() }).strong());
    ui.weak(origin(op, addon));
    if let Some(e) = error {
        ui.add(egui::Label::new(egui::RichText::new(t_dyn(e)).color(crate::theme::error())).wrap());
    }
    let Some(d) = desc else {
        if addon {
            ui.add(egui::Label::new(t("The add-on that brings this node is not installed, or is switched off.")).wrap());
        } else if !all.is_empty() || !adam_ofx::registry::scanning() {
            ui.add(egui::Label::new(t("Not found on this computer.")).wrap());
        }
        return;
    };
    if d.version_major != op.version[0] {
        ui.add(egui::Label::new(fill(t("This computer has version {}.{} of the plug-in."), &[&d.version_major, &d.version_minor])).wrap());
    }
    if !d.description.trim().is_empty() {
        ui.add(egui::Label::new(egui::RichText::new(d.description.trim()).weak()).wrap());
    }
    let mut group = String::new();
    for p in d.params.iter().filter(|p| !p.secret && p.kind != "Page") {
        if p.kind == "Group" {
            continue;
        }
        // a group's title before its first parameter
        if p.parent != group {
            group = p.parent.clone();
            if !group.is_empty() {
                let title = d.params.iter().find(|g| g.name == group).map(|g| g.label.clone()).unwrap_or_else(|| group.clone());
                ui.add_space(4.0);
                ui.label(egui::RichText::new(title).strong());
            }
        }
        param_widget(ui, node, op, p);
    }
}

/// A number of a description (its default, range): the first one of a list.
fn number(v: &serde_json::Value, k: usize) -> Option<f64> {
    match v {
        serde_json::Value::Array(a) => a.get(k).and_then(|x| x.as_f64()),
        v => v.as_f64(),
    }
}

/// The range of component `k`'s bar: the display range when the plug-in gives one, else its
/// limits, else 0..1.
fn bar_range(p: &ParamDesc, k: usize) -> std::ops::RangeInclusive<f32> {
    let finite = |v: Option<f64>| v.filter(|x| x.is_finite() && x.abs() < 1e15);
    let lo = finite(number(&p.display_min, k)).or_else(|| finite(number(&p.min, k))).unwrap_or(0.0);
    let hi = finite(number(&p.display_max, k)).or_else(|| finite(number(&p.max, k))).unwrap_or(lo.max(0.0) + 1.0);
    let hi = if hi > lo { hi } else { lo + 1.0 };
    lo as f32..=hi as f32
}

/// The default numbers of a parameter (`n` of them).
fn default_numbers(p: &ParamDesc, n: usize) -> Vec<f64> {
    (0..n).map(|k| number(&p.default, k).or_else(|| p.default.as_bool().map(|b| b as i32 as f64)).unwrap_or(0.0)).collect()
}

/// The number of values of a parameter type.
fn components(kind: &str) -> usize {
    match kind {
        "Double2D" | "Integer2D" => 2,
        "Double3D" | "Integer3D" | "RGB" => 3,
        "RGBA" => 4,
        _ => 1,
    }
}

/// One parameter's widget; its value written into the node (always: the numbers in the scene
/// are the ones the animation keys).
fn param_widget(ui: &mut egui::Ui, node: usize, op: &mut OfxParams, p: &ParamDesc) {
    let hint = |r: egui::Response| if p.hint.is_empty() { r } else { r.on_hover_text(&p.hint) };
    match p.kind.as_str() {
        "Double" | "Integer" | "Double2D" | "Integer2D" | "Double3D" | "Integer3D" | "RGB" | "RGBA" => {
            let n = components(&p.kind);
            let entry = op.values.entry(p.name.clone()).or_insert_with(|| OfxValue::Number(default_numbers(p, n)));
            if !matches!(entry, OfxValue::Number(v) if v.len() == n) {
                *entry = OfxValue::Number(default_numbers(p, n));
            }
            let OfxValue::Number(v) = entry else { return };
            let defaults = default_numbers(p, n);
            let integer = p.kind.starts_with("Integer");
            if p.kind == "RGB" || p.kind == "RGBA" {
                ui.horizontal(|ui| {
                    let lw = (ui.available_width() * 0.32).clamp(60.0, 160.0);
                    ui.allocate_ui_with_layout(egui::vec2(lw, 18.0), egui::Layout::right_to_left(egui::Align::Center), |ui| hint(ui.label(&p.label)));
                    let mut c = [v[0] as f32, v[1] as f32, v[2] as f32, v.get(3).copied().unwrap_or(1.0) as f32];
                    let max = (*bar_range(p, 0).end()).max(1.0);
                    if crate::color_picker::button(ui, egui::Id::new(("adam_ofx_color", node, &p.name)), &mut c, max, n == 4, &p.label) {
                        for (k, x) in c.iter().take(n).enumerate() {
                            v[k] = *x as f64;
                        }
                    }
                });
            }
            let names: &[&str] = match p.kind.as_str() {
                "RGB" | "RGBA" => &["r", "g", "b", "a"],
                _ => &["x", "y", "z"],
            };
            for k in 0..n {
                let label = if n == 1 { p.label.clone() } else { format!("{} {}", p.label, names[k]) };
                let mut x = v[k] as f32;
                let before = x;
                let r = if integer {
                    crate::knob_int(ui, &mut x, bar_range(p, k), &label, defaults[k] as f32)
                } else {
                    crate::knob(ui, &mut x, bar_range(p, k), &label, defaults[k] as f32)
                };
                hint(r);
                // (the animation's marking pass restores the real value through the knob too)
                if x != before || x != v[k] as f32 {
                    v[k] = x as f64;
                }
            }
        }
        "Boolean" => {
            let d = p.default.as_bool().unwrap_or(false);
            let entry = op.values.entry(p.name.clone()).or_insert(OfxValue::Bool(d));
            if !matches!(entry, OfxValue::Bool(_)) {
                *entry = OfxValue::Bool(d);
            }
            if let OfxValue::Bool(b) = entry {
                let r = ui.checkbox(b, &p.label);
                if r.double_clicked() {
                    *b = d;
                }
                hint(r);
            }
        }
        "Choice" => {
            let d = number(&p.default, 0).unwrap_or(0.0);
            let entry = op.values.entry(p.name.clone()).or_insert_with(|| OfxValue::Number(vec![d]));
            if !matches!(entry, OfxValue::Number(v) if v.len() == 1) {
                *entry = OfxValue::Number(vec![d]);
            }
            let OfxValue::Number(v) = entry else { return };
            let cur = (v[0].round().max(0.0) as usize).min(p.options.len().saturating_sub(1));
            ui.horizontal(|ui| {
                hint(ui.label(&p.label));
                let shown = p.options.get(cur).cloned().unwrap_or_default();
                crate::combo::show(ui, egui::ComboBox::from_id_salt(("adam_ofx_choice", node, &p.name)).selected_text(shown), |ui| {
                    for (i, o) in p.options.iter().enumerate() {
                        if crate::combo::label(ui, i == cur, o) {
                            v[0] = i as f64;
                        }
                    }
                });
            });
        }
        "StrChoice" | "String" => {
            let d = p.default.as_str().unwrap_or_default().to_string();
            let entry = op.values.entry(p.name.clone()).or_insert_with(|| OfxValue::Text(d.clone()));
            if !matches!(entry, OfxValue::Text(_)) {
                *entry = OfxValue::Text(d.clone());
            }
            let OfxValue::Text(s) = entry else { return };
            ui.horizontal(|ui| {
                hint(ui.label(&p.label));
                if p.kind == "StrChoice" && !p.options.is_empty() {
                    // a text the plug-in no longer offers stays, and shows as wrong
                    let shown = egui::RichText::new(s.as_str());
                    let shown = if p.options.contains(s) { shown } else { shown.color(crate::theme::error()) };
                    crate::combo::show(ui, egui::ComboBox::from_id_salt(("adam_ofx_strchoice", node, &p.name)).selected_text(shown), |ui| {
                        for o in &p.options {
                            if crate::combo::label(ui, o == s, o) {
                                *s = o.clone();
                            }
                        }
                    });
                } else {
                    let r = ui.add(egui::TextEdit::singleline(s).desired_width(ui.available_width()));
                    if r.double_clicked() && *s != d {
                        *s = d.clone();
                    }
                }
            });
        }
        _ => {
            ui.horizontal(|ui| {
                hint(ui.label(&p.label));
                ui.weak(fill(t("({}: not supported by Gear Comp)"), &[&p.kind]));
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_avoid_clashes() {
        let p = |id: &str, label: &str| PluginDesc { id: id.into(), label: label.into(), version_major: 1, ..Default::default() };
        let plugins = vec![p("a.blur", "Blur"), p("b.blur", "Blur"), p("c.blur", "Blur"), p("d.glow", "Soft Glow")];
        let names: Vec<&str> = named(&plugins, &["Blur"]).into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, vec!["Blur (OFX)", "Blur (b.blur)", "Blur (c.blur)", "Soft Glow"]);
    }
}
