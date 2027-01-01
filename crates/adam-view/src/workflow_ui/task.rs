//! The tasks offered by add-ons and the settings kept by a Workflow node.

use super::{fill, t, Cmd, WorkflowParams};
use adam_engine::{
    addon_programs::{self, AddonProgram},
    workflow::{task::fits_a_node, TaskParams},
};
use eframe::egui;
pub(super) use gear_addon_live::job::{Listing, Task};
use gear_addon_live::{
    host::Phase,
    job::{Request, Target},
    SettingSpec,
};
use serde_json::{json, Value};
use std::sync::Arc;

/// How tall the list of workflows may be: an add-on brings a dozen and more.
pub(super) const LIST_HEIGHT: f32 = 420.0;

pub(super) enum Offer {
    Waiting,
    Failed(String),
    Ready(Arc<Listing>),
}

impl Offer {
    fn new(phase: Phase, listing: Option<Arc<Listing>>) -> Self {
        match (phase, listing) {
            (Phase::Failed(reason), _) => Self::Failed(reason),
            (_, Some(list)) => Self::Ready(list),
            _ => Self::Waiting,
        }
    }

    pub(super) fn follow(ctx: &egui::Context, addon: &str) -> Self {
        addon_programs::set_language(crate::i18n::code());
        let Some(session) = addon_programs::session_of(addon) else {
            return Self::Failed(fill(t("Add-on {} is not installed or is switched off."), &[&addon]));
        };
        let ctx = ctx.clone();
        session.on_news(move || ctx.request_repaint());
        let list = addon_programs::jobs_of(addon).and_then(|jobs| jobs.listing());
        Self::new(session.phase(), list)
    }

    /// The tasks, or why there are none yet, said.
    pub(super) fn show(&self, ui: &mut egui::Ui) -> Option<&Listing> {
        let message: &str = match self {
            Self::Waiting => t("Waiting for the add-on’s tasks…"),
            Self::Failed(reason) => reason,
            Self::Ready(list) => return Some(list),
        };
        ui.add_enabled(false, egui::Label::new(message).wrap());
        None
    }

    pub(super) fn can_run(&self, task: &TaskParams) -> bool {
        matches!(self, Self::Ready(list) if refusal(list, task).is_none() && task.problems().is_empty())
    }
}

fn refusal(list: &Listing, task: &TaskParams) -> Option<String> {
    let request = Request { task: task.task.clone(), target: task.target.clone(), ..Default::default() };
    list.refusal(&request).map(|f| f.to_string())
}

// Remember which listing we followed, so undo isn't immediately undone by a repaint.
pub(super) fn sync(ctx: &egui::Context, node: &mut adam_engine::Node, offer: &Offer) -> bool {
    let Offer::Ready(list) = offer else { return false };
    let adam_engine::NodeKind::Workflow(wp) = &node.kind else { return false };
    let Some(task) = &wp.task else { return false };
    let id = egui::Id::new(("workflow_listing", node.uid, &task.addon, &task.task));
    if ctx.data(|d| d.get_temp::<Arc<Listing>>(id).is_some_and(|last| Arc::ptr_eq(&last, list))) {
        return false;
    }
    // (not followed: an input it lacks is connected; asked again until that wire goes)
    let followed = adam_engine::workflow::sync_task(node, list);
    if followed {
        ctx.data_mut(|d| d.insert_temp(id, list.clone()));
    }
    followed
}

fn choose(wp: &mut WorkflowParams, addon: &str, list: &Listing, task: &Task) {
    // The row came from this listing.
    let task = TaskParams::new(addon, list, &task.id).unwrap();
    *wp = WorkflowParams { range: wp.range, task: Some(Box::new(task)) };
}

/// The add-ons that have tasks.
pub(super) fn programs() -> impl Iterator<Item = &'static AddonProgram> {
    addon_programs::programs().iter().filter(|p| p.has_jobs)
}

/// Whether an add-on may have tasks to offer.
pub fn offered() -> bool {
    programs().next().is_some()
}

/// The tasks of the add-ons whose program runs already: nothing is started for this.
pub(super) fn known() -> Vec<(&'static AddonProgram, Arc<Listing>)> {
    let list = |p: &'static AddonProgram| {
        addon_programs::session_of(&p.addon)?.process()?;
        Some((p, addon_programs::jobs_of(&p.addon)?.listing()?))
    };
    programs().filter_map(list).collect()
}

/// The ways of doing the same thing as a task (HDR, SDR…): the tasks of its family, itself included.
fn versions<'a>(list: &'a Listing, id: &str) -> Vec<&'a Task> {
    let Ok(task) = list.task(id) else { return Vec::new() };
    list.tasks.iter().filter(|t| t.id == task.id || (!task.family.is_empty() && t.family == task.family)).collect()
}

/// What the list shows: the tasks a node can run, one row for a family, its first task being the
/// usual one.
pub(super) fn rows(list: &Listing) -> Vec<&Task> {
    let mut rows: Vec<&Task> =
        list.tasks.iter().filter(|t| fits_a_node(t)).filter(|t| versions(list, &t.id).first().is_some_and(|first| first.id == t.id)).collect();
    rows.sort_by_key(|t| &t.group);
    rows
}

pub(super) fn chooser(ui: &mut egui::Ui, wp: &mut WorkflowParams, cmd: &mut Option<Cmd>) {
    // A closed combo also visits its rows invisibly for the arrow keys. The list that opens is
    // invisible too for one frame, to be measured: the add-ons count in it.
    if !ui.is_visible() && !ui.is_sizing_pass() {
        return;
    }
    if !offered() {
        ui.weak(super::no_addon());
    }
    for p in programs() {
        let offer = Offer::follow(ui.ctx(), &p.addon);
        if matches!(&offer, Offer::Ready(l) if l.tasks.is_empty()) {
            continue;
        }
        ui.separator();
        ui.strong(&p.name);
        if matches!(offer, Offer::Waiting) {
            // an open list does not grow: room for the tasks that are about to come
            ui.set_min_height(LIST_HEIGHT);
        }
        let Some(list) = offer.show(ui) else { continue };
        for group in rows(list).chunk_by(|a, b| a.group == b.group) {
            if !group[0].group.is_empty() && group[0].group != p.name {
                ui.weak(&group[0].group);
            }
            for task in group {
                let selected = wp.task.as_ref().is_some_and(|t| t.addon == p.addon && versions(list, &task.id).iter().any(|v| v.id == t.task));
                let r = ui.selectable_label(selected, &task.name);
                let r = if task.description.is_empty() { r } else { r.on_hover_text(&task.description) };
                if r.clicked() && !selected {
                    let from = wp.input_names();
                    choose(wp, &p.addon, list, task);
                    *cmd = Some(Cmd::SyncTask(from));
                }
            }
        }
    }
}

/// The choice between the ways of doing the task, when there are several.
pub(super) fn version(ui: &mut egui::Ui, node: usize, task: &mut TaskParams, offer: &Offer, cmd: &mut Option<Cmd>) {
    let Offer::Ready(list) = offer else { return };
    let versions = versions(list, &task.task);
    if versions.len() < 2 {
        return;
    }
    let shown = versions.iter().find(|v| v.id == task.task).map(|v| v.variant.clone()).unwrap_or_default();
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "pipeline");
        crate::combo::show(ui, egui::ComboBox::from_id_salt(("task_version", node)).selected_text(shown).width(ui.available_width() - 8.0), |ui| {
            for v in &versions {
                if crate::combo::label(ui, v.id == task.task, &v.variant) && v.id != task.task {
                    let from = task.input_names();
                    switch(task, list, &v.id);
                    *cmd = Some(Cmd::SyncTask(from));
                }
            }
        });
    });
}

/// Another way of doing the same thing: the settings that both have keep their values, the others
/// go.
fn switch(task: &mut TaskParams, list: &Listing, id: &str) {
    task.task = id.into();
    // The row came from this listing.
    task.sync(list).unwrap();
    let known = task.known.clone();
    task.settings.retain(|id, _| known.tasks[0].settings.iter().any(|s| s.id == *id));
}

fn targets<'a>(list: &'a Listing, spec: &Task) -> Vec<&'a Target> {
    if spec.targets.is_empty() {
        return list.targets.iter().collect();
    }
    spec.targets.iter().filter_map(|id| list.targets.iter().find(|t| t.id == *id)).collect()
}

pub(super) fn target(ui: &mut egui::Ui, node: usize, task: &mut TaskParams, offer: &Offer, cmd: &mut Option<Cmd>) {
    if let Some(spec) = task.spec().filter(|s| !s.description.is_empty()) {
        ui.add(egui::Label::new(egui::RichText::new(&spec.description).weak()).wrap());
    }
    let Some(list) = offer.show(ui) else { return };
    if let Ok(spec) = list.task(&task.task) {
        let targets = targets(list, spec);
        let current = list.target(spec, &task.target);
        if targets.len() > 1 || (current.is_err() && !targets.is_empty()) {
            let shown = current.ok().flatten().map_or(&task.target, |t| &t.label).clone();
            ui.horizontal(|ui| {
                ui.label(t("Runs on"));
                crate::combo::show(ui, egui::ComboBox::from_id_salt(("task_target", node)).selected_text(shown), |ui| {
                    for target in &targets {
                        if let Some(why) = &target.unavailable {
                            ui.add_enabled(false, egui::Label::new(format!("{} — {}", target.label, why.reason)).wrap());
                        } else if crate::combo::label(
                            ui,
                            target.id == task.target || (task.target.is_empty() && target.id == targets[0].id),
                            &target.label,
                        ) {
                            task.target = target.id.clone();
                            *cmd = Some(Cmd::SyncTask(task.input_names()));
                        }
                    }
                });
            });
        }
    }
    if let Some(reason) = refusal(list, task) {
        ui.colored_label(crate::theme::warn(), reason);
    }
}

fn remove_extra(task: &mut TaskParams, setting: &SettingSpec) {
    if setting.extra {
        task.settings.remove(&setting.id);
    }
}

pub(super) fn settings(ui: &mut egui::Ui, node: usize, task: &mut TaskParams) {
    let Some(spec) = task.known.tasks.first() else { return };
    let extras: Vec<_> = spec.settings.iter().filter(|s| s.extra && !task.settings.contains_key(&s.id)).collect();
    let mut add = None;
    if !extras.is_empty() {
        ui.menu_button(t("Add a setting"), |ui| {
            for s in extras {
                if ui.button(&s.name).on_hover_text(&s.hint).clicked() {
                    add = Some(s.id.clone());
                    ui.close();
                }
            }
        });
    }

    let mut remove = None;
    for s in &spec.settings {
        let Some(value) = task.settings.get_mut(&s.id) else { continue };
        ui.push_id((node, &task.task, &s.id), |ui| {
            ui.horizontal_wrapped(|ui| {
                let name = egui::RichText::new(&s.name);
                let label = ui.label(if *value == s.default { name } else { name.strong() });
                let reset = ui.add_enabled(*value != s.default, egui::Button::new("↺")).on_hover_text(t("Reset to default"));
                if reset.clicked() || crate::slider_double_clicked(ui, &label) {
                    *value = s.default.clone();
                }
                if s.extra && ui.small_button("−").on_hover_text(fill(t("Remove the setting {}"), &[&s.name])).clicked() {
                    remove = Some(s.clone());
                }
                if s.kind != "text" {
                    control(ui, s, value);
                }
            });
            if s.kind == "text" {
                let mut text = value.as_str().unwrap_or_default().to_owned();
                if ui.add(egui::TextEdit::multiline(&mut text).desired_rows(2).desired_width(f32::INFINITY)).changed() {
                    *value = Value::String(text);
                }
            }
            if !s.hint.is_empty() {
                ui.add(egui::Label::new(egui::RichText::new(&s.hint).weak().small()).wrap());
            }
            // The same check as TaskParams::problems, next to the value it refused.
            if let Err(why) = s.settle(Some(value)) {
                ui.colored_label(crate::theme::warn(), why);
            }
        });
    }
    if let Some(id) = add {
        task.expose(&id);
    }
    if let Some(s) = remove {
        remove_extra(task, &s);
    }
}

/// The field of a setting (a text of several lines is the panel's, above).
pub(crate) fn control(ui: &mut egui::Ui, s: &SettingSpec, value: &mut Value) {
    match s.kind.as_str() {
        "number" | "integer" => {
            let integer = s.kind == "integer";
            let mut n = value.as_f64().unwrap_or_default();
            let step = if integer { 1.0 } else { 0.0 };
            let mut changed = false;
            if let Some([lo, hi]) = s.slider.or_else(|| Some([s.min?, s.max?])) {
                let slider = egui::Slider::new(&mut n, lo..=hi).show_value(false).step_by(step).clamping(egui::SliderClamping::Never);
                let r = ui.add(slider).on_hover_text(format!("{lo} – {hi}"));
                if crate::slider_double_clicked(ui, &r) {
                    *value = s.default.clone();
                    return;
                }
                changed = r.changed();
            }
            let bounds = s.min.unwrap_or(f64::MIN)..=s.max.unwrap_or(f64::MAX);
            let field = egui::DragValue::new(&mut n).range(bounds).clamp_existing_to_range(false);
            let field = if integer { field.fixed_decimals(0) } else { field.speed(0.01) };
            if crate::numfield::add(ui, field).changed() || changed {
                n = n.max(s.min.unwrap_or(f64::MIN)).min(s.max.unwrap_or(f64::MAX));
                *value = if integer { json!(n.round() as i64) } else { json!(n) };
            }
        }
        "toggle" => {
            let mut on = value.as_bool().unwrap_or_default();
            if ui.checkbox(&mut on, "").changed() {
                *value = json!(on);
            }
        }
        "choice" => {
            crate::combo::show(ui, egui::ComboBox::from_id_salt("choice").selected_text(super::value_short(value)), |ui| {
                for option in &s.options {
                    if crate::combo::label(ui, value.as_str() == Some(option), option) {
                        *value = Value::String(option.clone());
                    }
                }
            });
        }
        "color" => {
            let mut rgba = std::array::from_fn(|i| value[i].as_f64().unwrap_or_default() as f32);
            let id = ui.id().with("rgba");
            if crate::color_picker::button(ui, id, &mut rgba, 1.0, true, &s.name) {
                *value = json!(rgba);
            }
        }
        "seed" => {
            // Keep every digit of a pasted seed, including integers too large for a double.
            let id = ui.id().with("seed");
            let mut text = ui.data_mut(|d| d.remove_temp::<String>(id)).unwrap_or_else(|| value.to_string());
            let r = ui.add(egui::TextEdit::singleline(&mut text).id(id).desired_width(145.0)).on_hover_text(t("−1: a new seed at every run"));
            if r.changed() {
                if let Ok(seed) = text.trim().parse::<i64>() {
                    *value = json!(seed);
                }
            }
            if r.has_focus() && text.parse::<i64>().is_err() {
                ui.data_mut(|d| d.insert_temp(id, text));
            }
            if ui.button("🎲").on_hover_text(t("New seed")).clicked() {
                *value = json!(adam_engine::workflow::random_seed());
            }
            if value.as_i64() == Some(-1) {
                ui.weak(t("new at every run"));
            }
        }
        "text" | "file" => {
            let mut text = value.as_str().unwrap_or_default().to_owned();
            let mut changed = ui.add(egui::TextEdit::singleline(&mut text).desired_width(220.0)).changed();
            if s.kind == "file" && ui.button(t("Choose…")).clicked() {
                let mut ask = rfd::FileDialog::new().set_title(&s.name);
                if !s.options.is_empty() {
                    ask = ask.add_filter(&s.name, &s.options);
                }
                if let Some(path) = ask.pick_file() {
                    text = path.to_string_lossy().replace('\\', "/");
                    changed = true;
                }
            }
            if changed {
                *value = Value::String(text);
            }
        }
        _ => {
            ui.label(super::value_short(value));
        }
    }
}

#[cfg(test)]
pub(super) fn clip(id: &str) -> gear_addon_live::job::Port {
    gear_addon_live::job::Port::new(gear_addon_live::job::Kind::Clip, id, "Clip", &["exr"])
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::{workflow::Range, Graph, NodeKind};
    use gear_addon_live::job::{Kind, Port};

    fn listing() -> Listing {
        let task = Task::new("clean", "Clean plate", "1")
            .input(Port::new(Kind::Clip, "clip", "Clip", &["exr"]))
            .setting(SettingSpec::integer("steps", "Steps", 4, 1, 10))
            .setting(SettingSpec::toggle("soft", "Soft", true).extra())
            .output(clip("result"));
        Listing {
            tasks: vec![task],
            targets: vec![Target::new("local", "Here", "a"), Target::new("farm", "Farm", "b").unavailable("Offline", "", false)],
        }
    }

    #[test]
    fn choosing_a_task_keeps_the_range() {
        let range = Range::Custom { first: 3, last: 7 };
        let mut wp = WorkflowParams { range, ..Default::default() };
        let list = listing();
        choose(&mut wp, "test.ai", &list, &list.tasks[0]);
        assert_eq!(wp.range, range);
        assert_eq!(super::super::display_name(&wp).as_deref(), Some("Clean plate"));
        assert_eq!(super::super::node_base_name(&NodeKind::Workflow(Box::new(wp.clone()))).as_deref(), Some("Cleanplate"));
        let task = wp.task.as_mut().unwrap();
        assert_eq!(task.settings["steps"], 4);
        assert!(!task.settings.contains_key("soft"));
        task.expose("soft");
        assert_eq!(task.settings["soft"], true);
        task.settings.insert("soft".into(), json!(false));
        remove_extra(task, &list.tasks[0].settings[1]);
        assert!(!task.settings.contains_key("soft"));
        task.expose("soft");
        assert_eq!(task.settings["soft"], true);
    }

    #[test]
    fn a_family_is_one_row_and_its_versions_share_their_settings() {
        let mut list = listing();
        let version = |id: &str, name: &str, space: &str| {
            Task::new(id, "Deblur", "1")
                .group("Repair")
                .variant("deblur", name)
                .input(Port::new(Kind::Clip, space, "Clip", &["exr"]))
                .setting(SettingSpec::integer("steps", "Steps", 4, 1, 10))
                .output(clip("result"))
        };
        // what a node cannot give (words) or show (a text) is not in its list
        list.tasks.push(Task::new("still", "Still", "1").input(Port::new(Kind::Text, "prompt", "Prompt", &[])).output(clip("result")));
        list.tasks.push(Task::new("words", "Words", "1").input(clip("clip")).output(Port::new(Kind::Text, "text", "Text", &[])));
        list.tasks.push(version("deblur.hdr", "HDR", "clip"));
        list.tasks.push(version("deblur.sdr", "SDR", "clip").setting(SettingSpec::toggle("clamp", "Clamp", true)));
        assert_eq!(rows(&list).iter().map(|t| t.id.as_str()).collect::<Vec<_>>(), ["clean", "deblur.hdr"]);
        assert_eq!(versions(&list, "clean").len(), 1);
        assert_eq!(versions(&list, "deblur.sdr").len(), 2);
        assert!(versions(&list, "gone").is_empty());
        let mut task = TaskParams::new("test.ai", &list, "deblur.hdr").unwrap();
        task.settings.insert("steps".into(), json!(7));
        switch(&mut task, &list, "deblur.sdr");
        assert_eq!((task.task.as_str(), &task.settings["steps"], &task.settings["clamp"]), ("deblur.sdr", &json!(7), &json!(true)));
        assert_eq!(task.spec().unwrap().variant, "SDR");
        switch(&mut task, &list, "deblur.hdr");
        assert_eq!(task.settings.len(), 1);
    }

    #[test]
    fn the_wires_follow_the_task_that_is_chosen() {
        let mut list = listing();
        list.tasks[0].inputs.push(Port::new(Kind::Mask, "mask", "Mask", &["exr"]).optional());
        // the inputs a node had, their wires, and what a task with a clip and a mask keeps of them
        for (from, wires, kept) in [
            (&["A"][..], &[Some(0)][..], [Some(0), None]),
            (&["A", "mask"], &[Some(0), Some(1)], [Some(0), Some(1)]),
            (&["A", "B"], &[Some(0), Some(1)], [Some(0), None]),
            (&["A", "B", "mask"], &[Some(0), Some(1), None], [Some(0), None]),
        ] {
            let mut graph = Graph::default();
            for i in 0..2 {
                graph.add(&format!("Source{i}"), NodeKind::Dot, vec![None], [0.0, 0.0]);
            }
            let mut wp = WorkflowParams::default();
            choose(&mut wp, "test.ai", &list, &list.tasks[0]);
            let id = graph.add("Clean", NodeKind::Workflow(Box::new(wp)), wires.to_vec(), [0.0, 0.0]);
            let node = graph.get_mut(id).unwrap();
            adam_engine::workflow::task_chosen(node, from);
            assert_eq!(node.inputs, kept, "{from:?}");
            // chosen by an agent: the node learns the names of the inputs from the add-on
            if from.len() == 1 {
                node.inputs = wires.to_vec();
                let NodeKind::Workflow(wp) = &mut node.kind else { panic!() };
                wp.task.as_mut().unwrap().known = Default::default();
                adam_engine::workflow::sync_task(node, &list);
                assert_eq!(node.inputs, kept);
            }
        }
    }

    /// An older version of the add-on, without an input that is connected in the scene: the node
    /// keeps its task as the scene has it, wires included, until that wire goes.
    #[test]
    fn an_older_add_on_cuts_no_wire() {
        let old = listing();
        let mut new = old.clone();
        new.tasks[0].inputs.push(Port::new(Kind::Mask, "mask", "Mask", &["exr"]).optional());
        let mut wp = WorkflowParams::default();
        choose(&mut wp, "test.ai", &new, &new.tasks[0]);
        let mut graph = Graph::default();
        let src = graph.add("Source", NodeKind::Dot, vec![None], [0.0, 0.0]);
        let id = graph.add("Clean", NodeKind::Workflow(Box::new(wp)), vec![Some(src), Some(src)], [0.0, 0.0]);
        let before = graph.to_ron_string();
        let (ctx, offer) = (egui::Context::default(), Offer::Ready(Arc::new(old)));
        for _ in 0..2 {
            assert!(!sync(&ctx, graph.get_mut(id).unwrap(), &offer));
            assert_eq!(graph.to_ron_string(), before);
        }
        graph.get_mut(id).unwrap().inputs[1] = None;
        assert!(sync(&ctx, graph.get_mut(id).unwrap(), &offer));
        assert_eq!(graph.get(id).unwrap().inputs, [Some(src)]);
    }

    #[test]
    fn a_new_listing_updates_settings_and_wires_once() {
        let mut list = listing();
        let mut wp = WorkflowParams::default();
        choose(&mut wp, "test.ai", &list, &list.tasks[0]);
        let mut graph = Graph::default();
        let src = graph.add("Source", NodeKind::Dot, vec![None], [0.0, 0.0]);
        let id = graph.add("Clean", NodeKind::Workflow(Box::new(wp)), vec![Some(src)], [0.0, 0.0]);
        let ctx = egui::Context::default();
        let initial = Offer::Ready(Arc::new(list.clone()));
        assert!(sync(&ctx, graph.get_mut(id).unwrap(), &initial));
        assert!(!sync(&ctx, graph.get_mut(id).unwrap(), &initial));
        let before = graph.to_ron_string();
        let task = &mut list.tasks[0];
        task.inputs.insert(0, Port::new(Kind::Mask, "mask", "Mask", &["exr"]));
        task.settings[0].max = Some(3.0);
        task.settings.push(SettingSpec::seed("seed", "Seed"));
        let offer = Offer::new(Phase::Running, Some(Arc::new(list)));
        let node = graph.get_mut(id).unwrap();
        assert!(sync(&ctx, node, &offer));
        assert_eq!(node.inputs, [None, Some(src)]);
        let NodeKind::Workflow(wp) = &node.kind else { panic!() };
        let task = wp.task.as_ref().unwrap();
        assert_eq!(task.settings["seed"], -1);
        assert_eq!(task.settings["steps"], 4);
        assert_eq!(task.problems().len(), 1);
        assert!(!offer.can_run(task));
        let mut undo = Graph::from_snapshot(&before).unwrap();
        let old = undo.get_mut(id).unwrap();
        assert!(!sync(&ctx, old, &offer));
        assert_eq!(old.inputs, [Some(src)]);
        assert_eq!(undo.to_ron_string(), before);
    }

    #[test]
    fn drawing_the_controls_preserves_rejected_values_and_large_seeds() {
        let mut list = listing();
        list.tasks[0].settings.extend([
            SettingSpec::number("mix", "Mix", 0.5, 0.0, 1.0).slider(0.1, 0.9),
            SettingSpec::choice("mode", "Mode", &["A", "B"]),
            SettingSpec::text("text", "Text", "abc"),
            SettingSpec {
                kind: "color".into(),
                id: "color".into(),
                name: "Color".into(),
                default: json!([0.123456789, 0, 0, 1]),
                ..Default::default()
            },
            SettingSpec::seed("seed", "Seed"),
        ]);
        let mut task = TaskParams::new("test.ai", &list, "clean").unwrap();
        task.expose("soft");
        task.settings.insert("mix".into(), json!(2.0));
        task.settings.insert("mode".into(), json!("gone"));
        task.settings.insert("seed".into(), json!(i64::MAX));
        let before = task.clone();
        let _ = crate::test_frame(&egui::Context::default(), Default::default(), |ui| settings(ui, 0, &mut task));
        assert_eq!(task, before);
        assert_eq!(task.problems().len(), 2);
    }

    #[test]
    fn waiting_failed_and_unavailable_targets() {
        assert!(matches!(Offer::new(Phase::Starting, None), Offer::Waiting));
        assert!(matches!(Offer::new(Phase::Running, None), Offer::Waiting));
        assert!(matches!(Offer::new(Phase::Failed("Stopped".into()), None), Offer::Failed(why) if why == "Stopped"));
        let mut list = listing();
        let mut task = TaskParams::new("test.ai", &list, "clean").unwrap();
        assert_eq!(targets(&list, &list.tasks[0]).len(), 2);
        assert!(refusal(&list, &task).is_none());
        task.target = "farm".into();
        assert!(refusal(&list, &task).unwrap().contains("Offline"));
        list.tasks[0].targets = vec!["local".into()];
        assert_eq!(targets(&list, &list.tasks[0]), [&list.targets[0]]);
        assert!(refusal(&list, &task).is_some());
    }
}
