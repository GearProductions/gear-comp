//! Add-on Task node panel: the task (a list of what the add-ons offer), Run and Cancel with the
//! run's progress, the frame range, the task's settings, the result in the cache (open the folder,
//! read it back as a Read, collect it beside the scene, forget it). Also what the add-ons offer as
//! catalogue entries (Node > Generate, the Tab search of the graph), the task's name shown on
//! the node, and the files dropped on the graph that an add-on makes tasks of.

mod task;
pub(crate) use task::control as setting_control;

use crate::i18n::{fill, t, t_dyn};
use adam_engine::workflow::{Issue, Range, Severity, State, TaskParams, WorkflowParams, WorkflowStatus};
use adam_engine::{addon_programs, Engine, NodeKind};
use eframe::egui;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex};

pub use task::offered;

/// The Run button's fill (the panel's one primary action).
const PRIMARY: egui::Color32 = egui::Color32::from_rgb(70, 110, 160);

/// What the panel needs from the engine, gathered before the node is borrowed.
pub struct PanelCtx {
    offer: Option<task::Offer>,
    status: Option<WorkflowStatus>,
    issues: Vec<Issue>,
    /// The result for the node's settings is in the cache: its folder, and what it holds
    /// (first, last, width, height, seconds of the run).
    ready: bool,
    cache_dir: Option<PathBuf>,
    cache_info: Option<(i32, i32, u32, u32, f64)>,
    /// The range the run would take (Auto resolved).
    range: Option<(i32, i32)>,
    has_input: bool,
}

/// What the user asked of the engine.
#[derive(Clone, Debug, PartialEq)]
pub enum Cmd {
    Run,
    Cancel,
    /// The result folder in the file manager.
    OpenCacheFolder,
    /// Removes the result from the cache: the node passes its input through again.
    Forget,
    /// A Read of the result's frames beside the node.
    ReadBack,
    /// The result copied into a folder beside the scene, and a Read of that copy.
    Collect,
    /// A task was chosen, or its target: the names of the inputs the node had, which its wires
    /// follow from.
    SyncTask(&'static [&'static str]),
}

// -------------------------------------------------------------------- the catalogue --

/// Catalogue names live as long as the program (the catalogue is `&'static str` names): each
/// task's name is kept once.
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

/// The add-ons' tasks as catalogue entries (Node menu, Tab search, the agent's node types): an
/// Add-on Task node set to each, its settings at their defaults. Only those of the programs that
/// run already: the catalogue is made at every turn and must start nothing (`warm` does).
pub fn catalog_entries(taken: &[&str]) -> Vec<(&'static str, NodeKind)> {
    let mut v = Vec::new();
    for (p, list) in task::known() {
        v.extend(entries_of(&p.addon, &p.name, &list, taken, &v));
    }
    v
}

/// One entry for each row of an add-on's list. A task named like a node, or like another
/// add-on's task, is told apart by its add-on's name.
fn entries_of(
    addon: &str,
    addon_name: &str,
    list: &task::Listing,
    taken: &[&str],
    before: &[(&'static str, NodeKind)],
) -> Vec<(&'static str, NodeKind)> {
    let used = |name: &str| taken.iter().chain(before.iter().map(|(n, _)| n)).any(|n| n.eq_ignore_ascii_case(name));
    let entry = |task: &task::Task| {
        let name = task.name.trim();
        let name = if used(name) { format!("{name} ({addon_name})") } else { name.to_string() };
        let params = TaskParams::new(addon, list, &task.id).ok().filter(|_| !name.is_empty() && !used(&name))?;
        Some((intern(&name), NodeKind::Workflow(Box::new(WorkflowParams { task: Some(Box::new(params)), ..Default::default() }))))
    };
    task::rows(list).into_iter().filter_map(entry).collect()
}

/// Starts the programs that have tasks, so that the next look at the catalogue lists them.
pub fn warm(ctx: &egui::Context) {
    for p in task::programs() {
        task::Offer::follow(ctx, &p.addon);
    }
}

/// Node > Generate: the tasks of the add-ons, by add-on and group. Gives the catalogue's name
/// of the one chosen.
pub fn menu(ui: &mut egui::Ui, taken: &[&str]) -> Option<&'static str> {
    let mut chosen = None;
    let entries = catalog_entries(taken);
    for p in task::programs() {
        ui.strong(&p.name);
        if task::Offer::follow(ui.ctx(), &p.addon).show(ui).is_none() {
            continue;
        }
        let mut last = p.name.clone();
        for (name, kind) in &entries {
            let NodeKind::Workflow(wp) = kind else { continue };
            let Some(task) = wp.task.as_ref().filter(|t| t.addon == p.addon).and_then(|t| t.spec()) else { continue };
            if !task.group.is_empty() && task.group != last {
                ui.weak(&task.group);
                last.clone_from(&task.group);
            }
            let r = ui.button(*name);
            crate::guide_ui::mark_response(ui, name, &r);
            let r = if task.description.is_empty() { r } else { r.on_hover_text(&task.description) };
            if r.clicked() {
                chosen = Some(*name);
            }
        }
        ui.separator();
    }
    chosen
}

/// The base of a new node's name for an Add-on Task node set to a task: the task's name without
/// spaces or punctuation ("Clean Plate" → CleanPlate); None for other kinds.
pub fn node_base_name(kind: &NodeKind) -> Option<String> {
    let NodeKind::Workflow(wp) = kind else { return None };
    let name = display_name(wp)?;
    let base: String = name.chars().filter(|c| c.is_alphanumeric()).collect();
    (!base.is_empty()).then_some(base)
}

/// The name of an Add-on Task node's task (shown under the node's name): the one its add-on gave
/// it, else its id; None when none is chosen.
pub fn display_name(wp: &WorkflowParams) -> Option<String> {
    wp.task_name().map(str::to_string)
}

/// What the interface calls a node's type: an Add-on Task goes by its task's name.
pub fn type_name(kind: &NodeKind) -> String {
    match kind {
        NodeKind::Workflow(wp) => display_name(wp).unwrap_or_else(|| t(kind.label()).to_string()),
        _ => t(kind.label()).to_string(),
    }
}

/// The same node as when its task was just chosen: every setting at the task's default, the
/// automatic range. The task stays, and where it runs.
pub fn at_defaults(wp: &WorkflowParams) -> WorkflowParams {
    // (what the add-on said of the task is kept in the node: this needs no add-on)
    let fresh =
        |t: &TaskParams| TaskParams { target: t.target.clone(), ..TaskParams::new(&t.addon, &t.known, &t.task).unwrap_or_else(|_| t.clone()) };
    WorkflowParams { task: wp.task.as_deref().map(|t| Box::new(fresh(t))), ..Default::default() }
}

// ------------------------------------------------------------------- files made into tasks --

/// The add-on that makes tasks of files like this one (a ComfyUI workflow, `.json`).
pub fn importer(file: &Path) -> Option<&'static addon_programs::AddonProgram> {
    let ending = file.extension()?.to_string_lossy().to_lowercase();
    task::programs().find(|p| p.imports.iter().any(|i| i.eq_ignore_ascii_case(&ending)))
}

/// Hands a file to the add-on on a thread (it may ask its server what the file's nodes are: the
/// window never waits for that). The answer: a node running the task it made of the file.
pub fn import(program: &'static addon_programs::AddonProgram, file: &Path, ctx: &egui::Context) -> mpsc::Receiver<Result<NodeKind, String>> {
    addon_programs::set_language(crate::i18n::code());
    let (tx, rx) = mpsc::channel();
    let (file, ctx) = (file.to_path_buf(), ctx.clone());
    let make = move || {
        let jobs =
            addon_programs::jobs_of(&program.addon).ok_or_else(|| fill(t("Add-on {} is not installed or is switched off."), &[&program.addon]))?;
        let made = jobs.import(&file).map_err(|f| f.to_string())?;
        let id = made.first().ok_or_else(|| t("the add-on made no task of it").to_string())?;
        let task = TaskParams::new(&program.addon, &*jobs.wait_listing().map_err(|f| f.to_string())?, id)?;
        Ok(NodeKind::Workflow(Box::new(WorkflowParams { task: Some(Box::new(task)), ..Default::default() })))
    };
    std::thread::spawn(move || {
        let _ = tx.send(make());
        ctx.request_repaint();
    });
    rx
}

// ----------------------------------------------------------------------- the panel --

/// Gathers the panel's context for node `id`.
pub fn context(ctx: &egui::Context, engine: &mut Engine, id: usize, acted: &mut bool) -> PanelCtx {
    let offer = engine.graph.get_mut(id).and_then(|n| {
        let NodeKind::Workflow(wp) = &n.kind else { return None };
        let offer = task::Offer::follow(ctx, &wp.task.as_ref()?.addon);
        if task::sync(ctx, n, &offer) && !ctx.input(|i| i.pointer.any_down()) {
            *acted = true;
        }
        Some(offer)
    });
    let served = engine.graph.workflow_ready.get(&id).and_then(|s| Some((&s.key, s.info.as_ref()?)));
    let has_input = engine.graph.get(id).is_some_and(|n| match &n.kind {
        NodeKind::Workflow(wp) => {
            wp.task.as_ref().is_some_and(|t| t.pictures().enumerate().all(|(i, p)| p.optional || n.inputs.get(i).is_some_and(Option::is_some)))
        }
        _ => false,
    });
    PanelCtx {
        offer,
        ready: served.is_some(),
        cache_dir: served.map(|(key, _)| adam_engine::workflow::cache::dir(key)),
        cache_info: served.map(|(_, i)| (i.first, i.last, i.width, i.height, i.seconds)),
        status: engine.workflow_status(id),
        issues: engine.workflow_issues(id),
        range: engine.workflow_range(id),
        has_input,
    }
}

/// A short form of a setting's value.
fn value_short(v: &serde_json::Value) -> String {
    let s = match v {
        serde_json::Value::String(s) => s.replace('\n', " "),
        other => other.to_string(),
    };
    if s.chars().count() > 48 {
        let cut: String = s.chars().take(46).collect();
        format!("{cut}…")
    } else {
        s
    }
}

/// Minutes and seconds ("2 min 05 s", "48 s").
fn mins_secs(s: f32) -> String {
    let s = s.max(0.0).round() as u32;
    if s >= 60 {
        fill(t("{} min {} s"), &[&(s / 60), &format!("{:02}", s % 60)])
    } else {
        fill(t("{} s"), &[&s])
    }
}

pub fn panel(ui: &mut egui::Ui, node: usize, wp: &mut WorkflowParams, ctx: &PanelCtx) -> Option<Cmd> {
    let mut cmd = None;
    let offer = ctx.offer.as_ref();
    let running = ctx.status.as_ref().is_some_and(|s| !s.state.is_final());
    // --- the task
    let mut band = 0usize;
    crate::sections::section(ui, "addon_task", "Task", crate::sections::AI, &mut band, |ui| {
        let shown = display_name(wp).unwrap_or_else(|| t("Choose a task…").to_string());
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "task");
            let list = egui::ComboBox::from_id_salt(("workflow_pick", node))
                .selected_text(shown)
                .width(ui.available_width() - 8.0)
                .height(task::LIST_HEIGHT);
            crate::combo::show(ui, list, |ui| task::chooser(ui, wp, &mut cmd));
        });
        if let (Some(task), Some(offer)) = (&mut wp.task, offer) {
            task::version(ui, node, task, offer, &mut cmd);
            task::target(ui, node, task, offer, &mut cmd);
        } else if !offered() {
            ui.add(egui::Label::new(egui::RichText::new(no_addon()).weak()).wrap());
        }
    });
    // --- run
    crate::sections::section(ui, "ai_run", "Run", crate::sections::RUN, &mut band, |ui| {
        ui.horizontal(|ui| {
            let available = wp.task.as_ref().is_some_and(|task| offer.is_some_and(|o| o.can_run(task)));
            let can_run = available && ctx.has_input && !running;
            let run = egui::Button::new(egui::RichText::new(t("Run")).size(15.0).strong().color(if can_run {
                egui::Color32::WHITE
            } else {
                crate::gear_theme::look().pal.ink_muted
            }))
            .min_size(egui::vec2(120.0, 28.0))
            .fill(if can_run { PRIMARY } else { ui.visuals().widgets.inactive.bg_fill });
            let r = ui.add_enabled(can_run, run);
            crate::guide_ui::mark_response(ui, t("Run"), &r);
            if r.on_hover_text(t("Runs the add-on’s task and stores the result in the cache.")).clicked() {
                cmd = Some(Cmd::Run);
            }
            if crate::guide_ui::button_enabled(ui, running, "Cancel").clicked() {
                cmd = Some(Cmd::Cancel);
            }
            if ctx.ready && !running {
                ui.colored_label(crate::theme::ok(), t("result in the cache"));
            }
        });
        if wp.task.is_some() && !ctx.has_input {
            ui.weak(t("Connect the task’s required inputs."));
        }
        if let Some(s) = &ctx.status {
            if !s.state.is_final() {
                ui.add(egui::ProgressBar::new(s.frac).show_percentage().animate(true));
                let mut text = format!("{} — {}", t_dyn(&s.label), fill(t("{} elapsed"), &[&mins_secs(s.started.elapsed().as_secs_f32())]));
                if let Some(eta) = s.eta_s {
                    text += &format!(" · {}", fill(t("about {} left"), &[&mins_secs(eta)]));
                }
                ui.add(egui::Label::new(egui::RichText::new(text).weak()).wrap());
            } else {
                match &s.state {
                    State::Done => ui.colored_label(crate::theme::ok(), t_dyn(&s.label)),
                    State::Failed(e) => ui.add(egui::Label::new(egui::RichText::new(t_dyn(e)).color(crate::theme::error())).wrap()),
                    _ => ui.weak(t_dyn(&s.label)),
                };
            }
        }
    });
    // --- the range
    crate::sections::section(ui, "ai_frames", "Frames", crate::sections::PASSES, &mut band, |ui| {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "frames");
            let mut auto = matches!(wp.range, Range::Auto);
            if ui.selectable_label(auto, t("Auto")).on_hover_text(t("The scene's in / out points, else the input's frames")).clicked() {
                auto = true;
            }
            if ui.selectable_label(!auto, t("Custom")).clicked() {
                auto = false;
            }
            match (&mut wp.range, auto) {
                (Range::Custom { .. }, true) => wp.range = Range::Auto,
                (Range::Auto, false) => {
                    let (a, b) = ctx.range.unwrap_or((1, 1));
                    wp.range = Range::Custom { first: a, last: b };
                }
                _ => {}
            }
            if let Range::Custom { first, last } = &mut wp.range {
                crate::numfield::add(ui, egui::DragValue::new(first).speed(1.0));
                ui.label("–");
                crate::numfield::add(ui, egui::DragValue::new(last).speed(1.0));
                if last < first {
                    *last = *first;
                }
                ui.weak(fill(t("({} frames)"), &[&(*last - *first + 1)]));
            } else if let Some((a, b)) = ctx.range {
                ui.weak(fill(t("frames {}–{} ({})"), &[&a, &b, &(b - a + 1)]));
            }
        });
    });
    // --- the settings
    if let Some(task) = wp.task.as_mut().filter(|t| t.spec().is_some_and(|s| !s.settings.is_empty())) {
        crate::sections::section(ui, "task_settings", "Task settings", crate::sections::FORMAT, &mut band, |ui| {
            task::settings(ui, node, task);
        });
    }
    // --- the result
    crate::sections::section(ui, "ai_result", "Result", crate::sections::FILE, &mut band, |ui| {
        match ctx.cache_info {
            Some((a, b, w, h, secs)) if ctx.ready => {
                ui.colored_label(
                    crate::theme::ok(),
                    fill(t("In the cache: frames {}–{} ({}), {}×{}, run in {}"), &[&a, &b, &(b - a + 1), &w, &h, &mins_secs(secs as f32)]),
                );
            }
            _ => {
                ui.weak(t("No result for these settings yet (not run, or a setting or the input changed since)."));
            }
        }
        ui.horizontal_wrapped(|ui| {
            if crate::guide_ui::button_enabled(ui, ctx.ready, "Open cache folder")
                .on_hover_text(ctx.cache_dir.as_ref().map(|d| d.display().to_string()).unwrap_or_default())
                .clicked()
            {
                cmd = Some(Cmd::OpenCacheFolder);
            }
            if crate::guide_ui::button_enabled(ui, ctx.ready, "Read back as node")
                .on_hover_text(t("A Read of the result's EXR frames, beside this node, at the same frames on the timeline."))
                .clicked()
            {
                cmd = Some(Cmd::ReadBack);
            }
            if crate::guide_ui::button_enabled(ui, ctx.ready, "Collect next to scene")
                .on_hover_text(t("Copy the result's frames into a folder beside the scene and read them from there: the scene then opens them offline and after it moves"))
                .clicked()
            {
                cmd = Some(Cmd::Collect);
            }
            if crate::guide_ui::button_enabled(ui, ctx.ready && !running, "Forget result")
                .on_hover_text(t("Deletes the result from the cache: the node passes its input through again until the next run."))
                .clicked()
            {
                cmd = Some(Cmd::Forget);
            }
        });
    });
    // --- what is going on (what is wrong is said at the top of the panel, like any node's issues)
    for i in ctx.issues.iter().filter(|i| i.severity == Severity::Info) {
        ui.add(egui::Label::new(egui::RichText::new(t_dyn(&i.text)).color(ui.visuals().weak_text_color())).wrap());
    }
    cmd
}

/// The add-on suggested to someone who has none with tasks: its name as the Add-ons window shows it.
pub const SUGGESTED: &str = "ComfyUI";

/// Said where an add-on's tasks would be, with no such add-on.
pub fn no_addon() -> String {
    fill(t("No add-on offers tasks: install {} in Add-ons > Manage add-ons…"), &[&SUGGESTED])
}

impl crate::App {
    /// Every repaint: the runs under way get their frames exported (the engine's thread owns the
    /// graphics card), the finished ones are reaped, and each one shows its bar under its node.
    /// The runs of the scenes in the other tabs too, each with its own graph (as `stored_call`).
    pub(crate) fn follow_workflows(&mut self, ctx: &egui::Context) {
        let engine = &mut self.engine;
        engine.open_sessions.clear();
        engine.open_sessions.push(engine.scene_session);
        engine.open_sessions.extend(self.scenes.tabs.iter().filter_map(|tab| Some(tab.state.as_ref()?.scene_session)));
        for st in self.scenes.tabs.iter_mut().filter_map(|tab| tab.state.as_mut()) {
            if !engine.workflows_of(st.scene_session) {
                continue;
            }
            let name = st.graph_path.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
            let name = std::mem::replace(&mut engine.scene_name, name);
            std::mem::swap(&mut engine.graph, &mut st.graph);
            std::mem::swap(&mut engine.scene_session, &mut st.scene_session);
            engine.workflow_service();
            std::mem::swap(&mut engine.graph, &mut st.graph);
            std::mem::swap(&mut engine.scene_session, &mut st.scene_session);
            engine.scene_name = name;
        }
        if self.engine.workflow_service() {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
        for (id, _, s) in self.engine.workflow_statuses() {
            let name = self.engine.graph.get(id).map(|n| type_name(&n.kind)).unwrap_or_default();
            let label = format!("{name}  {}%  {}", s.progress_percent(), t_dyn(&s.label));
            self.graph_ui.ai_progress.push((id, s.frac, label));
        }
    }

    /// What the panel asked for (after the panel released the node).
    pub(crate) fn workflow_command(&mut self, id: usize, c: Cmd) {
        let name = self.engine.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
        self.message = match c {
            Cmd::Run => match self.engine.workflow_run(id) {
                Ok(()) => fill(t("{}: run started"), &[&name]),
                Err(e) => fill(t("{}: {}"), &[&name, &t_dyn(&e)]),
            },
            Cmd::Cancel => {
                self.engine.workflow_cancel(id);
                return;
            }
            Cmd::OpenCacheFolder => match self.engine.graph.workflow_ready.get(&id).filter(|s| s.info.is_some()) {
                Some(s) => {
                    let dir = adam_engine::workflow::cache::dir(&s.key);
                    fill(if adam_core::platform::open_path(&dir) { "{}" } else { t("Cannot open {}") }, &[&dir.display()])
                }
                None => t("No result in the cache for this node.").to_string(),
            },
            Cmd::Forget => match self.engine.workflow_forget(id) {
                Ok(true) => fill(t("{}: result forgotten; the input passes through until the next run"), &[&name]),
                Ok(false) => t("No result in the cache for this node.").to_string(),
                Err(e) => fill(t("{}: {}"), &[&name, &t_dyn(&e)]),
            },
            Cmd::ReadBack => match self.engine.workflow_read_back(id) {
                Ok(rid) => {
                    self.graph_ui.selected = Some(rid);
                    self.graph_ui.selection = [rid].into_iter().collect();
                    fill(t("Read {} created from the result's frames"), &[&self.engine.graph.get(rid).map(|n| n.name.clone()).unwrap_or_default()])
                }
                Err(e) => fill(t("{}: {}"), &[&name, &t_dyn(&e)]),
            },
            Cmd::Collect => match self.engine.workflow_collect(id) {
                Ok((rid, _)) => {
                    self.graph_ui.selected = Some(rid);
                    self.graph_ui.selection = [rid].into_iter().collect();
                    fill(
                        t("Read {} created from the frames collected beside the scene"),
                        &[&self.engine.graph.get(rid).map(|n| n.name.clone()).unwrap_or_default()],
                    )
                }
                Err(e) => fill(t("{}: {}"), &[&name, &t_dyn(&e)]),
            },
            Cmd::SyncTask(from) => {
                if let Some(n) = self.engine.graph.get_mut(id) {
                    adam_engine::workflow::task_chosen(n, from);
                    self.graph_ui.acted = true;
                }
                return;
            }
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::addon_programs::gear_addon_live;
    use serde_json::json;
    use task::{Listing, Task};

    #[test]
    fn a_reset_keeps_the_task_and_where_it_runs() {
        let steps = gear_addon_live::SettingSpec::integer("steps", "Steps", 4, 1, 10);
        let list = Listing { tasks: vec![Task::new("a", "A", "1").setting(steps).output(task::clip("result"))], targets: Vec::new() };
        let mut task = TaskParams::new("test.one", &list, "a").unwrap();
        let fresh = WorkflowParams { task: Some(Box::new(task.clone())), ..Default::default() };
        task.settings.insert("steps".into(), json!(9));
        let changed = WorkflowParams { range: Range::Custom { first: 2, last: 5 }, task: Some(Box::new(task)) };
        assert_ne!(changed, fresh);
        assert_eq!(at_defaults(&changed), fresh);
        assert_eq!(at_defaults(&WorkflowParams::default()), WorkflowParams::default());
    }

    #[test]
    fn the_catalogue_lists_the_tasks_and_tells_same_names_apart() {
        let task = |id: &str, name: &str| Task::new(id, name, "1").output(task::clip("result"));
        let list = Listing { tasks: vec![task("a", "AI Deblur"), task("b", "Blur"), task("c", "blur (one)")], targets: Vec::new() };
        let first = entries_of("test.one", "One", &list, &["Blur"], &[]);
        assert_eq!(first.iter().map(|(n, _)| *n).collect::<Vec<_>>(), ["AI Deblur", "Blur (One)", "blur (one)"]);
        assert_eq!(node_base_name(&first[0].1).as_deref(), Some("AIDeblur"));
        let again = entries_of("test.two", "Two", &list, &["Blur"], &first);
        assert_eq!(again.iter().map(|(n, _)| *n).collect::<Vec<_>>(), ["AI Deblur (Two)", "Blur (Two)", "blur (one) (Two)"]);
    }

    /// The read-back Read opens the cache's frame files as a sequence, file frame 0 at the
    /// range's first frame.
    #[test]
    fn read_back_pattern_and_offset() {
        let dir = PathBuf::from(r"C:\adam-cache\workflows\0123456789abcdef0123456789abcdef");
        let pattern = adam_engine::workflow::cache::frame_pattern(&dir);
        assert_eq!(pattern, "C:/adam-cache/workflows/0123456789abcdef0123456789abcdef/f####.exr");
        assert!(adam_engine::seq::is_pattern(&pattern));
        assert_eq!(adam_engine::seq::frame_path(&pattern, 0), "C:/adam-cache/workflows/0123456789abcdef0123456789abcdef/f0000.exr");
        assert_eq!(adam_engine::workflow::cache::frame_file(&dir, 0).file_name().unwrap(), "f0000.exr");
        // a result over frames 1001..1097 shown at frame 1001: file frame 1001 − offset = 0
        let served = adam_engine::workflow::Served { key: String::new(), first: 1001, last: 1097, info: None };
        assert_eq!(served.index_at(1001), 0);
        assert_eq!(1001 - served.first, 0);
        assert_eq!(node_base_name(&NodeKind::Blur), None);
        assert_eq!(value_short(&json!("a\nb")), "a b");
        assert_eq!(mins_secs(125.0), "2 min 05 s");
        assert_eq!(mins_secs(48.0), "48 s");
    }
}
