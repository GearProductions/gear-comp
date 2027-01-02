//! Panels of add-ons (kind `program`): each is a tab of the window like any other, docked,
//! moved and saved with the layout. The add-on's program draws it, in its own process
//! (`gear_addon_live`); this module gives it its place, tells it what the window shows and does
//! what it asks.
//!
//! What a program is told (`state`): `document` (the scene's file, null for a scene never saved),
//! the `frame`, whether it is `playing`, `node` (the selected
//! node when it is one of this add-on's: `instance`, `node`, `name`, `values`) and `picture`, a
//! number that changes with the picture `picture` gives.
//!
//! A program is told this, and answered, as long as it runs: its panel may be closed (a command of
//! its own goes on, `adam_engine::addon_commands`).
//!
//! What it may ask: `picture {side}` (the picture its selected node receives, else the one in the
//! viewer, in scene-linear ACEScg), `set_values {instance, values}` (settings of a node of its
//! own: the node of another add-on, or of Gear Comp, is refused), `commands` (what it can run) and
//! `command {name, arguments}` (one of them: the agents' tools, run with their calls and checks).

use crate::i18n::{self, t};
use crate::{App, Tab};
use adam_engine::addon_programs::{
    self as programs,
    gear_addon_live::{view036::PanelView, CommandError, CommandInfo},
};
use adam_engine::NodeKind;
use eframe::egui;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::mpsc::{Receiver, TryRecvError};

/// A panel an add-on brings.
pub struct Info {
    pub tab: Tab,
    addon: &'static str,
    panel: &'static str,
    title: &'static str,
}

impl Info {
    /// Its name for agents: `<add-on>/<panel>`.
    fn key(&self) -> String {
        format!("{}/{}", self.addon, self.panel)
    }
}

/// The panels of this session's add-ons.
pub fn all() -> &'static [Info] {
    static ALL: std::sync::OnceLock<Vec<Info>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| {
        let key = |a: &str, p: &str| crate::script_host::panel_key(&format!("{a}/{p}"));
        let list = programs::programs().iter();
        list.flat_map(|a| a.panels.iter().map(move |p| Info { tab: Tab::Addon(key(&a.addon, &p.id)), addon: &a.addon, panel: &p.id, title: &p.name }))
            .collect()
    })
}

/// The panels of an add-on, with their titles.
pub fn of(addon: &str) -> impl Iterator<Item = (Tab, &'static str)> + '_ {
    all().iter().filter(move |i| i.addon == addon).map(|i| (i.tab, i.title))
}

/// The title of a panel's tab.
pub fn title(tab: Tab) -> &'static str {
    all().iter().find(|i| i.tab == tab).map_or_else(|| t("Add-on panel"), |i| i.title)
}

/// The tab of a panel, by `<add-on>/<panel>`.
pub fn by_key(key: &str) -> Option<Tab> {
    all().iter().find(|i| i.key() == key).map(|i| i.tab)
}

/// `GEAR_COMP_TEST_POINTER="9 500 300; 9.2 500 300 down; 9.5 520 250; 9.8 520 250 up"` (tests): the
/// pointer, at these seconds after the start, at these points of the window.
pub fn test_pointer(raw: &mut egui::RawInput) {
    static STEPS: std::sync::Mutex<Option<Vec<(f64, egui::Pos2, Option<bool>)>>> = std::sync::Mutex::new(None);
    let Ok(text) = std::env::var("GEAR_COMP_TEST_POINTER") else { return };
    let mut steps = STEPS.lock().unwrap_or_else(|p| p.into_inner());
    let steps = steps.get_or_insert_with(|| {
        let step = |s: &str| {
            let w: Vec<&str> = s.split_whitespace().collect();
            let n = |i: usize| w.get(i)?.parse::<f64>().ok();
            let button = w.get(3).map(|b| *b == "down");
            Some((n(0)?, egui::pos2(n(1)? as f32, n(2)? as f32), button))
        };
        text.split(';').filter_map(step).collect()
    });
    while steps.first().is_some_and(|s| raw.time.is_some_and(|t| t >= s.0)) {
        let (_, pos, button) = steps.remove(0);
        raw.events.push(egui::Event::PointerMoved(pos));
        if let Some(pressed) = button {
            raw.events.push(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() });
        }
    }
}

/// The panels shown in this session.
#[derive(Default)]
pub struct AddonPanels {
    views: HashMap<Tab, PanelView>,
    /// The frame each was last drawn at: one not drawn any more is closed.
    drawn: HashMap<Tab, u64>,
    /// The commands under way: the add-on, its call's number, the answer to come.
    commands: Vec<(String, u64, Receiver<Result<Value, String>>)>,
    /// The programs whose calls wake the window.
    heard: Vec<String>,
}

/// The answer to `commands`.
fn commands() -> Vec<CommandInfo> {
    let info = |(name, summary, schema): (&str, &str, Value)| CommandInfo {
        name: name.into(),
        summary: summary.into(),
        changes: adam_engine::addon_commands::changes(name),
        schema,
        ..Default::default()
    };
    crate::cli_assistant::scene_specs().into_iter().filter(|(name, ..)| adam_engine::addon_commands::for_programs(name)).map(info).collect()
}

impl App {
    /// The panels open now, by their keys, and how often each add-on's program was started: what
    /// `panel` and `list_ui` answer.
    pub fn panels_json(&self) -> Value {
        let open: Vec<String> = all().iter().filter(|i| self.has_tab(i.tab)).map(Info::key).collect();
        json!({ "panels": open, "addons": programs::sessions() })
    }

    /// The tool `panel {key, open}`.
    pub fn panel_for_call(&mut self, args: &Value) -> Result<Value, String> {
        let key = args["key"].as_str().ok_or("bad_argument: “key” must name a panel, <add-on>/<panel>")?;
        let open = match &args["open"] {
            Value::Null => true,
            v => v.as_bool().ok_or("bad_argument: “open” must be true or false")?,
        };
        let tab = by_key(key).ok_or_else(|| {
            let known: Vec<String> = all().iter().map(Info::key).collect();
            let known = if known.is_empty() { "no add-on in use has a panel".into() } else { format!("the panels are {}", known.join(", ")) };
            format!("bad_argument: unknown panel “{key}”: {known}")
        })?;
        if open {
            self.show_tab(tab);
        } else {
            self.hide_tab(tab);
        }
        Ok(self.panels_json())
    }

    /// A panel's tab.
    pub fn addon_panel_tab(&mut self, ui: &mut egui::Ui, tab: Tab) {
        let Some(info) = all().iter().find(|i| i.tab == tab) else {
            ui.add_space(8.0);
            ui.label(egui::RichText::new(t("Panel not available")).strong());
            ui.weak(t("The add-on that brings this panel is not installed, or is switched off."));
            return;
        };
        let Some(session) = programs::session_of(info.addon) else { return };
        let view = self.addon_panels.views.entry(tab).or_insert_with(|| PanelView::new(session, info.panel));
        view.show(ui, &|text| t(text).to_string());
        if view.delays.len() >= 60 && std::env::var_os("GEAR_COMP_PROF").is_some() {
            let mut d = std::mem::take(&mut view.delays);
            d.sort_by(f32::total_cmp);
            note!(
                "add-on panel {}: {:.1} ms from the input to its picture (median of {}), worst {:.1} ms",
                info.title,
                d[d.len() / 2],
                d.len(),
                d[d.len() - 1]
            );
        }
        self.addon_panels.drawn.insert(tab, ui.ctx().cumulative_frame_nr());
    }

    /// Once a frame, after the tabs: tells the programs what the window shows and does what
    /// they ask. Returns true when one changed the scene.
    pub fn addon_panels_tick(&mut self, ctx: &egui::Context) -> bool {
        if programs::programs().is_empty() {
            return false;
        }
        programs::set_language(i18n::code());
        let now = ctx.cumulative_frame_nr();
        let AddonPanels { views, drawn, commands: running, .. } = &mut self.addon_panels;
        running.retain(|(addon, id, answer)| {
            let r = match answer.try_recv() {
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => Err("the command was not run".into()),
                Ok(r) => r.map_err(CommandError::from),
            };
            if let Some(session) = programs::session_of(addon) {
                session.answer(*id, r.map(|v| (v, Vec::new())));
            }
            // (a change is made one undo step a moment after the last command)
            ctx.request_repaint_after(std::time::Duration::from_millis(600));
            false
        });
        // closed, or behind another tab for a while
        views.retain(|tab, _| drawn.get(tab).is_some_and(|at| now - at < 120));
        let mut changed = false;
        for (addon, session) in programs::running() {
            // what it asks shows the window a frame (a panel asks for its own)
            if !self.addon_panels.heard.contains(&addon) {
                let ctx = ctx.clone();
                session.on_news(move || ctx.request_repaint());
                self.addon_panels.heard.push(addon.clone());
            }
            for call in session.take_calls() {
                let answer = match call.method.as_str() {
                    "picture" => self.addon_picture(&addon, &call.params).map_err(CommandError::from),
                    "set_values" => self.addon_set_values(&addon, &call.params).map_err(CommandError::from).map(|c| {
                        changed |= c;
                        (Value::Null, Vec::new())
                    }),
                    "commands" => Ok((json!(commands()), Vec::new())),
                    "command" => match call.command().and_then(|(name, args)| self.assistant.panel_command(name, args)) {
                        Ok(answer) => {
                            self.addon_panels.commands.push((addon.clone(), call.id, answer));
                            continue;
                        }
                        Err(e) => Err(e),
                    },
                    other => Err(CommandError::unknown(other)),
                };
                session.answer(call.id, answer);
            }
            session.set_state(&self.addon_state(&addon));
        }
        if !self.addon_panels.commands.is_empty() {
            ctx.request_repaint();
        }
        changed
    }

    /// The selected node when it is one of this add-on's.
    fn addon_node(&self, addon: &str) -> Option<(usize, Value)> {
        let id = self.graph_ui.selected?;
        let n = self.engine.graph.get(id)?;
        let NodeKind::Addon(op) = &n.kind else { return None };
        let (p, spec, values) = programs::values_of(op)?;
        (p.addon == addon).then(|| (id, json!({ "instance": n.uid, "node": spec.id, "name": n.name, "values": values })))
    }

    /// The node whose image a program sees: what its selected node receives, else the viewer's.
    fn addon_source(&self, addon: &str) -> Option<usize> {
        match self.addon_node(addon) {
            Some((id, _)) => self.engine.graph.get(id)?.inputs.first().copied().flatten(),
            None => self.graph_ui.viewed,
        }
    }

    fn addon_state(&self, addon: &str) -> Value {
        let playing = self.timeline.playing != 0;
        let source = self.addon_source(addon).and_then(|j| Some((j, self.engine.graph.get(j)?.hash)));
        // not while it plays: the card is for the viewer then
        let picture = match source.filter(|_| !playing) {
            Some((j, hash)) => json!(crate::script_host::panel_key(&format!("{j} {hash} {}", self.engine.graph.frame))),
            None => Value::Null,
        };
        let document = self.graph_path.as_ref().map(|p| p.to_string_lossy());
        json!({ "document": document, "frame": self.engine.graph.frame, "playing": playing, "node": self.addon_node(addon).map(|(_, v)| v), "picture": picture })
    }

    fn addon_picture(&mut self, addon: &str, params: &Value) -> Result<(Value, Vec<u8>), String> {
        let side = params["side"].as_u64().unwrap_or(512).clamp(16, 2048) as u32;
        let node = self.addon_source(addon).ok_or("there is no picture")?;
        let (w, h, px) = self.engine.small_picture(node, side).ok_or("there is no picture")?;
        let bytes = px.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok((json!({ "width": w, "height": h, "space": "acescg" }), bytes))
    }

    fn addon_set_values(&mut self, addon: &str, params: &Value) -> Result<bool, String> {
        let uid = params["instance"].as_u64().ok_or("which node?")?;
        let values = params["values"].as_object().ok_or("which values?")?;
        let graph = &mut self.engine.graph;
        let id = graph.ids().find(|i| graph.get(*i).is_some_and(|n| n.uid == uid)).ok_or("the node is gone")?;
        let Some(NodeKind::Addon(op)) = graph.get_mut(id).map(|n| &mut n.kind) else { return Err("this node is not the add-on's".into()) };
        if programs::values_of(op).is_none_or(|(p, ..)| p.addon != addon) {
            return Err("this node is not the add-on's".into());
        }
        programs::set_values(op, values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_commands_of_a_panel_are_the_agents_tools_with_their_arguments() {
        let list = serde_json::to_value(commands()).unwrap();
        let find = |name: &str| list.as_array().unwrap().iter().find(|c| c["name"] == name);
        for name in ["open_scene", "set_frame", "scene_tabs"] {
            let c = find(name).unwrap_or_else(|| panic!("no {name}"));
            assert!(c["summary"].as_str().is_some_and(|s| !s.is_empty()) && c["schema"]["type"] == "object", "{c}");
        }
        assert!(find("set_frame").unwrap()["schema"]["properties"]["scene"].is_object(), "a command can name an open scene");
        // these drive the Assistant and the viewer for agents outside Gear Comp
        assert!(find("assistant_send").is_none() && find("viewer_drag").is_none());
        assert!(find("panel").is_none(), "an add-on does not open or close panels");
    }
}
