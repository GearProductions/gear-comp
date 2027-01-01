//! The *Add-ons* menu: what each add-on brings that a person opens or starts by hand, its panels
//! and its named commands (`[[provides.command]]` with a `name`), then the window that installs
//! add-ons. A command with settings asks for them first. It then runs on a thread of its own, as
//! an agent's call does (`adam_engine::addon_commands`), and the message line says what came of it.

use crate::i18n::{fill, t};
use crate::workflow_ui::setting_control;
use crate::{addon_panels, guide_ui, App};
use adam_engine::addon_commands;
use adam_engine::addon_programs::{self as programs, gear_addon_live as live, AddonProgram};
use eframe::egui;
use live::{CommandResult, CommandSpec, SettingSpec};
use serde_json::{json, Map, Value};
use std::sync::mpsc::{channel, Receiver, TryRecvError};

/// A command chosen in the menu, whose settings are being filled in.
struct Form {
    addon: &'static str,
    command: &'static CommandSpec,
    /// Whether each setting is given (an optional one may be left out), and its value.
    values: Vec<(bool, Value)>,
}

#[derive(Default)]
pub struct AddonsMenu {
    form: Option<Form>,
    running: Vec<(&'static str, Receiver<CommandResult>)>,
}

/// What a setting without a default starts at.
fn blank(s: &SettingSpec) -> Value {
    let number = 0f64.max(s.min.unwrap_or(0.0)).min(s.max.unwrap_or(f64::MAX));
    match s.kind.as_str() {
        "number" => json!(number),
        "integer" => json!(number as i64),
        "toggle" => json!(false),
        "choice" => json!(s.options.first()),
        "color" => json!([0.0, 0.0, 0.0, 1.0]),
        "seed" => json!(-1),
        "boxes" => json!([]),
        _ => json!(""),
    }
}

/// A command's answer in a line: the simple values it holds.
fn said(answer: &Value) -> String {
    let simple = |v: &Value| match v {
        Value::Bool(b) => Some(if *b { t("yes") } else { t("no") }.to_string()),
        Value::Number(n) => Some(n.to_string()),
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        _ => None,
    };
    let line = match answer {
        Value::Object(o) => o.iter().filter_map(|(k, v)| Some(format!("{} {}", k.replace('_', " "), simple(v)?))).collect::<Vec<_>>().join(" · "),
        one => simple(one).unwrap_or_default(),
    };
    if line.is_empty() {
        t("done").to_string()
    } else {
        line
    }
}

impl Form {
    fn new(addon: &'static str, command: &'static CommandSpec) -> Form {
        let start = |s: &SettingSpec| (!s.optional, if s.default.is_null() { blank(s) } else { s.default.clone() });
        Form { addon, command, values: command.settings.iter().map(start).collect() }
    }

    fn arguments(&self) -> Value {
        let given = self.command.settings.iter().zip(&self.values).filter(|(_, (given, _))| *given);
        Value::Object(given.map(|(s, (_, v))| (s.id.clone(), v.clone())).collect::<Map<_, _>>())
    }

    /// The window that asks for the settings. Some once it is answered: whether to run.
    fn show(&mut self, ctx: &egui::Context) -> Option<bool> {
        let mut answer = guide_ui::take_esc(ctx).then_some(false);
        let window = egui::Window::new(&self.command.name).id(egui::Id::new("addon command")).collapsible(false).resizable(false);
        guide_ui::floating(ctx, window, [380.0, 220.0]).show(ctx, |ui| {
            ui.set_width(380.0);
            ui.label(&self.command.summary);
            ui.add_space(8.0);
            let mut ready = true;
            for (s, (given, value)) in self.command.settings.iter().zip(&mut self.values) {
                ui.push_id(&s.id, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if s.optional {
                            crate::theme::checkbox(ui, given, &s.name);
                        } else {
                            ui.label(&s.name);
                        }
                        ui.add_enabled_ui(*given, |ui| setting_control(ui, s, value));
                    });
                    if !s.hint.is_empty() {
                        ui.weak(&s.hint);
                    }
                    if let Some(why) = given.then(|| s.settle(Some(value)).err()).flatten() {
                        ui.colored_label(crate::theme::warn(), why);
                        ready = false;
                    }
                });
            }
            ui.add_space(12.0);
            // in a row of its own: a right-to-left layout alone would take the whole height
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if guide_ui::dialog_button(ui, "Cancel", false) {
                        answer = Some(false);
                    }
                    if ui.add_enabled_ui(ready, |ui| guide_ui::dialog_button(ui, "Run", true)).inner {
                        answer = Some(true);
                    }
                })
            });
        });
        answer
    }
}

impl App {
    /// The menu: the entries of each add-on, in a menu of its own when it has several.
    pub fn addons_menu(&mut self, ui: &mut egui::Ui) {
        let (mut open, mut start) = (None, None);
        guide_ui::bar_menu(ui, "Add-ons", |ui| {
            // `several`: in a menu of the add-on's own
            let mut entries = |ui: &mut egui::Ui, p: &'static AddonProgram, several: bool| {
                let mut entry = |ui: &mut egui::Ui, text: &str, hover: String| {
                    let r = ui.button(text);
                    guide_ui::mark_response(ui, text, &r);
                    let clicked = r.on_hover_text(hover).clicked();
                    if clicked {
                        ui.close();
                    }
                    clicked
                };
                for (tab, title) in addon_panels::of(&p.addon) {
                    // named after its add-on, it would be called as the menu it is in
                    let title = if several && title == p.name { t("Open the panel") } else { title };
                    if entry(ui, title, fill(t("A panel of the add-on {}"), &[&p.name])) {
                        open = Some(tab);
                    }
                }
                for c in p.menu_commands() {
                    let text = if c.settings.is_empty() { c.name.clone() } else { format!("{}…", c.name) };
                    if entry(ui, &text, c.summary.clone()) {
                        start = Some(Form::new(&p.addon, c));
                    }
                }
            };
            let mut any = false;
            for p in programs::programs() {
                let n = addon_panels::of(&p.addon).count() + p.menu_commands().count();
                any |= n > 0;
                match n {
                    0 => {}
                    1 => entries(ui, p, false),
                    _ => {
                        guide_ui::menu_button_text(ui, &p.name, |ui| entries(ui, p, true));
                    }
                }
            }
            if any {
                ui.separator();
            }
            if guide_ui::button(ui, "Manage add-ons…").clicked() {
                self.addons_ui.show_window();
                ui.close();
            }
        });
        if let Some(tab) = open {
            self.show_tab(tab);
        }
        if let Some(form) = start {
            if form.values.is_empty() {
                self.start_addon_command(&form);
            } else {
                self.addons_menu.form = Some(form);
            }
        }
    }

    fn start_addon_command(&mut self, form: &Form) {
        let (tx, rx) = channel();
        let args = json!({ "addon": form.addon, "command": form.command.id, "arguments": form.arguments() });
        std::thread::spawn(move || {
            let _ = tx.send(addon_commands::run(&args, addon_commands::LIMIT));
        });
        self.message = format!("{}…", form.command.name);
        self.addons_menu.running.push((&form.command.name, rx));
    }

    /// Once a frame: the settings asked for, and the commands that ended.
    pub fn addons_menu_tick(&mut self, ctx: &egui::Context) {
        if let Some(mut form) = self.addons_menu.form.take() {
            match form.show(ctx) {
                None => self.addons_menu.form = Some(form),
                Some(true) => self.start_addon_command(&form),
                Some(false) => {}
            }
        }
        let mut message = None;
        self.addons_menu.running.retain(|(name, answer)| {
            message = Some(match answer.try_recv() {
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => format!("{name}: {}", t("the command stopped unexpectedly")),
                Ok(Ok(v)) => format!("{name}: {}", said(&v)),
                Ok(Err(e)) => format!("{name}: {e}"),
            });
            false
        });
        if let Some(m) = message {
            self.message = m;
        }
        if !self.addons_menu.running.is_empty() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_form_gives_what_was_filled_in_and_leaves_out_what_was_not() {
        let mut later = SettingSpec::integer("later", "Later", 3, 1, 9);
        later.default = Value::Null;
        let mut maybe = later.clone();
        (maybe.id, maybe.optional) = ("maybe".into(), true);
        let settings = vec![SettingSpec::number("reserve", "Reserve", 2.5, 0.0, 24.0), later, maybe];
        let command = Box::leak(Box::new(CommandSpec { id: "start".into(), name: "Start".into(), settings, ..Default::default() }));
        let mut form = Form::new("test.tasks", command);
        assert_eq!(form.arguments(), json!({"reserve": 2.5, "later": 1}));
        form.values[2] = (true, json!(4));
        assert_eq!(form.arguments(), json!({"reserve": 2.5, "later": 1, "maybe": 4}));
    }

    #[test]
    fn an_answer_is_told_by_its_simple_values() {
        assert_eq!(said(&json!({"free_gb": 12.5, "log": ["a"], "state": "started"})), "free gb 12.5 · state started");
        assert_eq!(said(&json!("Unloaded")), "Unloaded");
        for nothing in [json!(null), json!({}), json!([1])] {
            assert_eq!(said(&nothing), t("done"));
        }
    }
}
