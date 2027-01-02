//! The Python script host: one Python process (Gear Comp's own, `install::python`) that runs the
//! user's scripts, menu entries, panels and event handlers with the `gear_comp` package
//! (`python/gear_comp`, shipped as `<install>/python/gear_comp`). Scripts call Gear Comp's agent tools
//! through a private bridge (`GEAR_COMP_RELAY_PORT` / `GEAR_COMP_RELAY_TOKEN`), like the in-app Claude
//! Code: no setting to tick, nothing reachable from outside.
//!
//! Gear Comp talks to the host over its stdin / stdout, one JSON object per line, each with a
//! `type`:
//! - Gear Comp → host: `run {id, code | file, first_line?, args?}`, `event {id, name, data}`,
//!   `menu {id, menu}`, `panel_action {id, panel, widget, value, values}`, `ping`.
//! - host → Gear Comp: `result {id, ok, stdout, stderr, value, repr, error, traceback, line}` (one
//!   for every message with an id), `output {id, stream, text}` (print as it happens),
//!   `register {menus, panels, events}`, `panel_update {panel, values}`, `log {level, text}`,
//!   `pong`.
//!
//! A crash or a hang of Python never reaches Gear Comp: the host is a separate process, read by
//! threads, and Stop kills it. Nothing here waits on the interface thread; `Session` is the
//! blocking form used without a window (farm hooks, `gear-comp --agent --allow-python`).

use crate::bridge::{Bridge, BridgeCall};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// Events a script can subscribe to with `gear_comp.on`; Gear Comp sends only those subscribed.
pub const EVENTS: &[&str] = &[
    "scene_opened",
    "scene_saved",
    "node_created",
    "node_deleted",
    "node_changed",
    "selection_changed",
    "frame_changed",
    "render_started",
    "render_frame_done",
    "render_finished",
];

/// Why the host cannot start, with what to do.
pub const PYTHON_NOT_FOUND: &str = "Gear Comp's Python not found (runtime/python in Gear Comp's folder): reinstall Gear Comp, or set GEAR_COMP_PYTHON to a Python 3.9 or newer (python.exe / bin/python3)";
pub const PACKAGE_NOT_FOUND: &str = "Gear Comp's Python package not found (python/gear_comp in Gear Comp's folder): reinstall Gear Comp";

/// The Python that runs scripts: `GEAR_COMP_PYTHON`, else Gear Comp's own.
pub fn python() -> Result<PathBuf, String> {
    crate::install::python().ok_or_else(|| PYTHON_NOT_FOUND.to_string())
}

/// The folder holding the `gear_comp` package: `<install>/python` (shipped), else the source tree of
/// a development build (`python`).
pub fn package_dir() -> Option<PathBuf> {
    let has_pkg = |d: &Path| d.join("gear_comp").join("__init__.py").is_file();
    if let Some(d) = std::env::var_os("GEAR_COMP_PYTHON_PACKAGE").map(PathBuf::from).filter(|d| has_pkg(d)) {
        return Some(d);
    }
    if let Some(d) = crate::install::find("python").filter(|d| has_pkg(d)) {
        return Some(d);
    }
    // (not in a program built for a package: it holds no path of the source tree it came from)
    const DEV: Option<&str> = match option_env!("GEAR_PACKAGE_BUILD") {
        None => Some(concat!(env!("CARGO_MANIFEST_DIR"), "/../../python")),
        Some(_) => None,
    };
    DEV.map(PathBuf::from).filter(|d| has_pkg(d))
}

/// Script folders, in order: the user's (`<config>/scripts`), then each folder of
/// `GEAR_COMP_SCRIPTS` (a list like PATH: the studio's, the show's…), then the script folders of
/// the add-ons in use (`crate::addons`).
pub fn script_dirs() -> Vec<PathBuf> {
    let mut v = vec![user_scripts_dir()];
    if let Some(list) = std::env::var_os("GEAR_COMP_SCRIPTS") {
        v.extend(std::env::split_paths(&list).filter(|p| !p.as_os_str().is_empty()));
    }
    for d in crate::addons::script_dirs() {
        if !v.contains(&d) {
            v.push(d);
        }
    }
    v
}

/// The user's own script folder (created on demand by whoever writes there).
pub fn user_scripts_dir() -> PathBuf {
    adam_core::platform::config_dir().join("scripts")
}

/// The `startup.py` of each script folder that has one, in folder order.
pub fn startup_scripts() -> Vec<PathBuf> {
    script_dirs().into_iter().map(|d| d.join("startup.py")).filter(|p| p.is_file()).collect()
}

/// The `farm.py` of each `GEAR_COMP_SCRIPTS` folder and of each add-on's script folder (studio-wide
/// render hooks; the user's own folder is not read on a render node).
pub fn farm_scripts() -> Vec<PathBuf> {
    script_dirs().into_iter().skip(1).map(|d| d.join("farm.py")).filter(|p| p.is_file()).collect()
}

/// A script saved as a menu entry: `<scripts folder>/menu/<Sub>/<Name>.py` is the Scripts menu
/// entry "Sub/Name"; a first-lines comment `# shortcut: Ctrl+Alt+P` gives its shortcut.
#[derive(Clone, Debug, PartialEq)]
pub struct FileEntry {
    pub path: String,
    pub file: PathBuf,
    pub shortcut: Option<String>,
}

/// Every menu script of the script folders, sorted by menu path (the first folder wins when
/// two give the same path).
pub fn menu_files() -> Vec<FileEntry> {
    let mut out: Vec<FileEntry> = Vec::new();
    for d in script_dirs() {
        let root = d.join("menu");
        let mut stack = vec![root.clone()];
        while let Some(dir) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("py")) {
                    let Ok(rel) = p.with_extension("").strip_prefix(&root).map(Path::to_path_buf) else { continue };
                    let path = rel.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect::<Vec<_>>().join("/");
                    if out.iter().any(|f| f.path == path) {
                        continue;
                    }
                    out.push(FileEntry { shortcut: file_shortcut(&p), path, file: p });
                }
            }
        }
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// `# shortcut: Ctrl+Alt+P` among a script's first ten lines.
fn file_shortcut(p: &Path) -> Option<String> {
    let text = std::fs::read_to_string(p).ok()?;
    text.lines().take(10).find_map(|l| {
        let l = l.trim_start().strip_prefix('#')?.trim();
        let (k, v) = l.split_once(':')?;
        (k.trim().eq_ignore_ascii_case("shortcut") && !v.trim().is_empty()).then(|| v.trim().to_string())
    })
}

/// A file name for a menu path typed by the user ("Pipeline/Publish shot"): each part cleaned
/// of the characters file systems refuse. None when nothing is left.
pub fn menu_file_for(path: &str) -> Option<PathBuf> {
    let parts: Vec<String> = path
        .split('/')
        .map(|p| p.chars().map(|c| if "<>:\"\\|?*".contains(c) || c.is_control() { '_' } else { c }).collect::<String>().trim().trim_matches('.').to_string())
        .filter(|p| !p.is_empty())
        .collect();
    if parts.is_empty() {
        return None;
    }
    let mut f = user_scripts_dir().join("menu");
    for p in &parts {
        f.push(p);
    }
    Some(f.with_extension("py"))
}

// ---------------------------------------------------------------------------- messages --

/// What a run (or an event, menu or panel handler) gave.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunResult {
    pub id: u64,
    pub ok: bool,
    pub stdout: String,
    pub stderr: String,
    /// The value of the last expression, as JSON when it is (else null; `repr` has it).
    pub value: Value,
    pub repr: Option<String>,
    /// One line: the exception and its message.
    pub error: Option<String>,
    /// The user's frames only, with line numbers.
    pub traceback: Option<String>,
    /// Line of the error in the code that was run.
    pub line: Option<u64>,
}

impl RunResult {
    /// The `run_python` tool's answer.
    pub fn to_tool_value(&self) -> Value {
        json!({"ok": self.ok, "stdout": self.stdout, "stderr": self.stderr, "value": self.value, "repr": self.repr, "error": self.error, "traceback": self.traceback, "line": self.line})
    }

    /// A result made by Gear Comp for a message the host never answered (stopped, crashed, timed out).
    pub fn failed(id: u64, error: &str) -> RunResult {
        RunResult { id, ok: false, error: Some(error.to_string()), ..Default::default() }
    }
}

/// A Scripts menu entry registered by a script.
#[derive(Clone, Debug, PartialEq)]
pub struct MenuEntry {
    pub id: String,
    pub path: String,
    pub shortcut: Option<String>,
}

/// A panel registered by a script: its id, title and widgets (checked, see `validate_panel`).
#[derive(Clone, Debug, PartialEq)]
pub struct PanelSpec {
    pub id: String,
    pub title: String,
    pub widgets: Vec<Widget>,
}

/// What the host's scripts registered (the whole state, sent again when it changes).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Registry {
    pub menus: Vec<MenuEntry>,
    pub panels: Vec<PanelSpec>,
    pub events: Vec<String>,
    /// What was refused in it (a panel that does not validate, an unknown event), for the user.
    pub errors: Vec<String>,
}

/// One message from the host process.
#[derive(Clone, Debug, PartialEq)]
pub enum FromHost {
    Result(RunResult),
    Output { id: u64, stream: String, text: String },
    Register(Registry),
    PanelUpdate { panel: String, values: Map<String, Value> },
    Log { level: String, text: String },
    Pong,
    /// A line Python wrote on its error stream outside the protocol (a crash, a warning).
    Stderr(String),
    /// The process ended (how).
    Exited(String),
    /// A line that is not a message (reported, never fatal).
    Invalid(String),
}

fn s(v: &Value, k: &str) -> String {
    v.get(k).and_then(Value::as_str).unwrap_or_default().to_string()
}

fn opt_s(v: &Value, k: &str) -> Option<String> {
    v.get(k).and_then(Value::as_str).filter(|x| !x.is_empty()).map(str::to_string)
}

/// One line of the host's protocol stream.
pub fn parse_line(line: &str) -> FromHost {
    let Ok(v) = serde_json::from_str::<Value>(line) else { return FromHost::Invalid(line.to_string()) };
    let id = v.get("id").and_then(Value::as_u64).unwrap_or(0);
    match v.get("type").and_then(Value::as_str).unwrap_or_default() {
        "result" => FromHost::Result(RunResult {
            id,
            ok: v.get("ok").and_then(Value::as_bool).unwrap_or(false),
            stdout: s(&v, "stdout"),
            stderr: s(&v, "stderr"),
            value: v.get("value").cloned().unwrap_or(Value::Null),
            repr: opt_s(&v, "repr"),
            error: opt_s(&v, "error"),
            traceback: opt_s(&v, "traceback"),
            line: v.get("line").and_then(Value::as_u64),
        }),
        "output" => FromHost::Output { id, stream: s(&v, "stream"), text: s(&v, "text") },
        "register" => FromHost::Register(parse_registry(&v)),
        "panel_update" => FromHost::PanelUpdate { panel: s(&v, "panel"), values: v.get("values").and_then(Value::as_object).cloned().unwrap_or_default() },
        "log" => FromHost::Log { level: v.get("level").and_then(Value::as_str).unwrap_or("info").to_string(), text: s(&v, "text") },
        "pong" => FromHost::Pong,
        _ => FromHost::Invalid(line.to_string()),
    }
}

/// A `register` message, checked: panels validated, unknown events refused, with the reasons.
pub fn parse_registry(v: &Value) -> Registry {
    let mut r = Registry::default();
    for m in v.get("menus").and_then(Value::as_array).into_iter().flatten() {
        let path = s(m, "path");
        if path.trim().is_empty() {
            r.errors.push("a menu entry without a path was ignored".into());
            continue;
        }
        r.menus.push(MenuEntry { id: opt_s(m, "id").unwrap_or_else(|| path.clone()), path, shortcut: opt_s(m, "shortcut") });
    }
    for p in v.get("panels").and_then(Value::as_array).into_iter().flatten() {
        let title = s(p, "title");
        let id = opt_s(p, "id").unwrap_or_else(|| title.clone());
        match validate_panel(p.get("widgets").unwrap_or(&Value::Null)) {
            Ok(widgets) if !id.trim().is_empty() => r.panels.push(PanelSpec { id, title: if title.is_empty() { s(p, "id") } else { title }, widgets }),
            Ok(_) => r.errors.push("a panel without a title was ignored".into()),
            Err(errs) => r.errors.extend(errs.into_iter().map(|e| format!("panel “{title}”: {e}"))),
        }
    }
    for e in v.get("events").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
        if EVENTS.contains(&e) {
            r.events.push(e.to_string());
        } else {
            r.errors.push(format!("unknown event “{e}” (events: {})", EVENTS.join(", ")));
        }
    }
    r
}

// ------------------------------------------------------------------------------ panels --

/// A widget of a script panel (declarative: Gear Comp draws it and keeps its value).
#[derive(Clone, Debug, PartialEq)]
pub enum Widget {
    Label { id: Option<String>, text: String },
    Button { id: String, label: String },
    Text { id: String, label: String, value: String, multiline: bool },
    Number { id: String, label: String, value: f64, min: Option<f64>, max: Option<f64>, step: f64 },
    Checkbox { id: String, label: String, value: bool },
    Combo { id: String, label: String, options: Vec<String>, value: String },
    Separator,
    Row(Vec<Widget>),
}

/// Widget types, for the messages.
pub const WIDGET_TYPES: &str = "label, button, text, number, checkbox, combo, separator, row";

impl Widget {
    pub fn id(&self) -> Option<&str> {
        match self {
            Widget::Label { id, .. } => id.as_deref(),
            Widget::Button { id, .. } | Widget::Text { id, .. } | Widget::Number { id, .. } | Widget::Checkbox { id, .. } | Widget::Combo { id, .. } => Some(id),
            Widget::Separator | Widget::Row(_) => None,
        }
    }

    /// The value Gear Comp keeps for it (None: a widget without one).
    pub fn initial(&self) -> Option<Value> {
        match self {
            Widget::Label { id: Some(_), text } => Some(json!(text)),
            Widget::Text { value, .. } => Some(json!(value)),
            Widget::Number { value, .. } => Some(json!(value)),
            Widget::Checkbox { value, .. } => Some(json!(value)),
            Widget::Combo { value, .. } => Some(json!(value)),
            _ => None,
        }
    }
}

/// Every widget's starting value, by id.
pub fn initial_values(widgets: &[Widget]) -> Map<String, Value> {
    let mut m = Map::new();
    for w in widgets {
        if let Widget::Row(children) = w {
            m.extend(initial_values(children));
        } else if let (Some(id), Some(v)) = (w.id(), w.initial()) {
            m.insert(id.to_string(), v);
        }
    }
    m
}

/// Checks a panel's widget list and turns it into widgets; every problem is reported (with the
/// widget's place and id), not only the first.
pub fn validate_panel(widgets: &Value) -> Result<Vec<Widget>, Vec<String>> {
    let Some(list) = widgets.as_array() else { return Err(vec!["“widgets” must be a list of widgets".into()]) };
    let mut errors = Vec::new();
    let mut ids = Vec::new();
    let out = widget_list(list, "", 0, &mut ids, &mut errors);
    if errors.is_empty() {
        Ok(out)
    } else {
        Err(errors)
    }
}

fn widget_list(list: &[Value], at: &str, depth: usize, ids: &mut Vec<String>, errors: &mut Vec<String>) -> Vec<Widget> {
    let mut out = Vec::new();
    for (k, w) in list.iter().enumerate() {
        let place = format!("{at}{}", k + 1);
        let Some(o) = w.as_object() else {
            errors.push(format!("widget {place}: must be an object like {{\"type\": \"button\", \"id\": \"go\"}}"));
            continue;
        };
        let ty = o.get("type").and_then(Value::as_str).unwrap_or_default();
        let id = o.get("id").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        let name = |id: &Option<String>| format!("widget {place} ({ty}{})", id.as_ref().map(|i| format!(" “{i}”")).unwrap_or_default());
        let text = |k: &str| o.get(k).and_then(Value::as_str).map(str::to_string);
        // the widget's id, required and unique
        let need_id = |ids: &mut Vec<String>, errors: &mut Vec<String>| -> Option<String> {
            match &id {
                Some(i) if ids.contains(i) => {
                    errors.push(format!("{}: the id is used twice", name(&id)));
                    None
                }
                Some(i) => {
                    ids.push(i.clone());
                    Some(i.clone())
                }
                None => {
                    errors.push(format!("{}: needs an “id” (a non-empty string)", name(&id)));
                    None
                }
            }
        };
        let label = text("label").unwrap_or_default();
        let made = match ty {
            "label" => {
                if id.is_some() {
                    need_id(ids, errors);
                }
                match text("text").or_else(|| text("label")) {
                    Some(t) => Some(Widget::Label { id: id.clone(), text: t }),
                    None => {
                        errors.push(format!("{}: needs a “text”", name(&id)));
                        None
                    }
                }
            }
            "button" => need_id(ids, errors).map(|i| Widget::Button { label: if label.is_empty() { i.clone() } else { label.clone() }, id: i }),
            "text" => {
                let value = match o.get("value") {
                    None | Some(Value::Null) => Some(String::new()),
                    Some(Value::String(v)) => Some(v.clone()),
                    Some(_) => {
                        errors.push(format!("{}: “value” must be a string", name(&id)));
                        None
                    }
                };
                let i = need_id(ids, errors);
                i.zip(value).map(|(i, value)| Widget::Text { id: i, label: label.clone(), value, multiline: o.get("multiline").and_then(Value::as_bool).unwrap_or(false) })
            }
            "number" => {
                let num = |k: &str, errors: &mut Vec<String>| -> Option<Option<f64>> {
                    match o.get(k) {
                        None | Some(Value::Null) => Some(None),
                        Some(v) => match v.as_f64().filter(|x| x.is_finite()) {
                            Some(x) => Some(Some(x)),
                            None => {
                                errors.push(format!("{}: “{k}” must be a number", name(&id)));
                                None
                            }
                        },
                    }
                };
                let (min, max, step, value) = (num("min", errors), num("max", errors), num("step", errors), num("value", errors));
                let i = need_id(ids, errors);
                match (i, min, max, step, value) {
                    (Some(i), Some(min), Some(max), Some(step), Some(value)) => {
                        let mut bad = false;
                        if let (Some(a), Some(b)) = (min, max) {
                            if a > b {
                                errors.push(format!("{}: min {a} is above max {b}", name(&id)));
                                bad = true;
                            }
                        }
                        let step = step.unwrap_or(0.0);
                        if step < 0.0 {
                            errors.push(format!("{}: “step” must be 0 (free) or more", name(&id)));
                            bad = true;
                        }
                        // no value: 0, brought into the range
                        let value = value.unwrap_or_else(|| 0.0f64.max(min.unwrap_or(f64::NEG_INFINITY)).min(max.unwrap_or(f64::INFINITY)));
                        if min.is_some_and(|a| value < a) || max.is_some_and(|b| value > b) {
                            errors.push(format!("{}: value {value} is outside [{}, {}]", name(&id), min.map_or("-inf".into(), |a| a.to_string()), max.map_or("inf".into(), |b| b.to_string())));
                            bad = true;
                        }
                        (!bad).then(|| Widget::Number { id: i, label: label.clone(), value, min, max, step })
                    }
                    _ => None,
                }
            }
            "checkbox" => {
                let value = match o.get("value") {
                    None | Some(Value::Null) => Some(false),
                    Some(Value::Bool(b)) => Some(*b),
                    Some(_) => {
                        errors.push(format!("{}: “value” must be true or false", name(&id)));
                        None
                    }
                };
                need_id(ids, errors).zip(value).map(|(i, value)| Widget::Checkbox { id: i, label: label.clone(), value })
            }
            "combo" => {
                let options: Option<Vec<String>> = o.get("options").and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect::<Vec<_>>()).filter(|v: &Vec<String>| !v.is_empty() && Some(v.len()) == o.get("options").and_then(Value::as_array).map(Vec::len));
                if options.is_none() {
                    errors.push(format!("{}: “options” must be a non-empty list of strings", name(&id)));
                }
                let value = match (o.get("value"), &options) {
                    (None | Some(Value::Null), Some(opts)) => Some(opts[0].clone()),
                    (Some(Value::String(v)), Some(opts)) if opts.contains(v) => Some(v.clone()),
                    (Some(v), Some(opts)) => {
                        errors.push(format!("{}: value {v} is not one of the options {opts:?}", name(&id)));
                        None
                    }
                    _ => None,
                };
                let i = need_id(ids, errors);
                match (i, options, value) {
                    (Some(i), Some(options), Some(value)) => Some(Widget::Combo { id: i, label: label.clone(), options, value }),
                    _ => None,
                }
            }
            "separator" => Some(Widget::Separator),
            "row" => {
                if depth >= 3 {
                    errors.push(format!("{}: rows nest at most 3 deep", name(&id)));
                    None
                } else {
                    match o.get("children").and_then(Value::as_array) {
                        Some(ch) => Some(Widget::Row(widget_list(ch, &format!("{place}."), depth + 1, ids, errors))),
                        None => {
                            errors.push(format!("{}: needs “children” (a list of widgets)", name(&id)));
                            None
                        }
                    }
                }
            }
            "" => {
                errors.push(format!("widget {place}: needs a “type” ({WIDGET_TYPES})"));
                None
            }
            other => {
                errors.push(format!("widget {place}: unknown type “{other}” ({WIDGET_TYPES})"));
                None
            }
        };
        out.extend(made);
    }
    out
}

// -------------------------------------------------------------------------------- host --

/// The host process and the threads that read it.
pub struct Host {
    child: Arc<Mutex<Option<Child>>>,
    input: mpsc::Sender<String>,
    events: mpsc::Receiver<FromHost>,
    next: u64,
    pub started: Instant,
}

impl Host {
    /// Starts the host: `python -I -c "…import gear_comp.host; gear_comp.host.main()"`, the package found in
    /// `package`, the private bridge in the environment.
    pub fn start(python: &Path, package: &Path, port: u16, token: &str) -> Result<Host, String> {
        let mut cmd = crate::install::python_command(python);
        cmd.args(["-I", "-u", "-c", "import os, sys; sys.path.insert(0, os.environ['GEAR_COMP_PACKAGE_DIR']); import gear_comp.host; gear_comp.host.main()"])
            .env("GEAR_COMP_PACKAGE_DIR", package)
            .env("GEAR_COMP_RELAY_PORT", port.to_string())
            .env("GEAR_COMP_RELAY_TOKEN", token)
            .env("GEAR_COMP_SCRIPT_HOST", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().map_err(|e| format!("cannot start Python ({}): {e}", python.display()))?;
        let (stdin, stdout, stderr) = (child.stdin.take(), child.stdout.take(), child.stderr.take());
        let child = Arc::new(Mutex::new(Some(child)));
        let (tx, rx) = mpsc::channel();
        // writes in a thread of their own: a host that stops reading never blocks Gear Comp
        let (in_tx, in_rx) = mpsc::channel::<String>();
        if let Some(mut stdin) = stdin {
            std::thread::spawn(move || {
                for line in in_rx {
                    if stdin.write_all(line.as_bytes()).and_then(|_| stdin.write_all(b"\n")).and_then(|_| stdin.flush()).is_err() {
                        break;
                    }
                }
            });
        }
        if let Some(err) = stderr {
            let tx = tx.clone();
            std::thread::spawn(move || {
                for l in BufReader::new(err).lines().map_while(Result::ok) {
                    if tx.send(FromHost::Stderr(l)).is_err() {
                        break;
                    }
                }
            });
        }
        if let Some(out) = stdout {
            let ch = child.clone();
            std::thread::spawn(move || {
                for l in BufReader::new(out).lines().map_while(Result::ok) {
                    if l.trim().is_empty() {
                        continue;
                    }
                    if tx.send(parse_line(&l)).is_err() {
                        return;
                    }
                }
                // the stream closed: the process is ending; how it ended, once known
                let t0 = Instant::now();
                let how = loop {
                    let st = ch.lock().ok().and_then(|mut c| c.as_mut().map(|c| c.try_wait()));
                    match st {
                        Some(Ok(Some(s))) => break exit_text(s),
                        Some(Ok(None)) if t0.elapsed() < Duration::from_secs(3) => std::thread::sleep(Duration::from_millis(20)),
                        None => break "stopped".to_string(),
                        _ => break "ended".to_string(),
                    }
                };
                let _ = tx.send(FromHost::Exited(how));
            });
        }
        Ok(Host { child, input: in_tx, events: rx, next: 1, started: Instant::now() })
    }

    /// Sends a message of type `kind` with `fields`; returns its id.
    pub fn send(&mut self, kind: &str, fields: Value) -> u64 {
        let id = self.next;
        self.next += 1;
        let mut m = match fields {
            Value::Object(o) => o,
            _ => Map::new(),
        };
        m.insert("type".into(), json!(kind));
        m.insert("id".into(), json!(id));
        let _ = self.input.send(Value::Object(m).to_string());
        id
    }

    /// Runs code (one shared namespace, like a console). `first_line`: where the code starts in
    /// the editor, so tracebacks give the editor's line numbers.
    pub fn run_code(&mut self, code: &str, first_line: usize) -> u64 {
        self.send("run", json!({"code": code, "first_line": first_line.max(1)}))
    }

    /// Runs a file in its own namespace (`args`: given to it as `args`).
    pub fn run_file(&mut self, file: &Path, args: Value) -> u64 {
        self.send("run", json!({"file": file, "args": args}))
    }

    /// Messages received since the last call (never waits).
    pub fn poll(&self) -> Vec<FromHost> {
        self.events.try_iter().collect()
    }

    /// Waits at most `d` for the next message.
    pub fn recv_timeout(&self, d: Duration) -> Option<FromHost> {
        self.events.recv_timeout(d).ok()
    }

    /// The process is still running.
    pub fn alive(&self) -> bool {
        self.child.lock().ok().and_then(|mut c| c.as_mut().map(|c| matches!(c.try_wait(), Ok(None)))).unwrap_or(false)
    }

    /// Stops the process at once (its scripts' state is lost).
    pub fn kill(&mut self) {
        if let Ok(mut c) = self.child.lock() {
            if let Some(mut ch) = c.take() {
                let _ = ch.kill();
                let _ = ch.wait();
            }
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.kill();
    }
}

fn exit_text(s: std::process::ExitStatus) -> String {
    match s.code() {
        Some(0) => "ended".into(),
        Some(c) => format!("ended with code {c}"),
        None => "was stopped".into(),
    }
}

// ----------------------------------------------------------------------------- session --

/// What a tool call costs a script host's caller: run on the scene by whoever owns it.
pub type Serve<'a> = dyn FnMut(&str, &Value) -> Result<Value, String> + 'a;

/// The refusal of a nested `run_python` (the script calling it is already the host's).
pub const NESTED_RUN: &str = "run_python cannot be called from a Python script: the code already runs in the script host (call the function directly)";

/// A host with its own bridge, driven by a caller that owns a scene without a window (the farm,
/// `gear-comp --agent --allow-python`): calls are served when the caller pumps.
pub struct Session {
    pub host: Host,
    pub bridge: Bridge,
    results: HashMap<u64, RunResult>,
    /// Everything else the host said (output, logs, registrations, crash), in order.
    pub notes: Vec<FromHost>,
    exited: Option<String>,
}

impl Session {
    pub fn start() -> Result<Session, String> {
        let py = python()?;
        let pkg = package_dir().ok_or(PACKAGE_NOT_FOUND)?;
        let bridge = Bridge::start().map_err(|e| format!("script host bridge: {e}"))?;
        let host = Host::start(&py, &pkg, bridge.port, &bridge.token)?;
        Ok(Session { host, bridge, results: HashMap::new(), notes: Vec::new(), exited: None })
    }

    /// Serves the tool calls waiting and reads the host; returns whether anything happened.
    pub fn pump(&mut self, serve: &mut Serve) -> bool {
        let mut any = false;
        for c in self.bridge.calls.try_iter().collect::<Vec<BridgeCall>>() {
            any = true;
            let r = if c.name == "run_python" { Err(NESTED_RUN.to_string()) } else { serve(&c.name, &c.args) };
            let _ = c.reply.send(r);
        }
        for m in self.host.poll() {
            any = true;
            self.take(m);
        }
        any
    }

    fn take(&mut self, m: FromHost) {
        match m {
            FromHost::Result(r) => {
                self.results.insert(r.id, r);
            }
            FromHost::Exited(how) => {
                self.exited = Some(how.clone());
                self.notes.push(FromHost::Exited(how));
            }
            other => self.notes.push(other),
        }
    }

    /// The answer to message `id` if it has come (never waits; call `pump` first).
    pub fn take_result(&mut self, id: u64) -> Option<RunResult> {
        self.results.remove(&id)
    }

    /// The process ended (and how).
    pub fn exited(&self) -> Option<&str> {
        self.exited.as_deref()
    }

    /// Waits for the answer to message `id`, serving tool calls meanwhile. A host that ends or a
    /// time limit gives a failed result (the host is stopped at the limit).
    pub fn wait(&mut self, id: u64, timeout: Duration, serve: &mut Serve) -> RunResult {
        self.wait_all(&[id], timeout, serve).pop().unwrap_or_else(|| RunResult::failed(id, "no answer"))
    }

    /// Waits for the answers to several messages (in the order asked).
    pub fn wait_all(&mut self, ids: &[u64], timeout: Duration, serve: &mut Serve) -> Vec<RunResult> {
        let t0 = Instant::now();
        loop {
            self.pump(serve);
            if ids.iter().all(|i| self.results.contains_key(i)) {
                break;
            }
            if let Some(how) = self.exited.clone() {
                let msg = format!("the script host {how}{}", self.last_stderr().map(|l| format!(": {l}")).unwrap_or_default());
                return ids.iter().map(|i| self.results.remove(i).unwrap_or_else(|| RunResult::failed(*i, &msg))).collect();
            }
            if t0.elapsed() >= timeout {
                self.host.kill();
                let msg = format!("timed out after {:.0} s: the script host was stopped", timeout.as_secs_f64());
                self.exited = Some("was stopped (time limit)".into());
                return ids.iter().map(|i| self.results.remove(i).unwrap_or_else(|| RunResult::failed(*i, &msg))).collect();
            }
            // a short wait for the next message (tool calls are checked again right after)
            if let Some(m) = self.host.recv_timeout(Duration::from_millis(5)) {
                self.take(m);
            }
        }
        ids.iter().map(|i| self.results.remove(i).unwrap()).collect()
    }

    /// The last line Python wrote on its error stream (why it crashed).
    fn last_stderr(&self) -> Option<&str> {
        self.notes.iter().rev().find_map(|n| match n {
            FromHost::Stderr(l) if !l.trim().is_empty() => Some(l.as_str()),
            _ => None,
        })
    }

    /// Notes taken out (the caller reports them).
    pub fn take_notes(&mut self) -> Vec<FromHost> {
        std::mem::take(&mut self.notes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_du_script() {
        let r = parse_line(r#"{"type":"result","id":4,"ok":false,"stdout":"a\n","error":"NameError: name 'x' is not defined","traceback":"  File \"<script 1>\", line 3","line":3}"#);
        let FromHost::Result(r) = r else { panic!("{r:?}") };
        assert_eq!((r.id, r.ok, r.stdout.as_str(), r.line), (4, false, "a\n", Some(3)));
        assert_eq!(r.to_tool_value()["error"], "NameError: name 'x' is not defined");
        assert_eq!(parse_line(r#"{"type":"output","id":2,"stream":"stdout","text":"hi"}"#), FromHost::Output { id: 2, stream: "stdout".into(), text: "hi".into() });
        assert_eq!(parse_line(r#"{"type":"pong"}"#), FromHost::Pong);
        assert!(matches!(parse_line("not json"), FromHost::Invalid(_)));
        assert!(matches!(parse_line(r#"{"type":"what"}"#), FromHost::Invalid(_)));
        let reg = parse_line(
            r#"{"type":"register","menus":[{"id":"m1","path":"Pipeline/Publish","shortcut":"Ctrl+Alt+P"},{"path":""}],
               "panels":[{"id":"p","title":"Shot tools","widgets":[{"type":"button","id":"go"}]},{"title":"Bad","widgets":[{"type":"knob"}]}],
               "events":["frame_changed","nope"]}"#,
        );
        let FromHost::Register(reg) = reg else { panic!() };
        assert_eq!(reg.menus, vec![MenuEntry { id: "m1".into(), path: "Pipeline/Publish".into(), shortcut: Some("Ctrl+Alt+P".into()) }]);
        assert_eq!(reg.panels.len(), 1);
        assert_eq!(reg.panels[0].widgets, vec![Widget::Button { id: "go".into(), label: "go".into() }]);
        assert_eq!(reg.events, vec!["frame_changed".to_string()]);
        assert_eq!(reg.errors.len(), 3, "{:?}", reg.errors);
        assert!(reg.errors.iter().any(|e| e.contains("unknown type “knob”")));
        assert!(reg.errors.iter().any(|e| e.contains("unknown event “nope”")));
    }

    /// Panels: every widget type accepted with its defaults; every mistake reported with the
    /// widget's place and id.
    #[test]
    fn panneaux_valides() {
        let ok = json!([
            {"type": "label", "text": "Shot"},
            {"type": "label", "id": "status", "text": "idle"},
            {"type": "button", "id": "go", "label": "Version up"},
            {"type": "text", "id": "comment"},
            {"type": "number", "id": "gain", "min": 0, "max": 4, "step": 0.1, "value": 1},
            {"type": "number", "id": "free"},
            {"type": "checkbox", "id": "burn", "label": "Burn-in", "value": true},
            {"type": "combo", "id": "res", "options": ["full", "half"]},
            {"type": "separator"},
            {"type": "row", "children": [{"type": "button", "id": "a"}, {"type": "button", "id": "b"}]}
        ]);
        let w = validate_panel(&ok).unwrap();
        assert_eq!(w.len(), 10);
        let v = initial_values(&w);
        assert_eq!(v["status"], "idle");
        assert_eq!(v["comment"], "");
        assert_eq!(v["gain"], 1.0);
        assert_eq!(v["free"], 0.0);
        assert_eq!(v["burn"], true);
        assert_eq!(v["res"], "full");
        assert!(!v.contains_key("go"));
        let bad = json!([
            {"type": "button"},
            {"type": "number", "id": "n", "min": 2, "max": 1},
            {"type": "number", "id": "m", "min": 0, "max": 1, "value": 3},
            {"type": "combo", "id": "c", "options": []},
            {"type": "combo", "id": "d", "options": ["a"], "value": "z"},
            {"type": "checkbox", "id": "k", "value": "yes"},
            {"type": "button", "id": "dup"},
            {"type": "row", "children": [{"type": "button", "id": "dup"}]},
            {"type": "slider", "id": "s"},
            {"id": "t"},
            "text"
        ]);
        let errs = validate_panel(&bad).unwrap_err();
        let has = |s: &str| errs.iter().any(|e| e.contains(s));
        assert!(has("widget 1 (button): needs an “id”"), "{errs:#?}");
        assert!(has("widget 2 (number “n”): min 2 is above max 1"), "{errs:#?}");
        assert!(has("value 3 is outside [0, 1]"), "{errs:#?}");
        assert!(has("widget 4 (combo “c”): “options” must be"), "{errs:#?}");
        assert!(has("is not one of the options"), "{errs:#?}");
        assert!(has("“value” must be true or false"), "{errs:#?}");
        assert!(has("widget 8.1 (button “dup”): the id is used twice"), "{errs:#?}");
        assert!(has("unknown type “slider”"), "{errs:#?}");
        assert!(has("widget 10: needs a “type”"), "{errs:#?}");
        assert!(has("widget 11: must be an object"), "{errs:#?}");
        assert!(validate_panel(&json!({"type": "button"})).is_err());
    }

    #[test]
    fn fichiers_de_menu() {
        let f = menu_file_for("Pipeline/Publish: shot?").unwrap();
        assert!(f.ends_with(Path::new("menu").join("Pipeline").join("Publish_ shot_.py")), "{f:?}");
        assert!(menu_file_for(" / ").is_none());
        let dir = std::env::temp_dir().join(format!("adam_menu_files_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.py"), "# Publish\n# shortcut: Ctrl+Alt+P\nprint(1)\n").unwrap();
        std::fs::write(dir.join("b.py"), "print(2)\n").unwrap();
        assert_eq!(file_shortcut(&dir.join("a.py")).as_deref(), Some("Ctrl+Alt+P"));
        assert_eq!(file_shortcut(&dir.join("b.py")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The package is found in the source tree of a development build.
    #[test]
    fn paquet_trouve() {
        let d = package_dir().expect("python/gear_comp in the source tree");
        assert!(d.join("gear_comp").join("host.py").is_file());
    }

    /// End to end with a real Python (the machine's, through GEAR_COMP_PYTHON; skipped without
    /// one): a script calls a tool through the private bridge, prints, returns a value; an error
    /// comes back with its line; a time limit stops the host.
    #[test]
    fn session_de_bout_en_bout() {
        let mut s = match Session::start() {
            Ok(s) => s,
            Err(e) => {
                eprintln!("skipped (no Python): {e}");
                return;
            }
        };
        let mut seen = Vec::new();
        let mut serve = |name: &str, a: &Value| -> Result<Value, String> {
            seen.push(name.to_string());
            match name {
                "scene_overview" => Ok(json!({"frame": 7, "nodes": [{"id": 0, "name": "Read1"}], "args": a})),
                _ => Err(format!("unknown tool: {name}")),
            }
        };
        let id = s.host.run_code("import gear_comp\nov = gear_comp.tools.scene_overview()\nprint('frame', ov['frame'])\nov['nodes'][0]['name']", 1);
        let r = s.wait(id, Duration::from_secs(60), &mut serve);
        assert!(r.ok, "{r:?}");
        assert_eq!(r.stdout, "frame 7\n");
        assert_eq!(r.value, json!("Read1"));
        // the namespace is kept from one run to the next; an error points at its line
        let id = s.host.run_code("x = ov['frame'] * 2\n\ngear_comp.tools.node_details(id=x)", 10);
        let r = s.wait(id, Duration::from_secs(60), &mut serve);
        assert!(!r.ok);
        assert_eq!(r.line, Some(12), "{r:?}");
        assert!(r.error.as_deref().unwrap_or_default().contains("unknown tool: node_details"), "{r:?}");
        assert!(!r.traceback.as_deref().unwrap_or_default().contains("_bridge.py"), "{r:?}");
        let id = s.host.run_code("run = gear_comp.call('run_python', code='1')", 1);
        let r = s.wait(id, Duration::from_secs(60), &mut serve);
        assert!(r.error.as_deref().unwrap_or_default().contains("cannot be called from a Python script"), "{r:?}");
        let id = s.host.run_code("import time\nwhile True: time.sleep(0.01)", 1);
        let r = s.wait(id, Duration::from_millis(1500), &mut serve);
        assert!(r.error.as_deref().unwrap_or_default().starts_with("timed out"), "{r:?}");
        assert!(!s.host.alive());
        assert_eq!(seen, vec!["scene_overview".to_string(), "node_details".to_string()]);
    }
}
