//! Python scripting in the window: the script host (`adam_engine::script_host`) started on first
//! use, the Script Editor tab, the Scripts menu (script entries, menu files, panels), script
//! panels as tabs, events sent to the host, startup scripts and the agents' `run_python`.
//!
//! Nothing here waits for Python: messages go to the host through its stdin thread, answers
//! are read each frame from its reader threads, and the scripts' tool calls arrive on the
//! host's private bridge and run on the interface thread like any agent's (shown "py" in the
//! Assistant panel). A script run that changed the scene becomes one undo step when the host
//! has nothing left to do.
//!
//! Each host start gets a new private bridge (a new port and token): processes an earlier host
//! started lose their access to the tools. When the user unticks Assistant > Let agents run Python
//! scripts after an agent ran code in the host, the host is stopped (what that code registered
//! goes with it); it starts again, with the startup scripts, at the next script run. Elements
//! that run Python, or save Python that will run (the Script Editor's Save buttons), are drawn in
//! a `guide_ui::RunsPython` scope: an agent's `click_ui` on them needs the same box.

use crate::gutter::Gutter;
use crate::assistant::{self, Assistant, Call};
use crate::guide_ui;
use crate::i18n::{fill, t};
use crate::shortcuts::Combo;
use crate::{App, Tab};
use adam_engine::bridge::{Bridge, BridgeCall};
use adam_engine::script_host::{self as sh, FromHost, Host, RunResult, Widget};
use eframe::egui::{self, RichText};
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// run_python's time limit when none is given, and the most it may ask.
const AGENT_TIMEOUT: f64 = 60.0;
const AGENT_TIMEOUT_MAX: f64 = 900.0;
/// The output pane keeps this many lines (the oldest go).
const OUT_MAX: usize = 5000;
/// Output lines `script_editor` returns (the last ones).
const EDITOR_OUTPUT_LINES: usize = 80;
/// Scripts of the editor's history `script_editor` returns (the newest first).
const EDITOR_HISTORY: usize = 10;
const EDITOR_HISTORY_CHARS: usize = 4000;
/// Longest code `script_editor` puts in the editor.
pub const EDITOR_CODE_MAX: usize = 1 << 20;
/// Node events: how often the graph is compared, and the pause before node_changed is sent.
const DIFF_EVERY: Duration = Duration::from_millis(250);
const CHANGED_PAUSE: Duration = Duration::from_millis(400);

/// What a message sent to the host was for (its answer goes there).
enum Job {
    Editor,
    Agent { reply: mpsc::Sender<Result<Value, String>>, deadline: Instant, timeout: f64, mark: &'static str, args: Value },
    File(String),
    Menu(String),
    Panel(String),
    Event(String),
}

/// A line of the Script Editor's output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Out {
    Code,
    Stdout,
    Stderr,
    Value,
    Error,
    Info,
    Warn,
}

/// A panel registered by a script, as Gear Comp keeps it.
pub struct Panel {
    pub id: String,
    pub title: String,
    pub widgets: Vec<Widget>,
    pub values: Map<String, Value>,
    /// Registered by the running host (false: the host stopped and has not registered it again).
    pub live: bool,
}

/// A Scripts menu entry: registered by a script (its menu id) or a menu file.
#[derive(Clone, Debug, PartialEq)]
enum Entry {
    Script(String),
    File(PathBuf),
}

#[derive(Default)]
pub struct Scripts {
    host: Option<Host>,
    bridge: Option<Bridge>,
    jobs: HashMap<u64, Job>,
    /// Tool calls from scripts, waiting for the interface thread.
    calls: Vec<BridgeCall>,
    pub out: Vec<(Out, String)>,
    /// The Script Editor: code, file, recent files, menu path being typed for "Save as menu entry".
    pub code: String,
    pub path: Option<PathBuf>,
    pub recent: Vec<String>,
    /// Scripts run from the editor (Ctrl+[ / Ctrl+]).
    pub history: History,
    menu_path: Option<String>,
    saved_state: String,
    state_at: Option<Instant>,
    /// What the host registered: menu entries (id, path, shortcut), events; panels by id.
    menus: Vec<sh::MenuEntry>,
    events: HashSet<String>,
    pub panels: Vec<Panel>,
    files: Vec<sh::FileEntry>,
    /// Shortcuts of the Scripts menu entries (refused ones left out).
    keys: Vec<(Combo, Entry)>,
    /// A script tool call changed the scene since the host was last idle (one undo step).
    pub changed_scene: bool,
    /// Line of the editor's code where its last run failed (tinted in the editor until it is edited).
    pub error_line: Option<usize>,
    /// The editor's code and file before an agent replaced them ("Restore previous code").
    prev_code: Option<(String, Option<PathBuf>)>,
    /// The code an agent last put in the editor (replace).
    agent_code: Option<String>,
    loaded: bool,
    /// An agent's run_python ran in the host since it started.
    agent_ran: bool,
    /// The Assistant menu's box "Let agents run Python scripts" as last seen (None: not yet).
    python_was: Option<bool>,
    /// The host was stopped with the startup scripts' registrations: they run again when it starts.
    rerun_startup: bool,
    /// Events: the graph's node signatures, ids changed and when, last selection and frame, and
    /// the events in flight (frame_changed / node_changed wait for the previous one).
    sig: Option<HashMap<usize, u64>>,
    diff_at: Option<Instant>,
    changed: BTreeSet<usize>,
    changed_at: Option<Instant>,
    last_sel: Option<Vec<usize>>,
    last_frame: Option<i32>,
    in_flight: HashMap<String, u64>,
    queued: HashMap<String, Value>,
}

/// Runs kept in the Script Editor's history, and the most text they may take together (the
/// oldest go first).
const HISTORY_MAX: usize = 100;
const HISTORY_BYTES: usize = 4 << 20;

/// A script run from the editor: its code and the file the editor had.
#[derive(Clone, Debug, PartialEq)]
pub struct HistoryEntry {
    pub code: String,
    pub path: Option<PathBuf>,
}

/// The Script Editor's history: the scripts run from it (oldest first), kept between sessions,
/// browsed with Ctrl+[ (previous) and Ctrl+] (next). Browsing starts from the editor's own code,
/// which comes back after the newest run.
#[derive(Default, Debug)]
pub struct History {
    pub runs: Vec<HistoryEntry>,
    /// The run the editor shows (None: its own code).
    pos: Option<usize>,
    /// The editor's code and file when browsing started.
    draft: Option<HistoryEntry>,
}

impl History {
    /// A run added as the newest (an earlier identical one moves here); browsing ends.
    pub fn push(&mut self, code: &str, path: Option<PathBuf>) {
        self.stop_browsing();
        if code.trim().is_empty() {
            return;
        }
        self.runs.retain(|r| r.code != code);
        self.runs.push(HistoryEntry { code: code.to_string(), path });
        let excess = self.runs.len().saturating_sub(HISTORY_MAX);
        self.runs.drain(..excess);
        while self.runs.len() > 1 && self.runs.iter().map(|r| r.code.len()).sum::<usize>() > HISTORY_BYTES {
            self.runs.remove(0);
        }
    }

    /// The run before the one shown (the newest when the editor shows its own code, which is kept
    /// as `current`); None at the oldest.
    pub fn previous(&mut self, current: HistoryEntry) -> Option<HistoryEntry> {
        let pos = match self.pos {
            None if self.runs.is_empty() => return None,
            None => {
                self.draft = Some(current);
                self.runs.len() - 1
            }
            Some(0) => return None,
            Some(p) => p - 1,
        };
        self.pos = Some(pos);
        self.runs.get(pos).cloned()
    }

    /// The run after the one shown, or after the newest the editor's own code; None when the
    /// editor already shows its own code.
    pub fn next(&mut self) -> Option<HistoryEntry> {
        let p = self.pos?;
        if p + 1 < self.runs.len() {
            self.pos = Some(p + 1);
            return self.runs.get(p + 1).cloned();
        }
        self.pos = None;
        self.draft.take()
    }

    /// Run `k` (0 = oldest) shown, as if browsed to.
    pub fn at(&mut self, k: usize, current: HistoryEntry) -> Option<HistoryEntry> {
        let e = self.runs.get(k).cloned()?;
        if self.pos.is_none() {
            self.draft = Some(current);
        }
        self.pos = Some(k);
        Some(e)
    }

    /// Browsing ends (the code was edited, replaced or run): the next Ctrl+[ starts from it.
    pub fn stop_browsing(&mut self) {
        self.pos = None;
        self.draft = None;
    }

    /// Which run the editor shows (1 = oldest) and how many there are; None: its own code.
    pub fn position(&self) -> Option<(usize, usize)> {
        self.pos.map(|p| (p + 1, self.runs.len()))
    }

    pub fn to_json(&self) -> String {
        Value::Array(self.runs.iter().map(|r| json!({"code": r.code, "path": r.path})).collect()).to_string()
    }

    /// The runs read back (an unreadable file: none).
    pub fn from_json(s: &str) -> History {
        let v: Value = serde_json::from_str(s).unwrap_or_default();
        let mut h = History::default();
        for r in v.as_array().into_iter().flatten() {
            if let Some(code) = r["code"].as_str() {
                h.push(code, r["path"].as_str().map(PathBuf::from));
            }
        }
        h
    }
}

fn history_path() -> PathBuf {
    adam_core::platform::data_dir().join("script_history.json")
}

/// A panel's tab id: a stable hash of its id (FNV-1a), kept in saved layouts.
pub fn panel_key(id: &str) -> u64 {
    id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

static TITLES: std::sync::Mutex<Option<HashMap<u64, &'static str>>> = std::sync::Mutex::new(None);

fn titles_path() -> PathBuf {
    adam_core::platform::data_dir().join("script_panels.json")
}

/// The title of a script panel's tab (remembered across sessions so a restored tab is named
/// before its script registers it again).
pub fn panel_title(key: u64) -> &'static str {
    let mut g = TITLES.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(|| {
        let v: HashMap<String, String> = std::fs::read_to_string(titles_path()).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
        v.into_iter().filter_map(|(k, t)| Some((k.parse().ok()?, &*Box::leak(t.into_boxed_str())))).collect()
    });
    map.get(&key).copied().unwrap_or_else(|| t("Script panel"))
}

/// Remembers panel titles (each distinct title is kept for the session: a few bytes each).
fn note_titles(panels: &[Panel]) {
    let _ = panel_title(0);
    let mut g = TITLES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = g.as_mut() else { return };
    let mut changed = false;
    for p in panels {
        let k = panel_key(&p.id);
        if map.get(&k).copied() != Some(p.title.as_str()) {
            map.insert(k, Box::leak(p.title.clone().into_boxed_str()));
            changed = true;
        }
    }
    if changed {
        let v: HashMap<String, &str> = map.iter().map(|(k, t)| (k.to_string(), *t)).collect();
        let _ = std::fs::create_dir_all(adam_core::platform::data_dir());
        let _ = std::fs::write(titles_path(), serde_json::to_string(&v).unwrap_or_default());
    }
}

fn state_path() -> PathBuf {
    adam_core::platform::data_dir().join("script_editor.json")
}

/// A hasher fed by serde (a node's settings hashed without building their text).
struct HashWriter(std::collections::hash_map::DefaultHasher);

impl std::io::Write for HashWriter {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        use std::hash::Hasher;
        self.0.write(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn node_sig(n: &adam_engine::Node) -> u64 {
    use std::hash::Hasher;
    let mut w = HashWriter(Default::default());
    let _ = serde_json::to_writer(&mut w, n);
    w.0.finish()
}

impl Scripts {
    fn say(&mut self, kind: Out, text: impl Into<String>) {
        let text = text.into();
        // stdout and stderr come in pieces: continue the last line of the same stream
        if matches!(kind, Out::Stdout | Out::Stderr) {
            if let Some((k, last)) = self.out.last_mut() {
                if *k == kind && !last.ends_with('\n') {
                    last.push_str(&text);
                    return;
                }
            }
        }
        self.out.push((kind, text));
        if self.out.len() > OUT_MAX {
            self.out.drain(..self.out.len() - OUT_MAX);
        }
    }

    fn load_state(&mut self) {
        let v: Value = std::fs::read_to_string(state_path()).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
        self.code = v["code"].as_str().unwrap_or("import gear_comp\n\nscene = gear_comp.Scene()\nprint(len(scene), 'nodes')\n").to_string();
        self.path = v["path"].as_str().map(PathBuf::from);
        self.recent = v["recent"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
        self.saved_state = self.state_text();
        self.history = std::fs::read_to_string(history_path()).map(|s| History::from_json(&s)).unwrap_or_default();
    }

    /// The editor's code is run: it becomes the newest entry of the history, saved at once.
    fn note_run(&mut self) {
        self.history.push(&self.code, self.path.clone());
        let _ = std::fs::create_dir_all(adam_core::platform::data_dir());
        let _ = std::fs::write(history_path(), self.history.to_json());
    }

    /// Ctrl+[ (`back`) or Ctrl+]: the previous or next script of the history in the editor.
    pub fn browse_history(&mut self, back: bool) {
        let shown = if back {
            let current = HistoryEntry { code: self.code.clone(), path: self.path.clone() };
            self.history.previous(current)
        } else {
            self.history.next()
        };
        match shown {
            Some(e) => self.show_entry(e),
            None if self.history.runs.is_empty() => self.say(Out::Info, t("No script run yet: the history fills as you run scripts.")),
            None if back => self.say(Out::Info, t("This is the oldest script of the history.")),
            None => {}
        }
    }

    /// Run `k` of the history (0 = oldest) in the editor (Script history menu).
    pub fn history_at(&mut self, k: usize) {
        let current = HistoryEntry { code: self.code.clone(), path: self.path.clone() };
        if let Some(e) = self.history.at(k, current) {
            self.show_entry(e);
        }
    }

    fn show_entry(&mut self, e: HistoryEntry) {
        self.code = e.code;
        self.path = e.path;
        self.error_line = None;
    }

    fn state_text(&self) -> String {
        json!({"code": self.code, "path": self.path, "recent": self.recent}).to_string()
    }

    /// The editor's text and recent files, saved a little after they change.
    fn save_state(&mut self, now: bool) {
        let s = self.state_text();
        if s == self.saved_state {
            self.state_at = None;
            return;
        }
        let due = *self.state_at.get_or_insert_with(Instant::now);
        if now || due.elapsed() > Duration::from_secs(3) {
            let _ = std::fs::create_dir_all(adam_core::platform::data_dir());
            let _ = std::fs::write(state_path(), &s);
            self.saved_state = s;
            self.state_at = None;
        }
    }

    fn push_recent(&mut self, p: &std::path::Path) {
        let s = p.to_string_lossy().to_string();
        self.recent.retain(|r| adam_core::platform::path_key(r) != adam_core::platform::path_key(&s));
        self.recent.insert(0, s);
        self.recent.truncate(12);
    }

    pub fn running(&self) -> bool {
        self.host.is_some()
    }

    /// `script_editor` without code: what the editor holds and the end of its output.
    pub fn editor_json(&self) -> Value {
        let kind = |k: &Out| format!("{k:?}").to_lowercase();
        let from = self.out.len().saturating_sub(EDITOR_OUTPUT_LINES);
        let output: Vec<Value> = self.out[from..].iter().map(|(k, text)| json!({"kind": kind(k), "text": text.trim_end_matches('\n')})).collect();
        json!({
            "code": self.code,
            "file": self.path,
            "lines": self.code.lines().count(),
            "error_line": self.error_line,
            "running": self.busy(),
            "output": output,
            "history": self.history.runs.iter().rev().take(EDITOR_HISTORY).map(|r| {
                // a long script: its beginning only
                let cut = r.code.char_indices().nth(EDITOR_HISTORY_CHARS).map(|(i, _)| i);
                json!({"code": &r.code[..cut.unwrap_or(r.code.len())], "truncated": cut.is_some(), "file": r.path})
            }).collect::<Vec<_>>(),
        })
    }

    /// An agent's code put in the editor (`script_editor` with code), never run: replacing makes it
    /// an unsaved script (Save does not write it over the user's file) and keeps the user's code
    /// for "Restore previous code"; appending keeps the file.
    pub fn agent_write(&mut self, code: &str, append: bool) {
        if append {
            if !self.code.is_empty() && !self.code.ends_with('\n') {
                self.code.push('\n');
            }
            self.code.push_str(code);
        } else {
            let before = (std::mem::replace(&mut self.code, code.to_string()), self.path.take());
            // kept: what the user had, not an agent's earlier code they left as it was
            let untouched = self.prev_code.is_some() && self.agent_code.as_deref() == Some(before.0.as_str());
            if !untouched && !before.0.trim().is_empty() {
                self.prev_code = Some(before);
            }
            self.agent_code = Some(code.to_string());
        }
        self.error_line = None;
        self.history.stop_browsing();
        let first = code.lines().find(|l| !l.trim().is_empty()).unwrap_or_default().trim().to_string();
        self.say(Out::Info, fill(t("An agent put code in the editor (not run): {}"), &[&first]));
        self.save_state(true);
    }

    /// Back to the code the editor had before an agent replaced it.
    pub fn restore_previous(&mut self) {
        if let Some((code, path)) = self.prev_code.take() {
            self.code = code;
            self.path = path;
            self.error_line = None;
            self.history.stop_browsing();
            self.save_state(true);
        }
    }

    /// Something is running in the host.
    pub fn busy(&self) -> bool {
        !self.jobs.is_empty()
    }

    pub fn has_calls(&self) -> bool {
        !self.calls.is_empty()
    }

    /// The host, started if needed, with a private bridge of its own its scripts call the tools
    /// through (new at every start: an earlier host's processes have no access any more).
    fn ensure_host(&mut self) -> Result<(), String> {
        if self.host.as_ref().is_some_and(|h| h.alive()) {
            return Ok(());
        }
        // a host that ended before its end was read: what waited for it fails first
        if self.host.is_some() {
            self.stop(t("the script host ended"));
        }
        let py = sh::python()?;
        let pkg = sh::package_dir().ok_or(sh::PACKAGE_NOT_FOUND)?;
        // the previous bridge closed first (its calls still queued are served below)
        if let Some(old) = self.bridge.take() {
            self.calls.extend(old.calls.try_iter());
        }
        let b = Bridge::start().map_err(|e| format!("script host bridge: {e}"))?;
        let host = Host::start(&py, &pkg, b.port, &b.token)?;
        self.bridge = Some(b);
        self.host = Some(host);
        self.agent_ran = false;
        self.say(Out::Info, fill(t("Script host started ({})"), &[&py.display()]));
        if std::mem::take(&mut self.rerun_startup) {
            self.run_startup();
        }
        Ok(())
    }

    /// The Assistant menu's box "Let agents run Python scripts" this frame: unticked after an agent ran code
    /// in the host, the host is stopped (that code may have registered handlers, menus or
    /// threads that would keep running). Returns whether it stopped it.
    pub fn python_box(&mut self, ticked: bool) -> bool {
        let was = self.python_was.replace(ticked);
        if was != Some(true) || ticked || !self.agent_ran {
            return false;
        }
        self.stop(t("agents may no longer run Python (Assistant > Let agents run Python scripts unticked)"));
        self.rerun_startup = true;
        self.say(
            Out::Info,
            t("Script host stopped: agents may no longer run Python, and what their code set up in it is gone. It starts again, with the startup scripts, at the next script run (or Scripts > Reload scripts)."),
        );
        true
    }

    /// Sends a message to the host (started if needed); its answer goes to `job`.
    fn send(&mut self, kind: &str, fields: Value, job: Job) -> Result<u64, String> {
        self.ensure_host()?;
        let id = self.host.as_mut().unwrap().send(kind, fields);
        self.jobs.insert(id, job);
        Ok(id)
    }

    /// Runs the editor's code (or a part of it starting at `first_line`).
    pub fn run_editor(&mut self, code: &str, first_line: usize) {
        let first = code.lines().map(str::trim_end).find(|l| !l.trim().is_empty()).unwrap_or_default().to_string();
        let n = code.lines().filter(|l| !l.trim().is_empty()).count();
        self.say(Out::Code, if n > 1 { format!(">>> {first}  … (+{})", n - 1) } else { format!(">>> {first}") });
        if let Err(e) = self.send("run", json!({"code": code, "first_line": first_line.max(1)}), Job::Editor) {
            self.say(Out::Error, crate::i18n::t_dyn(&e));
        }
    }

    /// Runs a script file in its own namespace.
    pub fn run_file(&mut self, file: &std::path::Path, label: &str) {
        if let Err(e) = self.send("run", json!({"file": file}), Job::File(label.to_string())) {
            self.say(Out::Error, format!("{label}: {}", crate::i18n::t_dyn(&e)));
        }
    }

    /// An agent's run_python: answered on `reply` when the script ends (or at its time limit).
    pub fn run_agent(&mut self, args: Value, reply: mpsc::Sender<Result<Value, String>>, mark: &'static str) {
        let Some(code) = args.get("code").and_then(Value::as_str).map(str::to_string) else {
            let _ = reply.send(Err("missing argument “code” (the Python code to run)".into()));
            return;
        };
        let timeout = args.get("timeout_s").and_then(Value::as_f64).filter(|v| *v > 0.0).unwrap_or(AGENT_TIMEOUT).min(AGENT_TIMEOUT_MAX);
        let first = code.lines().find(|l| !l.trim().is_empty()).unwrap_or_default().trim().to_string();
        self.say(Out::Info, fill(t("An agent runs Python: {}"), &[&first]));
        let job = Job::Agent { reply: reply.clone(), deadline: Instant::now() + Duration::from_secs_f64(timeout), timeout, mark, args };
        match self.send("run", json!({"code": code, "first_line": 1}), job) {
            Ok(_) => self.agent_ran = true,
            Err(e) => {
                self.say(Out::Error, crate::i18n::t_dyn(&e));
                let _ = reply.send(Err(e));
            }
        }
    }

    /// Sends event `name` to the host if a script subscribed to it (never starts the host).
    pub fn emit(&mut self, name: &str, data: Value) {
        if name == "scene_opened" {
            self.scene_replaced();
        }
        if !self.events.contains(name) || self.host.is_none() {
            return;
        }
        // frequent events: one in flight at a time, the latest kept for when it is done
        if matches!(name, "frame_changed" | "node_changed") && self.in_flight.contains_key(name) {
            self.queued.insert(name.to_string(), data);
            return;
        }
        if let Ok(id) = self.send("event", json!({"name": name, "data": data}), Job::Event(name.to_string())) {
            self.in_flight.insert(name.to_string(), id);
        }
    }

    /// The whole graph was replaced (scene opened, new scene): the node events start again from it.
    pub fn scene_replaced(&mut self) {
        self.sig = None;
        self.changed.clear();
        self.changed_at = None;
        self.last_sel = None;
    }

    /// Stops the host at once; what was waiting for it fails.
    pub fn stop(&mut self, why: &str) {
        if let Some(mut h) = self.host.take() {
            h.kill();
        }
        self.agent_ran = false;
        self.fail_jobs(why);
        self.menus.clear();
        self.events.clear();
        self.keys.retain(|(_, e)| matches!(e, Entry::File(_)));
        for p in &mut self.panels {
            p.live = false;
        }
    }

    fn fail_jobs(&mut self, why: &str) {
        for (id, job) in std::mem::take(&mut self.jobs) {
            if let Job::Agent { reply, .. } = job {
                let _ = reply.send(Ok(RunResult::failed(id, why).to_tool_value()));
            }
        }
        self.in_flight.clear();
        self.queued.clear();
    }

    /// Scripts > Reload scripts: a fresh host, the menu files read again, the startup scripts run.
    pub fn reload(&mut self) {
        if self.host.is_some() {
            self.stop(t("the script host was restarted (Reload scripts)"));
        }
        self.rerun_startup = false;
        self.panels.clear();
        self.say(Out::Info, t("Reloading scripts…"));
        self.scan_files();
        self.run_startup();
    }

    fn run_startup(&mut self) {
        for f in sh::startup_scripts() {
            let label = f.display().to_string();
            self.say(Out::Info, fill(t("Startup script: {}"), &[&label]));
            self.run_file(&f, &label);
        }
    }

    fn scan_files(&mut self) {
        self.files = sh::menu_files();
        self.update_keys();
    }

    /// Shortcuts of the Scripts menu: parsed, refused (and said) when Gear Comp uses them or another
    /// entry already has them.
    fn update_keys(&mut self) {
        let mut keys: Vec<(Combo, Entry)> = Vec::new();
        let mut errors = Vec::new();
        let list: Vec<(String, Option<String>, Entry)> = self
            .menus
            .iter()
            .map(|m| (m.path.clone(), m.shortcut.clone(), Entry::Script(m.id.clone())))
            .chain(self.files.iter().map(|f| (f.path.clone(), f.shortcut.clone(), Entry::File(f.file.clone()))))
            .collect();
        for (path, sc, entry) in list {
            let Some(sc) = sc else { continue };
            match shortcut_for(&sc, &keys) {
                Ok(c) => keys.push((c, entry)),
                Err(e) => errors.push(format!("Scripts > {}: {e}", path.replace('/', " > "))),
            }
        }
        self.keys = keys;
        for e in errors {
            self.say(Out::Warn, e);
        }
    }

    /// What the host said since the last frame.
    fn poll(&mut self, a: &mut Assistant) {
        let msgs = self.host.as_ref().map(|h| h.poll()).unwrap_or_default();
        for m in msgs {
            match m {
                FromHost::Result(r) => self.finished(r, a),
                FromHost::Output { id, stream, text } => {
                    let kind = if stream == "stderr" { Out::Stderr } else { Out::Stdout };
                    let _ = id;
                    self.say(kind, text);
                }
                FromHost::Register(reg) => self.registered(reg),
                FromHost::PanelUpdate { panel, values } => match self.panels.iter_mut().find(|p| p.id == panel) {
                    Some(p) => p.values.extend(values),
                    None => self.say(Out::Warn, fill(t("panel_update: no panel “{}”"), &[&panel])),
                },
                FromHost::Log { level, text } => {
                    let kind = match level.as_str() {
                        "error" => Out::Error,
                        "warning" | "warn" => Out::Warn,
                        _ => Out::Info,
                    };
                    self.say(kind, text);
                }
                FromHost::Pong => {}
                FromHost::Stderr(l) => self.say(Out::Stderr, l + "\n"),
                FromHost::Exited(how) => {
                    self.say(Out::Error, fill(t("The script host {}: its variables, menus and panels are gone until it starts again (Scripts > Reload scripts)."), &[&how]));
                    self.host = None;
                    let why = format!("the script host {how}");
                    self.stop(&why);
                }
                FromHost::Invalid(l) => self.say(Out::Warn, fill(t("Unreadable line from the script host: {}"), &[&l])),
            }
        }
        // agents' time limits
        let now = Instant::now();
        let late: Vec<(u64, f64)> = self.jobs.iter().filter_map(|(id, j)| if let Job::Agent { deadline, timeout, .. } = j { (*deadline <= now).then_some((*id, *timeout)) } else { None }).collect();
        if let Some(&(id, timeout)) = late.first() {
            let why = format!("timed out after {timeout:.0} s: the script host was stopped (its variables are lost)");
            if let Some(Job::Agent { reply, mark, args, .. }) = self.jobs.remove(&id) {
                let r = Ok(RunResult::failed(id, &why).to_tool_value());
                a.lines.push(assistant::python_line(mark, &args, &r));
                let _ = reply.send(r);
            }
            self.say(Out::Error, crate::i18n::t_dyn(&why));
            self.stop(&why);
        }
    }

    /// A message's answer.
    fn finished(&mut self, r: RunResult, a: &mut Assistant) {
        let Some(job) = self.jobs.remove(&r.id) else { return };
        let failure = |s: &mut Self, prefix: &str, r: &RunResult| {
            let err = r.error.clone().unwrap_or_else(|| "error".into());
            s.say(Out::Error, if prefix.is_empty() { err } else { format!("{prefix}: {err}") });
            if let Some(tb) = &r.traceback {
                s.say(Out::Error, tb.clone());
            }
        };
        match job {
            Job::Editor => {
                self.error_line = if r.ok { None } else { r.line.map(|l| l as usize) };
                if r.ok {
                    if let Some(v) = r.repr.clone() {
                        self.say(Out::Value, v);
                    }
                } else {
                    failure(self, "", &r);
                }
            }
            Job::Agent { reply, mark, args, .. } => {
                let v = Ok(r.to_tool_value());
                a.lines.push(assistant::python_line(mark, &args, &v));
                if !r.ok {
                    failure(self, t("agent's script"), &r);
                }
                let _ = reply.send(v);
            }
            Job::File(label) | Job::Menu(label) => {
                if !r.ok {
                    failure(self, &label, &r);
                }
            }
            Job::Panel(panel) => {
                if !r.ok {
                    failure(self, &fill(t("panel “{}”"), &[&panel]), &r);
                }
            }
            Job::Event(name) => {
                if self.in_flight.get(&name) == Some(&r.id) {
                    self.in_flight.remove(&name);
                }
                if !r.ok {
                    failure(self, &fill(t("event {}"), &[&name]), &r);
                }
                if let Some(data) = self.queued.remove(&name) {
                    self.emit(&name, data);
                }
            }
        }
    }

    /// The host's registrations replace the previous ones.
    fn registered(&mut self, reg: sh::Registry) {
        for e in &reg.errors {
            self.say(Out::Warn, e.clone());
        }
        self.menus = reg.menus;
        self.events = reg.events.into_iter().collect();
        let old = std::mem::take(&mut self.panels);
        let mut panels: Vec<Panel> = reg
            .panels
            .into_iter()
            .map(|p| {
                // values kept for widgets that are still there
                let mut values = sh::initial_values(&p.widgets);
                if let Some(o) = old.iter().find(|o| o.id == p.id) {
                    for (k, v) in &o.values {
                        if values.contains_key(k) {
                            values.insert(k.clone(), v.clone());
                        }
                    }
                }
                Panel { id: p.id, title: p.title, widgets: p.widgets, values, live: true }
            })
            .collect();
        // panels open as tabs but not registered again: shown as unavailable
        for o in old {
            if !panels.iter().any(|p| p.id == o.id) {
                panels.push(Panel { live: false, ..o });
            }
        }
        note_titles(&panels);
        self.panels = panels;
        self.update_keys();
    }

    /// A Scripts menu entry chosen (click or shortcut).
    fn choose(&mut self, e: &Entry) {
        match e {
            Entry::Script(id) => {
                if let Err(err) = self.send("menu", json!({"menu": id}), Job::Menu(format!("Scripts > {}", id.replace('/', " > ")))) {
                    self.say(Out::Error, crate::i18n::t_dyn(&err));
                }
            }
            Entry::File(f) => {
                let label = format!("Scripts > {}", f.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default());
                self.run_file(f, &label);
            }
        }
    }

    /// A user action on a script panel: Gear Comp's value updated, the host told.
    fn panel_action(&mut self, panel: &str, widget: &str, value: Value) {
        let Some(p) = self.panels.iter_mut().find(|p| p.id == panel) else { return };
        if !value.is_null() {
            p.values.insert(widget.to_string(), value.clone());
        }
        let values = Value::Object(p.values.clone());
        if let Err(e) = self.send("panel_action", json!({"panel": panel, "widget": widget, "value": value, "values": values}), Job::Panel(panel.to_string())) {
            self.say(Out::Error, crate::i18n::t_dyn(&e));
        }
    }

    /// Scripts' tool calls, run on the scene with `run` (the assistant's, window tools
    /// included); "py" lines in the Assistant panel. The only place a call gets
    /// `Call::script` (the user's own: no render check, no copy before changes).
    pub(crate) fn serve_calls<H>(host: &mut H, panels: fn(&mut H) -> (&mut Self, &mut Assistant), mut run: impl FnMut(&mut H, &Call) -> Result<Value, String>) {
        for c in std::mem::take(&mut panels(host).0.calls) {
            if c.name == "addon_command" {
                panels(host).1.defer(&c.name, c.args, c.reply, "py ");
                continue;
            }
            let call = Call { id: "py".into(), name: c.name, args: c.args, script: true };
            let r = if call.name == "run_python" { Err(sh::NESTED_RUN.to_string()) } else { run(host, &call) };
            let (scripts, a) = panels(host);
            if r.is_ok() && assistant::changes_scene(&call.name) {
                scripts.changed_scene = true;
            }
            a.script_call_line(&call.name, &call.args, &r);
            let _ = c.reply.send(r);
        }
    }
}

/// A shortcut text checked: a key Gear Comp knows, not one of Gear Comp's own, not taken by another entry.
fn shortcut_for(text: &str, taken: &[(Combo, Entry)]) -> Result<Combo, String> {
    let c = Combo::parse(text).ok_or_else(|| format!("shortcut “{text}” not understood (e.g. Ctrl+Alt+P, Shift+F5)"))?;
    if let Some(crate::shortcuts::Holder::Act(a)) = crate::shortcuts::keymap().clash(&Default::default(), crate::shortcuts::Who::Anywhere, c) {
        return Err(format!("shortcut {} refused: Gear Comp uses it ({})", c.text(), a.def().label));
    }
    if taken.iter().any(|(k, _)| *k == c) {
        return Err(format!("shortcut {} refused: another Scripts entry has it", c.text()));
    }
    // a plain letter or digit would fire while typing a name in the graph: a modifier or a F key
    if !c.ctrl && !c.alt && !matches!(c.key.name().as_bytes(), [b'F', _, ..]) {
        return Err(format!("shortcut {} refused: give it Ctrl or Alt (or use a F key)", c.text()));
    }
    Ok(c)
}

/// The Scripts menu as a tree: (part, children, entry), in the order given.
#[derive(Default)]
struct MenuTree(Vec<(String, MenuTree, Option<(Entry, Option<String>)>)>);

impl MenuTree {
    fn add(&mut self, path: &str, entry: Entry, shortcut: Option<String>) {
        let parts: Vec<&str> = path.split('/').map(str::trim).filter(|s| !s.is_empty()).collect();
        let mut node = self;
        for (k, part) in parts.iter().enumerate() {
            let last = k + 1 == parts.len();
            let i = match node.0.iter().position(|(p, sub, e)| p == part && (last == e.is_some() || (!last && !sub.0.is_empty()))) {
                Some(i) if !last => i,
                _ => {
                    node.0.push((part.to_string(), MenuTree::default(), None));
                    node.0.len() - 1
                }
            };
            if last {
                node.0[i].2 = Some((entry.clone(), shortcut.clone()));
                return;
            }
            node = &mut node.0[i].1;
        }
    }

    fn show(&self, ui: &mut egui::Ui, chosen: &mut Option<Entry>) {
        for (part, sub, entry) in &self.0 {
            match entry {
                Some((e, sc)) => {
                    let r = ui.add(egui::Button::new(part.as_str()).shortcut_text(sc.clone().unwrap_or_default()));
                    guide_ui::mark_response(ui, part, &r);
                    if r.clicked() {
                        *chosen = Some(e.clone());
                        ui.close();
                    }
                }
                None => {
                    guide_ui::menu_button_text(ui, part, |ui| sub.show(ui, chosen));
                }
            }
        }
    }
}

impl App {
    /// Each frame: the host's answers, agents' run_python, events, the Scripts shortcuts.
    pub fn scripts_frame(&mut self, ctx: &egui::Context) {
        let s = &mut self.scripts;
        if !s.loaded {
            s.loaded = true;
            s.load_state();
            s.scan_files();
            // startup scripts: the host starts only when there is one
            s.run_startup();
        }
        if let Some(b) = &s.bridge {
            s.calls.extend(b.calls.try_iter());
        }
        // the box unticked after an agent's code ran: that code goes
        s.python_box(self.assistant.prefs.python);
        // agents' run_python (gated by the Assistant menu's box)
        for d in std::mem::take(&mut self.assistant.deferred) {
            if !self.assistant.prefs.python {
                let r = Err(assistant::PYTHON_OFF.to_string());
                self.assistant.lines.push(assistant::python_line(d.mark, &d.args, &r));
                let _ = d.reply.send(r);
                continue;
            }
            // the assistant's first change of a conversation: a copy of the scene before it
            if d.mark.is_empty() && !self.assistant.saved {
                self.assistant.saved = true;
                if let Some(p) = &self.graph_path {
                    match adam_engine::agent::save_agent_copy(&self.engine.graph, p, "before_agent") {
                        Ok(f) => self.assistant.lines.push(assistant::Line::Info(fill(t("Scene saved before the assistant's changes: {}"), &[&f.display()]))),
                        Err(e) => self.assistant.lines.push(assistant::Line::Info(fill(t("Copy before changes impossible: {}"), &[&e]))),
                    }
                }
            }
            self.scripts.run_agent(d.args, d.reply, d.mark);
        }
        self.scripts.poll(&mut self.assistant);
        self.script_events();
        // the Scripts menu's shortcuts
        if !crate::graph_ui::text_field_focused(ctx) && !self.scripts.keys.is_empty() {
            let hit = ctx.input(|i| self.scripts.keys.iter().find(|(c, _)| c.pressed(i)).map(|(_, e)| e.clone()));
            if let Some(e) = hit {
                self.scripts.choose(&e);
            }
        }
        self.handle_script_keys(ctx);
        // a script run (or handler) that changed the scene: one undo step once the host is idle
        if self.scripts.changed_scene && !self.scripts.busy() {
            self.scripts.changed_scene = false;
            self.graph_ui.acted = true;
        }
        if self.scripts.busy() || self.scripts.running() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        self.scripts.save_state(false);
    }

    /// Run a script file (Alt+Shift+X by default: Alt+X alone clears the in / out points).
    fn handle_script_keys(&mut self, ctx: &egui::Context) {
        let run = !crate::graph_ui::text_field_focused(ctx) && ctx.input(|i| crate::shortcuts::pressed(i, crate::shortcuts::Act::RunScriptFile));
        if run {
            self.run_script_file();
        }
    }

    /// Run script file: a Python file chosen on disk, run in the script host in a namespace of its
    /// own, as a Scripts menu entry is; its output goes to the Script Editor's output.
    pub fn run_script_file(&mut self) {
        let mut dialog = rfd::FileDialog::new().set_title(t("Run a script file")).add_filter(t("Python scripts"), &["py"]);
        if let Some(dir) = self.scripts.path.as_ref().and_then(|p| p.parent()) {
            dialog = dialog.set_directory(dir);
        }
        let Some(file) = dialog.pick_file() else { return };
        let label = file.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        self.scripts.say(Out::Info, fill(t("Running {}"), &[&file.display()]));
        self.scripts.run_file(&file, &label);
    }

    /// Events computed from the window's state: selection, frame, nodes (a graph diff).
    fn script_events(&mut self) {
        let s = &mut self.scripts;
        if s.events.is_empty() || s.host.is_none() {
            return;
        }
        if s.events.contains("selection_changed") {
            let mut sel: Vec<usize> = self.graph_ui.selection.iter().copied().collect();
            sel.extend(self.graph_ui.selected.filter(|i| !self.graph_ui.selection.contains(i)));
            sel.sort_unstable();
            if s.last_sel.as_ref() != Some(&sel) {
                if s.last_sel.is_some() {
                    s.emit("selection_changed", json!({"ids": sel}));
                }
                s.last_sel = Some(sel);
            }
        }
        let f = self.engine.graph.frame;
        if s.last_frame != Some(f) {
            if s.last_frame.is_some() && s.events.contains("frame_changed") {
                s.emit("frame_changed", json!({"frame": f}));
            }
            s.last_frame = Some(f);
        }
        let nodes = ["node_created", "node_deleted", "node_changed"].iter().any(|e| s.events.contains(*e));
        if !nodes || s.diff_at.is_some_and(|t| t.elapsed() < DIFF_EVERY) {
            return;
        }
        s.diff_at = Some(Instant::now());
        let g = &self.engine.graph;
        let now: HashMap<usize, u64> = g.ids().filter_map(|i| g.get(i).map(|n| (i, node_sig(n)))).collect();
        if let Some(before) = s.sig.take() {
            let mut created: Vec<usize> = now.keys().filter(|i| !before.contains_key(i)).copied().collect();
            let mut deleted: Vec<usize> = before.keys().filter(|i| !now.contains_key(i)).copied().collect();
            created.sort_unstable();
            deleted.sort_unstable();
            let changed: Vec<usize> = now.iter().filter(|(i, h)| before.get(i).is_some_and(|b| b != *h)).map(|(i, _)| *i).collect();
            if !created.is_empty() {
                s.emit("node_created", json!({"ids": created}));
            }
            if !deleted.is_empty() {
                s.emit("node_deleted", json!({"ids": deleted}));
                for d in &deleted {
                    s.changed.remove(d);
                }
            }
            if !changed.is_empty() {
                s.changed.extend(changed);
                s.changed_at = Some(Instant::now());
            }
        }
        s.sig = Some(now);
        // node_changed: grouped, once the changes pause
        if !s.changed.is_empty() && s.changed_at.is_some_and(|t| t.elapsed() >= CHANGED_PAUSE) {
            let ids: Vec<usize> = std::mem::take(&mut s.changed).into_iter().collect();
            s.changed_at = None;
            s.emit("node_changed", json!({"ids": ids}));
        }
    }

    /// The Scripts menu (after Assistant): the scripts' entries, panels, the editor, reload, folder.
    pub fn scripts_menu(&mut self, ui: &mut egui::Ui) {
        let mut chosen: Option<Entry> = None;
        let mut open_panel: Option<u64> = None;
        guide_ui::bar_menu(ui, "Scripts", |ui| {
            let mut tree = MenuTree::default();
            for m in &self.scripts.menus {
                tree.add(&m.path, Entry::Script(m.id.clone()), m.shortcut.clone().filter(|_| self.scripts.keys.iter().any(|(_, e)| *e == Entry::Script(m.id.clone()))));
            }
            for f in &self.scripts.files {
                tree.add(&f.path, Entry::File(f.file.clone()), f.shortcut.clone().filter(|_| self.scripts.keys.iter().any(|(_, e)| *e == Entry::File(f.file.clone()))));
            }
            if tree.0.is_empty() {
                ui.weak(t("(no script entries yet)"));
            }
            {
                let _py = guide_ui::RunsPython::scope();
                tree.show(ui, &mut chosen);
            }
            ui.separator();
            if !self.scripts.panels.is_empty() {
                guide_ui::menu_button(ui, "Panels", |ui| {
                    for p in &self.scripts.panels {
                        let text = if p.live { p.title.clone() } else { fill(t("{} (not available)"), &[&p.title]) };
                        let r = ui.button(&text);
                        guide_ui::mark_response(ui, &p.title, &r);
                        if r.clicked() {
                            open_panel = Some(panel_key(&p.id));
                            ui.close();
                        }
                    }
                });
            }
            let run = {
                let _py = guide_ui::RunsPython::scope();
                let r = ui.add(egui::Button::new(t("Run script file…")).shortcut_text(crate::shortcuts::menu_label(crate::shortcuts::Act::RunScriptFile)));
                guide_ui::mark_response(ui, t("Run script file…"), &r);
                r
            };
            if run.clicked() {
                ui.close();
                self.run_script_file();
            }
            if guide_ui::button(ui, "Script Editor").clicked() {
                self.show_tab(Tab::ScriptEditor);
                ui.close();
            }
            let reload = {
                let _py = guide_ui::RunsPython::scope();
                guide_ui::button(ui, "Reload scripts").on_hover_text(t("Starts the script host again and runs the startup scripts (startup.py of your scripts folder and of the GEAR_COMP_SCRIPTS folders)."))
            };
            if reload.clicked() {
                self.scripts.reload();
                ui.close();
            }
            if guide_ui::button(ui, "Open scripts folder").clicked() {
                let dir = sh::user_scripts_dir();
                let _ = std::fs::create_dir_all(dir.join("menu"));
                if !adam_core::platform::open_path(&dir) {
                    self.message = fill(t("Cannot open {}"), &[&dir.display()]);
                }
                ui.close();
            }
            if self.scripts.running() && guide_ui::button(ui, "Stop the script host").clicked() {
                self.scripts.stop(t("stopped by the user"));
                self.scripts.say(Out::Info, t("Script host stopped."));
                ui.close();
            }
        });
        if let Some(e) = chosen {
            self.scripts.choose(&e);
        }
        if let Some(k) = open_panel {
            self.show_tab(Tab::Script(k));
        }
    }

    /// The Script Editor tab.
    pub fn script_editor_tab(&mut self, ui: &mut egui::Ui) {
        let code_id = egui::Id::new("adam_script_editor_code");
        let (mut run, browse) = handle_script_editor_keys(ui, code_id);
        if let Some(back) = browse {
            self.scripts.browse_history(back);
        }
        let mut stop = false;
        ui.horizontal_wrapped(|ui| {
            run |= {
                let _py = guide_ui::RunsPython::scope();
                guide_ui::button(ui, "▶ Run").on_hover_text(t("Runs the code (Ctrl+Enter); with a selection, only the selected lines.")).clicked()
            };
            if guide_ui::button_enabled(ui, self.scripts.running(), "Stop").on_hover_text(t("Stops the script host at once: a running script ends, its variables are lost.")).clicked() {
                stop = true;
            }
            if guide_ui::button(ui, "Clear").on_hover_text(t("Clears the output")).clicked() {
                self.scripts.out.clear();
            }
            if self.scripts.prev_code.is_some()
                && guide_ui::button(ui, "Restore previous code").on_hover_text(t("Puts back the code (and its file) the editor had before an agent replaced it.")).clicked()
            {
                self.scripts.restore_previous();
            }
            ui.separator();
            if guide_ui::button(ui, "Open…").clicked() {
                if let Some(p) = rfd::FileDialog::new().set_title(t("Open a Python script")).add_filter("Python", &crate::any_case(&["py"])).pick_file() {
                    self.script_open(&p);
                }
            }
            // saving writes Python that will run (the editor's file can be startup.py or a menu
            // entry, and an agent can put code in the editor without the box): as Run for an
            // agent's click
            let (save, save_as) = {
                let _py = guide_ui::RunsPython::scope();
                (guide_ui::button(ui, "Save"), guide_ui::button(ui, "Save as…"))
            };
            if save.clicked() {
                self.script_save(false);
            }
            if save_as.clicked() {
                self.script_save(true);
            }
            guide_ui::menu_button(ui, "Edit", |ui| self.script_edit_menu(ui, code_id));
            guide_ui::menu_button(ui, "Recent scripts", |ui| {
                if self.scripts.recent.is_empty() {
                    ui.weak(t("(none)"));
                }
                for r in self.scripts.recent.clone() {
                    if ui.button(&r).clicked() {
                        self.script_open(std::path::Path::new(&r));
                        ui.close();
                    }
                }
            });
            // a menu entry is code that runs when chosen: as Run for an agent's click
            let entry = {
                let _py = guide_ui::RunsPython::scope();
                guide_ui::button(ui, "Save as menu entry…").on_hover_text(t("Saves the code as a Scripts menu entry (a file in your scripts folder's menu folder)."))
            };
            if entry.clicked() {
                self.scripts.menu_path = Some(self.scripts.path.as_ref().and_then(|p| p.file_stem()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default());
            }
        });
        if let Some(mut path) = self.scripts.menu_path.take() {
            let mut keep = true;
            ui.horizontal(|ui| {
                guide_ui::label(ui, "Menu entry:");
                let r = ui.add(egui::TextEdit::singleline(&mut path).hint_text("Pipeline/Publish shot").desired_width(260.0));
                let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                let save = {
                    let _py = guide_ui::RunsPython::scope();
                    guide_ui::button(ui, "Save entry").clicked()
                };
                if save || enter {
                    keep = !self.script_save_menu(&path);
                }
                if guide_ui::button(ui, "Cancel").clicked() {
                    keep = false;
                }
            });
            if keep {
                self.scripts.menu_path = Some(path);
            }
        }
        // where it runs
        let status = match (&self.scripts.host, self.scripts.busy()) {
            (Some(_), true) => fill(t("Script host: running ({} waiting)"), &[&self.scripts.jobs.len()]),
            (Some(_), false) => t("Script host: ready").to_string(),
            (None, _) => match sh::python() {
                Ok(p) => fill(t("Script host: starts at the first run ({})"), &[&p.display()]),
                Err(e) => crate::i18n::t_dyn(&e),
            },
        };
        let file = self.scripts.path.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| t("(unsaved script)").to_string());
        ui.add(egui::Label::new(RichText::new(format!("{file} · {status}")).weak()).truncate());
        // code above, output below
        let avail = ui.available_height();
        let code_h = (avail * 0.58).max(80.0);
        let code_r = egui::ScrollArea::vertical().id_salt("script_code_scroll").max_height(code_h).auto_shrink([false, false]).show_gutter(ui, |ui| {
            let errors: Vec<usize> = self.scripts.error_line.into_iter().collect();
            let rows = ((code_h / ui.text_style_height(&egui::TextStyle::Monospace)) as usize).max(4);
            let r = crate::code_editor::show(ui, code_id, &mut self.scripts.code, crate::code_editor::Lang::Python, &errors, None, rows);
            if r.changed() {
                self.scripts.error_line = None;
                self.scripts.history.stop_browsing();
            }
            r
        });
        code_r.inner.context_menu(|ui| self.script_edit_menu(ui, code_id));
        if run {
            let (code, first) = selection_or_all(ui.ctx(), code_id, &self.scripts.code);
            self.scripts.note_run();
            self.scripts.save_state(true);
            self.scripts.run_editor(&code, first);
        }
        if stop {
            self.scripts.stop(t("stopped by the user"));
            self.scripts.say(Out::Info, t("Script host stopped."));
        }
        ui.separator();
        egui::ScrollArea::vertical().id_salt("script_output").stick_to_bottom(true).auto_shrink([false, false]).show_gutter(ui, |ui| {
            ui.set_max_width(ui.available_width());
            if self.scripts.out.is_empty() {
                ui.weak(t("Output of the scripts: print, the value of the last line, errors with their line numbers. Scripts call Gear Comp's tools: gear_comp.tools.<tool>(…), gear_comp.Scene() (help: scripting_reference)."));
            }
            let weak = ui.visuals().weak_text_color();
            for (kind, text) in &self.scripts.out {
                let rt = RichText::new(text.trim_end_matches('\n')).monospace();
                let rt = match kind {
                    Out::Code => rt.color(weak),
                    Out::Stdout => rt,
                    Out::Stderr => rt.color(crate::theme::warn()),
                    Out::Value => rt.color(crate::theme::ok()),
                    Out::Error => rt.color(crate::theme::error()),
                    Out::Info => rt.italics().color(weak),
                    Out::Warn => rt.color(crate::theme::warn()),
                };
                ui.add(egui::Label::new(rt).wrap());
            }
        });
    }

    /// The Script Editor's Edit menu (also the code's right-click menu): the history of the
    /// scripts run, indentation and comments of the selected lines.
    fn script_edit_menu(&mut self, ui: &mut egui::Ui, code_id: egui::Id) {
        use crate::shortcuts::{menu_label, Act};
        let item = |ui: &mut egui::Ui, en: &'static str, keys: &str, enabled: bool| {
            let r = ui.add_enabled(enabled, egui::Button::new(t(en)).shortcut_text(keys));
            guide_ui::mark_response(ui, t(en), &r);
            if r.clicked() {
                ui.close();
            }
            r.clicked()
        };
        let (has_runs, browsing) = (!self.scripts.history.runs.is_empty(), self.scripts.history.position().is_some());
        if item(ui, "Previous script", &menu_label(Act::ScriptPrevious), has_runs) {
            self.scripts.browse_history(true);
        }
        if item(ui, "Next script", &menu_label(Act::ScriptNext), browsing) {
            self.scripts.browse_history(false);
        }
        ui.add_enabled_ui(has_runs, |ui| {
            guide_ui::menu_button(ui, "Script history", |ui| {
                let shown = self.scripts.history.position().map(|(k, _)| k - 1);
                let mut chosen = None;
                egui::ScrollArea::vertical().max_height(400.0).show(ui, |ui| {
                    for (k, r) in self.scripts.history.runs.iter().enumerate().rev() {
                        if ui.add(egui::Button::new(history_label(&r.code)).selected(shown == Some(k))).clicked() {
                            chosen = Some(k);
                            ui.close();
                        }
                    }
                });
                if let Some(k) = chosen {
                    self.scripts.history_at(k);
                }
            });
        });
        ui.separator();
        let mut op = None;
        if item(ui, "Indent", &menu_label(Act::IndentLines), true) {
            op = Some(crate::code_editor::Op::IndentBlock);
        }
        if item(ui, "Dedent", &menu_label(Act::DedentLines), true) {
            op = Some(crate::code_editor::Op::DedentBlock);
        }
        if item(ui, "Comment / uncomment", &menu_label(Act::CommentLines), true) {
            op = Some(crate::code_editor::Op::Comment);
        }
        if let Some(op) = op {
            crate::code_editor::edit(ui.ctx(), code_id, &mut self.scripts.code, op, crate::code_editor::Lang::Python);
            self.scripts.error_line = None;
            self.scripts.history.stop_browsing();
            ui.memory_mut(|m| m.request_focus(code_id));
        }
    }

    fn script_open(&mut self, p: &std::path::Path) {
        match std::fs::read_to_string(p) {
            Ok(text) => {
                self.scripts.code = text;
                self.scripts.path = Some(p.to_path_buf());
                self.scripts.history.stop_browsing();
                self.scripts.push_recent(p);
                self.scripts.save_state(true);
            }
            Err(e) => self.scripts.say(Out::Error, fill(t("Cannot open {}: {}"), &[&p.display(), &e])),
        }
    }

    /// Saves the editor's code (to its file, or a new one); false if cancelled or failed.
    fn script_save(&mut self, as_new: bool) -> bool {
        let path = match (&self.scripts.path, as_new) {
            (Some(p), false) => p.clone(),
            _ => {
                let mut d = rfd::FileDialog::new().set_title(t("Save the Python script")).add_filter("Python", &["py"]).set_file_name("script.py");
                if let Some(dir) = self.scripts.path.as_ref().and_then(|p| p.parent()) {
                    d = d.set_directory(dir);
                }
                match d.save_file() {
                    Some(p) => p,
                    None => return false,
                }
            }
        };
        match std::fs::write(&path, &self.scripts.code) {
            Ok(()) => {
                self.scripts.say(Out::Info, fill(t("Saved: {}"), &[&path.display()]));
                self.scripts.push_recent(&path);
                self.scripts.path = Some(path);
                self.scripts.save_state(true);
                true
            }
            Err(e) => {
                self.scripts.say(Out::Error, fill(t("Cannot save {}: {}"), &[&path.display(), &e]));
                false
            }
        }
    }

    /// "Save as menu entry": the code as <scripts>/menu/<path>.py, in the Scripts menu at once.
    fn script_save_menu(&mut self, path: &str) -> bool {
        let Some(file) = sh::menu_file_for(path) else {
            self.scripts.say(Out::Error, t("Give the entry a name, with “/” for submenus (Pipeline/Publish shot)."));
            return false;
        };
        let written = file.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|_| std::fs::write(&file, &self.scripts.code));
        match written {
            Ok(()) => {
                self.scripts.scan_files();
                let entry = path.split('/').map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" > ");
                self.scripts.say(Out::Info, fill(t("Saved as the menu entry Scripts > {} ({})"), &[&entry, &file.display()]));
                true
            }
            Err(e) => {
                self.scripts.say(Out::Error, fill(t("Cannot save {}: {}"), &[&file.display(), &e]));
                false
            }
        }
    }

    /// A script panel's tab: its widgets drawn from their specs, values kept by Gear Comp.
    pub fn script_panel_tab(&mut self, ui: &mut egui::Ui, key: u64) {
        // every widget of a script panel tells its script (Python runs)
        let _py = guide_ui::RunsPython::scope();
        let Some(k) = self.scripts.panels.iter().position(|p| panel_key(&p.id) == key) else {
            ui.add_space(8.0);
            ui.label(RichText::new(t("Panel not available")).strong());
            ui.weak(t("The script that makes this panel has not registered it in this session: run it, or Scripts > Reload scripts if it is a startup script."));
            return;
        };
        if !self.scripts.panels[k].live {
            ui.colored_label(crate::theme::warn(), t("Panel not available: the script host stopped. Scripts > Reload scripts (or run its script again) brings it back."));
        }
        let live = self.scripts.panels[k].live;
        let mut actions: Vec<(String, Value)> = Vec::new();
        let p = &mut self.scripts.panels[k];
        guide_ui::mark(ui.ctx(), ui.layer_id(), &p.title, ui.max_rect());
        egui::ScrollArea::vertical().auto_shrink([false, false]).show_gutter(ui, |ui| {
            ui.add_enabled_ui(live, |ui| {
                draw_widgets(ui, &p.id, &p.widgets, &mut p.values, &mut actions);
            });
        });
        let id = p.id.clone();
        for (w, v) in actions {
            self.scripts.panel_action(&id, &w, v);
        }
    }
}

/// The Script Editor's own keys while its code has the focus (Keyboard shortcuts, Script editor),
/// taken out of the input before the text field sees them: Run the script (the first value),
/// Previous script of the history (`Some(true)`), Next script of the history (`Some(false)`).
fn handle_script_editor_keys(ui: &egui::Ui, id: egui::Id) -> (bool, Option<bool>) {
    use crate::shortcuts::{consume, Act};
    if !ui.memory(|m| m.has_focus(id)) {
        return (false, None);
    }
    ui.input_mut(|i| {
        let run = consume(i, Act::RunScript);
        let browse = if consume(i, Act::ScriptPrevious) {
            Some(true)
        } else if consume(i, Act::ScriptNext) {
            Some(false)
        } else {
            None
        };
        (run, browse)
    })
}

/// A run of the history in the menu: its first line, and how many lines follow.
fn history_label(code: &str) -> String {
    let lines: Vec<&str> = code.lines().filter(|l| !l.trim().is_empty()).collect();
    let first: String = lines.first().map_or("", |l| l.trim()).chars().take(60).collect();
    if lines.len() > 1 {
        format!("{first}  … (+{})", lines.len() - 1)
    } else {
        first
    }
}

/// The selected lines of the code box, or all of it; and the line the part starts at.
fn selection_or_all(ctx: &egui::Context, id: egui::Id, code: &str) -> (String, usize) {
    let range = egui::TextEdit::load_state(ctx, id).and_then(|s| s.cursor.char_range());
    if let Some(r) = range {
        let (a, b) = (r.primary.index.0.min(r.secondary.index.0), r.primary.index.0.max(r.secondary.index.0));
        if a != b {
            let start = code.char_indices().nth(a).map_or(code.len(), |(i, _)| i);
            let end = code.char_indices().nth(b).map_or(code.len(), |(i, _)| i);
            // whole lines: from the start of the first one (indentation kept for the dedent)
            let line_start = code[..start].rfind('\n').map_or(0, |i| i + 1);
            let part = &code[line_start..end];
            let first = code[..line_start].matches('\n').count() + 1;
            return (dedent(part), first);
        }
    }
    (code.to_string(), 1)
}

/// The common indentation of the lines removed (a selected block inside a function runs alone).
fn dedent(s: &str) -> String {
    let indent = s.lines().filter(|l| !l.trim().is_empty()).map(|l| l.len() - l.trim_start().len()).min().unwrap_or(0);
    s.lines().map(|l| if l.len() >= indent { &l[indent..] } else { l.trim_start() }).collect::<Vec<_>>().join("\n")
}

fn label_of(label: &str, id: &str) -> String {
    if label.is_empty() {
        id.to_string()
    } else {
        label.to_string()
    }
}

/// Draws widgets; user changes go to `actions` (widget id, value; null for a button).
fn draw_widgets(ui: &mut egui::Ui, panel: &str, widgets: &[Widget], values: &mut Map<String, Value>, actions: &mut Vec<(String, Value)>) {
    for w in widgets {
        match w {
            Widget::Label { id, text } => {
                let shown = id.as_ref().and_then(|i| values.get(i)).and_then(Value::as_str).unwrap_or(text).to_string();
                let r = ui.label(&shown);
                guide_ui::mark_response(ui, &shown, &r);
            }
            Widget::Button { id, label } => {
                let r = ui.button(label);
                guide_ui::mark_response(ui, label, &r);
                if r.clicked() {
                    actions.push((id.clone(), Value::Null));
                }
            }
            Widget::Text { id, label, multiline, .. } => {
                let mut s = values.get(id).and_then(Value::as_str).unwrap_or_default().to_string();
                let lab = label_of(label, id);
                ui.horizontal(|ui| {
                    let l = ui.label(&lab);
                    guide_ui::mark_response(ui, &lab, &l);
                    let edit = if *multiline { egui::TextEdit::multiline(&mut s) } else { egui::TextEdit::singleline(&mut s) };
                    let r = ui.add(edit.id(egui::Id::new(("script_panel", panel, id.as_str()))).desired_width(f32::INFINITY));
                    if r.changed() {
                        values.insert(id.clone(), json!(s));
                    }
                    if r.lost_focus() {
                        actions.push((id.clone(), json!(s)));
                    }
                });
            }
            Widget::Number { id, label, min, max, step, .. } => {
                let mut v = values.get(id).and_then(Value::as_f64).unwrap_or(0.0);
                let lab = label_of(label, id);
                ui.horizontal(|ui| {
                    let l = ui.label(&lab);
                    guide_ui::mark_response(ui, &lab, &l);
                    let mut d = egui::DragValue::new(&mut v).speed(if *step > 0.0 { *step } else { 0.01 });
                    if let (Some(a), Some(b)) = (min, max) {
                        d = d.range(*a..=*b);
                    } else if let Some(a) = min {
                        d = d.range(*a..=f64::INFINITY);
                    } else if let Some(b) = max {
                        d = d.range(f64::NEG_INFINITY..=*b);
                    }
                    if *step > 0.0 {
                        d = d.fixed_decimals(decimals(*step));
                    }
                    let r = crate::numfield::add(ui, d);
                    if r.changed() {
                        if *step > 0.0 {
                            v = (v / step).round() * step;
                        }
                        values.insert(id.clone(), json!(v));
                    }
                    // sent when the drag or the typing ends, not at every pixel of a drag
                    if (r.drag_stopped() || r.lost_focus() || (r.changed() && !r.dragged() && !r.has_focus())) && values.get(id).is_some() {
                        actions.push((id.clone(), json!(v)));
                    }
                });
            }
            Widget::Checkbox { id, label, .. } => {
                let mut b = values.get(id).and_then(Value::as_bool).unwrap_or(false);
                let lab = label_of(label, id);
                let r = ui.checkbox(&mut b, &lab);
                guide_ui::mark_response(ui, &lab, &r);
                if r.changed() {
                    values.insert(id.clone(), json!(b));
                    actions.push((id.clone(), json!(b)));
                }
            }
            Widget::Combo { id, label, options, .. } => {
                let cur = values.get(id).and_then(Value::as_str).unwrap_or_default().to_string();
                let lab = label_of(label, id);
                ui.horizontal(|ui| {
                    let l = ui.label(&lab);
                    guide_ui::mark_response(ui, &lab, &l);
                    let mut pick = None;
                    egui::ComboBox::from_id_salt(("script_panel", panel, id.as_str())).selected_text(&cur).icon(crate::combo::chevron).show_ui(ui, |ui| {
                        for o in options {
                            if ui.selectable_label(*o == cur, o).clicked() && *o != cur {
                                pick = Some(o.clone());
                            }
                        }
                    });
                    if let Some(o) = pick {
                        values.insert(id.clone(), json!(o));
                        actions.push((id.clone(), json!(o)));
                    }
                });
            }
            Widget::Separator => {
                ui.separator();
            }
            Widget::Row(children) => {
                ui.horizontal_wrapped(|ui| draw_widgets(ui, panel, children, values, actions));
            }
        }
    }
}

/// Decimals to show for a step (0.1 → 1, 0.25 → 2, 5 → 0).
fn decimals(step: f64) -> usize {
    (0..6).find(|&d| ((step * 10f64.powi(d as i32)).round() - step * 10f64.powi(d as i32)).abs() < 1e-9).unwrap_or(6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raccourcis_des_scripts() {
        assert!(shortcut_for("Ctrl+Alt+P", &[]).is_ok());
        assert!(shortcut_for("F5", &[]).is_ok());
        // Gear Comp's own (Ctrl+S save), a plain letter, a key egui does not know
        assert!(shortcut_for("Ctrl+S", &[]).unwrap_err().contains("Gear Comp uses it"));
        assert!(shortcut_for("G", &[]).unwrap_err().contains("Ctrl or Alt"));
        assert!(shortcut_for("Ctrl+Nope", &[]).unwrap_err().contains("not understood"));
        let taken = [(Combo::parse("Ctrl+Alt+P").unwrap(), Entry::Script("a".into()))];
        assert!(shortcut_for("Ctrl+Alt+P", &taken).unwrap_err().contains("another Scripts entry"));
    }

    #[test]
    fn arbre_du_menu() {
        let mut t = MenuTree::default();
        t.add("Pipeline/Publish shot", Entry::Script("p".into()), None);
        t.add("Pipeline/Versions/Up", Entry::Script("u".into()), Some("Ctrl+Alt+U".into()));
        t.add("Hello", Entry::File(PathBuf::from("h.py")), None);
        assert_eq!(t.0.len(), 2);
        assert_eq!(t.0[0].0, "Pipeline");
        assert_eq!(t.0[0].1 .0.len(), 2);
        assert_eq!(t.0[0].1 .0[1].1 .0[0].0, "Up");
        assert!(t.0[1].2.is_some());
    }

    #[test]
    fn selection_et_lignes() {
        assert_eq!(dedent("    a = 1\n    if a:\n        b = 2"), "a = 1\nif a:\n    b = 2");
        assert_eq!(decimals(0.1), 1);
        assert_eq!(decimals(0.25), 2);
        assert_eq!(decimals(5.0), 0);
        assert_eq!(panel_key("Shot tools"), panel_key("Shot tools"));
        assert_ne!(panel_key("Shot tools"), panel_key("Shot tool"));
    }

    /// Unticking the box stops the host only after an agent's code ran in it (and only on the
    /// change from ticked); the startup scripts are then due at the next start.
    #[test]
    fn agent_writes_the_editor() {
        let mut s = Scripts { code: "print('mine')\n".into(), path: Some(PathBuf::from("mine.py")), ..Default::default() };
        // replace: an unsaved script, the user's code and file kept for Restore
        s.agent_write("import gear_comp\ngear_comp.Scene()", false);
        assert_eq!((s.code.as_str(), s.path.is_none()), ("import gear_comp\ngear_comp.Scene()", true));
        assert!(s.out.iter().any(|(k, l)| *k == Out::Info && (l.contains("import gear_comp") && (l.contains("not run") || l.contains("non exécuté")))), "{:?}", s.out);
        // a second agent version over the first, untouched: the user's code is still the one kept
        s.agent_write("v2", false);
        s.agent_write("more", true);
        assert_eq!(s.code, "v2\nmore");
        let v = s.editor_json();
        assert_eq!((v["code"].as_str(), v["lines"].as_u64(), v["file"].is_null()), (Some("v2\nmore"), Some(2), true));
        assert_eq!(v["output"].as_array().unwrap().last().unwrap()["kind"], "info");
        s.restore_previous();
        assert_eq!((s.code.as_str(), s.path.as_deref()), ("print('mine')\n", Some(std::path::Path::new("mine.py"))));
        assert!(s.prev_code.is_none());
        // once the user edits the agent's code, that edit is what a new replacement keeps
        s.agent_write("a", false);
        s.code = "a, edited".into();
        s.agent_write("b", false);
        s.restore_previous();
        assert_eq!(s.code, "a, edited");
    }

    #[test]
    fn script_history() {
        let mut h = History::default();
        let entry = |c: &str| HistoryEntry { code: c.into(), path: None };
        assert_eq!(h.previous(entry("draft")), None);
        h.push("a", None);
        h.push("  \n", None);
        h.push("b", Some(PathBuf::from("b.py")));
        h.push("c", None);
        // running "a" again moves it to the newest
        h.push("a", None);
        assert_eq!(h.runs.iter().map(|r| r.code.as_str()).collect::<Vec<_>>(), ["b", "c", "a"]);
        // Ctrl+[ from the editor's own code: newest, then older; stops at the oldest
        assert_eq!(h.next(), None);
        assert_eq!(h.previous(entry("draft")).unwrap().code, "a");
        assert_eq!(h.previous(entry("ignored")).unwrap().code, "c");
        let b = h.previous(entry("ignored")).unwrap();
        assert_eq!((b.code.as_str(), b.path.as_deref()), ("b", Some(std::path::Path::new("b.py"))));
        assert_eq!(h.position(), Some((1, 3)));
        assert_eq!(h.previous(entry("ignored")), None);
        // Ctrl+]: newer, then the editor's own code back
        assert_eq!(h.next().unwrap().code, "c");
        assert_eq!(h.next().unwrap().code, "a");
        assert_eq!(h.next().unwrap().code, "draft");
        assert_eq!((h.next(), h.position()), (None, None));
        // a run picked in the menu, then an edit: browsing starts again from the edited code
        assert_eq!(h.at(0, entry("mine")).unwrap().code, "b");
        h.stop_browsing();
        assert_eq!(h.previous(entry("edited")).unwrap().code, "a");
        assert_eq!(h.next().unwrap().code, "edited");
        // kept between sessions
        let back = History::from_json(&h.to_json());
        assert_eq!(back.runs, h.runs);
        assert!(History::from_json("not json").runs.is_empty());
    }

    #[test]
    fn script_history_is_capped() {
        let mut h = History::default();
        for k in 0..HISTORY_MAX + 20 {
            h.push(&format!("run {k}"), None);
        }
        assert_eq!(h.runs.len(), HISTORY_MAX);
        assert_eq!(h.runs[0].code, "run 20");
        let big = "x".repeat(HISTORY_BYTES / 3);
        for k in 0..4 {
            h.push(&format!("{big}{k}"), None);
        }
        assert!(h.runs.iter().map(|r| r.code.len()).sum::<usize>() <= HISTORY_BYTES);
        assert!(h.runs.last().unwrap().code.ends_with('3'));
        // a single run larger than the cap is still kept
        h.push(&"y".repeat(HISTORY_BYTES + 1), None);
        assert_eq!(h.runs.len(), 1);
        assert_eq!(history_label("\n  import gear_comp\nx = 1\n\nprint(x)\n"), "import gear_comp  … (+2)");
        assert_eq!(history_label("x"), "x");
    }

    #[test]
    fn editor_json_lists_the_history() {
        let mut s = Scripts::default();
        s.history.push("print(1)", None);
        s.history.push(&"z".repeat(EDITOR_HISTORY_CHARS + 5), Some(PathBuf::from("long.py")));
        let v = s.editor_json();
        let h = v["history"].as_array().unwrap();
        assert_eq!((h.len(), h[1]["code"].as_str(), h[1]["truncated"].as_bool()), (2, Some("print(1)"), Some(false)));
        assert_eq!((h[0]["code"].as_str().unwrap().len(), h[0]["truncated"].as_bool(), h[0]["file"].as_str()), (EDITOR_HISTORY_CHARS, Some(true), Some("long.py")));
    }

    #[test]
    fn untick_stops_agent_code() {
        let mut s = Scripts::default();
        // first frame unticked, then ticked and unticked without agent code: nothing
        assert!(!s.python_box(false));
        assert!(!s.python_box(true));
        assert!(!s.python_box(false));
        assert!(s.out.is_empty());
        // an agent's code ran: unticking stops the host, says so, once
        s.agent_ran = true;
        assert!(!s.python_box(false), "still unticked: no change");
        assert!(!s.python_box(true));
        assert!(!s.python_box(true));
        assert!(s.python_box(false));
        assert!(!s.agent_ran && s.rerun_startup && s.host.is_none());
        assert!(s.out.iter().any(|(k, l)| *k == Out::Info && (l.contains("Script host stopped: agents may no longer run Python") || l.contains("Hôte de scripts arrêté"))), "{:?}", s.out);
        assert!(!s.python_box(false));
    }

    /// With a Python (GEAR_COMP_PYTHON): every host start has a bridge of its own, the previous one
    /// closed; unticking after an agent's code stops the running host.
    #[test]
    fn fresh_bridge_per_host() {
        if sh::python().is_err() || sh::package_dir().is_none() {
            eprintln!("skipped: no Python (GEAR_COMP_PYTHON)");
            return;
        }
        let mut s = Scripts::default();
        s.ensure_host().unwrap();
        let (p1, t1) = s.bridge.as_ref().map(|b| (b.port, b.token.clone())).unwrap();
        s.stop("test");
        s.ensure_host().unwrap();
        let (p2, t2) = s.bridge.as_ref().map(|b| (b.port, b.token.clone())).unwrap();
        assert!(p1 != p2 && t1 != t2);
        assert!(adam_engine::bridge::call(p1, &t1, "scene_overview", &json!({})).unwrap_err().contains("Gear Comp unreachable"));
        s.agent_ran = true;
        s.python_box(true);
        assert!(s.python_box(false));
        assert!(s.host.is_none());
    }

    /// What `serve_calls` hands to `run` for the script's `calls` (name, args), and what the script gets back.
    fn served(calls: &[(&str, Value)]) -> (Vec<(String, String, bool)>, Vec<Result<Value, String>>) {
        let mut s = Scripts::default();
        let mut replies = Vec::new();
        for (name, args) in calls {
            let (tx, rx) = mpsc::channel();
            s.calls.push(BridgeCall { name: name.to_string(), args: args.clone(), reply: tx });
            replies.push(rx);
        }
        let mut seen = Vec::new();
        Scripts::serve_calls(&mut (s, Assistant::default()), |(s, a)| (s, a), |_, c| {
            seen.push((c.id.clone(), c.name.clone(), c.script));
            Ok(json!({"ok": true}))
        });
        (seen, replies.iter().map(|r| r.recv().unwrap()).collect())
    }

    /// A script's call reaches the scene marked as the script's (the id stays "py", for display).
    #[test]
    fn script_call_is_marked_script() {
        let (seen, replies) = served(&[("set_frame", json!({"frame": 3})), ("render", json!({"action": "start"}))]);
        assert_eq!(seen, vec![("py".into(), "set_frame".into(), true), ("py".into(), "render".into(), true)]);
        assert!(replies.iter().all(Result::is_ok));
    }

    /// A script's `batch` reaches `run` (which hands the mark to each call of the batch) as the script's.
    #[test]
    fn script_batch_is_marked_script() {
        let (seen, _) = served(&[("batch", json!({"calls": [{"tool": "set_frame", "args": {"frame": 1}}]}))]);
        assert_eq!(seen, vec![("py".into(), "batch".into(), true)]);
    }

    /// A script cannot start another script from the scene's side: refused, `run` never sees it.
    #[test]
    fn script_cannot_run_python() {
        let (seen, replies) = served(&[("run_python", json!({"code": "1"})), ("set_frame", json!({}))]);
        assert_eq!(replies[0], Err(sh::NESTED_RUN.to_string()));
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].1, "set_frame");
    }

    /// A panel drawn from its spec: values shown and kept, a button click reported.
    #[test]
    fn panneau_dessine() {
        let widgets = sh::validate_panel(&json!([
            {"type": "label", "id": "status", "text": "idle"},
            {"type": "button", "id": "go", "label": "Version up"},
            {"type": "number", "id": "gain", "min": 0, "max": 4, "value": 1},
            {"type": "checkbox", "id": "burn", "label": "Burn-in"},
            {"type": "combo", "id": "res", "options": ["full", "half"]},
            {"type": "row", "children": [{"type": "text", "id": "comment"}]}
        ]))
        .unwrap();
        let mut values = sh::initial_values(&widgets);
        values.insert("status".into(), json!("done"));
        let ctx = egui::Context::default();
        let mut texts = Vec::new();
        let mut actions = Vec::new();
        let raw = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(500.0, 400.0))), ..Default::default() };
        let out = crate::test_frame(&ctx, raw, |ui| draw_widgets(ui, "p", &widgets, &mut values, &mut actions));
        for s in &out.shapes {
            if let egui::epaint::Shape::Text(t) = &s.shape {
                texts.push(t.galley.text().to_string());
            }
        }
        assert!(texts.iter().any(|t| t == "done"), "{texts:?}");
        assert!(texts.iter().any(|t| t == "Version up"));
        assert!(texts.iter().any(|t| t == "Burn-in"));
        assert!(texts.iter().any(|t| t == "full"));
        assert!(actions.is_empty());
    }
}
