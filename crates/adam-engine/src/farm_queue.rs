//! Render queue on shared storage (docs/render-queue.md): a folder that render workers watch. An
//! app or an agent submits a job by writing one file in `todo/`; a worker (`gear-comp --worker`,
//! adam-render's queue.rs) takes it by an atomic rename, renders it and keeps `status/<id>.json`
//! up to date. Another Gear application's workers and tools read and write the same folders, so
//! every file follows that document: `"version": 1`, unknown fields ignored on reading, every
//! file written beside its name then renamed into place.
//!
//! This module holds the format (files, folders, times, the flags a job may carry) and what the
//! agent tools and the window do with a queue: submit, list, cancel.

use crate::Graph;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The format's version, in every file. A file of a later version is refused, never guessed at.
pub const VERSION: u32 = 1;
/// This application's name in a job's `app`.
pub const APP: &str = "gear-comp";

pub const TODO: &str = "todo";
pub const RUNNING: &str = "running";
pub const DONE: &str = "done";
pub const FAILED: &str = "failed";
pub const STATUS: &str = "status";
pub const CANCEL: &str = "cancel";
pub const WORKERS: &str = "workers";
/// Every folder of a queue.
pub const FOLDERS: [&str; 7] = [TODO, RUNNING, DONE, FAILED, STATUS, CANCEL, WORKERS];

/// A job's `state` in its status.
pub const QUEUED: &str = "queued";
pub const STATE_RUNNING: &str = "running";
pub const STATE_DONE: &str = "done";
pub const STATE_FAILED: &str = "failed";
pub const CANCELLED: &str = "cancelled";

/// A running job whose status was not rewritten for this long has lost its worker: another
/// worker takes it over.
pub const STALE_SECS: i64 = 5 * 60;
/// Longest time between two writes of a running job's status, and of a worker's file.
pub const HEARTBEAT_SECS: u64 = 30;

fn one() -> u32 {
    1
}

/// A job's `device`: `"auto"` or a card index (as a number, or as text from a tool that wrote it so).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Device {
    Index(u64),
    Name(String),
}

impl Default for Device {
    fn default() -> Self {
        Device::Name("auto".into())
    }
}

impl Device {
    /// None for `auto` (the first card with enough free memory), else the card's index.
    pub fn index(&self) -> Result<Option<usize>, String> {
        match self {
            Device::Index(i) => Ok(Some(*i as usize)),
            Device::Name(s) if s.trim().is_empty() || s.trim().eq_ignore_ascii_case("auto") => Ok(None),
            Device::Name(s) => s.trim().parse().map(Some).map_err(|_| format!("device \"{s}\": \"auto\" or a card index is expected")),
        }
    }
}

/// A job (`todo/<id>.json`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Job {
    #[serde(default = "one")]
    pub version: u32,
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub app: String,
    #[serde(default)]
    pub scene: String,
    /// The Write nodes to render; empty: all of them.
    #[serde(default)]
    pub outputs: Vec<String>,
    /// gear-comp's frame list; empty: the scene's own range.
    #[serde(default)]
    pub frames: String,
    #[serde(default)]
    pub device: Device,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_free_mb: Option<u64>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub created: String,
    #[serde(default)]
    pub submitter: String,
}

/// A job's status (`status/<id>.json`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Status {
    #[serde(default = "one")]
    pub version: u32,
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub machine: String,
    #[serde(default)]
    pub device: Option<u64>,
    #[serde(default)]
    pub frames_done: u64,
    #[serde(default)]
    pub frames_total: u64,
    #[serde(default)]
    pub current_frame: Option<i64>,
    #[serde(default)]
    pub started: Option<String>,
    #[serde(default)]
    pub updated: String,
    #[serde(default)]
    pub error: Option<String>,
    /// The files written (or found already written) so far.
    #[serde(default)]
    pub outputs: Vec<String>,
}

/// One card of a worker.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DeviceEntry {
    #[serde(default)]
    pub index: u64,
    #[serde(default)]
    pub name: String,
    /// None when the driver does not tell.
    #[serde(default)]
    pub total_mb: Option<u64>,
    #[serde(default)]
    pub free_mb: Option<u64>,
    #[serde(default)]
    pub job: Option<String>,
}

/// A worker's file (`workers/<machine>.json`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkerFile {
    #[serde(default = "one")]
    pub version: u32,
    #[serde(default)]
    pub machine: String,
    #[serde(default)]
    pub updated: String,
    #[serde(default)]
    pub job: Option<String>,
    #[serde(default)]
    pub devices: Vec<DeviceEntry>,
}

// ------------------------------------------------------------------ times --

/// Seconds since 1970 now (UTC).
pub fn now_secs() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

/// Now as the files write it: `2026-12-21T09:30:00Z`.
pub fn now() -> String {
    utc_text(now_secs())
}

/// Days since 1970-01-01 of a date (proleptic Gregorian calendar).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// The date of a day since 1970-01-01: (year, month, day).
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { yoe + era * 400 + 1 } else { yoe + era * 400 }, m, d)
}

/// Seconds since 1970 as `2026-12-21T09:30:00Z`.
pub fn utc_text(secs: i64) -> String {
    let (y, m, d) = civil_from_days(secs.div_euclid(86400));
    let s = secs.rem_euclid(86400);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", s / 3600, s / 60 % 60, s % 60)
}

/// Seconds since 1970 of a time as the files write it. The other application may write a
/// fraction of a second or an offset (`+01:00`): both are read.
pub fn parse_utc(text: &str) -> Option<i64> {
    let t = text.trim();
    let num = |s: &str| -> Option<i64> { (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse().ok()).flatten() };
    let (date, time) = t.split_once(['T', 't', ' '])?;
    let mut dp = date.split('-');
    let (y, mo, d) = (num(dp.next()?)?, num(dp.next()?)?, num(dp.next()?)?);
    if dp.next().is_some() || !(1..=12).contains(&mo) || !(1..=31).contains(&d) {
        return None;
    }
    // the offset: Z, or +HH:MM / -HH:MM after the time
    let (clock, offset) = if let Some(c) = time.strip_suffix(['Z', 'z']) {
        (c, 0)
    } else if let Some(k) = time.rfind(['+', '-']) {
        let (c, o) = time.split_at(k);
        let sign = if o.starts_with('-') { -1 } else { 1 };
        let (oh, om) = o[1..].split_once(':').unwrap_or((&o[1..], "0"));
        (c, sign * (num(oh)? * 3600 + num(om)? * 60))
    } else {
        (time, 0)
    };
    let clock = clock.split('.').next()?;
    let mut cp = clock.split(':');
    let (h, mi) = (num(cp.next()?)?, num(cp.next()?)?);
    let s = cp.next().map(num).unwrap_or(Some(0))?;
    if h > 23 || mi > 59 || s > 60 {
        return None;
    }
    Some(days_from_civil(y, mo, d) * 86400 + h * 3600 + mi * 60 + s - offset)
}

// ------------------------------------------------------------------ files --

/// The name a file is written under before it is renamed into place: `<name>.tmp` beside it.
pub fn tmp_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".tmp");
    path.with_file_name(name)
}

/// `bytes` written to `path` as the queue writes every file: beside it under `.tmp`, then
/// renamed into place, so a reader never sees half a file.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = tmp_path(path);
    let r = std::fs::write(&tmp, bytes).and_then(|_| adam_core::platform::rename_replacing(&tmp, path));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

/// A value written as JSON with `write_atomic`.
pub fn write_json<T: Serialize>(path: &Path, value: &T) -> std::io::Result<()> {
    let text = serde_json::to_string_pretty(value).map_err(std::io::Error::other)?;
    write_atomic(path, text.as_bytes())
}

/// A file's JSON; unknown fields are ignored. Its `version` is checked: a later one is refused.
pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_versioned(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// A file's text read as `T`, refused when its `version` is later than this one's.
pub fn parse_versioned<T: DeserializeOwned>(text: &str) -> Result<T, String> {
    let v: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| format!("not a JSON file: {e}"))?;
    let version = v.get("version").map_or(Some(1), Value::as_u64).ok_or("\"version\" is not a number")?;
    if version > VERSION as u64 {
        return Err(format!("version {version}: this Gear Comp reads version {VERSION} files only"));
    }
    serde_json::from_value(v).map_err(|e| e.to_string())
}

/// A job file's text read (see `parse_versioned`).
pub fn parse_job(text: &str) -> Result<Job, String> {
    parse_versioned(text)
}

/// A name safe as one file or folder name in the queue: a job id or a machine name.
pub fn safe_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && !s.starts_with('.') && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// The queue's folders, made when missing.
pub fn ensure_folders(queue: &Path) -> std::io::Result<()> {
    for f in FOLDERS {
        std::fs::create_dir_all(queue.join(f))?;
    }
    Ok(())
}

/// The `.json` files of a folder, oldest first (then by name): the order jobs are taken in.
pub fn json_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut v: Vec<(std::time::SystemTime, PathBuf)> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("json")) && p.is_file())
        .map(|p| (std::fs::metadata(&p).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), p))
        .collect();
    v.sort();
    v.into_iter().map(|(_, p)| p).collect()
}

/// The id of a job file: its name without `.json` (the folders' rule, whatever the file says).
pub fn id_of(path: &Path) -> String {
    path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
}

pub fn status_path(queue: &Path, id: &str) -> PathBuf {
    queue.join(STATUS).join(format!("{id}.json"))
}

pub fn cancel_path(queue: &Path, id: &str) -> PathBuf {
    queue.join(CANCEL).join(id)
}

/// A job's status, when it has one that reads.
pub fn status(queue: &Path, id: &str) -> Option<Status> {
    read_json(&status_path(queue, id)).ok()
}

/// A new job id: `<date>-<time>-<scene name>` (UTC), with `-2`, `-3`… when taken.
pub fn new_id(queue: &Path, scene_stem: &str, secs: i64) -> String {
    let t = utc_text(secs);
    let stem: String = scene_stem.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).take(64).collect();
    let base = format!("{}{}{}-{}{}-{}", &t[0..4], &t[5..7], &t[8..10], &t[11..13], &t[14..16], if stem.is_empty() { "job" } else { &stem });
    let taken = |id: &str| status_path(queue, id).exists() || find(queue, id).is_some();
    if !taken(&base) {
        return base;
    }
    (2..).map(|n| format!("{base}-{n}")).find(|id| !taken(id)).unwrap_or(base)
}

/// Where a job's file is now: its folder (`todo`, `running`, `done`, `failed`), the machine
/// running it, and the file.
pub fn find(queue: &Path, id: &str) -> Option<(&'static str, Option<String>, PathBuf)> {
    let name = format!("{id}.json");
    for f in [TODO, DONE, FAILED] {
        let p = queue.join(f).join(&name);
        if p.is_file() {
            return Some((f, None, p));
        }
    }
    let rd = std::fs::read_dir(queue.join(RUNNING)).ok()?;
    for m in rd.flatten().filter(|e| e.path().is_dir()) {
        let p = m.path().join(&name);
        if p.is_file() {
            return Some((RUNNING, Some(m.file_name().to_string_lossy().to_string()), p));
        }
    }
    None
}

/// Writes a job into `todo/` (its id made when empty) with a `queued` status; returns the id.
pub fn submit(queue: &Path, mut job: Job) -> Result<String, String> {
    ensure_folders(queue).map_err(|e| format!("{}: {e}", queue.display()))?;
    if job.id.is_empty() {
        let stem = Path::new(&job.scene).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        job.id = new_id(queue, &stem, now_secs());
    }
    if !safe_name(&job.id) {
        return Err(format!("job id \"{}\": letters, digits, - _ and . only", job.id));
    }
    let st = Status { version: VERSION, id: job.id.clone(), state: QUEUED.into(), updated: now(), ..Default::default() };
    // the status first: a worker that takes the job at once overwrites it, never the reverse
    write_json(&status_path(queue, &job.id), &st).map_err(|e| e.to_string())?;
    write_json(&queue.join(TODO).join(format!("{}.json", job.id)), &job).map_err(|e| e.to_string())?;
    Ok(job.id)
}

/// Asks for a job to stop: `cancel/<id>`, which its worker looks for between frames (a job
/// still waiting is moved to `failed/` by the first worker that sees it).
pub fn cancel(queue: &Path, id: &str) -> Result<(), String> {
    if !safe_name(id) {
        return Err(format!("no job \"{id}\""));
    }
    std::fs::create_dir_all(queue.join(CANCEL)).map_err(|e| e.to_string())?;
    write_atomic(&cancel_path(queue, id), b"").map_err(|e| e.to_string())
}

/// One job of a queue, wherever it is.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub id: String,
    /// `todo`, `running`, `done` or `failed`.
    pub folder: &'static str,
    /// The machine running it (`running/<machine>/`).
    pub machine: Option<String>,
    pub job: Option<Job>,
    pub status: Option<Status>,
}

impl Entry {
    /// Its state: the status's, else the folder's.
    pub fn state(&self) -> String {
        match &self.status {
            Some(s) if !s.state.is_empty() => s.state.clone(),
            _ => match self.folder {
                TODO => QUEUED.into(),
                RUNNING => STATE_RUNNING.into(),
                DONE => STATE_DONE.into(),
                _ => STATE_FAILED.into(),
            },
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "folder": self.folder,
            "machine": self.machine,
            "state": self.state(),
            "job": self.job,
            "status": self.status,
        })
    }
}

/// Every job of a queue, the oldest first in each folder: waiting, running, then finished.
pub fn list(queue: &Path) -> Vec<Entry> {
    let mut out = Vec::new();
    let mut add = |folder: &'static str, machine: Option<String>, p: PathBuf| {
        let id = id_of(&p);
        let job = read_json::<Job>(&p).ok();
        let status = status(queue, &id);
        out.push(Entry { id, folder, machine, job, status });
    };
    for p in json_files(&queue.join(TODO)) {
        add(TODO, None, p);
    }
    if let Ok(rd) = std::fs::read_dir(queue.join(RUNNING)) {
        let mut machines: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        machines.sort();
        for m in machines {
            let name = m.file_name().map(|s| s.to_string_lossy().to_string());
            for p in json_files(&m) {
                add(RUNNING, name.clone(), p);
            }
        }
    }
    for f in [DONE, FAILED] {
        for p in json_files(&queue.join(f)) {
            add(f, None, p);
        }
    }
    out
}

/// The workers' files of a queue, by machine name.
pub fn workers(queue: &Path) -> Vec<WorkerFile> {
    let mut v: Vec<WorkerFile> = json_files(&queue.join(WORKERS)).iter().filter_map(|p| read_json(p).ok()).collect();
    v.sort_by(|a, b| a.machine.cmp(&b.machine));
    v
}

// ------------------------------------------------------------- job flags --

/// The gear-comp flags a job's `args` may hold, and whether each takes a value. A file
/// dropped in the queue must not make a render machine run code or reach another machine, so
/// only flags that shape the render itself are passed on: views, frame step and chunk, strictness,
/// frames already on disk, the frame timeout, the OCIO config (a file read, never run) and the
/// tile pool. Frames, Writes and the card are the job's own fields.
pub const ALLOWED_ARGS: &[(&str, bool)] = &[
    ("--views", true),
    ("--step", true),
    ("--chunk", true),
    ("--strict", false),
    ("--no-strict", false),
    ("--skip-existing", false),
    ("--frame-timeout", true),
    ("--ocio", true),
    ("--pool", true),
];

/// Flags refused by name, with the reason given in the job's failure.
const REFUSED_ARGS: &[(&str, &str)] = &[
    ("--script", "runs Python code"),
    ("--script-timeout", "belongs to --script, which runs Python code"),
    ("--save-graph", "writes a file of its own"),
    ("--precache", "fills a cache instead of rendering"),
    ("--recompose", "is not a render of the scene"),
    ("--scene", "is the job's \"scene\""),
    ("--scene-name", "renames the scene's outputs"),
    ("--write", "is the job's \"outputs\""),
    ("--frames", "is the job's \"frames\""),
    ("--gpu", "is the job's \"device\""),
    ("--stop-file", "is the worker's own"),
    ("--written-list", "is the worker's own"),
];

/// Are these flags allowed in a job (`ALLOWED_ARGS`)? The reason when not.
pub fn check_args(args: &[String]) -> Result<(), String> {
    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (name, inline) = match raw.split_once('=') {
            Some((n, _)) if n.starts_with("--") => (n, true),
            _ => (raw, false),
        };
        if let Some((_, why)) = REFUSED_ARGS.iter().find(|(n, _)| *n == name) {
            return Err(format!("{name} is not allowed in a queued job: it {why}"));
        }
        match ALLOWED_ARGS.iter().find(|(n, _)| *n == name) {
            Some((_, true)) if !inline => {
                if args.get(i + 1).is_none() {
                    return Err(format!("{name}: a value is expected"));
                }
                i += 1;
            }
            Some(_) => {}
            None if name.starts_with('-') => {
                return Err(format!(
                    "{name} is not allowed in a queued job (allowed: {})",
                    ALLOWED_ARGS.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ")
                ))
            }
            None => return Err(format!("\"{name}\": a flag is expected (the scene is the job's \"scene\")")),
        }
        i += 1;
    }
    Ok(())
}

/// A job's flags (checked by `check_args`), each in one piece: `--name=value`, or `--name` for a
/// flag without a value. Read as gear-comp reads them, a flag's value never taken for a flag:
/// in `--views --ocio --ocio FILE`, the first `--ocio` is the views' value.
pub fn joined_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let takes_value = ALLOWED_ARGS.iter().any(|(n, v)| *v && a == n);
        match if takes_value { it.next() } else { None } {
            Some(v) => out.push(format!("{a}={v}")),
            None => out.push(a.clone()),
        }
    }
    out
}

/// The value of flag `name` in a job's args (`--name value` or `--name=value`), the last one given.
pub fn arg_value(args: &[String], name: &str) -> Option<String> {
    joined_args(args).iter().rev().find_map(|a| a.strip_prefix(name)?.strip_prefix('=').map(str::to_string))
}

// ------------------------------------------------------------ the scene --

fn is_drive(p: &str) -> bool {
    let b = p.as_bytes();
    b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() && (b.len() == 2 || b[2] == b'/')
}

/// `path` as another machine reaches it: a drive letter of the share table (`X:/` =
/// `//server/share`) replaced by the network path it stands for; unchanged otherwise.
pub fn network_form(path: &str, table: &[(String, String)]) -> String {
    let norm = path.replace('\\', "/");
    for (a, b) in table {
        let (drive, unc) = match (is_drive(a), is_drive(b)) {
            (true, false) if b.starts_with("//") => (a, b),
            (false, true) if a.starts_with("//") => (b, a),
            _ => continue,
        };
        let pre = drive.trim_end_matches('/');
        if norm.len() >= pre.len() && norm[..pre.len()].eq_ignore_ascii_case(pre) && (norm.len() == pre.len() || norm[pre.len()..].starts_with('/')) {
            return format!("{}{}", unc.trim_end_matches('/'), &norm[pre.len()..]);
        }
    }
    norm
}

// ------------------------------------------------------------ the tools --

/// The Write nodes of a graph, by name, and whether each is enabled.
fn write_names(g: &Graph) -> Vec<(String, bool)> {
    g.ids().filter_map(|i| g.get(i)).filter(|n| matches!(n.kind, crate::NodeKind::Write { .. })).map(|n| (n.name.clone(), !n.disabled)).collect()
}

/// `farm_submit`: a job for the saved scene `scene` (its graph `g`), from the tool's arguments.
/// `submitter` says who sent it (an agent, the window's user).
pub fn submit_scene(scene: &str, g: &Graph, a: &Value, submitter: &str) -> Result<Value, String> {
    let queue = a
        .get("queue")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .ok_or("missing argument “queue” (the queue's folder on shared storage)")?;
    if scene.is_empty() || !Path::new(scene).is_file() {
        return Err("save the scene first (save_scene): a render machine renders the scene's file".into());
    }
    let strings = |k: &str| -> Result<Vec<String>, String> {
        match a.get(k) {
            None | Some(Value::Null) => Ok(Vec::new()),
            Some(Value::Array(v)) => v.iter().map(|x| x.as_str().map(str::to_string).ok_or(format!("“{k}”: a list of texts is expected"))).collect(),
            Some(_) => Err(format!("“{k}”: a list of texts is expected")),
        }
    };
    let outputs = strings("outputs")?;
    let writes = write_names(g);
    if writes.is_empty() {
        return Err("no Write node in the scene".into());
    }
    if let Some(bad) = outputs.iter().find(|o| !writes.iter().any(|(n, _)| n == *o)) {
        return Err(format!("no Write named “{bad}” (Writes: {})", writes.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", ")));
    }
    let frames = match a.get("frames") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Number(n)) => n.to_string(),
        Some(_) => return Err("“frames”: a frame list such as \"1001-1100\" is expected".into()),
    };
    if !frames.chars().all(|c| c.is_ascii_digit() || " ,;:-xX".contains(c)) {
        return Err(format!("“frames” \"{frames}\": a frame list such as 1001-1100, 1001-1100x2 or 1001,1005 is expected"));
    }
    let device = match a.get("device") {
        None | Some(Value::Null) => Device::default(),
        Some(Value::Number(n)) => Device::Index(n.as_u64().ok_or("“device”: \"auto\" or a card index is expected")?),
        Some(Value::String(s)) => Device::Name(s.clone()),
        Some(_) => return Err("“device”: \"auto\" or a card index is expected".into()),
    };
    device.index()?;
    let min_free_mb = match a.get("min_free_mb") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().ok_or("“min_free_mb”: a whole number of MB is expected")?),
    };
    let args = strings("args")?;
    check_args(&args)?;
    // written as another machine reaches it: a mapped drive through the share table
    let scene_out = network_form(
        &std::path::absolute(scene).map(|p| p.to_string_lossy().to_string()).unwrap_or_else(|_| scene.to_string()),
        &crate::paths::map_table(),
    );
    let job = Job {
        version: VERSION,
        id: String::new(),
        app: APP.into(),
        scene: scene_out.clone(),
        outputs,
        frames,
        device,
        min_free_mb,
        args,
        created: now(),
        submitter: submitter.into(),
    };
    let queue = Path::new(queue);
    let id = submit(queue, job)?;
    let mut r = json!({"ok": true, "id": id, "queue": queue.to_string_lossy().replace('\\', "/"), "scene": scene_out});
    if is_drive(&scene_out) {
        r["warning"] = json!("the scene is on a drive letter, which a render machine may not have: save it on a network path (//server/share/…) or map the drive in Settings > Paths");
    }
    Ok(r)
}

/// `farm_status`: one job's status, or every job of the queue; and the workers.
pub fn status_tool(a: &Value) -> Result<Value, String> {
    let queue = a
        .get("queue")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .ok_or("missing argument “queue” (the queue's folder on shared storage)")?;
    let queue = Path::new(queue);
    if !queue.is_dir() {
        return Err(format!("no queue folder {}", queue.display()));
    }
    let now = now_secs();
    let workers: Vec<Value> = workers(queue)
        .iter()
        .map(|w| {
            let mut v = serde_json::to_value(w).unwrap_or(Value::Null);
            v["seconds_since_update"] = json!(parse_utc(&w.updated).map(|t| now - t));
            v
        })
        .collect();
    match a.get("id").and_then(Value::as_str) {
        Some(id) => {
            let (folder, machine, p) = find(queue, id).ok_or_else(|| format!("no job “{id}” in this queue"))?;
            let e = Entry { id: id.into(), folder, machine, job: read_json(&p).ok(), status: status(queue, id) };
            Ok(json!({"job": e.to_json(), "workers": workers}))
        }
        None => Ok(json!({"jobs": list(queue).iter().map(Entry::to_json).collect::<Vec<_>>(), "workers": workers})),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("adam_farm_queue_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn times_round_trip() {
        assert_eq!(utc_text(0), "1970-01-01T00:00:00Z");
        assert_eq!(parse_utc("2026-12-21T09:30:00Z"), Some(days_from_civil(2026, 12, 21) * 86400 + 9 * 3600 + 30 * 60));
        for s in [0, 951_782_400, 1_798_000_000, 4_102_444_799] {
            assert_eq!(parse_utc(&utc_text(s)), Some(s), "{}", utc_text(s));
        }
        assert_eq!(parse_utc("2026-12-21T10:30:00.250+01:00"), parse_utc("2026-12-21T09:30:00Z"));
        assert_eq!(parse_utc("2026-12-21T08:30:00-01:00"), parse_utc("2026-12-21T09:30:00Z"));
        assert_eq!(parse_utc("yesterday"), None);
        assert_eq!(parse_utc("2026-13-01T00:00:00Z"), None);
    }

    /// The format document's job, with fields this version does not know, reads; a version 2
    /// job is refused; a missing version is the first.
    #[test]
    fn job_files_read() {
        let text = r#"{"version": 1, "id": "20261221-0930-shot010", "app": "gear-comp", "scene": "//server/share/shot010/shot010_v003.adam",
 "outputs": ["Write1"], "frames": "1-100", "device": "auto", "min_free_mb": 9000, "args": [],
 "created": "2026-12-21T09:30:00Z", "submitter": "agent", "priority": 50, "notes": {"x": 1}}"#;
        let j = parse_job(text).unwrap();
        assert_eq!(
            (j.app.as_str(), j.outputs.as_slice(), j.frames.as_str(), j.min_free_mb),
            ("gear-comp", &["Write1".to_string()][..], "1-100", Some(9000))
        );
        assert_eq!(j.device.index(), Ok(None));
        let e = parse_job(&text.replace("\"version\": 1", "\"version\": 2")).unwrap_err();
        assert!(e.contains("version 2"), "{e}");
        assert_eq!(parse_job(r#"{"scene": "a.GComp"}"#).unwrap().scene, "a.GComp");
        assert_eq!(parse_job(r#"{"scene": "a.adam", "device": 1}"#).unwrap().device.index(), Ok(Some(1)));
        assert_eq!(parse_job(r#"{"scene": "a.adam", "device": "1"}"#).unwrap().device.index(), Ok(Some(1)));
        assert!(parse_job(r#"{"device": "fast"}"#).unwrap().device.index().is_err());
        assert!(parse_job("{not json").is_err());
        // the status and worker examples of the document
        let s: Status = parse_versioned(
            r#"{"version": 1, "id": "x", "state": "running", "machine": "render-01", "device": 1,
 "frames_done": 42, "frames_total": 100, "current_frame": 43, "started": "2026-12-21T09:31:02Z",
 "updated": "2026-12-21T09:40:17Z", "error": null, "outputs": ["//server/share/shot010/out/shot010.0001.exr"], "eta": 3}"#,
        )
        .unwrap();
        assert_eq!((s.frames_done, s.frames_total, s.current_frame, s.device), (42, 100, Some(43), Some(1)));
        let w: WorkerFile = parse_versioned(
            r#"{"version": 1, "machine": "render-01", "updated": "2026-12-21T09:40:17Z", "job": null,
 "devices": [{"index": 0, "name": "card name", "total_mb": 24564, "free_mb": 3100, "job": null}]}"#,
        )
        .unwrap();
        assert_eq!(w.devices[0].free_mb, Some(3100));
    }

    /// Submitting writes the job and its status, through `.tmp` files that are gone after; ids
    /// never repeat; a cancel is a file of its own.
    #[test]
    fn submit_writes_whole_files() {
        let q = folder("submit");
        let job = Job { version: 1, app: APP.into(), scene: "//server/share/sh010/sh010_v003.adam".into(), ..Default::default() };
        let a = submit(&q, job.clone()).unwrap();
        let b = submit(&q, job).unwrap();
        assert_ne!(a, b);
        assert!(a.ends_with("-sh010_v003") && b.ends_with("-sh010_v003-2"), "{a} {b}");
        let back: Job = read_json(&q.join(TODO).join(format!("{a}.json"))).unwrap();
        assert_eq!((back.version, back.id.as_str()), (1, a.as_str()));
        assert_eq!(status(&q, &a).unwrap().state, QUEUED);
        cancel(&q, &a).unwrap();
        assert!(cancel_path(&q, &a).is_file());
        let mut left = Vec::new();
        for f in FOLDERS {
            for e in std::fs::read_dir(q.join(f)).unwrap().flatten() {
                left.push(e.file_name().to_string_lossy().to_string());
            }
        }
        assert!(left.iter().all(|n| !n.ends_with(".tmp")), "{left:?}");
        let l = list(&q);
        assert_eq!(l.iter().map(|e| (e.folder, e.state())).collect::<Vec<_>>(), vec![(TODO, QUEUED.to_string()), (TODO, QUEUED.to_string())]);
        assert!(cancel(&q, "../x").is_err());
        let _ = std::fs::remove_dir_all(&q);
    }

    #[test]
    fn job_flags() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert!(check_args(&s(&["--step", "2", "--no-strict", "--views=left,right", "--pool", "4000", "--ocio", "//server/share/aces.ocio"])).is_ok());
        let e = check_args(&s(&["--script", "hook.py"])).unwrap_err();
        assert!(e.contains("--script") && e.contains("Python"), "{e}");
        assert!(check_args(&s(&["--list-gpus"])).unwrap_err().contains("not allowed"));
        assert!(check_args(&s(&["--write", "W"])).is_err());
        assert!(check_args(&s(&["other.adam"])).is_err());
        assert!(check_args(&s(&["--step"])).is_err());
        // a value is never taken for a flag
        assert!(check_args(&s(&["--views", "--script"])).is_ok());
        assert_eq!(arg_value(&s(&["--pool", "64"]), "--pool").as_deref(), Some("64"));
        assert_eq!(arg_value(&s(&["--pool=500"]), "--pool").as_deref(), Some("500"));
        assert_eq!(arg_value(&s(&["--pool=500", "--pool", "64"]), "--pool").as_deref(), Some("64"), "the last one, as gear-comp");
        assert_eq!(arg_value(&s(&["--strict"]), "--pool"), None);
        let hidden = s(&["--views", "--ocio", "--ocio", "//server/share/aces.ocio", "--strict"]);
        assert_eq!(arg_value(&hidden, "--ocio").as_deref(), Some("//server/share/aces.ocio"));
        assert_eq!(joined_args(&hidden), s(&["--views=--ocio", "--ocio=//server/share/aces.ocio", "--strict"]));
    }

    #[test]
    fn drive_letters_become_network_paths() {
        let t = vec![("X:/".to_string(), "//server/share".to_string()), ("/mnt/a".to_string(), "Y:/".to_string())];
        assert_eq!(network_form("x:\\shot\\a.adam", &t), "//server/share/shot/a.adam");
        assert_eq!(network_form("Y:/b.adam", &t), "Y:/b.adam", "no network path for Y:");
        assert_eq!(network_form("X:other/a.adam", &t), "X:other/a.adam");
        let t = vec![("//server/share/".to_string(), "X:".to_string())];
        assert_eq!(network_form("X:/a.adam", &t), "//server/share/a.adam");
    }

    #[test]
    fn names_safe_in_a_folder() {
        assert!(safe_name("20261221-0930-shot010") && safe_name("render-01"));
        assert!(!safe_name("") && !safe_name("../x") && !safe_name("a/b") && !safe_name(".hidden") && !safe_name("a b"));
    }

    /// farm_submit without a GPU: the arguments checked, the job written for the saved scene.
    #[test]
    fn submit_tool() {
        let q = folder("tool");
        let scene = q.join("shot.adam");
        let mut g = Graph::default();
        g.add(
            "Out",
            crate::NodeKind::Write {
                path: "out.####".into(),
                format: "exr16".into(),
                display: String::new(),
                view: String::new(),
                extra: String::new(),
                proj_id: 0,
                cam_id: 2,
                follow_viewer: false,
                range: 1,
                exr_compression: String::new(),
                out_space: String::new(),
                custom_first: 0,
                custom_last: 0,
                skip_existing: false,
                keep_source: false,
            },
            vec![None],
            [0.0, 0.0],
        );
        let queue = q.join("queue").to_string_lossy().to_string();
        let a = json!({"queue": queue, "frames": "1-3"});
        assert!(submit_scene("", &g, &a, "agent").unwrap_err().contains("save the scene"));
        g.save(&scene).unwrap();
        let s = scene.to_string_lossy().to_string();
        assert!(submit_scene(&s, &g, &json!({"queue": queue, "args": ["--script", "x.py"]}), "agent").unwrap_err().contains("--script"));
        assert!(submit_scene(&s, &g, &json!({"queue": queue, "outputs": ["Nope"]}), "agent").unwrap_err().contains("Out"));
        assert!(submit_scene(&s, &g, &json!({"queue": queue, "device": "fast"}), "agent").is_err());
        let r =
            submit_scene(&s, &g, &json!({"queue": queue, "outputs": ["Out"], "frames": "1-3", "device": 0, "min_free_mb": 500}), "agent").unwrap();
        let id = r["id"].as_str().unwrap();
        let st = status_tool(&json!({"queue": queue, "id": id})).unwrap();
        assert_eq!(st["job"]["state"], "queued");
        assert_eq!(st["job"]["job"]["outputs"], json!(["Out"]));
        assert_eq!(st["job"]["job"]["device"], json!(0));
        assert_eq!(st["job"]["job"]["submitter"], "agent");
        assert_eq!(status_tool(&json!({"queue": queue})).unwrap()["jobs"].as_array().unwrap().len(), 1);
        assert!(status_tool(&json!({"queue": queue, "id": "nope"})).is_err());
        let _ = std::fs::remove_dir_all(&q);
    }
}
