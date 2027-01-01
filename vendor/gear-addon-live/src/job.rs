//! Jobs: work of seconds to hours that a program does on files, with progress, a cancel and a
//! result that is either whole or not there. These are the types both sides share; docs/JOBS.md
//! describes them for programs in other languages. Nothing here knows an application, nor what
//! a program does its work with.
//!
//! What an application needs to know whether a result is already made is here too, and asks
//! nothing of the program: [`check`] settles a request against its task, [`key`] names its
//! result, [`Record::open`] says whether a folder holds one.

use gear_addon::SettingSpec;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The file that makes a folder a result. It is written last, before the folder gets its name.
pub const RECORD_FILE: &str = "job.json";
/// The version of that file's format.
pub const RECORD: u32 = 1;
/// The name of the OCIO config among a request's fingerprints.
pub const OCIO: &str = "ocio";

fn is_default<T: Default + PartialEq>(v: &T) -> bool {
    *v == T::default()
}

/// What goes in or comes out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// One picture.
    #[default]
    Picture,
    /// One picture per frame of a range.
    Clip,
    /// Coverage in the first channel, once or per frame ([`Port::range`]).
    Mask,
    Audio,
    Mesh,
    /// Words, in the message itself: no file.
    Text,
}

impl Kind {
    pub const ALL: [Kind; 6] = [Kind::Picture, Kind::Clip, Kind::Mask, Kind::Audio, Kind::Mesh, Kind::Text];

    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Picture => "picture",
            Kind::Clip => "clip",
            Kind::Mask => "mask",
            Kind::Audio => "audio",
            Kind::Mesh => "mesh",
            Kind::Text => "text",
        }
    }

    pub fn parse(name: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.as_str() == name)
    }
}

/// An input or an output of a task.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Port {
    pub id: String,
    pub name: String,
    #[serde(skip_serializing_if = "is_default")]
    pub hint: String,
    pub kind: Kind,
    /// One file per frame of a range. Always so for a clip; a mask may be either.
    #[serde(skip_serializing_if = "is_default")]
    pub range: bool,
    #[serde(skip_serializing_if = "is_default")]
    pub optional: bool,
    /// The endings of the files, the best one first (`npy`, `exr`). Empty: any. A picture or
    /// a clip a task gives always comes as `exr` too.
    #[serde(skip_serializing_if = "is_default")]
    pub formats: Vec<String>,
    /// An input takes this colour space only. Empty accepts any and the add-on converts.
    /// A picture or clip output with no space takes that of the first picture or clip input.
    #[serde(skip_serializing_if = "is_default")]
    pub space: String,
}

impl Port {
    pub fn new(kind: Kind, id: &str, name: &str, formats: &[&str]) -> Port {
        Port {
            id: id.into(),
            name: name.into(),
            kind,
            range: kind == Kind::Clip,
            formats: formats.iter().map(|f| f.to_string()).collect(),
            ..Default::default()
        }
    }

    pub fn hint(mut self, hint: &str) -> Port {
        self.hint = hint.into();
        self
    }

    pub fn optional(mut self) -> Port {
        self.optional = true;
        self
    }

    /// The colour space the task takes or gives.
    pub fn space(mut self, space: &str) -> Port {
        self.space = space.into();
        self
    }

    /// One file per frame (a moving mask).
    pub fn over_range(mut self) -> Port {
        self.range = true;
        self
    }
}

/// Why a task cannot run now.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Unavailable {
    pub reason: Message,
    /// What makes it available.
    #[serde(skip_serializing_if = "is_default")]
    pub fix: Message,
    /// The fix is for a person, in the add-on's own panel: something to install, start, open to
    /// others, sign in to or accept. Nothing in the job messages can do it.
    #[serde(skip_serializing_if = "is_default")]
    pub person: bool,
}

/// Something a program can do, told when it is asked: its list may change while it runs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Task {
    /// Lowercase letters, digits, `-`, `_` and `.`; the same from one run to the next: scenes
    /// keep it.
    pub id: String,
    pub name: String,
    #[serde(skip_serializing_if = "is_default")]
    pub description: String,
    /// Where it goes in a menu.
    #[serde(skip_serializing_if = "is_default")]
    pub group: String,
    /// Tasks of the same family are ways of doing the same thing (`HDR`, `SDR`): an application
    /// may show them as one, with a choice of `variant`. The first in the list is the usual one.
    #[serde(skip_serializing_if = "is_default")]
    pub family: String,
    #[serde(skip_serializing_if = "is_default")]
    pub variant: String,
    /// Changes when the task would give other results for the same request, and only then.
    pub hash: String,
    pub inputs: Vec<Port>,
    pub settings: Vec<SettingSpec>,
    pub outputs: Vec<Port>,
    /// The targets it can run on, its default first. Empty: all of the add-on's.
    #[serde(skip_serializing_if = "is_default")]
    pub targets: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<Unavailable>,
}

/// A place where jobs run: this machine, another one, a farm. An application knows its name and
/// never its address, which is in the add-on's own configuration.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Target {
    /// As a task's id. Scenes keep it.
    pub id: String,
    pub label: String,
    /// The kind of engine it is. Two that may give different pictures for the same request have
    /// different ones: it is in every key.
    pub backend: String,
    /// The inputs leave the studio.
    #[serde(skip_serializing_if = "is_default")]
    pub sends_outside: bool,
    /// For one that sends outside: a person has allowed it, in the add-on's own panel. Without it
    /// the target is unavailable, whatever else is said. No message can set it.
    #[serde(skip_serializing_if = "is_default")]
    pub allowed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<Unavailable>,
}

impl Target {
    pub fn new(id: &str, label: &str, backend: &str) -> Target {
        Target {
            id: id.into(),
            label: label.into(),
            backend: backend.into(),
            ..Default::default()
        }
    }

    /// The inputs leave the studio. `allowed`: a person has said so in the add-on's panel.
    pub fn sends_outside(mut self, allowed: bool) -> Target {
        self.sends_outside = true;
        self.allowed = allowed;
        self
    }

    pub fn unavailable(mut self, reason: impl Into<Message>, fix: impl Into<Message>, person: bool) -> Target {
        self.unavailable = Some(Unavailable {
            reason: reason.into(),
            fix: fix.into(),
            person,
        });
        self
    }
}

/// What an add-on can do, and where: all an application needs to check a request and to know its
/// result's key.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Listing {
    pub tasks: Vec<Task>,
    /// The first is the default. Empty: the add-on runs its jobs in one place and does not say more.
    #[serde(skip_serializing_if = "is_default")]
    pub targets: Vec<Target>,
}

impl Listing {
    pub fn task(&self, id: &str) -> Result<&Task, Fault> {
        self.tasks.iter().find(|t| t.id == id).ok_or_else(|| {
            let fix = format!("its tasks: {}", names(self.tasks.iter().map(|t| &t.id)));
            Fault::new(Code::UnknownTask, format!("the add-on has no task \"{id}\""), fix)
        })
    }

    /// The target of a job: the one it names, or its task's default. None when the add-on lists
    /// no target. One that is not there is an error: no other takes its place.
    pub fn target(&self, task: &Task, name: &str) -> Result<Option<&Target>, Fault> {
        let default = task.targets.first().or(self.targets.first().map(|t| &t.id));
        let wanted = match (name, default) {
            ("", None) => return Ok(None),
            ("", Some(id)) => id,
            (name, _) => name,
        };
        let fits = |t: &&Target| task.targets.is_empty() || task.targets.contains(&t.id);
        let found = self.targets.iter().filter(fits).find(|t| t.id == wanted);
        found.map(Some).ok_or_else(|| {
            let has = names(self.targets.iter().filter(fits).map(|t| &t.id));
            let why = format!("the target \"{wanted}\" is not set up on this machine for the task \"{}\"", task.id);
            let fix = format!("set it up in the add-on's panel, or name one of these: {has}");
            Fault::new(Code::UnknownTarget, why, fix)
        })
    }

    /// Why a request cannot run now, when it is its task or its target that cannot. Its result
    /// may be there all the same.
    pub fn refusal(&self, request: &Request) -> Option<Fault> {
        let find = || {
            let task = self.task(&request.task)?;
            Ok((task, self.target(task, &request.target)?))
        };
        let (task, target) = match find() {
            Ok(found) => found,
            Err(fault) => return Some(fault),
        };
        let u = task.unavailable.as_ref().or(target.and_then(|t| t.unavailable.as_ref()))?;
        Some(Fault::new(Code::Unavailable, u.reason.clone(), u.fix.clone()))
    }

    /// The listing both sides go by: what is not described as it should cannot run, nor what sends
    /// pictures outside with nobody's leave, and no text names an address.
    #[cfg_attr(not(any(feature = "host", feature = "program")), allow(dead_code))]
    pub(crate) fn settled(&self) -> Listing {
        let mut l = without_addresses_in(self);
        let wrong = |why: String| format!("the add-on does not describe it as it should: {why}");
        let mut taken: Vec<String> = Vec::new();
        for t in &mut l.targets {
            let mut check = gear_addon::paths::check_name(&t.id, "a target's id");
            if t.backend.is_empty() {
                check = Err("it does not say its backend".into());
            }
            if taken.contains(&t.id) {
                check = Err(format!("\"{}\" is there twice", t.id));
            }
            taken.push(t.id.clone());
            if let Err(why) = check {
                *t = std::mem::take(t).unavailable(wrong(why), "", false);
            } else if t.sends_outside && !t.allowed && t.unavailable.is_none() {
                let reason = Message::new(
                    "outside",
                    "{target} sends the pictures outside, and nobody has allowed it here",
                    json!({ "target": t.label }),
                );
                *t = std::mem::take(t).unavailable(reason, "a person allows it in the add-on's panel", true);
            }
        }
        for t in &mut l.tasks {
            if let Err(why) = t.check() {
                *t = std::mem::take(t).unavailable(wrong(why), "", false);
            }
        }
        l
    }
}

fn names<'a>(ids: impl Iterator<Item = &'a String>) -> String {
    let ids: Vec<&str> = ids.map(String::as_str).collect();
    match ids.is_empty() {
        true => "none".into(),
        false => ids.join(", "),
    }
}

impl Task {
    /// `definition`: what its results depend on beside the request. For a task written in the
    /// program, a number raised when its results change; for one read from a file, that file's
    /// bytes. The version of the program is not in it: an update keeps the results made before.
    pub fn new(id: &str, name: &str, definition: impl AsRef<[u8]>) -> Task {
        let definition = gear_addon::sha256(definition.as_ref());
        Task {
            id: id.into(),
            name: name.into(),
            hash: digest(&json!(["gear-task-1", id, definition])),
            ..Default::default()
        }
    }

    pub fn about(mut self, description: &str) -> Task {
        self.description = description.into();
        self
    }

    pub fn group(mut self, group: &str) -> Task {
        self.group = group.into();
        self
    }

    pub fn variant(mut self, family: &str, variant: &str) -> Task {
        self.family = family.into();
        self.variant = variant.into();
        self
    }

    pub fn input(mut self, port: Port) -> Task {
        self.inputs.push(port);
        self
    }

    pub fn setting(mut self, setting: SettingSpec) -> Task {
        self.settings.push(setting);
        self
    }

    pub fn output(mut self, port: Port) -> Task {
        self.outputs.push(port);
        self
    }

    /// The targets it can run on, its default first.
    pub fn on(mut self, targets: &[&str]) -> Task {
        self.targets = targets.iter().map(|t| t.to_string()).collect();
        self
    }

    pub fn unavailable(mut self, reason: impl Into<Message>, fix: impl Into<Message>, person: bool) -> Task {
        self.unavailable = Some(Unavailable {
            reason: reason.into(),
            fix: fix.into(),
            person,
        });
        self
    }

    pub fn takes(&self, kind: Kind) -> bool {
        self.inputs.iter().any(|p| p.kind == kind)
    }

    pub fn gives(&self, kind: Kind) -> bool {
        self.outputs.iter().any(|p| p.kind == kind)
    }

    /// What is wrong in the description itself.
    pub fn check(&self) -> Result<(), String> {
        gear_addon::paths::check_name(&self.id, "a task's id")?;
        if self.hash.is_empty() {
            return Err("it has no hash".into());
        }
        if self.outputs.is_empty() {
            return Err("it gives nothing".into());
        }
        // inputs and settings share the names of a request's fingerprints
        let mut taken = vec![OCIO];
        for id in self.inputs.iter().map(|p| &p.id).chain(self.settings.iter().map(|s| &s.id)) {
            if id.is_empty() || id.len() > 200 || id.chars().any(char::is_control) || taken.contains(&id.as_str()) {
                return Err(format!("\"{id}\" is not the id of an input or a setting, or is used twice"));
            }
            taken.push(id);
        }
        for p in &self.outputs {
            gear_addon::paths::check_name(&p.id, "an output's id")?;
            let picture = matches!(p.kind, Kind::Picture | Kind::Clip);
            if picture && !p.formats.is_empty() && !p.formats.iter().any(|f| f == "exr") {
                return Err(format!("the output \"{}\" does not come as exr", p.id));
            }
        }
        if let Some(p) = self.inputs.iter().chain(&self.outputs).find(|p| p.kind == Kind::Clip && !p.range) {
            return Err(format!("\"{}\" is a clip and not over a range", p.id));
        }
        for s in &self.settings {
            s.settle(None).map_err(|e| format!("its default does not fit: {e}"))?;
            if let Some([a, b]) = s.slider {
                let inside = |v: f64| s.min.is_none_or(|m| v >= m) && s.max.is_none_or(|m| v <= m);
                if !(a < b && inside(a) && inside(b)) {
                    return Err(format!("the slider of \"{}\" is not inside its limits", s.id));
                }
            }
        }
        Ok(())
    }
}

/// A sentence for the user, which an application can say in its own language: `id` names the
/// sentence, `values` what changes in it, and `text` is the whole sentence in English.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Message {
    /// Empty: a sentence with no translation.
    #[serde(skip_serializing_if = "is_default")]
    pub id: String,
    pub text: String,
    #[serde(skip_serializing_if = "Map::is_empty")]
    pub values: Map<String, Value>,
}

impl Message {
    /// `Message::new("frame", "Frame {frame} of {of}", json!({ "frame": 3, "of": 9 }))`.
    pub fn new(id: &str, template: &str, values: Value) -> Message {
        let values = match values {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        let mut text = template.to_string();
        for (name, v) in &values {
            let v = v.as_str().map_or_else(|| v.to_string(), str::to_string);
            text = text.replace(&format!("{{{name}}}"), &v);
        }
        Message { id: id.into(), text, values }
    }
}

impl From<&str> for Message {
    fn from(text: &str) -> Message {
        Message::from(text.to_string())
    }
}

impl From<String> for Message {
    fn from(text: String) -> Message {
        Message { text, ..Default::default() }
    }
}

impl std::fmt::Display for Message {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

/// What kind of failure it is, for a program to act on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Code {
    /// The work itself failed.
    #[default]
    Failed,
    /// No task has this id.
    UnknownTask,
    /// The target it names is not one of this machine's.
    UnknownTarget,
    /// The task, or the backend it runs on, is not the one that was listed: ask for the list
    /// again.
    TaskChanged,
    Unavailable,
    BadSetting,
    BadInput,
    /// The folder asked for holds something else, or cannot be written.
    BadFolder,
    /// The program gave something else than what it says it gives.
    BadOutput,
    /// The program ended, or was stopped, before the job did.
    Crashed,
    /// Not a failure: how a task that was asked to stop leaves its work. The job then ends as
    /// [`End::Cancelled`].
    Cancelled,
    #[serde(other)]
    Other,
}

/// A failure, said plainly, with what to do about it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Fault {
    pub code: Code,
    pub message: Message,
    /// Boxed, for a result that may be a fault to stay small.
    #[serde(skip_serializing_if = "is_default")]
    pub fix: Box<Message>,
}

impl Fault {
    pub fn new(code: Code, message: impl Into<Message>, fix: impl Into<Message>) -> Fault {
        Fault {
            code,
            message: message.into(),
            fix: Box::new(fix.into()),
        }
    }

    /// What a task answers when it was asked to stop.
    pub fn cancelled() -> Fault {
        Fault::new(Code::Cancelled, "cancelled", "")
    }

    /// The same failure, with what to do about it.
    pub fn fix(mut self, fix: impl Into<Message>) -> Fault {
        *self.fix = fix.into();
        self
    }
}

impl From<String> for Fault {
    fn from(why: String) -> Fault {
        Fault::new(Code::Failed, why, "")
    }
}

impl From<&str> for Fault {
    fn from(why: &str) -> Fault {
        Fault::from(why.to_string())
    }
}

impl From<Message> for Fault {
    fn from(why: Message) -> Fault {
        Fault::new(Code::Failed, why, "")
    }
}

impl From<std::io::Error> for Fault {
    fn from(e: std::io::Error) -> Fault {
        Fault::from(e.to_string())
    }
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)?;
        if !self.fix.text.is_empty() {
            write!(f, " ({})", self.fix)?;
        }
        Ok(())
    }
}

impl std::error::Error for Fault {}

/// A picture, a clip, a sound, a mesh or a text, given to a task or made by it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Media {
    /// A file. Over a range, the last run of `#` in its name stands for the frame's number
    /// (`plate.####.exr`). An input's path is absolute; an output's is in the result's folder,
    /// with `/` between folders.
    #[serde(skip_serializing_if = "is_default")]
    pub path: String,
    /// The first and last frame, both included. Both or neither.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last: Option<i32>,
    /// Frames per second.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// The colour space of the file's values: `acescg`, `acescct`, `srgb`, `rec709`,
    /// `linear-srgb`, `raw` (not a colour), or a name of the request's OCIO config.
    #[serde(skip_serializing_if = "is_default")]
    pub space: String,
    pub pixel_aspect: f64,
    /// For the kind text: the words.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Of a result: the size of its files, all together.
    #[serde(skip_serializing_if = "is_default")]
    pub bytes: u64,
}

impl Default for Media {
    fn default() -> Media {
        Media {
            path: String::new(),
            first: None,
            last: None,
            rate: None,
            width: None,
            height: None,
            space: String::new(),
            pixel_aspect: 1.0,
            text: None,
            bytes: 0,
        }
    }
}

impl Media {
    pub fn file(path: impl Into<String>) -> Media {
        Media {
            path: path.into(),
            ..Default::default()
        }
    }

    pub fn frames(pattern: impl Into<String>, first: i32, last: i32) -> Media {
        Media {
            first: Some(first),
            last: Some(last),
            ..Media::file(pattern)
        }
    }

    pub fn words(text: impl Into<String>) -> Media {
        Media {
            text: Some(text.into()),
            ..Default::default()
        }
    }

    pub fn space(mut self, space: &str) -> Media {
        self.space = space.into();
        self
    }

    pub fn rate(mut self, rate: f64) -> Media {
        self.rate = Some(rate);
        self
    }

    pub fn size(mut self, width: u32, height: u32) -> Media {
        self.width = Some(width);
        self.height = Some(height);
        self
    }

    /// How many pictures: 1 without a range.
    pub fn count(&self) -> usize {
        match (self.first, self.last) {
            (Some(a), Some(b)) => (b as i64 - a as i64 + 1).max(0) as usize,
            _ => 1,
        }
    }

    /// Its files in order, each with its frame's number (0 for a single file). A text has none.
    pub fn paths(&self) -> impl Iterator<Item = (i32, String)> + '_ {
        let (range, over_range) = match (self.first, self.last) {
            (Some(a), Some(b)) => (a..=b, true),
            _ => (0..=0, false),
        };
        range.filter(|_| !self.path.is_empty()).map(move |n| {
            let path = if over_range { frame_path(&self.path, n) } else { self.path.clone() };
            (n, path)
        })
    }
}

/// The file of a frame: the last run of `#` in the name replaced by the number, with zeros in
/// front up to as many digits. A name without `#` stays as it is.
pub fn frame_path(pattern: &str, frame: i32) -> String {
    let Some((start, end)) = hashes(pattern) else {
        return pattern.to_string();
    };
    let digits = end - start;
    let sign = if frame < 0 { "-" } else { "" };
    format!("{}{sign}{:0digits$}{}", &pattern[..start], frame.unsigned_abs(), &pattern[end..])
}

/// Where the last run of `#` of a path's file name starts and ends.
pub fn hashes(pattern: &str) -> Option<(usize, usize)> {
    let name_at = pattern.rfind(['/', '\\']).map_or(0, |i| i + 1);
    let end = name_at + pattern[name_at..].rfind('#')? + 1;
    let start = name_at + pattern[name_at..end].trim_end_matches('#').len();
    Some((start, end))
}

/// A task to run, with everything its result depends on.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Request {
    pub task: String,
    /// The task's hash when it was listed. Empty: whatever it is now.
    #[serde(skip_serializing_if = "is_default")]
    pub hash: String,
    /// The target to run on, by its name. Empty: the default.
    #[serde(skip_serializing_if = "is_default")]
    pub target: String,
    /// The backend of that target when it was listed. Empty: whatever it is now.
    #[serde(skip_serializing_if = "is_default")]
    pub backend: String,
    pub inputs: BTreeMap<String, Media>,
    /// One value each: an animated setting is settled to one before the job. A choice's value
    /// is the option's text.
    pub settings: BTreeMap<String, Value>,
    /// The format wanted for an output. The others come in the first one the task lists.
    #[serde(skip_serializing_if = "is_default")]
    pub formats: BTreeMap<String, String>,
    /// An OCIO config, for the spaces that are its own.
    #[serde(skip_serializing_if = "is_default")]
    pub ocio: String,
    /// What stands for the content of each file in the result's key: a text that changes when
    /// the content does, however the application knows it. By input, by setting of the kind
    /// `file`, and `ocio`. The ones left out are made from the files, which are read whole.
    #[serde(skip_serializing_if = "is_default")]
    pub fingerprints: BTreeMap<String, String>,
}

fn listed<'a>(names: impl Iterator<Item = &'a String>) -> String {
    let names: Vec<&str> = names.map(String::as_str).collect();
    if names.is_empty() {
        "it has none".into()
    } else {
        format!("it has {}", names.join(", "))
    }
}

/// Settles a request against what the add-on listed. Fills in defaults, drops extras at their
/// defaults and refuses what does not fit. Reads no file. What cannot run now passes: see
/// [`Listing::refusal`].
pub fn check(listing: &Listing, request: &Request) -> Result<Request, Fault> {
    settle(listing, request, false)
}

/// The same, for a result made before or elsewhere: the hash and the backend the request names
/// stand, whatever the task and its target are here, and the target need not be set up here.
/// What runs is settled by [`check`].
pub fn check_as_asked(listing: &Listing, request: &Request) -> Result<Request, Fault> {
    settle(listing, request, true)
}

fn settle(listing: &Listing, request: &Request, as_asked: bool) -> Result<Request, Fault> {
    let task = listing.task(&request.task)?;
    let mut out = request.clone();
    if as_asked && !request.hash.is_empty() {
        out.hash = request.hash.clone();
    } else if !request.hash.is_empty() && request.hash != task.hash {
        return Err(Fault::new(
            Code::TaskChanged,
            format!("the task \"{}\" changed since it was listed", task.id),
            "read the list again, then run it",
        ));
    } else {
        out.hash = task.hash.clone();
    }
    if !(as_asked && !request.backend.is_empty()) {
        out.backend = listing.target(task, &request.target)?.map_or(String::new(), |t| t.backend.clone());
        if !request.backend.is_empty() && request.backend != out.backend {
            let why = format!("the task \"{}\" would now run on another backend, {}", task.id, out.backend);
            return Err(Fault::new(Code::TaskChanged, why, "read the list again, then run it"));
        }
    }

    let bad = |why: String| Fault::new(Code::BadSetting, why, "");
    if let Some(id) = request.settings.keys().find(|id| !task.settings.iter().any(|s| s.id == **id)) {
        let has = listed(task.settings.iter().map(|s| &s.id));
        return Err(bad(format!("the task \"{}\" has no setting \"{id}\"; {has}", task.id)));
    }
    for s in &task.settings {
        let given = request.settings.get(&s.id);
        if s.extra && given.is_none() {
            continue;
        }
        let value = s.settle(given).map_err(bad)?;
        if s.extra && value == s.settle(None).map_err(bad)? {
            out.settings.remove(&s.id);
        } else {
            out.settings.insert(s.id.clone(), value);
        }
    }

    let bad = |why: String| Fault::new(Code::BadInput, why, "");
    if let Some(id) = request.inputs.keys().find(|id| !task.inputs.iter().any(|p| p.id == **id)) {
        let has = listed(task.inputs.iter().map(|p| &p.id));
        return Err(bad(format!("the task \"{}\" has no input \"{id}\"; {has}", task.id)));
    }
    for p in &task.inputs {
        match request.inputs.get(&p.id) {
            Some(m) => {
                if !p.space.is_empty() && m.space != p.space {
                    let got = if m.space.is_empty() { "none" } else { &m.space };
                    return Err(bad(format!("input \"{}\" takes colour space {}, received {got}", p.id, p.space)));
                }
                let printed = request.fingerprints.contains_key(&p.id);
                check_media(p, m, printed).map_err(|e| bad(format!("input \"{}\": {e}", p.id)))?
            }
            None if p.optional => {}
            None => return Err(bad(format!("the input \"{}\" ({}, a {}) is missing", p.id, p.name, p.kind.as_str()))),
        }
    }
    for (id, format) in &request.formats {
        let Some(p) = task.outputs.iter().find(|p| p.id == *id) else {
            let has = listed(task.outputs.iter().map(|p| &p.id));
            return Err(bad(format!("the task \"{}\" has no output \"{id}\"; {has}", task.id)));
        };
        if !p.formats.contains(format) {
            return Err(bad(format!(
                "the output \"{id}\" does not come as {format}; it comes as {}",
                p.formats.join(", ")
            )));
        }
    }
    Ok(out)
}

/// Whether a media is what a port says. `printed`: an input whose fingerprint is given may name
/// no file yet: the application writes it once the job knows it must run ([`Options::prepare`]).
///
/// [`Options::prepare`]: crate::runs::Options::prepare
fn check_media(p: &Port, m: &Media, printed: bool) -> Result<(), String> {
    if p.kind == Kind::Text {
        return match &m.text {
            Some(_) if m.path.is_empty() => Ok(()),
            _ => Err("it is a text: give the words, not a file".into()),
        };
    }
    if (m.path.is_empty() && !printed) || m.text.is_some() {
        return Err("it names no file".into());
    }
    match (p.range, m.first, m.last) {
        (true, Some(a), Some(b)) if a <= b => {
            if a != b && !m.path.is_empty() && hashes(&m.path).is_none() {
                return Err("the name of a clip's files has #### where the frame's number goes".into());
            }
        }
        (true, _, _) => return Err("it is one file per frame: give the first and the last frame".into()),
        (false, None, None) => {}
        (false, _, _) => return Err("it is one file, not a range of frames".into()),
    }
    let name = m.path.rsplit(['/', '\\']).next().unwrap_or("");
    let ending = name.rsplit_once('.').map_or("", |n| n.1);
    if !m.path.is_empty() && !p.formats.is_empty() && !p.formats.iter().any(|f| f.eq_ignore_ascii_case(ending)) {
        return Err(format!("its files are of the format \"{ending}\", not {}", p.formats.join(" or ")));
    }
    if matches!(p.kind, Kind::Picture | Kind::Clip) && m.space.is_empty() {
        return Err("it does not say its colour space (acescg, srgb...)".into());
    }
    if !(m.pixel_aspect.is_finite() && m.pixel_aspect > 0.0) || m.rate.is_some_and(|r| !(r.is_finite() && r > 0.0)) {
        return Err("its pixel aspect and its rate are numbers above 0".into());
    }
    Ok(())
}

/// Makes the fingerprints a settled request has not got, from the files' bytes. `go` is asked
/// before each file; false stops it.
pub fn fingerprint(task: &Task, request: &mut Request, go: &dyn Fn() -> bool) -> Result<(), Fault> {
    let mut files: Vec<(String, Vec<String>)> = Vec::new();
    for (id, m) in &request.inputs {
        files.push((id.clone(), m.paths().map(|p| p.1).collect()));
    }
    for s in task.settings.iter().filter(|s| s.kind == "file") {
        if let Some(path) = request.settings.get(&s.id).and_then(Value::as_str).filter(|p| !p.is_empty()) {
            files.push((s.id.clone(), vec![path.to_string()]));
        }
    }
    if !request.ocio.is_empty() {
        files.push((OCIO.into(), vec![request.ocio.clone()]));
    }
    for (id, paths) in files {
        if paths.is_empty() || request.fingerprints.contains_key(&id) {
            continue;
        }
        let mut all = String::new();
        for path in &paths {
            if !go() {
                return Err(Fault::cancelled());
            }
            let (sum, _) = gear_addon::sha256_file(Path::new(path)).map_err(|e| Fault::new(Code::BadInput, format!("\"{id}\": {e}"), ""))?;
            all += &sum;
        }
        let print = if paths.len() == 1 { all } else { gear_addon::sha256(all.as_bytes()) };
        request.fingerprints.insert(id, print);
    }
    Ok(())
}

/// The name of a request's result, from what the add-on listed: 32 hexadecimal digits, the same on every machine, and
/// different as soon as anything the result depends on is. `addon` is the add-on's id; the
/// request is settled ([`check`]) here. Reads no file: a file without a fingerprint is refused
/// ([`fingerprint`] makes them). docs/JOBS.md says how to compute it in another language.
pub fn key(addon: &str, listing: &Listing, request: &Request) -> Result<String, Fault> {
    key_of(addon, listing, &check(listing, request)?)
}

/// The key of a result made as the request was asked ([`check_as_asked`]): the one to look for
/// in a folder when this machine could not run it the same way.
pub fn key_as_asked(addon: &str, listing: &Listing, request: &Request) -> Result<String, Fault> {
    key_of(addon, listing, &check_as_asked(listing, request)?)
}

fn key_of(addon: &str, listing: &Listing, request: &Request) -> Result<String, Fault> {
    let task = listing.task(&request.task)?;
    let print = |id: &str| {
        let known = request.fingerprints.get(id).map(|p| Value::from(p.as_str()));
        known.ok_or_else(|| Fault::new(Code::BadInput, format!("\"{id}\" has no fingerprint"), ""))
    };
    let mut inputs = Map::new();
    for (id, m) in &request.inputs {
        let content = match &m.text {
            Some(text) => json!({ "text": text }),
            None => json!({
                "content": print(id)?,
                "first": m.first,
                "last": m.last,
                "rate": m.rate,
                "space": m.space,
                "pixel_aspect": m.pixel_aspect,
            }),
        };
        inputs.insert(id.clone(), content);
    }
    let mut settings = Map::new();
    for (id, v) in &request.settings {
        let is_file = v.as_str() != Some("") && task.settings.iter().any(|s| s.id == *id && s.kind == "file");
        settings.insert(id.clone(), if is_file { print(id)? } else { v.clone() });
    }
    let ocio = if request.ocio.is_empty() { Value::Null } else { print(OCIO)? };
    Ok(digest(&json!({
        "gear-job": 1,
        "addon": addon,
        "task": task.id,
        "hash": request.hash,
        "backend": request.backend,
        "target": (!request.target.is_empty()).then_some(&request.target),
        "inputs": inputs,
        "settings": settings,
        "formats": request.formats,
        "ocio": ocio,
    })))
}

/// 32 hexadecimal digits for a value, whatever the order of its keys and the way its numbers
/// are written: the start of the sha256 of its bytes as [`plain`] writes them.
fn digest(v: &Value) -> String {
    let mut bytes = Vec::new();
    plain(v, &mut bytes);
    let mut sum = gear_addon::sha256(&bytes);
    sum.truncate(32);
    sum
}

/// `n`, `t`, `f`; `i<whole number>;`; `d<the 16 hexadecimal digits of the f64>;`;
/// `s<bytes>:<text>`; `a<count>:<items>`; `o<count>:<key><value>...` with the keys in order.
fn plain(v: &Value, out: &mut Vec<u8>) {
    let text = |s: &str, out: &mut Vec<u8>| out.extend(format!("s{}:{s}", s.len()).as_bytes());
    match v {
        Value::Null => out.push(b'n'),
        Value::Bool(b) => out.push(if *b { b't' } else { b'f' }),
        Value::Number(n) => {
            let f = n.as_f64().unwrap_or(0.0);
            let whole = n.as_i64().or_else(|| (f.fract() == 0.0 && f.abs() < 9.0e15).then_some(f as i64));
            let written = match whole {
                Some(i) => format!("i{i};"),
                None => format!("d{:016x};", f.to_bits()),
            };
            out.extend(written.as_bytes());
        }
        Value::String(s) => text(s, out),
        Value::Array(a) => {
            out.extend(format!("a{}:", a.len()).as_bytes());
            a.iter().for_each(|v| plain(v, out));
        }
        Value::Object(m) => {
            // sorted here: the map keeps another order when some crate of the application asks serde_json to
            let sorted: BTreeMap<&String, &Value> = m.iter().collect();
            out.extend(format!("o{}:", sorted.len()).as_bytes());
            for (k, v) in sorted {
                text(k, out);
                plain(v, out);
            }
        }
    }
}

/// What a job is doing. An application shows it in its own words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// For its turn: another job, a queue.
    Waiting,
    #[default]
    Preparing,
    Sending,
    Running,
    Receiving,
    Writing,
    /// Asked to stop, and not stopped yet: up to a step of the work later.
    Cancelling,
}

/// How far a job is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Progress {
    pub stage: Stage,
    /// Of this stage, in whatever it counts. A total of 0: not known.
    #[serde(skip_serializing_if = "is_default")]
    pub done: u64,
    #[serde(skip_serializing_if = "is_default")]
    pub total: u64,
    /// Of the whole job, from 0 to 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fraction: Option<f64>,
    /// Seconds left.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eta: Option<f64>,
    #[serde(skip_serializing_if = "is_default")]
    pub message: Message,
    /// A picture of the work so far (png or jpeg), whole when it is named. From the program: a
    /// path in the job's `temp` folder. To the application: absolute, there until the job ends.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
}

/// What a task gives when it is done.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Outcome {
    pub outputs: BTreeMap<String, Media>,
    /// The settings whose value was not the one asked: the seed drawn, one changed by a retry.
    /// The settings asked, with these over them, make the same result again.
    #[serde(skip_serializing_if = "is_default")]
    pub used: BTreeMap<String, Value>,
    #[serde(skip_serializing_if = "is_default")]
    pub warnings: Vec<Message>,
    /// Seconds, by step.
    #[serde(skip_serializing_if = "is_default")]
    pub times: BTreeMap<String, f64>,
    /// Anything else worth keeping: the model, the bytes sent. Never an address or a secret.
    #[serde(skip_serializing_if = "Map::is_empty")]
    pub meta: Map<String, Value>,
}

/// How the program says a job ended.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum End {
    Done { outcome: Outcome },
    Failed { fault: Fault },
    Cancelled,
}

/// `job.json`: what a result is and what made it. It names no path of the machine it was made
/// on, no machine and no address, so a result can be handed on.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Record {
    pub record: u32,
    pub key: String,
    /// Tells this making of the result from any other: two results of one key differ by it.
    #[serde(skip_serializing_if = "is_default")]
    pub run: String,
    pub addon: String,
    pub addon_version: String,
    pub task: String,
    pub hash: String,
    /// What it ran on, and the target when the request named one.
    #[serde(skip_serializing_if = "is_default")]
    pub backend: String,
    #[serde(skip_serializing_if = "is_default")]
    pub target: String,
    /// Without their paths.
    pub inputs: BTreeMap<String, Media>,
    /// As they were asked, settled. A file is its name alone.
    pub settings: BTreeMap<String, Value>,
    #[serde(skip_serializing_if = "is_default")]
    pub formats: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "is_default")]
    pub fingerprints: BTreeMap<String, String>,
    #[serde(flatten)]
    pub outcome: Outcome,
    /// Seconds since 1970, and how long it took in all.
    pub started: u64,
    pub seconds: f64,
    /// The application that asked, and what it wanted kept with the result.
    pub app: String,
    #[serde(skip_serializing_if = "Value::is_null")]
    pub note: Value,
}

impl Record {
    /// The result in a folder: an error when there is none, or when a file of it is missing or
    /// has another size. It looks at every file; an application that asks at each frame keeps
    /// the answer.
    pub fn open(folder: &Path) -> Result<Record, String> {
        let path = folder.join(RECORD_FILE);
        let text = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let r: Record = serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if r.record != RECORD {
            return Err(format!("{}: a record of version {}; this one reads {RECORD}", path.display(), r.record));
        }
        for (id, m) in &r.outcome.outputs {
            let bytes = measure(folder, m).map_err(|e| format!("the output \"{id}\": {e}"))?;
            if bytes != m.bytes {
                return Err(format!("the output \"{id}\" has {bytes} bytes, not the {} it was made with", m.bytes));
            }
        }
        Ok(r)
    }

    /// The file of an output; over a range, of that frame.
    pub fn file(&self, folder: &Path, output: &str, frame: i32) -> Option<PathBuf> {
        let m = self.outcome.outputs.get(output).filter(|m| !m.path.is_empty())?;
        let path = if m.first.is_some() { frame_path(&m.path, frame) } else { m.path.clone() };
        Some(folder.join(path))
    }
}

/// The size of an output's files, each of which must be there, inside the folder and not empty.
fn measure(folder: &Path, m: &Media) -> Result<u64, String> {
    let mut bytes = 0;
    for (_, path) in m.paths() {
        gear_addon::paths::check_relative(&path)?;
        let size = std::fs::metadata(folder.join(&path)).map_err(|e| format!("{path}: {e}"))?;
        if !size.is_file() || size.len() == 0 {
            return Err(format!("{path} is empty"));
        }
        bytes += size.len();
    }
    Ok(bytes)
}

/// Whether an outcome is what its task gives. Fills in the sizes, and takes out what a result
/// must not say.
#[cfg_attr(not(feature = "host"), allow(dead_code))]
pub(crate) fn check_outcome(task: &Task, request: &Request, folder: &Path, outcome: &mut Outcome) -> Result<(), String> {
    let first = task.inputs.iter().filter(|p| matches!(p.kind, Kind::Picture | Kind::Clip));
    let input_space = first.filter_map(|p| request.inputs.get(&p.id)).map(|m| m.space.as_str()).next();
    if let Some(id) = outcome.outputs.keys().find(|id| !task.outputs.iter().any(|p| p.id == **id)) {
        return Err(format!("it gave \"{id}\", which is not one of its outputs"));
    }
    for p in &task.outputs {
        match outcome.outputs.get_mut(&p.id) {
            Some(m) => {
                let say = |e| format!("the output \"{}\": {e}", p.id);
                check_media(p, m, false).map_err(say)?;
                let wanted = match p.space.as_str() {
                    "" => input_space.unwrap_or(""),
                    space => space,
                };
                if matches!(p.kind, Kind::Picture | Kind::Clip) && !wanted.is_empty() && m.space != wanted {
                    return Err(say(format!("it comes in {}, not {wanted}", m.space)));
                }
                m.bytes = measure(folder, m).map_err(say)?;
            }
            None if p.optional => {}
            None => return Err(format!("it did not give the output \"{}\"", p.id)),
        }
    }
    for w in &mut outcome.warnings {
        w.text = without_addresses(&w.text);
        w.values.values_mut().for_each(hide_addresses);
    }
    outcome.meta.values_mut().chain(outcome.used.values_mut()).for_each(hide_addresses);
    Ok(())
}

fn hide_addresses(v: &mut Value) {
    match v {
        Value::String(s) => *s = without_addresses(s),
        Value::Array(a) => a.iter_mut().for_each(hide_addresses),
        Value::Object(m) => m.values_mut().for_each(hide_addresses),
        _ => {}
    }
}

/// The same value, no text of it naming an address.
#[cfg_attr(not(any(feature = "host", feature = "program")), allow(dead_code))]
pub(crate) fn without_addresses_in<T: Serialize + serde::de::DeserializeOwned + Clone>(v: &T) -> T {
    let Ok(mut value) = serde_json::to_value(v) else {
        return v.clone();
    };
    hide_addresses(&mut value);
    serde_json::from_value(value).unwrap_or_else(|_| v.clone())
}

/// A text with `(address)` in place of anything written `scheme://...`, of an IP address and of
/// `localhost`, with their port.
pub(crate) fn without_addresses(text: &str) -> String {
    let quotes = |c: char| c.is_whitespace() || "\"'<>),;".contains(c);
    let mut out = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        let end = rest.find(|c| quotes(c) || c == '(' || c == '=').unwrap_or(rest.len());
        let word = &rest[..end];
        if let Some(at) = word.find("://") {
            out += word[..at].trim_end_matches(|c: char| c.is_ascii_alphanumeric() || "+.-".contains(c));
            out += "(address)";
            // an address goes on past the signs of its query
            rest = &rest[rest.find(quotes).unwrap_or(rest.len())..];
            continue;
        }
        let bare = word.trim_end_matches(['.', ':', '!', '?']);
        let ip = bare.len() > 2 && (bare.parse::<std::net::IpAddr>().is_ok() || bare.parse::<std::net::SocketAddr>().is_ok());
        if ip || bare.split(':').next().is_some_and(|h| h.eq_ignore_ascii_case("localhost")) {
            out += "(address)";
            out += &word[bare.len()..];
        } else {
            out += word;
        }
        let sign = rest[end..].chars().next().map_or(0, char::len_utf8);
        out += &rest[end..end + sign];
        rest = &rest[end + sign..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task() -> Task {
        Task::new("relight", "Relight", "1")
            .input(Port::new(Kind::Clip, "plate", "Plate", &["npy", "exr"]))
            .input(Port::new(Kind::Mask, "matte", "Matte", &["exr"]).optional())
            .input(Port::new(Kind::Text, "prompt", "Prompt", &[]).optional())
            .setting(SettingSpec::number("strength", "Strength", 1.0, 0.0, 2.0))
            .setting(SettingSpec::file("look", "Look", &["cube"]))
            .setting(SettingSpec::integer("12.steps", "Steps", 8, 1, 50).extra())
            .output(Port::new(Kind::Clip, "result", "Result", &["exr"]))
    }

    fn listing() -> Listing {
        Listing {
            tasks: vec![task()],
            targets: vec![Target::new("here", "This computer", "one"), Target::new("farm", "The farm", "two")],
        }
    }

    fn request() -> Request {
        let plate = Media::frames("/shot/plate.####.exr", 1001, 1010).space("acescg").rate(24.0);
        Request {
            task: "relight".into(),
            inputs: [("plate".to_string(), plate)].into(),
            fingerprints: [("plate".to_string(), "p1".to_string())].into(),
            ..Default::default()
        }
    }

    /// What an application keeps with a node, to know its result's key with no program running:
    /// the listing cut to the node's task and its target, as JSON.
    #[test]
    fn a_listing_cut_to_one_task_and_target_and_kept_gives_the_same_key() {
        let mut whole = listing();
        whole
            .tasks
            .push(Task::new("other", "Other", "1").output(Port::new(Kind::Mesh, "m", "M", &["obj"])));
        for target in ["", "farm"] {
            let asked = Request {
                target: target.into(),
                ..request()
            };
            let settled = check(&whole, &asked).unwrap();
            let task = whole.task("relight").unwrap().clone();
            let used = whole.target(&task, target).unwrap().unwrap().clone();
            let kept = Listing {
                tasks: vec![task],
                targets: vec![used],
            };
            let kept: Listing = serde_json::from_str(&serde_json::to_string(&kept).unwrap()).unwrap();
            assert_eq!(key("x", &kept, &asked).unwrap(), key("x", &whole, &asked).unwrap());
            // with the hash and backend kept too, the key holds wherever the target is missing
            let elsewhere = Listing { targets: vec![], ..kept };
            assert_eq!(key_as_asked("x", &elsewhere, &settled).unwrap(), key("x", &whole, &asked).unwrap());
        }
        // a path is not in the key: given the fingerprint, none is needed
        let mut bare = request();
        bare.inputs.get_mut("plate").unwrap().path.clear();
        assert_eq!(key("x", &listing(), &bare).unwrap(), key("x", &listing(), &request()).unwrap());
    }

    #[test]
    fn a_frame_takes_the_place_of_the_last_hashes_of_the_name() {
        assert_eq!(frame_path("a/plate.####.exr", 7), "a/plate.0007.exr");
        assert_eq!(frame_path("a#1/shot#2.##.exr", 1001), "a#1/shot#2.1001.exr");
        assert_eq!(frame_path("C:\\a#\\plate.exr", 7), "C:\\a#\\plate.exr");
        assert_eq!(frame_path("f###.npy", -5), "f-005.npy");
        let clip = Media::frames("f#.npy", 9, 11);
        assert_eq!((clip.count(), clip.paths().last().unwrap()), (3, (11, "f11.npy".to_string())));
        assert_eq!(Media::file("a#b.png").paths().collect::<Vec<_>>(), [(0, "a#b.png".to_string())]);
        assert_eq!(Media::words("x").paths().count(), 0);
    }

    #[test]
    fn a_task_with_a_mistake_in_it_says_so() {
        task().check().unwrap();
        let twice = task().setting(SettingSpec::toggle("plate", "Plate", true));
        assert!(twice.check().unwrap_err().contains("\"plate\""));
        assert!(Task::new("Relight", "", "1").check().is_err());
        assert!(Task::new("relight", "", "1").check().unwrap_err().contains("gives nothing"));
        let odd = task().setting(SettingSpec::number("n", "N", 5.0, 0.0, 1.0));
        assert!(odd.check().unwrap_err().contains("default"));
        assert!(task().takes(Kind::Mask) && !task().gives(Kind::Mask));
    }

    #[test]
    fn a_request_is_settled_and_refused_in_plain_words() {
        let r = check(&listing(), &request()).unwrap();
        assert_eq!(r.settings, [("look".to_string(), json!("")), ("strength".to_string(), json!(1.0))].into());
        let refused = |edit: &dyn Fn(&mut Request)| {
            let mut r = request();
            edit(&mut r);
            check(&listing(), &r).unwrap_err()
        };
        let plate = |edit: &dyn Fn(&mut Media)| refused(&|r| edit(r.inputs.get_mut("plate").unwrap()));
        let set = |id: &str, v: Value| refused(&|r| drop(r.settings.insert(id.into(), v.clone())));
        let cases = [
            (refused(&|r| r.task = "x".into()), Code::UnknownTask, "\"x\""),
            (refused(&|r| r.hash = "old".into()), Code::TaskChanged, "changed"),
            (set("strength", json!(9)), Code::BadSetting, "from 0 to 2"),
            (set("strenght", json!(1)), Code::BadSetting, "it has strength, look, 12.steps"),
            (refused(&|r| r.inputs.clear()), Code::BadInput, "\"plate\" (Plate, a clip) is missing"),
            (
                refused(&|r| drop(r.inputs.insert("b".into(), Media::file("b")))),
                Code::BadInput,
                "no input \"b\"",
            ),
            (plate(&|m| m.last = None), Code::BadInput, "first and the last"),
            (plate(&|m| m.path = "plate.exr".into()), Code::BadInput, "####"),
            (plate(&|m| m.path = "plate.####.png".into()), Code::BadInput, "npy or exr"),
            (plate(&|m| m.space.clear()), Code::BadInput, "colour space"),
            (
                refused(&|r| drop(r.inputs.insert("prompt".into(), Media::file("a.txt")))),
                Code::BadInput,
                "words",
            ),
            (
                refused(&|r| drop(r.formats.insert("result".into(), "png".into()))),
                Code::BadInput,
                "comes as exr",
            ),
        ];
        for (fault, code, says) in cases {
            assert!(fault.code == code && fault.message.text.contains(says), "{fault:?}");
        }
    }

    #[test]
    fn an_input_takes_its_declared_space_or_any_when_empty() {
        let mut l = listing();
        let mut r = request();
        check(&l, &r).unwrap();
        l.tasks[0].inputs[0].space = "acescg".into();
        check(&l, &r).unwrap();
        r.inputs.get_mut("plate").unwrap().space = "Studio Log".into();
        let fault = check(&l, &r).unwrap_err();
        assert_eq!(fault.code, Code::BadInput);
        for word in ["plate", "acescg", "Studio Log"] {
            assert!(fault.message.text.contains(word), "{fault}");
        }
        l.tasks[0].inputs[0].space.clear();
        check(&l, &r).unwrap();
    }

    #[test]
    fn a_mask_can_require_raw() {
        let mut l = listing();
        l.tasks[0].inputs[1].space = "raw".into();
        let mut r = request();
        for space in ["", "srgb", "raw"] {
            r.inputs.insert("matte".into(), Media::file("mask.exr").space(space));
            if space == "raw" {
                check(&l, &r).unwrap();
            } else {
                let fault = check(&l, &r).unwrap_err();
                assert_eq!(fault.code, Code::BadInput);
                assert!(fault.message.text.contains("matte") && fault.message.text.contains("raw"), "{fault}");
            }
        }
    }

    #[test]
    fn an_extra_is_compared_to_its_settled_default() {
        let mut l = listing();
        let strength = &mut l.tasks[0].settings[0];
        strength.extra = true;
        strength.default = json!(1);
        let mut r = request();
        for value in [json!(1), json!(1.0)] {
            r.settings.insert("strength".into(), value);
            assert!(!check(&l, &r).unwrap().settings.contains_key("strength"));
            assert_eq!(key_as_asked("x", &l, &r).unwrap(), key("x", &l, &request()).unwrap());
        }
    }

    #[test]
    fn a_key_changes_with_what_the_result_depends_on_and_with_nothing_else() {
        let t = listing();
        let base = key("acme.ai", &t, &request()).unwrap();
        // the value itself: another version of this crate, or another language, finds the same
        assert_eq!(base, "765f7a15184f5537e39ac1bc203ca16d");
        let same: [&dyn Fn(&mut Request); 5] = [
            &|r| r.inputs.get_mut("plate").unwrap().path = "/elsewhere/plate.####.exr".into(),
            &|r| drop(r.settings.insert("strength".into(), json!(1))),
            &|r| drop(r.settings.insert("12.steps".into(), json!(8))),
            &|r| r.hash = task().hash,
            &|r| r.inputs.get_mut("plate").unwrap().width = Some(1920),
        ];
        for edit in same {
            let mut r = request();
            edit(&mut r);
            assert_eq!(key("acme.ai", &t, &r).unwrap(), base);
        }
        let other: [&dyn Fn(&mut Request); 9] = [
            &|r| r.target = "farm".into(),
            // the default one, named: a scene that names it stays on it
            &|r| r.target = "here".into(),
            &|r| r.inputs.get_mut("plate").unwrap().last = Some(1011),
            &|r| r.inputs.get_mut("plate").unwrap().space = "srgb".into(),
            &|r| drop(r.fingerprints.insert("plate".into(), "p2".into())),
            &|r| drop(r.settings.insert("strength".into(), json!(1.5))),
            &|r| drop(r.settings.insert("12.steps".into(), json!(9))),
            &|r| drop(r.inputs.insert("prompt".into(), Media::words("dusk"))),
            &|r| {
                r.settings.insert("look".into(), json!("/a.cube"));
                r.fingerprints.insert("look".into(), "l1".into());
            },
        ];
        let mut seen = vec![base.clone()];
        for edit in other {
            let mut r = request();
            edit(&mut r);
            let k = key("acme.ai", &t, &r).unwrap();
            assert!(!seen.contains(&k), "{r:?}");
            seen.push(k);
        }
        assert_ne!(key("other.ai", &t, &request()).unwrap(), base);
        // a file whose content is not known cannot be told from another
        let mut r = request();
        r.fingerprints.clear();
        assert!(key("acme.ai", &t, &r).unwrap_err().message.text.contains("fingerprint"));
        // the names a user reads are not what the results depend on
        assert_eq!(Task::new("relight", "Another name", "1").hash, t.tasks[0].hash);
        assert_ne!(Task::new("relight", "Relight", "2").hash, t.tasks[0].hash);
    }

    #[test]
    fn a_target_is_the_one_named_or_the_default_and_never_another() {
        let mut l = listing();
        let on = |l: &Listing, target: &str| {
            let r = Request {
                target: target.into(),
                ..request()
            };
            check(l, &r).map(|r| r.backend)
        };
        assert_eq!((on(&l, "").unwrap(), on(&l, "farm").unwrap()), ("one".into(), "two".into()));
        let fault = on(&l, "cloud").unwrap_err();
        assert!(fault.code == Code::UnknownTarget && fault.fix.text.contains("here, farm"), "{fault}");
        // another backend under the default gives another picture, so another key
        let before = key("acme.ai", &l, &request()).unwrap();
        let listed = check(&l, &request()).unwrap();
        l.targets.swap(0, 1);
        assert_ne!(key("acme.ai", &l, &request()).unwrap(), before);
        assert_eq!(check(&l, &listed).unwrap_err().code, Code::TaskChanged);
        // a task that runs on some targets only has its own default
        l.tasks[0].targets = vec!["here".into()];
        assert_eq!(on(&l, "").unwrap(), "one");
        assert_eq!(on(&l, "farm").unwrap_err().code, Code::UnknownTarget);
        // an add-on that lists none
        l = Listing {
            tasks: vec![task()],
            targets: vec![],
        };
        assert_eq!(on(&l, "").unwrap(), "");
        assert_eq!(on(&l, "here").unwrap_err().code, Code::UnknownTarget);
    }

    #[test]
    fn a_target_that_sends_outside_needs_leave_and_none_names_an_address() {
        let mut l = listing();
        l.targets[0] = Target::new("cloud", "Cloud at https://gpu.example:8188", "one").sends_outside(false);
        l.targets.push(Target::new("allowed", "Allowed", "one").sends_outside(true));
        l.targets.push(Target::new("192.0.2.7", "Seven", "one"));
        l.targets.push(Target::new("farm", "Again", "one"));
        l.targets.push(Target::new("odd", "Odd", ""));
        let l = l.settled();
        let refused: Vec<bool> = l.targets.iter().map(|t| t.unavailable.is_some()).collect();
        assert_eq!(refused, [true, false, false, true, true, true]);
        let u = l.targets[0].unavailable.as_ref().unwrap();
        assert!(u.person && u.reason.text.contains("outside"), "{u:?}");
        // the default is refused, and the next one does not take its place; the key is known
        assert_eq!(l.refusal(&request()).unwrap().code, Code::Unavailable);
        key("acme.ai", &l, &request()).unwrap();
        let text = serde_json::to_string(&l).unwrap();
        assert!(!text.contains("gpu.example") && !text.contains("192.0.2.7"), "{text}");
    }

    #[test]
    fn the_bytes_under_a_key_are_the_documented_ones() {
        let mut out = Vec::new();
        plain(&json!({ "b": [null, true, 1.0, 0.5, -3], "a": "é" }), &mut out);
        assert_eq!(String::from_utf8(out).unwrap(), "o2:s1:as2:és1:ba5:nti1;d3fe0000000000000;i-3;");
    }

    #[test]
    fn addresses_are_taken_out() {
        assert_eq!(
            without_addresses("The server http://user:pw@host:8188/x has no node; see <https://a.b/c>."),
            "The server (address) has no node; see <(address)>."
        );
        assert_eq!(
            without_addresses("No answer from 192.0.2.5:8188, localhost:80, [::1]:9 or host=192.0.2.5."),
            "No answer from (address), (address), (address) or host=(address)."
        );
        assert_eq!(without_addresses("http://h/?a=b&c=d end"), "(address) end");
        for plain in ["a : // b", "main.rs:12:5: at 12:30, 1.2.3 of job::tests (\u{e9}=1)", ""] {
            assert_eq!(without_addresses(plain), plain);
        }
    }

    #[test]
    fn a_message_is_whole_in_english_and_keeps_its_values() {
        let m = Message::new("frame", "Frame {frame} of {of}", json!({ "frame": 3, "of": 9 }));
        assert_eq!((m.text.as_str(), m.values["of"].as_u64()), ("Frame 3 of 9", Some(9)));
    }
}
