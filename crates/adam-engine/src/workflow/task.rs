//! What an Add-on Task node asks of an add-on: one of its tasks, where it runs, and the settings.
//!
//! The scene keeps what the add-on last said of that task (`known`). So the node keeps its inputs
//! and its settings, and still finds a result made elsewhere, on a machine without the add-on.

use gear_addon_live::job::{self, Kind, Listing, Media, Request, Task};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::Mutex;

/// The space Gear Comp's pictures are in: what an input that takes any space gets.
const WORKING_SPACE: &str = "acescg";

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct TaskParams {
    /// The add-on's id.
    pub addon: String,
    /// The task's id: `/kind/Workflow/task/task`.
    pub task: String,
    /// Where it runs, one of the add-on's targets. Empty: the default one.
    pub target: String,
    /// One value each for the whole job, never animated: `/kind/Workflow/task/settings/<id>`. An
    /// extra setting is there once the user has added it.
    pub settings: BTreeMap<String, Value>,
    /// What the add-on said of the task and its target when it was last there.
    pub known: Listing,
}

/// What goes into one input: enough to know the result's key, no file.
#[derive(Clone, Debug, PartialEq)]
pub struct Feed {
    /// The input's id.
    pub port: String,
    /// Changes when the pictures do (`clip_hash`).
    pub fingerprint: String,
    pub rate: f64,
    pub pixel_aspect: f64,
}

/// Whether a node can run a task: it is given pictures and gives one. A task that needs words or
/// a mesh, or makes them, is for another part of an application.
pub fn fits_a_node(task: &Task) -> bool {
    task.inputs.iter().all(|p| p.optional || is_picture(p)) && task.outputs.first().is_some_and(is_picture)
}

fn is_picture(p: &job::Port) -> bool {
    matches!(p.kind, Kind::Picture | Kind::Clip | Kind::Mask)
}

impl TaskParams {
    /// A node of task `id` of an add-on, its settings at their defaults.
    pub fn new(addon: &str, listing: &Listing, id: &str) -> Result<TaskParams, String> {
        let mut p = TaskParams { addon: addon.into(), task: id.into(), ..Default::default() };
        p.sync(listing)?;
        Ok(p)
    }

    /// The task, as the add-on last described it. None: the scene comes from elsewhere and never
    /// had it.
    pub fn spec(&self) -> Option<&Task> {
        self.known.tasks.first()
    }

    /// Brings the node in step with what the add-on says now: new settings take their default. One
    /// the add-on does not know stays in the node without being sent (`request`): an older version
    /// of the add-on on this computer takes nothing out of the scene. A value the setting no longer
    /// takes stays, for the user to see it (`problems`). A task that is gone leaves the node as it
    /// is.
    pub fn sync(&mut self, listing: &Listing) -> Result<(), String> {
        let task = listing.task(&self.task).map_err(|f| f.to_string())?.clone();
        // a target that is not set up here is kept by its name, with what was known of it
        let target = match listing.target(&task, &self.target) {
            Ok(t) => t.cloned(),
            Err(_) => self.known.targets.first().filter(|t| t.id == self.target).cloned(),
        };
        for s in task.settings.iter().filter(|s| !s.extra) {
            self.settings.entry(s.id.clone()).or_insert_with(|| s.default.clone());
        }
        self.known = Listing { tasks: vec![task], targets: target.into_iter().collect() };
        Ok(())
    }

    /// The names of the inputs, for the wires. The first is what passes through until there is a
    /// result.
    pub fn input_names(&self) -> &'static [&'static str] {
        type Known = Vec<(Vec<String>, &'static [&'static str])>;
        static NAMES: Mutex<Known> = Mutex::new(Vec::new());
        let ids: Vec<String> = self.pictures().map(|p| p.id.clone()).collect();
        if ids.is_empty() {
            return &["A"];
        }
        let mut known = NAMES.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, s)) = known.iter().find(|(k, _)| *k == ids) {
            return s;
        }
        let names: Vec<&'static str> = ids.iter().map(|n| &*Box::leak(n.clone().into_boxed_str())).collect();
        let s: &'static [&'static str] = Box::leak(names.into_boxed_slice());
        known.push((ids, s));
        s
    }

    /// The inputs that are pictures: the ones a node has wires for.
    pub fn pictures(&self) -> impl Iterator<Item = &job::Port> {
        self.spec().into_iter().flat_map(|t| &t.inputs).filter(|p| is_picture(p))
    }

    /// The colour space input `port`'s files are written in.
    pub fn space_of(port: &job::Port) -> &str {
        match (port.space.as_str(), port.kind) {
            ("", Kind::Mask) => "raw",
            ("", _) => WORKING_SPACE,
            (space, _) => space,
        }
    }

    /// Adds an extra setting to the node, at its default: the result's key does not change until
    /// the value does.
    pub fn expose(&mut self, id: &str) {
        let default = self.spec().and_then(|t| t.settings.iter().find(|s| s.id == id)).map(|s| s.default.clone());
        if let Some(v) = default {
            self.settings.entry(id.to_string()).or_insert(v);
        }
    }

    /// The settings whose value the task does not take, in words.
    pub fn problems(&self) -> Vec<String> {
        let specs = self.spec().map_or(&[][..], |t| &t.settings);
        specs.iter().filter_map(|s| s.settle(Some(self.settings.get(&s.id)?)).err()).collect()
    }

    /// The request for frames `first` to `last`, the inputs known by their fingerprints alone. The
    /// result is asked as EXR: the node reads its frames as a Read does.
    pub fn request(&self, first: i32, last: i32, feeds: &[Feed]) -> Result<Request, String> {
        let mut settings = self.settings.clone();
        settings.retain(|id, _| self.spec().is_some_and(|t| t.settings.iter().any(|s| s.id == *id)));
        let task = self.spec().ok_or_else(|| format!("nothing is known of the task “{}”: the add-on {} is not installed", self.task, self.addon))?;
        let mut r = Request {
            task: self.task.clone(),
            hash: task.hash.clone(),
            target: self.target.clone(),
            backend: self.known.targets.first().map(|t| t.backend.clone()).unwrap_or_default(),
            settings,
            ..Default::default()
        };
        for f in feeds {
            let port = task.inputs.iter().find(|p| p.id == f.port).ok_or_else(|| format!("the task has no input “{}”", f.port))?;
            let media = if port.range { Media::frames("", first, last).rate(f.rate) } else { Media::file("") };
            r.inputs.insert(f.port.clone(), Media { pixel_aspect: f.pixel_aspect, ..media }.space(Self::space_of(port)));
            r.fingerprints.insert(f.port.clone(), f.fingerprint.clone());
        }
        for o in &task.outputs {
            if o.formats.first().is_some_and(|f| f != "exr") && o.formats.iter().any(|f| f == "exr") {
                r.formats.insert(o.id.clone(), "exr".into());
            }
        }
        Ok(r)
    }

    /// The key of the result, or why there cannot be one (an input not connected, a value the task
    /// does not take). Asks nothing of the add-on and reads no file.
    pub fn key(&self, first: i32, last: i32, feeds: &[Feed]) -> Result<String, String> {
        job::key_as_asked(&self.addon, &self.known, &self.request(first, last, feeds)?).map_err(|f| f.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gear_addon_live::job::{Port, Target};
    use gear_addon_live::SettingSpec;
    use serde_json::json;

    fn listing() -> Listing {
        let clip = || Port::new(Kind::Clip, "clip", "Clip", &["npy", "exr"]);
        let sdr = Task::new("deblur.sdr", "Deblur", "1")
            .input(clip().space("srgb"))
            .input(Port::new(Kind::Mask, "mask", "Mask", &["npy"]).over_range().optional())
            .setting(SettingSpec::number("amount", "Amount", 0.1, 0.0, 1.0))
            .setting(SettingSpec::number("strength", "LoRA strength", 1.0, 0.0, 1.5).extra())
            .output(Port::new(Kind::Clip, "result", "Result", &["npy", "exr"]));
        let hdr = Task::new("deblur.hdr", "Deblur", "2").input(clip()).output(Port::new(Kind::Clip, "result", "Result", &["exr", "npy"]));
        Listing { tasks: vec![hdr, sdr], targets: vec![Target::new("local", "This computer", "comfy"), Target::new("farm", "Farm", "comfy-farm")] }
    }

    fn feed(fingerprint: &str) -> Vec<Feed> {
        vec![Feed { port: "clip".into(), fingerprint: fingerprint.into(), rate: 24.0, pixel_aspect: 1.0 }]
    }

    fn node() -> TaskParams {
        TaskParams::new("acme.ai", &listing(), "deblur.sdr").unwrap()
    }

    #[test]
    fn the_scene_alone_gives_the_key_of_the_whole_listing() {
        let p = node();
        assert_eq!((p.known.tasks.len(), p.known.targets.len()), (1, 1));
        let r = p.request(1001, 1010, &feed("a")).unwrap();
        assert_eq!((r.inputs["clip"].space.as_str(), r.formats["result"].as_str(), r.backend.as_str()), ("srgb", "exr", "comfy"));
        let key = p.key(1001, 1010, &feed("a")).unwrap();
        assert_eq!(key, job::key("acme.ai", &listing(), &r).unwrap());

        let text = ron::to_string(&p).unwrap();
        let back: TaskParams = ron::from_str(&text).unwrap();
        assert_eq!(back, p, "{text}");
        assert_eq!(back.key(1001, 1010, &feed("a")).unwrap(), key);
        let back: TaskParams = serde_json::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        assert_eq!(back, p);
    }

    #[test]
    fn what_changes_the_picture_changes_the_key() {
        let p = node();
        let key = |p: &TaskParams| p.key(1, 5, &feed("a")).unwrap();
        let before = key(&p);
        assert_ne!(p.key(1, 5, &feed("b")).unwrap(), before);
        assert_ne!(p.key(1, 6, &feed("a")).unwrap(), before);
        let mut q = p.clone();
        q.settings.insert("amount".into(), json!(0.2));
        assert_ne!(key(&q), before);
        let mut q = p.clone();
        q.target = "farm".into();
        q.sync(&listing()).unwrap();
        assert_ne!(key(&q), before);
        // an extra setting: only its value counts, not that it was added
        let mut q = p.clone();
        q.expose("strength");
        assert_eq!((q.settings["strength"].clone(), key(&q)), (json!(1.0), before.clone()));
        q.settings.insert("strength".into(), json!(0.7));
        assert_ne!(key(&q), before);
    }

    #[test]
    fn the_node_follows_the_add_on_and_loses_nothing_without_it() {
        let mut p = node();
        assert_eq!(p.input_names(), ["clip", "mask"]);
        assert_eq!(p.settings.keys().collect::<Vec<_>>(), ["amount"], "an extra setting waits to be added");
        p.settings.insert("amount".into(), json!(0.4));
        let mut l = listing();
        l.tasks[1].settings.remove(1);
        l.tasks[1].settings.push(SettingSpec::integer("steps", "Steps", 8, 1, 50));
        p.settings.insert("strength".into(), json!(0.7));
        p.sync(&l).unwrap();
        assert_eq!(
            serde_json::to_value(&p.settings).unwrap(),
            json!({"amount": 0.4, "steps": 8, "strength": 0.7}),
            "what this add-on does not know stays"
        );
        let sent = p.request(1, 5, &feed("a")).unwrap().settings;
        assert_eq!(serde_json::to_value(sent).unwrap(), json!({"amount": 0.4, "steps": 8}), "and is not sent");
        // the limits moved: the value stays, and says why it cannot run
        l.tasks[1].settings[0] = SettingSpec::number("amount", "Amount", 0.1, 0.0, 0.2);
        p.sync(&l).unwrap();
        assert_eq!(p.settings["amount"], json!(0.4));
        assert_eq!(p.problems().len(), 1);
        assert!(p.key(1, 5, &feed("a")).unwrap_err().contains("amount"));
        // the task is gone, or the add-on: the node keeps what it had
        let before = p.clone();
        assert!(p.sync(&Listing::default()).is_err());
        assert_eq!(p, before);
        // a target that is not set up here keeps its name and its backend
        let mut p = node();
        p.target = "farm".into();
        p.sync(&listing()).unwrap();
        let key = p.key(1, 5, &feed("a")).unwrap();
        let mut here = listing();
        here.targets.pop();
        p.sync(&here).unwrap();
        assert_eq!((p.known.targets[0].backend.as_str(), p.key(1, 5, &feed("a")).unwrap()), ("comfy-farm", key));
    }

    #[test]
    fn what_is_missing_is_said() {
        assert!(node().key(1, 5, &[]).unwrap_err().contains("clip"));
        assert!(TaskParams::new("acme.ai", &listing(), "upscale").is_err());
        let lost = TaskParams { addon: "acme.ai".into(), task: "deblur.sdr".into(), ..Default::default() };
        assert!(lost.key(1, 5, &feed("a")).unwrap_err().contains("not installed"));
        assert_eq!(lost.input_names(), ["A"]);
    }
}
