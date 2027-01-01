//! Add-ons of kind `program`: nodes and panels that run in a process of their own.
//!
//! What goes between the two programs is the shared crate's (`gear-addon-live`). A node of an
//! add-on takes the road of the OpenFX nodes (ofx_node.rs): it is described to the engine as a
//! plug-in, so it renders in the background, is cached, animated and rendered by the farm as they
//! are. In a scene it is a kind of its own (`NodeKind::Addon`), and the last step differs: its frame goes to the add-on's program ([`render`])
//! and not to an OpenFX host process.
//!
//! An add-on has one program ([`session_of`]), started when one of its nodes renders or one of
//! its panels shows, and shared by all of them.

use adam_ofx::client::{Done, Job};
use adam_ofx::proto::{ParamIn, ParamValue};
use adam_ofx::{desc::ClipDesc, ParamDesc, PluginDesc};
use gear_addon::{App, CommandSpec, Kind, NodeSpec, PanelSpec, Scan, SettingSpec};
use gear_addon_live::host::{AppInfo, Render, Session};
use serde_json::{json, Map, Value};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

pub use gear_addon_live;

/// What the `binary_path` of a description starts with when an add-on's program renders it.
const MARK: &str = "gear-addon:";

/// Whether an add-on's program renders what is described here.
pub fn is_addon(d: &PluginDesc) -> bool {
    d.binary_path.starts_with(MARK)
}

/// The program of an add-on.
#[derive(Clone, Debug)]
pub struct AddonProgram {
    /// The add-on's id.
    pub addon: String,
    pub name: String,
    pub version: gear_addon::Version,
    pub path: PathBuf,
    pub nodes: Vec<NodeSpec>,
    pub panels: Vec<PanelSpec>,
    /// The commands it answers (`addon_commands`).
    pub commands: Vec<CommandSpec>,
    /// It has tasks for the Add-on Task node.
    pub has_jobs: bool,
    /// The endings of the files it makes tasks of (`json`).
    pub imports: Vec<String>,
}

impl AddonProgram {
    /// The commands a menu shows: those with a name.
    pub fn menu_commands(&self) -> impl Iterator<Item = &CommandSpec> {
        self.commands.iter().filter(|c| !c.name.is_empty())
    }
}

/// The programs of the add-ons in use (the first of each add-on), in the order of their ids.
pub fn programs_of(scan: &Scan, app: &App) -> Vec<AddonProgram> {
    let mut out: Vec<AddonProgram> = Vec::new();
    for (a, p) in scan.provided(app, &Kind::Program) {
        if p.path.is_file() && !out.iter().any(|o| o.addon == a.id()) {
            out.push(AddonProgram {
                addon: a.id().to_string(),
                name: a.manifest.addon.name.clone(),
                version: a.version().clone(),
                path: p.path,
                nodes: p.nodes,
                panels: p.panels,
                commands: p.commands,
                has_jobs: p.jobs.is_some(),
                imports: p.jobs.map(|j| j.imports).unwrap_or_default(),
            });
        }
    }
    out
}

/// This session's programs.
pub fn programs() -> &'static [AddonProgram] {
    static PROGRAMS: OnceLock<Vec<AddonProgram>> = OnceLock::new();
    PROGRAMS.get_or_init(|| programs_of(&crate::addons::session().scan, crate::addons::app()))
}

/// The plug-in id a node of an add-on has in a scene.
pub fn node_id(addon: &str, node: &str) -> String {
    format!("{addon}/{node}")
}

/// The interface's language, told to the programs (the window sets it before the first one).
static LANGUAGE: Mutex<String> = Mutex::new(String::new());

pub fn set_language(language: &str) {
    *LANGUAGE.lock().unwrap_or_else(|p| p.into_inner()) = language.to_string();
}

static SESSIONS: Mutex<Vec<(String, Session)>> = Mutex::new(Vec::new());

/// The program of an add-on of this session. It is started at its first use, not here.
pub fn session_of(addon: &str) -> Option<Session> {
    let program = programs().iter().find(|p| p.addon == addon)?;
    let mut known = SESSIONS.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((_, s)) = known.iter().find(|(id, _)| id == addon) {
        return Some(s.clone());
    }
    let language = LANGUAGE.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let app = AppInfo { id: crate::addons::APP_ID.into(), version: env!("CARGO_PKG_VERSION").into(), language };
    let s = Session::new(&program.path, app);
    known.push((addon.to_string(), s.clone()));
    Some(s)
}

/// The jobs of an add-on of this session. The program is started when it is first asked something.
pub fn jobs_of(addon: &str) -> Option<gear_addon_live::runs::Jobs> {
    let version = programs().iter().find(|p| p.addon == addon)?.version.to_string();
    Some(gear_addon_live::runs::Jobs::new(&session_of(addon)?, addon, &version))
}

/// The programs that run now, with their add-ons: what they ask is answered with or without a
/// panel open.
pub fn running() -> Vec<(String, Session)> {
    let known = SESSIONS.lock().unwrap_or_else(|p| p.into_inner());
    known.iter().filter(|(_, s)| s.process().is_some()).cloned().collect()
}

/// The programs met in this session and how often each was started (0: not yet), as an agent
/// reads it: a number that changed says the program lost what it held.
pub fn sessions() -> Value {
    let known = SESSIONS.lock().unwrap_or_else(|p| p.into_inner());
    known.iter().map(|(id, s)| json!({"id": id, "session": s.starts()})).collect()
}

/// Lets go of the programs, when the window closes (nothing drops a static): each ends with
/// its last panel, and its frames' files are removed.
pub fn let_go() {
    SESSIONS.lock().unwrap_or_else(|p| p.into_inner()).clear();
}

/// The nodes of the programs, as the engine and the window know plug-ins.
pub fn descriptions(programs: &[AddonProgram]) -> Vec<PluginDesc> {
    let mut out = Vec::new();
    for p in programs {
        for (index, n) in p.nodes.iter().enumerate() {
            let clip = |name: &str, optional| ClipDesc { name: name.into(), optional, components: vec!["RGBA".into()], ..Default::default() };
            let mut clips: Vec<ClipDesc> = n.inputs.iter().enumerate().map(|(i, name)| clip(name, i > 0)).collect();
            clips.push(clip("Output", false));
            let context = if n.inputs.is_empty() { "Generator" } else { "Filter" };
            out.push(PluginDesc {
                id: node_id(&p.addon, &n.id),
                version_major: p.version.major as u32,
                version_minor: p.version.minor as u32,
                index,
                label: n.name.clone(),
                grouping: n.menu.clone(),
                description: n.description.clone(),
                contexts: vec![context.into()],
                context: context.into(),
                clips,
                params: n.settings.iter().map(param).collect(),
                thread_safety: "FullySafe".into(),
                binary_path: format!("{MARK}{}", p.addon),
                ..Default::default()
            });
        }
    }
    out
}

fn param(s: &SettingSpec) -> ParamDesc {
    let kind = match s.kind.as_str() {
        "integer" => "Integer",
        "toggle" => "Boolean",
        // a choice is kept by its text: a list put in another order changes no scene
        "choice" => "StrChoice",
        "color" => "RGBA",
        "text" => "String",
        _ => "Double",
    };
    let bound = |v: Option<f64>| v.map_or(Value::Null, |v| json!(v));
    ParamDesc {
        name: s.id.clone(),
        kind: kind.into(),
        label: s.name.clone(),
        hint: s.hint.clone(),
        default: s.default.clone(),
        min: bound(s.min),
        max: bound(s.max),
        options: s.options.clone(),
        animates: matches!(kind, "Double" | "Integer" | "RGBA"),
        secret: s.hidden,
        ..Default::default()
    }
}

/// The add-on and the node a frame's `binary` and `index` name, when a program renders it.
fn of_job(job: &Job) -> Option<(&'static AddonProgram, &'static NodeSpec)> {
    let addon = job.binary.to_str()?.strip_prefix(MARK)?;
    let p = programs().iter().find(|p| p.addon == addon)?;
    Some((p, p.nodes.get(job.index)?))
}

/// Renders a frame where it is to be: by the add-on's program, or by the OpenFX host process.
/// `node`: the node's uid in the scene.
pub fn render(job: &Job, node: u64, fill: impl FnMut(usize, &mut [f32]), read: impl FnOnce(&[f32])) -> Result<Done, String> {
    let Some((program, spec)) = of_job(job) else { return adam_ofx::client::render(job, fill, read) };
    let values = values(&spec.settings, &job.params, job.time);
    not_offered(&spec.settings, &values).map_err(|e| format!("{}: {e}", program.name))?;
    let session = session_of(&program.addon).ok_or("the add-on is not here")?;
    let started = session.process().is_none();
    let r = Render {
        node: spec.id.clone(),
        instance: node,
        width: job.size.0,
        height: job.size.1,
        full: [job.full.0, job.full.1],
        scale: job.scale,
        time: job.time,
        inputs: job.connected.clone(),
        values,
    };
    let t0 = std::time::Instant::now();
    let seconds = session.render(&r, fill, read).map_err(|e| format!("{}: {e}", program.name))?;
    Ok(Done { identity: None, messages: Vec::new(), plugin: std::time::Duration::from_secs_f64(seconds.max(0.0)), round_trip: t0.elapsed(), started })
}

/// A choice the add-on no longer offers: no other is taken in its place.
fn not_offered(settings: &[SettingSpec], values: &Map<String, Value>) -> Result<(), String> {
    for s in settings.iter().filter(|s| s.kind == "choice") {
        if let Some(v) = values.get(&s.id).and_then(Value::as_str).filter(|v| !s.options.iter().any(|o| o == v)) {
            return Err(format!("the setting {} is \"{v}\", which this version of the add-on does not offer", s.name));
        }
    }
    Ok(())
}

/// The settings at `time`, as a program reads them.
fn values(settings: &[SettingSpec], params: &[ParamIn], time: f64) -> Map<String, Value> {
    let mut out = Map::new();
    for s in settings {
        let Some(p) = params.iter().find(|p| p.name == s.id) else { continue };
        let v = match &p.value {
            ParamValue::Bool(b) => json!(b),
            ParamValue::Text(t) => json!(t),
            ParamValue::Number(now) => {
                let at = p.anim.as_ref().filter(|a| !a.samples.is_empty()).map(|a| {
                    let i = (time - a.first).round().clamp(0.0, (a.samples.len() - 1) as f64);
                    &a.samples[i as usize]
                });
                let n = at.unwrap_or(now);
                let first = n.first().copied().unwrap_or(0.0);
                match s.kind.as_str() {
                    "integer" => json!(first.round() as i64),
                    // a choice is a text
                    "choice" => s.default.clone(),
                    "color" => json!(n),
                    _ => json!(first),
                }
            }
        };
        out.insert(s.id.clone(), v);
    }
    out
}

/// The stored values of a node of an add-on, for its panel: as the program reads them.
pub fn values_of(op: &crate::OfxParams) -> Option<(&'static AddonProgram, &'static NodeSpec, Map<String, Value>)> {
    let (p, n) = programs().iter().find_map(|p| p.nodes.iter().find(|n| node_id(&p.addon, &n.id) == op.plugin).map(|n| (p, n)))?;
    let params: Vec<ParamIn> = n
        .settings
        .iter()
        .filter_map(|s| {
            let value = match op.values.get(&s.id) {
                Some(crate::OfxValue::Number(v)) => ParamValue::Number(v.clone()),
                Some(crate::OfxValue::Bool(b)) => ParamValue::Bool(*b),
                Some(crate::OfxValue::Text(t)) => ParamValue::Text(t.clone()),
                None => return None,
            };
            Some(ParamIn { name: s.id.clone(), value, anim: None })
        })
        .collect();
    let mut v = values(&n.settings, &params, 0.0);
    for s in &n.settings {
        v.entry(s.id.clone()).or_insert_with(|| s.default.clone());
    }
    Some((p, n, v))
}

/// Writes values a program gives into its node. Only the settings its manifest declares, each
/// of its own type. Says whether one changed.
pub fn set_values(op: &mut crate::OfxParams, given: &Map<String, Value>) -> Result<bool, String> {
    use crate::OfxValue as V;
    let (_, n, now) = values_of(op).ok_or("this node is not the add-on's")?;
    let mut changed = false;
    for (id, v) in given {
        let s = n.settings.iter().find(|s| s.id == *id).ok_or_else(|| format!("the node has no setting \"{id}\""))?;
        let number = |v: &Value| v.as_f64().filter(|x| x.is_finite()).map(|x| x.max(s.min.unwrap_or(f64::MIN)).min(s.max.unwrap_or(f64::MAX)));
        let kept = match s.kind.as_str() {
            "toggle" => v.as_bool().map(V::Bool),
            "text" => v.as_str().map(|t| V::Text(t.into())),
            "choice" => s.options.iter().find(|o| v.as_str() == Some(o)).map(|o| V::Text(o.clone())),
            "color" => v.as_array().filter(|a| a.len() == 4).and_then(|a| a.iter().map(number).collect()).map(V::Number),
            "integer" => number(v).map(|x| V::Number(vec![x.round()])),
            _ => number(v).map(|x| V::Number(vec![x])),
        };
        let kept = kept.ok_or_else(|| format!("{v} is not a value for \"{id}\""))?;
        if now.get(id) != Some(v) {
            op.values.insert(id.clone(), kept);
            changed = true;
        }
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> Vec<SettingSpec> {
        let s =
            |id: &str, kind: &str, default: Value| SettingSpec { id: id.into(), name: id.into(), kind: kind.into(), default, ..Default::default() };
        let mode = SettingSpec { options: vec!["soft".into(), "hard".into()], ..s("mode", "choice", json!("hard")) };
        vec![
            s("mix", "number", json!(1.0)),
            s("steps", "integer", json!(3)),
            mode,
            s("tint", "color", json!([1.0, 1.0, 1.0, 1.0])),
            s("points", "text", json!("")),
        ]
    }

    #[test]
    fn a_program_gets_each_setting_at_the_frame_in_its_own_type() {
        let anim = adam_ofx::proto::AnimIn { first: 10.0, samples: vec![vec![0.0], vec![0.5], vec![1.0]], keys: vec![] };
        let p = |name: &str, value, anim| ParamIn { name: name.into(), value, anim };
        let params = [
            p("mix", ParamValue::Number(vec![9.0]), Some(anim)),
            p("steps", ParamValue::Number(vec![2.6]), None),
            p("mode", ParamValue::Text("hard".into()), None),
            p("points", ParamValue::Text("0,0 1,1".into()), None),
        ];
        let at = |t| values(&settings(), &params, t);
        assert_eq!([at(0.0)["mix"].clone(), at(11.0)["mix"].clone(), at(99.0)["mix"].clone()], [json!(0.0), json!(0.5), json!(1.0)]);
        assert_eq!((at(0.0)["steps"].clone(), at(0.0)["mode"].clone(), at(0.0)["points"].clone()), (json!(3), json!("hard"), json!("0,0 1,1")));
        // a choice the add-on took out of its list is said, never replaced
        assert!(not_offered(&settings(), &at(0.0)).is_ok());
        let gone = values(&settings(), &[p("mode", ParamValue::Text("harder".into()), None)], 0.0);
        assert!(not_offered(&settings(), &gone).unwrap_err().contains("harder"));
    }

    #[test]
    fn a_node_of_an_add_on_is_described_as_a_plug_in() {
        let node = NodeSpec {
            id: "curve".into(),
            name: "Tone Curve".into(),
            menu: "Color".into(),
            inputs: vec!["Source".into()],
            settings: settings(),
            ..Default::default()
        };
        let p = AddonProgram {
            addon: "test.tone".into(),
            name: "T".into(),
            version: gear_addon::Version::new(1, 2, 0),
            path: PathBuf::new(),
            nodes: vec![node],
            panels: vec![],
            commands: vec![],
            has_jobs: false,
            imports: Vec::new(),
        };
        let d = descriptions(&[p]);
        assert_eq!((d[0].id.as_str(), d[0].binary_path.as_str(), d[0].context.as_str()), ("test.tone/curve", "gear-addon:test.tone", "Filter"));
        assert_eq!(d[0].params.iter().map(|p| p.kind.as_str()).collect::<Vec<_>>(), ["Double", "Integer", "StrChoice", "RGBA", "String"]);
        assert_eq!(d[0].params[2].default, json!("hard"));
        assert!(is_addon(&d[0]) && !is_addon(&PluginDesc::default()));
    }
}
