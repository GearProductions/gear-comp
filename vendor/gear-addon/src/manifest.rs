//! `addon.toml`: what an add-on is and what it gives to which application. docs/ADDONS.md
//! describes the format field by field; this file is the reader and its rules.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::error::{Error, Result};
use crate::paths::{address_allowed, check_id, check_name, check_relative, check_sha256};
use crate::platform::Platform;
use crate::setting::SettingSpec;
use crate::version::Version;

/// The manifest's file name, at the root of an add-on's folder and of its package.
pub const MANIFEST_FILE: &str = "addon.toml";
/// The highest `manifest = N` this crate reads.
pub const MANIFEST_VERSION: u32 = 1;
/// A manifest larger than this is refused unread.
pub const MANIFEST_MAX_BYTES: u64 = 1 << 20;

/// The group in the application's add-on window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Category {
    Formats,
    Image,
    Scene,
    Diffusion,
    Review,
    Pipeline,
    Presets,
    /// A category added after this application was built.
    #[serde(other)]
    Other,
}

impl Category {
    pub(crate) const RULE: &str = "category must be one of formats, image, scene, diffusion, review, pipeline, presets";

    pub fn name(self) -> &'static str {
        match self {
            Self::Formats => "Formats",
            Self::Image => "Image",
            Self::Scene => "Scene",
            Self::Diffusion => "Diffusion",
            Self::Review => "Review",
            Self::Pipeline => "Pipeline",
            Self::Presets => "Presets",
            Self::Other => "Other",
        }
    }
}

/// What a `[[provides]]` entry gives. An application asks for the kinds it hosts and never sees
/// the others.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// A library that reads file formats through the format plugin interface.
    Format,
    /// An OpenFX bundle.
    Ofx,
    /// A program run in its own process and spoken to over its standard input and output.
    Helper,
    /// A program that runs beside the application for the whole session and brings it nodes,
    /// panels, commands and jobs (crate gear-addon-live). It starts at first use.
    Program,
    /// A folder of scripts.
    Scripts,
    /// A folder of data for a named slot of the application (presets, workflows...).
    Data,
    /// Model files fetched at first use, never shipped in the package.
    Models,
    /// A kind this version of the crate does not know. Kept, so a newer application's add-on
    /// still installs; ignored by applications that do not ask for it.
    Other(String),
}

impl Kind {
    pub fn parse(name: &str) -> Kind {
        match name {
            "format" => Kind::Format,
            "ofx" => Kind::Ofx,
            "helper" => Kind::Helper,
            "program" => Kind::Program,
            "scripts" => Kind::Scripts,
            "data" => Kind::Data,
            "models" => Kind::Models,
            other => Kind::Other(other.to_string()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Kind::Format => "format",
            Kind::Ofx => "ofx",
            Kind::Helper => "helper",
            Kind::Program => "program",
            Kind::Scripts => "scripts",
            Kind::Data => "data",
            Kind::Models => "models",
            Kind::Other(name) => name,
        }
    }
}

impl std::fmt::Display for Kind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The `[addon]` table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Addon {
    pub id: String,
    pub name: String,
    pub category: Category,
    pub version: Version,
    pub publisher: String,
    pub description: String,
    /// An SPDX expression, or `Proprietary`.
    pub license: String,
    /// Where the source code is. Empty: the add-on is binary only.
    pub source: String,
    pub homepage: String,
}

/// A file an add-on needs but does not ship: fetched at first use and checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fetch {
    /// The file's name once fetched (a relative path).
    pub name: String,
    pub url: String,
    /// 64 lowercase hexadecimal digits.
    pub sha256: String,
    pub size: u64,
    /// The licence of the file itself (model weights often have their own). May be empty.
    pub license: String,
}

/// A node a program brings (`[[provides.node]]`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NodeSpec {
    pub id: String,
    pub name: String,
    pub description: String,
    /// Where it goes in the application's node menu.
    pub menu: String,
    /// The names of its inputs; the first one is the picture that passes when the node cannot run.
    pub inputs: Vec<String>,
    pub settings: Vec<SettingSpec>,
    /// Each pixel of the output depends only on the same pixel of its one input, and on the settings: no
    /// neighbours, no position, no time. An application may then sample the node once over a lattice of
    /// colours and apply the result as a 3D LUT (Gear View shows it on the picture so).
    pub pointwise: bool,
}

/// A command a program answers, even with no panel open.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CommandSpec {
    pub id: String,
    /// What a menu calls it. Empty: for agents and scripts alone.
    pub name: String,
    pub summary: String,
    pub changes: bool,
    /// A JSON Schema file in the add-on, in place of settings.
    pub schema: Option<String>,
    /// An argument without a default is required unless marked optional.
    pub settings: Vec<SettingSpec>,
}

/// A panel a program brings (`[[provides.panel]]`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PanelSpec {
    pub id: String,
    pub name: String,
    /// The size it opens at, in points.
    pub size: [f32; 2],
}

/// Says that a program runs jobs (`[provides.jobs]`). Which ones is known by asking it, once it
/// runs: an application shows this name, and starts the program when the user goes there.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JobsSpec {
    /// What the user sees: `Restoration workflows`.
    pub name: String,
    pub description: String,
    /// The endings of the files it can make tasks of (`json`). Empty: it imports none.
    pub imports: Vec<String>,
}

/// One `[[provides]]` entry.
#[derive(Clone, Debug, PartialEq)]
pub struct Provides {
    pub kind: Kind,
    /// The applications this entry is for. Empty: every application that hosts the kind.
    pub apps: Vec<String>,
    /// The named slot of the application this fills. Empty when the kind needs none.
    pub slot: String,
    /// A path that is the same on every system. Empty when `files` is used.
    pub path: String,
    /// One path per platform key. Empty when `path` is used.
    pub files: BTreeMap<String, String>,
    pub fetch: Vec<Fetch>,
    /// What a `program` entry brings. The application lists these without starting the program.
    pub nodes: Vec<NodeSpec>,
    pub panels: Vec<PanelSpec>,
    pub commands: Vec<CommandSpec>,
    pub jobs: Option<JobsSpec>,
}

impl Provides {
    /// True when this entry is meant for the application of this id.
    pub fn serves(&self, app_id: &str) -> bool {
        self.apps.is_empty() || self.apps.iter().any(|a| a == app_id)
    }

    /// The path this entry gives on a platform: its `files` entry, or `path`.
    pub fn path_for(&self, platform: Option<Platform>) -> Option<&str> {
        if !self.files.is_empty() {
            return platform.and_then(|p| self.files.get(p.key())).map(String::as_str);
        }
        (!self.path.is_empty()).then_some(self.path.as_str())
    }
}

/// A read and checked `addon.toml`.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub addon: Addon,
    /// Application id to the lowest version of that application the add-on works with.
    pub requires: BTreeMap<String, Version>,
    pub provides: Vec<Provides>,
    /// What the reader tolerated but an author should fix (unknown keys, unknown platforms).
    pub warnings: Vec<String>,
}

type Table = toml::map::Map<String, toml::Value>;

fn err<T>(why: impl Into<String>) -> Result<T> {
    Err(Error::Manifest(why.into()))
}

/// Notes the keys of a table that the format does not define.
fn unknown_keys(table: &Table, known: &[&str], place: &str, warnings: &mut Vec<String>) {
    for key in table.keys() {
        if !known.contains(&key.as_str()) {
            warnings.push(format!("{place}: unknown key \"{key}\" (ignored)"));
        }
    }
}

/// Reads a text value. A missing key gives an empty text.
fn text(table: &Table, key: &str, place: &str, max: usize) -> Result<String> {
    match table.get(key) {
        None => Ok(String::new()),
        Some(toml::Value::String(s)) => {
            if s.chars().any(|c| c.is_control()) {
                return err(format!("{place}.{key} must be one line of text"));
            }
            if s.chars().count() > max {
                return err(format!("{place}.{key} is longer than {max} characters"));
            }
            Ok(s.trim().to_string())
        }
        Some(_) => err(format!("{place}.{key} must be a text in quotes")),
    }
}

fn required(table: &Table, key: &str, place: &str, max: usize) -> Result<String> {
    let s = text(table, key, place, max)?;
    if s.is_empty() {
        return err(format!("{place}.{key} is missing"));
    }
    Ok(s)
}

fn sub_table<'a>(table: &'a Table, key: &str, place: &str) -> Result<Option<&'a Table>> {
    match table.get(key) {
        None => Ok(None),
        Some(toml::Value::Table(t)) => Ok(Some(t)),
        Some(_) => err(format!("{place}{key} must be a table")),
    }
}

fn address(table: &Table, key: &str, place: &str) -> Result<String> {
    let s = text(table, key, place, 2000)?;
    if !s.is_empty() && !address_allowed(&s, false) {
        return err(format!("{place}.{key} must be an https:// address, or empty"));
    }
    Ok(s)
}

impl Manifest {
    /// Reads and checks the text of an `addon.toml`.
    pub fn parse(source: &str) -> Result<Manifest> {
        let root: Table = toml::from_str(source).map_err(|e| Error::Manifest(format!("not valid TOML: {}", e.message())))?;
        let mut warnings = Vec::new();

        let number = match root.get("manifest") {
            Some(toml::Value::Integer(n)) if *n >= 1 && *n <= u32::MAX as i64 => *n as u32,
            Some(_) => return err("manifest must be a whole number, 1 or more"),
            None => return err("the first line, manifest = 1, is missing"),
        };
        if number > MANIFEST_VERSION {
            return Err(Error::TooNew {
                manifest: number,
                supported: MANIFEST_VERSION,
            });
        }
        unknown_keys(&root, &["manifest", "addon", "requires", "provides"], "top level", &mut warnings);

        let a = sub_table(&root, "addon", "")?.ok_or_else(|| Error::Manifest("the [addon] table is missing".into()))?;
        unknown_keys(
            a,
            &[
                "id",
                "name",
                "category",
                "version",
                "publisher",
                "description",
                "license",
                "source",
                "homepage",
            ],
            "[addon]",
            &mut warnings,
        );
        let id = match a.get("id") {
            Some(toml::Value::String(id)) => id,
            Some(_) => return err("addon.id must be a text in quotes"),
            None => return err("addon.id is missing"),
        };
        check_id(id).map_err(Error::Manifest)?;
        let key = match a.get("category") {
            Some(toml::Value::String(key)) if !key.trim().is_empty() => key,
            _ => return err(format!("addon.{}", Category::RULE)),
        };
        let category = toml::Value::String(key.clone()).try_into().unwrap_or(Category::Other);
        if category == Category::Other {
            warnings.push(format!("unknown addon.category {key:?}, shown under Other"));
        }
        let version = Version::parse(&required(a, "version", "addon", 64)?).map_err(|e| Error::Manifest(format!("addon.version: {e}")))?;
        let addon = Addon {
            id: id.clone(),
            name: required(a, "name", "addon", 100)?,
            category,
            version,
            publisher: required(a, "publisher", "addon", 100)?,
            description: text(a, "description", "addon", 300)?,
            license: required(a, "license", "addon", 100)?,
            source: address(a, "source", "addon")?,
            homepage: address(a, "homepage", "addon")?,
        };

        let mut requires = BTreeMap::new();
        if let Some(r) = sub_table(&root, "requires", "")? {
            for (app, value) in r {
                check_name(app, "an application id").map_err(|e| Error::Manifest(format!("[requires]: {e}")))?;
                let toml::Value::String(v) = value else {
                    return err(format!("requires.{app} must be a version in quotes"));
                };
                requires.insert(
                    app.clone(),
                    Version::parse(v).map_err(|e| Error::Manifest(format!("requires.{app}: {e}")))?,
                );
            }
        }

        let mut provides = Vec::new();
        match root.get("provides") {
            None => {}
            Some(toml::Value::Array(entries)) => {
                for (i, entry) in entries.iter().enumerate() {
                    let place = format!("provides[{}]", i + 1);
                    let toml::Value::Table(t) = entry else {
                        return err(format!("{place} must be a table; write [[provides]]"));
                    };
                    provides.push(read_provides(t, &place, &mut warnings)?);
                }
            }
            Some(_) => return err("provides must be a list of tables; write [[provides]]"),
        }
        if provides.is_empty() {
            warnings.push("the add-on provides nothing: no [[provides]] entry".to_string());
        }

        Ok(Manifest {
            addon,
            requires,
            provides,
            warnings,
        })
    }

    /// Reads `addon.toml` in a folder.
    pub fn read(dir: &Path) -> Result<Manifest> {
        let path = dir.join(MANIFEST_FILE);
        let meta = std::fs::metadata(&path).map_err(|e| Error::io("reading", &path, e))?;
        if meta.len() > MANIFEST_MAX_BYTES {
            return Err(Error::TooLarge {
                what: "addon.toml",
                limit: MANIFEST_MAX_BYTES,
            });
        }
        let source = std::fs::read_to_string(&path).map_err(|e| Error::io("reading", &path, e))?;
        Manifest::parse(&source)
    }

    /// True when the add-on names no source code: only its built files can be looked at.
    pub fn binary_only(&self) -> bool {
        self.addon.source.is_empty()
    }

    /// The platforms the manifest names files for.
    pub fn platforms(&self) -> BTreeSet<Platform> {
        self.provides
            .iter()
            .flat_map(|p| p.files.keys())
            .filter_map(|k| Platform::from_key(k))
            .collect()
    }

    /// A package must use a known category. Every `path` must exist, and when
    /// files are named per platform, every file of at least one platform. Returns the platforms
    /// whose files are all present.
    pub fn check_contents(&self, exists: &dyn Fn(&str) -> bool) -> Result<BTreeSet<Platform>> {
        if self.addon.category == Category::Other {
            return err(format!("addon.{}", Category::RULE));
        }
        for p in &self.provides {
            for path in p.commands.iter().filter_map(|c| c.schema.as_ref()) {
                if !exists(path) {
                    return err(format!("command schema \"{path}\" is missing"));
                }
            }
            if !p.path.is_empty() && !exists(&p.path) {
                return err(format!("\"{}\" is named by a {} entry and is not there", p.path, p.kind));
            }
        }
        let named = self.platforms();
        let complete: BTreeSet<Platform> = named
            .iter()
            .copied()
            .filter(|platform| self.provides.iter().all(|p| p.files.get(platform.key()).is_none_or(|f| exists(f))))
            .collect();
        if !named.is_empty() && complete.is_empty() {
            let missing: BTreeSet<&str> = self
                .provides
                .iter()
                .flat_map(|p| p.files.values())
                .map(String::as_str)
                .filter(|f| !exists(f))
                .collect();
            let missing: Vec<&str> = missing.into_iter().collect();
            return err(format!("no platform has all its files; missing: {}", missing.join(", ")));
        }
        Ok(complete)
    }
}

/// The tables of a list of tables; a missing key gives none.
fn tables<'a>(t: &'a Table, key: &str, place: &str) -> Result<Vec<&'a Table>> {
    match t.get(key) {
        None => Ok(Vec::new()),
        Some(toml::Value::Array(list)) => list
            .iter()
            .map(|v| {
                v.as_table()
                    .ok_or_else(|| Error::Manifest(format!("{place}.{key} must be a list of tables; write [[...{key}]]")))
            })
            .collect(),
        Some(_) => err(format!("{place}.{key} must be a list of tables; write [[...{key}]]")),
    }
}

fn texts(t: &Table, key: &str, place: &str) -> Result<Vec<String>> {
    match t.get(key) {
        None => Ok(Vec::new()),
        Some(toml::Value::Array(list)) => list
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| Error::Manifest(format!("{place}.{key} must be a list of texts")))
            })
            .collect(),
        Some(_) => err(format!("{place}.{key} must be a list of texts")),
    }
}

fn float(v: Option<&toml::Value>) -> Option<f64> {
    v.and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .filter(|v| v.is_finite())
}

/// A name, used once within its list.
fn part_id(t: &Table, place: &str, taken: &mut Vec<String>) -> Result<String> {
    let id = required(t, "id", place, 64)?;
    check_name(&id, "an id").map_err(|e| Error::Manifest(format!("{place}.id: {e}")))?;
    if taken.contains(&id) {
        return err(format!("{place}.id \"{id}\" is used twice"));
    }
    taken.push(id.clone());
    Ok(id)
}

fn read_settings(t: &Table, place: &str, command: bool, warnings: &mut Vec<String>) -> Result<Vec<SettingSpec>> {
    let mut settings = Vec::new();
    let mut ids = Vec::new();
    let mut keys = vec!["id", "name", "kind", "hint", "default", "min", "max", "slider", "options", "hidden"];
    if command {
        keys.push("optional");
    }
    for (i, s) in tables(t, "setting", place)?.into_iter().enumerate() {
        let place = format!("{place}.setting[{}]", i + 1);
        unknown_keys(s, &keys, &place, warnings);
        let optional = match s.get("optional") {
            None => false,
            Some(_) if !command => false,
            Some(_) if s.contains_key("default") => return err(format!("{place}: cannot have both optional and default")),
            Some(toml::Value::Boolean(b)) => *b,
            Some(_) => return err(format!("{place}.optional is not true or false")),
        };
        let kind = required(s, "kind", &place, 32)?;
        let options = texts(s, "options", &place)?;
        let value = s
            .get("default")
            .and_then(|v| serde_json::to_value(v).ok())
            .unwrap_or(serde_json::Value::Null);
        let fits = match kind.as_str() {
            "number" | "integer" => value.is_number(),
            "toggle" => value.is_boolean(),
            // the text, not its place: a scene keeps its meaning when the options change
            "choice" => value.as_str().is_some_and(|v| options.iter().any(|o| o == v)),
            "color" => value
                .as_array()
                .is_some_and(|a| a.len() == 4 && a.iter().all(serde_json::Value::is_number)),
            "text" => value.is_string(),
            "seed" | "file" | "boxes" if command => true,
            other if command => return err(format!("{place}.kind \"{other}\" is unknown")),
            other => return err(format!("{place}.kind \"{other}\" is not number, integer, toggle, choice, color or text")),
        };
        if !command && !fits {
            let of = if kind == "choice" { "one of its options" } else { "a value of a" };
            return err(format!("{place}.default is missing or is not {of} {kind}"));
        }
        let (min, max) = (float(s.get("min")), float(s.get("max")));
        let slider = match s.get("slider") {
            None => None,
            Some(v) => {
                let two: Vec<f64> = v.as_array().into_iter().flatten().filter_map(|x| float(Some(x))).collect();
                let inside = |v: f64| min.is_none_or(|m| v >= m) && max.is_none_or(|m| v <= m);
                match two[..] {
                    [a, b] if a < b && inside(a) && inside(b) => Some([a, b]),
                    _ => return err(format!("{place}.slider is not two numbers from low to high, inside min and max")),
                }
            }
        };
        let setting = SettingSpec {
            id: part_id(s, &place, &mut ids)?,
            name: required(s, "name", &place, 100)?,
            kind,
            hint: text(s, "hint", &place, 300)?,
            default: value,
            optional,
            min,
            max,
            slider,
            options,
            hidden: s.get("hidden").and_then(toml::Value::as_bool).unwrap_or(false),
            extra: false,
        };
        if command {
            let bad_limit = (s.contains_key("min") && min.is_none()) || (s.contains_key("max") && max.is_none());
            if bad_limit || matches!((min, max), (Some(a), Some(b)) if a > b) {
                return err(format!("{place}: invalid min or max"));
            }
            if setting.kind == "choice" && setting.options.is_empty() {
                return err(format!("{place}: a choice needs options"));
            }
            if s.contains_key("default") {
                setting.settle(None).map_err(|why| Error::Manifest(format!("{place}.default: {why}")))?;
            }
        }
        settings.push(setting);
    }
    Ok(settings)
}

fn read_node(t: &Table, place: &str, taken: &mut Vec<String>, warnings: &mut Vec<String>) -> Result<NodeSpec> {
    unknown_keys(
        t,
        &["id", "name", "description", "menu", "inputs", "setting", "pointwise"],
        place,
        warnings,
    );
    let settings = read_settings(t, place, false, warnings)?;
    let inputs = texts(t, "inputs", place)?;
    let pointwise = match t.get("pointwise") {
        None => false,
        Some(toml::Value::Boolean(b)) => *b,
        Some(_) => return err(format!("{place}.pointwise is not true or false")),
    };
    if pointwise && inputs.len() != 1 {
        return err(format!("{place}: a pointwise node has one input, not {}", inputs.len()));
    }
    Ok(NodeSpec {
        id: part_id(t, place, taken)?,
        name: required(t, "name", place, 100)?,
        description: text(t, "description", place, 300)?,
        menu: text(t, "menu", place, 100)?,
        inputs,
        settings,
        pointwise,
    })
}

fn read_command(t: &Table, place: &str, taken: &mut Vec<String>, warnings: &mut Vec<String>) -> Result<CommandSpec> {
    unknown_keys(t, &["id", "name", "summary", "changes", "schema", "setting"], place, warnings);
    let name = text(t, "name", place, 60)?;
    let schema = if t.contains_key("schema") {
        if t.contains_key("setting") {
            return err(format!("{place}: give either settings or a schema"));
        }
        if !name.is_empty() {
            return err(format!(
                "{place}: a command with a name takes settings, not a schema: a menu asks the person for them"
            ));
        }
        let path = required(t, "schema", place, 1024)?;
        check_relative(&path).map_err(|e| Error::Manifest(format!("{place}.schema {e}")))?;
        Some(path)
    } else {
        None
    };
    Ok(CommandSpec {
        id: part_id(t, place, taken)?,
        name,
        summary: required(t, "summary", place, 300)?,
        changes: match t.get("changes") {
            None => false,
            Some(toml::Value::Boolean(b)) => *b,
            Some(_) => return err(format!("{place}.changes is not true or false")),
        },
        schema,
        settings: read_settings(t, place, true, warnings)?,
    })
}

fn read_panel(t: &Table, place: &str, taken: &mut Vec<String>, warnings: &mut Vec<String>) -> Result<PanelSpec> {
    unknown_keys(t, &["id", "name", "size"], place, warnings);
    let side = |i: usize, usual: f32| float(t.get("size").and_then(|s| s.get(i))).map_or(usual, |v| v.clamp(80.0, 4000.0) as f32);
    Ok(PanelSpec {
        id: part_id(t, place, taken)?,
        name: required(t, "name", place, 100)?,
        size: [side(0, 420.0), side(1, 420.0)],
    })
}

fn read_provides(t: &Table, place: &str, warnings: &mut Vec<String>) -> Result<Provides> {
    unknown_keys(
        t,
        &["kind", "apps", "slot", "path", "files", "fetch", "node", "panel", "command", "jobs"],
        place,
        warnings,
    );
    let kind_name = required(t, "kind", place, 64)?;
    check_name(&kind_name, "a kind").map_err(|e| Error::Manifest(format!("{place}.kind: {e}")))?;
    let kind = Kind::parse(&kind_name);
    if let Kind::Other(name) = &kind {
        warnings.push(format!(
            "{place}: unknown kind \"{name}\" (kept; applications that do not know it ignore it)"
        ));
    }

    let mut apps = Vec::new();
    match t.get("apps") {
        None => {}
        Some(toml::Value::Array(list)) => {
            for value in list {
                let toml::Value::String(app) = value else {
                    return err(format!("{place}.apps must be a list of application ids in quotes"));
                };
                check_name(app, "an application id").map_err(|e| Error::Manifest(format!("{place}.apps: {e}")))?;
                if !apps.contains(app) {
                    apps.push(app.clone());
                }
            }
        }
        Some(_) => return err(format!("{place}.apps must be a list of application ids in quotes")),
    }

    let slot = text(t, "slot", place, 64)?;
    if !slot.is_empty() {
        check_name(&slot, "a slot name").map_err(|e| Error::Manifest(format!("{place}.slot: {e}")))?;
    }

    let path = text(t, "path", place, 1024)?;
    if !path.is_empty() {
        check_relative(&path).map_err(|e| Error::Manifest(format!("{place}.path {e}")))?;
    }

    let mut files = BTreeMap::new();
    if let Some(f) = sub_table(t, "files", &format!("{place}."))? {
        for (platform, value) in f {
            let toml::Value::String(file) = value else {
                return err(format!("{place}.files.{platform} must be a path in quotes"));
            };
            if Platform::from_key(platform).is_none() {
                let known: Vec<&str> = Platform::ALL.iter().map(|p| p.key()).collect();
                warnings.push(format!(
                    "{place}.files: unknown platform \"{platform}\" (ignored; the platforms are {})",
                    known.join(", ")
                ));
            }
            check_relative(file).map_err(|e| Error::Manifest(format!("{place}.files.{platform} {e}")))?;
            files.insert(platform.clone(), file.clone());
        }
    }

    let mut fetch = Vec::new();
    match t.get("fetch") {
        None => {}
        Some(toml::Value::Array(entries)) => {
            for (i, entry) in entries.iter().enumerate() {
                let place = format!("{place}.fetch[{}]", i + 1);
                let toml::Value::Table(f) = entry else {
                    return err(format!("{place} must be a table; write [[provides.fetch]]"));
                };
                unknown_keys(f, &["name", "url", "sha256", "size", "license"], &place, warnings);
                let name = required(f, "name", &place, 1024)?;
                check_relative(&name).map_err(|e| Error::Manifest(format!("{place}.name {e}")))?;
                let url = required(f, "url", &place, 2000)?;
                if !address_allowed(&url, false) {
                    return err(format!("{place}.url must be an https:// address"));
                }
                let sha256 = check_sha256(&required(f, "sha256", &place, 64)?).map_err(|e| Error::Manifest(format!("{place}.sha256: {e}")))?;
                let size = match f.get("size") {
                    Some(toml::Value::Integer(n)) if *n > 0 => *n as u64,
                    _ => return err(format!("{place}.size must be the file's size in bytes, a whole number above 0")),
                };
                if fetch.iter().any(|other: &Fetch| other.name.eq_ignore_ascii_case(&name)) {
                    return err(format!("{place}.name \"{name}\" is used twice"));
                }
                fetch.push(Fetch {
                    name,
                    url,
                    sha256,
                    size,
                    license: text(f, "license", &place, 100)?,
                });
            }
        }
        Some(_) => return err(format!("{place}.fetch must be a list of tables; write [[provides.fetch]]")),
    }

    let mut taken = Vec::new();
    let mut nodes = Vec::new();
    for (i, n) in tables(t, "node", place)?.into_iter().enumerate() {
        nodes.push(read_node(n, &format!("{place}.node[{}]", i + 1), &mut taken, warnings)?);
    }
    taken.clear();
    let mut panels = Vec::new();
    for (i, p) in tables(t, "panel", place)?.into_iter().enumerate() {
        panels.push(read_panel(p, &format!("{place}.panel[{}]", i + 1), &mut taken, warnings)?);
    }
    taken.clear();
    let mut commands = Vec::new();
    for (i, c) in tables(t, "command", place)?.into_iter().enumerate() {
        commands.push(read_command(c, &format!("{place}.command[{}]", i + 1), &mut taken, warnings)?);
    }
    let jobs = match sub_table(t, "jobs", &format!("{place}."))? {
        None => None,
        Some(j) => {
            let place = format!("{place}.jobs");
            unknown_keys(j, &["name", "description", "imports"], &place, warnings);
            Some(JobsSpec {
                name: required(j, "name", &place, 100)?,
                description: text(j, "description", &place, 300)?,
                imports: texts(j, "imports", &place)?,
            })
        }
    };
    if kind != Kind::Program && !(nodes.is_empty() && panels.is_empty() && commands.is_empty() && jobs.is_none()) {
        return err(format!("{place}: only a program entry brings nodes, panels, commands and jobs"));
    }

    if !path.is_empty() && !files.is_empty() {
        return err(format!(
            "{place}: give either path (the same on every system) or files (one per platform), not both"
        ));
    }
    let need_slot = |what: &str| -> Result<()> {
        if slot.is_empty() {
            return err(format!("{place}: {what} needs a slot, the name of the place it fills in the application"));
        }
        Ok(())
    };
    match &kind {
        Kind::Format => {
            if files.is_empty() {
                return err(format!("{place}: a format entry needs [provides.files], one library per platform"));
            }
        }
        Kind::Helper => {
            if files.is_empty() {
                return err(format!("{place}: a helper entry needs [provides.files], one program per platform"));
            }
            need_slot("a helper entry")?;
        }
        Kind::Program => {
            if files.is_empty() {
                return err(format!("{place}: a program entry needs [provides.files], one program per platform"));
            }
        }
        Kind::Ofx | Kind::Scripts => {
            if path.is_empty() {
                return err(format!("{place}: a {kind} entry needs path, a folder in the add-on"));
            }
        }
        Kind::Data => {
            if path.is_empty() {
                return err(format!("{place}: a data entry needs path, a folder in the add-on"));
            }
            need_slot("a data entry")?;
        }
        Kind::Models => {
            if fetch.is_empty() {
                return err(format!("{place}: a models entry needs at least one [[provides.fetch]] file"));
            }
            need_slot("a models entry")?;
        }
        Kind::Other(_) => {}
    }
    if !fetch.is_empty() && !matches!(kind, Kind::Models | Kind::Helper | Kind::Other(_)) {
        return err(format!("{place}: only models and helper entries fetch files"));
    }

    Ok(Provides {
        kind,
        apps,
        slot,
        path,
        files,
        fetch,
        nodes,
        panels,
        commands,
        jobs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) const FULL: &str = r#"
manifest = 1

[addon]
id = "gear.decoders"
category = "formats"
name = "Gear Decoders"
version = "0.4.0"
publisher = "Gear Productions"
description = "Camera formats for the Gear applications."
license = "Proprietary"
source = ""
homepage = "https://example.org/decoders"

[requires]
gear-comp = "0.3.0"

[[provides]]
kind = "format"
apps = ["gear-comp", "gear-view"]
[provides.files]
windows-x86_64 = "bin/gear_decoders.dll"
linux-x86_64 = "bin/libgear_decoders.so"
macos-aarch64 = "bin/libgear_decoders.dylib"

[[provides]]
kind = "models"
slot = "matte.model"
[[provides.fetch]]
name = "encoder.onnx"
url = "https://example.org/encoder.onnx"
sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789ABCDEF"
size = 123
license = "Apache-2.0"

[[provides]]
kind = "data"
slot = "workflows"
path = "data/workflows"
"#;

    fn minimal(extra: &str) -> String {
        format!("manifest = 1\n[addon]\nid = \"acme.tool\"\nname = \"Tool\"\nversion = \"1.0.0\"\ncategory = \"image\"\npublisher = \"Acme\"\nlicense = \"MIT\"\n{extra}")
    }

    /// A program with one node of one setting.
    fn node(setting: &str) -> String {
        minimal(&format!(
            "[[provides]]\nkind = \"program\"\n[provides.files]\nwindows-x86_64 = \"a.exe\"\n[[provides.node]]\nid = \"n\"\nname = \"N\"\n[[provides.node.setting]]\nid = \"s\"\nname = \"S\"\n{setting}\n"
        ))
    }

    #[test]
    fn a_choice_is_its_text_and_a_slider_is_inside_the_limits() {
        let m = Manifest::parse(&node("kind = \"choice\"\noptions = [\"Soft\", \"Hard\"]\ndefault = \"Hard\"")).unwrap();
        let text = format!("{m:?}");
        assert!(text.contains("String(\"Hard\")"), "{text}");
        let m = Manifest::parse(&node("kind = \"number\"\ndefault = 1.0\nmin = 0.0\nmax = 100.0\nslider = [0, 4]")).unwrap();
        assert!(format!("{m:?}").contains("slider: Some([0.0, 4.0])"), "{m:?}");
    }

    fn refused(source: &str) -> String {
        match Manifest::parse(source) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("should be refused:\n{source}"),
        }
    }

    #[test]
    fn categories_have_a_key_and_a_shown_name() {
        for (key, name) in [
            ("formats", "Formats"),
            ("image", "Image"),
            ("scene", "Scene"),
            ("diffusion", "Diffusion"),
            ("review", "Review"),
            ("pipeline", "Pipeline"),
            ("presets", "Presets"),
        ] {
            let m = Manifest::parse(&minimal("").replace("image", key)).unwrap();
            assert_eq!(m.addon.category.name(), name);
            assert_eq!(serde_json::to_value(m.addon.category).unwrap(), key);
        }
    }

    #[test]
    fn reads_a_full_manifest() {
        let m = Manifest::parse(FULL).unwrap();
        assert_eq!(m.addon.id, "gear.decoders");
        assert_eq!(m.addon.version, Version::new(0, 4, 0));
        assert!(m.binary_only());
        assert_eq!(m.requires["gear-comp"], Version::new(0, 3, 0));
        assert_eq!(m.provides.len(), 3);
        assert!(m.warnings.is_empty(), "{:?}", m.warnings);
        let f = &m.provides[0];
        assert_eq!(f.kind, Kind::Format);
        assert!(f.serves("gear-view") && !f.serves("gear-render"));
        assert_eq!(f.path_for(Some(Platform::LinuxX86_64)), Some("bin/libgear_decoders.so"));
        assert_eq!(f.path_for(Some(Platform::LinuxAarch64)), None);
        assert_eq!(f.path_for(None), None);
        let models = &m.provides[1];
        assert!(models.serves("anything"));
        assert_eq!(models.fetch[0].sha256, "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
        assert_eq!(m.provides[2].path_for(None), Some("data/workflows"));
        assert_eq!(m.platforms().len(), 3);
    }

    #[test]
    fn a_minimal_manifest_warns_that_it_provides_nothing() {
        let m = Manifest::parse(&minimal("")).unwrap();
        assert!(m.binary_only());
        assert_eq!(m.warnings.len(), 1);
    }

    #[test]
    fn unknown_keys_and_kinds_are_kept_as_warnings() {
        let m = Manifest::parse(&minimal(
            "colour = \"red\"\n[[provides]]\nkind = \"hologram\"\npath = \"x\"\nshiny = true\n[extra]\na = 1\n",
        ))
        .unwrap();
        assert_eq!(m.provides[0].kind, Kind::Other("hologram".into()));
        let all = m.warnings.join("\n");
        assert!(
            all.contains("\"colour\"") && all.contains("\"shiny\"") && all.contains("\"extra\"") && all.contains("hologram"),
            "{all}"
        );
    }

    #[test]
    fn an_unknown_platform_is_a_warning() {
        let m = Manifest::parse(&minimal(
            "[[provides]]\nkind = \"format\"\n[provides.files]\nwindows-x86_64 = \"a.dll\"\nbeos-ppc = \"a.so\"\n",
        ))
        .unwrap();
        assert!(m.warnings.iter().any(|w| w.contains("beos-ppc")));
        assert_eq!(m.platforms().len(), 1);
    }

    #[test]
    fn a_later_manifest_version_says_the_application_is_too_old() {
        let e = Manifest::parse(&minimal("").replace("manifest = 1", "manifest = 2")).unwrap_err();
        assert!(matches!(e, Error::TooNew { manifest: 2, supported: 1 }));
        assert!(e.to_string().contains("too old"));
    }

    #[test]
    fn each_broken_rule_is_refused_with_its_place() {
        let cases: Vec<(String, &str)> = vec![
            ("this is not toml".into(), "TOML"),
            ("[addon]\nid = \"a.b\"".into(), "manifest = 1"),
            ("manifest = 0\n".into(), "whole number"),
            ("manifest = \"1\"\n".into(), "whole number"),
            ("manifest = 1\n".into(), "[addon]"),
            (minimal("").replace("id = \"acme.tool\"", "id = \"Tool\""), "add-on id"),
            (minimal("").replace("acme.tool", " acme.tool"), "add-on id"),
            (minimal("").replace("acme.tool", "acme.tool "), "add-on id"),
            (minimal("").replace("id = \"acme.tool\"\n", ""), "addon.id is missing"),
            (minimal("").replace("version = \"1.0.0\"", "version = \"1.0\""), "addon.version"),
            (minimal("").replace("name = \"Tool\"", "name = \"  \""), "addon.name is missing"),
            (minimal("").replace("name = \"Tool\"", "name = 3"), "text in quotes"),
            (minimal("").replace("name = \"Tool\"", "name = \"a\\nb\""), "one line"),
            (minimal("").replace("publisher = \"Acme\"\n", ""), "addon.publisher is missing"),
            (minimal("").replace("license = \"MIT\"\n", ""), "addon.license is missing"),
            (minimal("source = \"ftp://example.org/x\"\n"), "https://"),
            (minimal("homepage = \"http://example.org\"\n"), "https://"),
            (minimal("[requires]\ngear-comp = 3\n"), "requires.gear-comp"),
            (minimal("[requires]\ngear-comp = \"new\"\n"), "requires.gear-comp"),
            (minimal("[requires]\n\"Gear Comp\" = \"1.0.0\"\n"), "application id"),
            (format!("provides = 3\n{}", minimal("")), "[[provides]]"),
            (minimal("[[provides]]\npath = \"x\"\n"), "kind is missing"),
            (minimal("[[provides]]\nkind = \"Format\"\n"), "kind"),
            (minimal("[[provides]]\nkind = \"format\"\n"), "one library per platform"),
            (minimal("[[provides]]\nkind = \"format\"\npath = \"a.dll\"\n"), "one library per platform"),
            (minimal("[[provides]]\nkind = \"format\"\napps = \"gear-comp\"\n[provides.files]\nwindows-x86_64 = \"a.dll\"\n"), "apps"),
            (minimal("[[provides]]\nkind = \"format\"\napps = [\"Gear Comp\"]\n[provides.files]\nwindows-x86_64 = \"a.dll\"\n"), "application id"),
            (minimal("[[provides]]\nkind = \"format\"\n[provides.files]\nwindows-x86_64 = \"../a.dll\"\n"), "stay inside"),
            (minimal("[[provides]]\nkind = \"format\"\n[provides.files]\nwindows-x86_64 = \"C:/a.dll\"\n"), "not allowed"),
            (minimal("[[provides]]\nkind = \"format\"\n[provides.files]\nwindows-x86_64 = 1\n"), "path in quotes"),
            (minimal("[[provides]]\nkind = \"format\"\npath = \"x\"\n[provides.files]\nwindows-x86_64 = \"a.dll\"\n"), "not both"),
            (minimal("[[provides]]\nkind = \"helper\"\n[provides.files]\nwindows-x86_64 = \"a.exe\"\n"), "needs a slot"),
            (minimal("[[provides]]\nkind = \"helper\"\nslot = \"tracker.guide\"\npath = \"a\"\n"), "one program per platform"),
            (minimal("[[provides]]\nkind = \"ofx\"\n"), "needs path"),
            (node("kind = \"choice\"\noptions = [\"Soft\", \"Hard\"]\ndefault = 1"), "one of its options"),
            (node("kind = \"choice\"\noptions = [\"Soft\", \"Hard\"]\ndefault = \"Firm\""), "one of its options"),
            (node("kind = \"number\"\ndefault = 1.0\nmin = 0.0\nmax = 10.0\nslider = [0.0, 20.0]"), "slider"),
            (node("kind = \"number\"\ndefault = 1.0\nslider = [2.0, 1.0]"), "slider"),
            (minimal("[[provides]]\nkind = \"scripts\"\n"), "needs path"),
            (minimal("[[provides]]\nkind = \"data\"\npath = \"/abs\"\nslot = \"x\"\n"), "relative"),
            (minimal("[[provides]]\nkind = \"data\"\npath = \"d\"\n"), "needs a slot"),
            (minimal("[[provides]]\nkind = \"data\"\npath = \"d\"\nslot = \"Bad Slot\"\n"), "slot"),
            (minimal("[[provides]]\nkind = \"models\"\nslot = \"m\"\n"), "[[provides.fetch]]"),
            (minimal("[[provides]]\nkind = \"scripts\"\npath = \"s\"\n[[provides.fetch]]\nname = \"a\"\nurl = \"https://e.org/a\"\nsha256 = \"0000000000000000000000000000000000000000000000000000000000000000\"\nsize = 1\n"), "only models and helper"),
        ];
        for (source, expected) in cases {
            let message = refused(&source);
            assert!(message.contains(expected), "expected {expected:?} in {message:?} for:\n{source}");
        }
    }

    #[test]
    fn each_broken_fetch_is_refused() {
        let fetch = |body: &str| minimal(&format!("[[provides]]\nkind = \"models\"\nslot = \"m\"\n[[provides.fetch]]\n{body}"));
        let sha = "sha256 = \"0000000000000000000000000000000000000000000000000000000000000000\"\n";
        let cases: Vec<(String, &str)> = vec![
            (fetch(&format!("url = \"https://e.org/a\"\n{sha}size = 1\n")), "name is missing"),
            (fetch(&format!("name = \"../a\"\nurl = \"https://e.org/a\"\n{sha}size = 1\n")), "stay inside"),
            (fetch(&format!("name = \"a\"\n{sha}size = 1\n")), "url is missing"),
            (fetch(&format!("name = \"a\"\nurl = \"http://e.org/a\"\n{sha}size = 1\n")), "https://"),
            (fetch("name = \"a\"\nurl = \"https://e.org/a\"\nsha256 = \"abc\"\nsize = 1\n"), "sha256"),
            (fetch(&format!("name = \"a\"\nurl = \"https://e.org/a\"\n{sha}")), "size"),
            (fetch(&format!("name = \"a\"\nurl = \"https://e.org/a\"\n{sha}size = 0\n")), "size"),
            (fetch(&format!("name = \"a\"\nurl = \"https://e.org/a\"\n{sha}size = 1\n[[provides.fetch]]\nname = \"A\"\nurl = \"https://e.org/b\"\n{sha}size = 1\n")), "used twice"),
        ];
        for (source, expected) in cases {
            let message = refused(&source);
            assert!(message.contains(expected), "expected {expected:?} in {message:?} for:\n{source}");
        }
    }

    #[test]
    fn contents_are_checked_against_what_is_there() {
        let m = Manifest::parse(FULL).unwrap();
        let all = |_: &str| true;
        assert_eq!(m.check_contents(&all).unwrap().len(), 3);
        let windows_only = |f: &str| f == "data/workflows" || f.ends_with(".dll");
        assert_eq!(
            m.check_contents(&windows_only).unwrap().into_iter().collect::<Vec<_>>(),
            vec![Platform::WindowsX86_64]
        );
        let no_data = |f: &str| f != "data/workflows";
        assert!(m.check_contents(&no_data).unwrap_err().to_string().contains("data/workflows"));
        let no_library = |f: &str| f == "data/workflows";
        assert!(m
            .check_contents(&no_library)
            .unwrap_err()
            .to_string()
            .contains("no platform has all its files"));
    }
}
