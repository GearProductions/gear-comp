//! The two entries for an application's command table. Discovery reads only the add-on's files.

use crate::host::Session;
use crate::{json, CommandError, CommandInfo, CommandResult, CommandSpec, SettingSpec, Value};
use gear_addon::{App, Installed, Kind, Provided, Store};
use std::time::Duration;

fn property(s: &SettingSpec) -> Value {
    let mut p = match s.kind.as_str() {
        "toggle" => json!({"type": "boolean"}),
        "choice" => json!({"type": "string", "enum": s.options}),
        "text" | "file" => json!({"type": "string"}),
        "color" => json!({"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}),
        "seed" => json!({"type": "integer", "minimum": gear_addon::NEW_SEED}),
        "boxes" => json!({"type": "array", "items": {
            "type": "object", "required": ["id", "text", "rect"], "properties": {
                "id": {"type": "string", "minLength": 1}, "text": {"type": "string"},
                "rect": {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "number", "minimum": 0, "maximum": 1}}
            }
        }}),
        _ => {
            let mut p = json!({"type": s.kind});
            if let Some(min) = s.min {
                p["minimum"] = json!(min);
            }
            if let Some(max) = s.max {
                p["maximum"] = json!(max);
            }
            p
        }
    };
    p["title"] = json!(s.name);
    if !s.hint.is_empty() {
        p["description"] = json!(s.hint);
    }
    if !s.default.is_null() {
        p["default"] = s.default.clone();
    }
    p
}

fn schema(addon: &Installed, command: &CommandSpec) -> CommandResult {
    if let Some(path) = &command.schema {
        let bytes = std::fs::read(addon.dir.join(path)).map_err(|e| format!("reading {path}: {e}"))?;
        return serde_json::from_slice(&bytes).map_err(|e| format!("{path}: {e}").into());
    }
    let properties: Value = command.settings.iter().map(|s| (s.id.clone(), property(s))).collect();
    let required: Vec<_> = command
        .settings
        .iter()
        .filter(|s| !s.optional && s.default.is_null())
        .map(|s| &s.id)
        .collect();
    Ok(json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false}))
}

/// Commands of an installed add-on for this application. The tool passes None for all applications.
pub fn list(addon: &Installed, app: Option<&App>) -> Result<Vec<CommandInfo>, CommandError> {
    let mut infos = Vec::new();
    for program in addon.provided(app, &Kind::Program) {
        for command in program.commands {
            infos.push(CommandInfo {
                schema: schema(addon, &command)?,
                name: command.id,
                title: command.name,
                summary: command.summary,
                changes: command.changes,
            });
        }
    }
    Ok(infos)
}

/// The answer to `addon_commands`. An add-on whose commands cannot be read has an `error`; the others are listed.
pub fn catalog(installed: &[Installed], app: Option<&App>) -> CommandResult {
    let mut addons = Vec::new();
    for addon in installed {
        let mut entry = json!({"id": addon.id(), "name": addon.manifest.addon.name});
        match list(addon, app) {
            Ok(commands) if commands.is_empty() => continue,
            Ok(commands) => entry["commands"] = json!(commands),
            Err(e) => {
                entry["commands"] = json!([]);
                entry["error"] = json!(e);
            }
        }
        addons.push(entry);
    }
    Ok(json!({"addons": addons}))
}

/// Find the program that owns a command, without starting it.
pub fn program(addon: &Installed, app: Option<&App>, name: &str) -> Result<Provided, CommandError> {
    addon
        .provided(app, &Kind::Program)
        .into_iter()
        .find(|p| p.commands.iter().any(|c| c.id == name))
        .ok_or_else(|| CommandError::unknown(name))
}

fn object(arguments: &Value) -> Result<&serde_json::Map<String, Value>, CommandError> {
    arguments
        .as_object()
        .ok_or_else(|| CommandError::bad_argument("arguments must be a JSON object"))
}

/// A checked command, ready to run on its program's session.
pub struct Prepared<'a> {
    pub(crate) name: &'a str,
    pub(crate) arguments: Value,
}

/// Check a call without starting the program, so a whole list can be checked in advance.
pub fn prepare<'a>(commands: &[CommandSpec], name: &'a str, arguments: &Value) -> Result<Prepared<'a>, CommandError> {
    let spec = commands.iter().find(|c| c.id == name).ok_or_else(|| CommandError::unknown(name))?;
    Ok(Prepared {
        name,
        arguments: settle(spec, arguments)?,
    })
}

fn settle(command: &CommandSpec, arguments: &Value) -> CommandResult {
    let given = object(arguments)?;
    if command.schema.is_some() {
        return Ok(arguments.clone());
    }
    for key in given.keys() {
        if !command.settings.iter().any(|s| s.id == *key) {
            return Err(CommandError::bad_argument(format!("unknown argument \"{key}\"")));
        }
    }
    let mut settled = json!({});
    for s in &command.settings {
        let value = given.get(&s.id);
        if value.is_none() && s.default.is_null() {
            if s.optional {
                continue;
            }
            return Err(CommandError::bad_argument(format!("missing argument \"{}\"", s.id)));
        }
        settled[&s.id] = s.settle(value).map_err(CommandError::bad_argument)?;
    }
    Ok(settled)
}

/// Add these entries once, however many add-ons are installed.
pub fn table() -> [CommandInfo; 2] {
    [
        CommandInfo {
            name: "addon_commands".into(),
            title: String::new(),
            summary: "List enabled add-ons and their commands".into(),
            schema: json!({"type": "object", "properties": {}, "additionalProperties": false}),
            changes: false,
        },
        CommandInfo {
            name: "addon_command".into(),
            title: String::new(),
            summary: "Run an add-on command with its arguments".into(),
            schema: json!({
                "type": "object", "additionalProperties": false, "required": ["addon", "command", "arguments"],
                "properties": {"addon": {"type": "string"}, "command": {"type": "string"}, "arguments": {"type": "object"}}
            }),
            changes: true,
        },
    ]
}

/// Dispatch either entry on a worker thread. Supply a clone of the session used by the panels.
pub fn run(store: &Store, name: &str, arguments: &Value, limit: Duration, session: impl FnOnce(&Installed, &Provided) -> Session) -> CommandResult {
    let args = object(arguments)?;
    let app = Some(&store.app);
    match name {
        "addon_commands" => {
            if let Some(key) = args.keys().next() {
                return Err(CommandError::bad_argument(format!("unknown argument \"{key}\"")));
            }
            catalog(&store.scan().addons, app)
        }
        "addon_command" => {
            for key in args.keys() {
                if !matches!(key.as_str(), "addon" | "command" | "arguments") {
                    return Err(CommandError::bad_argument(format!("unknown argument \"{key}\"")));
                }
            }
            let text = |key: &str| {
                arguments[key]
                    .as_str()
                    .ok_or_else(|| CommandError::bad_argument(format!("\"{key}\" must be a string")))
            };
            let id = text("addon")?;
            let command = text("command")?;
            let scan = store.scan();
            let addon = scan.get(id).filter(|a| a.usable()).ok_or_else(|| unavailable(id))?;
            let program = program(addon, app, command)?;
            session(addon, &program).command(&program.commands, command, &arguments["arguments"], limit)
        }
        _ => Err(CommandError::unknown(name)),
    }
}

pub fn unavailable(id: &str) -> CommandError {
    CommandError::new("unknown_addon", format!("no enabled add-on \"{id}\" is available"))
}
