//! The commands add-ons declare (`[[provides.command]]`), listed and run for agents, scripts,
//! menus and other add-ons: the tools `addon_commands` and `addon_command`. A command needs no
//! panel open; its program is the one the panels, the nodes and the tasks use.

use crate::addon_programs::{self as programs, gear_addon_live};
use crate::addons;
use crate::agent::Catalog;
use crate::Engine;
use gear_addon_live::commands;
use gear_addon_live::{CommandError, CommandResult};
use serde_json::{json, Value};
use std::time::Duration;

/// How long a command may take: starting a server and loading its models is one.
pub const LIMIT: Duration = Duration::from_secs(900);

/// The add-ons in use that have commands, with their arguments. Read from their files: no
/// program is started.
pub fn list() -> CommandResult {
    commands::catalog(&addons::session().scan.addons, Some(addons::app()))
}

/// Runs `addon_command {addon, command, arguments}` and waits for its answer: on a thread of its
/// own, while the application answers what the program asks ([`programs::running`]).
pub fn run(args: &Value, limit: Duration) -> CommandResult {
    let text = |key: &str| args[key].as_str().ok_or_else(|| CommandError::bad_argument(format!("\"{key}\" must be a text")));
    let (id, name) = (text("addon")?, text("command")?);
    let app = Some(addons::app());
    let addon = addons::session().scan.get(id).filter(|a| a.usable()).ok_or_else(|| commands::unavailable(id))?;
    let program = commands::program(addon, app, name)?;
    let session = programs::session_of(id).ok_or_else(|| commands::unavailable(id))?;
    session.command(&program.commands, name, &args["arguments"], limit)
}

/// [`run`] for an agent: the answer also says how often the program was started (`session`, the
/// number [`programs::sessions`] gives). A caller that sees it change knows the program lost what
/// it held. Left out when the program answers a `session` of its own.
pub fn call(args: &Value, limit: Duration) -> CommandResult {
    let mut answer = run(args, limit)?;
    let session = args["addon"].as_str().and_then(programs::session_of);
    if let (Some(s), Some(o)) = (session, answer.as_object_mut()) {
        o.entry("session").or_insert(s.starts().into());
    }
    Ok(answer)
}

/// [`call`] where no window answers the programs meanwhile (`--agent`, a render's steps): this
/// thread, the scene's, tells them the scene and runs the commands they ask of Gear Comp. What
/// needs a window is refused.
pub fn run_here(e: &mut Engine, catalog: &Catalog, args: &Value) -> CommandResult {
    std::thread::scope(|s| {
        let work = s.spawn(|| call(args, LIMIT));
        while !work.is_finished() {
            for (_, session) in programs::running() {
                for call in session.take_calls() {
                    let answer = match call.method.as_str() {
                        "command" => call.command().and_then(|(name, args)| Ok(crate::agent::call(e, catalog, name, args)?)),
                        "commands" => Ok(json!(offered())),
                        other => Err(CommandError::new("no_window", format!("\"{other}\" needs Gear Comp's window"))),
                    };
                    session.answer(call.id, answer.map(|v| (v, Vec::new())));
                }
                session.set_state(&state(e));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        work.join().unwrap_or_else(|_| Err("the command stopped unexpectedly".into()))
    })
}

/// What a program is told of the scene where there is no window.
fn state(e: &Engine) -> Value {
    let document = Some(&e.scene_name).filter(|n| !n.is_empty());
    json!({"document": document, "frame": e.graph.frame, "playing": false, "node": null, "picture": null})
}

/// A refusal as the tools say it: its code, its words, what to do.
pub fn told(e: &CommandError) -> String {
    format!("{}: {e}", e.code)
}

/// Whether an add-on's program may run an agents' tool: not the one that opens and closes panels,
/// its own among them.
pub fn for_programs(tool: &str) -> bool {
    tool != "panel"
}

/// The commands an add-on may ask of Gear Comp: the agents' tools (see [`for_programs`]).
pub fn offered() -> Vec<gear_addon_live::CommandInfo> {
    let info = |(name, summary, schema): (&str, &str, Value)| gear_addon_live::CommandInfo {
        name: name.into(),
        summary: summary.into(),
        changes: changes(name),
        schema,
        ..Default::default()
    };
    crate::agent::tool_specs().into_iter().filter(|(name, ..)| for_programs(name)).map(info).collect()
}

/// The tools that write no file and leave the scene as it is (what is shown, selected or said may
/// change).
const READS: &[&str] = &[
    "scene_overview",
    "node_details",
    "node_types",
    "find_nodes",
    "image_stats",
    "compare_images",
    "pick_pixel",
    "highlight_nodes",
    "highlight_ui",
    "list_ui",
    "start_tour",
    "clear_highlights",
    "list_scenes",
    "selected_nodes",
    "select_nodes",
    "set_in_out",
    "set_frame",
    "playback",
    "viewer_settings",
    "scripting_reference",
    "script_editor",
    "checkpoint",
    "list_checkpoints",
    "kernel_check",
    "kernel_test",
    "matte_status",
    "farm_status",
    "addon_commands",
    "panel",
];

/// Whether a tool writes files or changes the scene. A name it does not know: yes.
pub fn changes(tool: &str) -> bool {
    !READS.contains(&tool)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tools_are_the_shared_ones() {
        let specs = crate::agent::tool_specs();
        for shared in commands::table() {
            let ours = specs.iter().find(|(name, ..)| *name == shared.name).unwrap_or_else(|| panic!("no tool {}", shared.name));
            assert_eq!(ours.2, shared.schema, "{}", shared.name);
            assert_eq!(changes(ours.0), shared.changes, "{}", shared.name);
        }
        for r in READS {
            assert!(specs.iter().any(|(name, ..)| name == r), "{r} is no tool");
        }
        assert!(offered().iter().all(|c| c.name != "panel") && specs.iter().any(|(name, ..)| *name == "panel"));
        for w in ["set_params", "save_scene", "render", "export_pixels", "run_python", "nope"] {
            assert!(changes(w), "{w}");
        }
    }

    #[test]
    fn a_command_of_nobody_is_refused_with_its_reason() {
        let code = |args: Value| run(&args, LIMIT).unwrap_err().code;
        assert_eq!(code(json!({})), "bad_argument");
        assert_eq!(code(json!({"addon": "no.body", "command": "x", "arguments": {}})), "unknown_addon");
        assert_eq!(list().unwrap(), json!({"addons": []}));
    }
}
