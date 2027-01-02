//! Headless agent: replays agent tool calls on a scene, without a window.
//!
//! `gear-comp --agent <scene.gcomp> <script.json>`: the script is a JSON array of steps
//! `{"tool": name, "args": {...}, "label": optional}`. A string argument "$label.path"
//! (dots between keys or indices) is replaced by that value of an earlier step's result.
//! Extra steps: `{"tool": "save", "args": {"label": "..."}}` saves a copy in the Agent folder
//! next to the scene (never over the scene). One line per step on stdout (and one for the
//! opened scene first), its JSON wrapped by `scene_data::wrap` as every agent's tool answer.
//! `run_python` steps run only with `--allow-python` (after the two files): the script host then
//! calls the tools on this headless scene through a private bridge.

use adam_engine::{agent, scene_edit, Engine};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// A scene opened as the interface does (shared with the farm render, `gear-comp --scene`).
pub fn load_scene(e: &mut Engine, scene: &Path) -> anyhow::Result<Vec<String>> {
    adam_render::load_scene(e, scene)
}

/// `gear-comp --agent-chat <scene.gcomp> <provider> <model> <address> <message>`: one request
/// to the assistant without a window (the key, if any, from GEAR_COMP_ASSISTANT_KEY); the scene is
/// changed in memory only, the conversation printed.
pub fn run_chat(args: &[String]) -> anyhow::Result<()> {
    serve_without_window();
    let [scene, provider, model, url, message] = args else {
        anyhow::bail!("usage: gear-comp --agent-chat <scene.gcomp> <provider> <model> <address> <message>");
    };
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    // no window serves the Add-on Task runs here: run_workflow waits for them
    e.workflow_blocking = true;
    load_scene(&mut e, Path::new(scene))?;
    let catalog = crate::graph_ui::agent_catalog(&e);
    let mut a = crate::assistant::Assistant::default();
    a.prefs = crate::assistant::AssistantPrefs { provider: provider.clone(), model: model.clone(), base_url: url.clone(), api_key: std::env::var("GEAR_COMP_ASSISTANT_KEY").unwrap_or_default(), live: false, ollama_url: String::new(), panel_open: false, python: false };
    a.input = message.clone();
    a.submit();
    let t0 = std::time::Instant::now();
    loop {
        if a.poll() {
            break;
        }
        if !a.pending.is_empty() {
            a.run_pending(|c| agent::call(&mut e, &catalog, &c.name, &c.args));
        }
        a.serve_bridge(|c| agent::call(&mut e, &catalog, &c.name, &c.args));
        if t0.elapsed().as_secs() > 900 {
            anyhow::bail!("too long");
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    for l in &a.lines {
        match l {
            crate::assistant::Line::User(s) => say!("[me] {s}"),
            crate::assistant::Line::Model(s) => say!("[assistant] {s}"),
            crate::assistant::Line::Tool { summary, ok } => say!("  [tool {}] {summary}", if *ok { "ok" } else { "FAILED" }),
            crate::assistant::Line::Info(s) => say!("  [info] {s}"),
            crate::assistant::Line::Error(s) => say!("  [error] {s}"),
            crate::assistant::Line::Done(s) => say!("  [done] {s}"),
        }
    }
    say!("nodes after: {}", e.graph.ids().count());
    Ok(())
}

/// What every way of serving the agent's tools without a window gives the engine first, here as
/// in adam-render (`adam_render::matte_model::install`): the Matte model for matte_track, and
/// the masks add-on's helper program handed to it as in the window. (--call and --mcp send
/// the tools to the open window, whose Matte panel runs them.)
fn serve_without_window() {
    adam_render::matte_model::install();
    let _ = crate::addons_ai::masks_missing();
}

pub fn run(args: &[String]) -> anyhow::Result<()> {
    serve_without_window();
    let allow_python = args.iter().any(|a| a == "--allow-python");
    let files: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let (Some(scene), Some(script)) = (files.first(), files.get(1)) else {
        anyhow::bail!("usage: gear-comp --agent <scene.gcomp> <script.json> [--allow-python]");
    };
    let scene = PathBuf::from(scene);
    let steps: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(script)?)?;
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    // no window serves the Add-on Task runs here: run_workflow waits for them
    e.workflow_blocking = true;
    let missing = load_scene(&mut e, &scene)?;
    say!("{}", crate::scene_data::wrap(&Ok(json!({"opened": scene, "nodes": e.graph.ids().count(), "missing_files": missing}))));
    let catalog = crate::graph_ui::agent_catalog(&e);
    // the script host, started at the first run_python
    let mut python: Option<adam_engine::script_host::Session> = None;
    let mut extra = |e: &mut Engine, tool: &str, a: &Value| match tool {
        "save" => {
            e.resolve_reads();
            let label = a.get("label").and_then(Value::as_str).unwrap_or("etat");
            Some(agent::save_agent_copy(&e.graph, &scene, label).map(|p| json!({"saved": p})))
        }
        "run_python" if !allow_python => {
            Some(Err("run_python is refused in gear-comp --agent unless --allow-python is given (the code runs with your rights on this computer)"
                .to_string()))
        }
        "run_python" => Some(run_python(&mut python, e, &catalog, a)),
        _ => None,
    };
    let mut report = |d: scene_edit::Done| match d.result {
        Ok(v) => say!("{}", crate::scene_data::wrap(&Ok(json!({"step": d.index, "tool": d.tool, "result": v})))),
        // the line keeps its {"step", "tool", "error"} shape: the error's text is inside it, escaped like any scene text
        Err(err) => say!("{}", crate::scene_data::wrap(&Ok(json!({"step": d.index, "tool": d.tool, "error": err})))),
    };
    scene_edit::run_steps(&mut e, &catalog, &steps, false, &mut extra, &mut report).map_err(anyhow::Error::msg)
}

/// One run_python step: the script (started if needed) runs with its tool calls served on the
/// headless engine; its answer as the tool gives it in the window.
fn run_python(session: &mut Option<adam_engine::script_host::Session>, e: &mut adam_engine::Engine, catalog: &agent::Catalog, a: &Value) -> Result<Value, String> {
    let code = a.get("code").and_then(Value::as_str).ok_or("missing argument “code” (the Python code to run)")?;
    let timeout = a.get("timeout_s").and_then(Value::as_f64).filter(|v| *v > 0.0).unwrap_or(60.0).min(900.0);
    if session.as_ref().is_none_or(|s| s.exited().is_some()) {
        *session = Some(adam_engine::script_host::Session::start()?);
    }
    let s = session.as_mut().unwrap();
    let id = s.host.run_code(code, 1);
    let r = s.wait(id, std::time::Duration::from_secs_f64(timeout), &mut |name: &str, args: &Value| agent::call(e, catalog, name, args));
    // what the scripts logged outside their output (warnings, registrations refused)
    for n in s.take_notes() {
        if let adam_engine::script_host::FromHost::Log { level, text } = n {
            // a log can quote the scene (a node name, a path, an error): written between the tags like every other line
            note!("{}", crate::scene_data::wrap(&Ok(json!({"python": level, "log": text}))));
        }
    }
    Ok(r.to_tool_value())
}

#[cfg(test)]
mod tests {
    use adam_render::matte_model::installs_on_this_thread as installs;

    /// Each way gear-comp serves the agent's tools without a window (--agent, --agent-chat)
    /// gives the engine the Matte model first, before it reads its arguments: matte_track never
    /// meets an engine without it. (--call and --mcp only pass the tools to the open window.)
    #[test]
    fn every_entry_point_without_a_window_gives_the_matte_model() {
        let before = installs();
        assert!(super::run_chat(&[]).is_err());
        let chat = installs();
        assert!(chat > before, "--agent-chat");
        assert!(super::run(&[]).is_err());
        assert!(installs() > chat, "--agent");
    }
}
