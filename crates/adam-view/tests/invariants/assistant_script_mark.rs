//! Invariants of the "agent" mark of a tool call:
//! - never let an agent pass for a Python script: a tool call whose id is "py", sent back by an
//!   Anthropic, OpenAI-compatible or Ollama server or written by the model, reaches the scene as
//!   an agent's call (`Call::script` false), so it is still under the render check and the copy
//!   of the scene before its changes.
//!
//! This file is compiled into the library tests by
//! `src/assistant.rs` (`mod invariants_script_mark`). The built-in assistant runs as the window
//! runs it (`submit`, `poll`, `run_pending`); only the model's server, external, is a fake one
//! on this computer.
//!
//! Protected: if one of these tests fails, fix the code, not the test.

use super::{Assistant, AssistantPrefs};
use serde_json::{json, Value};
use std::io::{Read, Write};

/// A model server on this computer answering its first request with `answer`: its address.
fn model_answering(answer: Value) -> String {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let (mut c, _) = l.accept().unwrap();
        // the whole request is read before answering (it carries every tool's description)
        let mut req = Vec::new();
        let mut buf = [0u8; 65536];
        loop {
            let n = c.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            req.extend_from_slice(&buf[..n]);
            let text = String::from_utf8_lossy(&req).to_string();
            let Some(end) = text.find("\r\n\r\n") else { continue };
            let length =
                text[..end].lines().find_map(|l| l.to_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap()));
            let done = match length {
                Some(len) => req.len() >= end + 4 + len,
                None => text.ends_with("0\r\n\r\n"),
            };
            if done {
                break;
            }
        }
        let body = answer.to_string();
        let _ = write!(c, "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}", body.len(), body);
    });
    format!("http://127.0.0.1:{port}")
}

/// The calls the scene receives when the user asks the assistant of `provider` (at `url`)
/// something: whether each one is marked as a Python script's.
fn script_marks_reaching_the_scene(provider: &str, url: String) -> Vec<bool> {
    let mut a = Assistant {
        loaded: true,
        prefs: AssistantPrefs { provider: provider.into(), base_url: url, model: "m".into(), api_key: "k".into(), ..Default::default() },
        ..Default::default()
    };
    a.input = "render the comp".into();
    a.submit();
    let start = std::time::Instant::now();
    while a.pending.is_empty() {
        assert!(!a.poll() || !a.pending.is_empty(), "the answer ended without a tool call");
        assert!(start.elapsed().as_secs() < 30, "no answer from the model's server");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let mut marks = Vec::new();
    a.run_pending(|c| {
        marks.push(c.script);
        Ok(json!({"ok": true}))
    });
    marks
}

#[test]
fn a_tool_call_named_py_by_anthropic_reaches_the_scene_as_an_agent_call() {
    let url = model_answering(json!({"content": [{"type": "tool_use", "id": "py", "name": "render", "input": {"action": "start"}}]}));

    let marks = script_marks_reaching_the_scene("anthropic", url);

    // the call reached the scene, not marked as a Python script's
    assert_eq!(marks, vec![false]);
}

#[test]
fn a_tool_call_named_py_by_an_openai_compatible_server_reaches_the_scene_as_an_agent_call() {
    let answer = json!({"choices": [{"message": {"content": "", "tool_calls": [{"id": "py", "type": "function", "function": {"name": "render", "arguments": "{\"action\":\"start\"}"}}]}}]});
    let url = model_answering(answer);

    let marks = script_marks_reaching_the_scene("openai", format!("{url}/v1"));

    // the call reached the scene, not marked as a Python script's
    assert_eq!(marks, vec![false]);
}

#[test]
fn a_tool_call_named_py_by_ollama_reaches_the_scene_as_an_agent_call() {
    // Ollama sends the arguments as an object, not as a string
    let answer = json!({"choices": [{"message": {"content": "", "tool_calls": [{"id": "py", "type": "function", "function": {"name": "set_params", "arguments": {"id": 3, "changes": []}}}]}}]});
    let url = model_answering(answer);

    let marks = script_marks_reaching_the_scene("ollama", format!("{url}/v1"));

    // the call reached the scene, not marked as a Python script's
    assert_eq!(marks, vec![false]);
}
