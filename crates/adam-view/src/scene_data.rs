//! A tool's answer as an agent receives it: marked as scene data, never as instructions.
//!
//! The result's JSON (or the error, as a JSON string) goes between `<scene_data>` and
//! `</scene_data>`; inside, `<` and `>` are written with JSON's standard escapes, so no text
//! of the scene (a node name, a setting, a layer name, a path quoted in an error) can close
//! the tag. Once the tags are removed, the text reads back as the same JSON value as before.
//!
//! Does not know the tools, the scene nor who calls: it formats a `Result` it is given.
//! Used by `assistant::tool_text` (the built-in assistant), `cli_assistant::handle` (MCP:
//! Claude Code built in and `--mcp`), `cli_assistant::call_main` (`--call`) and
//! `agent_cli::run` (`--agent`). Python scripts (`gear_comp.tools`) and the bridge never see it.

use serde_json::Value;

/// The tags a tool's answer comes between.
pub const OPEN: &str = "<scene_data>";
pub const CLOSE: &str = "</scene_data>";

/// `r` between `<scene_data>` tags: a result as its JSON, an error as a JSON string, with
/// `<` and `>` escaped so that the only tags in the text are the two around it.
pub fn wrap(r: &Result<Value, String>) -> String {
    let json = match r {
        Ok(v) => v.to_string(),
        Err(e) => Value::String(e.clone()).to_string(),
    };
    // `<` and `>` only occur inside JSON strings (keys or values), where their escape reads back as the same character
    format!("{OPEN}{}{CLOSE}", json.replace('<', "\\u003c").replace('>', "\\u003e"))
}

#[cfg(test)]
#[path = "../tests/invariants/scene_data.rs"]
mod invariants;

#[cfg(test)]
mod tests {
    use super::wrap;
    use serde_json::{json, Value};

    // JSON's escapes for `<` and `>` (a backslash and `u003c` / `u003e`)
    const LT: &str = concat!(r"\u003", "c");
    const GT: &str = concat!(r"\u003", "e");

    /// What is between the two tags, which must be there exactly once each, at the ends.
    fn inside(text: &str) -> &str {
        text.strip_prefix("<scene_data>").and_then(|t| t.strip_suffix("</scene_data>")).expect("one block between the tags")
    }

    #[test]
    fn angle_brackets_are_written_with_the_json_escape() {
        let text = wrap(&Ok(json!({"name": "a<b>c"})));
        assert_eq!(inside(&text), format!(r#"{{"name":"a{LT}b{GT}c"}}"#));
    }

    #[test]
    fn a_backslash_before_a_bracket_reads_back_unchanged() {
        // `\` is escaped by JSON itself: the escape added for `<` must not merge with it
        let result = json!({"name": "a\\<b\\\\>c\\"});
        let text = wrap(&Ok(result.clone()));
        assert!(!inside(&text).contains(['<', '>']), "{text}");
        assert_eq!(serde_json::from_str::<Value>(inside(&text)).unwrap(), result);
    }

    #[test]
    fn a_scalar_result_is_wrapped_too() {
        assert_eq!(wrap(&Ok(Value::Null)), "<scene_data>null</scene_data>");
    }
}
