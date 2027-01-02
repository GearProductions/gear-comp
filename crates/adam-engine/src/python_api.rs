//! The Python API generated from the agent tools: `gear_comp/tools.py` (one function per tool, its
//! description as docstring) and `gear_comp/tools.pyi` (typed stubs), both checked into
//! `python/gear_comp`, and the scripting reference served by the `scripting_reference` tool.
//!
//! The tools are described once, in `agent::tool_specs`. After a tool change, write the files
//! again with `GEAR_COMP_BLESS=1 cargo test -p adam-engine python_api` (from the repository root); without it the
//! test fails while the files differ from what the tools give.

use serde_json::Value;

/// Tools left out of the Python functions: `run_python` is the script host itself.
const NOT_IN_PYTHON: &[&str] = &["run_python"];

const KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
];

/// A tool argument as a Python parameter name (`from` → `from_`).
pub fn py_name(arg: &str) -> String {
    if KEYWORDS.contains(&arg) {
        format!("{arg}_")
    } else {
        arg.to_string()
    }
}

/// One argument of a tool: name, required, schema.
struct Arg<'a> {
    name: &'a str,
    required: bool,
    schema: &'a Value,
}

/// Required arguments first, in the order the schema requires them, then the optional ones.
fn args_of(schema: &Value) -> Vec<Arg<'_>> {
    let req: Vec<&str> = schema.get("required").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    let props = schema.get("properties").and_then(Value::as_object);
    let mut out: Vec<Arg> = req.iter().filter_map(|r| props.and_then(|p| p.get(*r)).map(|s| Arg { name: r, required: true, schema: s })).collect();
    if let Some(p) = props {
        let mut opt: Vec<(&String, &Value)> = p.iter().filter(|(k, _)| !req.contains(&k.as_str())).collect();
        opt.sort_by(|a, b| a.0.cmp(b.0));
        out.extend(opt.into_iter().map(|(k, s)| Arg { name: k, required: false, schema: s }));
    }
    out
}

/// A schema in words: "integer", "array of number (4 items)", "one of: play, stop".
fn type_words(s: &Value) -> String {
    if let Some(e) = s.get("enum").and_then(Value::as_array) {
        return format!("one of: {}", e.iter().map(|x| x.as_str().map(str::to_string).unwrap_or_else(|| x.to_string())).collect::<Vec<_>>().join(", "));
    }
    let base = match s.get("type") {
        Some(Value::String(t)) => t.clone(),
        Some(Value::Array(ts)) => ts.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" or "),
        _ => "any".to_string(),
    };
    if base == "array" {
        let item = s.get("items").map(type_words).unwrap_or_else(|| "any".into());
        let n = match (s.get("minItems").and_then(Value::as_u64), s.get("maxItems").and_then(Value::as_u64)) {
            (Some(a), Some(b)) if a == b => format!(" ({a} items)"),
            (Some(a), Some(b)) => format!(" ({a} to {b} items)"),
            _ => String::new(),
        };
        return format!("list of {item}{n}");
    }
    base
}

/// The Python type of a schema, for the stubs.
fn py_type(s: &Value) -> String {
    let one = |t: &str, s: &Value| -> String {
        match t {
            "integer" => "int".into(),
            "number" => "float".into(),
            "string" => "str".into(),
            "boolean" => "bool".into(),
            "object" => "Dict[str, Any]".into(),
            "array" => format!("List[{}]", s.get("items").map(py_type).unwrap_or_else(|| "Any".into())),
            _ => "Any".into(),
        }
    };
    match s.get("type") {
        Some(Value::String(t)) => one(t, s),
        Some(Value::Array(ts)) => {
            let null = ts.iter().any(|t| t == "null");
            let rest: Vec<String> = ts.iter().filter_map(Value::as_str).filter(|t| *t != "null").map(|t| one(t, s)).collect();
            let inner = if rest.len() == 1 { rest[0].clone() } else { format!("Union[{}]", rest.join(", ")) };
            if null {
                format!("Optional[{inner}]")
            } else {
                inner
            }
        }
        _ => "Any".into(),
    }
}

/// Words wrapped at `width`, each line prefixed by `indent`.
fn wrap(text: &str, width: usize, indent: &str) -> String {
    let mut out = String::new();
    for para in text.split('\n') {
        let mut line = String::new();
        for w in para.split_whitespace() {
            if !line.is_empty() && indent.len() + line.chars().count() + 1 + w.chars().count() > width {
                out.push_str(indent);
                out.push_str(&line);
                out.push('\n');
                line.clear();
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(w);
        }
        out.push_str(indent);
        out.push_str(&line);
        out.push('\n');
    }
    out
}

/// Safe inside a triple-quoted Python string.
fn doc_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace("\"\"\"", "\\\"\\\"\\\"")
}

fn docstring(desc: &str, args: &[Arg]) -> String {
    let mut d = wrap(&doc_escape(desc), 100, "    ");
    if !args.is_empty() {
        d.push_str("\n    Arguments:\n");
        for a in args {
            let what = a.schema.get("description").and_then(Value::as_str).map(|x| format!(": {x}")).unwrap_or_default();
            let line = format!("{} ({}{}){}", py_name(a.name), type_words(a.schema), if a.required { ", required" } else { "" }, doc_escape(&what));
            d.push_str(&wrap(&line, 100, "        "));
        }
    }
    format!("    \"\"\"{}    \"\"\"\n", d.trim_start())
}

fn signature(args: &[Arg], typed: bool) -> String {
    let mut parts = Vec::new();
    let mut star = false;
    for a in args {
        let n = py_name(a.name);
        if !a.required && !star {
            parts.push("*".to_string());
            star = true;
        }
        parts.push(match (typed, a.required) {
            (false, true) => n,
            (false, false) => format!("{n}=None"),
            (true, true) => format!("{n}: {}", py_type(a.schema)),
            (true, false) => {
                let t = py_type(a.schema);
                let t = if t.starts_with("Optional[") { t } else { format!("Optional[{t}]") };
                format!("{n}: {t} = None")
            }
        });
    }
    parts.join(", ")
}

const HEADER: &str = "# Generated from Gear Comp's agent tools (adam_engine::agent::tool_specs) by adam_engine::python_api.
# Do not edit: after a tool change, write it again from the repository root with
#   GEAR_COMP_BLESS=1 cargo test -p adam-engine python_api
";

/// The text of `gear_comp/tools.py`.
pub fn tools_py() -> String {
    let mut s = String::from(HEADER);
    s.push_str(
        "\"\"\"Gear Comp's agent tools, one function per tool.

Each function runs the tool in Gear Comp (the open window, or the program running the script) and
returns its JSON result as Python values (dict, list, str, int, float, bool, None). A refusal
raises gear_comp.ToolError with Gear Comp's message, which says what to do next. Arguments are the tool's,
required ones by position or keyword, optional ones by keyword; an argument named like a Python
keyword takes a trailing underscore: connect(from_=1, to=2, input=0).
\"\"\"

from ._bridge import call as _call


def _args(values):
    # arguments left out (None) are not sent: the tool uses its default
    return {k: v for k, v in values.items() if v is not None}
",
    );
    for (name, desc, schema) in crate::agent::tool_specs() {
        if NOT_IN_PYTHON.contains(&name) {
            continue;
        }
        let args = args_of(&schema);
        s.push_str(&format!("\n\ndef {name}({}):\n", signature(&args, false)));
        s.push_str(&docstring(desc, &args));
        let dict: Vec<String> = args.iter().map(|a| format!("\"{}\": {}", a.name, py_name(a.name))).collect();
        s.push_str(&format!("    return _call(\"{name}\", _args({{{}}}))\n", dict.join(", ")));
    }
    s
}

/// The text of `gear_comp/tools.pyi`.
pub fn tools_pyi() -> String {
    let mut s = String::from(HEADER);
    s.push_str("from typing import Any, Dict, List, Optional, Union\n");
    for (name, desc, schema) in crate::agent::tool_specs() {
        if NOT_IN_PYTHON.contains(&name) {
            continue;
        }
        let args = args_of(&schema);
        s.push_str(&format!("\n\ndef {name}({}) -> Any:\n", signature(&args, true)));
        s.push_str(&docstring(desc, &args));
        s.push_str("    ...\n");
    }
    s
}

/// The Python package's modules whose docstrings make the reference, by topic.
const MODULES: &[(&str, &str, &str)] = &[
    ("overview", "the package, connecting, calling tools, errors", include_str!("../../../python/gear_comp/__init__.py")),
    ("scene", "Scene and Node objects over the tools", include_str!("../../../python/gear_comp/scene.py")),
    ("pixels", "pixels as numpy arrays, arrays back as nodes", include_str!("../../../python/gear_comp/pixels.py")),
    ("ui", "menus, shortcuts, panels, events, log (script host only)", include_str!("../../../python/gear_comp/ui.py")),
    ("host", "where scripts run: Script Editor, run_python, startup scripts, farm hooks", include_str!("../../../python/gear_comp/host.py")),
];

/// The first docstring of a Python module (after its comment lines).
fn module_doc(src: &str) -> &str {
    let body = src.trim_start_matches('\u{feff}');
    let mut rest = body;
    loop {
        let t = rest.trim_start();
        if t.starts_with('#') {
            rest = t.split_once('\n').map_or("", |(_, r)| r);
        } else {
            rest = t;
            break;
        }
    }
    let Some(r) = rest.strip_prefix("\"\"\"") else { return "" };
    r.split_once("\"\"\"").map_or(r, |(d, _)| d).trim()
}

/// Every tool as a Python signature with its first sentence.
fn tools_listing() -> String {
    let mut s = String::from("gear_comp.tools: one function per agent tool (the tool's full description is its docstring: help(gear_comp.tools.<name>)).\nRequired arguments by position or keyword, optional ones by keyword; results are the tool's JSON.\n\n");
    for (name, desc, schema) in crate::agent::tool_specs() {
        if NOT_IN_PYTHON.contains(&name) {
            continue;
        }
        let args = args_of(&schema);
        let first = desc.split(". ").next().unwrap_or(desc).trim_end_matches('.');
        s.push_str(&format!("gear_comp.tools.{name}({}) — {first}.\n", signature(&args, false)));
    }
    s
}

/// Topic names with what they cover.
pub fn topics() -> Vec<(&'static str, &'static str)> {
    let mut v: Vec<(&str, &str)> = MODULES.iter().map(|(t, what, _)| (*t, *what)).collect();
    v.push(("tools", "every tool as a Python function"));
    v
}

/// The scripting reference: one topic, or the overview with the list of topics.
pub fn reference(topic: Option<&str>) -> Result<Value, String> {
    let topic = topic.map(str::trim).filter(|t| !t.is_empty()).unwrap_or("overview").to_lowercase();
    let text = if topic == "tools" {
        tools_listing()
    } else if topic == "all" {
        let mut s: Vec<String> = MODULES.iter().map(|(t, _, src)| format!("## {t}\n\n{}", module_doc(src))).collect();
        s.push(format!("## tools\n\n{}", tools_listing()));
        s.join("\n\n")
    } else {
        let (_, _, src) = MODULES.iter().find(|(t, _, _)| *t == topic).ok_or_else(|| format!("unknown topic “{topic}”: {}, tools or all", MODULES.iter().map(|m| m.0).collect::<Vec<_>>().join(", ")))?;
        module_doc(src).to_string()
    };
    let topics: serde_json::Map<String, Value> = topics().into_iter().map(|(t, w)| (t.to_string(), Value::from(w))).collect();
    Ok(serde_json::json!({"topic": topic, "text": text, "topics": topics}))
}

#[cfg(test)]
mod python_api {
    use super::*;

    /// The checked-in tools.py / tools.pyi are what the tools give. GEAR_COMP_BLESS=1 writes them.
    #[test]
    fn fichiers_generes_a_jour() {
        let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../python/gear_comp"));
        let bless = std::env::var_os("GEAR_COMP_BLESS").is_some_and(|v| v == "1");
        let mut stale = Vec::new();
        for (file, text) in [("tools.py", tools_py()), ("tools.pyi", tools_pyi())] {
            let p = dir.join(file);
            let now = std::fs::read_to_string(&p).unwrap_or_default().replace("\r\n", "\n");
            if now != text {
                if bless {
                    std::fs::write(&p, &text).unwrap();
                } else {
                    stale.push(file);
                }
            }
        }
        assert!(stale.is_empty(), "{stale:?} differ from the agent tools: from the repository root, run  GEAR_COMP_BLESS=1 cargo test -p adam-engine python_api  and commit them");
    }

    #[test]
    fn signatures() {
        let s = json_schema(r#"{"type":"object","properties":{"from":{"type":"integer"},"to":{"type":"integer"},"input":{"type":"integer"}},"required":["from","to","input"]}"#);
        assert_eq!(signature(&args_of(&s), false), "from_, to, input");
        let s = json_schema(r#"{"type":"object","properties":{"id":{"type":"integer"},"rect":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4},"layer":{"type":"string"}},"required":["id"]}"#);
        assert_eq!(signature(&args_of(&s), false), "id, *, layer=None, rect=None");
        assert_eq!(signature(&args_of(&s), true), "id: int, *, layer: Optional[str] = None, rect: Optional[List[float]] = None");
        assert_eq!(type_words(&s["properties"]["rect"]), "list of number (4 items)");
        let n = json_schema(r#"{"type":"array","items":{"type":["integer","null"]}}"#);
        assert_eq!(py_type(&n), "List[Optional[int]]");
        let py = tools_py();
        assert!(py.contains("def connect(from_, to, input):"));
        assert!(py.contains("return _call(\"connect\", _args({\"from\": from_, \"to\": to, \"input\": input}))"));
        assert!(!py.contains("def run_python("));
        assert!(py.contains("def scripting_reference(*, topic=None):"));
    }

    #[test]
    fn reference_par_sujet() {
        let r = reference(None).unwrap();
        assert_eq!(r["topic"], "overview");
        assert!(r["text"].as_str().unwrap().contains("gear_comp.tools"));
        assert!(r["topics"].get("pixels").is_some());
        for (t, _) in topics() {
            let r = reference(Some(t)).unwrap();
            assert!(r["text"].as_str().unwrap().len() > 200, "topic {t} too short");
        }
        assert!(reference(Some("tools")).unwrap()["text"].as_str().unwrap().contains("gear_comp.tools.node_details(id)"));
        assert!(reference(Some("nope")).unwrap_err().contains("unknown topic"));
        assert_eq!(module_doc("# c\n# d\n\"\"\"Doc.\n\nMore.\n\"\"\"\nx = 1"), "Doc.\n\nMore.");
    }

    fn json_schema(s: &str) -> Value {
        serde_json::from_str(s).unwrap()
    }
}
