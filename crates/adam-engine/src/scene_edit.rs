//! Changes made to a scene without a window: a list of agent tool calls replayed on it
//! (`gear-comp --agent`, `gear-comp --apply`), and one setting written by the node's name
//! (`gear-comp --set`). Both go through `agent::call`, so a step does what the same call does
//! anywhere else; what each one changed is told setting by setting, old value and new value.

use crate::agent::{self, Catalog};
use crate::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

/// What one step did to the graph.
#[derive(Clone, Debug, PartialEq)]
pub enum Change {
    /// A setting took another value (`knob`: its name as an expression writes it, `path`: its
    /// JSON pointer, as in set_params). A setting left out of the node's value at its default
    /// reads null.
    Setting {
        id: usize,
        node: String,
        knob: String,
        path: String,
        old: Value,
        new: Value,
    },
    /// An input was connected to another node, or left empty (node names, null for none).
    Input {
        id: usize,
        node: String,
        input: String,
        old: Value,
        new: Value,
    },
    Created {
        id: usize,
        node: String,
        kind: String,
    },
    Deleted {
        id: usize,
        node: String,
        kind: String,
    },
}

impl Change {
    /// Event name and fields, for a line a program reads.
    pub fn to_json(&self) -> (&'static str, Value) {
        match self {
            Change::Setting { id, node, knob, path, old, new } => {
                ("changed", json!({"node": node, "id": id, "knob": knob, "path": path, "old": old, "new": new}))
            }
            Change::Input { id, node, input, old, new } => ("connected", json!({"node": node, "id": id, "input": input, "old": old, "new": new})),
            Change::Created { id, node, kind } => ("created", json!({"node": node, "id": id, "type": kind})),
            Change::Deleted { id, node, kind } => ("deleted", json!({"node": node, "id": id, "type": kind})),
        }
    }
}

impl std::fmt::Display for Change {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Change::Setting { node, knob, old, new, .. } => write!(f, "Changed: {node}.{knob}: {old} -> {new}"),
            Change::Input { node, input, old, new, .. } => write!(f, "Connected: {node} input {input}: {old} -> {new}"),
            Change::Created { id, node, kind } => write!(f, "Created: {node} ({kind}, id {id})"),
            Change::Deleted { id, node, kind } => write!(f, "Deleted: {node} ({kind}, id {id})"),
        }
    }
}

/// A node as `changes` compares it.
struct Seen {
    name: String,
    kind: String,
    value: Value,
    label: String,
    disabled: bool,
    inputs: Vec<Option<usize>>,
    /// Paths a key curve or an expression drives (their value follows the frame, nobody set it),
    /// with that curve or expression.
    animated: BTreeMap<String, Value>,
}

/// The nodes of a graph at one moment, by id.
pub struct Snapshot(BTreeMap<usize, Seen>);

impl Snapshot {
    pub fn of(g: &Graph) -> Snapshot {
        Snapshot(
            g.ids()
                .filter_map(|id| {
                    let n = g.get(id)?;
                    let mut value = anim::node_value(n);
                    // which opened file a Read points to: a number of this session, not a setting
                    if let Some(o) = value.pointer_mut("/kind/Read").and_then(Value::as_object_mut) {
                        o.remove("source");
                    }
                    let seen = Seen {
                        name: n.name.clone(),
                        kind: agent::node_type(n),
                        value,
                        label: n.label.clone(),
                        disabled: n.disabled,
                        inputs: n.inputs.clone(),
                        animated: n.anim.iter().map(|(p, c)| (p.clone(), json!(c))).collect(),
                    };
                    Some((id, seen))
                })
                .collect(),
        )
    }

    fn name(&self, id: Option<usize>) -> Value {
        id.map_or(Value::Null, |i| self.0.get(&i).map_or(json!(i), |n| json!(n.name)))
    }

    /// What differs between this moment and `after`.
    pub fn changes(&self, after: &Snapshot) -> Vec<Change> {
        let mut out = Vec::new();
        for (&id, a) in &self.0 {
            if !after.0.contains_key(&id) {
                out.push(Change::Deleted { id, node: a.name.clone(), kind: a.kind.clone() });
            }
        }
        for (&id, b) in &after.0 {
            let Some(a) = self.0.get(&id) else {
                out.push(Change::Created { id, node: b.name.clone(), kind: b.kind.clone() });
                for (k, &i) in b.inputs.iter().enumerate().filter(|(_, i)| i.is_some()) {
                    out.push(Change::Input { id, node: b.name.clone(), input: k.to_string(), old: Value::Null, new: after.name(i) });
                }
                continue;
            };
            let mut set = |knob: &str, path: &str, old: Value, new: Value| {
                if old != new {
                    out.push(Change::Setting { id, node: b.name.clone(), knob: knob.to_string(), path: path.to_string(), old, new });
                }
            };
            set("name", "", json!(a.name), json!(b.name));
            set("label", "", json!(a.label), json!(b.label));
            set("disabled", "", json!(a.disabled), json!(b.disabled));
            let mut found = Vec::new();
            differences("", &a.value, &b.value, &mut found);
            for (path, old, new) in found {
                if !a.animated.contains_key(&path) && !b.animated.contains_key(&path) {
                    set(&knob_expr::name_of(&path), &path, old, new);
                }
            }
            // keys and expressions: the whole curve, null for none
            let paths: std::collections::BTreeSet<&String> = a.animated.keys().chain(b.animated.keys()).collect();
            for path in paths {
                let curve = |s: &Seen| s.animated.get(path).cloned().unwrap_or(Value::Null);
                set(&format!("{} (animation)", knob_expr::name_of(path)), path, curve(a), curve(b));
            }
            for k in 0..a.inputs.len().max(b.inputs.len()) {
                let (x, y) = (a.inputs.get(k).copied().flatten(), b.inputs.get(k).copied().flatten());
                if x != y {
                    out.push(Change::Input { id, node: b.name.clone(), input: k.to_string(), old: self.name(x), new: after.name(y) });
                }
            }
        }
        out
    }
}

/// The paths where two values differ, with both values: inside objects of the same keys and
/// lists of the same length, otherwise as a whole.
fn differences(path: &str, a: &Value, b: &Value, out: &mut Vec<(String, Value, Value)>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let keys: std::collections::BTreeSet<&String> = x.keys().chain(y.keys()).collect();
            for k in keys {
                let null = Value::Null;
                let at = format!("{path}/{}", k.replace('~', "~0").replace('/', "~1"));
                differences(&at, x.get(k).unwrap_or(&null), y.get(k).unwrap_or(&null), out);
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (k, (i, j)) in x.iter().zip(y).enumerate() {
                differences(&format!("{path}/{k}"), i, j, out);
            }
        }
        _ if a != b => out.push((path.to_string(), a.clone(), b.clone())),
        _ => {}
    }
}

/// "$label.a.0.b" → that value of an earlier result. A text whose label no step gave stays as it
/// is (`$PLATES/a.exr` is a path); a label that is known but has no such value is an error when
/// `strict`, null otherwise.
fn resolve(v: &Value, results: &HashMap<String, Value>, strict: bool) -> Result<Value, String> {
    Ok(match v {
        Value::String(s) if s.starts_with('$') => {
            let mut parts = s[1..].split('.');
            let Some(mut cur) = parts.next().and_then(|l| results.get(l)) else { return Ok(v.clone()) };
            for p in parts {
                let next = match p.parse::<usize>() {
                    Ok(i) => cur.get(i),
                    Err(_) => cur.get(p),
                };
                cur = match next {
                    Some(n) => n,
                    None if strict => return Err(format!("“{s}”: that step's result has no “{p}”")),
                    None => return Ok(Value::Null),
                };
            }
            cur.clone()
        }
        Value::Array(a) => Value::Array(a.iter().map(|x| resolve(x, results, strict)).collect::<Result<_, _>>()?),
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| Ok((k.clone(), resolve(x, results, strict)?))).collect::<Result<_, String>>()?),
        _ => v.clone(),
    })
}

/// What went wrong in a result that is not an error as a whole: a batch with a call that failed,
/// files or versions that could not be moved, a check that said no.
fn partial_failure(v: &Value) -> Option<String> {
    if let Some(k) = v.get("results").and_then(Value::as_array).and_then(|r| r.iter().position(|x| x.get("error").is_some())) {
        return Some(format!("call {k}: {}", v["results"][k]["error"].as_str().unwrap_or("failed")));
    }
    let left = |key: &str| v.get(key).filter(|x| x.as_array().is_some_and(|a| !a.is_empty()));
    if v.get("ok") == Some(&Value::Bool(false)) {
        return Some(left("errors").or_else(|| v.get("error")).map_or_else(|| "failed".into(), Value::to_string));
    }
    if v.get("changed").is_some() {
        return left("errors").or_else(|| left("not_moved")).map(Value::to_string);
    }
    None
}

/// One step replayed: its place in the list, its tool, its result and what it changed.
pub struct Done<'a> {
    pub index: usize,
    pub tool: &'a str,
    pub result: &'a Result<Value, String>,
    pub changes: &'a [Change],
}

/// Replays `steps`, a list of `{"tool": name, "args": {...}, "label": optional}`, on the scene of
/// `e`. A text argument "$label.path" (dots between keys or indices) is replaced by that value of
/// an earlier step's result. `extra` serves the tools that are the caller's own (None: not one of
/// them); `report` is told each step as it ends. With `stop`, the first step that fails ends the
/// run (a batch whose calls stopped at an error fails too): Err holds what went wrong.
#[allow(clippy::type_complexity)]
pub fn run_steps(
    e: &mut Engine,
    catalog: &Catalog,
    steps: &[Value],
    stop: bool,
    extra: &mut dyn FnMut(&mut Engine, &str, &Value) -> Option<Result<Value, String>>,
    report: &mut dyn FnMut(Done),
) -> Result<(), String> {
    let mut results: HashMap<String, Value> = HashMap::new();
    let mut before = Snapshot::of(&e.graph);
    for (index, step) in steps.iter().enumerate() {
        let tool = step.get("tool").and_then(Value::as_str).unwrap_or("");
        let result = resolve(step.get("args").unwrap_or(&Value::Null), &results, stop).and_then(|a| match extra(e, tool, &a) {
            Some(r) => r,
            None => agent::call(e, catalog, tool, &a),
        });
        let result = match result {
            Ok(v) if stop => match partial_failure(&v) {
                Some(why) => Err(why),
                None => Ok(v),
            },
            r => r,
        };
        let after = settle(e, &before);
        let changes = before.changes(&after);
        before = after;
        report(Done { index, tool, result: &result, changes: &changes });
        match result {
            Ok(v) => {
                if let Some(l) = step.get("label").and_then(Value::as_str) {
                    results.insert(l.to_string(), v);
                }
            }
            Err(err) if stop => return Err(format!("step {index} ({tool}): {err}")),
            Err(_) => {}
        }
    }
    Ok(())
}

/// After a change: linked nodes follow their master, and a Read whose file, space or frames
/// changed points to what it now names, as a Read given a file in the window does.
fn settle(e: &mut Engine, before: &Snapshot) -> Snapshot {
    e.graph.sync_links();
    let now = Snapshot::of(&e.graph);
    let path_of = |s: &Snapshot, id: usize| s.0.get(&id).and_then(|n| n.value.pointer("/kind/Read/path").and_then(Value::as_str).map(str::to_string));
    let reads: Vec<(usize, bool)> = now
        .0
        .iter()
        .filter(|(id, n)| path_of(&now, **id).is_some() && before.0.get(id).is_none_or(|b| b.value != n.value))
        .map(|(&id, _)| (id, path_of(before, id).unwrap_or_default() != path_of(&now, id).unwrap_or_default()))
        .collect();
    if reads.is_empty() {
        return now;
    }
    attach_reads(e, &reads);
    Snapshot::of(&e.graph)
}

/// Opens what these Reads name after a change of their settings (`true`: the file itself changed),
/// as a Read given a file in the window: a RAW file developed, a video or an sRGB picture read in
/// the space that shows it as a player does. Returns the files not opened, each with its reason.
pub fn attach_reads(e: &mut Engine, reads: &[(usize, bool)]) -> Vec<String> {
    let was_raw: Vec<usize> = reads
        .iter()
        .map(|r| r.0)
        .filter(|&id| e.read_raw_meta(id).is_some() && matches!(e.graph.get(id).map(|n| &n.kind), Some(NodeKind::Read { raw: None, .. })))
        .collect();
    let frame = e.graph.frame;
    // a Read not given its file yet stays without one (a new one points to source 0, whose name
    // `resolve_reads` would write as its path)
    for &(id, _) in reads {
        if let Some(NodeKind::Read { source, path, .. }) = e.graph.get_mut(id).map(|n| &mut n.kind) {
            if path.is_empty() {
                *source = usize::MAX;
            }
        }
    }
    let errors = e.resolve_reads();
    for &(id, _) in reads.iter().filter(|r| r.1) {
        e.settle_raw_read(id, was_raw.contains(&id));
        e.settle_display_space(id);
    }
    e.set_frame(frame);
    e.graph.rehash(&e.sources);
    errors
}

/// Writes a setting given as `NODE.knob=value`: the node by its name, the setting by its name as
/// an expression writes it (`translate.x`, `path`, `params[0]`). The value is read as what the
/// setting holds: a number, true / false, a text (a file path) taken as it is, a list written
/// `0.2,0.4,1` or `[0.2, 0.4, 1]`, anything else as JSON. An unknown node or setting is an error
/// that names the nearest ones. Returns what changed (nothing when it held that value already).
pub fn set_by_name(e: &mut Engine, catalog: &Catalog, spec: &str) -> Result<Vec<Change>, String> {
    let (key, text) = spec.split_once('=').ok_or_else(|| format!("“{spec}”: NODE.knob=value is expected"))?;
    let (id, knob) = find_node(&e.graph, key.trim())?;
    let n = e.graph.get(id).ok_or("no node with this id")?;
    let node = n.name.clone();
    let mut value = anim::node_value(n);
    if let Some(o) = value.pointer_mut("/kind/Read").and_then(Value::as_object_mut) {
        o.remove("source");
    }
    let path = find_setting(&value, knob).map_err(|m| format!("{node}: {m}"))?;
    let under = |p: &String| *p == path || p.starts_with(&format!("{path}/")) || path.starts_with(&format!("{p}/"));
    if let Some(p) = n.anim.keys().find(|p| under(p)) {
        return Err(format!("{node}.{knob}: {} is animated (keys or an expression), a value would not stay; use the tools set_key, set_expression or remove_animation (--apply)", knob_expr::name_of(p)));
    }
    if let Some(p) = n.split_views.keys().find(|p| under(p)) {
        return Err(format!("{node}.{knob}: {} has a value for each view, one value would not say which", knob_expr::name_of(p)));
    }
    let old = value.pointer(&path).cloned().unwrap_or(Value::Null);
    let new = match (&n.kind, path.as_str()) {
        // a Merge's mode by its name: set_params knows them
        (NodeKind::Merge, "/params/0") if text.trim().parse::<f64>().is_err() => json!(text.trim()),
        _ => read_value(text, &old).map_err(|m| format!("{node}.{knob}: {m}"))?,
    };
    let before = Snapshot::of(&e.graph);
    agent::call(e, catalog, "set_params", &json!({"id": id, "changes": [{"path": path, "value": new}]}))
        .map_err(|m| format!("{node}.{knob}={text}: {m}"))?;
    let after = settle(e, &before);
    Ok(before.changes(&after))
}

/// The node a key starts with, and the rest: node names may hold dots, the longest wins.
fn find_node<'k>(g: &Graph, key: &'k str) -> Result<(usize, &'k str), String> {
    let cuts: Vec<usize> = key.char_indices().filter(|(_, c)| *c == '.').map(|(i, _)| i).collect();
    for &i in cuts.iter().rev() {
        let (name, knob) = (&key[..i], &key[i + 1..]);
        let ids: Vec<usize> = g.ids().filter(|&id| g.get(id).is_some_and(|n| n.name == name)).collect();
        match ids[..] {
            [] => {}
            [_] if knob.is_empty() => return Err(format!("“{key}”: a setting is expected after the node's name")),
            [id] => return Ok((id, knob)),
            _ => return Err(format!("{} nodes are named “{name}” (ids {ids:?}): use set_params with an id (--apply)", ids.len())),
        }
    }
    let Some(&first) = cuts.first() else { return Err(format!("“{key}”: NODE.knob is expected")) };
    let names: Vec<String> = g.ids().filter_map(|id| g.get(id)).map(|n| n.name.clone()).collect();
    Err(format!("no node named “{}”{}", &key[..first], near(&key[..first], &names)))
}

/// JSON pointer of the setting `knob` in a node's value; one left out of the value at its default
/// too (a Read's `first`). Err: the settings with the nearest names.
fn find_setting(value: &Value, knob: &str) -> Result<String, String> {
    if let Ok(p) = knob_expr::pointer_to(value, knob) {
        return Ok(p);
    }
    let mut known = Vec::new();
    if let Some(Value::Object(m)) = value.get("kind") {
        if let Some((variant, settings)) = m.iter().next() {
            let fields: Vec<&str> = agent::kind_field_names(variant)
                .unwrap_or_default()
                .iter()
                .copied()
                .filter(|f| (variant.as_str(), *f) != ("Read", "source"))
                .collect();
            if let Some(f) = fields.iter().find(|f| f.eq_ignore_ascii_case(knob)) {
                return Ok(format!("/kind/{variant}/{f}"));
            }
            known.extend(fields.iter().map(|f| f.to_string()));
            for (k, x) in settings.as_object().into_iter().flatten() {
                known.extend(x.as_object().into_iter().flatten().map(|(k2, _)| format!("{k}.{k2}")));
            }
        }
    }
    if known.is_empty() {
        return Err(format!("no setting “{knob}” (this node only has params[0] to params[15])"));
    }
    known.sort();
    known.dedup();
    Err(format!("no setting “{knob}”{}", near(knob, &known)))
}

/// `text` as a value of the same sort as `like`.
fn read_value(text: &str, like: &Value) -> Result<Value, String> {
    let t = text.trim();
    match like {
        Value::String(_) => Ok(json!(text)),
        Value::Bool(_) => match t.to_ascii_lowercase().as_str() {
            "true" | "1" => Ok(json!(true)),
            "false" | "0" => Ok(json!(false)),
            _ => Err(format!("“{t}”: true or false is expected")),
        },
        Value::Number(n) if n.is_i64() || n.is_u64() => t.parse::<i64>().map(|v| json!(v)).map_err(|_| format!("“{t}”: a whole number is expected")),
        Value::Number(_) => match t.parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(json!(v)),
            _ => Err(format!("“{t}”: a number is expected")),
        },
        Value::Array(a) if !t.starts_with('[') && !a.is_empty() && a.iter().all(|x| !x.is_array() && !x.is_object()) => {
            let parts: Vec<&str> = t.split(',').collect();
            if parts.len() != a.len() {
                return Err(format!("“{t}”: {} values are expected, separated by commas", a.len()));
            }
            Ok(Value::Array(parts.iter().zip(a).map(|(p, x)| read_value(p, x)).collect::<Result<_, _>>()?))
        }
        Value::Array(_) | Value::Object(_) => serde_json::from_str(t).map_err(|e| format!("“{t}” does not read as JSON: {e}")),
        // a setting left out at its default: what the text reads as, a word being a text
        Value::Null => Ok(serde_json::from_str(t).unwrap_or_else(|_| json!(text))),
    }
}

/// " (nearest: a, b, c)": the names of `known` nearest to `word`, or nothing without names.
fn near(word: &str, known: &[String]) -> String {
    let w = word.to_lowercase();
    let mut v: Vec<(usize, &String)> = known
        .iter()
        .map(|k| {
            let l = k.to_lowercase();
            // one inside the other is near, however long the longer
            let d = if !w.is_empty() && (l.contains(&w) || w.contains(&l)) { 1 } else { edits(&w, &l) };
            (d, k)
        })
        .collect();
    v.sort();
    v.dedup();
    let list: Vec<&str> = v.iter().take(5).map(|(_, k)| k.as_str()).collect();
    if list.is_empty() {
        String::new()
    } else {
        format!(" (nearest: {})", list.join(", "))
    }
}

/// Letters to add, remove or replace to go from one word to the other.
fn edits(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let replaced = diagonal + usize::from(x != *y);
            diagonal = row[j + 1];
            row[j + 1] = replaced.min(row[j] + 1).min(diagonal + 1);
        }
    }
    row[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_is_read_as_what_the_setting_holds() {
        assert_eq!(read_value(" 1.5", &json!(0.0)), Ok(json!(1.5)));
        assert_eq!(read_value("12", &json!(3)), Ok(json!(12)));
        assert!(read_value("1.5", &json!(3)).is_err(), "a whole number");
        assert!(read_value("NaN", &json!(0.0)).is_err());
        assert_eq!(read_value("true", &json!(false)), Ok(json!(true)));
        assert!(read_value("maybe", &json!(false)).is_err());
        // a path is taken as it is, digits, commas and '=' included
        assert_eq!(read_value("a,b=2/1001.exr", &json!("")), Ok(json!("a,b=2/1001.exr")));
        assert_eq!(read_value("0.2, 0.4,1", &json!([0.0, 0.0, 0.0])), Ok(json!([0.2, 0.4, 1.0])));
        assert_eq!(read_value("[0.2, 0.4]", &json!([0.0, 0.0])), Ok(json!([0.2, 0.4])));
        assert!(read_value("0.2,0.4", &json!([0.0, 0.0, 0.0])).is_err(), "one value short");
        assert_eq!(read_value("1001", &Value::Null), Ok(json!(1001)));
        assert_eq!(read_value("Black", &Value::Null), Ok(json!("Black")));
    }

    #[test]
    fn the_nearest_names_come_first() {
        let known: Vec<String> = ["exposure", "width", "height", "gamma"].map(String::from).to_vec();
        assert!(near("widht", &known).starts_with(" (nearest: width"));
        assert!(near("exp", &known).starts_with(" (nearest: exposure"));
        assert_eq!(near("x", &[]), "");
        assert_eq!((edits("kitten", "sitting"), edits("", "ab"), edits("a", "a")), (3, 2, 0));
    }

    #[test]
    fn a_reference_takes_a_value_of_an_earlier_step() {
        let results = HashMap::from([("r".to_string(), json!({"id": 4, "list": [{"x": 7}]}))]);
        assert_eq!(resolve(&json!({"a": "$r.id", "b": ["$r.list.0.x"]}), &results, true), Ok(json!({"a": 4, "b": [7]})));
        assert_eq!(resolve(&json!("$PLATES/a.exr"), &results, true), Ok(json!("$PLATES/a.exr")), "not a label: a path");
        assert!(resolve(&json!("$r.idd"), &results, true).is_err());
        assert_eq!(resolve(&json!("$r.idd"), &results, false), Ok(Value::Null));
    }

    #[test]
    fn a_node_name_may_hold_dots() {
        let mut g = Graph::default();
        let a = g.add("a", NodeKind::Blur, vec![None], [0.0, 0.0]);
        let b = g.add("b", NodeKind::Blur, vec![None], [0.0, 0.0]);
        g.get_mut(b).unwrap().name = "a.v2".into();
        assert_eq!(find_node(&g, "a.params[0]"), Ok((a, "params[0]")));
        assert_eq!(find_node(&g, "a.v2.params[0]"), Ok((b, "params[0]")));
        assert!(find_node(&g, "blur.params[0]").unwrap_err().contains("nearest"));
        g.get_mut(b).unwrap().name = "a".into();
        assert!(find_node(&g, "a.params[0]").unwrap_err().contains("2 nodes"));
    }
}
