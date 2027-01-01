//! Expression links between settings: a setting computed every frame from others and the time,
//! such as `Transform1.translate.x * 2` or `frame / 24`.
//!
//! Any numeric setting that can carry a key curve (anim.rs) can carry an expression
//! (`Curve::expr`). On every frame (`Graph::apply_anim`), after the key curves, the expressions
//! are evaluated on the CPU in dependency order and write their value into the node before the
//! hashes are computed: a node whose expression reads another node's setting is recomputed when
//! that setting changes.
//!
//! An expression is one expression of the pixel language (expr.rs: C operators, GLSL
//! functions) reading:
//! - `frame`, `fps`, `time` (= frame / fps), `pi`, `e`;
//! - `curve`: the setting's own key curve at this frame (without keys, its value when the
//!   expression was set);
//! - other settings by name: `Transform1.translate.x`, `Grade1.white[0]`, `Merge1.params[0]`. A
//!   name without a node (`amount`, `center.y`), or after `this.`, is a setting of the same node.
//!
//! Setting names follow the JSON value node_details shows: the fields under `/kind/<Type>/`,
//! array elements as `[i]` (or `.x .y .z .w`, `.r .g .b .a`), `params[i]` for the numbered
//! settings; a field of a settings group may be named alone when no other group has it
//! (`Exposure1.exposure` for `Exposure1.grade.exposure`).
//!
//! A cycle (A reads B, which reads A) is an error on the settings in it: they keep their keyed
//! or static value, and so does a setting whose expression fails.

use crate::anim::{get_path, node_value, set_node_value, Curve};
use crate::{expr, Graph};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};

/// A setting: (node id, JSON pointer into the node's value, see anim.rs).
pub type KnobRef = (usize, String);

/// A compiled expression: its program and the settings it reads, by slot.
#[derive(Clone, Debug)]
pub struct Compiled {
    pub prog: expr::Program,
    pub refs: Vec<KnobRef>,
}

/// Node values (`anim::node_value`), each built once per pass and updated as expressions write.
#[derive(Default)]
pub struct Values(HashMap<usize, Value>);

impl Values {
    pub fn get(&mut self, g: &Graph, id: usize) -> Option<&mut Value> {
        if !self.0.contains_key(&id) {
            let v = node_value(g.get(id)?);
            self.0.insert(id, v);
        }
        self.0.get_mut(&id)
    }
}

fn esc(k: &str) -> String {
    k.replace('~', "~0").replace('/', "~1")
}

/// Index of an array element written `0`, `x`, `r`…
fn index(s: &str) -> Option<usize> {
    s.parse().ok().or(match s {
        "x" | "r" | "u" => Some(0),
        "y" | "g" | "v" => Some(1),
        "z" | "b" => Some(2),
        "w" | "a" => Some(3),
        _ => None,
    })
}

/// JSON pointer of the setting `name` (`translate.x`, `white[0]`, `params[3]`) in a node's value:
/// a number, what an expression or a key gives.
pub fn pointer_of(v: &Value, name: &str) -> Result<String, String> {
    let ptr = pointer_to(v, name)?;
    match v.pointer(&ptr) {
        Some(Value::Number(_)) => Ok(ptr),
        Some(Value::Array(_)) => Err(format!("“{name}” holds several values: name one, e.g. “{name}.x” or “{name}[0]”")),
        _ => Err(format!("“{name}” is not a number")),
    }
}

/// JSON pointer of the setting `name` in a node's value, whatever it holds (a text, a list…).
pub fn pointer_to(v: &Value, name: &str) -> Result<String, String> {
    let flat = name.replace('[', ".").replace(']', "");
    let segs: Vec<&str> = flat.split('.').filter(|s| !s.is_empty()).collect();
    if segs.is_empty() {
        return Err(format!("no setting “{name}”"));
    }
    let (mut cur, mut ptr, rest) = if segs[0] == "params" {
        (&v["params"], "/params".to_string(), &segs[1..])
    } else {
        match v.get("kind") {
            Some(Value::Object(m)) if m.len() == 1 => {
                let (k, x) = m.iter().next().expect("one entry");
                (x, format!("/kind/{}", esc(k)), &segs[..])
            }
            _ => return Err(format!("no setting “{name}” (this node only has params[0] to params[15])")),
        }
    };
    for s in rest {
        let next = match cur {
            Value::Object(m) => m
                .get_key_value(*s)
                .or_else(|| m.iter().find(|(k, _)| k.eq_ignore_ascii_case(s)))
                .map(|(k, x)| (esc(k), x))
                // a field of a settings group, when only one has it (`exposure` for `grade.exposure`)
                .or_else(|| unique_nested(m, s)),
            Value::Array(a) => index(s).and_then(|i| a.get(i).map(|x| (i.to_string(), x))),
            _ => None,
        };
        let Some((k, x)) = next else { return Err(format!("no setting “{name}”")) };
        ptr.push('/');
        ptr.push_str(&k);
        cur = x;
    }
    Ok(ptr)
}

/// The field `key` inside the groups (nested objects, two levels at most) of `m`, when exactly one
/// has it: (pointer part, value).
fn unique_nested<'v>(m: &'v serde_json::Map<String, Value>, key: &str) -> Option<(String, &'v Value)> {
    let mut found = Vec::new();
    for (k, x) in m {
        let Value::Object(sub) = x else { continue };
        if let Some(y) = sub.get(key) {
            found.push((format!("{}/{}", esc(k), esc(key)), y));
        }
        for (k2, x2) in sub {
            if let Some(y) = x2.as_object().and_then(|s2| s2.get(key)) {
                found.push((format!("{}/{}/{}", esc(k), esc(k2), esc(key)), y));
            }
        }
    }
    (found.len() == 1).then(|| found.remove(0))
}

/// Name of a setting from its path, as an expression writes it: `/kind/Transform/translate/0`
/// → `translate[0]`, `/params/3` → `params[3]`.
pub fn name_of(path: &str) -> String {
    let segs: Vec<String> = path.split('/').filter(|s| !s.is_empty()).map(|s| s.replace("~1", "/").replace("~0", "~")).collect();
    let rest = match segs.first().map(String::as_str) {
        Some("kind") if segs.len() > 1 => &segs[2..],
        _ => &segs[..],
    };
    let mut out = String::new();
    for s in rest {
        if s.parse::<usize>().is_ok() && !out.is_empty() {
            out.push_str(&format!("[{s}]"));
        } else {
            if !out.is_empty() {
                out.push('.');
            }
            out.push_str(s);
        }
    }
    out
}

/// Full name of a setting for an expression of another node: `Transform1.translate[0]`.
pub fn knob_name(g: &Graph, id: usize, path: &str) -> String {
    format!("{}.{}", g.get(id).map(|n| n.name.as_str()).unwrap_or("?"), name_of(path))
}

/// The setting a name read by an expression of node `id` stands for.
pub fn resolve(g: &Graph, id: usize, name: &str, vals: &mut Values) -> Result<KnobRef, String> {
    let mut node_err = None;
    if let Some((head, tail)) = name.split_once('.') {
        let target = if head == "this" { Some(id) } else { g.ids().find(|&i| g.get(i).is_some_and(|n| n.name == head)) };
        if let Some(t) = target {
            let v = vals.get(g, t).ok_or("no node")?;
            match pointer_of(v, tail) {
                Ok(p) => return Ok((t, p)),
                Err(e) => node_err = Some(format!("{head}: {e}")),
            }
        }
    }
    // a setting of the node itself (`amount`, `center.y`)
    let v = vals.get(g, id).ok_or("no node")?;
    match (pointer_of(v, name), node_err) {
        (Ok(p), _) => Ok((id, p)),
        (Err(_), Some(e)) => Err(e),
        (Err(e), None) => match name.split_once('.') {
            Some((head, _)) => Err(format!("unknown name “{name}”: no node “{head}”, nor a setting of this node")),
            None => Err(format!("unknown name “{name}” ({e})")),
        },
    }
}

/// Compiles the expression `src` of a setting of node `id`.
pub fn compile(g: &Graph, id: usize, src: &str, vals: &mut Values) -> Result<Compiled, String> {
    let mut refs: Vec<KnobRef> = Vec::new();
    let mut slot = |n: &str| -> Result<u32, String> {
        let r = resolve(g, id, n, vals)?;
        Ok(match refs.iter().position(|x| *x == r) {
            Some(i) => i,
            None => {
                refs.push(r);
                refs.len() - 1
            }
        } as u32)
    };
    let prog = expr::compile_knob(src, &mut slot).map_err(|e| e.msg)?;
    Ok(Compiled { prog, refs })
}

/// Writes `x` at `path` (an integer setting gets the rounded value); true if the value changed.
fn write(v: &mut Value, path: &str, x: f32) -> bool {
    let Some(slot) = v.pointer_mut(path) else { return false };
    // (a whole number that is zero or more reads as unsigned whatever its setting's type: taken for a
    // count, a frame offset or a seed at 0 could never go below zero; `apply_expressions` puts back
    // at 0 the ones their node refuses)
    let new = if slot.is_u64() || slot.is_i64() {
        serde_json::json!(x.round() as i64)
    } else if slot.is_number() {
        serde_json::json!(x)
    } else {
        return false;
    };
    if *slot == new {
        return false;
    }
    *slot = new;
    true
}

/// The expressions of a graph, compiled, and their evaluation order.
pub struct Plan {
    /// Every setting with an expression.
    pub knobs: Vec<KnobRef>,
    pub compiled: Vec<Result<Compiled, String>>,
    /// Indices into `knobs`, each after the expressions it reads (cyclic ones and failed ones excluded).
    pub order: Vec<usize>,
    /// Settings caught in a cycle of expressions.
    pub cyclic: Vec<usize>,
}

/// Value the setting's own curve gives at frame `f` (`curve` in its expression).
fn curve_value(c: &Curve, f: f32) -> f32 {
    if c.keys.is_empty() {
        c.base.unwrap_or(0.0)
    } else {
        c.eval(f)
    }
}

impl Graph {
    /// Settings with an expression, in a fixed order.
    pub fn expr_knobs(&self) -> Vec<KnobRef> {
        self.ids()
            .flat_map(|id| {
                self.get(id)
                    .map(|n| n.anim.iter().filter(|(_, c)| c.has_expr()).map(|(p, _)| (id, p.clone())).collect::<Vec<_>>())
                    .unwrap_or_default()
            })
            .collect()
    }

    /// The expression links between nodes, drawn as arrows in the node graph: (node read, node
    /// whose expression reads it), each pair once, a node reading itself left out. An expression
    /// that does not compile names no node.
    pub fn expr_links(&self) -> Vec<(usize, usize)> {
        let mut vals = Values::default();
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (id, p) in self.expr_knobs() {
            let Ok(c) = compile(self, id, &self.get(id).expect("node").anim[&p].expr, &mut vals) else { continue };
            for (from, _) in c.refs {
                if from != id && !out.contains(&(from, id)) {
                    out.push((from, id));
                }
            }
        }
        out
    }

    /// Compiles every expression and orders them (topological over the settings they read).
    pub fn expr_plan(&self, vals: &mut Values) -> Plan {
        let knobs = self.expr_knobs();
        let compiled: Vec<Result<Compiled, String>> =
            knobs.iter().map(|(id, p)| compile(self, *id, &self.get(*id).expect("node").anim[p].expr, vals)).collect();
        let at: HashMap<&KnobRef, usize> = knobs.iter().enumerate().map(|(i, k)| (k, i)).collect();
        let deps: Vec<Vec<usize>> =
            compiled.iter().map(|c| c.as_ref().map(|c| c.refs.iter().filter_map(|r| at.get(r).copied()).collect()).unwrap_or_default()).collect();
        // in a cycle: the setting reaches itself through what it reads
        let n = knobs.len();
        let cyc: Vec<bool> = (0..n)
            .map(|s| {
                let mut seen = vec![false; n];
                let mut stack = deps[s].clone();
                while let Some(i) = stack.pop() {
                    if i == s {
                        return true;
                    }
                    if !std::mem::replace(&mut seen[i], true) {
                        stack.extend(&deps[i]);
                    }
                }
                false
            })
            .collect();
        // depth-first post-order over the rest: what is read comes first
        let mut order = Vec::with_capacity(n);
        let mut done = vec![false; n];
        for s in 0..n {
            if cyc[s] || done[s] {
                continue;
            }
            done[s] = true;
            let mut stack = vec![(s, 0usize)];
            while let Some((i, k)) = stack.pop() {
                match deps[i].get(k) {
                    Some(&j) => {
                        stack.push((i, k + 1));
                        if !cyc[j] && !done[j] {
                            done[j] = true;
                            stack.push((j, 0));
                        }
                    }
                    None => order.push(i),
                }
            }
        }
        order.retain(|&i| compiled[i].is_ok());
        let cyclic = (0..n).filter(|&i| cyc[i]).collect();
        Plan { knobs, compiled, order, cyclic }
    }

    /// Settings with an expression take its value at frame `f` (after the key curves, see
    /// `apply_anim`). Failures are kept in `expr_errors`.
    pub(crate) fn apply_expressions(&mut self, f: f32) {
        if !self.nodes.iter().flatten().any(|n| n.anim.values().any(Curve::has_expr)) {
            self.expr_errors.clear();
            return;
        }
        // static value of the setting (`curve` without keys, fallback), the first time it is seen
        for n in self.nodes.iter_mut().flatten() {
            if n.anim.values().any(|c| c.has_expr() && c.base.is_none()) {
                let v = node_value(n);
                for (p, c) in n.anim.iter_mut().filter(|(_, c)| c.has_expr() && c.base.is_none()) {
                    c.base = get_path(&v, p);
                }
            }
        }
        let mut vals = Values::default();
        let plan = self.expr_plan(&mut vals);
        let fps = if self.fps > 0.0 { self.fps } else { 25.0 };
        let mut errors: BTreeMap<usize, String> = BTreeMap::new();
        for &i in &plan.cyclic {
            let cycle: Vec<String> = plan.cyclic.iter().map(|&k| knob_name(self, plan.knobs[k].0, &plan.knobs[k].1)).collect();
            errors.insert(i, format!("cycle: these expressions read each other ({})", cycle.join(", ")));
        }
        for (i, c) in plan.compiled.iter().enumerate() {
            if let Err(e) = c {
                errors.insert(i, e.clone());
            }
        }
        let mut dirty: HashSet<usize> = HashSet::new();
        // whole-number settings written below zero, by node
        let mut below: HashMap<usize, Vec<String>> = HashMap::new();
        let curve_of = |g: &Graph, (id, p): &KnobRef| g.get(*id).and_then(|n| n.anim.get(p)).map(|c| curve_value(c, f)).unwrap_or(0.0);
        // failed ones first: their keyed / static value is what the others read
        for &i in errors.keys() {
            let k = &plan.knobs[i];
            let x = curve_of(self, k);
            if let Some(v) = vals.get(self, k.0) {
                if write(v, &k.1, x) {
                    dirty.insert(k.0);
                }
            }
        }
        for &i in &plan.order {
            let Ok(c) = &plan.compiled[i] else { continue };
            let k = &plan.knobs[i];
            let inputs: Vec<f32> = c.refs.iter().map(|(rid, rp)| vals.get(self, *rid).and_then(|v| get_path(v, rp)).unwrap_or(0.0)).collect();
            let curve = curve_of(self, k);
            let mut x = expr::run_knob(&c.prog, &inputs, &expr::KnobEnv { frame: f, fps, curve });
            if !x.is_finite() {
                errors.insert(i, "the result is not a number (division by zero?)".into());
                x = curve;
            }
            if let Some(v) = vals.get(self, k.0) {
                if write(v, &k.1, x) {
                    dirty.insert(k.0);
                    if v.pointer(&k.1).is_some_and(|s| s.as_i64().is_some_and(|i| i < 0)) {
                        below.entry(k.0).or_default().push(k.1.clone());
                    }
                }
            }
        }
        for id in dirty {
            if let (Some(v), Some(n)) = (vals.0.get_mut(&id), self.get_mut(id)) {
                if !set_node_value(n, v) {
                    // a count cannot go below zero: the ones the node's type refuses (each tried alone
                    // on the node as it is) rest at 0, and its other settings are written
                    let base = node_value(n);
                    for p in below.get(&id).into_iter().flatten() {
                        let mut probe = base.clone();
                        if let (Some(slot), Some(x)) = (probe.pointer_mut(p), v.pointer(p).cloned()) {
                            *slot = x;
                        }
                        let taken = probe.get("kind").is_some_and(|k| serde_json::from_value::<crate::NodeKind>(k.clone()).is_ok());
                        if let (false, Some(slot)) = (taken, v.pointer_mut(p)) {
                            *slot = serde_json::json!(0);
                        }
                    }
                    set_node_value(n, v);
                }
            }
        }
        self.expr_errors = errors
            .into_iter()
            .filter_map(|(i, e)| {
                let (id, p) = &plan.knobs[i];
                self.get(*id).map(|n| ((n.uid, p.clone()), e))
            })
            .collect();
    }

    /// Why the expression of setting `path` of node `id` fails, if it does (as of the last
    /// `apply_anim`).
    pub fn expr_error(&self, id: usize, path: &str) -> Option<&String> {
        let uid = self.get(id)?.uid;
        self.expr_errors.get(&(uid, path.to_string()))
    }

    /// Sets the expression of setting `path` of node `id`; an empty text removes it (the setting
    /// keeps its current value). It takes effect at the next `apply_anim`.
    pub fn set_expression(&mut self, id: usize, path: &str, src: &str) -> Result<(), String> {
        let n = self.get_mut(id).ok_or("no node with this id")?;
        let cur = get_path(&node_value(n), path).ok_or_else(|| format!("{path} is not a numeric setting of this node"))?;
        let src = src.trim();
        if src.is_empty() {
            if let Some(c) = n.anim.get_mut(path) {
                c.expr.clear();
                c.base = None;
                if c.keys.is_empty() {
                    n.anim.remove(path);
                }
            }
            return Ok(());
        }
        let c = n.anim.entry(path.to_string()).or_default();
        if !c.has_expr() || c.base.is_none() {
            c.base = Some(cur);
        }
        c.expr = src.to_string();
        Ok(())
    }

    /// A node renamed from `old` to `new`: the expressions that read its settings follow.
    pub fn rename_in_expressions(&mut self, old: &str, new: &str) {
        if old.is_empty() || old == new {
            return;
        }
        for n in self.nodes.iter_mut().flatten() {
            for c in n.anim.values_mut().filter(|c| c.has_expr()) {
                c.expr = rename_node_refs(&c.expr, old, new);
            }
        }
    }
}

/// `old.` at the start of a name becomes `new.` (not `Xold.` nor `a.old.`).
fn rename_node_refs(src: &str, old: &str, new: &str) -> String {
    rename_node_refs_all(src, &[(old, new)])
}

/// `rename_node_refs` for several nodes at once, each name read once (`A` → `B` and `B` → `A`
/// swap them); the longest old name that fits wins.
pub(crate) fn rename_node_refs_all(src: &str, pairs: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    let mut prev: Option<char> = None;
    while !rest.is_empty() {
        let here = !prev.is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '.');
        let hit = pairs
            .iter()
            .filter(|(old, _)| here && !old.is_empty() && rest.starts_with(old) && rest[old.len()..].starts_with('.'))
            .max_by_key(|(old, _)| old.len());
        if let Some((old, new)) = hit {
            out.push_str(new);
            out.push('.');
            rest = &rest[old.len() + 1..];
            prev = Some('.');
            continue;
        }
        let c = rest.chars().next().expect("not empty");
        out.push(c);
        prev = Some(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

/// Values of settings at any frame without touching the graph (curve editor, expression
/// preview): key curves, static values and expressions evaluated recursively.
pub struct Sampler<'g> {
    g: &'g Graph,
    vals: Values,
    compiled: HashMap<KnobRef, Option<Compiled>>,
    /// Whether a whole-number setting goes below zero (a frame offset, a seed) or rests at 0 (a count):
    /// it depends on the node's type and the setting alone, so the type is asked once per setting.
    below_zero: HashMap<KnobRef, bool>,
}

impl<'g> Sampler<'g> {
    pub fn new(g: &'g Graph) -> Self {
        Sampler { g, vals: Values::default(), compiled: HashMap::new(), below_zero: HashMap::new() }
    }

    /// Value of setting `path` of node `id` at frame `f` (None: failing expression or cycle).
    pub fn value(&mut self, id: usize, path: &str, f: f32) -> Option<f32> {
        self.at(id, path, f, 0)
    }

    fn at(&mut self, id: usize, path: &str, f: f32, depth: usize) -> Option<f32> {
        let x = self.unrounded(id, path, f, depth)?;
        // a whole-number setting holds the rounded value (`write`, `apply_anim`): the one the node gets,
        // and the one the expressions reading it see
        let v = self.vals.get(self.g, id)?;
        if !crate::anim::is_whole(v, path) {
            return Some(x);
        }
        let x = x.round();
        if x >= 0.0 {
            return Some(x);
        }
        // a count (a type, an index) taken below zero rests at 0 there (`anim::set_node_value_or_rest`);
        // the node's type is asked the first time only (a copy of the node's value and a parse: not per sample)
        let key = (id, path.to_string());
        let takes = match self.below_zero.get(&key) {
            Some(&t) => t,
            None => {
                let t = takes_below_zero(v, path, -1);
                self.below_zero.insert(key, t);
                t
            }
        };
        // (a value below what a 32-bit setting holds is asked for itself: apply refuses it there too)
        let takes = takes && (x >= i32::MIN as f32 || takes_below_zero(v, path, x as i64));
        Some(if takes { x } else { 0.0 })
    }

    fn unrounded(&mut self, id: usize, path: &str, f: f32, depth: usize) -> Option<f32> {
        // deeper than any sensible chain: a cycle
        if depth > 64 {
            return None;
        }
        let g = self.g;
        let key = (id, path.to_string());
        let c = g.get(id)?.anim.get(path);
        // an expression (or the one being written, see `preview`)
        if self.compiled.contains_key(&key) || c.is_some_and(Curve::has_expr) {
            if !self.compiled.contains_key(&key) {
                let comp = c.and_then(|c| compile(g, id, &c.expr, &mut self.vals).ok());
                self.compiled.insert(key.clone(), comp);
            }
            let comp = self.compiled[&key].clone()?;
            let mut inputs = Vec::with_capacity(comp.refs.len());
            for (rid, rp) in &comp.refs {
                inputs.push(self.at(*rid, rp, f, depth + 1)?);
            }
            let curve = match c {
                Some(c) if c.has_expr() || !c.keys.is_empty() => curve_value(c, f),
                _ => get_path(self.vals.get(g, id)?, path)?,
            };
            let fps = if g.fps > 0.0 { g.fps } else { 25.0 };
            let x = expr::run_knob(&comp.prog, &inputs, &expr::KnobEnv { frame: f, fps, curve });
            return x.is_finite().then_some(x);
        }
        match c {
            Some(c) if !c.keys.is_empty() => Some(c.eval(f)),
            _ => get_path(self.vals.get(g, id)?, path),
        }
    }
}

#[cfg(test)]
thread_local!(static TYPE_ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

/// Whether whole-number setting `path` of node value `v` goes below zero (a frame offset, a seed) or
/// rests at 0 (a count): asked of the node's type with `x` there, as `anim::set_node_value_or_rest`
/// does when applying. For -1 the answer is the type's and the setting's, whatever the node's other
/// values (`Sampler` keeps it): this copies and parses the whole value.
fn takes_below_zero(v: &Value, path: &str, x: i64) -> bool {
    #[cfg(test)]
    TYPE_ASKED.with(|c| c.set(c.get() + 1));
    let mut probe = v.clone();
    let Some(slot) = probe.pointer_mut(path) else { return false };
    *slot = serde_json::json!(x);
    probe.get("kind").is_some_and(|k| serde_json::from_value::<crate::NodeKind>(k.clone()).is_ok())
}

/// What expression `src` would give setting `path` of node `id` at frame `f` (expression editor),
/// or why it cannot be computed.
pub fn preview(g: &Graph, id: usize, path: &str, src: &str, f: f32) -> Result<f32, String> {
    let mut s = Sampler::new(g);
    let comp = compile(g, id, src, &mut s.vals)?;
    s.compiled.insert((id, path.to_string()), Some(comp));
    s.value(id, path, f).ok_or_else(|| "it reads itself through other expressions (cycle), or a setting whose expression fails".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NodeKind;

    fn chroma(g: &mut Graph, name: &str) -> usize {
        g.add(name, NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0])
    }

    fn amount(g: &Graph, id: usize) -> f32 {
        get_path(&node_value(g.get(id).unwrap()), "/kind/Chromatic/amount").unwrap()
    }

    const AMOUNT: &str = "/kind/Chromatic/amount";

    #[test]
    fn noms_et_chemins() {
        let mut g = Graph::default();
        let a = chroma(&mut g, "A");
        let v = node_value(g.get(a).unwrap());
        assert_eq!(pointer_of(&v, "amount").unwrap(), AMOUNT);
        assert_eq!(pointer_of(&v, "params[3]").unwrap(), "/params/3");
        assert_eq!(pointer_of(&v, "params.3").unwrap(), "/params/3");
        assert_eq!(pointer_of(&v, "center.y").unwrap(), "/kind/Chromatic/center/1");
        assert_eq!(pointer_of(&v, "center[1]").unwrap(), "/kind/Chromatic/center/1");
        assert!(pointer_of(&v, "center").unwrap_err().contains("several values"));
        assert!(pointer_of(&v, "nothing").is_err());
        assert_eq!(name_of("/kind/Chromatic/center/1"), "center[1]");
        assert_eq!(name_of("/params/3"), "params[3]");
        assert_eq!(knob_name(&g, a, AMOUNT), "A.amount");
        // a field of a settings group can be named alone when it is the only one of that name
        let e = g.add("E", NodeKind::ColorOp(Box::default()), vec![None, None], [0.0, 0.0]);
        let ve = node_value(g.get(e).unwrap());
        assert_eq!(pointer_of(&ve, "exposure").unwrap(), "/kind/ColorOp/grade/exposure");
        assert_eq!(pointer_of(&ve, "grade.exposure").unwrap(), "/kind/ColorOp/grade/exposure");
        // the name, read back, is the same setting
        assert_eq!(pointer_of(&v, &name_of("/kind/Chromatic/center/1")).unwrap(), "/kind/Chromatic/center/1");
        let mut vals = Values::default();
        let b = chroma(&mut g, "B");
        assert_eq!(resolve(&g, b, "A.amount", &mut vals).unwrap(), (a, AMOUNT.to_string()));
        assert_eq!(resolve(&g, b, "amount", &mut vals).unwrap(), (b, AMOUNT.to_string()));
        assert_eq!(resolve(&g, b, "this.params[2]", &mut vals).unwrap(), (b, "/params/2".to_string()));
        assert!(resolve(&g, b, "A.nothing", &mut vals).unwrap_err().contains("A:"));
        assert!(resolve(&g, b, "Zed.amount", &mut vals).unwrap_err().contains("no node “Zed”"));
    }

    #[test]
    fn a_whole_number_setting_goes_below_zero() {
        // a frame offset at 0 following the frame backwards: -5 at frame 5 (it stayed at 0)
        let mut g = Graph::default();
        let t = g.add("T", NodeKind::TimeOffset { offset: 0 }, vec![None], [0.0, 0.0]);
        g.set_expression(t, "/kind/TimeOffset/offset", "-frame").unwrap();
        let offset = |g: &Graph| match g.get(t).unwrap().kind {
            NodeKind::TimeOffset { offset } => offset,
            _ => panic!(),
        };
        g.apply_anim(5.0);
        assert_eq!(offset(&g), -5);
        assert!(g.expr_error(t, "/kind/TimeOffset/offset").is_none());
        g.apply_anim(7.0);
        assert_eq!(offset(&g), -7);
        // a count (a Noise's type, an index) rests at 0, and the node's other expression is still written
        let n = g.add("N", NodeKind::Noise(Box::default()), vec![None], [0.0, 0.0]);
        g.set_expression(n, "/kind/Noise/kind", "-frame").unwrap();
        g.set_expression(n, "/kind/Noise/seed", "-frame").unwrap();
        g.set_expression(n, "/kind/Noise/scale", "frame * 10").unwrap();
        g.apply_anim(3.0);
        let NodeKind::Noise(np) = &g.get(n).unwrap().kind else { panic!() };
        assert_eq!((np.kind, np.seed, np.scale), (0, -3, 30.0));
    }

    #[test]
    fn the_preview_of_a_whole_number_setting_is_the_value_it_gets() {
        // a frame offset following half the frame, and an amount reading it: 2.5 is written 3 at frame 5
        let mut g = Graph::default();
        let t = g.add("T", NodeKind::TimeOffset { offset: 0 }, vec![None], [0.0, 0.0]);
        let a = chroma(&mut g, "A");
        g.set_expression(t, "/kind/TimeOffset/offset", "frame / 2").unwrap();
        g.set_expression(a, AMOUNT, "T.offset + 0.25").unwrap();
        g.apply_anim(5.0);
        let NodeKind::TimeOffset { offset } = g.get(t).unwrap().kind else { panic!() };
        assert_eq!((offset, amount(&g, a)), (3, 3.25));
        // the curve editor and the expression editor show those values, not 2.5 and 2.75
        let mut s = Sampler::new(&g);
        assert_eq!(s.value(t, "/kind/TimeOffset/offset", 5.0), Some(3.0));
        assert_eq!(s.value(a, AMOUNT, 5.0), Some(3.25));
        assert_eq!(preview(&g, t, "/kind/TimeOffset/offset", "frame / 2", 5.0), Ok(3.0));
        // keys on it: the same
        g.set_expression(t, "/kind/TimeOffset/offset", "").unwrap();
        let mut cv = Curve::default();
        cv.set_key(1.0, 0.0);
        cv.set_key(5.0, 3.0);
        g.get_mut(t).unwrap().anim.insert("/kind/TimeOffset/offset".into(), cv);
        g.apply_anim(4.0);
        let NodeKind::TimeOffset { offset } = g.get(t).unwrap().kind else { panic!() };
        assert_eq!(Sampler::new(&g).value(t, "/kind/TimeOffset/offset", 4.0), Some(offset as f32));
        // a setting that is not a whole number keeps its fraction
        assert_eq!(preview(&g, a, AMOUNT, "frame / 4", 5.0), Ok(1.25));
    }

    #[test]
    fn the_preview_of_a_count_below_zero_is_the_zero_it_rests_at() {
        // a Noise's type (a count) and its seed (which goes below zero) following -frame
        let mut g = Graph::default();
        let n = g.add("N", NodeKind::Noise(Box::default()), vec![None], [0.0, 0.0]);
        g.set_expression(n, "/kind/Noise/kind", "-frame").unwrap();
        g.set_expression(n, "/kind/Noise/seed", "-frame").unwrap();
        g.apply_anim(3.0);
        let NodeKind::Noise(np) = &g.get(n).unwrap().kind else { panic!() };
        assert_eq!((np.kind, np.seed), (0, -3));
        // the curve editor and the expression editor show what the node gets
        let mut s = Sampler::new(&g);
        assert_eq!(s.value(n, "/kind/Noise/kind", 3.0), Some(0.0));
        assert_eq!(s.value(n, "/kind/Noise/seed", 3.0), Some(-3.0));
        assert_eq!(preview(&g, n, "/kind/Noise/kind", "-frame", 3.0), Ok(0.0));
        assert_eq!(preview(&g, n, "/kind/Noise/kind", "frame", 3.0), Ok(3.0));
        // a frame offset goes below zero
        let t = g.add("T", NodeKind::TimeOffset { offset: 0 }, vec![None], [0.0, 0.0]);
        assert_eq!(preview(&g, t, "/kind/TimeOffset/offset", "-frame", 5.0), Ok(-5.0));
    }

    /// A curve drawn below zero asks the node's type once per setting, not once per sample (each
    /// asking copies the node's whole value and parses it).
    #[test]
    fn the_type_is_asked_once_per_setting_below_zero() {
        let mut g = Graph::default();
        let n = g.add("N", NodeKind::Noise(Box::default()), vec![None], [0.0, 0.0]);
        g.set_expression(n, "/kind/Noise/kind", "-frame").unwrap();
        g.set_expression(n, "/kind/Noise/seed", "-frame").unwrap();
        let asked = || TYPE_ASKED.with(|c| c.get());
        let before = asked();
        let mut s = Sampler::new(&g);
        for f in 1..=200 {
            assert_eq!(s.value(n, "/kind/Noise/kind", f as f32), Some(0.0));
            assert_eq!(s.value(n, "/kind/Noise/seed", f as f32), Some(-(f as f32)));
        }
        assert_eq!(asked() - before, 2, "400 samples below zero on two settings");
        // samples at zero or above never ask
        g.set_expression(n, "/kind/Noise/seed", "frame").unwrap();
        let before = asked();
        let mut s = Sampler::new(&g);
        for f in 0..=50 {
            assert_eq!(s.value(n, "/kind/Noise/seed", f as f32), Some(f as f32));
        }
        assert_eq!(asked(), before);
        // a value below what the seed's type holds is asked for itself: shown as apply leaves it
        g.set_expression(n, "/kind/Noise/seed", "-frame * 10000000000").unwrap();
        g.apply_anim(1.0);
        let NodeKind::Noise(np) = &g.get(n).unwrap().kind else { panic!() };
        assert_eq!(Sampler::new(&g).value(n, "/kind/Noise/seed", 1.0), Some(np.seed as f32));
    }

    #[test]
    fn lien_entre_noeuds_et_ordre() {
        let mut g = Graph::default();
        let a = chroma(&mut g, "A");
        let b = chroma(&mut g, "B");
        let c = chroma(&mut g, "C");
        g.fps = 24.0;
        // C reads B, which reads A: whatever the node order, A is ready first
        g.set_expression(c, AMOUNT, "B.amount + 1").unwrap();
        g.set_expression(b, AMOUNT, "A.amount * 2 + frame / 24").unwrap();
        g.set_expression(a, "/params/0", "time").unwrap();
        let plan = g.expr_plan(&mut Values::default());
        let pos = |k: (usize, &str)| plan.order.iter().position(|&i| plan.knobs[i] == (k.0, k.1.to_string())).unwrap();
        assert!(pos((b, AMOUNT)) < pos((c, AMOUNT)));
        assert!(plan.cyclic.is_empty());
        let NodeKind::Chromatic(cp) = &mut g.get_mut(a).unwrap().kind else { panic!() };
        cp.amount = 0.25;
        g.apply_anim(12.0);
        assert_eq!(amount(&g, b), 1.0);
        assert_eq!(amount(&g, c), 2.0);
        assert_eq!(g.get(a).unwrap().params[0], 0.5);
        // the referenced setting changes: the dependent nodes follow, and so do their hashes
        g.rehash(&[]);
        let (hb, hc) = (g.get(b).unwrap().hash, g.get(c).unwrap().hash);
        let NodeKind::Chromatic(cp) = &mut g.get_mut(a).unwrap().kind else { panic!() };
        cp.amount = 1.0;
        g.apply_anim(12.0);
        g.rehash(&[]);
        assert_eq!(amount(&g, b), 2.5);
        assert_eq!(amount(&g, c), 3.5);
        assert_ne!(g.get(b).unwrap().hash, hb);
        assert_ne!(g.get(c).unwrap().hash, hc);
        // the curve editor's sampler gives the same values, at any frame
        let mut s = Sampler::new(&g);
        assert_eq!(s.value(c, AMOUNT, 24.0), Some(4.0));
        assert_eq!(s.value(a, "/params/0", 48.0), Some(2.0));
        assert!(g.expr_errors.is_empty());
    }

    #[test]
    fn cycle_detecte() {
        let mut g = Graph::default();
        let a = chroma(&mut g, "A");
        let b = chroma(&mut g, "B");
        let c = chroma(&mut g, "C");
        // A and B read each other, C reads A; A has keys
        let mut cv = Curve::default();
        cv.set_key(1.0, 0.0);
        cv.set_key(11.0, 10.0);
        g.get_mut(a).unwrap().anim.insert(AMOUNT.into(), cv);
        g.set_expression(a, AMOUNT, "B.amount + 1").unwrap();
        let NodeKind::Chromatic(cp) = &mut g.get_mut(b).unwrap().kind else { panic!() };
        cp.amount = 0.7;
        g.set_expression(b, AMOUNT, "A.amount + 1").unwrap();
        g.set_expression(c, AMOUNT, "A.amount * 10").unwrap();
        let plan = g.expr_plan(&mut Values::default());
        assert_eq!(plan.cyclic.len(), 2);
        assert_eq!(plan.order.len(), 1);
        g.apply_anim(6.0);
        // the cycle falls back on the keyed value (A) and the static one (B); C reads A's
        assert!((amount(&g, a) - 5.0).abs() < 1e-4);
        assert!((amount(&g, b) - 0.7).abs() < 1e-6);
        assert!((amount(&g, c) - 50.0).abs() < 1e-3);
        assert!(g.expr_error(a, AMOUNT).unwrap().contains("cycle"));
        assert!(g.expr_error(b, AMOUNT).unwrap().contains("cycle"));
        assert!(g.expr_error(c, AMOUNT).is_none());
        // a setting reading itself is a cycle too; `curve` is not
        g.set_expression(c, AMOUNT, "C.amount + 1").unwrap();
        g.apply_anim(6.0);
        assert!(g.expr_error(c, AMOUNT).unwrap().contains("cycle"));
        g.set_expression(c, AMOUNT, "curve * 2").unwrap();
        g.apply_anim(6.0);
        assert!(g.expr_error(c, AMOUNT).is_none());
        // a broken expression: error, the static value stays
        let p1 = g.get(c).unwrap().params[1];
        g.set_expression(c, "/params/1", "Nobody.amount").unwrap();
        g.apply_anim(6.0);
        assert!(g.expr_error(c, "/params/1").unwrap().contains("Nobody"));
        assert_eq!(g.get(c).unwrap().params[1], p1);
        let mut s = Sampler::new(&g);
        assert_eq!(s.value(a, AMOUNT, 6.0), None);
        // the editor's preview: a new expression closing a cycle is seen before it is set
        assert!(preview(&g, c, "/params/2", "A.amount + 1", 6.0).is_err());
        let b2 = chroma(&mut g, "D");
        assert_eq!(preview(&g, b2, AMOUNT, "C.amount + frame", 6.0), Ok(amount(&g, c) + 6.0));
        g.set_expression(b2, AMOUNT, "C.amount + 1").unwrap();
        assert!(preview(&g, c, AMOUNT, "D.amount", 6.0).is_err());
    }

    #[test]
    fn courbe_et_valeur_de_base() {
        let mut g = Graph::default();
        let a = chroma(&mut g, "A");
        let NodeKind::Chromatic(cp) = &mut g.get_mut(a).unwrap().kind else { panic!() };
        cp.amount = 0.5;
        // without keys, `curve` is the value the setting had: no drift from frame to frame
        g.set_expression(a, AMOUNT, "curve + 1").unwrap();
        for f in [1.0, 2.0, 3.0, 3.0] {
            g.apply_anim(f);
            assert_eq!(amount(&g, a), 1.5);
        }
        // the history sees the setting at rest, whatever the frame
        g.set_expression(a, AMOUNT, "curve + frame").unwrap();
        g.apply_anim(2.0);
        let at2 = g.to_ron_string();
        g.apply_anim(9.0);
        assert_eq!(amount(&g, a), 9.5);
        assert_eq!(g.to_ron_string(), at2);
        // with keys, `curve` is the key curve
        g.get_mut(a).unwrap().anim.get_mut(AMOUNT).unwrap().set_key(1.0, 10.0);
        g.apply_anim(4.0);
        assert_eq!(amount(&g, a), 14.0);
        // a change by hand does not key an expression setting
        let NodeKind::Chromatic(cp) = &mut g.get_mut(a).unwrap().kind else { panic!() };
        cp.amount = 99.0;
        g.apply_anim(4.0);
        assert_eq!(amount(&g, a), 14.0);
        assert_eq!(g.get(a).unwrap().anim[AMOUNT].keys.len(), 1);
        // removed: the keys stay, the setting is keyed again
        g.set_expression(a, AMOUNT, "").unwrap();
        g.apply_anim(4.0);
        assert_eq!(amount(&g, a), 10.0);
        assert!(g.get(a).unwrap().anim[AMOUNT].expr.is_empty());
        // without keys, the whole animation entry goes
        g.set_expression(a, "/params/0", "frame").unwrap();
        g.set_expression(a, "/params/0", " ").unwrap();
        assert!(!g.get(a).unwrap().anim.contains_key("/params/0"));
        assert!(g.set_expression(a, "/kind/Chromatic/nothing", "1").is_err());
    }

    #[test]
    fn sauvegarde_et_anciennes_scenes() {
        let mut g = Graph::default();
        let a = chroma(&mut g, "A");
        let b = chroma(&mut g, "B");
        g.set_expression(b, AMOUNT, "A.amount * 2").unwrap();
        g.apply_anim(1.0);
        let text = g.to_ron_string();
        assert!(text.contains("A.amount * 2"));
        let mut back = Graph::from_ron_str(&text).unwrap();
        assert_eq!(back.get(b).unwrap().anim[AMOUNT].expr, "A.amount * 2");
        let NodeKind::Chromatic(cp) = &mut back.get_mut(a).unwrap().kind else { panic!() };
        cp.amount = 3.0;
        back.apply_anim(1.0);
        assert_eq!(amount(&back, b), 6.0);
        // a key curve without an expression saves as before (no new field written)
        let mut k = Graph::default();
        let c = chroma(&mut k, "C");
        k.get_mut(c).unwrap().anim.entry(AMOUNT.into()).or_default().set_key(1.0, 2.0);
        let text = k.to_ron_string();
        assert!(!text.contains("expr") && !text.contains("base"));
        assert_eq!(Graph::from_ron_str(&text).unwrap().get(c).unwrap().anim[AMOUNT].keys.len(), 1);
    }

    #[test]
    fn renommage() {
        assert_eq!(rename_node_refs("A.amount + BA.amount + x.A.y + A.center[0]", "A", "Z"), "Z.amount + BA.amount + x.A.y + Z.center[0]");
        let mut g = Graph::default();
        let a = chroma(&mut g, "A");
        let b = chroma(&mut g, "B");
        g.set_expression(b, AMOUNT, "A.amount * 2").unwrap();
        g.get_mut(a).unwrap().name = "Lens".into();
        g.rename_in_expressions("A", "Lens");
        assert_eq!(g.get(b).unwrap().anim[AMOUNT].expr, "Lens.amount * 2");
    }

    /// Nodes copied together read each other's copies once pasted, as their wires do: an expression
    /// naming a node of the copy follows that node's new name. Pasted into another scene, the copies
    /// are renamed (Lens2, Lens3 become Lens1, Lens2) and the expression read the wrong node (here
    /// itself: a cycle); in the same scene it read the original instead of its copy.
    #[test]
    fn pasted_expressions_read_the_pasted_nodes() {
        let set = |g: &mut Graph, id: usize, v: f32| {
            if let crate::NodeKind::Chromatic(c) = &mut g.get_mut(id).unwrap().kind {
                c.amount = v;
            }
        };
        let mut g = Graph::default();
        let a = chroma(&mut g, "Lens2");
        let b = chroma(&mut g, "Lens3");
        let other = chroma(&mut g, "Other");
        set(&mut g, a, 3.0);
        set(&mut g, other, 7.0);
        g.set_expression(b, AMOUNT, "Lens2.amount * 2").unwrap();
        // another scene: the copy of Lens2 is read (it was renamed Lens1, and the copy of Lens3, now
        // Lens2, read itself: a cycle)
        let mut h = Graph::default();
        let p = h.paste_nodes(&g.copy_nodes(&[a, b]).unwrap(), [0.0, 0.0], None).unwrap();
        h.apply_anim(1.0);
        assert_eq!(h.expr_error(p[1], AMOUNT), None);
        assert_eq!(amount(&h, p[1]), 6.0);
        g.set_expression(b, AMOUNT, "Lens2.amount * 2 + Other.amount * 0").unwrap();
        let text = g.copy_nodes(&[a, b]).unwrap();
        // the same scene: the copy reads the copy, the original the original; a node outside the copy keeps its name
        let p = g.paste_nodes(&text, [0.0, 300.0], None).unwrap();
        set(&mut g, p[0], 5.0);
        g.apply_anim(1.0);
        assert_eq!((amount(&g, b), amount(&g, p[1])), (6.0, 10.0));
        let e = &g.get(p[1]).unwrap().anim[AMOUNT].expr;
        assert!(e.starts_with(&format!("{}.amount", g.get(p[0]).unwrap().name)) && e.ends_with("Other.amount * 0"), "{e}");
        // two names swapped by the paste are swapped once, not twice
        assert_eq!(rename_node_refs_all("A.x + B.x", &[("A", "B"), ("B", "A")]), "B.x + A.x");
    }

    /// The graph's expression arrows: from the node read to the node whose expression reads it,
    /// once per pair, none for a node reading itself or for an expression that does not compile.
    #[test]
    fn expression_links_between_nodes() {
        let mut g = Graph::default();
        let a = chroma(&mut g, "A");
        let b = chroma(&mut g, "B");
        let c = chroma(&mut g, "C");
        g.set_expression(b, AMOUNT, "A.amount * 2 + A.amount").unwrap();
        g.set_expression(c, AMOUNT, "B.amount + amount + frame").unwrap();
        g.set_expression(a, "/params/0", "this.amount").unwrap();
        assert_eq!(g.expr_links(), vec![(a, b), (b, c)]);
        g.get_mut(b).unwrap().name = "Renamed".into();
        // C's expression names a node no longer there
        assert_eq!(g.expr_links(), vec![(a, b)]);
    }

    /// Ctrl+Alt+V: the copied node's settings, keys and expressions onto the nodes of its type; the
    /// targets keep their name, place and wires; a node of another type is left alone.
    #[test]
    fn values_pasted_onto_nodes_of_the_same_type() {
        let mut g = Graph::default();
        let a = chroma(&mut g, "A");
        let b = chroma(&mut g, "B");
        let src = g.add("Src", NodeKind::Constant(Default::default()), vec![], [0.0, 0.0]);
        let other = g.add("Grade1", NodeKind::Constant(Default::default()), vec![], [10.0, 20.0]);
        g.get_mut(b).unwrap().inputs[0] = Some(src);
        g.get_mut(b).unwrap().pos = [50.0, 60.0];
        if let NodeKind::Chromatic(c) = &mut g.get_mut(a).unwrap().kind {
            c.amount = 4.0;
        }
        g.get_mut(a).unwrap().params[3] = 2.5;
        g.set_expression(a, "/params/1", "frame").unwrap();
        let text = g.copy_nodes(&[a]).unwrap();
        let before = g.get(other).unwrap().clone();
        assert_eq!(g.paste_values(&text, &[b, other]), Some(vec![b]));
        let n = g.get(b).unwrap();
        assert_eq!((n.name.as_str(), n.pos, n.inputs[0]), ("B", [50.0, 60.0], Some(src)));
        assert_eq!((amount(&g, b), n.params[3]), (4.0, 2.5));
        assert_eq!(n.anim["/params/1"].expr, "frame");
        assert_eq!(g.get(other).unwrap().kind, before.kind);
        assert_eq!(g.paste_values("not nodes", &[b]), None);
    }
}
