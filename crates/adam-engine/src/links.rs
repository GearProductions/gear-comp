//! Linked nodes: a node linked to a master node of the same type uses all the master's
//! settings, except those it overrides locally.
//!
//! Settings are addressed like animation and expressions (anim.rs): JSON pointers into the
//! node's value `{ "kind": …, "params": […] }` (`/kind/ColorGrade/exposure`, `/params/3`).
//! Before every hash computation (`Graph::rehash`), `sync_links` rebuilds each linked node from
//! its master's value, with its overridden settings put back. A setting changed on a linked
//! node (any widget, an undo, an expression) is found by comparing the node with its last
//! synced value, and becomes an override by itself: nothing to ask, nothing to block.
//!
//! The link is not shared state: the linked node holds a full copy of the effective settings,
//! so deleting the master leaves it with those settings, independent, and every engine path
//! that reads a node's settings works unchanged.

use crate::anim::{node_value, set_node_value};
use crate::{hash_ser, Engine, Graph, Node, NodeKind};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Last synced state of a linked node (not saved): fingerprints of its own settings (and
/// overrides) and of its master's, and the value it was given then.
#[derive(Clone, Debug, Default)]
pub struct LinkSync {
    local: u64,
    master: u64,
    value: Value,
}

/// Values of the knob markers of the panels (adam-view/src/anim_ui.rs) are below this: never real
/// edits.
const MARKER: f64 = -1.0e36;

fn settings_hash(n: &Node) -> u64 {
    let mut h = blake3::Hasher::new();
    hash_ser::feed(&mut h, &n.kind);
    h.update(bytemuck::bytes_of(&n.params));
    for o in &n.overrides {
        h.update(o.as_bytes());
        h.update(&[0]);
    }
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
}

/// Is `path` (a setting) at or under `root` (an override), or the other way round?
pub fn path_overlaps(a: &str, b: &str) -> bool {
    let under = |x: &str, root: &str| x == root || (x.starts_with(root) && x.as_bytes().get(root.len()) == Some(&b'/'));
    under(a, b) || under(b, a)
}

/// Settings that differ between two node values. Objects are compared field by field, short
/// numeric arrays (vectors, colours, numbered params) element by element; any other array
/// (shapes, strokes, curves) is one setting.
fn diff(path: &str, a: &Value, b: &Value, out: &mut Vec<String>) {
    if a == b {
        return;
    }
    match (a, b) {
        (Value::Object(x), Value::Object(y)) if x.len() == y.len() && x.keys().all(|k| y.contains_key(k)) => {
            for (k, va) in x {
                diff(&format!("{path}/{}", k.replace('~', "~0").replace('/', "~1")), va, &y[k], out);
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() && x.len() <= 16 && x.iter().chain(y).all(Value::is_number) => {
            for (i, (va, vb)) in x.iter().zip(y).enumerate() {
                diff(&format!("{path}/{i}"), va, vb, out);
            }
        }
        _ => out.push(path.to_string()),
    }
}

fn has_marker(v: &Value) -> bool {
    match v {
        Value::Number(x) => x.as_f64().is_some_and(|f| f <= MARKER),
        Value::Array(a) => a.iter().any(has_marker),
        Value::Object(m) => m.values().any(has_marker),
        _ => false,
    }
}

/// Can a node of this type be linked? A Read's settings are its file: never shared. A group's
/// settings are its nodes: never shared either.
pub fn linkable(kind: &NodeKind) -> bool {
    !matches!(kind, NodeKind::Read { .. }) && clonable(kind)
}

/// Can a node of this type be cloned by force (Ctrl+Alt+Shift+K)? Every type that has settings
/// of its own: a Read too (its clones read the same file), not a group or its Input / Output.
pub fn clonable(kind: &NodeKind) -> bool {
    !kind.is_group_route()
}

fn same_type(a: &NodeKind, b: &NodeKind) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
}

impl Node {
    /// Is this setting (path) overridden on this linked node?
    pub fn is_overridden(&self, path: &str) -> bool {
        self.link.is_some() && self.overrides.iter().any(|o| path_overlaps(o, path))
    }
}

impl Graph {
    pub fn find_uid(&self, uid: u64) -> Option<usize> {
        self.nodes.iter().position(|n| n.as_ref().is_some_and(|n| n.uid == uid))
    }

    /// Master of a linked node (None if not linked or the master is gone).
    pub fn master_of(&self, id: usize) -> Option<usize> {
        self.get(id)?.link.and_then(|u| self.find_uid(u))
    }

    /// Nodes linked directly to `id`.
    pub fn linked_to(&self, id: usize) -> Vec<usize> {
        let Some(uid) = self.get(id).map(|n| n.uid) else { return Vec::new() };
        self.ids().filter(|&i| self.get(i).is_some_and(|n| n.link == Some(uid))).collect()
    }

    /// Does `id` reach `target` by following links upward?
    fn link_chain_reaches(&self, id: usize, target: usize) -> bool {
        let mut cur = Some(id);
        let mut seen = HashSet::new();
        while let Some(c) = cur {
            if c == target {
                return true;
            }
            if !seen.insert(c) {
                return false;
            }
            cur = self.master_of(c);
        }
        false
    }

    /// Nodes `id` can be linked to: same type, not itself, no cycle.
    pub fn link_candidates(&self, id: usize) -> Vec<usize> {
        let Some(n) = self.get(id) else { return Vec::new() };
        if !linkable(&n.kind) {
            return Vec::new();
        }
        self.ids().filter(|&m| m != id && self.get(m).is_some_and(|mn| same_type(&mn.kind, &n.kind)) && !self.link_chain_reaches(m, id)).collect()
    }

    /// Links `id` to `master`: it takes all the master's settings (no override yet).
    pub fn link_to(&mut self, id: usize, master: usize) -> Result<(), &'static str> {
        if !self.link_candidates(id).contains(&master) {
            return Err("these nodes cannot be linked (different types, a Read, or a link cycle)");
        }
        let muid = self.get(master).map(|n| n.uid).ok_or("no master")?;
        let n = self.get_mut(id).ok_or("no node")?;
        n.link = Some(muid);
        n.is_clone = false;
        n.overrides.clear();
        let uid = n.uid;
        self.link_sync.remove(&uid);
        self.sync_links();
        Ok(())
    }

    /// The node keeps its current settings and becomes independent.
    pub fn unlink(&mut self, id: usize) {
        if let Some(n) = self.get_mut(id) {
            n.link = None;
            n.is_clone = false;
            n.overrides.clear();
        }
    }

    /// The setting `path` of a linked node takes the master's value again.
    pub fn revert_override(&mut self, id: usize, path: &str) {
        if let Some(n) = self.get_mut(id) {
            n.overrides.retain(|o| !path_overlaps(o, path));
        }
        self.sync_links();
    }

    pub fn revert_all_overrides(&mut self, id: usize) {
        if let Some(n) = self.get_mut(id) {
            n.overrides.clear();
        }
        self.sync_links();
    }

    /// A copy of `id` linked to it (or to its master, with the same overrides, if it is itself
    /// linked), same inputs, placed beside it. Returns the new node.
    pub fn duplicate_linked(&mut self, id: usize, offset: [f32; 2]) -> Option<usize> {
        let src = self.get(id)?.clone();
        if !linkable(&src.kind) {
            return None;
        }
        let mut node = src.clone();
        node.name = self.unique_name(&src.name);
        node.uid = crate::new_uid();
        node.hash = 0;
        node.pos = [src.pos[0] + offset[0], src.pos[1] + offset[1]];
        if src.link.is_none() || self.master_of(id).is_none() {
            node.link = Some(src.uid);
            node.overrides.clear();
        }
        Some(self.insert_node(node))
    }

    /// Clones of the given nodes (Ctrl+Alt+Shift+K with `force`: a Read too), wired as they
    /// are, placed `offset` from them; settings shared both ways with them. Returns the clones
    /// (with the nodes copied plainly, groups among them).
    pub fn clone_nodes(&mut self, ids: &[usize], offset: [f32; 2], force: bool) -> Vec<usize> {
        let at = ids.iter().filter_map(|&i| self.get(i).map(|n| n.pos)).fold([f32::MAX, f32::MAX], |a, p| [a[0].min(p[0]), a[1].min(p[1])]);
        if at[0] == f32::MAX {
            return Vec::new();
        }
        let Some(text) = self.copy_as_clones(ids, force) else { return Vec::new() };
        let made = self.paste_nodes(&text, [at[0] + offset[0], at[1] + offset[1]], None).unwrap_or_default();
        self.sync_links();
        made
    }

    pub(crate) fn insert_node(&mut self, node: Node) -> usize {
        if let Some(i) = self.nodes.iter().position(Option::is_none) {
            self.nodes[i] = Some(node);
            i
        } else {
            self.nodes.push(Some(node));
            self.nodes.len() - 1
        }
    }

    /// Linked nodes take their master's settings (except their overrides); a setting changed
    /// on a linked node since the last pass becomes an override, on a clone it goes to the master
    /// (and from it to every clone). A link whose master is gone, of another type or in a cycle
    /// is dropped (the node keeps its settings).
    pub fn sync_links(&mut self) {
        if !self.nodes.iter().flatten().any(|n| n.link.is_some()) {
            self.link_sync.clear();
            return;
        }
        // a clone's change reaches its master in one pass, the master's other clones in the next
        for _ in 0..3 {
            if !self.sync_links_once() {
                break;
            }
        }
    }

    /// One pass of `sync_links`: true when a clone changed its master (another pass is needed).
    fn sync_links_once(&mut self) -> bool {
        let by_uid: HashMap<u64, usize> = self.ids().map(|i| (self.nodes[i].as_ref().unwrap().uid, i)).collect();
        // masters before the nodes linked to them (chains)
        let mut order = Vec::new();
        let mut drop = Vec::new();
        for id in self.ids().collect::<Vec<_>>() {
            let Some(mut u) = self.get(id).and_then(|n| n.link) else { continue };
            let mut depth = 0;
            let mut ok = true;
            loop {
                let Some(&m) = by_uid.get(&u) else {
                    ok = depth > 0;
                    break;
                };
                if m == id || depth > self.nodes.len() {
                    ok = false;
                    break;
                }
                depth += 1;
                match self.get(m).and_then(|n| n.link) {
                    Some(next) if by_uid.contains_key(&next) => u = next,
                    _ => break,
                }
            }
            if ok {
                order.push((depth, id, by_uid[&self.get(id).unwrap().link.unwrap()]));
            } else {
                drop.push(id);
            }
        }
        for id in drop {
            self.unlink(id);
        }
        order.sort();
        let mut live = HashSet::new();
        let mut pushed = false;
        for (_, id, m) in order {
            pushed |= self.sync_one(id, m);
            live.insert(self.get(id).map(|n| n.uid).unwrap_or(0));
        }
        self.link_sync.retain(|u, _| live.contains(u));
        pushed
    }

    /// Syncs linked node `id` with its master `mid`; true when it is a clone whose changes went
    /// to the master.
    fn sync_one(&mut self, id: usize, mid: usize) -> bool {
        let (Some(m), Some(n)) = (self.get(mid), self.get(id)) else { return false };
        if !same_type(&m.kind, &n.kind) || !(linkable(&n.kind) || (n.is_clone && clonable(&n.kind))) {
            self.unlink(id);
            return false;
        }
        let (mh, lh, uid) = (settings_hash(m), settings_hash(n), n.uid);
        let last = self.link_sync.get(&uid);
        if last.is_some_and(|s| s.local == lh && s.master == mh) {
            return false;
        }
        let local = node_value(n);
        let mut master = node_value(m);
        // a panel is marking its knobs (values replaced for one pass): wait for the real values
        if has_marker(&local) || has_marker(&master) {
            return false;
        }
        let is_clone = n.is_clone;
        let mut overrides = if is_clone { Default::default() } else { n.overrides.clone() };
        let mut pushed = false;
        if let Some(s) = last.filter(|s| s.local != lh) {
            let mut changed = Vec::new();
            diff("", &s.value, &local, &mut changed);
            if is_clone {
                // a clone: what changed on it changes on its master
                for p in &changed {
                    if let (Some(src), Some(dst)) = (local.pointer(p), master.pointer_mut(p)) {
                        *dst = src.clone();
                    }
                }
                if !changed.is_empty() {
                    let mm = self.get_mut(mid).unwrap();
                    pushed = set_node_value(mm, &master);
                    if !pushed {
                        master = node_value(self.get(mid).unwrap());
                    }
                }
            }
            for p in changed.into_iter().filter(|_| !is_clone) {
                if overrides.iter().any(|o| path_overlaps(o, &p) && p.starts_with(o.as_str())) {
                    continue;
                }
                overrides.retain(|o| !path_overlaps(o, &p));
                overrides.insert(p);
            }
        }
        let mh = if pushed { settings_hash(self.get(mid).unwrap()) } else { mh };
        let mut v = master;
        for p in &overrides {
            if let (Some(src), Some(dst)) = (local.pointer(p), v.pointer_mut(p)) {
                *dst = src.clone();
            }
        }
        let n = self.get_mut(id).unwrap();
        n.overrides = overrides;
        if v != local && !set_node_value(n, &v) {
            return pushed;
        }
        let st = LinkSync { local: settings_hash(n), master: mh, value: v };
        self.link_sync.insert(uid, st);
        pushed
    }
}

// ------------------------------------------------------- shots of a sequence --

/// A shot beside the one a Read comes from, with the matching render file.
#[derive(Clone, Debug, PartialEq)]
pub struct ShotMatch {
    /// Shot folder (`cam_SHA01`).
    pub shot: String,
    /// The matching file (a real file: first frame of the sequence), None if not found.
    pub file: Option<PathBuf>,
    /// Version folder used (`v06`), and whether it is the Read's own.
    pub version: String,
    pub same_version: bool,
}

/// Where the shot and the version sit in a render path.
#[derive(Clone, Debug, PartialEq)]
pub struct ShotPath {
    /// Path components (`/` separators).
    pub parts: Vec<String>,
    /// Index of the shot folder, and of the version folder (`v06`) if any.
    pub shot: usize,
    pub version: Option<usize>,
}

fn is_version(s: &str) -> bool {
    s.len() >= 2 && (s.starts_with('v') || s.starts_with('V')) && s[1..].chars().all(|c| c.is_ascii_digit())
}

fn version_num(s: &str) -> u32 {
    s[1..].parse().unwrap_or(0)
}

/// `name` with the whole-word occurrences of `old` (between non-alphanumeric characters)
/// replaced by `new`: `masterLayer_v06.####.exr` → `masterLayer_v03.####.exr`.
fn replace_word(name: &str, old: &str, new: &str) -> String {
    if old.is_empty() {
        return name.to_string();
    }
    let mut out = String::new();
    let mut rest = name;
    let mut prev: Option<char> = None;
    while let Some(i) = rest.find(old) {
        let before = rest[..i].chars().last().or(prev);
        let after = rest[i + old.len()..].chars().next();
        let word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
        out.push_str(&rest[..i]);
        out.push_str(if word(before) || word(after) { old } else { new });
        prev = old.chars().last();
        rest = &rest[i + old.len()..];
    }
    out.push_str(rest);
    out
}

/// A real file for a path or a sequence pattern (`####`): the first frame found.
pub fn existing_file(p: &str) -> Option<PathBuf> {
    if !p.contains('#') {
        return Path::new(p).is_file().then(|| PathBuf::from(p));
    }
    let (dir, name) = p.rsplit_once('/')?;
    let i = name.find('#')?;
    let j = name.rfind('#')? + 1;
    let (pre, post) = (&name[..i], &name[j..]);
    let mut hits: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|f| f.len() > pre.len() + post.len() && f.starts_with(pre) && f.ends_with(post) && f[pre.len()..f.len() - post.len()].chars().all(|c| c.is_ascii_digit()))
        .collect();
    hits.sort();
    hits.first().map(|f| PathBuf::from(format!("{dir}/{f}")))
}

fn subdirs(dir: &str) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).map(|r| r.flatten().filter(|e| e.file_type().is_ok_and(|t| t.is_dir())).filter_map(|e| e.file_name().into_string().ok()).collect()).unwrap_or_default();
    v.sort();
    v
}

impl ShotPath {
    /// Finds the shot folder of a render path: the deepest folder above the version
    /// (`.../03_OUTPUT/cam_SHA06/RENDER/v06/layer/layer_v06.####.exr`) that ends with a
    /// number and has siblings with the same prefix.
    pub fn parse(path: &str) -> Option<ShotPath> {
        let parts: Vec<String> = path.replace('\\', "/").split('/').map(str::to_string).collect();
        if parts.len() < 3 {
            return None;
        }
        let last_dir = parts.len() - 2;
        let version = (1..=last_dir).rev().find(|&i| is_version(&parts[i]));
        let top = version.map(|v| v - 1).unwrap_or(last_dir);
        for k in (1..=top).rev() {
            let name = &parts[k];
            if !name.ends_with(|c: char| c.is_ascii_digit()) || is_version(name) {
                continue;
            }
            let prefix = family(name);
            let parent = parts[..k].join("/");
            if subdirs(&parent).iter().any(|s| s != name && s.starts_with(prefix)) {
                return Some(ShotPath { parts, shot: k, version });
            }
        }
        None
    }

    pub fn shot_name(&self) -> &str {
        &self.parts[self.shot]
    }

    /// The path for another shot and version folder.
    pub fn retarget(&self, shot: &str, version: Option<&str>) -> String {
        let old = self.shot_name().to_string();
        let old_v = self.version.map(|v| self.parts[v].clone());
        self.parts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if i < self.shot {
                    return p.clone();
                }
                let mut s = replace_word(p, &old, shot);
                if let (Some(ov), Some(nv)) = (&old_v, version) {
                    if i >= self.version.unwrap_or(usize::MAX) {
                        s = replace_word(&s, ov, nv);
                    }
                }
                s
            })
            .collect::<Vec<_>>()
            .join("/")
    }

    /// Sibling shots of the same family (the shot name up to its first `_`, `cam_`), each with
    /// its matching file: the same version when present, otherwise the highest one that has it.
    pub fn siblings(&self) -> Vec<ShotMatch> {
        let parent = self.parts[..self.shot].join("/");
        let me = self.shot_name();
        let prefix = family(me);
        let mut out = Vec::new();
        for s in subdirs(&parent) {
            if s == me || !s.starts_with(prefix) {
                continue;
            }
            out.push(self.find_in(&s));
        }
        out
    }

    fn find_in(&self, shot: &str) -> ShotMatch {
        let Some(vi) = self.version else {
            let p = self.retarget(shot, None);
            return ShotMatch { shot: shot.into(), file: existing_file(&p), version: String::new(), same_version: true };
        };
        let mine = self.parts[vi].clone();
        let tmp = ShotPath { parts: self.parts.clone(), shot: self.shot, version: None };
        let vdir = tmp.retarget(shot, None).split('/').take(vi).collect::<Vec<_>>().join("/");
        let mut versions: Vec<String> = subdirs(&vdir).into_iter().filter(|v| is_version(v)).collect();
        versions.sort_by_key(|v| std::cmp::Reverse(version_num(v)));
        if let Some(i) = versions.iter().position(|v| *v == mine) {
            let v = versions.remove(i);
            versions.insert(0, v);
        }
        for v in versions {
            if let Some(f) = existing_file(&self.retarget(shot, Some(&v))) {
                return ShotMatch { shot: shot.into(), file: Some(f), same_version: v == mine, version: v };
            }
        }
        ShotMatch { shot: shot.into(), file: None, version: String::new(), same_version: false }
    }
}

/// Family of a shot name: up to and including its first `_` (`cam_SHA06` → `cam_`), otherwise
/// the name without its final number.
pub fn family(name: &str) -> &str {
    match name.find('_') {
        Some(i) if i + 1 < name.len() => &name[..=i],
        _ => name.trim_end_matches(|c: char| c.is_ascii_digit()),
    }
}

/// The sequence of a shot name: without its final number (`cam_SHA06` → `cam_SHA`).
pub fn sequence_of(name: &str) -> &str {
    name.trim_end_matches(|c: char| c.is_ascii_digit())
}

impl Engine {
    /// Duplicates a branch (Read + compositing + Write) for another shot: the Read `read` gets
    /// a new Read on `file`, every other node of `ids` a linked copy of the original; internal
    /// connections are rebuilt, outside inputs kept. The copy is placed to the right of the
    /// branch, on the first free spot. Returns the created nodes (the new Read first).
    pub fn duplicate_branch_for_shot(&mut self, ids: &[usize], read: usize, file: &Path, shot: &str) -> anyhow::Result<Vec<usize>> {
        let frame = self.graph.frame;
        let (src, keep) = self.read_file(file)?;
        self.graph.frame = frame;
        let ids: Vec<usize> = ids.iter().copied().filter(|&i| self.graph.get(i).is_some()).collect();
        // bounding box of the branch, the copy goes to its right without covering any node
        let (w, h) = (150.0f32, 60.0f32);
        let pos: Vec<[f32; 2]> = ids.iter().map(|&i| self.graph.get(i).unwrap().pos).collect();
        let x0 = pos.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
        let x1 = pos.iter().map(|p| p[0]).fold(f32::MIN, f32::max) + w;
        let y0 = pos.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        let y1 = pos.iter().map(|p| p[1]).fold(f32::MIN, f32::max) + h;
        let others: Vec<[f32; 2]> = self.graph.ids().filter(|i| !ids.contains(i)).filter_map(|i| self.graph.get(i).map(|n| n.pos)).collect();
        let gap = 80.0;
        let mut dx = x1 - x0 + gap;
        let free = |dx: f32| !others.iter().any(|p| p[0] + w > x0 + dx - gap * 0.5 && p[0] < x1 + dx + gap * 0.5 && p[1] + h > y0 && p[1] < y1);
        while !free(dx) {
            dx += (x1 - x0 + gap).max(w + gap) * 0.5;
        }
        let tag = shot.trim_start_matches(family(shot)).to_string();
        // names: the original's shot tag swapped (Read_SHA06 → Read_SHA19), else appended
        let old_tag = match self.graph.get(read).map(|n| &n.kind) {
            Some(NodeKind::Read { path, .. }) => ShotPath::parse(path).map(|sp| sp.shot_name().trim_start_matches(family(sp.shot_name())).to_string()),
            _ => None,
        }
        .filter(|t| !t.is_empty());
        let name_for = |g: &Graph, base: &str| {
            let want = match &old_tag {
                Some(o) if base.contains(o.as_str()) => base.replace(o.as_str(), &tag),
                _ => format!("{base}_{tag}"),
            };
            if g.nodes.iter().flatten().any(|o| o.name == want) { g.unique_name(&format!("{want}_")) } else { want }
        };
        let mut map = HashMap::new();
        let mut created = Vec::new();
        for &i in &ids {
            let n = self.graph.get(i).unwrap().clone();
            let new = if i == read {
                let name = name_for(&self.graph, &n.name);
                // same Read settings (frame range, missing frames…) on the sibling shot's file
                let mut kind = n.kind.clone();
                if let NodeKind::Read { source, path, .. } = &mut kind {
                    (*source, *path) = (src, keep.clone());
                }
                let id = self.graph.add(&name, kind, vec![], [n.pos[0] + dx, n.pos[1]]);
                if let Some(r) = self.graph.get_mut(id) {
                    r.thumb = n.thumb;
                    r.color = n.color;
                }
                id
            } else {
                let mut c = n.clone();
                c.name = name_for(&self.graph, &n.name);
                c.uid = crate::new_uid();
                c.hash = 0;
                c.pos = [n.pos[0] + dx, n.pos[1]];
                if linkable(&n.kind) && (n.link.is_none() || self.graph.master_of(i).is_none()) {
                    c.link = Some(n.uid);
                    c.overrides.clear();
                }
                self.graph.insert_node(c)
            };
            map.insert(i, new);
            created.push(new);
        }
        for &i in &ids {
            let n = self.graph.get(i).unwrap().clone();
            let new = map[&i];
            if i == read {
                continue;
            }
            if let Some(c) = self.graph.get_mut(new) {
                c.inputs = n.inputs.iter().map(|inp| inp.map(|s| map.get(&s).copied().unwrap_or(s))).collect();
            }
        }
        if let Some(k) = created.iter().position(|&c| c == map[&read]) {
            created.swap(0, k);
        }
        self.graph.sync_links();
        Ok(created)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GradeClassicParams, NodeKind};

    fn grade(gain: f32) -> NodeKind {
        NodeKind::GradeClassic(Box::new(GradeClassicParams { gain: [gain; 4], ..Default::default() }))
    }

    fn gain(g: &Graph, id: usize) -> [f32; 4] {
        match &g.get(id).unwrap().kind {
            NodeKind::GradeClassic(p) => p.gain,
            _ => panic!(),
        }
    }

    fn gp(g: &mut Graph, id: usize) -> &mut GradeClassicParams {
        match &mut g.get_mut(id).unwrap().kind {
            NodeKind::GradeClassic(p) => p,
            _ => panic!(),
        }
    }

    fn setup() -> (Graph, usize, usize) {
        let mut g = Graph::default();
        let m = g.add("Grade1", grade(2.0), vec![None], [0.0, 0.0]);
        let l = g.duplicate_linked(m, [200.0, 0.0]).unwrap();
        g.sync_links();
        (g, m, l)
    }

    #[test]
    fn master_edit_reaches_linked_node() {
        let (mut g, m, l) = setup();
        assert_eq!(g.get(l).unwrap().link, Some(g.get(m).unwrap().uid));
        assert_eq!(gain(&g, l), [2.0; 4]);
        gp(&mut g, m).gain = [3.0; 4];
        gp(&mut g, m).gamma = [0.5; 4];
        let sources = vec![std::sync::Arc::new(crate::Source::synthetic(8, 8))];
        let before = { g.rehash(&sources); g.get(l).unwrap().hash };
        gp(&mut g, m).lift = [0.1; 4];
        g.rehash(&sources);
        assert_eq!(gain(&g, l), [3.0; 4]);
        assert_eq!(gp(&mut g, l).lift, [0.1; 4]);
        assert_ne!(g.get(l).unwrap().hash, before, "the linked node's hash follows the master");
        assert!(g.get(l).unwrap().overrides.is_empty());
    }

    /// Ctrl+K then Ctrl+V: clones of the copied nodes; a change on any of them reaches the
    /// others, nothing becomes an override.
    #[test]
    fn clones_share_their_settings_both_ways() {
        let mut g = Graph::default();
        let m = g.add("Grade1", grade(2.0), vec![None], [0.0, 0.0]);
        let b = g.add("Blur1", NodeKind::Blur, vec![Some(m)], [0.0, 100.0]);
        let text = g.copy_as_clones(&[m, b], false).unwrap();
        let made = g.paste_nodes(&text, [300.0, 0.0], None).unwrap();
        let (c, cb) = (made[0], made[1]);
        assert_eq!(g.get(cb).unwrap().inputs[0], Some(c), "wired as the originals");
        assert!(g.get(c).unwrap().is_clone && g.get(c).unwrap().link == Some(g.get(m).unwrap().uid));
        g.sync_links();
        // the clone changed: the original follows
        gp(&mut g, c).gain = [4.0; 4];
        g.sync_links();
        assert_eq!(gain(&g, m), [4.0; 4]);
        assert!(g.get(c).unwrap().overrides.is_empty());
        // the original changed: the clone follows
        gp(&mut g, m).gamma = [0.5; 4];
        g.sync_links();
        assert_eq!(gp(&mut g, c).gamma, [0.5; 4]);
        // a second clone of the clone: of the original, all three share
        let c2 = g.clone_nodes(&[c], [0.0, 90.0], false)[0];
        assert_eq!(g.get(c2).unwrap().link, Some(g.get(m).unwrap().uid));
        gp(&mut g, c2).lift = [0.2; 4];
        g.sync_links();
        assert_eq!(gp(&mut g, m).lift, [0.2; 4]);
        assert_eq!(gp(&mut g, c).lift, [0.2; 4]);
        // declone: independent again
        g.unlink(c);
        gp(&mut g, c).gain = [9.0; 4];
        g.sync_links();
        assert_eq!(gain(&g, m), [4.0; 4]);
        // saved and read back: still clones
        let h = Graph::from_ron_str(&g.file_text().unwrap()).unwrap();
        assert!(h.get(c2).unwrap().is_clone);
    }

    /// A Read is cloned only by force (Ctrl+Alt+Shift+K); Ctrl+K copies it plainly.
    #[test]
    fn force_clone_takes_reads() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, "a.exr"), vec![], [0.0, 0.0]);
        let plain = g.clone_nodes(&[r], [200.0, 0.0], false)[0];
        assert!(g.get(plain).unwrap().link.is_none());
        let c = g.clone_nodes(&[r], [400.0, 0.0], true)[0];
        assert!(g.get(c).unwrap().is_clone);
        if let NodeKind::Read { path, .. } = &mut g.get_mut(c).unwrap().kind {
            *path = "b.exr".into();
        }
        g.sync_links();
        assert!(matches!(&g.get(r).unwrap().kind, NodeKind::Read { path, .. } if path == "b.exr"));
        assert!(matches!(&g.get(plain).unwrap().kind, NodeKind::Read { path, .. } if path == "a.exr"));
    }

    #[test]
    fn local_edit_becomes_override() {
        let (mut g, m, l) = setup();
        gp(&mut g, l).gain[1] = 5.0;
        g.sync_links();
        let o: Vec<_> = g.get(l).unwrap().overrides.iter().cloned().collect();
        assert_eq!(o, vec!["/kind/GradeClassic/gain/1".to_string()]);
        assert!(g.get(l).unwrap().is_overridden("/kind/GradeClassic/gain/1"));
        assert!(!g.get(l).unwrap().is_overridden("/kind/GradeClassic/gain/0"));
        // the master still drives the other settings, the override stays
        gp(&mut g, m).gain = [7.0; 4];
        gp(&mut g, m).gamma = [2.0; 4];
        g.sync_links();
        assert_eq!(gain(&g, l), [7.0, 5.0, 7.0, 7.0]);
        assert_eq!(gp(&mut g, l).gamma, [2.0; 4]);
        // revert: the master's value again
        g.revert_override(l, "/kind/GradeClassic/gain/1");
        assert_eq!(gain(&g, l), [7.0; 4]);
        assert!(g.get(l).unwrap().overrides.is_empty());
    }

    #[test]
    fn master_delete_keeps_settings() {
        let (mut g, m, l) = setup();
        gp(&mut g, m).gain = [4.0; 4];
        g.sync_links();
        g.remove(m);
        g.sync_links();
        assert_eq!(g.get(l).unwrap().link, None);
        assert_eq!(gain(&g, l), [4.0; 4]);
    }

    #[test]
    fn save_load_keeps_links() {
        let (mut g, m, l) = setup();
        gp(&mut g, l).gamma = [1.5; 4];
        g.sync_links();
        let text = ron::to_string(&g).unwrap();
        let mut g2 = Graph::from_ron_str(&text).unwrap();
        let n = g2.get(l).unwrap();
        assert_eq!(n.link, Some(g2.get(m).unwrap().uid));
        assert_eq!(n.overrides.len(), 4);
        gp(&mut g2, m).gain = [9.0; 4];
        gp(&mut g2, m).gamma = [3.0; 4];
        g2.sync_links();
        assert_eq!(gain(&g2, l), [9.0; 4]);
        assert_eq!(gp(&mut g2, l).gamma, [1.5; 4]);
        // an old scene (no link fields) still loads
        let old = text.replace(&format!("link:Some({}),", g.get(l).unwrap().link.unwrap()), "");
        assert!(Graph::from_ron_str(&old).is_ok());
    }

    #[test]
    fn no_cycles_and_types() {
        let (mut g, m, l) = setup();
        assert!(g.link_to(m, l).is_err(), "cycle refused");
        let b = g.add("Blur1", NodeKind::Blur, vec![None], [0.0, 0.0]);
        assert!(g.link_to(b, m).is_err(), "other type refused");
        let r = g.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
        assert!(g.duplicate_linked(r, [0.0, 0.0]).is_none());
        // a cycle written by hand in a file is dropped on sync
        let lu = g.get(l).unwrap().uid;
        g.get_mut(m).unwrap().link = Some(lu);
        g.sync_links();
        assert!(g.get(m).unwrap().link.is_none() || g.get(l).unwrap().link.is_none());
        // chain: a node linked to a linked node follows the root
        let (mut g, m, l) = setup();
        let k = g.add("Grade9", grade(1.0), vec![None], [0.0, 0.0]);
        g.link_to(k, l).unwrap();
        gp(&mut g, m).gain = [6.0; 4];
        g.sync_links();
        assert_eq!(gain(&g, k), [6.0; 4]);
    }

    #[test]
    fn paste_keeps_link() {
        let (mut g, m, l) = setup();
        let text = g.copy_nodes(&[l]).unwrap();
        let p = g.paste_nodes(&text, [0.0, 300.0], None).unwrap()[0];
        assert_eq!(g.get(p).unwrap().link, Some(g.get(m).unwrap().uid));
        // master and linked node pasted together: the copy follows the pasted master
        let text = g.copy_nodes(&[m, l]).unwrap();
        let ps = g.paste_nodes(&text, [0.0, 600.0], None).unwrap();
        assert_eq!(g.get(ps[1]).unwrap().link, Some(g.get(ps[0]).unwrap().uid));
        // pasted into a scene without the master: independent
        let mut g2 = Graph::default();
        let q = g2.paste_nodes(&g.copy_nodes(&[l]).unwrap(), [0.0, 0.0], None).unwrap()[0];
        assert_eq!(g2.get(q).unwrap().link, None);
    }

    #[test]
    fn shot_paths() {
        let sp = ShotPath { parts: "X:/P/03_OUTPUT/cam_SHA06/RENDER/v06/layer_02/layer_02_v06.####.exr".split('/').map(str::to_string).collect(), shot: 3, version: Some(5) };
        assert_eq!(sp.retarget("cam_SHA01", Some("v03")), "X:/P/03_OUTPUT/cam_SHA01/RENDER/v03/layer_02/layer_02_v03.####.exr");
        assert_eq!(replace_word("cam_SHA06_v06.exr", "v06", "v1"), "cam_SHA06_v1.exr");
        assert_eq!(replace_word("xcam_SHA06", "cam_SHA06", "B"), "xcam_SHA06");
        assert_eq!(family("cam_SHA06"), "cam_");
        assert_eq!(sequence_of("cam_SHA06"), "cam_SHA");
    }
}
