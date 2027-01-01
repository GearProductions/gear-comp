//! Groups: nodes collapsed into one node (Ctrl+G), opened to be edited inside (Ctrl+Enter) and
//! expanded back (Ctrl+Alt+G); gizmos (groups saved in a file and inserted again from the Node
//! menu), LiveGroups (a group whose nodes come from a scene file, read again when it changes)
//! and Precomps (nodes rendered by a scene of their own, read back by a group).
//!
//! The graph stays flat: every node of a group is a node of `Graph::nodes`, whose `group` field
//! holds the uid of its Group node (0: the scene's top level). Inside a group, Input nodes stand
//! for its inputs (in their `number` order) and an Output node for what it shows. The links the
//! engine follows are kept by `sync_groups` and never wired by hand:
//! - an Input node's only (hidden) input is its group's input of its number;
//! - a Group node's last (hidden) input is its Output node (its first input when the group is
//!   disabled).
//!
//! Group, Input and Output nodes then only route their image, as a Dot does: rendering,
//! formats, layers, frame ranges and hashes go through the group's nodes unchanged, and every
//! scene of an older build (no group) reads as it did.

use crate::anim::{node_value, set_node_value};
use crate::{Graph, Node, NodeKind, NODE_H};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Most inputs a group shows (its Input nodes beyond are left without image).
pub const MAX_GROUP_INPUTS: usize = 16;

/// A Group node's settings.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GroupParams {
    /// How many inputs it has: its Input nodes (kept by `sync_groups`).
    pub inputs: u32,
    /// Settings of its nodes shown on its own panel, under names of their own.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub knobs: Vec<GroupKnob>,
    /// Where its nodes come from (an ordinary group: from nowhere but the scene).
    #[serde(skip_serializing_if = "GroupSource::is_local")]
    pub source: GroupSource,
}

/// A setting of a node inside a group, shown on the group's panel.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GroupKnob {
    /// The uid of the node inside the group.
    pub node: u64,
    /// The setting: a JSON pointer into the node's value, as animation and expressions name it
    /// (`/kind/ColorGrade/exposure`, `/params/0`).
    pub path: String,
    /// Its name on the group's panel.
    pub label: String,
}

/// Where a group's nodes come from.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum GroupSource {
    /// The scene's own nodes.
    #[default]
    Local,
    /// A gizmo: the group of a gizmo file (`name`, found at `path`), read again when the file
    /// changes; its nodes are not edited in the scene (Convert to group makes them editable).
    /// `stamp`: the file's size and time when last read.
    Gizmo {
        #[serde(default)]
        name: String,
        #[serde(default)]
        path: String,
        #[serde(default)]
        stamp: String,
    },
    /// A LiveGroup: its nodes come from the group file `path`, read again when it changes,
    /// unless `editable` (Make editable): then they are the scene's, until published or read
    /// again.
    Live {
        #[serde(default)]
        path: String,
        #[serde(default)]
        editable: bool,
        #[serde(default)]
        stamp: String,
    },
    /// A Precomp: nodes rendered by the scene `scene` through its Write `write`, frames
    /// `first` to `last`; the group reads the frames written (its Read node).
    Precomp {
        #[serde(default)]
        scene: String,
        #[serde(default)]
        write: String,
        #[serde(default)]
        first: i32,
        #[serde(default)]
        last: i32,
    },
}

impl GroupSource {
    pub fn is_local(&self) -> bool {
        matches!(self, GroupSource::Local)
    }

    /// Are the group's nodes kept as their file has them (not edited in the scene)?
    pub fn locked(&self) -> bool {
        match self {
            GroupSource::Local => false,
            GroupSource::Gizmo { .. } | GroupSource::Precomp { .. } => true,
            GroupSource::Live { editable, .. } => !editable,
        }
    }

    /// The file the group's nodes are read from, when they follow one (a gizmo, a LiveGroup not
    /// being edited), and the stamp it had when last read.
    pub fn followed_file(&self) -> Option<(&str, &str)> {
        match self {
            GroupSource::Gizmo { path, stamp, .. } if !path.is_empty() => Some((path, stamp)),
            GroupSource::Live { path, editable: false, stamp } if !path.is_empty() => Some((path, stamp)),
            _ => None,
        }
    }

    fn set_stamp(&mut self, s: String) {
        if let GroupSource::Gizmo { stamp, .. } | GroupSource::Live { stamp, .. } = self {
            *stamp = s;
        }
    }
}

/// An Input node's settings.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GroupInputParams {
    /// Its rank among its group's inputs (0: the first), kept gapless by `sync_groups`.
    pub number: u32,
}

/// A file's size and modification time, as text: changes when the file is written again.
pub fn file_stamp(path: &Path) -> Option<String> {
    let m = std::fs::metadata(path).ok()?;
    let t = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    Some(format!("{}-{t}", m.len()))
}

/// The settings of a node that can be shown on its group's panel: the JSON pointers of the
/// numbers, booleans and texts of its value (`anim::node_value`), each element of a short list
/// of numbers on its own (a colour's red), the long lists (shapes, curves) left out.
pub fn knob_candidates(n: &Node) -> Vec<String> {
    fn walk(path: &str, v: &Value, out: &mut Vec<String>) {
        match v {
            Value::Number(_) | Value::Bool(_) | Value::String(_) => out.push(path.to_string()),
            Value::Array(a) if a.len() <= 16 && a.iter().all(Value::is_number) => {
                for k in 0..a.len() {
                    out.push(format!("{path}/{k}"));
                }
            }
            Value::Object(m) => {
                for (k, x) in m {
                    walk(&format!("{path}/{}", k.replace('~', "~0").replace('/', "~1")), x, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk("", &node_value(n), &mut out);
    out
}

/// A setting's name on the group's panel, made from its path (`/kind/Blur/size` → "size",
/// `/params/0` → "params 0").
pub fn knob_label(path: &str) -> String {
    let parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    match parts.as_slice() {
        [.., a, i] if i.parse::<usize>().is_ok() => format!("{a} {i}"),
        [.., a] => a.replace("~1", "/").replace("~0", "~"),
        [] => path.to_string(),
    }
}

impl Graph {
    /// The nodes of the group whose Group node has uid `group` (0: the top level), not those of
    /// the groups inside it.
    pub fn children(&self, group: u64) -> Vec<usize> {
        self.ids().filter(|&i| self.get(i).is_some_and(|n| n.group == group)).collect()
    }

    /// Every node inside Group node `id`, those of the groups in it too.
    pub fn descendants(&self, id: usize) -> Vec<usize> {
        let Some(uid) = self.get(id).filter(|n| matches!(n.kind, NodeKind::Group(_))).map(|n| n.uid) else { return Vec::new() };
        let mut by_group: HashMap<u64, Vec<usize>> = HashMap::new();
        for i in self.ids() {
            let n = self.get(i).unwrap();
            if n.group != 0 {
                by_group.entry(n.group).or_default().push(i);
            }
        }
        let (mut out, mut stack, mut seen) = (Vec::new(), vec![uid], HashSet::new());
        while let Some(g) = stack.pop() {
            if !seen.insert(g) {
                continue;
            }
            for &c in by_group.get(&g).map(Vec::as_slice).unwrap_or(&[]) {
                out.push(c);
                if let Some(cn) = self.get(c).filter(|n| matches!(n.kind, NodeKind::Group(_))) {
                    stack.push(cn.uid);
                }
            }
        }
        out
    }

    /// The Group nodes from the top level down to group `group` (uids, `group` last); empty for
    /// the top level.
    pub fn group_path(&self, group: u64) -> Vec<u64> {
        let mut path = Vec::new();
        let mut cur = group;
        while cur != 0 && path.len() <= self.nodes.len() {
            path.push(cur);
            cur = self.find_uid(cur).and_then(|i| self.get(i)).map(|n| n.group).unwrap_or(0);
        }
        path.reverse();
        path
    }

    /// The Input nodes of Group node `id`, by number.
    pub fn group_inputs(&self, id: usize) -> Vec<usize> {
        let Some(uid) = self.get(id).map(|n| n.uid) else { return Vec::new() };
        let mut v: Vec<(u32, usize)> = self
            .children(uid)
            .into_iter()
            .filter_map(|i| match &self.get(i)?.kind {
                NodeKind::GroupInput(ip) => Some((ip.number, i)),
                _ => None,
            })
            .collect();
        v.sort();
        v.into_iter().map(|(_, i)| i).collect()
    }

    /// The Output node of Group node `id` (the first one, when there are several).
    pub fn group_output(&self, id: usize) -> Option<usize> {
        let uid = self.get(id)?.uid;
        self.children(uid).into_iter().find(|&i| self.get(i).is_some_and(|n| n.kind == NodeKind::GroupOutput))
    }

    /// The number a new Input node of group `group` takes: after its last one.
    pub fn next_input_number(&self, group: u64) -> u32 {
        if group == 0 {
            return 0;
        }
        self.nodes
            .iter()
            .flatten()
            .filter(|n| n.group == group)
            .filter_map(|n| match &n.kind {
                NodeKind::GroupInput(ip) => Some(ip.number + 1),
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// The Group node a node belongs to (None at the top level).
    pub fn parent_group(&self, id: usize) -> Option<usize> {
        let g = self.get(id)?.group;
        (g != 0).then(|| self.find_uid(g)).flatten()
    }

    /// Keeps the groups' hidden links (see the module): each group's inputs follow its Input
    /// nodes (an Input deleted takes its wire with it, the others keep theirs), its last input is
    /// its Output node, each Input node reads its group's input. A node whose group is gone goes
    /// to the top level. A link that would close a loop is left empty.
    pub fn sync_groups(&mut self) {
        if !self.nodes.iter().flatten().any(|n| n.group != 0 || n.kind.is_group_route()) {
            return;
        }
        let groups: HashMap<u64, usize> = self.ids().filter(|&i| matches!(self.get(i).unwrap().kind, NodeKind::Group(_))).map(|i| (self.get(i).unwrap().uid, i)).collect();
        // nodes of a group that is gone (or of themselves) go to the top level
        for n in self.nodes.iter_mut().flatten() {
            if n.group != 0 && (n.group == n.uid || !groups.contains_key(&n.group)) {
                n.group = 0;
            }
        }
        // groups inside each other in a circle (a scene edited by hand): out to the top level
        let mut ordered: Vec<(u64, usize)> = groups.iter().map(|(u, i)| (*u, *i)).collect();
        ordered.sort_by_key(|p| p.1);
        for &(_, gid) in &ordered {
            let mut cur = self.get(gid).map(|n| n.group).unwrap_or(0);
            let mut steps = 0;
            while cur != 0 && steps <= groups.len() {
                cur = groups.get(&cur).and_then(|&i| self.get(i)).map(|n| n.group).unwrap_or(0);
                steps += 1;
            }
            if cur != 0 {
                if let Some(n) = self.get_mut(gid) {
                    n.group = 0;
                }
            }
        }
        let mut by_group: HashMap<u64, Vec<usize>> = HashMap::new();
        for i in self.ids() {
            let n = self.get(i).unwrap();
            if n.group != 0 && matches!(n.kind, NodeKind::GroupInput(_) | NodeKind::GroupOutput) {
                by_group.entry(n.group).or_default().push(i);
            }
        }
        for (uid, gid) in ordered {
            let kids = by_group.remove(&uid).unwrap_or_default();
            let mut ins: Vec<(u32, usize)> = kids
                .iter()
                .filter_map(|&i| match &self.get(i)?.kind {
                    NodeKind::GroupInput(ip) => Some((ip.number, i)),
                    _ => None,
                })
                .collect();
            ins.sort();
            let out = kids.iter().copied().filter(|&i| self.get(i).is_some_and(|n| n.kind == NodeKind::GroupOutput)).min();
            let Some(g) = self.get(gid) else { continue };
            let old_n = match &g.kind {
                NodeKind::Group(gp) => gp.inputs as usize,
                _ => continue,
            };
            let old_ext: Vec<Option<usize>> = g.inputs.iter().take(old_n).copied().collect();
            let n = ins.len().min(MAX_GROUP_INPUTS);
            // each Input keeps the wire of the number it had (a gap closes, its wire leaves)
            let ext: Vec<Option<usize>> = ins.iter().take(n).map(|(num, _)| old_ext.get(*num as usize).copied().flatten().filter(|&s| self.get(s).is_some())).collect();
            let disabled = g.disabled;
            for (k, &(num, iid)) in ins.iter().enumerate() {
                if num != k as u32 {
                    if let Some(NodeKind::GroupInput(ip)) = self.get_mut(iid).map(|n| &mut n.kind) {
                        ip.number = k as u32;
                    }
                }
            }
            let mut hidden = if disabled { ext.first().copied().flatten() } else { out };
            if hidden.is_some_and(|h| h == gid || self.depends_on(h, gid)) {
                hidden = None;
            }
            let mut want = ext.clone();
            want.push(hidden);
            if let Some(g) = self.get_mut(gid) {
                if let NodeKind::Group(gp) = &mut g.kind {
                    if gp.inputs as usize != n {
                        gp.inputs = n as u32;
                    }
                }
                if g.inputs != want {
                    g.inputs = want;
                }
            }
            for (k, &(_, iid)) in ins.iter().enumerate() {
                let mut src = if k < n { ext[k] } else { None };
                if src.is_some_and(|s| s == iid || self.depends_on(s, iid)) {
                    src = None;
                }
                if let Some(nd) = self.get_mut(iid) {
                    if nd.inputs != [src] {
                        nd.inputs = vec![src];
                    }
                }
            }
        }
        // Input nodes outside any group: nothing comes in
        for n in self.nodes.iter_mut().flatten() {
            if n.group == 0 && matches!(n.kind, NodeKind::GroupInput(_)) && n.inputs != [None] {
                n.inputs = vec![None];
            }
        }
    }

    /// Ctrl+G: the given nodes (of one graph level) go into a new Group node, put where they
    /// were. Each node feeding them from outside becomes an input of the group (an Input node
    /// inside, above the first node it fed); the node they end with (the one feeding the
    /// outside, the lowest one) goes to the group's Output, and what it fed outside (the viewer
    /// too) is fed by the group. Returns the Group node.
    pub fn collapse_to_group(&mut self, ids: &[usize]) -> Result<usize, String> {
        let mut sel: Vec<usize> = ids.iter().copied().filter(|&i| self.get(i).is_some()).collect();
        sel.sort_unstable();
        sel.dedup();
        if sel.is_empty() {
            return Err("Group: select the nodes to group first".into());
        }
        let parent = self.get(sel[0]).unwrap().group;
        if sel.iter().any(|&i| self.get(i).unwrap().group != parent) {
            return Err("Group: the nodes are not all in the same group".into());
        }
        if sel.iter().any(|&i| matches!(self.get(i).unwrap().kind, NodeKind::GroupInput(_) | NodeKind::GroupOutput)) {
            return Err("Group: the group's own Input and Output nodes stay where they are".into());
        }
        let set: HashSet<usize> = sel.iter().copied().collect();
        let visible = |n: &Node| n.kind.input_names().len();
        // the nodes fed from outside, left to right: the sources, in the order they are first met
        let mut by_x = sel.clone();
        by_x.sort_by(|a, b| {
            let (pa, pb) = (self.get(*a).unwrap().pos, self.get(*b).unwrap().pos);
            pa[0].total_cmp(&pb[0]).then(pa[1].total_cmp(&pb[1]))
        });
        let mut sources: Vec<usize> = Vec::new();
        let mut uses: Vec<(usize, usize, usize)> = Vec::new();
        for &i in &by_x {
            let n = self.get(i).unwrap();
            for k in 0..visible(n) {
                if let Some(s) = n.inputs.get(k).copied().flatten().filter(|s| !set.contains(s) && self.get(*s).is_some()) {
                    uses.push((i, k, s));
                    if !sources.contains(&s) {
                        sources.push(s);
                    }
                }
            }
        }
        sources.truncate(MAX_GROUP_INPUTS);
        // what the selection feeds outside (listed inputs only: the hidden links follow)
        let mut consumers: Vec<(usize, usize, usize)> = Vec::new();
        for o in self.ids() {
            if set.contains(&o) {
                continue;
            }
            let on = self.get(o).unwrap();
            for k in 0..visible(on) {
                if let Some(s) = on.inputs.get(k).copied().flatten().filter(|s| set.contains(s)) {
                    consumers.push((o, k, s));
                }
            }
        }
        let lowest = |v: &mut dyn Iterator<Item = usize>| v.max_by(|a, b| self.get(*a).unwrap().pos[1].total_cmp(&self.get(*b).unwrap().pos[1]));
        let fed_inside: HashSet<usize> = sel.iter().flat_map(|&i| self.get(i).unwrap().inputs.iter().take(visible(self.get(i).unwrap())).flatten().copied().collect::<Vec<_>>()).collect();
        let out_node = lowest(&mut consumers.iter().map(|c| c.2))
            .or_else(|| lowest(&mut sel.iter().copied().filter(|i| !fed_inside.contains(i))))
            .or_else(|| lowest(&mut sel.iter().copied()))
            .unwrap();
        // the group where the nodes were
        let (mut min, mut max) = ([f32::MAX; 2], [f32::MIN; 2]);
        for &i in &sel {
            let p = self.get(i).unwrap().pos;
            min = [min[0].min(p[0]), min[1].min(p[1])];
            max = [max[0].max(p[0]), max[1].max(p[1])];
        }
        let saved = self.open_group;
        self.open_group = parent;
        let name = self.unique_name("Group");
        let g = self.add(&name, NodeKind::Group(Box::default()), vec![], [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5]);
        let guid = self.get(g).unwrap().uid;
        for &i in &sel {
            self.get_mut(i).unwrap().group = guid;
        }
        self.open_group = guid;
        let mut inputs = Vec::new();
        for (k, &s) in sources.iter().enumerate() {
            let first = uses.iter().find(|u| u.2 == s).map(|u| u.0).unwrap_or(sel[0]);
            let fp = self.get(first).unwrap().pos;
            let iid = self.add(&format!("Input{}", k + 1), NodeKind::GroupInput(Box::new(crate::groups::GroupInputParams { number: k as u32 })), vec![], [fp[0] + k as f32 * 20.0, min[1] - 2.5 * NODE_H - 60.0]);
            inputs.push(iid);
            for &(c, slot, _) in uses.iter().filter(|u| u.2 == s) {
                self.get_mut(c).unwrap().inputs[slot] = Some(iid);
            }
        }
        let op = self.get(out_node).unwrap().pos;
        self.add("Output", NodeKind::GroupOutput, vec![Some(out_node)], [op[0], max[1] + 2.5 * NODE_H + 60.0]);
        self.open_group = saved;
        if let Some(gn) = self.get_mut(g) {
            gn.inputs = sources.iter().map(|&s| Some(s)).collect();
            if let NodeKind::Group(gp) = &mut gn.kind {
                gp.inputs = sources.len() as u32;
            }
        }
        for (c, slot, _) in consumers {
            self.get_mut(c).unwrap().inputs[slot] = Some(g);
        }
        for v in self.viewer.iter_mut() {
            if v.is_some_and(|x| set.contains(&x)) {
                *v = Some(g);
            }
        }
        self.sync_groups();
        Ok(g)
    }

    /// Ctrl+Alt+Shift+G: copies of the given nodes (of one graph level) go into a new Group
    /// node, put to the right of them; the nodes themselves stay as they were. The copies are
    /// wired among themselves as the nodes are, and what fed the nodes from outside feeds the
    /// group. Returns the Group node.
    pub fn copy_to_group(&mut self, ids: &[usize]) -> Result<usize, String> {
        let sel: Vec<usize> = ids.iter().copied().filter(|&i| self.get(i).is_some()).collect();
        if sel.is_empty() {
            return Err("Copy to group: select the nodes to copy first".into());
        }
        let parent = self.get(sel[0]).unwrap().group;
        if sel.iter().any(|&i| self.get(i).unwrap().group != parent) {
            return Err("Group: the nodes are not all in the same group".into());
        }
        if sel.iter().any(|&i| matches!(self.get(i).unwrap().kind, NodeKind::GroupInput(_) | NodeKind::GroupOutput)) {
            return Err("Group: the group's own Input and Output nodes stay where they are".into());
        }
        let text = self.copy_nodes(&sel).ok_or("Copy to group: select the nodes to copy first")?;
        let (mut min, mut max_x) = ([f32::MAX; 2], f32::MIN);
        for &i in &sel {
            let p = self.get(i).unwrap().pos;
            min = [min[0].min(p[0]), min[1].min(p[1])];
            max_x = max_x.max(p[0]);
        }
        let saved = self.open_group;
        self.open_group = parent;
        let created = self.paste_nodes(&text, [max_x + 4.0 * NODE_H + 120.0, min[1]], None);
        self.open_group = saved;
        let created = created.ok_or("Copy to group: the nodes could not be copied")?;
        // (the copies of a group's nodes stay in their copied group)
        let top: Vec<usize> = created.into_iter().filter(|&i| self.get(i).is_some_and(|n| n.group == parent)).collect();
        self.collapse_to_group(&top)
    }

    /// Ctrl+Alt+G: Group node `id` gives its nodes back to the graph it is in, placed where it
    /// was, wired as they were inside: what its inputs received goes to the nodes its Input nodes
    /// fed, what it fed receives what its Output received. Its Input and Output nodes, and its
    /// exposed settings, go with it. Returns the nodes given back.
    pub fn expand_group(&mut self, id: usize) -> Result<Vec<usize>, String> {
        let Some(g) = self.get(id).filter(|n| matches!(n.kind, NodeKind::Group(_))).cloned() else { return Err("Ungroup: select a group".into()) };
        let n_in = g.kind.input_names().len();
        let ins = self.group_inputs(id);
        let out = self.group_output(id);
        let out_src = out.and_then(|o| self.get(o)).and_then(|o| o.inputs.first().copied().flatten());
        let mut route: HashMap<usize, Option<usize>> = HashMap::new();
        for (k, &i) in ins.iter().enumerate() {
            route.insert(i, if k < n_in { g.inputs.get(k).copied().flatten() } else { None });
        }
        if let Some(o) = out {
            route.insert(o, out_src);
        }
        let kids: Vec<usize> = self.children(g.uid).into_iter().filter(|i| !route.contains_key(i)).collect();
        // what fed an Input, fed by the group's Output: the wire around them
        route.insert(id, out_src);
        for o in self.ids().collect::<Vec<_>>() {
            if o == id || route.contains_key(&o) {
                continue;
            }
            let on = self.get_mut(o).unwrap();
            let listed = on.kind.input_names().len();
            for k in 0..listed.min(on.inputs.len()) {
                if let Some(to) = on.inputs[k].and_then(|s| route.get(&s)) {
                    on.inputs[k] = *to;
                }
            }
        }
        for v in self.viewer.iter_mut() {
            if let Some(to) = v.and_then(|x| route.get(&x)) {
                *v = *to;
            }
        }
        // the nodes centred where the group was
        let (mut min, mut max) = ([f32::MAX; 2], [f32::MIN; 2]);
        for &k in &kids {
            let p = self.get(k).unwrap().pos;
            min = [min[0].min(p[0]), min[1].min(p[1])];
            max = [max[0].max(p[0]), max[1].max(p[1])];
        }
        let shift = if kids.is_empty() { [0.0, 0.0] } else { [g.pos[0] - (min[0] + max[0]) * 0.5, g.pos[1] + NODE_H * 0.5 - (min[1] + max[1]) * 0.5] };
        for &k in &kids {
            let n = self.get_mut(k).unwrap();
            n.group = g.group;
            n.pos = [n.pos[0] + shift[0], n.pos[1] + shift[1]];
        }
        for (i, _) in route.iter().filter(|(i, _)| **i != id) {
            self.remove_one(*i);
        }
        self.remove_one(id);
        self.sync_groups();
        Ok(kids)
    }

    /// The group file of Group node `id`: a scene holding only the group (top level) and its
    /// nodes, with their uids (gizmo files, LiveGroup files). Its inputs come from nowhere.
    pub fn group_file(&self, id: usize) -> Option<Graph> {
        let mut clip = self.clip_of(&[id])?;
        let mut g = Graph::default();
        // (uids kept: a LiveGroup read back finds its exposed settings by them)
        let mut ids: HashMap<usize, usize> = HashMap::new();
        for (k, (old, _)) in clip.nodes.iter().enumerate() {
            ids.insert(*old, k);
        }
        for (old, n) in clip.nodes.iter_mut() {
            n.inputs = n.inputs.iter().map(|i| i.and_then(|s| ids.get(&s).copied())).collect();
            n.hash = 0;
            if *old == id {
                n.group = 0;
                n.inputs.iter_mut().for_each(|i| *i = None);
            }
        }
        g.nodes = clip.nodes.into_iter().map(|(_, n)| Some(n)).collect();
        g.sync_groups();
        Some(g)
    }

    /// The Group node at the top level of a group file (`group_file`).
    pub fn file_group(&self) -> Option<usize> {
        self.ids().find(|&i| self.get(i).is_some_and(|n| n.group == 0 && matches!(n.kind, NodeKind::Group(_))))
    }

    /// A group file's group inserted into this scene, in the open group, its top-left corner at
    /// `at`. Returns the new Group node.
    pub fn insert_group_file(&mut self, file: &Graph, at: [f32; 2]) -> Option<usize> {
        let gid = file.file_group()?;
        let clip = file.clip_of(&[gid])?;
        let uid = file.get(gid)?.uid;
        let (_, uids) = self.paste_clip(clip, Some(at), None)?;
        self.find_uid(*uids.get(&uid)?)
    }

    /// Group node `id` takes the nodes of a group file's group (a gizmo or LiveGroup read again),
    /// and its exposed settings (a LiveGroup keeps its own when the file has none). It keeps its
    /// name, place, inputs and source; its exposed settings keep their values (by name).
    pub fn reload_group_from(&mut self, id: usize, file: &Graph) -> Result<(), String> {
        let uid = self.get(id).filter(|n| matches!(n.kind, NodeKind::Group(_))).map(|n| n.uid).ok_or("not a group")?;
        let fid = file.file_group().ok_or("the file holds no group")?;
        let fuid = file.get(fid).unwrap().uid;
        let file_knobs = match &file.get(fid).unwrap().kind {
            NodeKind::Group(gp) => gp.knobs.clone(),
            _ => Vec::new(),
        };
        // the values of the exposed settings, by name
        let kept: Vec<(String, Value)> = self.group_knobs(id).into_iter().filter_map(|(k, _)| Some((k.label.clone(), self.knob_value(&k)?))).collect();
        // the group's own settings, with the name of their node (found again by it)
        let old_knobs: Vec<(crate::groups::GroupKnob, String)> = self.group_knobs(id).into_iter().map(|(k, n)| (k, self.get(n).unwrap().name.clone())).collect();
        let mut inner: Vec<usize> = file.descendants(fid);
        inner.sort_unstable();
        let clip = file.clip_of(&inner);
        for d in self.descendants(id) {
            self.remove_one(d);
        }
        let mut uids = HashMap::new();
        let mut pasted_ids = Vec::new();
        if let Some(mut clip) = clip {
            for (_, n) in clip.nodes.iter_mut() {
                if n.group == fuid {
                    n.group = 0;
                }
            }
            let saved = self.open_group;
            self.open_group = uid;
            let pasted = self.paste_clip(clip, None, None);
            self.open_group = saved;
            if let Some((ids, map)) = pasted {
                (pasted_ids, uids) = (ids, map);
            }
        }
        // the file's settings when it has some, else the group's own, found in the new nodes by
        // their node's name
        let knobs: Vec<crate::groups::GroupKnob> = if !file_knobs.is_empty() {
            file_knobs.into_iter().filter_map(|mut k| {
                k.node = *uids.get(&k.node)?;
                Some(k)
            }).collect()
        } else {
            old_knobs
                .into_iter()
                .filter_map(|(mut k, name)| {
                    k.node = pasted_ids.iter().filter_map(|&i| self.get(i)).find(|n| n.name == name)?.uid;
                    Some(k)
                })
                .collect()
        };
        if let Some(NodeKind::Group(gp)) = self.get_mut(id).map(|n| &mut n.kind) {
            gp.knobs = knobs.clone();
        }
        for k in knobs {
            if let Some((_, v)) = kept.iter().find(|(l, _)| *l == k.label) {
                self.set_knob_value(&k, v.clone());
            }
        }
        self.sync_groups();
        Ok(())
    }

    /// Reads group file `path` into Group node `id` (`reload_group_from`) and notes its stamp.
    pub fn reload_group_file(&mut self, id: usize, path: &Path) -> Result<(), String> {
        let file = Graph::load(path).map_err(|e| format!("{}: {e:#}", path.display()))?;
        self.reload_group_from(id, &file)?;
        let stamp = file_stamp(path).unwrap_or_default();
        if let Some(NodeKind::Group(gp)) = self.get_mut(id).map(|n| &mut n.kind) {
            gp.source.set_stamp(stamp);
        }
        Ok(())
    }

    /// Writes Group node `id` as a group file (a gizmo, a LiveGroup published).
    pub fn save_group_file(&self, id: usize, path: &Path) -> Result<(), String> {
        let mut g = self.group_file(id).ok_or("not a group")?;
        // the file's own group: an ordinary one (the scene that reads it says how)
        if let Some(fid) = g.file_group() {
            if let Some(NodeKind::Group(gp)) = g.get_mut(fid).map(|n| &mut n.kind) {
                gp.source = GroupSource::Local;
            }
        }
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        g.save(path).map_err(|e| format!("{}: {e:#}", path.display()))
    }

    /// The exposed settings of Group node `id` whose node is still in it, with that node.
    pub fn group_knobs(&self, id: usize) -> Vec<(crate::groups::GroupKnob, usize)> {
        let Some(NodeKind::Group(gp)) = self.get(id).map(|n| &n.kind) else { return Vec::new() };
        gp.knobs.iter().filter_map(|k| Some((k.clone(), self.find_uid(k.node)?))).collect()
    }

    /// The value of an exposed setting (None: its node or setting is gone).
    pub fn knob_value(&self, k: &GroupKnob) -> Option<Value> {
        let n = self.get(self.find_uid(k.node)?)?;
        node_value(n).pointer(&k.path).cloned()
    }

    /// Sets an exposed setting's value on its node; false when it cannot take it.
    pub fn set_knob_value(&mut self, k: &GroupKnob, v: Value) -> bool {
        let Some(id) = self.find_uid(k.node) else { return false };
        let n = self.get_mut(id).unwrap();
        let mut val = node_value(n);
        match val.pointer_mut(&k.path) {
            Some(slot) if *slot != v => *slot = v,
            Some(_) => return true,
            None => return false,
        }
        set_node_value(n, &val)
    }

    /// Shows setting `path` of node `node` on the panel of its group (the Group node it is in),
    /// named `label` (made from the path when empty). False when the node is in no group or the
    /// setting is already shown.
    pub fn expose_knob(&mut self, node: usize, path: &str, label: &str) -> bool {
        let Some(g) = self.parent_group(node) else { return false };
        let Some(uid) = self.get(node).map(|n| n.uid) else { return false };
        let label = if label.trim().is_empty() { knob_label(path) } else { label.trim().to_string() };
        let Some(NodeKind::Group(gp)) = self.get_mut(g).map(|n| &mut n.kind) else { return false };
        if gp.knobs.iter().any(|k| k.node == uid && k.path == path) {
            return false;
        }
        gp.knobs.push(GroupKnob { node: uid, path: path.to_string(), label });
        true
    }

    /// A Precomp of the given nodes (of one graph level): the scene that renders them (them
    /// and every node upstream, and a Write below the node they end with, writing `output`, an
    /// EXR sequence). Returns the scene, its Write's name and the node they end with.
    pub fn precomp_scene(&self, ids: &[usize], output: &str) -> Result<(Graph, String, usize), String> {
        let mut sel: Vec<usize> = ids.iter().copied().filter(|&i| self.get(i).is_some()).collect();
        sel.sort_unstable();
        sel.dedup();
        if sel.is_empty() {
            return Err("Precomp: select the nodes to precompose first".into());
        }
        let level = self.get(sel[0]).unwrap().group;
        if sel.iter().any(|&i| self.get(i).unwrap().group != level || matches!(self.get(i).unwrap().kind, NodeKind::GroupInput(_) | NodeKind::GroupOutput)) {
            return Err("Precomp: select nodes of one graph, without a group's Input or Output".into());
        }
        let set: HashSet<usize> = sel.iter().copied().collect();
        // the node they end with: the one feeding the rest of the scene, else the lowest one not
        // feeding another of them
        let visible = |n: &Node| n.kind.input_names().len();
        let feeds_out = sel.iter().copied().filter(|&s| self.ids().any(|o| !set.contains(&o) && self.get(o).is_some_and(|on| on.inputs.iter().take(visible(on)).any(|i| *i == Some(s))))).collect::<Vec<_>>();
        let fed: HashSet<usize> = sel.iter().flat_map(|&i| self.get(i).unwrap().inputs.iter().take(visible(self.get(i).unwrap())).flatten().copied().collect::<Vec<_>>()).collect();
        let pick = |v: Vec<usize>| v.into_iter().max_by(|a, b| self.get(*a).unwrap().pos[1].total_cmp(&self.get(*b).unwrap().pos[1]));
        let end = pick(feeds_out).or_else(|| pick(sel.iter().copied().filter(|i| !fed.contains(i)).collect())).unwrap();
        // every node upstream, on the same level (a group's Input reached: refused)
        let mut all: Vec<usize> = Vec::new();
        let mut stack = sel.clone();
        let mut seen = HashSet::new();
        while let Some(i) = stack.pop() {
            if !seen.insert(i) {
                continue;
            }
            let n = self.get(i).unwrap();
            if matches!(n.kind, NodeKind::GroupInput(_)) {
                return Err("Precomp: these nodes read their group's inputs; precompose them at the top level, or the whole group".into());
            }
            all.push(i);
            stack.extend(n.inputs.iter().take(visible(n)).flatten().copied());
        }
        all.sort_unstable();
        let clip = self.clip_of(&all).ok_or("Precomp: nothing to copy")?;
        let end_uid = self.get(end).unwrap().uid;
        let mut scene = Graph { fps: self.fps, in_out: self.in_out, anim_range: self.anim_range, ..Default::default() };
        let (_, uids) = scene.paste_clip(clip, None, None).ok_or("Precomp: nothing to copy")?;
        let end2 = uids.get(&end_uid).and_then(|u| scene.find_uid(*u)).ok_or("Precomp: the last node was not copied")?;
        let ep = scene.get(end2).unwrap().pos;
        let write = scene.add(
            "Write_precomp",
            NodeKind::Write {
                path: output.to_string(),
                format: "exr16".into(),
                display: "Rec.1886 Rec.709 - Display".into(),
                view: "ACES 2.0 - SDR 100 nits (Rec.709)".into(),
                extra: String::new(),
                proj_id: 0,
                cam_id: 2,
                follow_viewer: false,
                range: 1,
                exr_compression: String::new(),
                out_space: String::new(),
                custom_first: 0,
                custom_last: 0,
                skip_existing: false,
                keep_source: false,
            },
            vec![Some(end2)],
            [ep[0], ep[1] + 3.0 * NODE_H + 40.0],
        );
        scene.viewer[0] = Some(write);
        let name = scene.get(write).unwrap().name.clone();
        Ok((scene, name, end))
    }

    /// Ctrl+Shift+P, once the Precomp's scene is written (`precomp_scene`): the given nodes
    /// are replaced by a Precomp group reading `read_path` (the frames its scene writes), fed
    /// to what they fed. `end`: the node they end with. Returns the Precomp's Group node; its
    /// Read needs `Engine::resolve_reads`.
    pub fn replace_by_precomp(&mut self, ids: &[usize], end: usize, scene: &str, write: &str, read_path: &str, range: (i32, i32)) -> Result<usize, String> {
        let set: HashSet<usize> = ids.iter().copied().filter(|&i| self.get(i).is_some()).collect();
        let en = self.get(end).ok_or("Precomp: the last node is gone")?.clone();
        let saved = self.open_group;
        self.open_group = en.group;
        let stem = Path::new(scene).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "Precomp".into());
        let name = self.unique_name(&format!("{}_", stem.replace(|c: char| !c.is_ascii_alphanumeric() && c != '_', "_")));
        let src = GroupSource::Precomp { scene: scene.to_string(), write: write.to_string(), first: range.0, last: range.1 };
        let g = self.add(&name, NodeKind::Group(Box::new(GroupParams { source: src, ..Default::default() })), vec![], en.pos);
        let guid = self.get(g).unwrap().uid;
        self.open_group = guid;
        let rd = self.add("Read_precomp", NodeKind::read(usize::MAX, read_path), vec![], [0.0, 0.0]);
        if let Some(n) = self.get_mut(rd) {
            n.thumb = true;
        }
        self.add("Output", NodeKind::GroupOutput, vec![Some(rd)], [0.0, 3.0 * NODE_H + 80.0]);
        self.open_group = saved;
        for o in self.ids().collect::<Vec<_>>() {
            if set.contains(&o) || o == g {
                continue;
            }
            let on = self.get_mut(o).unwrap();
            let listed = on.kind.input_names().len();
            for k in 0..listed.min(on.inputs.len()) {
                if on.inputs[k] == Some(end) {
                    on.inputs[k] = Some(g);
                }
            }
        }
        for v in self.viewer.iter_mut() {
            if v.is_some_and(|x| set.contains(&x)) {
                *v = Some(g);
            }
        }
        for &i in &set {
            self.remove(i);
        }
        self.sync_groups();
        Ok(g)
    }
}

/// The agents' `group_nodes` tool (agent.rs).
pub fn agent_call(e: &mut crate::Engine, a: &Value) -> Result<Value, String> {
    use crate::agent::{arg_id, ids_arg};
    use serde_json::json;
    match a.get("action").and_then(Value::as_str).unwrap_or("") {
        "collapse" => {
            let ids = ids_arg(e, a, "ids")?;
            let g = e.graph.collapse_to_group(&ids)?;
            let name = e.graph.get(g).map(|n| n.name.clone()).unwrap_or_default();
            Ok(json!({"ok": true, "id": g, "name": name, "inputs": e.graph.get(g).map(|n| n.kind.input_names().len()).unwrap_or(0)}))
        }
        "expand" => {
            let id = arg_id(a, "id")?;
            let back = e.graph.expand_group(id)?;
            Ok(json!({"ok": true, "nodes": back}))
        }
        "contents" => {
            let id = arg_id(a, "id")?;
            let uid = e.graph.get(id).filter(|n| matches!(n.kind, NodeKind::Group(_))).map(|n| n.uid).ok_or("no group with this id")?;
            let nodes: Vec<Value> = e
                .graph
                .children(uid)
                .into_iter()
                .filter_map(|i| {
                    let n = e.graph.get(i)?;
                    Some(json!({"id": i, "name": n.name, "type": crate::agent::node_type(n), "inputs": n.inputs.iter().take(n.kind.input_names().len()).collect::<Vec<_>>()}))
                })
                .collect();
            let knobs: Vec<Value> = e.graph.group_knobs(id).into_iter().map(|(k, n)| json!({"node": n, "path": k.path, "label": k.label})).collect();
            Ok(json!({"nodes": nodes, "inputs": e.graph.group_inputs(id), "output": e.graph.group_output(id), "exposed": knobs}))
        }
        "expose" => {
            let node = arg_id(a, "node")?;
            let path = a.get("path").and_then(Value::as_str).ok_or("missing argument “path”")?;
            let n = e.graph.get(node).ok_or("no node with this id")?;
            if node_value(n).pointer(path).is_none() {
                return Err(format!("node {node} has no setting {path} (see node_details)"));
            }
            if e.graph.parent_group(node).is_none() {
                return Err("this node is in no group".into());
            }
            let label = a.get("label").and_then(Value::as_str).unwrap_or("");
            if !e.graph.expose_knob(node, path, label) {
                return Err("this setting is already shown on the group's panel".into());
            }
            Ok(json!({"ok": true}))
        }
        o => Err(format!("unknown action “{o}” (collapse, expand, contents, expose)")),
    }
}

/// The Precomp files of a scene for the nodes ending with `name`: its scene and its frames
/// (`<folder>/<name>.####.exr`), in the folder `precomp/<name>` beside the scene.
pub fn precomp_paths(scene: &Path, name: &str) -> (std::path::PathBuf, String) {
    let dir = scene.parent().map(Path::to_path_buf).unwrap_or_default().join("precomp").join(name);
    let file = dir.join(format!("{name}.{}", adam_core::scene::EXT));
    let frames = dir.join(format!("{name}.####.exr")).to_string_lossy().replace('\\', "/");
    (file, frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Read → Grade → Blur → Write, the Grade and the Blur to group.
    fn chain() -> (Graph, usize, usize, usize, usize) {
        let mut g = Graph::default();
        let rd = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let gr = g.add("Grade1", NodeKind::GradeClassic(Box::default()), vec![Some(rd), None], [0.0, 100.0]);
        let bl = g.add("Blur1", NodeKind::Blur, vec![Some(gr)], [0.0, 200.0]);
        let wr = g.add("Dot1", NodeKind::Dot, vec![Some(bl)], [80.0, 300.0]);
        g.viewer[0] = Some(bl);
        (g, rd, gr, bl, wr)
    }

    #[test]
    fn collapse_wires_the_group_like_its_nodes() {
        let (mut g, rd, gr, bl, dot) = chain();
        let grp = g.collapse_to_group(&[gr, bl]).unwrap();
        let uid = g.get(grp).unwrap().uid;
        assert_eq!(g.get(gr).unwrap().group, uid);
        assert_eq!(g.get(bl).unwrap().group, uid);
        // one input (the Read), the Dot and the viewer fed by the group
        assert_eq!(g.get(grp).unwrap().kind.input_names().len(), 1);
        assert_eq!(g.get(grp).unwrap().inputs[0], Some(rd));
        assert_eq!(g.get(dot).unwrap().inputs[0], Some(grp));
        assert_eq!(g.viewer[0], Some(grp));
        // inside: Input → Grade → Blur → Output, and the hidden links
        let ins = g.group_inputs(grp);
        assert_eq!(ins.len(), 1);
        assert_eq!(g.get(gr).unwrap().inputs[0], Some(ins[0]));
        assert_eq!(g.get(ins[0]).unwrap().inputs, vec![Some(rd)]);
        let out = g.group_output(grp).unwrap();
        assert_eq!(g.get(out).unwrap().inputs[0], Some(bl));
        assert_eq!(g.passthrough(grp), Some(out));
        // the image reaches the Dot through the group
        assert!(g.depends_on(dot, rd));
        assert_eq!(g.children(0).len(), 3, "Read, Group, Dot at the top level");
    }

    #[test]
    fn copy_to_group_keeps_the_nodes_and_groups_wired_copies() {
        let (mut g, rd, gr, bl, dot) = chain();
        let before = g.ids().count();
        let grp = g.copy_to_group(&[gr, bl]).unwrap();
        // the originals untouched
        assert_eq!(g.get(gr).unwrap().group, 0);
        assert_eq!(g.get(bl).unwrap().inputs[0], Some(gr));
        assert_eq!(g.get(dot).unwrap().inputs[0], Some(bl));
        assert_eq!(g.viewer[0], Some(bl));
        // the group: fed by the Read, its copies wired Input → Grade → Blur → Output
        assert_eq!(g.get(grp).unwrap().inputs[0], Some(rd));
        let uid = g.get(grp).unwrap().uid;
        let kids = g.children(uid);
        let ins = g.group_inputs(grp);
        let out = g.group_output(grp).unwrap();
        let blur = g.get(out).unwrap().inputs[0].unwrap();
        assert!(matches!(g.get(blur).unwrap().kind, NodeKind::Blur) && blur != bl);
        let grade = g.get(blur).unwrap().inputs[0].unwrap();
        assert!(matches!(g.get(grade).unwrap().kind, NodeKind::GradeClassic(_)) && grade != gr);
        assert_eq!(g.get(grade).unwrap().inputs[0], Some(ins[0]));
        assert_eq!(kids.len(), 4, "Input, Grade, Blur, Output");
        assert_eq!(g.ids().count(), before + 1 + 4);
        assert!(g.depends_on(grp, rd));
        assert!(g.copy_to_group(&[]).is_err());
    }

    #[test]
    fn expand_gives_the_nodes_back_as_they_were() {
        let (mut g, rd, gr, bl, dot) = chain();
        let grp = g.collapse_to_group(&[gr, bl]).unwrap();
        let back = g.expand_group(grp).unwrap();
        assert_eq!(back.len(), 2);
        assert!(g.get(grp).is_none());
        assert_eq!(g.get(gr).unwrap().inputs[0], Some(rd));
        assert_eq!(g.get(gr).unwrap().group, 0);
        assert_eq!(g.get(dot).unwrap().inputs[0], Some(bl));
        assert_eq!(g.viewer[0], Some(bl));
        assert_eq!(g.ids().count(), 4, "no Input or Output left");
    }

    #[test]
    fn deleting_an_input_keeps_the_other_wires() {
        let mut g = Graph::default();
        let a = g.add("A", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let b = g.add("B", NodeKind::read(0, String::new()), vec![], [300.0, 0.0]);
        let m = g.add("Merge1", NodeKind::Merge, vec![Some(a), Some(b), None], [0.0, 100.0]);
        let grp = g.collapse_to_group(&[m]).unwrap();
        assert_eq!(g.get(grp).unwrap().inputs[..2], [Some(a), Some(b)]);
        let ins = g.group_inputs(grp);
        g.remove(ins[0]);
        g.sync_groups();
        assert_eq!(g.get(grp).unwrap().kind.input_names().len(), 1);
        assert_eq!(g.get(grp).unwrap().inputs[0], Some(b), "the second input's wire moved up with it");
        assert_eq!(g.get(ins[1]).unwrap().inputs, vec![Some(b)]);
        // a new Input: a new, empty input after the others
        g.open_group = g.get(grp).unwrap().uid;
        let n = g.add("Input", NodeKind::GroupInput(Box::default()), vec![], [0.0, 0.0]);
        g.sync_groups();
        assert_eq!(g.get(grp).unwrap().kind.input_names().len(), 2);
        assert_eq!(g.get(grp).unwrap().inputs[..2], [Some(b), None]);
        assert!(matches!(&g.get(n).unwrap().kind, NodeKind::GroupInput(ip) if ip.number == 1));
    }

    #[test]
    fn deleting_a_group_deletes_its_nodes_and_copies_take_them() {
        let (mut g, rd, gr, bl, _) = chain();
        let grp = g.collapse_to_group(&[gr, bl]).unwrap();
        let before = g.ids().count();
        // copied and pasted: a second group with nodes of its own, wired the same way
        let text = g.copy_nodes(&[grp]).unwrap();
        let made = g.paste_nodes(&text, [500.0, 0.0], Some(rd)).unwrap();
        assert_eq!(made.len(), 5, "group, Grade, Blur, Input, Output");
        assert_eq!(g.ids().count(), before + 5);
        let g2 = made[0];
        assert!(matches!(g.get(g2).unwrap().kind, NodeKind::Group(_)));
        assert_eq!(g.get(g2).unwrap().inputs[0], Some(rd));
        let uid2 = g.get(g2).unwrap().uid;
        assert_eq!(g.children(uid2).len(), 4);
        let out2 = g.group_output(g2).unwrap();
        assert!(g.depends_on(out2, rd), "the copy's nodes read its own input");
        g.remove(g2);
        assert_eq!(g.ids().count(), before);
        g.remove(grp);
        assert_eq!(g.ids().count(), 2, "Read and Dot left");
    }

    #[test]
    fn groups_save_and_load() {
        let (mut g, rd, gr, bl, dot) = chain();
        let grp = g.collapse_to_group(&[gr, bl]).unwrap();
        assert!(g.expose_knob(bl, "/params/0", "Size"));
        let text = g.file_text().unwrap();
        let h = Graph::from_ron_str(&text).unwrap();
        assert_eq!(h.get(grp).unwrap().inputs, g.get(grp).unwrap().inputs, "hidden link made again");
        assert_eq!(h.get(dot).unwrap().inputs[0], Some(grp));
        assert_eq!(h.group_inputs(grp).len(), 1);
        assert_eq!(h.get(h.group_inputs(grp)[0]).unwrap().inputs, vec![Some(rd)]);
        let knobs = h.group_knobs(grp);
        assert_eq!(knobs.len(), 1);
        assert_eq!(knobs[0].0.label, "Size");
        assert!(h.loops_cut.is_empty());
        // a scene without groups writes no group field
        let (plain, ..) = chain();
        assert!(!plain.file_text().unwrap().contains("group"));
    }

    #[test]
    fn exposed_settings_read_and_write_the_node() {
        let (mut g, _, gr, bl, _) = chain();
        let grp = g.collapse_to_group(&[gr, bl]).unwrap();
        assert!(g.expose_knob(bl, "/params/0", ""));
        let (k, _) = g.group_knobs(grp)[0].clone();
        assert_eq!(k.label, "params 0");
        assert!(g.set_knob_value(&k, serde_json::json!(25.0)));
        assert_eq!(g.get(bl).unwrap().params[0], 25.0);
        assert_eq!(g.knob_value(&k), Some(serde_json::json!(25.0)));
        assert!(!g.expose_knob(bl, "/params/0", "again"), "shown once");
        assert!(knob_candidates(g.get(bl).unwrap()).contains(&"/params/0".to_string()));
    }

    #[test]
    fn group_file_round_trip_and_reload_keeps_values() {
        let (mut g, rd, gr, bl, _) = chain();
        let grp = g.collapse_to_group(&[gr, bl]).unwrap();
        g.expose_knob(bl, "/params/0", "Size");
        let file = g.group_file(grp).unwrap();
        assert_eq!(file.ids().count(), 5);
        // (its outside inputs empty; the hidden last one is its Output)
        let fgn = file.get(file.file_group().unwrap()).unwrap();
        assert!(fgn.inputs.iter().take(fgn.kind.input_names().len()).all(Option::is_none));
        assert_eq!(fgn.inputs.last().copied().flatten(), file.group_output(file.file_group().unwrap()));
        // inserted into another scene: a working group
        let mut other = Graph::default();
        let r2 = other.add("Plate", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let ins = other.insert_group_file(&file, [0.0, 100.0]).unwrap();
        other.connect(r2, ins, 0);
        other.sync_groups();
        assert!(other.depends_on(other.group_output(ins).unwrap(), r2));
        let (k, node) = other.group_knobs(ins)[0].clone();
        assert!(matches!(other.get(node).unwrap().kind, NodeKind::Blur));
        // a value set on the instance survives a reload of a changed file
        other.set_knob_value(&k, serde_json::json!(7.0));
        let mut changed = file.clone();
        let fb = changed.ids().find(|&i| changed.get(i).unwrap().kind == NodeKind::Blur).unwrap();
        changed.get_mut(fb).unwrap().params[1] = 3.0;
        other.reload_group_from(ins, &changed).unwrap();
        let (k, node) = other.group_knobs(ins)[0].clone();
        assert_eq!(other.get(node).unwrap().params[0], 7.0, "exposed value kept");
        assert_eq!(other.get(node).unwrap().params[1], 3.0, "the file's change taken");
        assert_eq!(other.knob_value(&k), Some(serde_json::json!(7.0)));
        assert_eq!(other.get(ins).unwrap().inputs[0], Some(r2), "its wires kept");
        assert_eq!(other.ids().count(), 6);
        let _ = rd;
    }

    #[test]
    fn nested_groups_and_ungroup_inside() {
        let (mut g, rd, gr, bl, dot) = chain();
        let inner = g.collapse_to_group(&[bl]).unwrap();
        let outer = g.collapse_to_group(&[gr, inner]).unwrap();
        let ou = g.get(outer).unwrap().uid;
        assert_eq!(g.get(inner).unwrap().group, ou);
        assert_eq!(g.group_path(g.get(bl).unwrap().group), vec![ou, g.get(inner).unwrap().uid]);
        assert!(g.depends_on(dot, rd));
        assert_eq!(g.descendants(outer).len(), 2 + 2 + 3, "Grade, inner group, its Input/Output, Blur, Input/Output of outer");
        g.expand_group(inner).unwrap();
        assert_eq!(g.get(bl).unwrap().group, ou);
        assert!(g.depends_on(dot, rd));
        assert!(g.depends_on(dot, bl));
    }

    #[test]
    fn a_disabled_group_passes_its_first_input() {
        let (mut g, rd, gr, bl, _) = chain();
        let grp = g.collapse_to_group(&[gr, bl]).unwrap();
        g.get_mut(grp).unwrap().disabled = true;
        g.sync_groups();
        assert_eq!(g.passthrough(grp), Some(rd));
    }

    #[test]
    fn loops_through_a_group_are_refused() {
        let (mut g, rd, gr, bl, dot) = chain();
        let grp = g.collapse_to_group(&[gr, bl]).unwrap();
        // the Dot (fed by the group) into the group's input: a loop
        assert!(!g.connect(dot, grp, 0));
        assert_eq!(g.get(grp).unwrap().inputs[0], Some(rd));
    }

    #[test]
    fn precomp_scene_holds_the_nodes_and_a_write() {
        let (mut g, rd, gr, bl, dot) = chain();
        let (scene, write, end) = g.precomp_scene(&[gr, bl], "D:/x/p.####.exr").unwrap();
        assert_eq!(end, bl);
        assert_eq!(scene.ids().count(), 4, "Read, Grade, Blur, Write");
        let w = scene.ids().find(|&i| scene.get(i).unwrap().name == write).unwrap();
        assert!(matches!(&scene.get(w).unwrap().kind, NodeKind::Write { path, .. } if path == "D:/x/p.####.exr"));
        let p = g.replace_by_precomp(&[gr, bl], end, "D:/x/p.adam", &write, "D:/x/p.####.exr", (1, 10)).unwrap();
        assert!(g.get(gr).is_none() && g.get(bl).is_none());
        assert_eq!(g.get(dot).unwrap().inputs[0], Some(p));
        assert!(matches!(&g.get(p).unwrap().kind, NodeKind::Group(gp) if matches!(gp.source, GroupSource::Precomp { .. })));
        let out = g.group_output(p).unwrap();
        let read = g.get(out).unwrap().inputs[0].unwrap();
        assert!(matches!(&g.get(read).unwrap().kind, NodeKind::Read { path, .. } if path == "D:/x/p.####.exr"));
        assert!(g.get(rd).is_some(), "the nodes upstream stay");
    }

    #[test]
    fn knob_labels() {
        assert_eq!(knob_label("/kind/Blur/size"), "size");
        assert_eq!(knob_label("/params/3"), "params 3");
        assert_eq!(knob_label("/kind/ColorGrade/gain/1"), "gain 1");
    }
}
