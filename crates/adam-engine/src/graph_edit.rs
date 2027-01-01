//! Edits behind the Node Graph's layout commands, on the graph alone (the interface and the
//! agents share them): auto-placement (L), splay (U and its variants), connecting backward onto
//! the A input, swapping A and B (Shift+X), moving a node up or down its branch (Ctrl+Up /
//! Ctrl+Down), duplicating nodes as a new branch (Alt+B) and a node taking another's place.
//!
//! Sizes: the functions that place nodes take the size each node is drawn at (`size`: width and
//! height in graph units; a Dot is positioned by its centre, the other nodes by their top-left
//! corner). `plain_size` is the one the agents assume.

use crate::{Graph, Node, NodeKind, NODE_H, NODE_W};

/// Room between a node and the one placed under it.
pub const GAP_Y: f32 = 60.0;
/// Room between two nodes side by side.
pub const GAP_X: f32 = 40.0;
/// A Dot's drawn square (its grab area).
const DOT: f32 = 14.0;

/// The size a node is drawn at with thumbnails on (the view's default), without its label line.
pub fn plain_size(n: &Node) -> [f32; 2] {
    if n.kind == NodeKind::Dot {
        [DOT, DOT]
    } else if n.thumb {
        [NODE_W, 104.0]
    } else {
        [NODE_W, NODE_H]
    }
}

/// A node's rectangle [x0, y0, x1, y1] at the given size.
pub fn rect_of(n: &Node, size: [f32; 2]) -> [f32; 4] {
    if n.kind == NodeKind::Dot {
        [n.pos[0] - size[0] * 0.5, n.pos[1] - size[1] * 0.5, n.pos[0] + size[0] * 0.5, n.pos[1] + size[1] * 0.5]
    } else {
        [n.pos[0], n.pos[1], n.pos[0] + size[0], n.pos[1] + size[1]]
    }
}

/// The position that puts the top centre of a node of this size at `tc`.
fn pos_from_top_centre(dot: bool, size: [f32; 2], tc: [f32; 2]) -> [f32; 2] {
    if dot {
        [tc[0], tc[1] + size[1] * 0.5]
    } else {
        [tc[0] - size[0] * 0.5, tc[1]]
    }
}

fn overlaps(a: [f32; 4], b: [f32; 4], margin: f32) -> bool {
    a[0] < b[2] + margin && b[0] < a[2] + margin && a[1] < b[3] + margin && b[1] < a[3] + margin
}

/// The inputs that take an image, the main one first (a Merge: B, then A); masks (and a
/// LayerBlend's cut) apart.
pub fn image_inputs(kind: &NodeKind) -> Vec<usize> {
    let names = kind.input_names();
    let main = kind.passthrough_input();
    let mut v = Vec::new();
    if main < names.len() {
        v.push(main);
    }
    v.extend((0..names.len()).filter(|&k| k != main && !matches!(names[k], "mask" | "cut")));
    v
}

/// The A input of a node (Merge, LayerBlend), if it has one.
pub fn a_input(kind: &NodeKind) -> Option<usize> {
    kind.input_names().iter().position(|n| *n == "A")
}

/// The two inputs Shift+X swaps: A and B, or the first two of a node with numbered image inputs
/// (Dissolve).
pub fn swap_pair(kind: &NodeKind) -> Option<(usize, usize)> {
    let names = kind.input_names();
    let a = names.iter().position(|n| *n == "A");
    let b = names.iter().position(|n| *n == "B");
    match (a, b) {
        (Some(a), Some(b)) => Some((a, b)),
        _ if names.len() >= 2 && names[0] == "0" && names[1] == "1" => Some((0, 1)),
        _ => None,
    }
}

/// What a connecting command did: the nodes it connected, and those it could not (no input
/// left, or the wire would make a loop).
#[derive(Debug, Default, PartialEq)]
pub struct Wiring {
    pub connected: Vec<usize>,
    pub left: Vec<usize>,
}

/// Splay: `sources`, in this order, feed the image inputs of `target`, its main input first (a
/// Merge: B, then A); what those inputs had is replaced. Sources beyond its inputs, or that would
/// make a loop, are left out.
pub fn splay(g: &mut Graph, target: usize, sources: &[usize]) -> Wiring {
    let mut slots = g.get(target).map(|n| image_inputs(&n.kind)).unwrap_or_default().into_iter();
    let mut slot = slots.next();
    let mut w = Wiring::default();
    for &s in sources.iter().filter(|&&s| s != target) {
        match slot {
            Some(k) if g.connect(s, target, k) => {
                w.connected.push(s);
                slot = slots.next();
            }
            _ => w.left.push(s),
        }
    }
    w
}

/// Every input that reads `from` reads `to` instead (the node `to` itself excepted).
fn take_over_outputs(g: &mut Graph, from: usize, to: usize) {
    for o in g.ids().collect::<Vec<_>>() {
        if o == to {
            continue;
        }
        if let Some(n) = g.get_mut(o) {
            for inp in n.inputs.iter_mut() {
                if *inp == Some(from) {
                    *inp = Some(to);
                }
            }
        }
    }
}

/// Moves the nodes `below` reaches (not those in `keep`) down so that their tops are at least
/// at `floor`, as one block: the tree under new nodes makes room for them.
fn make_room(g: &mut Graph, roots: &[usize], keep: &[usize], above: f32, floor: f32, size: &dyn Fn(&Node) -> [f32; 2]) {
    let mut moved: Vec<usize> = roots.iter().flat_map(|&r| crate::agent::downstream(g, r)).filter(|i| !keep.contains(i)).collect();
    moved.sort_unstable();
    moved.dedup();
    moved.retain(|&i| g.get(i).is_some_and(|n| rect_of(n, size(n))[1] > above));
    let top = moved.iter().filter_map(|&i| g.get(i).map(|n| rect_of(n, size(n))[1])).fold(f32::MAX, f32::min);
    if top == f32::MAX || top >= floor {
        return;
    }
    let dy = floor - top;
    for i in moved {
        if let Some(n) = g.get_mut(i) {
            n.pos[1] += dy;
        }
    }
}

/// Splay onto A: `sources` go over `target` through its A input. The first takes the A input
/// itself (a Merge's); each other one gets a new Merge inserted under the target (B: the stream
/// so far, A: the source), and so does every source of a target without A input. What the target
/// fed now comes from the last Merge. Returns the wiring and the Merges made.
pub fn splay_to_a(g: &mut Graph, target: usize, sources: &[usize], size: &dyn Fn(&Node) -> [f32; 2]) -> (Wiring, Vec<usize>) {
    let mut w = Wiring::default();
    let mut made = Vec::new();
    let Some(t) = g.get(target) else { return (w, made) };
    let mut a_slot = a_input(&t.kind);
    let mut prev = target;
    for &s in sources.iter().filter(|&&s| s != target) {
        // a source fed by the target (or by what is under it) would make a loop
        if g.depends_on(s, target) {
            w.left.push(s);
            continue;
        }
        if let Some(k) = a_slot.take() {
            if g.connect(s, target, k) {
                w.connected.push(s);
                continue;
            }
        }
        let Some(p) = g.get(prev) else { break };
        let r = rect_of(p, size(p));
        let at = [(r[0] + r[2]) * 0.5 - NODE_W * 0.5, r[3] + GAP_Y];
        let m = g.add("Merge1", NodeKind::Merge, vec![Some(s), None], at);
        take_over_outputs(g, prev, m);
        if let Some(n) = g.get_mut(m) {
            n.inputs[1] = Some(prev);
        }
        made.push(m);
        w.connected.push(s);
        prev = m;
    }
    if let Some(&last) = made.last() {
        let (top, bottom) = match (g.get(target), g.get(last)) {
            (Some(t), Some(l)) => (rect_of(t, size(t))[1], rect_of(l, size(l))[3]),
            _ => return (w, made),
        };
        make_room(g, &[last], &made, top, bottom + GAP_Y, size);
    }
    (w, made)
}

/// Connect backward onto A: `src` feeds the A input of each of `dsts` (their main input when they
/// have no A), replacing what was there.
pub fn connect_to_a(g: &mut Graph, src: usize, dsts: &[usize]) -> Wiring {
    let mut w = Wiring::default();
    for &d in dsts.iter().filter(|&&d| d != src) {
        let slot = g.get(d).and_then(|n| a_input(&n.kind).or_else(|| image_inputs(&n.kind).first().copied()));
        if slot.is_some_and(|k| g.connect(src, d, k)) {
            w.connected.push(d);
        } else {
            w.left.push(d);
        }
    }
    w
}

/// Swaps the A and B inputs of a node (`swap_pair`); false when it has no such pair.
pub fn swap_ab(g: &mut Graph, id: usize) -> bool {
    let Some(n) = g.get_mut(id) else { return false };
    let Some((a, b)) = swap_pair(&n.kind) else { return false };
    if a.max(b) >= n.inputs.len() {
        return false;
    }
    n.inputs.swap(a, b);
    true
}

/// Why a node cannot move along its branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveRefused {
    /// Nothing above it on its main input (or a node that takes no input, a Read).
    Top,
    /// The node above it also feeds other nodes: they would see the moved node too.
    Shared,
    /// Nothing below it.
    Bottom,
    /// It feeds several nodes, or another node's side input (mask, A): no single way down.
    Branches,
}

/// Every input reading `id`: (node, input).
fn consumers(g: &Graph, id: usize) -> Vec<(usize, usize)> {
    g.ids()
        .flat_map(|o| g.get(o).map(|n| n.inputs.iter().enumerate().filter(|(_, i)| **i == Some(id)).map(|(k, _)| (o, k)).collect::<Vec<_>>()).unwrap_or_default())
        .collect()
}

/// Ctrl+Up: node `id` changes places with the node above it on its main input (the branch reads
/// the two in the other order). That node must feed `id` alone. The two swap their places in the
/// graph, the gap between them kept. Returns the other node.
pub fn move_up(g: &mut Graph, id: usize, size: &dyn Fn(&Node) -> [f32; 2]) -> Result<usize, MoveRefused> {
    let n = g.get(id).ok_or(MoveRefused::Top)?;
    let main_n = n.kind.passthrough_input();
    let up = n.inputs.get(main_n).copied().flatten().ok_or(MoveRefused::Top)?;
    let u = g.get(up).ok_or(MoveRefused::Top)?;
    let main_u = u.kind.passthrough_input();
    if main_u >= u.inputs.len() {
        return Err(MoveRefused::Top);
    }
    if consumers(g, up) != [(id, main_n)] {
        return Err(MoveRefused::Shared);
    }
    let above = u.inputs[main_u];
    // places: the moved node where the upper one began, the upper one under it
    let (rn, ru) = (rect_of(n, size(n)), rect_of(u, size(u)));
    let gap = rn[1] - ru[3];
    let (sn, su) = (size(n), size(u));
    let (dn, du) = (n.kind == NodeKind::Dot, u.kind == NodeKind::Dot);
    let (cn, cu) = ((rn[0] + rn[2]) * 0.5, (ru[0] + ru[2]) * 0.5);
    take_over_outputs(g, id, up);
    if let Some(n) = g.get_mut(id) {
        n.inputs[main_n] = above;
        n.pos = pos_from_top_centre(dn, sn, [cu, ru[1]]);
    }
    if let Some(u) = g.get_mut(up) {
        u.inputs[main_u] = Some(id);
        u.pos = pos_from_top_centre(du, su, [cn, ru[1] + sn[1] + gap]);
    }
    Ok(up)
}

/// Ctrl+Down: node `id` changes places with the node below it, which must be the only node it
/// feeds, through its main input (`move_up` of that node). Returns the other node.
pub fn move_down(g: &mut Graph, id: usize, size: &dyn Fn(&Node) -> [f32; 2]) -> Result<usize, MoveRefused> {
    let below = consumers(g, id);
    let &[(d, k)] = below.as_slice() else {
        return Err(if below.is_empty() { MoveRefused::Bottom } else { MoveRefused::Branches });
    };
    if g.get(d).map(|n| n.kind.passthrough_input()) != Some(k) {
        return Err(MoveRefused::Branches);
    }
    move_up(g, d, size).map_err(|e| if e == MoveRefused::Top { MoveRefused::Bottom } else { e })?;
    Ok(d)
}

/// Alt+B: copies of `ids` as a new branch, to the right of them, clear of other nodes: their
/// wires between them copied, and their inputs from outside the copy kept (the copy reads what
/// the originals read). Returns the copies, in the order of `ids`.
pub fn branch_copy(g: &mut Graph, ids: &[usize], size: &dyn Fn(&Node) -> [f32; 2]) -> Option<Vec<usize>> {
    let rects: Vec<[f32; 4]> = ids.iter().filter_map(|&i| g.get(i).map(|n| rect_of(n, size(n)))).collect();
    if rects.is_empty() {
        return None;
    }
    let bb = rects.iter().fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |b, r| [b[0].min(r[0]), b[1].min(r[1]), b[2].max(r[2]), b[3].max(r[3])]);
    let others: Vec<[f32; 4]> = g.ids().filter(|i| !ids.contains(i)).filter_map(|i| g.get(i).map(|n| rect_of(n, size(n)))).collect();
    let step = NODE_W + GAP_X;
    let mut dx = bb[2] - bb[0] + GAP_X;
    for _ in 0..60 {
        if !rects.iter().any(|r| others.iter().any(|o| overlaps([r[0] + dx, r[1], r[2] + dx, r[3]], *o, 10.0))) {
            break;
        }
        dx += step;
    }
    let min = ids.iter().filter_map(|&i| g.get(i).map(|n| n.pos)).fold([f32::MAX, f32::MAX], |a, p| [a[0].min(p[0]), a[1].min(p[1])]);
    let text = g.copy_nodes(ids)?;
    g.paste_nodes(&text, [min[0] + dx, min[1]], None)
}

/// Node `new` takes the place of node `old`, which is deleted: `old`'s position, the sources of its
/// inputs (main to main, others by name: mask to mask, A to A…), and everything `old` fed,
/// viewer inputs included.
pub fn replace_node(g: &mut Graph, old: usize, new: usize) -> bool {
    let (Some(o), Some(n)) = (g.get(old), g.get(new)) else { return false };
    if old == new {
        return false;
    }
    let (on, nn) = (o.kind.input_names(), n.kind.input_names());
    let (om, nm) = (o.kind.passthrough_input(), n.kind.passthrough_input());
    let mut inputs = vec![None; n.inputs.len()];
    for (k, src) in o.inputs.iter().enumerate() {
        let to = if k == om { Some(nm) } else { on.get(k).filter(|s| !s.is_empty()).and_then(|s| nn.iter().position(|x| x == s)) };
        if let Some(to) = to.filter(|&t| t < inputs.len()) {
            inputs[to] = *src;
        }
    }
    let pos = match (o.kind == NodeKind::Dot, n.kind == NodeKind::Dot) {
        (true, false) => [o.pos[0] - NODE_W * 0.5, o.pos[1]],
        (false, true) => [o.pos[0] + NODE_W * 0.5, o.pos[1]],
        _ => o.pos,
    };
    take_over_outputs(g, old, new);
    for v in g.viewer.iter_mut() {
        if *v == Some(old) {
            *v = Some(new);
        }
    }
    if let Some(n) = g.get_mut(new) {
        n.inputs = inputs;
        n.pos = pos;
    }
    g.remove(old);
    true
}

/// L: places `ids` under their inputs. Upstream first, each node goes under the source of its
/// main input (else of its first connected input), centred on it, `GAP_Y` below it; a node without
/// input stays where it is. A node that would overlap another (a second branch under the same
/// source) moves right until it is clear. Returns how many nodes moved.
pub fn auto_place(g: &mut Graph, ids: &[usize], size: &dyn Fn(&Node) -> [f32; 2]) -> usize {
    let set: std::collections::BTreeSet<usize> = ids.iter().copied().filter(|&i| g.get(i).is_some()).collect();
    let mut fixed: Vec<[f32; 4]> = g.ids().filter(|i| !set.contains(i)).filter_map(|i| g.get(i).map(|n| rect_of(n, size(n)))).collect();
    // upstream first; among the nodes ready, top to bottom then left to right
    let mut left: Vec<usize> = set.iter().copied().collect();
    let key = |g: &Graph, i: usize| g.get(i).map(|n| (n.pos[1], n.pos[0])).unwrap_or_default();
    left.sort_by(|&a, &b| key(g, a).partial_cmp(&key(g, b)).unwrap_or(std::cmp::Ordering::Equal));
    let mut done: std::collections::BTreeSet<usize> = Default::default();
    let mut moved = 0;
    while !left.is_empty() {
        let k = left
            .iter()
            .position(|&i| g.get(i).is_some_and(|n| n.inputs.iter().flatten().all(|s| !set.contains(s) || done.contains(s) || *s == i)))
            .unwrap_or(0);
        let id = left.remove(k);
        done.insert(id);
        let Some(n) = g.get(id) else { continue };
        let sz = size(n);
        let dot = n.kind == NodeKind::Dot;
        let main = n.kind.passthrough_input();
        let src = n.inputs.get(main).copied().flatten().or_else(|| n.inputs.iter().flatten().next().copied()).filter(|&s| g.get(s).is_some());
        let cur = rect_of(n, sz);
        let want = match src.and_then(|s| g.get(s)) {
            Some(s) => {
                let r = rect_of(s, size(s));
                [(r[0] + r[2]) * 0.5, r[3] + if dot || s.kind == NodeKind::Dot { GAP_Y * 0.5 } else { GAP_Y }]
            }
            None => [(cur[0] + cur[2]) * 0.5, cur[1]],
        };
        let rect_at = |tc: [f32; 2]| [tc[0] - sz[0] * 0.5, tc[1], tc[0] + sz[0] * 0.5, tc[1] + sz[1]];
        let step = sz[0].max(NODE_W) + GAP_X;
        let spot = (0..80).map(|k| [want[0] + k as f32 * step, want[1]]).find(|&tc| !fixed.iter().any(|o| overlaps(rect_at(tc), *o, 10.0))).unwrap_or(want);
        fixed.push(rect_at(spot));
        let pos = pos_from_top_centre(dot, sz, spot);
        if let Some(n) = g.get_mut(id) {
            if (n.pos[0] - pos[0]).abs() > 0.01 || (n.pos[1] - pos[1]).abs() > 0.01 {
                moved += 1;
            }
            n.pos = pos;
        }
    }
    moved
}

/// A free place for a node created as a new branch of `src`: under it, to the right of the
/// nodes already there (top-left corner of a plain node).
pub fn branch_place(g: &Graph, src: usize, size: &dyn Fn(&Node) -> [f32; 2]) -> [f32; 2] {
    let Some(s) = g.get(src) else { return [0.0, 0.0] };
    let r = rect_of(s, size(s));
    let others: Vec<[f32; 4]> = g.ids().filter_map(|i| g.get(i).map(|n| rect_of(n, size(n)))).collect();
    let top = r[3] + GAP_Y;
    let x0 = (r[0] + r[2]) * 0.5 + NODE_W * 0.5 + GAP_X;
    (0..80)
        .map(|k| [x0 + k as f32 * (NODE_W + GAP_X), top])
        .find(|p| !others.iter().any(|o| overlaps([p[0], p[1], p[0] + NODE_W, p[1] + NODE_H], *o, 10.0)))
        .unwrap_or([x0, top])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(n: &Node) -> [f32; 2] {
        if n.kind == NodeKind::Dot {
            [DOT, DOT]
        } else {
            [NODE_W, NODE_H]
        }
    }

    fn grade() -> NodeKind {
        NodeKind::GradeClassic(Box::default())
    }

    #[test]
    fn splay_fills_b_then_a_in_order() {
        let mut g = Graph::default();
        let r1 = g.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
        let r2 = g.add("Read2", NodeKind::read(0, ""), vec![], [200.0, 0.0]);
        let r3 = g.add("Read3", NodeKind::read(0, ""), vec![], [400.0, 0.0]);
        let m = g.add("Merge1", NodeKind::Merge, vec![], [0.0, 200.0]);
        let w = splay(&mut g, m, &[r1, r2, r3]);
        assert_eq!(w.connected, vec![r1, r2]);
        assert_eq!(w.left, vec![r3]);
        // B (slot 1) first, then A (slot 0); the mask untouched
        assert_eq!(g.get(m).unwrap().inputs, vec![Some(r2), Some(r1), None]);
    }

    #[test]
    fn splay_never_makes_a_loop() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
        let a = g.add("Grade1", grade(), vec![Some(r)], [0.0, 100.0]);
        let b = g.add("Grade2", grade(), vec![Some(a)], [0.0, 200.0]);
        // b is fed by a: a cannot take b
        let w = splay(&mut g, a, &[b]);
        assert_eq!(w.left, vec![b]);
        assert_eq!(g.get(a).unwrap().inputs[0], Some(r));
    }

    #[test]
    fn splay_to_a_stacks_merges_under_the_target() {
        let mut g = Graph::default();
        let bg = g.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
        let m = g.add("Merge1", NodeKind::Merge, vec![None, Some(bg)], [0.0, 100.0]);
        let out = g.add("Grade1", grade(), vec![Some(m)], [0.0, 200.0]);
        let f1 = g.add("Read2", NodeKind::read(0, ""), vec![], [-300.0, 0.0]);
        let f2 = g.add("Read3", NodeKind::read(0, ""), vec![], [-500.0, 0.0]);
        let f3 = g.add("Read4", NodeKind::read(0, ""), vec![], [-700.0, 0.0]);
        let (w, made) = splay_to_a(&mut g, m, &[f1, f2, f3], &plain);
        assert_eq!(w.connected, vec![f1, f2, f3]);
        assert_eq!(made.len(), 2);
        assert_eq!(g.get(m).unwrap().inputs[0], Some(f1));
        assert_eq!(g.get(made[0]).unwrap().inputs[..2], [Some(f2), Some(m)]);
        assert_eq!(g.get(made[1]).unwrap().inputs[..2], [Some(f3), Some(made[0])]);
        // the Grade now reads the last Merge, and moved down to make room
        assert_eq!(g.get(out).unwrap().inputs[0], Some(made[1]));
        let last = g.get(made[1]).unwrap();
        assert!(g.get(out).unwrap().pos[1] >= last.pos[1] + NODE_H + GAP_Y - 0.01);
        // a target without A input: every source gets its Merge
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
        let gr = g.add("Grade1", grade(), vec![Some(r)], [0.0, 100.0]);
        let f = g.add("Read2", NodeKind::read(0, ""), vec![], [-300.0, 0.0]);
        let (w, made) = splay_to_a(&mut g, gr, &[f], &plain);
        assert_eq!((w.connected, made.len()), (vec![f], 1));
        assert_eq!(g.get(made[0]).unwrap().inputs[..2], [Some(f), Some(gr)]);
    }

    #[test]
    fn connect_backward_onto_a() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
        let m = g.add("Merge1", NodeKind::Merge, vec![], [0.0, 200.0]);
        let gr = g.add("Grade1", grade(), vec![], [200.0, 200.0]);
        let w = connect_to_a(&mut g, r, &[m, gr]);
        assert_eq!(w.connected, vec![m, gr]);
        assert_eq!(g.get(m).unwrap().inputs[0], Some(r));
        assert_eq!(g.get(gr).unwrap().inputs[0], Some(r));
    }

    #[test]
    fn swap_a_and_b() {
        let mut g = Graph::default();
        let a = g.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
        let b = g.add("Read2", NodeKind::read(0, ""), vec![], [200.0, 0.0]);
        let m = g.add("Merge1", NodeKind::Merge, vec![Some(a), Some(b), None], [0.0, 200.0]);
        let gr = g.add("Grade1", grade(), vec![Some(m)], [0.0, 300.0]);
        assert!(swap_ab(&mut g, m));
        assert_eq!(g.get(m).unwrap().inputs, vec![Some(b), Some(a), None]);
        assert!(!swap_ab(&mut g, gr), "a Grade has no A / B pair");
        assert_eq!(swap_pair(&NodeKind::Dissolve(Box::default())), Some((0, 1)));
    }

    #[test]
    fn move_up_and_down_a_branch() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
        let a = g.add("Grade1", grade(), vec![Some(r)], [0.0, 100.0]);
        let b = g.add("Blur1", NodeKind::Blur, vec![Some(a)], [0.0, 200.0]);
        let w = g.add("Grade2", grade(), vec![Some(b)], [0.0, 300.0]);
        g.viewer[0] = Some(w);
        // Blur goes above the Grade: Read → Blur → Grade1 → Grade2
        assert_eq!(move_up(&mut g, b, &plain), Ok(a));
        assert_eq!(g.get(b).unwrap().inputs[0], Some(r));
        assert_eq!(g.get(a).unwrap().inputs[0], Some(b));
        assert_eq!(g.get(w).unwrap().inputs[0], Some(a));
        assert_eq!(g.get(b).unwrap().pos, [0.0, 100.0]);
        assert_eq!(g.get(a).unwrap().pos, [0.0, 200.0]);
        // nothing above the Read
        assert_eq!(move_up(&mut g, b, &plain), Err(MoveRefused::Top));
        // and back down
        assert_eq!(move_down(&mut g, b, &plain), Ok(a));
        assert_eq!(g.get(a).unwrap().inputs[0], Some(r));
        assert_eq!(g.get(b).unwrap().inputs[0], Some(a));
        assert_eq!(g.get(w).unwrap().inputs[0], Some(b));
        assert_eq!(move_down(&mut g, w, &plain), Err(MoveRefused::Bottom));
        // a node above that feeds a second branch stays put
        let side = g.add("Grade3", grade(), vec![Some(a)], [300.0, 200.0]);
        assert_eq!(move_up(&mut g, b, &plain), Err(MoveRefused::Shared));
        assert_eq!(move_down(&mut g, a, &plain), Err(MoveRefused::Branches));
        g.remove(side);
        // a mask fed by the node: no single way down
        let m = g.add("Merge1", NodeKind::Merge, vec![None, None, Some(w)], [300.0, 400.0]);
        assert_eq!(move_down(&mut g, w, &plain), Err(MoveRefused::Branches));
        assert!(g.get(m).is_some());
    }

    #[test]
    fn branch_copy_keeps_the_inputs() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
        let a = g.add("Grade1", grade(), vec![Some(r)], [0.0, 100.0]);
        let b = g.add("Blur1", NodeKind::Blur, vec![Some(a)], [0.0, 200.0]);
        let below = g.add("Grade2", grade(), vec![Some(b)], [0.0, 300.0]);
        let copy = branch_copy(&mut g, &[a, b], &plain).unwrap();
        assert_eq!(copy.len(), 2);
        let (ca, cb) = (copy[0], copy[1]);
        assert_eq!(g.get(ca).unwrap().inputs[0], Some(r), "the copy reads the same source");
        assert_eq!(g.get(cb).unwrap().inputs[0], Some(ca));
        assert_eq!(g.get(below).unwrap().inputs[0], Some(b), "the originals' stream is untouched");
        assert!(g.get(ca).unwrap().pos[0] >= NODE_W + GAP_X - 0.01);
    }

    #[test]
    fn replace_keeps_the_wires() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
        let mask = g.add("Roto1", NodeKind::Roto { shapes: vec![], invert: false }, vec![None, None], [200.0, 100.0]);
        let old = g.add("Grade1", grade(), vec![Some(r), Some(mask)], [0.0, 100.0]);
        let out = g.add("Blur1", NodeKind::Blur, vec![Some(old)], [0.0, 200.0]);
        g.viewer[1] = Some(old);
        let new = g.add("Saturation1", NodeKind::Saturation(Box::default()), vec![], [500.0, 500.0]);
        assert!(replace_node(&mut g, old, new));
        assert!(g.get(old).is_none());
        assert_eq!(g.get(new).unwrap().inputs, vec![Some(r), Some(mask)]);
        assert_eq!(g.get(new).unwrap().pos, [0.0, 100.0]);
        assert_eq!(g.get(out).unwrap().inputs[0], Some(new));
        assert_eq!(g.viewer[1], Some(new));
        // a Merge in place of a Grade: main (B) takes the Grade's main input
        let m = g.add("Merge1", NodeKind::Merge, vec![], [0.0, 0.0]);
        assert!(replace_node(&mut g, new, m));
        assert_eq!(g.get(m).unwrap().inputs, vec![None, Some(r), Some(mask)]);
    }

    #[test]
    fn auto_place_stacks_a_branch_and_spreads_siblings() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
        let a = g.add("Grade1", grade(), vec![Some(r)], [333.0, 17.0]);
        let b = g.add("Blur1", NodeKind::Blur, vec![Some(a)], [-250.0, 900.0]);
        let c = g.add("Grade2", grade(), vec![Some(a)], [5.0, 40.0]);
        let ids = [r, a, b, c];
        let moved = auto_place(&mut g, &ids, &plain);
        assert_eq!(moved, 3, "the Read keeps its place");
        assert_eq!(g.get(r).unwrap().pos, [0.0, 0.0]);
        assert_eq!(g.get(a).unwrap().pos, [0.0, NODE_H + GAP_Y]);
        let y2 = 2.0 * (NODE_H + GAP_Y);
        // the two nodes under the Grade side by side, none overlapping
        let (pb, pc) = (g.get(b).unwrap().pos, g.get(c).unwrap().pos);
        assert_eq!((pb[1], pc[1]), (y2, y2));
        assert!((pb[0] - pc[0]).abs() >= NODE_W + GAP_X - 0.01);
        assert!(pb[0].min(pc[0]) == 0.0);
        // placed again: nothing moves
        assert_eq!(auto_place(&mut g, &ids, &plain), 0);
    }

    #[test]
    fn auto_place_avoids_nodes_left_out() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
        let a = g.add("Grade1", grade(), vec![Some(r)], [400.0, 400.0]);
        // a node not placed sits right where the Grade would go
        let other = g.add("Read2", NodeKind::read(0, ""), vec![], [0.0, NODE_H + GAP_Y]);
        auto_place(&mut g, &[a], &plain);
        assert_eq!(g.get(other).unwrap().pos, [0.0, NODE_H + GAP_Y]);
        let p = g.get(a).unwrap().pos;
        assert_eq!(p[1], NODE_H + GAP_Y);
        assert!(p[0] >= NODE_W, "moved right of the node in the way");
        // a Dot is placed by its centre
        let d = g.add("Dot1", NodeKind::Dot, vec![Some(r)], [900.0, 900.0]);
        auto_place(&mut g, &[d], &plain);
        let dp = g.get(d).unwrap().pos;
        assert_eq!(dp[1], NODE_H + GAP_Y * 0.5 + DOT * 0.5);
    }
}
