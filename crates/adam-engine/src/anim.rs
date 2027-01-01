//! Parameter animation: every numeric parameter of a node can carry a key curve
//! (one curve per parameter). A parameter is addressed by its path in the node's saved
//! data: `/kind/Chromatic/amount`, `/kind/Chromatic/center/0`, `/params/3`. On each frame,
//! the curves provide the values; the cache stays correct (different values = different
//! fingerprint). A curve can instead carry an expression that computes the value from the frame
//! and other settings (knob_expr.rs).

use crate::{Graph, Node};
use std::collections::BTreeMap;

/// Shape of the segment leaving a key (up to the next one).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Interp {
    /// Smooth curve, automatic tangents (or set by hand).
    #[default]
    Bezier,
    Linear,
    /// Value held until the next key.
    Constant,
    /// Zero slope at start and end.
    Ease,
    /// Smooth curve through the keys, its slope at each key the one from the key before to the key
    /// after (at the first and last key, towards their only neighbour): never flat on a key.
    CatmullRom,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Key {
    pub frame: f32,
    pub value: f32,
    pub interp: Interp,
    /// Left and right slopes (units per frame); used when `auto` is false.
    pub slope_in: f32,
    pub slope_out: f32,
    /// Automatic tangents (smoothed from neighbouring keys).
    pub auto: bool,
}

impl Default for Key {
    fn default() -> Self {
        Key { frame: 0.0, value: 0.0, interp: Interp::Bezier, slope_in: 0.0, slope_out: 0.0, auto: true }
    }
}

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Curve {
    /// Keys sorted by frame.
    pub keys: Vec<Key>,
    /// Expression (knob_expr.rs): when not empty, it gives the value on every frame and the
    /// keys are what it reads as `curve`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub expr: String,
    /// Value of the setting when the expression was set: its `curve` without keys, the value it
    /// keeps while the expression fails, and its value at rest (history).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base: Option<f32>,
}

impl Curve {
    /// The value comes from an expression.
    pub fn has_expr(&self) -> bool {
        !self.expr.trim().is_empty()
    }

    /// Automatic slope at key `i`: average of the neighbouring slopes (flat at the ends and
    /// on extrema, to avoid overshoot).
    fn auto_slope(&self, i: usize) -> f32 {
        let k = &self.keys;
        if i == 0 || i + 1 >= k.len() {
            return 0.0;
        }
        let a = (k[i].value - k[i - 1].value) / (k[i].frame - k[i - 1].frame).max(1e-6);
        let b = (k[i + 1].value - k[i].value) / (k[i + 1].frame - k[i].frame).max(1e-6);
        if a * b <= 0.0 {
            return 0.0;
        }
        (a + b) * 0.5
    }

    /// Catmull-Rom slope at key `i`: from the key before to the key after; at the first and the
    /// last key, towards their only neighbour.
    pub fn catmull_slope(&self, i: usize) -> f32 {
        let k = &self.keys;
        if k.len() < 2 {
            return 0.0;
        }
        let (a, b) = (i.saturating_sub(1), (i + 1).min(k.len() - 1));
        (k[b].value - k[a].value) / (k[b].frame - k[a].frame).max(1e-6)
    }

    pub fn slopes(&self, i: usize) -> (f32, f32) {
        let key = &self.keys[i];
        if key.auto {
            let s = self.auto_slope(i);
            (s, s)
        } else {
            (key.slope_in, key.slope_out)
        }
    }

    /// Value at frame `f` (before the first key / after the last: held).
    pub fn eval(&self, f: f32) -> f32 {
        let k = &self.keys;
        match k.len() {
            0 => return 0.0,
            1 => return k[0].value,
            _ => {}
        }
        if f <= k[0].frame {
            return k[0].value;
        }
        let last = k.len() - 1;
        if f >= k[last].frame {
            return k[last].value;
        }
        let i = k.partition_point(|x| x.frame <= f) - 1;
        let (a, b) = (&k[i], &k[i + 1]);
        let dt = (b.frame - a.frame).max(1e-6);
        let t = (f - a.frame) / dt;
        match a.interp {
            Interp::Constant => a.value,
            Interp::Linear => a.value + (b.value - a.value) * t,
            Interp::Ease => {
                let s = t * t * (3.0 - 2.0 * t);
                a.value + (b.value - a.value) * s
            }
            Interp::Bezier | Interp::CatmullRom => {
                // Cubic Hermite: slopes in units per frame
                let (m0, m1) = if a.interp == Interp::CatmullRom { (self.catmull_slope(i), self.catmull_slope(i + 1)) } else { (self.slopes(i).1, self.slopes(i + 1).0) };
                let (t2, t3) = (t * t, t * t * t);
                let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                let h10 = t3 - 2.0 * t2 + t;
                let h01 = -2.0 * t3 + 3.0 * t2;
                let h11 = t3 - t2;
                h00 * a.value + h10 * dt * m0 + h01 * b.value + h11 * dt * m1
            }
        }
    }

    /// Key at frame `f` (within half a frame).
    pub fn key_at(&self, f: f32) -> Option<usize> {
        self.keys.iter().position(|k| (k.frame - f).abs() < 0.5)
    }

    /// Sets (or replaces) a key.
    pub fn set_key(&mut self, f: f32, v: f32) {
        match self.key_at(f) {
            Some(i) => self.keys[i].value = v,
            None => {
                let i = self.keys.partition_point(|k| k.frame < f);
                self.keys.insert(i, Key { frame: f, value: v, ..Default::default() });
            }
        }
    }

    pub fn remove_key(&mut self, f: f32) {
        if let Some(i) = self.key_at(f) {
            self.keys.remove(i);
        }
    }

    pub fn sort(&mut self) {
        self.keys.sort_by(|a, b| a.frame.total_cmp(&b.frame));
    }

    /// This curve with keys `sel` moved in time, each to `to(its frame)` (the Dope Sheet's move and
    /// scale, the agents' `move_keys`). A key left in place on a frame where a moved key lands
    /// (within half a frame) gives way to it, and of two moved keys landing together the one
    /// listed last stays. Returns the curve, keys in order, and where the moved keys are now.
    pub fn retimed(&self, sel: &[usize], to: impl Fn(f32) -> f32) -> (Curve, Vec<usize>) {
        let mut moved: Vec<(Key, bool)> = Vec::new();
        for &i in sel {
            if let Some(k) = self.keys.get(i) {
                let frame = to(k.frame);
                if frame.is_finite() {
                    // a later one on the same frame replaces it
                    moved.retain(|(m, _)| (m.frame - frame).abs() >= 0.5);
                    moved.push((Key { frame, ..k.clone() }, true));
                }
            }
        }
        let mut all: Vec<(Key, bool)> =
            self.keys.iter().enumerate().filter(|(i, k)| !sel.contains(i) && moved.iter().all(|(m, _)| (m.frame - k.frame).abs() >= 0.5)).map(|(_, k)| (k.clone(), false)).collect();
        all.extend(moved);
        all.sort_by(|a, b| a.0.frame.total_cmp(&b.0.frame));
        let now = all.iter().enumerate().filter(|(_, (_, m))| *m).map(|(i, _)| i).collect();
        (Curve { keys: all.into_iter().map(|(k, _)| k).collect(), expr: self.expr.clone(), base: self.base }, now)
    }
}

/// Animated parameters of a node: path → curve.
pub type Anim = BTreeMap<String, Curve>;

/// Item `k` of the list at `list` (a setting's path: "/kind/Roto/shapes", ".../shapes/2/points")
/// removed from it: its own curves go with it and those of the items after it move down one, as
/// the items do. Curves are kept by number: the next item took the removed one's keys and lost
/// its own, saved so in the scene.
pub fn list_item_removed(anim: &mut Anim, list: &str, k: usize) {
    let head = format!("{}/", list.trim_end_matches('/'));
    for (path, c) in std::mem::take(anim) {
        let Some(rest) = path.strip_prefix(&head) else {
            anim.insert(path, c);
            continue;
        };
        let (num, tail) = rest.split_once('/').map_or((rest, None), |(a, b)| (a, Some(b)));
        match num.parse::<usize>() {
            Ok(i) if i == k => {}
            Ok(i) if i > k => {
                let p = match tail {
                    Some(t) => format!("{head}{}/{t}", i - 1),
                    None => format!("{head}{}", i - 1),
                };
                anim.insert(p, c);
            }
            _ => {
                anim.insert(path, c);
            }
        }
    }
}

/// The node seen as a JSON value `{ "kind": …, "params": […] }` (parameter paths).
pub fn node_value(n: &Node) -> serde_json::Value {
    serde_json::json!({ "kind": n.kind, "params": n.params })
}

/// Rewrites a node's `kind` and `params` from its JSON value (after modification).
pub fn set_node_value(n: &mut Node, v: &serde_json::Value) -> bool {
    let (Some(k), Some(p)) = (v.get("kind"), v.get("params")) else { return false };
    match (serde_json::from_value(k.clone()), serde_json::from_value(p.clone())) {
        (Ok(k), Ok(p)) => {
            n.kind = k;
            n.params = p;
            // a Kernel's code declares its inputs and settings
            crate::kernel::sync_node(n);
            crate::workflow::sync_node(n);
            // a Write's "keep source" gives it its source and mask inputs
            crate::sync_write_inputs(n);
            true
        }
        _ => false,
    }
}

/// `set_node_value`, for a value in which the whole-number settings `below` were written below
/// zero. A count cannot go below zero, and the value does not say which whole numbers can: when
/// the node's type refuses `v`, each path of `below` is tried alone on the node as it is, the
/// refused ones rest at 0 in `v`, and `v` is set again, so that the node's other settings are
/// written. Returns the paths put at 0 (keys and expressions share this rule).
pub fn set_node_value_or_rest(n: &mut Node, v: &mut serde_json::Value, below: &[String]) -> Vec<String> {
    if set_node_value(n, v) || below.is_empty() {
        return Vec::new();
    }
    let base = node_value(n);
    let mut rested = Vec::new();
    for path in below {
        let mut probe = base.clone();
        if let (Some(slot), Some(x)) = (probe.pointer_mut(path), v.pointer(path).cloned()) {
            *slot = x;
        }
        if !probe.get("kind").is_some_and(|k| serde_json::from_value::<crate::NodeKind>(k.clone()).is_ok()) {
            if let Some(slot) = v.pointer_mut(path) {
                *slot = serde_json::json!(0);
                rested.push(path.clone());
            }
        }
    }
    set_node_value(n, v);
    rested
}

/// Numeric value at path `path` (JSON pointer).
pub fn get_path(v: &serde_json::Value, path: &str) -> Option<f32> {
    v.pointer(path).and_then(|x| x.as_f64()).map(|x| x as f32)
}

/// Is the setting at `path` a whole number (a frame offset, a seed, a count)?
pub fn is_whole(v: &serde_json::Value, path: &str) -> bool {
    v.pointer(path).is_some_and(|s| s.is_i64() || s.is_u64())
}

/// Writes `x` at `path`; a whole-number setting gets the rounded value (written with a fraction,
/// or as `3.0`, the node's type refused it and the whole node kept its values: none of its curves
/// was applied).
pub fn set_path(v: &mut serde_json::Value, path: &str, x: f32) -> bool {
    match v.pointer_mut(path) {
        Some(slot) if slot.is_i64() || slot.is_u64() => {
            *slot = serde_json::json!(x.round() as i64);
            true
        }
        Some(slot) if slot.is_number() => {
            *slot = serde_json::json!(x);
            true
        }
        _ => false,
    }
}

impl Graph {
    /// Animated parameters set to their first key: the curves rewrite them on every frame, so
    /// their value only says which frame is shown (not a change of the scene).
    pub fn settle_anim(&mut self) {
        for n in self.nodes.iter_mut().flatten() {
            if n.anim.is_empty() {
                continue;
            }
            let mut v = node_value(n);
            let mut changed = false;
            for (path, c) in &n.anim {
                // an expression without keys rests at its base value
                if let Some(x) = c.keys.first().map(|k| k.value).or(c.base.filter(|_| c.has_expr())) {
                    changed |= get_path(&v, path) != Some(x) && set_path(&mut v, path, x);
                }
            }
            if changed {
                set_node_value(n, &v);
            }
        }
    }

    /// Animated parameters take their value at frame `f`: key curves, then expressions.
    pub fn apply_anim(&mut self, f: f32) {
        let applied = &mut self.anim_applied;
        for n in self.nodes.iter_mut().flatten() {
            if n.anim.is_empty() {
                continue;
            }
            let mut v = node_value(n);
            let mut changed = false;
            let uid = n.uid;
            // whole-number settings given a value below zero (see below)
            let mut below: Vec<String> = Vec::new();
            for (path, c) in n.anim.iter_mut() {
                // an expression gives the value (below), never keyed by hand; a setting split per
                // view takes its view's value (views.rs), not the curve's
                if c.keys.is_empty() || c.has_expr() || n.split_views.contains_key(path) {
                    continue;
                }
                let cur = get_path(&v, path);
                let key = (uid, path.clone());
                // changed by hand since the last application, on the same frame: key
                // (auto-key), whatever the means (knob, viewer handle…)
                if let (Some(cur), Some(&(lf, lv))) = (cur, applied.get(&key)) {
                    if lf == f && cur != lv {
                        c.set_key(f, cur);
                        applied.insert(key, (f, cur));
                        continue;
                    }
                }
                let mut x = c.eval(f);
                // a whole-number setting holds the rounded value: it is the one compared next time
                // (the curve's own value would pass for a change by hand, and add a key)
                if is_whole(&v, path) {
                    x = x.round();
                    if x < 0.0 {
                        below.push(path.clone());
                    }
                }
                if cur != Some(x) {
                    changed |= set_path(&mut v, path, x);
                }
                applied.insert(key, (f, x));
            }
            if changed {
                // (a count a curve takes below zero rests at 0: it is the value compared next time)
                for path in set_node_value_or_rest(n, &mut v, &below) {
                    applied.insert((uid, path), (f, 0.0));
                }
            }
        }
        self.apply_expressions(f);
    }

    /// Does the graph have any animation (keys or expressions)?
    pub fn has_anim(&self) -> bool {
        self.nodes.iter().flatten().any(|n| n.anim.values().any(|c| !c.keys.is_empty() || c.has_expr()))
    }

    /// The keys of node `id` (only of setting `path` when given) between frames `range` (both
    /// included, within half a frame) moved in time, each to `to(its frame)` (`Curve::retimed`).
    /// Returns how many keys moved.
    pub fn move_keys(&mut self, id: usize, path: Option<&str>, range: (f32, f32), to: impl Fn(f32) -> f32) -> usize {
        let Some(n) = self.get_mut(id) else { return 0 };
        let mut count = 0;
        for (_, c) in n.anim.iter_mut().filter(|(p, _)| path.is_none_or(|q| q == p.as_str())) {
            let sel: Vec<usize> = c.keys.iter().enumerate().filter(|(_, k)| k.frame >= range.0 - 0.5 && k.frame <= range.1 + 0.5).map(|(i, _)| i).collect();
            count += sel.len();
            *c = c.retimed(&sel, &to).0;
        }
        count
    }

    /// Key frames of all of a node's parameters (sorted, deduplicated).
    pub fn key_frames(&self, id: usize) -> Vec<f32> {
        let mut v: Vec<f32> = self.get(id).map(|n| n.anim.values().flat_map(|c| c.keys.iter().map(|k| k.frame)).collect()).unwrap_or_default();
        v.sort_by(|a, b| a.total_cmp(b));
        v.dedup_by(|a, b| (*a - *b).abs() < 0.5);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Roto's first shape deleted (the window takes it out of the list, then this): the second
    /// keeps its own keys, the first's go. Before, the second took the first's feather keys and
    /// lost its opacity keys to the third, in the scene saved too.
    #[test]
    fn a_deleted_shape_takes_its_keys() {
        use crate::{NodeKind, RotoShape};
        let mut g = Graph::default();
        let shapes = ["a", "b", "c"].iter().map(|n| RotoShape { name: n.to_string(), ..Default::default() }).collect();
        let id = g.add("Roto1", NodeKind::Roto { shapes, invert: false }, vec![None], [0.0, 0.0]);
        let lin = |a: f32, b: f32| {
            let mut c = Curve::default();
            c.set_key(1.0, a);
            c.set_key(10.0, b);
            c
        };
        let anim = &mut g.get_mut(id).unwrap().anim;
        anim.insert("/kind/Roto/shapes/0/feather".into(), lin(5.0, 50.0));
        anim.insert("/kind/Roto/shapes/1/opacity".into(), lin(0.2, 0.8));
        anim.insert("/kind/Roto/shapes/2/points/3/p/0".into(), lin(1.0, 2.0));
        anim.insert("/kind/Roto/invert".into(), lin(0.0, 1.0));
        anim.insert("/params/2".into(), lin(0.0, 1.0));
        let n = g.get_mut(id).unwrap();
        if let NodeKind::Roto { shapes, .. } = &mut n.kind {
            shapes.remove(0);
        }
        list_item_removed(&mut n.anim, "/kind/Roto/shapes", 0);
        let keys: Vec<&str> = n.anim.keys().map(|k| k.as_str()).collect();
        assert_eq!(keys, ["/kind/Roto/invert", "/kind/Roto/shapes/0/opacity", "/kind/Roto/shapes/1/points/3/p/0", "/params/2"]);
        let shown = |g: &Graph| match &g.get(id).unwrap().kind {
            NodeKind::Roto { shapes, .. } => shapes.iter().map(|s| (s.name.clone(), s.feather, s.opacity)).collect::<Vec<_>>(),
            _ => vec![],
        };
        g.apply_anim(10.0);
        assert_eq!(shown(&g), [("b".to_string(), 0.0, 0.8), ("c".to_string(), 0.0, 1.0)]);
        // saved and opened again: the same
        let mut g2 = Graph::from_ron_str(&g.file_text().unwrap()).unwrap();
        g2.apply_anim(10.0);
        assert_eq!(shown(&g2), shown(&g));
        // a point of a shape: the points after it move down, the other shapes' stay
        let anim = &mut g.get_mut(id).unwrap().anim;
        anim.insert("/kind/Roto/shapes/0/points/1/p/0".into(), lin(0.0, 1.0));
        list_item_removed(anim, "/kind/Roto/shapes/1/points", 0);
        assert!(anim.contains_key("/kind/Roto/shapes/1/points/2/p/0") && anim.contains_key("/kind/Roto/shapes/0/points/1/p/0"));
        // a shape 10 deleted: 11 becomes 10, 1 and 2 stay (not taken for 10 and 20 by their text)
        let mut a = Anim::new();
        for i in [1, 2, 10, 11, 12] {
            a.insert(format!("/kind/Mask/shapes/{i}/opacity"), lin(0.0, 1.0));
        }
        list_item_removed(&mut a, "/kind/Mask/shapes", 10);
        let keys: Vec<&str> = a.keys().map(|k| k.as_str()).collect();
        assert_eq!(keys, ["/kind/Mask/shapes/1/opacity", "/kind/Mask/shapes/10/opacity", "/kind/Mask/shapes/11/opacity", "/kind/Mask/shapes/2/opacity"]);
    }

    #[test]
    fn a_count_below_zero_rests_at_zero_and_the_rest_is_written() {
        use crate::NodeKind;
        let mut g = Graph::default();
        // a Constant's width is a count; a frame offset is a whole number that goes below zero
        let c = g.add("C", NodeKind::Constant(Box::default()), vec![], [0.0, 0.0]);
        let n = g.get_mut(c).unwrap();
        let mut v = node_value(n);
        *v.pointer_mut("/kind/Constant/width").unwrap() = serde_json::json!(-3);
        *v.pointer_mut("/kind/Constant/height").unwrap() = serde_json::json!(48);
        let below = vec!["/kind/Constant/width".to_string()];
        assert_eq!(set_node_value_or_rest(n, &mut v, &below), below);
        assert!(matches!(&n.kind, NodeKind::Constant(p) if p.width == 0 && p.height == 48));
        let t = g.add("T", NodeKind::TimeOffset { offset: 0 }, vec![None], [0.0, 0.0]);
        let n = g.get_mut(t).unwrap();
        let mut v = node_value(n);
        *v.pointer_mut("/kind/TimeOffset/offset").unwrap() = serde_json::json!(-5);
        assert!(set_node_value_or_rest(n, &mut v, &["/kind/TimeOffset/offset".to_string()]).is_empty());
        assert_eq!(n.kind, NodeKind::TimeOffset { offset: -5 });
        // a value refused for another reason: nothing put at 0, the node kept as it was
        let mut v = node_value(n);
        *v.pointer_mut("/kind/TimeOffset/offset").unwrap() = serde_json::json!("ten");
        assert!(set_node_value_or_rest(n, &mut v, &[]).is_empty());
        assert_eq!(n.kind, NodeKind::TimeOffset { offset: -5 });
    }

    #[test]
    fn courbe() {
        let mut c = Curve::default();
        c.set_key(1.0, 0.0);
        c.set_key(11.0, 10.0);
        assert_eq!(c.eval(0.0), 0.0);
        assert_eq!(c.eval(20.0), 10.0);
        assert!((c.eval(6.0) - 5.0).abs() < 1e-4);
        c.keys[0].interp = Interp::Linear;
        assert!((c.eval(3.0) - 2.0).abs() < 1e-5);
        c.keys[0].interp = Interp::Constant;
        assert_eq!(c.eval(10.9), 0.0);
        c.set_key(11.0, 4.0);
        assert_eq!(c.keys.len(), 2);
        c.remove_key(1.0);
        assert_eq!(c.keys.len(), 1);
    }

    /// Catmull-Rom: through every key, its slope on a key from the key before to the key after.
    #[test]
    fn catmull_rom_goes_through_the_keys_with_the_neighbours_slope() {
        let mut c = Curve::default();
        for (f, v) in [(0.0, 0.0), (10.0, 10.0), (20.0, 0.0), (30.0, 10.0)] {
            c.set_key(f, v);
        }
        for k in c.keys.iter_mut() {
            k.interp = Interp::CatmullRom;
        }
        for (f, v) in [(0.0, 0.0), (10.0, 10.0), (20.0, 0.0), (30.0, 10.0)] {
            assert!((c.eval(f) - v).abs() < 1e-4);
        }
        // key 1: from (0, 0) to (20, 0): flat there; key 2: from (10, 10) to (30, 10): flat too
        assert_eq!(c.catmull_slope(1), 0.0);
        // first key: towards its neighbour, so the curve leaves it rising (a Bézier key leaves flat)
        assert_eq!(c.catmull_slope(0), 1.0);
        assert!(c.eval(1.0) > 1.0 * 0.9);
        let mut b = c.clone();
        b.keys[0].interp = Interp::Bezier;
        assert!(b.eval(1.0) < c.eval(1.0));
        // saved and read back under its own name
        let text = ron::to_string(&c).unwrap();
        assert!(text.contains("CatmullRom"));
        assert_eq!(ron::from_str::<Curve>(&text).unwrap(), c);
    }

    /// Keys moved in time: a key left in place where a moved one lands gives way, the moved keys
    /// are found again in the new order.
    #[test]
    fn keys_moved_in_time() {
        let mut c = Curve::default();
        for (f, v) in [(1.0, 1.0), (5.0, 5.0), (9.0, 9.0)] {
            c.set_key(f, v);
        }
        // the first key moved onto the second: the second goes, the moved one is first
        let (m, at) = c.retimed(&[0], |f| f + 4.0);
        assert_eq!(m.keys.iter().map(|k| (k.frame, k.value)).collect::<Vec<_>>(), [(5.0, 1.0), (9.0, 9.0)]);
        assert_eq!(at, [0]);
        // the first moved past the others: last
        let (m, at) = c.retimed(&[0], |f| f + 10.0);
        assert_eq!(m.keys.iter().map(|k| k.frame).collect::<Vec<_>>(), [5.0, 9.0, 11.0]);
        assert_eq!(at, [2]);
        // scaled by 0 around frame 1: all three on frame 1, the last listed stays
        let (m, at) = c.retimed(&[0, 1, 2], |_| 1.0);
        assert_eq!(m.keys.len(), 1);
        assert_eq!((m.keys[0].frame, m.keys[0].value), (1.0, 9.0));
        assert_eq!(at, [0]);
        // scaled by 2 around frame 1
        let (m, at) = c.retimed(&[1, 2], |f| 1.0 + (f - 1.0) * 2.0);
        assert_eq!(m.keys.iter().map(|k| k.frame).collect::<Vec<_>>(), [1.0, 9.0, 17.0]);
        assert_eq!(at, [1, 2]);
        // a node's keys from frame 5 on, every setting: 10 frames later
        let mut g = Graph::default();
        let id = g.add("C", crate::NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        g.get_mut(id).unwrap().anim.insert("/params/2".into(), c.clone());
        g.get_mut(id).unwrap().anim.insert("/kind/Chromatic/amount".into(), c);
        assert_eq!(g.move_keys(id, None, (5.0, f32::MAX), |f| f + 10.0), 4);
        assert_eq!(g.get(id).unwrap().anim["/params/2"].keys.iter().map(|k| k.frame).collect::<Vec<_>>(), [1.0, 15.0, 19.0]);
        // one setting only
        assert_eq!(g.move_keys(id, Some("/params/2"), (f32::MIN, f32::MAX), |f| f - 1.0), 3);
        assert_eq!(g.get(id).unwrap().anim["/params/2"].keys[0].frame, 0.0);
        assert_eq!(g.get(id).unwrap().anim["/kind/Chromatic/amount"].keys[0].frame, 1.0);
    }

    #[test]
    fn keys_on_a_whole_number_setting() {
        // a frame offset keyed 0 at frame 1, 10 at frame 5, and a decimal setting of the same node keyed too
        let mut g = Graph::default();
        let id = g.add("T", crate::NodeKind::TimeOffset { offset: 0 }, vec![None], [0.0, 0.0]);
        let mut c = Curve::default();
        c.set_key(1.0, 0.0);
        c.set_key(5.0, 10.0);
        c.keys[0].interp = Interp::Linear;
        let mut d = Curve::default();
        d.set_key(1.0, 0.0);
        d.set_key(5.0, 2.0);
        g.get_mut(id).unwrap().anim.insert("/kind/TimeOffset/offset".into(), c);
        g.get_mut(id).unwrap().anim.insert("/params/2".into(), d);
        let offset = |g: &Graph| match g.get(id).unwrap().kind {
            crate::NodeKind::TimeOffset { offset } => offset,
            _ => panic!(),
        };
        g.apply_anim(5.0);
        assert_eq!(offset(&g), 10);
        // (the node's other curve was dropped with it)
        assert!((g.get(id).unwrap().params[2] - 2.0).abs() < 1e-5);
        // between two keys: the nearest whole number, and showing the frame again adds no key
        g.apply_anim(2.0);
        assert_eq!(offset(&g), 3);
        g.apply_anim(2.0);
        assert_eq!(g.get(id).unwrap().anim["/kind/TimeOffset/offset"].keys.len(), 2);
        // below zero where the setting allows it
        g.get_mut(id).unwrap().anim.get_mut("/kind/TimeOffset/offset").unwrap().keys[1].value = -4.0;
        g.apply_anim(5.0);
        assert_eq!(offset(&g), -4);
    }

    #[test]
    fn a_count_keyed_below_zero_rests_at_zero() {
        // a Noise's type (an index) cannot be negative: it rests at 0 and the node's other curve is applied
        let mut g = Graph::default();
        let id = g.add("N", crate::NodeKind::Noise(Box::default()), vec![None], [0.0, 0.0]);
        let path = "/kind/Noise/kind".to_string();
        let mut c = Curve::default();
        c.set_key(1.0, -3.0);
        let mut d = Curve::default();
        d.set_key(1.0, 0.5);
        g.get_mut(id).unwrap().anim.insert(path.clone(), c.clone());
        // (its seed can: it is not held back with the type)
        g.get_mut(id).unwrap().anim.insert("/kind/Noise/seed".into(), c);
        g.get_mut(id).unwrap().anim.insert("/params/2".into(), d);
        g.apply_anim(1.0);
        assert_eq!(get_path(&node_value(g.get(id).unwrap()), &path), Some(0.0));
        assert_eq!(get_path(&node_value(g.get(id).unwrap()), "/kind/Noise/seed"), Some(-3.0));
        assert_eq!(g.get(id).unwrap().params[2], 0.5);
        g.apply_anim(1.0);
        assert_eq!(g.get(id).unwrap().anim[&path].keys.len(), 1);
    }

    #[test]
    fn chemins() {
        let mut g = Graph::default();
        let id = g.add("C", crate::NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        let mut c = Curve::default();
        c.set_key(1.0, 0.0);
        c.set_key(3.0, 2.0);
        g.get_mut(id).unwrap().anim.insert("/kind/Chromatic/amount".into(), c.clone());
        g.get_mut(id).unwrap().anim.insert("/params/2".into(), c);
        g.apply_anim(2.0);
        let n = g.get(id).unwrap();
        let crate::NodeKind::Chromatic(cp) = &n.kind else { panic!() };
        assert!((cp.amount - 1.0).abs() < 1e-5);
        assert!((n.params[2] - 1.0).abs() < 1e-5);
        // changed by hand on the same frame (handle, knob…): the curve gets a key
        g.get_mut(id).unwrap().params[2] = 7.0;
        g.apply_anim(2.0);
        let n = g.get(id).unwrap();
        assert_eq!(n.params[2], 7.0);
        assert_eq!(n.anim["/params/2"].keys.len(), 3);
        // other frame: the curve takes over again
        g.apply_anim(3.0);
        assert!((g.get(id).unwrap().params[2] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn historique_sans_image_courante() {
        let mut g = Graph::default();
        let id = g.add("C", crate::NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        let mut c = Curve::default();
        c.set_key(1.0, 0.0);
        c.set_key(3.0, 2.0);
        g.get_mut(id).unwrap().anim.insert("/params/2".into(), c);
        g.apply_anim(2.0);
        let at2 = g.to_ron_string();
        // another frame shown: same scene for the history (otherwise Ctrl+Z gets stuck)
        g.apply_anim(3.0);
        assert_eq!(g.to_ron_string(), at2);
        // restored from that string, the curve gives the value of the frame again
        let mut back = Graph::from_ron_str(&at2).unwrap();
        back.apply_anim(3.0);
        assert!((back.get(id).unwrap().params[2] - 2.0).abs() < 1e-5);
        // a key moved: a real change
        g.get_mut(id).unwrap().anim.get_mut("/params/2").unwrap().keys[1].value = 5.0;
        assert_ne!(g.to_ron_string(), at2);
    }
}
