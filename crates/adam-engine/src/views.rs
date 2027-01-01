//! Multi-view scenes (stereo and beyond): the views a scene declares, the view tokens of file
//! paths (`%V` the view's name, `%v` its first letter), the views of a multi-view EXR, settings
//! split per view, and the nodes that route views (JoinViews, OneView, ShuffleViews).
//!
//! A scene without views (every scene of older builds) behaves exactly as before: no token is
//! replaced, no setting is split, the view nodes pass their first input through.
//!
//! The current view lives in the graph like the current frame (`Graph::view`, never saved): the
//! engine resolves the Reads for it (`Engine::set_view`), and a node evaluates its input in
//! another view the way a TimeOffset evaluates it at another frame (`Engine::eval_in_view`).

use crate::anim::{get_path, node_value, set_node_value, set_path};
use crate::{Graph, NodeKind};
use std::collections::BTreeMap;
use std::sync::Mutex;

/// The views of a stereo scene, as "Set up for stereo" makes them.
pub const STEREO: [&str; 2] = ["left", "right"];

/// Does this path name a file per view (`%V` or `%v`)?
pub fn has_view_token(path: &str) -> bool {
    path.contains("%V") || path.contains("%v")
}

/// The path for view `view`: `%V` becomes the view's name, `%v` its first letter. A path without
/// a token, or no view (a scene without views), is left as it is.
pub fn substitute(path: &str, view: &str) -> String {
    if view.is_empty() || !has_view_token(path) {
        return path.to_string();
    }
    let initial: String = view.chars().next().map(String::from).unwrap_or_default();
    path.replace("%V", view).replace("%v", &initial)
}

/// The view of `file_views` (a multi-view file's) that shows for view `want`: the same name (any
/// case), else the file's first view (its default one). None for a file without views.
pub fn pick_view<'a>(file_views: &'a [String], want: &str) -> Option<&'a str> {
    file_views.iter().find(|v| v.eq_ignore_ascii_case(want)).or(file_views.first()).map(String::as_str)
}

/// Index of `view` in `views` (any case).
pub fn view_index(views: &[String], view: &str) -> Option<usize> {
    views.iter().position(|v| v.eq_ignore_ascii_case(view))
}

/// The colour a view is drawn with (its menu entry, a split setting's mark): left red, right
/// green, as stereo tools show them, other views from a small palette.
pub fn view_colour(views: &[String], view: &str) -> [u8; 3] {
    const OTHERS: [[u8; 3]; 6] = [[90, 150, 230], [220, 180, 60], [180, 110, 220], [80, 200, 200], [230, 130, 70], [160, 160, 160]];
    match view.to_ascii_lowercase().as_str() {
        "left" | "l" => [220, 70, 70],
        "right" | "r" => [70, 190, 90],
        _ => OTHERS[view_index(views, view).unwrap_or(0) % OTHERS.len()],
    }
}

/// A list of view names cleaned for a scene: names trimmed, empty ones and repeats (any case)
/// left out, `%` and `/` removed (they would make the tokens and the paths ambiguous).
pub fn clean_views(views: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for v in views {
        let v: String = v.trim().chars().filter(|c| !matches!(c, '%' | '/' | '\\')).collect();
        if !v.is_empty() && view_index(&out, &v).is_none() {
            out.push(v);
        }
    }
    out
}

/// Input names that live as long as the program: a JoinViews node names its inputs after the
/// scene's views, and node input names are `&'static`. One copy per distinct list.
fn intern(names: &[String]) -> &'static [&'static str] {
    static TABLE: Mutex<Vec<&'static [&'static str]>> = Mutex::new(Vec::new());
    let mut t = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(found) = t.iter().find(|x| x.len() == names.len() && x.iter().zip(names).all(|(a, b)| *a == b)) {
        return found;
    }
    let leaked: Vec<&'static str> = names.iter().map(|n| &*Box::leak(n.clone().into_boxed_str())).collect();
    let s: &'static [&'static str] = Box::leak(leaked.into_boxed_slice());
    t.push(s);
    s
}

/// JoinViews: one input per view; each view of the output is the input of that view.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct JoinViewsParams {
    /// The views, one input each in this order (the scene's views, kept in step with them).
    pub views: Vec<String>,
    /// The input the current view takes (set with the view by `Graph::apply_views`; never saved).
    #[serde(skip)]
    pub current: usize,
}

impl JoinViewsParams {
    pub fn new(views: &[String]) -> JoinViewsParams {
        let views = if views.is_empty() { STEREO.iter().map(|s| s.to_string()).collect() } else { views.to_vec() };
        JoinViewsParams { views, current: 0 }
    }

    pub fn input_names(&self) -> &'static [&'static str] {
        if self.views.is_empty() {
            return &[""];
        }
        intern(&self.views)
    }

    /// The input view `view` takes: its own, else the first.
    pub fn input_for(&self, view: &str) -> usize {
        view_index(&self.views, view).unwrap_or(0)
    }
}

/// OneView: the chosen view of the input, on every view.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct OneViewParams {
    pub view: String,
}

/// One route of a ShuffleViews: output view `out` shows the input's view `from`.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ViewRoute {
    pub out: String,
    pub from: String,
}

/// ShuffleViews: each output view shows the input view its route names (swap left and right,
/// put one eye on both…); a view without a route shows itself.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ShuffleViewsParams {
    pub routes: Vec<ViewRoute>,
}

impl ShuffleViewsParams {
    /// Left shows right and right shows left (the default of a new node in a stereo scene).
    pub fn swap(views: &[String]) -> ShuffleViewsParams {
        let (a, b) = match views {
            [a, b, ..] => (a.clone(), b.clone()),
            _ => (STEREO[0].to_string(), STEREO[1].to_string()),
        };
        ShuffleViewsParams { routes: vec![ViewRoute { out: a.clone(), from: b.clone() }, ViewRoute { out: b, from: a }] }
    }
}

/// The view of its input a view node shows in view `current`: OneView its chosen view,
/// ShuffleViews the route's; None for any other node. An empty choice is the current view.
pub fn source_view(kind: &NodeKind, current: &str) -> Option<String> {
    let v = match kind {
        NodeKind::OneView(op) => op.view.clone(),
        NodeKind::ShuffleViews(sp) => sp.routes.iter().find(|r| r.out.eq_ignore_ascii_case(current)).map(|r| r.from.clone()).unwrap_or_default(),
        _ => return None,
    };
    Some(if v.trim().is_empty() { current.to_string() } else { v })
}

/// A setting split per view: the views with a value of their own, and the value of the others.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct SplitValue {
    /// The value of the views that are not split off.
    pub shared: f32,
    /// The views split off, with their value.
    pub views: BTreeMap<String, f32>,
}

impl SplitValue {
    /// The value view `view` takes.
    pub fn value_for(&self, view: &str) -> f32 {
        self.views.iter().find(|(v, _)| v.eq_ignore_ascii_case(view)).map_or(self.shared, |(_, x)| *x)
    }

    /// Is view `view` split off?
    pub fn is_split(&self, view: &str) -> bool {
        self.views.keys().any(|v| v.eq_ignore_ascii_case(view))
    }

    /// Writes the value of view `view` (its own when split off, else the shared one).
    fn set_for(&mut self, view: &str, x: f32) {
        match self.views.iter_mut().find(|(v, _)| v.eq_ignore_ascii_case(view)) {
            Some((_, slot)) => *slot = x,
            None => self.shared = x,
        }
    }
}

/// A node's split settings: setting path (see anim.rs) → its values.
pub type Splits = BTreeMap<String, SplitValue>;

impl Graph {
    /// The view shown and computed now: the one chosen if the scene has it, else the scene's
    /// first; "" for a scene without views.
    pub fn current_view(&self) -> &str {
        match self.views.iter().find(|v| **v == self.view) {
            Some(v) => v,
            None => self.views.first().map_or("", String::as_str),
        }
    }

    /// The view `step` places after the current one (−1: the one before), going round.
    pub fn view_step(&self, step: i32) -> Option<String> {
        let n = self.views.len() as i32;
        if n == 0 {
            return None;
        }
        let cur = view_index(&self.views, self.current_view()).unwrap_or(0) as i32;
        Some(self.views[(cur + step).rem_euclid(n) as usize].clone())
    }

    /// The scene's views become `views` (cleaned, see `clean_views`; empty: no views, as older
    /// scenes). Each JoinViews follows them, its wires kept by view name.
    pub fn set_views(&mut self, views: &[String]) {
        let views = clean_views(views);
        self.views = views.clone();
        if self.views.is_empty() {
            self.view.clear();
        } else if view_index(&self.views, &self.view).is_none() {
            self.view = self.views[0].clone();
        }
        if views.is_empty() {
            self.apply_views();
            return;
        }
        for n in self.nodes.iter_mut().flatten() {
            let NodeKind::JoinViews(jp) = &mut n.kind else { continue };
            if jp.views == views {
                continue;
            }
            let wires: Vec<Option<usize>> = views.iter().map(|v| view_index(&jp.views, v).and_then(|k| n.inputs.get(k).copied().flatten())).collect();
            jp.views = views.clone();
            n.inputs = wires;
        }
        self.apply_views();
    }

    /// Everything that follows the current view takes its value for it: each JoinViews the input
    /// of the view, each split setting the view's value. A split setting changed by hand since
    /// the last application (knob, viewer handle, script) keeps that value for the view it was
    /// changed in first.
    pub fn apply_views(&mut self) {
        let current = self.current_view().to_string();
        let applied = &mut self.views_applied;
        for n in self.nodes.iter_mut().flatten() {
            if let NodeKind::JoinViews(jp) = &mut n.kind {
                jp.current = jp.input_for(&current);
            }
            if n.split_views.is_empty() {
                continue;
            }
            let mut v = node_value(n);
            let mut changed = false;
            let uid = n.uid;
            for (path, sv) in n.split_views.iter_mut() {
                let cur = get_path(&v, path);
                let key = (uid, path.clone());
                // changed by hand while view `lv` was shown: that view's value
                if let (Some(cur), Some((lv, lx))) = (cur, applied.get(&key)) {
                    if cur != *lx {
                        sv.set_for(&lv.clone(), cur);
                    }
                }
                let x = sv.value_for(&current);
                if cur != Some(x) {
                    changed |= set_path(&mut v, path, x);
                }
                applied.insert(key, (current.clone(), x));
            }
            if changed {
                set_node_value(n, &v);
            }
        }
    }

    /// The split settings at their shared value, the changes made by hand kept first: what the
    /// scene holds whatever view is shown (the scene text for the history and the file).
    pub(crate) fn settle_views(&mut self) {
        if !self.nodes.iter().flatten().any(|n| !n.split_views.is_empty()) {
            return;
        }
        self.apply_views();
        for n in self.nodes.iter_mut().flatten() {
            if n.split_views.is_empty() {
                continue;
            }
            let mut v = node_value(n);
            let mut changed = false;
            for (path, sv) in &n.split_views {
                changed |= get_path(&v, path) != Some(sv.shared) && set_path(&mut v, path, sv.shared);
            }
            if changed {
                set_node_value(n, &v);
            }
        }
        // (the values no longer say what was applied)
        self.views_applied.clear();
    }

    /// Setting `path` of node `id` gets a value of its own in view `view` (the value it has now).
    /// False: no such node or numeric setting, or the scene has no such view.
    pub fn split_view(&mut self, id: usize, path: &str, view: &str) -> bool {
        let Some(view) = self.views.iter().find(|v| v.eq_ignore_ascii_case(view)).cloned() else { return false };
        // edits made since the last application belong to the views they were made in
        self.apply_views();
        let Some(n) = self.get_mut(id) else { return false };
        let Some(cur) = get_path(&node_value(n), path) else { return false };
        let sv = n.split_views.entry(path.to_string()).or_insert_with(|| SplitValue { shared: cur, views: BTreeMap::new() });
        if !sv.is_split(&view) {
            let x = sv.value_for(&view);
            sv.views.insert(view, x);
        }
        true
    }

    /// View `view` of setting `path` of node `id` takes the shared value again (None: every view,
    /// the setting is no longer split). The setting shows the value of the current view.
    pub fn unsplit_view(&mut self, id: usize, path: &str, view: Option<&str>) {
        self.apply_views();
        let current = self.current_view().to_string();
        let Some(n) = self.get_mut(id) else { return };
        let Some(sv) = n.split_views.get_mut(path) else { return };
        match view {
            None => sv.views.clear(),
            Some(view) => sv.views.retain(|v, _| !v.eq_ignore_ascii_case(view)),
        }
        let x = sv.value_for(&current);
        if sv.views.is_empty() {
            n.split_views.remove(path);
        }
        let mut v = node_value(n);
        if set_path(&mut v, path, x) {
            set_node_value(n, &v);
        }
        let uid = n.uid;
        self.views_applied.remove(&(uid, path.to_string()));
    }
}

/// Views of a multi-view EXR: the parts' `view` attributes (a multi-part stereo file) in order,
/// else the `multiView` list of a single-part one. Empty for a file without views.
pub fn exr_views(info: &adam_exr::ExrInfo) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for p in &info.parts {
        if let Some(v) = &p.view {
            if view_index(&out, v).is_none() {
                out.push(v.clone());
            }
        }
    }
    if out.is_empty() {
        if let Some(p) = info.parts.iter().find(|p| !p.multi_view.is_empty()) {
            out = p.multi_view.clone();
        }
    }
    out
}

/// The channels of a part that belong to view `pick` of a multi-view file with views `views`
/// (the first being the default one), with the name each takes in the image: a single-part
/// file's `right.R` / `right.diffuse.R` become `R` / `diffuse.R` for view right, the default
/// view's own channels have no view prefix. A part with a `view` attribute belongs to that view
/// alone. Returns (name shown, name in the file) for each channel kept.
pub fn view_channels(part_view: Option<&str>, channels: &[String], views: &[String], pick: &str) -> Vec<(String, String)> {
    if views.is_empty() {
        return channels.iter().map(|c| (c.clone(), c.clone())).collect();
    }
    if let Some(pv) = part_view {
        return if pv.eq_ignore_ascii_case(pick) { channels.iter().map(|c| (c.clone(), c.clone())).collect() } else { Vec::new() };
    }
    let default = views.first().is_some_and(|d| d.eq_ignore_ascii_case(pick));
    // the view a channel name starts with ("right.R" → right), if it is one of the file's
    let prefix_view = |c: &str| c.split_once('.').and_then(|(head, _)| views.iter().find(|v| v.eq_ignore_ascii_case(head)).map(|_| head.len()));
    let mut out = Vec::new();
    for c in channels {
        match prefix_view(c) {
            Some(k) => {
                let head = &c[..k];
                if head.eq_ignore_ascii_case(pick) {
                    out.push((c[k + 1..].to_string(), c.clone()));
                }
            }
            None if default => out.push((c.clone(), c.clone())),
            None => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Graph, NodeKind};

    fn stereo() -> Vec<String> {
        STEREO.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn view_tokens_name_one_file_per_view() {
        assert_eq!(substitute("plate_%V.####.exr", "left"), "plate_left.####.exr");
        assert_eq!(substitute("/shots/%V/plate_%v.exr", "right"), "/shots/right/plate_r.exr");
        // no view (a scene without views) or no token: unchanged
        assert_eq!(substitute("plate_%V.exr", ""), "plate_%V.exr");
        assert_eq!(substitute("plate.%04d.exr", "left"), "plate.%04d.exr");
        assert!(has_view_token("a_%v.png") && !has_view_token("a_%04d.png"));
    }

    #[test]
    fn a_file_view_follows_the_scene_view_or_its_default() {
        let fv = stereo();
        assert_eq!(pick_view(&fv, "RIGHT"), Some("right"));
        assert_eq!(pick_view(&fv, "centre"), Some("left"));
        assert_eq!(pick_view(&[], "left"), None);
    }

    #[test]
    fn view_names_are_cleaned() {
        let v = clean_views(&[" left ".into(), "Left".into(), "".into(), "ri%ght".into(), "main/".into()]);
        assert_eq!(v, vec!["left".to_string(), "right".to_string(), "main".to_string()]);
    }

    #[test]
    fn single_part_stereo_channels_split_by_view() {
        let ch: Vec<String> = ["A", "B", "G", "R", "right.A", "right.B", "right.G", "right.R", "diffuse.R", "right.diffuse.R"].iter().map(|s| s.to_string()).collect();
        let left = view_channels(None, &ch, &stereo(), "left");
        assert_eq!(left.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), ["A", "B", "G", "R", "diffuse.R"]);
        let right = view_channels(None, &ch, &stereo(), "right");
        assert_eq!(right.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), ["A", "B", "G", "R", "diffuse.R"]);
        assert_eq!(right[3], ("R".to_string(), "right.R".to_string()));
        // a part of the other view gives nothing, one of this view everything
        assert!(view_channels(Some("left"), &ch, &stereo(), "right").is_empty());
        assert_eq!(view_channels(Some("right"), &ch, &stereo(), "right").len(), ch.len());
    }

    #[test]
    fn the_current_view_goes_round() {
        let mut g = Graph::default();
        assert_eq!(g.current_view(), "");
        assert_eq!(g.view_step(1), None);
        g.set_views(&stereo());
        assert_eq!(g.current_view(), "left");
        assert_eq!(g.view_step(1).as_deref(), Some("right"));
        assert_eq!(g.view_step(-1).as_deref(), Some("right"));
        g.view = "right".into();
        assert_eq!(g.view_step(1).as_deref(), Some("left"));
        // a view the scene no longer has: its first
        g.view = "centre".into();
        assert_eq!(g.current_view(), "left");
    }

    #[test]
    fn join_views_follows_the_view_and_keeps_its_wires_by_name() {
        let mut g = Graph::default();
        g.set_views(&stereo());
        let l = g.add("L", NodeKind::Dot, vec![], [0.0, 0.0]);
        let r = g.add("R", NodeKind::Dot, vec![], [0.0, 0.0]);
        let j = g.add("JoinViews", NodeKind::JoinViews(Box::new(JoinViewsParams::new(&g.views))), vec![Some(l), Some(r)], [0.0, 0.0]);
        assert_eq!(g.get(j).unwrap().kind.input_names(), &["left", "right"]);
        g.apply_views();
        assert_eq!(g.passthrough(j), Some(l));
        g.view = "right".into();
        g.apply_views();
        assert_eq!(g.passthrough(j), Some(r));
        // a view added in front: the wires stay with their views
        g.set_views(&["centre".into(), "left".into(), "right".into()]);
        let n = g.get(j).unwrap();
        assert_eq!(n.inputs, vec![None, Some(l), Some(r)]);
        assert_eq!(n.kind.input_names(), &["centre", "left", "right"]);
        assert_eq!(g.passthrough(j), Some(r));
    }

    #[test]
    fn shuffle_and_one_view_name_the_view_they_show() {
        let swap = NodeKind::ShuffleViews(Box::new(ShuffleViewsParams::swap(&stereo())));
        assert_eq!(source_view(&swap, "left").as_deref(), Some("right"));
        assert_eq!(source_view(&swap, "right").as_deref(), Some("left"));
        assert_eq!(source_view(&swap, "centre").as_deref(), Some("centre"));
        let one = NodeKind::OneView(Box::new(OneViewParams { view: "right".into() }));
        assert_eq!(source_view(&one, "left").as_deref(), Some("right"));
        assert_eq!(source_view(&NodeKind::Dot, "left"), None);
    }

    #[test]
    fn a_split_setting_keeps_one_value_per_view() {
        let mut g = Graph::default();
        g.set_views(&stereo());
        let b = g.add("Blur", NodeKind::Blur, vec![None], [0.0, 0.0]);
        g.apply_views();
        assert!(g.split_view(b, "/params/0", "right"));
        // a change by hand in the right view stays the right view's
        g.view = "right".into();
        g.apply_views();
        g.get_mut(b).unwrap().params[0] = 25.0;
        g.view = "left".into();
        g.apply_views();
        assert_eq!(g.get(b).unwrap().params[0], 10.0);
        // a change in the left view (not split off) is the shared value
        g.get_mut(b).unwrap().params[0] = 12.0;
        g.view = "right".into();
        g.apply_views();
        assert_eq!(g.get(b).unwrap().params[0], 25.0);
        let sv = &g.get(b).unwrap().split_views["/params/0"];
        assert_eq!((sv.shared, sv.value_for("right")), (12.0, 25.0));
        // the scene text holds the shared value whatever view is shown, and reads back the same
        let text = g.to_ron_string();
        let mut back = Graph::from_ron_str(&text).unwrap();
        assert_eq!(back.get(b).unwrap().params[0], 12.0);
        back.view = "right".into();
        back.apply_views();
        assert_eq!(back.get(b).unwrap().params[0], 25.0);
        // unsplit: every view takes the shared value
        g.unsplit_view(b, "/params/0", None);
        g.apply_views();
        assert_eq!(g.get(b).unwrap().params[0], 12.0);
        assert!(g.get(b).unwrap().split_views.is_empty());
    }

    #[test]
    fn a_scene_without_views_reads_and_writes_as_before() {
        let mut g = Graph::default();
        g.add("Blur", NodeKind::Blur, vec![None], [0.0, 0.0]);
        let text = g.to_ron_string();
        assert!(!text.contains("views"), "{text}");
        let back = Graph::from_ron_str(&text).unwrap();
        assert!(back.views.is_empty());
        let mut s = Graph::default();
        s.set_views(&stereo());
        let text = s.to_ron_string();
        assert_eq!(Graph::from_ron_str(&text).unwrap().views, stereo());
    }
}
