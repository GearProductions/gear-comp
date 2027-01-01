//! The animation clipboard shared by the curve editor, the Dope Sheet and the knobs' right-click
//! menu: keys (Ctrl+C, Ctrl+X; pasted at the current frame), or a whole setting: its curve
//! (Ctrl+Shift+C), its expression (Ctrl+E) or a link to it (Ctrl+L), pasted with Ctrl+V on another
//! setting. A link pastes as an expression that reads the copied setting (`Node.setting`).

use adam_engine::anim::{get_path, node_value, Curve};
use adam_engine::{knob_expr, Graph, Key};
use std::cell::RefCell;

#[derive(Clone, Debug, PartialEq)]
pub enum Clip {
    /// Keys: (node, setting path, key with its frame relative to the first key copied).
    Keys(Vec<(usize, String, Key)>),
    /// A setting's whole animation: keys and expression.
    Curve(Curve),
    /// A setting's expression.
    Expr(String),
    /// A link to a setting: the name other expressions read it by.
    Link(String),
}

thread_local! {
    static CLIP: RefCell<Option<Clip>> = const { RefCell::new(None) };
}

pub fn get() -> Option<Clip> {
    CLIP.with(|c| c.borrow().clone())
}

pub fn set(c: Clip) {
    CLIP.with(|x| *x.borrow_mut() = Some(c));
}

/// What was copied, as text for the system clipboard (the expression or link as written, the keys
/// as frame / value pairs): also what lets Ctrl+V reach Gear Comp when the clipboard held nothing.
pub fn text(c: &Clip) -> String {
    match c {
        Clip::Expr(e) | Clip::Link(e) => e.clone(),
        Clip::Curve(cv) if cv.has_expr() => cv.expr.clone(),
        Clip::Curve(cv) => cv.keys.iter().map(|k| format!("{} {}", k.frame, k.value)).collect::<Vec<_>>().join("\n"),
        Clip::Keys(ks) => ks.iter().map(|(_, p, k)| format!("{} {} {}", knob_expr::name_of(p), k.frame, k.value)).collect::<Vec<_>>().join("\n"),
    }
}

/// Copies the given keys (node, setting, key index); returns how many.
pub fn copy_keys(g: &Graph, keys: &[(usize, String, usize)]) -> usize {
    let mut out: Vec<(usize, String, Key)> =
        keys.iter().filter_map(|(n, p, k)| g.get(*n).and_then(|x| x.anim.get(p)).and_then(|c| c.keys.get(*k)).map(|key| (*n, p.clone(), key.clone()))).collect();
    let Some(first) = out.iter().map(|(_, _, k)| k.frame).reduce(f32::min) else { return 0 };
    for (_, _, k) in out.iter_mut() {
        k.frame -= first;
    }
    out.sort_by(|a, b| a.2.frame.total_cmp(&b.2.frame));
    let n = out.len();
    set(Clip::Keys(out));
    n
}

/// Copies a setting's curve (keys and expression); false when it has no animation.
pub fn copy_curve(g: &Graph, id: usize, path: &str) -> bool {
    match g.get(id).and_then(|n| n.anim.get(path)).filter(|c| !c.keys.is_empty() || c.has_expr()) {
        Some(c) => {
            set(Clip::Curve(c.clone()));
            true
        }
        None => false,
    }
}

/// Copies a setting's expression; false when it has none.
pub fn copy_expr(g: &Graph, id: usize, path: &str) -> bool {
    match g.get(id).and_then(|n| n.anim.get(path)).filter(|c| c.has_expr()) {
        Some(c) => {
            set(Clip::Expr(c.expr.clone()));
            true
        }
        None => false,
    }
}

/// Copies a link to a setting (any numeric setting, animated or not).
pub fn copy_link(g: &Graph, id: usize, path: &str) -> bool {
    if g.get(id).and_then(|n| get_path(&node_value(n), path)).is_none() {
        return false;
    }
    set(Clip::Link(knob_expr::knob_name(g, id, path)));
    true
}

/// Pastes copied keys at frame `frame`: each on its own setting when `targets` has it, else on a
/// setting of the same path in `targets`, else on `targets`' only setting. Returns how many keys.
pub fn paste_keys(g: &mut Graph, keys: &[(usize, String, Key)], frame: f32, targets: &[(usize, String)]) -> usize {
    let single = (targets.len() == 1).then(|| targets[0].clone());
    let mut n = 0;
    for (id, p, key) in keys {
        let target = if targets.contains(&(*id, p.clone())) {
            Some((*id, p.clone()))
        } else if let Some(t) = targets.iter().find(|(_, tp)| tp == p) {
            Some(t.clone())
        } else {
            single.clone()
        };
        let Some((tn, tp)) = target else { continue };
        let Some(node) = g.get_mut(tn) else { continue };
        if get_path(&node_value(node), &tp).is_none() {
            continue;
        }
        let c = node.anim.entry(tp).or_default();
        let f = frame + key.frame;
        c.set_key(f, key.value);
        if let Some(i) = c.key_at(f) {
            c.keys[i] = Key { frame: f, ..key.clone() };
        }
        n += 1;
    }
    n
}

/// Pastes a copied curve, expression or link on setting `path` of node `id`, shown at frame
/// `frame`. An expression that does not compile, or that would read itself (a setting linked to
/// itself, a cycle through other expressions), is refused and the setting stays as it was.
pub fn paste_setting(g: &mut Graph, id: usize, path: &str, frame: f32) -> Result<(), String> {
    let clip = get().ok_or("Nothing to paste: copy keys, a curve (Ctrl+Shift+C), an expression (Ctrl+E) or a link (Ctrl+L) first.")?;
    let n = g.get(id).ok_or("no node with this id")?;
    if get_path(&node_value(n), path).is_none() {
        return Err(format!("{path} is not a numeric setting of this node"));
    }
    let before = n.anim.get(path).cloned();
    let expr = match &clip {
        Clip::Keys(keys) => {
            // on one setting: the keys copied from it, else those of the first setting copied
            let own: Vec<_> = keys.iter().filter(|(_, p, _)| p == path).cloned().collect();
            let first = keys.first().map(|(i, p, _)| (*i, p.clone()));
            let pick = if own.is_empty() { keys.iter().filter(|(i, p, _)| first.as_ref() == Some(&(*i, p.clone()))).cloned().collect() } else { own };
            paste_keys(g, &pick, frame, &[(id, path.to_string())]);
            g.apply_anim(frame);
            return Ok(());
        }
        Clip::Link(name) if *name == knob_expr::knob_name(g, id, path) => return Err("A setting cannot be linked to itself.".into()),
        Clip::Link(e) | Clip::Expr(e) => e.clone(),
        Clip::Curve(c) => c.expr.clone(),
    };
    if !expr.trim().is_empty() {
        knob_expr::compile(g, id, &expr, &mut Default::default())?;
    }
    match &clip {
        Clip::Curve(c) => {
            let n = g.get_mut(id).ok_or("no node with this id")?;
            let mut c = c.clone();
            // its value at rest: the setting's own, when it is driven by an expression
            if c.has_expr() {
                c.base = get_path(&node_value(n), path);
            }
            n.anim.insert(path.to_string(), c);
        }
        _ => g.set_expression(id, path, &expr)?,
    }
    g.apply_anim(frame);
    if let Some(err) = g.expr_error(id, path).cloned() {
        if let Some(n) = g.get_mut(id) {
            match before {
                Some(c) => n.anim.insert(path.to_string(), c),
                None => n.anim.remove(path),
            };
        }
        g.apply_anim(frame);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::NodeKind;

    const AMOUNT: &str = "/kind/Chromatic/amount";

    fn scene() -> (Graph, usize, usize) {
        let mut g = Graph::default();
        let a = g.add("A", NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        let b = g.add("B", NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        let mut c = Curve::default();
        c.set_key(1.0, 0.0);
        c.set_key(11.0, 1.0);
        g.get_mut(a).unwrap().anim.insert(AMOUNT.into(), c);
        (g, a, b)
    }

    fn amount(g: &Graph, id: usize) -> f32 {
        get_path(&node_value(g.get(id).unwrap()), AMOUNT).unwrap()
    }

    /// Ctrl+Shift+C then Ctrl+V on another setting: the same keys there.
    #[test]
    fn a_curve_pasted_on_another_setting() {
        let (mut g, a, b) = scene();
        assert!(copy_curve(&g, a, AMOUNT));
        assert!(!copy_curve(&g, b, AMOUNT), "nothing to copy on a setting without animation");
        paste_setting(&mut g, b, AMOUNT, 6.0).unwrap();
        assert_eq!(g.get(b).unwrap().anim[AMOUNT].keys, g.get(a).unwrap().anim[AMOUNT].keys);
        assert!((amount(&g, b) - 0.5).abs() < 1e-4);
    }

    /// Ctrl+L then Ctrl+V: the other setting follows the copied one by an expression; pasted on the
    /// copied setting itself it is refused, and the setting keeps its keys.
    #[test]
    fn a_link_follows_the_copied_setting() {
        let (mut g, a, b) = scene();
        assert!(copy_link(&g, a, AMOUNT));
        assert_eq!(get(), Some(Clip::Link("A.amount".into())));
        paste_setting(&mut g, b, AMOUNT, 11.0).unwrap();
        assert_eq!(g.get(b).unwrap().anim[AMOUNT].expr, "A.amount");
        assert!((amount(&g, b) - 1.0).abs() < 1e-5);
        g.apply_anim(1.0);
        assert!(amount(&g, b).abs() < 1e-5);
        assert!(paste_setting(&mut g, a, AMOUNT, 1.0).is_err());
        assert_eq!(g.get(a).unwrap().anim[AMOUNT].keys.len(), 2);
        assert!(!g.get(a).unwrap().anim[AMOUNT].has_expr());
        // B now reads A: A reading B would be a cycle, refused, A as it was
        assert!(copy_link(&g, b, AMOUNT));
        assert!(paste_setting(&mut g, a, AMOUNT, 1.0).is_err());
        assert!(!g.get(a).unwrap().anim[AMOUNT].has_expr());
    }

    /// Ctrl+E then Ctrl+V: the expression's text, read on the setting it is pasted on.
    #[test]
    fn an_expression_pasted_on_another_setting() {
        let (mut g, a, b) = scene();
        assert!(!copy_expr(&g, a, AMOUNT), "keys only: no expression to copy");
        g.set_expression(a, AMOUNT, "frame / 10").unwrap();
        assert!(copy_expr(&g, a, AMOUNT));
        paste_setting(&mut g, b, "/params/2", 20.0).unwrap();
        assert_eq!(g.get(b).unwrap().anim["/params/2"].expr, "frame / 10");
        assert!((g.get(b).unwrap().params[2] - 2.0).abs() < 1e-5);
        // a text that does not compile is refused before anything changes
        set(Clip::Expr("frame +".into()));
        assert!(paste_setting(&mut g, b, AMOUNT, 1.0).is_err());
        assert!(!g.get(b).unwrap().anim.contains_key(AMOUNT));
    }

    /// Keys copied (frames relative to the first) and pasted at another frame, on the same setting
    /// of another node when that is the only one offered.
    #[test]
    fn keys_pasted_at_the_current_frame() {
        let (mut g, a, b) = scene();
        assert_eq!(copy_keys(&g, &[(a, AMOUNT.into(), 0), (a, AMOUNT.into(), 1)]), 2);
        assert_eq!(text(&get().unwrap()), "amount 0 0\namount 10 1");
        assert_eq!(paste_keys(&mut g, &match get() { Some(Clip::Keys(k)) => k, _ => panic!() }, 50.0, &[(b, AMOUNT.into())]), 2);
        assert_eq!(g.get(b).unwrap().anim[AMOUNT].keys.iter().map(|k| (k.frame, k.value)).collect::<Vec<_>>(), [(50.0, 0.0), (60.0, 1.0)]);
        // from the knob's menu: on that one setting
        paste_setting(&mut g, b, "/params/2", 5.0).unwrap();
        assert_eq!(g.get(b).unwrap().anim["/params/2"].keys.len(), 2);
    }
}
