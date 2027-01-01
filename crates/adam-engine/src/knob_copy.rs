//! One setting copied onto another, as the Properties panel's drag and drop does it (and the agent
//! tool `copy_setting`): its value, its animation (keys and expression), or a link by expression
//! (the target then reads the source on every frame).

use crate::anim::{get_path, node_value, set_node_value, set_path};
use crate::{knob_expr, Graph};

/// What a drop of one setting onto another copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyMode {
    /// The value it has now; the target's expression goes, its keys stay (a key at this frame).
    Value,
    /// The keys and the expression (none: the value, and the target's animation goes).
    Animation,
    /// An expression reading the source (`Node.setting`).
    Link,
}

impl CopyMode {
    pub fn parse(s: &str) -> Option<CopyMode> {
        match s.trim().to_ascii_lowercase().as_str() {
            "value" => Some(CopyMode::Value),
            "animation" | "curve" => Some(CopyMode::Animation),
            "link" | "expression" => Some(CopyMode::Link),
            _ => None,
        }
    }
}

impl Graph {
    /// Copies setting `from_path` of node `from` onto setting `to_path` of node `to` (JSON
    /// pointers of numeric settings). A link that does not compile or closes a cycle is refused,
    /// with the reason, and the target stays as it was.
    pub fn copy_setting(&mut self, from: usize, from_path: &str, to: usize, to_path: &str, mode: CopyMode) -> Result<(), String> {
        if from == to && from_path == to_path {
            return Err("a setting cannot be copied onto itself".into());
        }
        let frame = self.frame as f32;
        let src = self.get(from).ok_or("no source node with this id")?;
        let value = get_path(&node_value(src), from_path).ok_or_else(|| format!("{from_path} is not a numeric setting of the source node"))?;
        let curve = src.anim.get(from_path).filter(|c| !c.keys.is_empty() || c.has_expr()).cloned();
        let dst = self.get(to).ok_or("no node with this id")?;
        if get_path(&node_value(dst), to_path).is_none() {
            return Err(format!("{to_path} is not a numeric setting of this node"));
        }
        let uid = dst.uid;
        match mode {
            CopyMode::Value => {
                let n = self.get_mut(to).expect("checked above");
                if let Some(c) = n.anim.get_mut(to_path) {
                    // an expression would give the value back: it goes, the keys stay
                    c.expr.clear();
                    c.base = None;
                    if c.keys.is_empty() {
                        n.anim.remove(to_path);
                    } else {
                        c.set_key(frame, value);
                    }
                }
                write(n, to_path, value);
                self.anim_applied.remove(&(uid, to_path.to_string()));
                self.apply_anim(frame);
            }
            CopyMode::Animation => {
                let n = self.get_mut(to).expect("checked above");
                match curve {
                    Some(c) => {
                        n.anim.insert(to_path.to_string(), c);
                    }
                    None => {
                        n.anim.remove(to_path);
                        write(n, to_path, value);
                    }
                }
                // the curve gives the value now (not a change by hand to key)
                self.anim_applied.remove(&(uid, to_path.to_string()));
                self.apply_anim(frame);
            }
            CopyMode::Link => {
                let src = knob_expr::knob_name(self, from, from_path);
                knob_expr::compile(self, to, &src, &mut Default::default())?;
                let before = self.get(to).and_then(|n| n.anim.get(to_path).cloned());
                self.set_expression(to, to_path, &src)?;
                self.apply_anim(frame);
                if let Some(err) = self.expr_error(to, to_path).cloned() {
                    if let Some(n) = self.get_mut(to) {
                        match before {
                            Some(c) => n.anim.insert(to_path.to_string(), c),
                            None => n.anim.remove(to_path),
                        };
                    }
                    self.apply_anim(frame);
                    return Err(err);
                }
            }
        }
        Ok(())
    }
}

/// Writes `x` at `path` of node `n` (a whole-number setting gets the rounded value).
fn write(n: &mut crate::Node, path: &str, x: f32) {
    let mut v = node_value(n);
    if set_path(&mut v, path, x) {
        set_node_value(n, &v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NodeKind;

    const AMOUNT: &str = "/kind/Chromatic/amount";
    const ANGLE: &str = "/kind/Chromatic/angle";

    fn chroma(g: &mut Graph, name: &str) -> usize {
        g.add(name, NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0])
    }

    fn value(g: &Graph, id: usize, path: &str) -> f32 {
        get_path(&node_value(g.get(id).unwrap()), path).unwrap()
    }

    fn set(g: &mut Graph, id: usize, path: &str, x: f32) {
        write(g.get_mut(id).unwrap(), path, x);
    }

    #[test]
    fn value_copied_onto_another_setting() {
        let mut g = Graph::default();
        let a = chroma(&mut g, "A");
        set(&mut g, a, AMOUNT, 0.25);
        g.copy_setting(a, AMOUNT, a, ANGLE, CopyMode::Value).unwrap();
        assert_eq!(value(&g, a, ANGLE), 0.25);
        // onto another node, whose expression goes and whose keys get one at this frame
        let b = chroma(&mut g, "B");
        g.frame = 4;
        g.get_mut(b).unwrap().anim.entry(AMOUNT.into()).or_default().set_key(1.0, 0.0);
        g.set_expression(b, ANGLE, "frame").unwrap();
        g.apply_anim(4.0);
        g.copy_setting(a, AMOUNT, b, AMOUNT, CopyMode::Value).unwrap();
        g.copy_setting(a, AMOUNT, b, ANGLE, CopyMode::Value).unwrap();
        let n = g.get(b).unwrap();
        assert_eq!(n.anim[AMOUNT].keys.iter().map(|k| (k.frame, k.value)).collect::<Vec<_>>(), vec![(1.0, 0.0), (4.0, 0.25)]);
        assert!(!n.anim.contains_key(ANGLE), "the expression went");
        assert_eq!((value(&g, b, AMOUNT), value(&g, b, ANGLE)), (0.25, 0.25));
        assert!(g.copy_setting(a, AMOUNT, a, AMOUNT, CopyMode::Value).is_err());
        assert!(g.copy_setting(a, "/kind/Chromatic/nothing", a, ANGLE, CopyMode::Value).is_err());
    }

    #[test]
    fn animation_copied_with_its_keys() {
        let mut g = Graph::default();
        let a = chroma(&mut g, "A");
        let b = chroma(&mut g, "B");
        {
            let c = g.get_mut(a).unwrap().anim.entry(AMOUNT.into()).or_default();
            c.set_key(1.0, 0.0);
            c.set_key(11.0, 1.0);
        }
        g.frame = 6;
        g.apply_anim(6.0);
        g.copy_setting(a, AMOUNT, b, ANGLE, CopyMode::Animation).unwrap();
        assert_eq!(g.get(b).unwrap().anim[ANGLE], g.get(a).unwrap().anim[AMOUNT], "the same curve, no extra key");
        assert_eq!(value(&g, b, ANGLE), value(&g, a, AMOUNT));
        g.frame = 11;
        g.apply_anim(11.0);
        assert_eq!(value(&g, b, ANGLE), 1.0);
        // a source without animation: its value, and the target's animation goes
        set(&mut g, a, ANGLE, 30.0);
        g.copy_setting(a, ANGLE, b, ANGLE, CopyMode::Animation).unwrap();
        assert!(!g.get(b).unwrap().anim.contains_key(ANGLE));
        assert_eq!(value(&g, b, ANGLE), 30.0);
        // an expression is copied too
        g.set_expression(a, AMOUNT, "frame / 100").unwrap();
        g.copy_setting(a, AMOUNT, b, AMOUNT, CopyMode::Animation).unwrap();
        assert_eq!(g.get(b).unwrap().anim[AMOUNT].expr, "frame / 100");
        assert!((value(&g, b, AMOUNT) - 0.11).abs() < 1e-6);
    }

    #[test]
    fn link_by_expression_follows_the_source() {
        let mut g = Graph::default();
        let a = chroma(&mut g, "A");
        let b = chroma(&mut g, "B");
        set(&mut g, a, AMOUNT, 0.5);
        g.copy_setting(a, AMOUNT, b, ANGLE, CopyMode::Link).unwrap();
        assert_eq!(g.get(b).unwrap().anim[ANGLE].expr, "A.amount");
        assert_eq!(value(&g, b, ANGLE), 0.5);
        set(&mut g, a, AMOUNT, 0.75);
        g.apply_anim(1.0);
        assert_eq!(value(&g, b, ANGLE), 0.75);
        // within the node
        g.copy_setting(b, ANGLE, b, AMOUNT, CopyMode::Link).unwrap();
        assert_eq!(value(&g, b, AMOUNT), 0.75);
        // the link back closes a cycle: refused, the source as it was
        let err = g.copy_setting(b, ANGLE, a, AMOUNT, CopyMode::Link).unwrap_err();
        assert!(err.contains("cycle"), "{err}");
        assert!(!g.get(a).unwrap().anim.contains_key(AMOUNT));
        assert_eq!(value(&g, a, AMOUNT), 0.75);
    }

    #[test]
    fn modes_by_name() {
        assert_eq!(CopyMode::parse("Value"), Some(CopyMode::Value));
        assert_eq!(CopyMode::parse("animation"), Some(CopyMode::Animation));
        assert_eq!(CopyMode::parse("link"), Some(CopyMode::Link));
        assert_eq!(CopyMode::parse("other"), None);
    }
}
