//! The Merge panel: the operation (its formula and what it does), then the mix, each on its band of grey.

use crate::i18n::t;

/// A Merge mode: its formula (A, B the colours, a, b the alphas) and what it does.
pub fn explain(name: &str) -> Option<(&'static str, &'static str)> {
    Some(match name {
        "over" => ("A + B(1 − a)", "A on top of B, through A's alpha."),
        "plus" => ("A + B", "Adds the two: light, glows, passes."),
        "multiply" => ("A × B", "Darkens: B seen through A."),
        "screen" => ("A + B − A×B", "Brightens without going over 1."),
        "divide" => ("A / B", "A divided by B (A where B is 0 or less)."),
        "minus" => ("A − B", "B taken away from A."),
        "alpha of A" => ("rgb of B, alpha of A", "Keeps B's colours with A's alpha."),
        "atop" => ("A×b + B(1 − a)", "A over B, only where B is."),
        "average" => ("(A + B) / 2", "The mean of the two."),
        "color-burn" => ("1 − (1 − B) / A", "Darkens B, more where A is dark."),
        "color-dodge" => ("B / (1 − A)", "Brightens B, more where A is bright."),
        "conjoint-over" => ("A + B(1 − a/b) where a < b", "Over for edges cut from the same matte: no dark fringe."),
        "copy" => ("A", "A alone."),
        "difference" => ("|A − B|", "What differs: black where the two are equal."),
        "disjoint-over" => ("A + B(1 − a)/b where a + b > 1", "Over for edges that do not overlap: no dark fringe."),
        "exclusion" => ("A + B − 2AB", "Like difference, softer."),
        "from" => ("B − A", "A taken away from B."),
        "geometric" => ("2AB / (A + B)", "The harmonic mean of the two."),
        "hard-light" => ("multiply or screen, by A", "Contrast driven by A."),
        "hypot" => ("√(A² + B²)", "Adds like lengths: softer than plus."),
        "in" => ("A × b", "A only where B is (B's alpha)."),
        "mask" => ("B × a", "B only where A is (A's alpha)."),
        "matte" => ("A×a + B(1 − a)", "Over for an A that is not premultiplied."),
        "max" => ("max(A, B)", "The brighter of the two."),
        "min" => ("min(A, B)", "The darker of the two."),
        "out" => ("A(1 − b)", "A only where B is not."),
        "overlay" => ("multiply or screen, by B", "Contrast driven by B."),
        "soft-light" => ("a soft overlay", "A gently lightens or darkens B."),
        "stencil" => ("B(1 − a)", "B with A's shape cut out."),
        "under" => ("A(1 − b) + B", "A under B."),
        "xor" => ("A(1 − b) + B(1 − a)", "A and B only where they do not overlap."),
        _ => return None,
    })
}

/// The Merge settings: `p[0]` the mode, `p[1]` the mix, `p[2]` the mask inverted.
pub fn show(ui: &mut egui::Ui, p: &mut [f32]) {
    let mut band = 0usize;
    crate::sections::setting(ui, "Operation", &mut band, |ui| {
        // the usual Merge modes, in the usual order (numbers: kernel k_merge)
        let ops = adam_engine::MERGE_OPS.map(|(v, n)| (v as usize, n));
        let mut op = p[0] as usize;
        let cur = ops.iter().find(|o| o.0 == op).map_or("over", |o| o.1);
        let shown = |i: usize, n: &'static str| if i == 6 { t(n) } else { n };
        ui.horizontal(|ui| {
            crate::combo::show(ui, egui::ComboBox::from_id_salt("merge_op").selected_text(shown(op, cur)).height(600.0), |ui| {
                for (i, n) in ops {
                    if i == 6 {
                        ui.separator();
                    }
                    let r = crate::combo::value(ui, &mut op, i, shown(i, n));
                    if let Some((f, what)) = explain(n) {
                        r.on_hover_text(format!("{f}\n{}", t(what)));
                    }
                }
            });
        });
        p[0] = op as f32;
        let name = ops.iter().find(|o| o.0 == op).map_or("over", |o| o.1);
        if let Some((formula, what)) = explain(name) {
            ui.add_space(2.0);
            ui.label(egui::RichText::new(formula).monospace().strong());
            ui.weak(t(what));
            ui.weak(t("A: the input on top · B: the background · a, b: their alphas"));
        }
    });
    crate::sections::setting(ui, "Mix", &mut band, |ui| {
        crate::knob(ui, &mut p[1], 0.0..=1.0, "mix", 1.0);
        let mut inv = p[2] > 0.5;
        crate::guide_ui::checkbox(ui, &mut inv, "invert mask");
        p[2] = if inv { 1.0 } else { 0.0 };
        ui.weak(t("The mask input limits the merge to its alpha; without it, the whole image."));
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_mode_is_explained() {
        for (_, n) in adam_engine::MERGE_OPS {
            assert!(super::explain(n).is_some(), "{n}");
        }
    }
}
