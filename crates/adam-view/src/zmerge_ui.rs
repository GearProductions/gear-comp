//! The Z Merge node's panel: the depth layer of each input (chosen among its layers, as the
//! Bokeh's), how depths read, the softness where they meet, then the mix.

use crate::i18n::t;
use adam_engine::ZMergeParams;
use eframe::egui;

/// The panel of a Z Merge; `layers_a` / `layers_b`: the layers of its A and B inputs.
pub fn panel(ui: &mut egui::Ui, zp: &mut ZMergeParams, layers_a: &[String], layers_b: &[String]) {
    crate::sections::band(ui, "Depth");
    for (salt, en, layer, layers) in
        [("zm_depth_a", "A's depth layer", &mut zp.depth_a, layers_a), ("zm_depth_b", "B's depth layer", &mut zp.depth_b, layers_b)]
    {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, en);
            crate::combo::show(ui, egui::ComboBox::from_id_salt(salt).selected_text(layer.as_str()), |ui| {
                for l in layers {
                    crate::combo::value(ui, layer, l.clone(), l.as_str());
                }
            });
        });
        // a connected input without that layer: all of it counts as infinitely far
        if !layers.is_empty() && !layers.iter().any(|l| l == layer) {
            ui.colored_label(crate::theme::accent(), t("No such layer: this input counts as infinitely far everywhere."));
        }
    }
    ui.horizontal_wrapped(|ui| {
        crate::guide_ui::label(ui, "depth style");
        ui.selectable_value(&mut zp.depth_style, "real".to_string(), t("Real"));
        ui.selectable_value(&mut zp.depth_style, "inverse".to_string(), "1/z");
    });
    crate::guide_ui::checkbox(ui, &mut zp.zero_is_far, "depth 0 is infinitely far").on_hover_text(t(
        "A depth of 0 or below means nothing there (a render's sky): infinitely far. Off: it is compared as it is, 0 being the nearest.",
    ));
    let d = ZMergeParams::default();
    crate::knob(ui, &mut zp.softness, 0.0..=10.0, "softness", d.softness).on_hover_text(t(
        "Where A and B are closer than this distance (scene units), both orders are mixed: half and half at equal depth. 0: a hard edge.",
    ));
    crate::sections::band(ui, "Mix");
    crate::knob(ui, &mut zp.mix, 0.0..=1.0, "mix", 1.0);
    crate::guide_ui::checkbox(ui, &mut zp.mask_invert, "invert mask");
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::{ConstantParams, Engine, HardShuffleParams, NodeKind};
    use serde_json::json;

    const CA: [f32; 4] = [0.5, 0.25, 0.125, 0.5];
    const CB: [f32; 4] = [0.25, 0.5, 0.75, 0.75];

    fn over(f: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        [0, 1, 2, 3].map(|k| f[k] + b[k] * (1.0 - f[3]))
    }

    /// A 32 × 32 image of colour `c` with the depth `z` in a layer `layer` (none: no depth layer).
    fn image(e: &mut Engine, c: [f32; 4], layer: Option<&str>, z: f32) -> usize {
        let constant = |c: [f32; 4]| NodeKind::Constant(Box::new(ConstantParams { color: c, width: 32, height: 32 }));
        let img = e.graph.add("img", constant(c), vec![], [0.0, 0.0]);
        let Some(layer) = layer else { return img };
        let depth = e.graph.add("z", constant([z, 0.0, 0.0, 1.0]), vec![], [100.0, 0.0]);
        let hs = HardShuffleParams { in2: "rgba".into(), in2_src: 1, out2: layer.into(), ..Default::default() };
        e.graph.add("with_depth", NodeKind::HardShuffle(Box::new(hs)), vec![Some(img), Some(depth)], [0.0, 100.0])
    }

    fn pick(e: &mut Engine, cat: &adam_engine::agent::Catalog, id: usize, layer: &str) -> [f32; 4] {
        let v = adam_engine::agent::call(e, cat, "pick_pixel", &json!({"id": id, "layer": layer, "x": 5, "y": 5})).unwrap();
        let v: Vec<f32> = v["value"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        [v[0], v[1], v[2], v[3]]
    }

    /// The card's kernel gives what `ZMergeParams::apply` says, exactly (values a half holds),
    /// and the output's depth layer the nearer depth: A or B nearer, the sky (0) far or not, 1/z
    /// depths, softness at equal and distant depths, depths in a `Z` layer on one side and
    /// `depth` on the other, B without a depth layer.
    #[test]
    fn the_kernel_follows_the_formula() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        let cat = crate::graph_ui::agent_catalog(&e);
        let real = ZMergeParams::default();
        let keep_zero = ZMergeParams { zero_is_far: false, ..Default::default() };
        let inverse = ZMergeParams { depth_style: "inverse".into(), ..Default::default() };
        let soft = ZMergeParams { softness: 2.0, ..Default::default() };
        let z_and_depth = ZMergeParams { depth_a: "Z".into(), ..Default::default() };
        // (settings, A's depth layer and depth, B's, the expected colour)
        type Case<'a> = (&'a ZMergeParams, Option<&'a str>, f32, Option<&'a str>, f32, [f32; 4]);
        let cases: [Case; 11] = [
            (&real, Some("depth"), 2.0, Some("depth"), 5.0, over(CA, CB)),
            (&real, Some("depth"), 5.0, Some("depth"), 2.0, over(CB, CA)),
            (&real, Some("depth"), 3.0, Some("depth"), 0.0, over(CA, CB)),
            (&keep_zero, Some("depth"), 3.0, Some("depth"), 0.0, over(CB, CA)),
            (&inverse, Some("depth"), 0.5, Some("depth"), 0.25, over(CA, CB)),
            (&inverse, Some("depth"), 0.25, Some("depth"), 0.5, over(CB, CA)),
            (&soft, Some("depth"), 4.0, Some("depth"), 4.0, [0, 1, 2, 3].map(|k| (over(CA, CB)[k] + over(CB, CA)[k]) * 0.5)),
            (&soft, Some("depth"), 4.0, Some("depth"), 10.0, over(CA, CB)),
            (&soft, Some("depth"), 10.0, Some("depth"), 4.0, over(CB, CA)),
            (&z_and_depth, Some("Z"), 5.0, Some("depth"), 2.0, over(CB, CA)),
            (&z_and_depth, Some("Z"), 2.0, None, 0.0, over(CA, CB)),
        ];
        for (p, la, za, lb, zb, want) in cases {
            let a = image(&mut e, CA, la, za);
            let b = image(&mut e, CB, lb, zb);
            let m = e.graph.add("ZMerge", NodeKind::ZMerge(Box::new(p.clone())), vec![Some(a), Some(b), None], [0.0, 200.0]);
            let (rgba, depth) = p.apply(CA, la.map(|_| za), CB, lb.map(|_| zb));
            assert_eq!(rgba, want, "{p:?} A {la:?} {za} B {lb:?} {zb}: the reference");
            assert_eq!(pick(&mut e, &cat, m, "rgba"), want, "{p:?} A {la:?} {za} B {lb:?} {zb}");
            // the depth layer, named as B's, holds the nearer depth (A's where B has none)
            let names: Vec<String> = e.graph.layers(m, &e.sources).into_iter().map(|l| l.name).collect();
            assert!(names.contains(&p.depth_b), "{names:?}");
            assert_eq!(pick(&mut e, &cat, m, &p.depth_b)[0], depth, "{p:?} A {la:?} {za} B {lb:?} {zb}: depth");
        }
        // the nearer depth, both ways, and 0 (far) left for the depth behind it
        let sky = ZMergeParams::default();
        for (za, zb, near) in [(2.0, 5.0, 2.0), (5.0, 2.0, 2.0), (3.0, 0.0, 3.0)] {
            let a = image(&mut e, CA, Some("depth"), za);
            let b = image(&mut e, CB, Some("depth"), zb);
            let m = e.graph.add("ZMerge", NodeKind::ZMerge(Box::new(sky.clone())), vec![Some(a), Some(b), None], [0.0, 200.0]);
            assert_eq!(pick(&mut e, &cat, m, "depth")[0], near);
        }
    }

    /// The assistant creates a Z Merge by its catalogue name, reads its settings and help, and
    /// changes them.
    #[test]
    fn agent_creates_and_sets_a_z_merge() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        let cat = crate::graph_ui::agent_catalog(&e);
        let call = |e: &mut Engine, name: &str, a: serde_json::Value| {
            adam_engine::agent::call(e, &cat, name, &a).unwrap_or_else(|err| panic!("{name}: {err}"))
        };
        assert!(call(&mut e, "node_types", json!({})).as_array().unwrap().iter().any(|v| v == "Z Merge"));
        let a = image(&mut e, CA, Some("Z"), 2.0);
        let b = image(&mut e, CB, Some("depth"), 5.0);
        let id = call(&mut e, "create_node", json!({"type": "Z Merge", "inputs": [a, b]}))["id"].as_u64().unwrap() as usize;
        let d = call(&mut e, "node_details", json!({"id": id}));
        assert_eq!(d["type"], "ZMerge");
        assert_eq!(d["value"].pointer("/kind/ZMerge/depth_b"), Some(&json!("depth")));
        assert!(d["help"]["settings"].get("/kind/ZMerge/softness").is_some(), "{}", d["help"]);
        call(
            &mut e,
            "set_params",
            json!({"id": id, "changes": [{"path": "/kind/ZMerge/depth_a", "value": "Z"}, {"path": "/kind/ZMerge/softness", "value": 0.5}]}),
        );
        let NodeKind::ZMerge(zp) = &e.graph.get(id).unwrap().kind else { panic!("a Z Merge") };
        assert_eq!((zp.depth_a.as_str(), zp.softness), ("Z", 0.5));
        assert_eq!(e.graph.get(id).unwrap().inputs[..2], [Some(a), Some(b)]);
        assert_eq!(pick(&mut e, &cat, id, "rgba"), over(CA, CB));
    }
}
