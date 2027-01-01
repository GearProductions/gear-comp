//! A Grid whose translate is far from the image (a typed 1e9, an expression gone wild) on a real
//! graphics card (skipped without one): the kernel's loop over the lines ends, the card is not lost.

use adam_engine::agent::{self, Catalog};
use adam_engine::{ConstantParams, Engine, GridParams, NodeKind};
use serde_json::json;

fn pick(e: &mut Engine, id: usize) -> Result<[f32; 4], String> {
    let cat: Catalog = Vec::new();
    let v = agent::call(e, &cat, "pick_pixel", &json!({"id": id, "x": 5, "y": 5}))?;
    Ok(serde_json::from_value(v["value"].clone()).unwrap())
}

#[test]
fn a_grid_translated_far_away_keeps_the_card() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let c = e.graph.add("Constant1", NodeKind::Constant(Box::new(ConstantParams { color: [0.5, 0.25, 0.125, 1.0], width: 64, height: 48 })), vec![], [0.0, 0.0]);
    let grid = |t: [f32; 2]| NodeKind::Grid(Box::new(GridParams { translate: t, ..Default::default() }));
    let n = grid([0.0, 0.0]).input_names().len();
    let near = e.graph.add("Grid1", grid([0.0, 0.0]), vec![Some(c); n], [0.0, 100.0]);
    let before = pick(&mut e, near).unwrap();
    for t in [[1e9, 0.0], [0.0, -1e9], [3e38, 3e38]] {
        let far = e.graph.add("Grid2", grid(t), vec![Some(c); n], [200.0, 100.0]);
        let px = pick(&mut e, far).unwrap_or_else(|err| panic!("translate {t:?}: {err}"));
        assert!(px.iter().all(|v| v.is_finite()), "translate {t:?}: {px:?}");
        e.graph.remove(far);
    }
    // the card still computes: the first Grid, changed (a new tile) and put back
    if let Some(NodeKind::Grid(gp)) = e.graph.get_mut(near).map(|n| &mut n.kind) {
        gp.opacity = 0.5;
    }
    pick(&mut e, near).unwrap();
    if let Some(NodeKind::Grid(gp)) = e.graph.get_mut(near).map(|n| &mut n.kind) {
        gp.opacity = 1.0;
    }
    assert_eq!(pick(&mut e, near).unwrap(), before);
}
