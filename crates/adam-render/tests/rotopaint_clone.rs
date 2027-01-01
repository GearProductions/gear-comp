//! RotoPaint's clone on the graphics card (skipped without one): a clone stroke copies the image
//! as the strokes before it left it, not the bare input; the strokes after it do not show
//! in it.

use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::kernel::KernelParams;
use adam_engine::vectorblur::vb_raw;
use adam_engine::{Engine, Lifetime, NodeKind, PaintStroke, PaintTool, Stroke, RGBA};

fn engine() -> Option<Engine> {
    adam_render::headless_engine(256).ok().map(|(e, _, _)| e)
}

/// The red of the node's pixel (x, y) at `level` (level-0 coordinates).
fn red_at(e: &mut Engine, node: usize, level: u32, x: u32, y: u32) -> f32 {
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(node, &e.sources);
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    let ts: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    e.begin_frame();
    let refs = e.eval(node, RGBA, level, &ts);
    e.end_frame();
    let (px, py) = (x >> level, y >> level);
    let k = ts.iter().position(|t| t.tx == px / TILE && t.ty == py / TILE).unwrap();
    let words = e.read_tiles_half(&refs).swap_remove(k);
    vb_raw(false, &words, None, ((py % TILE) * TILE + px % TILE) as usize)[0]
}

fn stroke(tool: PaintTool, at: [f32; 2], color: [f32; 4], offset: [f32; 2]) -> PaintStroke {
    PaintStroke {
        tool,
        stroke: Stroke { add: true, radius: 12.0, hardness: 1.0, opacity: 1.0, flow: 1.0, spacing: 0.25, points: vec![at, [at[0] + 1.0, at[1]]] },
        color,
        offset,
        lifetime: Lifetime::All,
        effect: 0.0,
    }
}

/// A black plate: a white brush stroke at x 50, then a clone stroke at x 200 taking its source
/// 150 px to the left: the clone shows the white stroke. A brush stroke painted after the clone,
/// on its source, does not show in it.
#[test]
fn clone_copies_the_strokes_before_it() {
    let Some(mut e) = engine() else {
        eprintln!("no graphics card: test skipped");
        return;
    };
    let mut kp = KernelParams::with_source("// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(0.0, 0.0, 0.0, 1.0);\n}\n");
    (kp.width, kp.height) = (600, 300);
    let black = e.graph.add("Black", NodeKind::Kernel(Box::new(kp)), vec![None], [0.0, 0.0]);
    let white = [1.0, 1.0, 1.0, 1.0];
    let paint = stroke(PaintTool::Paint, [50.0, 100.0], white, [0.0; 2]);
    let clone = stroke(PaintTool::Clone, [200.0, 100.0], [0.0; 4], [-150.0, 0.0]);
    let after = stroke(PaintTool::Paint, [450.0, 200.0], white, [0.0; 2]);
    let clone2 = stroke(PaintTool::Clone, [300.0, 200.0], [0.0; 4], [150.0, 0.0]);
    let rp = e.graph.add("RotoPaint1", NodeKind::RotoPaint { strokes: vec![paint, clone, clone2, after] }, vec![Some(black), None], [0.0, 0.0]);
    for level in [0, 1] {
        assert!(red_at(&mut e, rp, level, 50, 100) > 0.99, "the brush stroke, level {level}");
        assert!(red_at(&mut e, rp, level, 200, 100) > 0.99, "the clone shows the stroke before it, level {level}");
        assert!(red_at(&mut e, rp, level, 450, 200) > 0.99, "the last brush stroke, level {level}");
        assert!(red_at(&mut e, rp, level, 300, 200) < 0.01, "a stroke after the clone does not show in it, level {level}");
        assert!(red_at(&mut e, rp, level, 120, 250) < 0.01, "untouched, level {level}");
    }
}

#[test]
fn clone_reads_the_connected_source_across_tiles() {
    let Some(mut e) = engine() else { return };
    let mut plate = |red| {
        let p = adam_engine::ConstantParams { color: [red, 0.0, 0.0, 1.0], width: 600, height: 300 };
        e.graph.add("Plate", NodeKind::Constant(Box::new(p)), vec![], [0.0; 2])
    };
    let (black, red) = (plate(0.0), plate(1.0));
    let strokes =
        vec![stroke(PaintTool::Clone, [300.0, 100.0], [0.0; 4], [-250.0, 0.0]), stroke(PaintTool::Blur, [100.0, 100.0], [0.0; 4], [0.0; 2])];
    let rp = e.graph.add("Paint", NodeKind::RotoPaint { strokes }, vec![Some(black), Some(red)], [0.0; 2]);
    for level in [0, 1] {
        assert_eq!(red_at(&mut e, rp, level, 300, 100), 1.0);
        assert_eq!(red_at(&mut e, rp, level, 100, 100), 0.0);
    }
}
