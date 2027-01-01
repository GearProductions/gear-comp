//! A RotoPaint stroke with a point far off the image (a scene edited by hand): the part on the
//! image is painted and the render ends. Past 2^24 pixels along a segment the dabs' walk no
//! longer moved on: the render never ended.

use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::kernel::KernelParams;
use adam_engine::vectorblur::vb_raw;
use adam_engine::{Engine, Lifetime, NodeKind, PaintStroke, PaintTool, Stroke, RGBA};
use std::time::Duration;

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

fn paint(points: Vec<[f32; 2]>) -> PaintStroke {
    PaintStroke {
        tool: PaintTool::Paint,
        stroke: Stroke { add: true, radius: 4.0, hardness: 1.0, opacity: 1.0, flow: 1.0, spacing: 0.25, points },
        color: [1.0, 1.0, 1.0, 1.0],
        offset: [0.0; 2],
        lifetime: Lifetime::All,
        effect: 0.0,
    }
}

/// On a black 300 x 100 plate: a stroke along y 30 from x 20 to x 30 000 000, and one along
/// y 70 from x -30 000 000 to x 280. Both lines show on the plate, the rest stays black, at full
/// and half resolution, within a minute. The minute starts once the renderer is up: beside many
/// other tests, starting it takes most of the time.
#[test]
fn a_far_point_paints_the_part_on_the_image() {
    let (tx, rx) = std::sync::mpsc::channel();
    let (up, started) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else {
            eprintln!("no renderer: test skipped");
            let _ = tx.send(None);
            return;
        };
        let _ = up.send(());
        let mut kp = KernelParams::with_source("// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(0.0, 0.0, 0.0, 1.0);\n}\n");
        (kp.width, kp.height) = (300, 100);
        let black = e.graph.add("Black", NodeKind::Kernel(Box::new(kp)), vec![None], [0.0, 0.0]);
        let strokes = vec![paint(vec![[20.0, 30.0], [3.0e7, 30.0]]), paint(vec![[-3.0e7, 70.0], [280.0, 70.0]])];
        let rp = e.graph.add("RotoPaint1", NodeKind::RotoPaint { strokes }, vec![Some(black), None], [0.0, 0.0]);
        let mut v = Vec::new();
        for level in [0, 1] {
            v.push((level, red_at(&mut e, rp, level, 150, 30), red_at(&mut e, rp, level, 150, 70), red_at(&mut e, rp, level, 150, 50), red_at(&mut e, rp, level, 10, 30)));
        }
        let _ = tx.send(Some(v));
    });
    // (an error here: the thread ended without a renderer, which `rx` tells)
    let _ = started.recv();
    let got = rx.recv_timeout(Duration::from_secs(60)).expect("the stroke with a far point never finished");
    let Some(got) = got else { return };
    for (level, on_a, on_b, between, before) in got {
        assert!(on_a > 0.99, "the first stroke on the image, level {level}: {on_a}");
        assert!(on_b > 0.99, "the second stroke on the image, level {level}: {on_b}");
        assert!(between < 0.01, "between the strokes, level {level}: {between}");
        assert!(before < 0.01, "before the first stroke's start, level {level}: {before}");
    }
}
