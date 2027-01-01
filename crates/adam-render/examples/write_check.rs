//! Export of a scene's Write into another folder (the scene's own output untouched), with the
//! engine's traces. `write_check scene.gcomp WriteName out_dir [ocio_config] [viewer]`
//! `viewer`: like Gear Comp, the viewer computes the Write's input at full resolution between two
//! export batches (budget 50 ms each).
use adam_core::{tile_grid, TileCoord};
use adam_engine::{Graph, NodeKind, RGBA};
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(14000)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    e.resolve_reads();
    let n = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == a[2]).expect("node");
    if let Some(NodeKind::Write { path, .. }) = e.graph.get_mut(n).map(|n| &mut n.kind) {
        *path = format!("{}/out", a[3]);
    }
    e.graph.rehash(&e.sources);
    let ocio = a.get(4).map(String::as_str);
    let t = std::time::Instant::now();
    let st = if a.get(5).map(String::as_str) == Some("viewer") {
        let inp = e.graph.get(n).and_then(|x| x.inputs.first().copied().flatten()).expect("input");
        let (w, h) = e.graph.size(inp, &e.sources);
        let (gx, gy) = tile_grid(w, h);
        let all: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let mut task = adam_render::RenderTask::new(&mut e, n, 1)?;
        let mut k = 0;
        while !task.eval_done() {
            task.step(&mut e, Some(std::time::Duration::from_millis(50)))?;
            // the viewer: a window of tiles at full resolution, moving over the image
            let win: Vec<TileCoord> = all.iter().cycle().skip(k * 16).take(48).copied().collect();
            k += 1;
            e.begin_frame();
            let _ = e.eval(inp, RGBA, 0, &win);
            e.end_frame();
        }
        task.finish(&mut e, ocio)?
    } else {
        adam_render::render_write(&mut e, n, ocio, 1)?
    };
    println!("written in {:.1} s: {:?}", t.elapsed().as_secs_f64(), st);
    Ok(())
}
