//! Exact export of one tile: where does it break? `export_debug scene.gcomp Node`
use adam_core::TileCoord;
use adam_engine::{Graph, NONE, RGBA};
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(14000)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    e.resolve_reads();
    for s in 0..e.sources.len() {
        e.preload_source(s);
    }
    let n = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == a[2]).expect("node");
    e.exact = true;
    let t = std::time::Instant::now();
    let r = e.prepare_exact(n);
    println!("prepare_exact: {:?} in {:.1} s, oom {}", r.as_ref().err().map(|x| x.to_string()), t.elapsed().as_secs_f64(), e.stats.out_of_memory);
    // chain: each upstream node, one tile
    let ids: Vec<usize> = e.graph.ids().collect();
    for i in ids {
        let name = e.graph.get(i).unwrap().name.clone();
        e.begin_frame();
        let r = e.eval(i, RGBA, 0, &[TileCoord { tx: 20, ty: 15 }]);
        e.end_frame();
        let oom = e.stats.out_of_memory;
        if r[0][0] == NONE || oom > 0 {
            println!("{name:40}: missing {} oom {oom}", r[0][0] == NONE);
            e.discard_frame();
        }
    }
    // like the export: bands of 64 tiles from (0, 0)
    let (w, h) = e.graph.size(n, &e.sources);
    let (gx, gy) = adam_core::tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    for band in [64usize, 8, 1] {
        e.begin_frame();
        let r = e.eval(n, RGBA, 0, &tiles[..band]);
        e.end_frame();
        println!("band {band}: missing {} oom {}", r.iter().filter(|x| x[0] == NONE).count(), e.stats.out_of_memory);
        e.discard_frame();
    }
    println!("done");
    Ok(())
}
