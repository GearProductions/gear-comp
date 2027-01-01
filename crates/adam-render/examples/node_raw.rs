//! Raw half-float tiles of one node, exact evaluation at level 0, to compare runs byte for byte.
//! `node_raw scene.gcomp NodeName out.bin [repeats]`: with repeats, the node is evaluated again
//! (cache cleared) in the same process and each pass is compared with the first.
use adam_core::{tile_grid, TileCoord};
use adam_engine::{Graph, RGBA};
use std::path::PathBuf;

fn pass(e: &mut adam_engine::Engine, n: usize, tiles: &[TileCoord]) -> anyhow::Result<Vec<u32>> {
    let mut all = Vec::new();
    for b in tiles.chunks(16) {
        e.begin_frame();
        let refs = e.eval(n, RGBA, 0, b);
        e.end_frame();
        anyhow::ensure!(!refs.iter().any(|r| r[0] == adam_engine::NONE) && e.stats.out_of_memory == 0, "out of memory");
        for words in e.read_tiles_half(&refs) {
            all.extend_from_slice(&words);
        }
    }
    Ok(all)
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    e.resolve_reads();
    let n = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == a[2]).expect("node");
    e.graph.rehash(&e.sources);
    e.exact = true;
    e.prepare_exact(n)?;
    let (w, h) = e.graph.size(n, &e.sources);
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let first = pass(&mut e, n, &tiles)?;
    std::fs::write(&a[3], bytemuck::cast_slice(&first))?;
    println!("{w}x{h}, {} tiles", tiles.len());
    let repeats: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
    for r in 0..repeats {
        e.clear_cache();
        let again = pass(&mut e, n, &tiles)?;
        let diff = first.iter().zip(&again).filter(|(x, y)| x != y).count();
        println!("pass {}: {diff} words differ of {}", r + 2, first.len());
    }
    Ok(())
}
