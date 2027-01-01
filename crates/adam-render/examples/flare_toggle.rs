//! Physical Flare: a scene's flare node computed on the card again and again, its ghosts turned
//! off and on between runs (a tester's card was lost doing that). `flare_toggle scene.gcomp [runs] [level]`
use adam_core::{level_size, tile_grid, TileCoord};
use adam_engine::{Graph, NodeKind, RGBA};
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let runs: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let level: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let (mut e, _, gpu) = adam_render::headless_engine(4000)?;
    println!("card: {gpu}");
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    e.resolve_reads();
    let lf = e.graph.ids().find(|&i| matches!(e.graph.get(i).map(|n| &n.kind), Some(NodeKind::PhysicalFlare(_)))).expect("flare node");
    let (w, h) = e.graph.size(lf, &e.sources);
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    println!("image {w} x {h}, level {level}: {lw} x {lh}");
    for k in 0..runs {
        let on = k % 2 == 1;
        if let Some(NodeKind::PhysicalFlare(p)) = e.graph.get_mut(lf).map(|n| &mut n.kind) {
            p.flare.enabled = on;
        }
        e.graph.rehash(&e.sources);
        let t0 = std::time::Instant::now();
        e.begin_frame();
        let refs = e.eval(lf, RGBA, level, &tiles);
        e.end_frame();
        let words = e.read_tiles_half(&refs);
        let px = words.iter().map(|w| w.len()).sum::<usize>();
        println!("run {k}: ghosts {}, {:.0} ms, {px} words", if on { "on" } else { "off" }, t0.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}
