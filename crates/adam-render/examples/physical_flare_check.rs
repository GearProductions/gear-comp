//! Physical Flare node on a synthetic image: computes it and prints a few values and the timing.
//! `cargo run --release -p adam-render --example physical_flare_check`
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{PhysicalFlareParams, NodeKind, Source, RGBA};
use half::f16;

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    let (w, h) = (1024, 576);
    e.sources.push(Source::synthetic(w, h));
    let rd = e.graph.add("Read", NodeKind::read(e.sources.len() - 1, String::new()), vec![], [0.0, 0.0]);
    let lf = e.graph.add("lf", NodeKind::PhysicalFlare(Box::default()), vec![Some(rd)], [0.0, 0.0]);
    let _ = PhysicalFlareParams::default();
    e.graph.rehash(&e.sources);
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    for pass in 0..2 {
        let t0 = std::time::Instant::now();
        e.begin_frame();
        let refs = e.eval(lf, RGBA, 0, &tiles);
        e.end_frame();
        let words = e.read_tiles_half(&refs);
        let filled = words.iter().filter(|w| w.len() >= (TILE * TILE * 2) as usize).count();
        let v = words.first().and_then(|w| w.get(1000)).copied().unwrap_or(0);
        println!("pass {pass}: {:.0} ms, tiles {filled}/{}, example {}", t0.elapsed().as_secs_f64() * 1e3, tiles.len(), f16::from_bits(v as u16).to_f32());
    }
    Ok(())
}
