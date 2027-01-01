//! Layers freed then re-read: bit-identical pixels? (levels 0, 1 and 3)
//! `cargo run --release -p adam-render --example ram_trim_check -- scene.gcomp`
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Graph, RGBA};
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(14000)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    e.resolve_reads();
    for i in 0..e.sources.len() {
        e.preload_source(i);
    }
    let v = e.graph.viewed().expect("viewed node");
    let (w0, h0) = e.graph.size(v, &e.sources);
    let mut ok = true;
    for lvl in [3u32, 1] {
        let (w, h) = level_size(w0, h0, lvl);
        let (gx, gy) = tile_grid(w, h);
        let (vw, vh) = if lvl == 0 { (4.min(gx), 3.min(gy)) } else { (2560u32.div_ceil(TILE).min(gx), 1440u32.div_ceil(TILE).min(gy)) };
        let (x0, y0) = ((gx - vw) / 2, (gy - vh) / 2);
        let tiles: Vec<TileCoord> = (y0..y0 + vh).flat_map(|ty| (x0..x0 + vw).map(move |tx| TileCoord { tx, ty })).collect();
        let mut run = |e: &mut adam_engine::Engine| {
            e.begin_frame();
            let r = e.eval(v, RGBA, lvl, &tiles);
            e.end_frame();
            e.read_tiles_half(&r)
        };
        let _ = run(&mut e);
        std::thread::sleep(std::time::Duration::from_secs(3));
        e.dfilm_poll();
        e.clear_cache();
        let before = run(&mut e);
        e.clear_cache();
        let control = run(&mut e);
        let cdiff = before.iter().zip(&control).filter(|(x, y)| x != y).count();
        let cempty = before.iter().filter(|d| d.is_empty()).count();
        println!("level {lvl} control (nothing freed): {cdiff} tiles differ, {cempty} empty");
        let (f0, r0) = e.source_ram_bytes();
        e.begin_frame();
        e.end_frame();
        let freed = e.trim_ram(u64::MAX);
        let (f1, r1) = e.source_ram_bytes();
        // re-read then pyramids prepared in advance (like the loading screen)
        for i in 0..e.sources.len() {
            e.preload_source(i);
            let l = e.preload_layers(i);
            e.sources[i].build_pyramids(&l);
        }
        e.clear_cache();
        let after = run(&mut e);
        let diff = before.iter().zip(&after).filter(|(x, y)| x != y).count();
        let empty = after.iter().filter(|d| d.is_empty()).count();
        ok &= diff == 0 && empty == 0;
        println!(
            "level {lvl}: {} tiles, layers {} MB → {} MB ({} MB freed), read again: {} tiles differ, {} empty",
            tiles.len(),
            (f0 + r0) >> 20,
            (f1 + r1) >> 20,
            freed >> 20,
            diff,
            empty
        );
    }
    // full resolution: each layer of each Read, freed then re-read
    let reads: Vec<usize> = e.graph.ids().filter(|&i| matches!(e.graph.get(i).map(|n| &n.kind), Some(adam_engine::NodeKind::Read { .. }))).collect();
    let tiles: Vec<TileCoord> = (10..14).flat_map(|ty| (16..22).map(move |tx| TileCoord { tx, ty })).collect();
    let (mut n, mut bad) = (0, 0);
    for &r in &reads {
        for layer in e.graph.layers(r, &e.sources).into_iter().map(|l| l.name) {
            let mut run = |e: &mut adam_engine::Engine| {
                e.clear_cache();
                e.begin_frame();
                let x = e.eval(r, &layer, 0, &tiles);
                e.end_frame();
                e.read_tiles_half(&x)
            };
            let before = run(&mut e);
            e.begin_frame();
            e.end_frame();
            e.trim_ram(u64::MAX);
            let after = run(&mut e);
            n += 1;
            if before != after || before.iter().any(|d| d.is_empty()) {
                bad += 1;
                println!("   {layer}: different or empty");
            }
        }
    }
    println!("level 0: {n} layers freed then read again, {bad} differ");
    ok &= bad == 0 && n > 0;
    println!("{}", if ok { "LAYERS FREED THEN READ AGAIN: BIT-IDENTICAL" } else { "DIFFERENCES" });
    Ok(())
}
