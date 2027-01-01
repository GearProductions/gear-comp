//! Grain node stripes when zoomed: a Grain node placed on `Node`, successive zooms like the
//! viewer (without clearing the cache), then each displayed tile compared with a fresh recompute.
//! `grain_repro scene.gcomp Node`
use adam_core::{level_count, level_size, tile_grid, TileCoord, TILE};
use adam_engine::dfilm::DigitalFilmParams;
use adam_engine::{Engine, Graph, NodeKind, TileRef, NONE, RGBA};
use std::path::PathBuf;

fn view(e: &mut Engine, n: usize, level: u32, tiles: &[TileCoord]) -> Vec<TileRef> {
    let mut r = Vec::new();
    for _ in 0..200 {
        e.begin_frame();
        r = e.eval(n, RGBA, level, tiles);
        e.end_frame();
        if !e.dfilm_poll() && r.iter().all(|x| x[0] != NONE) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    r
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(14000)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    e.resolve_reads();
    for s in 0..e.sources.len() {
        e.preload_source(s);
    }
    let base = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == a[2]).expect("node");
    let g = e.graph.add("GrainTest", NodeKind::DigitalFilm(Box::new(DigitalFilmParams::grain_node())), vec![Some(base)], [0.0, 0.0]);
    let (w0, h0) = e.graph.size(g, &e.sources);
    let top = level_count(w0, h0) - 1;
    let seq: Vec<u32> = [4u32, 3, 2, 1, 0, 1, 2, 3, 4].iter().map(|l| (*l).min(top)).collect();
    for level in seq {
        let (w, h) = level_size(w0, h0, level);
        let (gx, gy) = tile_grid(w, h);
        let (vw, vh) = (1800u32.min(w), 1000u32.min(h));
        let (x0, y0) = ((w - vw) / 2 / TILE, (h - vh) / 2 / TILE);
        let (x1, y1) = (((w + vw) / 2).div_ceil(TILE).min(gx), ((h + vh) / 2).div_ceil(TILE).min(gy));
        let tiles: Vec<TileCoord> = (y0..y1).flat_map(|ty| (x0..x1).map(move |tx| TileCoord { tx, ty })).collect();
        let shown = view(&mut e, g, level, &tiles);
        let a_words = e.read_tiles_half(&shown);
        // stripes: difference between neighbouring rows / between neighbouring columns (green), over all tiles
        let t = TILE as usize;
        let (mut dy, mut dx, mut cnt) = (0f64, 0f64, 0f64);
        let px = |w: &Vec<u32>, x: usize, y: usize| half::f16::from_bits((w[(y * t + x) * 2] >> 16) as u16).to_f32() as f64;
        for wds in &a_words {
            if wds.is_empty() {
                continue;
            }
            for y in 0..t - 1 {
                for x in 0..t - 1 {
                    let v = px(wds, x, y);
                    dy += (px(wds, x, y + 1) - v).abs();
                    dx += (px(wds, x + 1, y) - v).abs();
                    cnt += 1.0;
                }
            }
        }
        // fresh recompute: the same tiles must be identical
        e.clear_cache();
        let fresh = view(&mut e, g, level, &tiles);
        let b_words = e.read_tiles_half(&fresh);
        let bad = a_words.iter().zip(&b_words).filter(|(x, y)| x != y).count();
        println!(
            "level {level}: {} tiles, rows/columns {:.2} (stripes if ≫ 1), tiles that differ from the fresh recompute: {bad}",
            tiles.len(),
            dy / dx.max(1e-9)
        );
        let _ = cnt;
    }
    Ok(())
}
