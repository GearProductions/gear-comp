//! Crazy values when the tile pool is full: zooms and pans like the viewer
//! on `Node`, with a small pool; at the first wrong view, each upstream node is
//! evaluated on the same tiles (the furthest upstream one that is wrong is the culprit).
//! `pool_repro scene.gcomp Node pool_MB`
use adam_core::{level_count, level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Engine, Graph, TileRef, NONE, RGBA};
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

fn wild(e: &mut Engine, r: &[TileRef]) -> usize {
    let t = TILE as usize;
    let mut n = 0;
    for w in e.read_tiles_half(r) {
        if w.len() < t * t * 2 {
            continue;
        }
        for v in &w {
            for h in [*v as u16, (*v >> 16) as u16] {
                let f = half::f16::from_bits(h).to_f32();
                if !f.is_finite() || f.abs() > 100.0 {
                    n += 1;
                }
            }
        }
    }
    n
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(a[3].parse()?)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    e.resolve_reads();
    for s in 0..e.sources.len() {
        e.preload_source(s);
    }
    let target = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == a[2]).expect("node");
    let (w0, h0) = e.graph.size(target, &e.sources);
    let top = level_count(w0, h0) - 1;
    let spots = [(0.5f32, 0.5f32), (0.3, 0.4), (0.7, 0.6), (0.2, 0.7), (0.8, 0.3), (0.45, 0.25)];
    let mut found = 0;
    for (k, &(cx, cy)) in spots.iter().cycle().take(30).enumerate() {
        for level in [3u32, 2, 1, 0, 1, 2] {
            let level = level.min(top);
            let (w, h) = level_size(w0, h0, level);
            let (gx, gy) = tile_grid(w, h);
            let (vw, vh) = (2400u32.min(w), 1300u32.min(h));
            let (px, py) = ((w as f32 * cx) as u32, (h as f32 * cy) as u32);
            let x0 = px.saturating_sub(vw / 2).min(w - vw) / TILE;
            let y0 = py.saturating_sub(vh / 2).min(h - vh) / TILE;
            let x1 = (px.saturating_sub(vw / 2).min(w - vw) + vw).div_ceil(TILE).min(gx);
            let y1 = (py.saturating_sub(vh / 2).min(h - vh) + vh).div_ceil(TILE).min(gy);
            let tiles: Vec<TileCoord> = (y0..y1).flat_map(|ty| (x0..x1).map(move |tx| TileCoord { tx, ty })).collect();
            let r = view(&mut e, target, level, &tiles);
            let nw = wild(&mut e, &r);
            println!("pass {k} level {level}: {} tiles, wild values {nw}, pool {}/{}, evictions {}", tiles.len(), e.used_slots(), e.slots, e.stats.evictions);
            if nw > 0 {
                // upstream nodes, from nearest to furthest
                let mut seen = vec![target];
                let mut i = 0;
                while i < seen.len() {
                    let n = seen[i];
                    for inp in e.graph.get(n).unwrap().inputs.clone().into_iter().flatten() {
                        if !seen.contains(&inp) {
                            seen.push(inp);
                        }
                    }
                    i += 1;
                }
                for &n in &seen {
                    let r = view(&mut e, n, level, &tiles);
                    let nw = wild(&mut e, &r);
                    let node = e.graph.get(n).unwrap();
                    let kind = format!("{:?}", node.kind);
                    println!("    {:<20} {:<22} wild values {nw}", node.name, kind.split(['(', ' ', '{']).next().unwrap_or(""));
                }
                found += 1;
                if found >= 2 {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}
