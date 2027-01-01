//! Cost of the Flare, item by item: pool tiles and time, for a full-frame view and a
//! 100 % view, input alone then full Flare then Flare without veil / without auto intensity / without
//! star / without flare (veil only). Cache cleared between each measurement, pool large enough.
//! `flare_census scene.gcomp FlareNode`
use adam_core::{level_count, level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Engine, Graph, NodeKind, TileRef, NONE, RGBA};
use std::path::PathBuf;
use std::time::Instant;

fn view(e: &mut Engine, n: usize, level: u32, tiles: &[TileCoord]) -> Vec<TileRef> {
    let mut r = Vec::new();
    for _ in 0..400 {
        e.begin_frame();
        r = e.eval(n, RGBA, level, tiles);
        e.end_frame();
        if !e.dfilm_poll() && r.iter().all(|x| x[0] != NONE) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let _ = e.read_tiles_half(&r[..r.len().min(1)]);
    r
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(20000)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    e.resolve_reads();
    for s in 0..e.sources.len() {
        e.preload_source(s);
    }
    let fl = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == a[2]).expect("node");
    let inp = e.graph.get(fl).unwrap().inputs[0].expect("input");
    let orig = e.graph.get(fl).unwrap().kind.clone();
    let (w0, h0) = e.graph.size(fl, &e.sources);
    let top = level_count(w0, h0) - 1;
    // views: full frame (screen ≈ 2400 × 1300) and 100 % at the centre
    let fit = ((w0 as f32 / 2400.0).max(h0 as f32 / 1300.0)).log2().floor().max(0.0) as u32;
    let views = [("full frame", fit.min(top), false), ("50 %", 1u32.min(top), true), ("100 %", 0u32, true)];
    let variants: [(&str, fn(&mut adam_engine::FlareParams)); 6] = [
        ("full", |_| {}),
        ("without veil", |p| p.veil_enable = false),
        ("without auto intensity", |p| p.auto_amount = 0.0),
        ("without star (PSF)", |p| p.star_int = 0.0),
        ("veil only", |p| p.flare_enable = false),
        ("nothing (flare and veil off)", |p| {
            p.flare_enable = false;
            p.veil_enable = false
        }),
    ];
    for (vname, level, centre) in views {
        let (w, h) = level_size(w0, h0, level);
        let (gx, gy) = tile_grid(w, h);
        let tiles: Vec<TileCoord> = if centre {
            let (vw, vh) = (2400u32.min(w), 1300u32.min(h));
            let (x0, y0) = ((w - vw) / 2 / TILE, (h - vh) / 2 / TILE);
            let (x1, y1) = (((w + vw) / 2).div_ceil(TILE).min(gx), ((h + vh) / 2).div_ceil(TILE).min(gy));
            (y0..y1).flat_map(|ty| (x0..x1).map(move |tx| TileCoord { tx, ty })).collect()
        } else {
            (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect()
        };
        println!("== view {vname}: level {level}, {} tiles shown", tiles.len());
        // input alone
        e.clear_cache();
        let t = Instant::now();
        view(&mut e, inp, level, &tiles);
        let (base_slots, base_ms) = (e.used_slots(), t.elapsed().as_secs_f64() * 1000.0);
        println!("   input alone               : {base_slots:6} tiles  {base_ms:8.0} ms");
        for (name, f) in variants {
            let mut k = orig.clone();
            if let NodeKind::Flare(p) = &mut k {
                f(p);
            }
            e.graph.get_mut(fl).unwrap().kind = k;
            e.graph.rehash(&e.sources);
            // input already cached: only the Flare is measured
            e.clear_cache();
            view(&mut e, inp, level, &tiles);
            let s0 = e.used_slots();
            let t = Instant::now();
            view(&mut e, fl, level, &tiles);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            println!("   Flare {name:<24}: {:6} more tiles  {ms:8.0} ms", e.used_slots() - s0);
        }
        e.graph.get_mut(fl).unwrap().kind = orig.clone();
        e.graph.rehash(&e.sources);
    }
    Ok(())
}
