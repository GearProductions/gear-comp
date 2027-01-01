//! Do the proxies (level 1 built on the CPU) give exactly what the GPU computes
//! from full resolution? Compares each tile, levels 1 and 2, for several layers.
//! `cargo run --release -p adam-render --example proxy_check -- image.exr`
use adam_core::{level_size, tile_grid, TileCoord};
use adam_engine::{NodeKind, Source};
use std::path::Path;

fn tiles(engine: &mut adam_engine::Engine, layer: &str, level: u32) -> Vec<Vec<u32>> {
    let (w, h) = (engine.sources[0].width, engine.sources[0].height);
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    let coords: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    engine.begin_frame();
    let refs = engine.eval(0, layer, level, &coords);
    refs.into_iter().map(|r| engine.read_tile(r)).collect()
}

fn main() {
    let path = std::env::args().nth(1).expect("image.exr");
    // reference: GPU reduction only; then CPU pyramid; then sequence proxy + pyramid
    let mut engines = Vec::new();
    for (seq, pyr) in [(false, false), (false, true), (true, true)] {
        let (mut e, _, _) = adam_render::headless_engine(3000).unwrap();
        e.cpu_pyramid = pyr;
        let s = Source::open_exr(Path::new(&path), None).unwrap();
        s.set_seq(seq);
        e.sources.push(s);
        e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        engines.push(e);
    }
    let mut ok = true;
    for layer in ["rgba", "crypto_mat00", "P", "depth", "diffuse_direct"] {
        for level in [1u32, 2, 3, 4] {
            let ta = tiles(&mut engines[0], layer, level);
            let words: usize = ta.iter().map(|t| t.len()).sum();
            let mut line = format!("{layer:>16} level {level}: {} tiles, {words} words;", ta.len());
            for (k, name) in [(1usize, "pyramid"), (2, "proxy+pyramid")] {
                let tb = tiles(&mut engines[k], layer, level);
                let diff: usize = ta.iter().zip(&tb).map(|(x, y)| x.iter().zip(y).filter(|(p, q)| p != q).count()).sum();
                line += &format!(" {name}: {diff} different");
                ok &= diff == 0;
            }
            println!("{line}");
        }
    }
    println!("{}", if ok { "BIT-IDENTICAL" } else { "DIFFERENCES" });
}
