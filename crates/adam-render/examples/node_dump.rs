//! A node computed over the whole image in bands of 64 tiles like the export (exact) or at the
//! given level like the viewer, subsampled 1 pixel every `step`, chosen channel → .pgm
//! `node_dump scene.gcomp NAME (exact|level) channel(0-3) out.pgm [step]`
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Graph, RGBA};
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(14000)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    e.resolve_reads();
    let n = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == a[2]).expect("node");
    let exact = a[3] == "exact";
    let level: u32 = if exact { 0 } else { a[3].parse()? };
    let ch: usize = a[4].parse()?;
    let step: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(16) >> level;
    let (w0, h0) = e.graph.size(n, &e.sources);
    let (w, h) = level_size(w0, h0, level);
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    if exact {
        e.exact = true;
        e.prepare_exact(n)?;
    }
    let (ow, oh) = (w as usize / step, h as usize / step);
    let mut img = vec![0u8; ow * oh];
    let t = TILE as usize;
    let mut band = 64;
    let mut next = 0;
    let mut stats = (0usize, 0usize);
    while next < tiles.len() {
        let b = &tiles[next..(next + band).min(tiles.len())];
        e.begin_frame();
        let refs = e.eval(n, RGBA, level, b);
        e.end_frame();
        if refs.iter().any(|r| r[0] == adam_engine::NONE) || e.stats.out_of_memory > 0 {
            e.clear_cache();
            band = (band / 2).max(1);
            stats.1 += 1;
            continue;
        }
        let data = e.read_tiles_half(&refs);
        for (tc, words) in b.iter().zip(&data) {
            for py in 0..t {
                for px in 0..t {
                    let (x, y) = (tc.tx as usize * t + px, tc.ty as usize * t + py);
                    if x % step != 0 || y % step != 0 || x / step >= ow || y / step >= oh {
                        continue;
                    }
                    let i = (py * t + px) * 2 + ch / 2;
                    let v = half::f16::from_bits((words[i] >> (16 * (ch % 2))) as u16).to_f32();
                    img[(y / step) * ow + x / step] = (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                }
            }
        }
        stats.0 += 1;
        next += b.len();
    }
    let mut out = format!("P5\n{ow} {oh}\n255\n").into_bytes();
    out.extend_from_slice(&img);
    std::fs::write(&a[5], out)?;
    println!("{} bands, {} retries; {} written", stats.0, stats.1, a[5]);
    Ok(())
}
