//! A node of a scene computed at a reduced level, like the viewer (diagnostics):
//! `graph_level source.exr scene.ron NODE [LAYER]` → for levels 0 to 3, mean and maximum
//! of each channel.
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Graph, NONE, RGBA};
use std::path::{Path, PathBuf};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(8000)?;
    e.read_file(Path::new(&a[1]))?;
    e.graph = Graph::load(&PathBuf::from(&a[2]))?;
    for err in e.resolve_reads() {
        eprintln!("{err}");
    }
    let layer = a.get(4).cloned().unwrap_or(RGBA.to_string());
    let node = e.graph.ids().find(|&i| e.graph.get(i).is_some_and(|n| n.name == a[3])).expect("node");
    for level in 0..4u32 {
        let (w0, h0) = e.graph.size(node, &e.sources);
        let (w, h) = level_size(w0, h0, level);
        let (gx, gy) = tile_grid(w, h);
        let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let (mut sum, mut mx, mut n) = ([0f64; 4], [f32::MIN; 4], 0usize);
        let t = TILE as usize;
        for band in tiles.chunks(16) {
            e.begin_frame();
            let refs = e.eval(node, &layer, level, band);
            e.end_frame();
            let ok: Vec<_> = band.iter().zip(refs).filter(|(_, r)| r[0] != NONE).collect();
            let float = ok.first().is_some_and(|(_, r)| r[1] != NONE);
            let words = e.read_tiles_half(&ok.iter().map(|x| [x.1[0], NONE]).collect::<Vec<_>>());
            for ((tc, _), words) in ok.iter().zip(words) {
                let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
                for py in 0..(h as usize - y0).min(t) {
                    for px in 0..(w as usize - x0).min(t) {
                        let i = (py * t + px) * 2;
                        let v: [f32; 4] = if float {
                            [f32::from_bits(words[i]), f32::from_bits(words[i + 1]), 0.0, 0.0]
                        } else {
                            let f = |b: u32| half::f16::from_bits(b as u16).to_f32();
                            [f(words[i]), f(words[i] >> 16), f(words[i + 1]), f(words[i + 1] >> 16)]
                        };
                        for c in 0..4 {
                            sum[c] += v[c] as f64;
                            mx[c] = mx[c].max(v[c]);
                        }
                        n += 1;
                    }
                }
            }
        }
        let mean: Vec<String> = sum.iter().map(|s| format!("{:.4}", s / n.max(1) as f64)).collect();
        println!("level {level} ({w}×{h}): mean {mean:?}, max {mx:?}");
    }
    Ok(())
}
