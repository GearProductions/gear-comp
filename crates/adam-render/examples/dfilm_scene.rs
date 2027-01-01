//! Digital Film in a real scene, like the viewer: each frame evaluates the visible tiles,
//! until the grain is ready; map of tiles with / without grain, time per frame.
//! `cargo run --release -p adam-render --example dfilm_scene -- source.exr graph.ron level [pool]`
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Graph, NodeKind, Source, NONE, RGBA};
use std::path::PathBuf;

fn hf(words: &[u32], w: usize, h: usize) -> f64 {
    let t = TILE as usize;
    let g = |x: usize, y: usize| half::f16::from_bits((words[(y * t + x) * 2] >> 16) as u16).to_f32() as f64;
    let (mut s, mut n) = (0.0f64, 0.0f64);
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let d = g(x, y) - 0.25 * (g(x - 1, y) + g(x + 1, y) + g(x, y - 1) + g(x, y + 1));
            s += d * d;
            n += 1.0;
        }
    }
    (s / n.max(1.0)).sqrt()
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let level: u32 = a[3].parse()?;
    let pool: u64 = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(6000);
    let (mut e, _, _) = adam_render::headless_engine(pool)?;
    e.sources.push(Source::open_exr(&PathBuf::from(&a[1]), adam_engine::DiskCache::from_env())?);
    e.graph = Graph::load(&PathBuf::from(&a[2]))?;
    for x in e.resolve_reads() {
        eprintln!("Read not found: {x}");
    }
    let dfs: Vec<usize> = e.graph.ids().filter(|&i| matches!(e.graph.get(i).map(|n| &n.kind), Some(NodeKind::DigitalFilm(_)))).collect();
    for &df in &dfs {
        let name = e.graph.get(df).unwrap().name.clone();
        let inp = e.graph.get(df).unwrap().inputs[0].unwrap();
        // viewed node (5th argument: its name), otherwise the Digital Film
        let view = a.get(5).and_then(|nm| e.graph.ids().find(|&i| e.graph.get(i).is_some_and(|x| &x.name == nm))).unwrap_or(df);
        if e.graph.get(df).unwrap().disabled {
            continue;
        }
        let (w0, h0) = e.graph.size(df, &e.sources);
        let (w, h) = level_size(w0, h0, level);
        let (gx, gy) = tile_grid(w, h);
        let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        println!("== {name}: {w0}×{h0}, level {level} ({w}×{h}, {} tiles)", tiles.len());
        let mut k = 0;
        loop {
            let t0 = std::time::Instant::now();
            e.begin_frame();
            let refs = e.eval(view, RGBA, level, &tiles);
            e.end_frame();
            let _ = e.read_tiles_half(&refs[..1]);
            let st = e.stats;
            let busy = e.dfilm_poll();
            println!("frame {k}: {:.0} ms, {} jobs, {} evictions, {} missing, pool {}/{}, grain being computed {busy}", t0.elapsed().as_secs_f64() * 1e3, st.jobs, st.evictions, st.out_of_memory, e.used_slots(), e.slots);
            k += 1;
            if !busy && k > 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        // one more frame (like the viewer redrawing) then the map
        e.begin_frame();
        let refs = e.eval(view, RGBA, level, &tiles);
        let ins = e.eval(inp, RGBA, level, &tiles);
        e.end_frame();
        let out = e.read_tiles_half(&refs);
        let inw = e.read_tiles_half(&ins);
        let mut map = String::new();
        for (i, t) in tiles.iter().enumerate() {
            let (tw, th) = ((w - t.tx * TILE).min(TILE) as usize, (h - t.ty * TILE).min(TILE) as usize);
            let c = if refs[i][0] == NONE {
                'X'
            } else {
                let r = hf(&out[i], tw, th) / hf(&inw[i], tw, th).max(1e-6);
                if r > 1.5 { '#' } else { '.' }
            };
            map.push(c);
            if t.tx == gx - 1 {
                map.push('\n');
            }
        }
        println!("grain (# = grain, . = none, X = missing):\n{map}");
    }
    Ok(())
}
