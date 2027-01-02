//! DiskCache: the frame below a heavy tree computed live, against the same frame read back from
//! its file (decompression and upload included), at full resolution and as the window's ½ view
//! reduced from it. Each time ends when the image is on the card (one tile read back waits for
//! the card's work). Medians of 5 runs.
//! `cargo run --release -p adam-render --example disk_cache_bench [-- width height]`
//! The folder is a temporary one (GEAR_COMP_NODE_CACHE), removed at the end.

use adam_core::{level_size, tile_grid, TileCoord};
use adam_engine::{Engine, GlowParams, MedianParams, NodeKind, SharpenParams, RGBA};
use std::time::Instant;

fn tiles(e: &Engine, n: usize, level: u32) -> Vec<TileCoord> {
    let (w, h) = e.graph.size(n, &e.sources);
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect()
}

/// One frame of `n` at `level`, from nothing in video memory nor in the node's RAM, until the
/// card has finished it: seconds.
fn once(e: &mut Engine, n: usize, level: u32, exact: bool) -> f64 {
    let t = tiles(e, n, level);
    e.clear_cache();
    e.node_cache_forget();
    let t0 = Instant::now();
    e.exact = exact;
    e.begin_frame();
    let refs = e.eval(n, RGBA, level, &t);
    e.end_frame();
    let _ = e.read_tiles_half(&refs[refs.len() - 1..]);
    e.exact = false;
    t0.elapsed().as_secs_f64()
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() -> anyhow::Result<()> {
    let args: Vec<u32> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let (w, h) = (args.first().copied().unwrap_or(3840), args.get(1).copied().unwrap_or(2160));
    let dir = std::env::temp_dir().join(format!("adam_disk_cache_bench_{}", std::process::id()));
    std::env::set_var("GEAR_COMP_NODE_CACHE", &dir);
    let (mut e, _, gpu) = adam_render::headless_engine(8000)?;
    // a deep tree: a fractal noise, median, glow, sharpen, median, wide blur, twice
    let c = e.graph.add(
        "Constant",
        NodeKind::Constant(Box::new(adam_engine::ConstantParams { width: w, height: h, color: [0.2, 0.3, 0.4, 1.0] })),
        vec![],
        [0.0, 0.0],
    );
    let noise = adam_engine::NoiseParams { octaves: 10.0, scale: 400.0, ..Default::default() };
    let mut last = e.graph.add("Noise", NodeKind::Noise(Box::new(noise)), vec![Some(c), None], [0.0, 0.0]);
    for k in 0..2 {
        let m = e.graph.add(
            &format!("Median{k}a"),
            NodeKind::Median(Box::new(MedianParams { size: 3.0, ..Default::default() })),
            vec![Some(last), None],
            [0.0, 0.0],
        );
        let g = e.graph.add(
            &format!("Glow{k}"),
            NodeKind::Glow(Box::new(GlowParams { threshold: 0.3, size: 400.0, ..Default::default() })),
            vec![Some(m), None],
            [0.0, 0.0],
        );
        let s = e.graph.add(
            &format!("Sharpen{k}"),
            NodeKind::Sharpen(Box::new(SharpenParams { size: 30.0, ..Default::default() })),
            vec![Some(g), None],
            [0.0, 0.0],
        );
        let m2 = e.graph.add(
            &format!("Median{k}b"),
            NodeKind::Median(Box::new(MedianParams { size: 3.0, ..Default::default() })),
            vec![Some(s), None],
            [0.0, 0.0],
        );
        last = e.graph.add(&format!("Blur{k}"), NodeKind::Blur, vec![Some(m2)], [0.0, 0.0]);
        if let Some(n) = e.graph.get_mut(last) {
            n.params[0] = 60.0;
        }
    }
    let dc = e.graph.add("DiskCache1", NodeKind::DiskCache(Box::default()), vec![Some(last)], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let set_bypass = |e: &mut Engine, on: bool| {
        if let Some(NodeKind::DiskCache(dp)) = e.graph.get_mut(dc).map(|n| &mut n.kind) {
            dp.bypass = on;
        }
    };
    println!("{gpu}; {w} × {h}, {} tiles", tiles(&e, dc, 0).len());
    // pipelines compiled before measuring
    set_bypass(&mut e, true);
    once(&mut e, dc, 0, true);
    let live: Vec<f64> = (0..5).map(|_| once(&mut e, dc, 0, true)).collect();
    let live_half: Vec<f64> = (0..5).map(|_| once(&mut e, dc, 1, false)).collect();
    set_bypass(&mut e, false);
    e.clear_cache();
    let t0 = Instant::now();
    e.node_cache_fill(dc).map_err(anyhow::Error::msg)?;
    let fill = t0.elapsed().as_secs_f64();
    let file = std::fs::read_dir(&dir)?
        .flatten()
        .map(|f| f.path())
        .find(|p| p.extension().is_some_and(|x| x == adam_engine::node_cache::EXT))
        .ok_or_else(|| anyhow::anyhow!("no file"))?;
    let bytes = std::fs::metadata(&file)?.len();
    let read: Vec<f64> = (0..5).map(|_| once(&mut e, dc, 0, true)).collect();
    let read_half: Vec<f64> = (0..5).map(|_| once(&mut e, dc, 1, false)).collect();
    // the ½ view's own file, as the window writes it once it has shown that view twice
    std::fs::remove_file(&file)?;
    e.node_cache_forget();
    for _ in 0..2 {
        let t = tiles(&e, dc, 1);
        e.clear_cache();
        e.begin_frame();
        let _ = e.eval(dc, RGBA, 1, &t);
        e.end_frame();
    }
    e.node_cache_flush();
    let own_half: Vec<f64> = (0..5).map(|_| once(&mut e, dc, 1, false)).collect();
    let raw = (w as u64 * h as u64 * 8) as f64;
    let ms = |s: f64| s * 1e3;
    println!("file {:.1} MB ({:.0} % of the {:.1} MB of half rgba)", bytes as f64 / 1e6, 100.0 * bytes as f64 / raw, raw / 1e6);
    println!("full resolution: live {:.1} ms, from the file {:.1} ms ({:.1}x)", ms(median(&live)), ms(median(&read)), median(&live) / median(&read));
    println!(
        "½ view: live {:.1} ms, from the full-resolution file reduced {:.1} ms ({:.1}x)",
        ms(median(&live_half)),
        ms(median(&read_half)),
        median(&live_half) / median(&read_half)
    );
    println!("½ view from its own file: {:.1} ms ({:.1}x)", ms(median(&own_half)), median(&live_half) / median(&own_half));
    println!("first time (computed, read back, compressed, written): {:.1} ms", ms(fill));
    // (the full-resolution file again, for its read alone)
    e.node_cache_fill(dc).map_err(anyhow::Error::msg)?;
    let t0 = Instant::now();
    let b = std::fs::read(&file)?;
    let t_read = t0.elapsed().as_secs_f64();
    let key: [u8; 32] = {
        // the key is inside the file, after the magic and version
        b[8..40].try_into()?
    };
    let t0 = Instant::now();
    let ok = adam_engine::node_cache::decode(&b, &key).is_some();
    println!(
        "of which: file read {:.1} ms (system cache warm), checked and decompressed {:.1} ms ({ok})",
        ms(t_read),
        ms(t0.elapsed().as_secs_f64())
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
