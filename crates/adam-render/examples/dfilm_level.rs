//! Digital Film in reduced view: all tiles have their grain, compute time, and difference
//! from the reduced full resolution (averaged exact export).
//! `cargo run --release -p adam-render --example dfilm_level -- image.exr level`
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{dfilm, Engine, NodeKind, NONE, RGBA};
use std::path::Path;

fn grab(e: &mut Engine, node: usize, level: u32) -> (Vec<f32>, u32, u32, u32) {
    let (w0, h0) = e.graph.size(node, &e.sources);
    let (w, h) = level_size(w0, h0, level);
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let mut img = vec![0f32; (w * h * 4) as usize];
    let t = TILE as usize;
    let mut missing = 0;
    let chunk = if level == 0 { 16 } else { tiles.len() };
    for band in tiles.chunks(chunk) {
        e.begin_frame();
        let refs = e.eval(node, RGBA, level, band);
        e.end_frame();
        missing += refs.iter().filter(|r| r[0] == NONE).count() as u32 + e.stats.out_of_memory;
        let ok: Vec<_> = band.iter().zip(refs).filter(|(_, r)| r[0] != NONE).collect();
        let words = e.read_tiles_half(&ok.iter().map(|x| x.1).collect::<Vec<_>>());
        for ((tc, _), words) in ok.iter().zip(words) {
            let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
            for py in 0..(h as usize - y0).min(t) {
                for px in 0..(w as usize - x0).min(t) {
                    let i = (py * t + px) * 2;
                    let o = ((y0 + py) * w as usize + x0 + px) * 4;
                    for (k, s) in [(0, 0), (1, 16)] {
                        img[o + k] = half::f16::from_bits((words[i] >> s) as u16).to_f32();
                        img[o + 2 + k] = half::f16::from_bits((words[i + 1] >> s) as u16).to_f32();
                    }
                }
            }
        }
    }
    (img, w, h, missing)
}

/// Standard deviation of fine detail (pixel minus 3 × 3 mean) of green, per band of 8 in y.
fn grain_bands(img: &[f32], w: u32, h: u32) -> Vec<f32> {
    let (w, h) = (w as usize, h as usize);
    let g = |x: usize, y: usize| img[(y * w + x) * 4 + 1];
    (0..8)
        .map(|b| {
            let (mut s, mut n) = (0f64, 0f64);
            for y in (1 + b * h / 8)..((b + 1) * h / 8).min(h - 1) {
                for x in 1..w - 1 {
                    let m: f32 = (0..9).map(|k| g(x + k % 3 - 1, y + k / 3 - 1)).sum::<f32>() / 9.0;
                    let d = (g(x, y) - m) as f64;
                    s += d * d;
                    n += 1.0;
                }
            }
            (s / n.max(1.0)).sqrt() as f32
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let level: u32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(2);
    let (mut e, _, _) = adam_render::headless_engine(8000).unwrap();
    let (src, keep) = e.read_file(Path::new(&a[1])).unwrap();
    let rd = e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    let df = e.graph.add("DigitalFilm", NodeKind::DigitalFilm(Box::default()), vec![Some(rd)], [0.0, 0.0]);
    let _ = dfilm::DigitalFilmParams::default();
    // reduced view, grain computed separately
    let t0 = std::time::Instant::now();
    let _ = grab(&mut e, df, level);
    while e.dfilm_poll() {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    println!("noise ready in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let t0 = std::time::Instant::now();
    let (v, w, h, miss) = grab(&mut e, df, level);
    println!("level {level} ({w}×{h}): {:.0} ms, {miss} tiles missing", t0.elapsed().as_secs_f64() * 1e3);
    // exact full resolution, reduced by averaging
    e.exact = true;
    let t0 = std::time::Instant::now();
    let (f, w0, h0, miss0) = grab(&mut e, df, 0);
    println!("level 0 ({w0}×{h0}): {:.0} ms, {miss0} missing", t0.elapsed().as_secs_f64() * 1e3);
    let d = 1usize << level;
    let mut r = vec![0f32; (w * h * 4) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            for c in 0..4 {
                let (mut s, mut n) = (0f32, 0f32);
                for yy in y * d..((y + 1) * d).min(h0 as usize) {
                    for xx in x * d..((x + 1) * d).min(w0 as usize) {
                        s += f[(yy * w0 as usize + xx) * 4 + c];
                        n += 1.0;
                    }
                }
                r[(y * w as usize + x) * 4 + c] = s / n;
            }
        }
    }
    let n = (w * h) as usize;
    let mad: f64 = (0..n).map(|i| (0..3).map(|c| (v[i * 4 + c] - r[i * 4 + c]).abs() as f64).sum::<f64>() / 3.0).sum::<f64>() / n as f64;
    let mean = |x: &[f32]| (0..n).map(|i| x[i * 4 + 1] as f64).sum::<f64>() / n as f64;
    println!("mean difference {mad:.5}, mean G view {:.5} / ref {:.5}", mean(&v), mean(&r));
    println!("fine detail view: {:?}", grain_bands(&v, w, h));
    println!("fine detail ref:  {:?}", grain_bands(&r, w, h));
}
