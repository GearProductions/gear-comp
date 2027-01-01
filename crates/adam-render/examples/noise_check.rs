//! Noise node, for each type: (1) mean of one octave (kernel's nz_mean constants);
//! (2) viewer against export: full resolution reduced by averaging to level 3, against direct
//! computation at level 3 (mean and difference); (3) time for a 2048² image.
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Engine, NodeKind, NoiseParams, NOISE_TYPES, RGBA};
use std::time::Instant;

fn grab(e: &mut Engine, node: usize, level: u32) -> (Vec<f32>, usize, usize, f64) {
    let (w0, h0) = e.graph.size(node, &e.sources);
    let (w, h) = level_size(w0, h0, level);
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let t0 = Instant::now();
    e.begin_frame();
    let refs = e.eval(node, RGBA, level, &tiles);
    e.end_frame();
    let words = e.read_tiles_half(&refs);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (w, h) = (w as usize, h as usize);
    let t = TILE as usize;
    let mut img = vec![0f32; w * h];
    for (tc, wd) in tiles.iter().zip(words) {
        let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
        for py in 0..(h - y0).min(t) {
            for px in 0..(w - x0).min(t) {
                img[(y0 + py) * w + x0 + px] = half::f16::from_bits(wd[(py * t + px) * 2] as u16).to_f32();
            }
        }
    }
    (img, w, h, ms)
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    e.sources.push(adam_engine::Source::synthetic(2048, 2048));
    e.graph.add("Synth", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    println!("type                    mean 1 octave | level 3: reduced export / viewer (mean), RMS difference | ms 2048²");
    for (k, name) in NOISE_TYPES.iter().enumerate() {
        // (1) one octave, contrast −50 %: nothing is clipped; mean of the base value
        let one = NoiseParams { kind: k as u32, octaves: 1.0, scale: 16.0, contrast: -0.5, ..Default::default() };
        let n1 = e.graph.add("n1", NodeKind::Noise(Box::new(one)), vec![None, None], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        let (img, _, _, _) = grab(&mut e, n1, 0);
        let mean1 = (img.iter().map(|&v| v as f64).sum::<f64>() / img.len() as f64 - 0.5) * 2.0 + 0.5;
        e.graph.remove(n1);
        // (2) five octaves: export (reduced level 0) against viewer (level 3)
        let five = NoiseParams { kind: k as u32, scale: 60.0, ..Default::default() };
        let n5 = e.graph.add("n5", NodeKind::Noise(Box::new(five)), vec![None, None], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        e.clear_cache();
        let (full, w, _, ms) = grab(&mut e, n5, 0);
        let mut line = String::new();
        for lv in [1u32, 2, 3] {
        let f = 1usize << lv;
        let (view, vw, vh, _) = grab(&mut e, n5, lv);
        let mut red = vec![0f64; vw * vh];
        for y in 0..vh {
            for x in 0..vw {
                let mut s = 0.0;
                for dy in 0..f {
                    for dx in 0..f {
                        s += full[(y * f + dy) * w + x * f + dx] as f64;
                    }
                }
                red[y * vw + x] = s / (f * f) as f64;
            }
        }
        let n = red.len() as f64;
        let (mr, mv) = (red.iter().sum::<f64>() / n, view.iter().map(|&v| v as f64).sum::<f64>() / n);
        let rms = (red.iter().zip(&view).map(|(a, b)| (a - *b as f64).powi(2)).sum::<f64>() / n).sqrt();
        line += &format!(" | n{lv} {:+5.1} %", (mv / mr.max(1e-9) - 1.0) * 100.0);
        let _ = rms;
        }
        println!("{name:<24}{mean1:>8.4} {line} | {ms:4.0} ms");
        e.graph.remove(n5);
    }
    Ok(())
}
