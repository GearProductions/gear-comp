//! Grain node: grain off = unchanged image (viewer view); grain on = the
//! grain of the same film stock in Digital Film (film stock and other modules off).
//! `cargo run --release -p adam-render --example grain_check -- chart.exr`
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{dfilm::DigitalFilmParams, Engine, NodeKind, RGBA};
use std::path::Path;

fn grab(e: &mut Engine, node: usize, w: u32, h: u32) -> Vec<f32> {
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let mut img = vec![0f32; (w * h * 4) as usize];
    let t = TILE as usize;
    // the grain is prepared in the background: retry until it is ready
    for _ in 0..200 {
        e.begin_frame();
        let refs = e.eval(node, RGBA, 0, &tiles);
        e.end_frame();
        let pending = e.dfilm_poll();
        for (tc, words) in tiles.iter().zip(e.read_tiles_half(&refs)) {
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
        if !pending {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    img
}

fn main() -> anyhow::Result<()> {
    let inp = std::env::args().nth(1).unwrap();
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    let (src, keep) = e.read_file(Path::new(&inp))?;
    let rd = e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    let (w, h) = e.graph.size(rd, &e.sources);
    e.exact = true;
    let base = grab(&mut e, rd, w, h);
    // grain off: image unchanged?
    let mut gp = DigitalFilmParams::grain_node();
    gp.grain.enabled = false;
    let g0 = e.graph.add("Grain", NodeKind::DigitalFilm(Box::new(gp)), vec![Some(rd)], [0.0, 0.0]);
    let a = grab(&mut e, g0, w, h);
    let d = a.iter().zip(&base).map(|(x, y)| (x - y).abs() / y.abs().max(1.0)).fold(0f32, f32::max);
    println!("grain off: max difference {d:.5} (relative, scene values)");
    // what the viewer shows: the default display view, as 8-bit codes
    let cfg = adam_ocio::find_config(None).unwrap();
    let (disp, view) = adam_ocio::default_display_view(&cfg).unwrap();
    let (mut va, mut vb) = (a.clone(), base.clone());
    adam_ocio::transform_display(&cfg, &disp, &view, false, &mut va)?;
    adam_ocio::transform_display(&cfg, &disp, &view, false, &mut vb)?;
    let diffs: Vec<f32> = va.chunks_exact(4).zip(vb.chunks_exact(4)).flat_map(|(p, q)| (0..3).map(move |c| (p[c].clamp(0.0, 1.0) - q[c].clamp(0.0, 1.0)).abs() * 255.0)).collect();
    let mean = diffs.iter().sum::<f32>() / diffs.len() as f32;
    let max = diffs.iter().fold(0f32, |m, v| m.max(*v));
    let over1 = diffs.iter().filter(|v| **v > 1.0).count() as f32 * 100.0 / diffs.len() as f32;
    println!("grain off, in the viewer: mean difference {mean:.3} / 255, max {max:.2}, more than one level off: {over1:.2} %");
    // grain on: Digital Film with the same film stock, grain alone, also brings the image through
    // its display tables and back; the Grain node only adds the grain
    let gp = DigitalFilmParams::grain_node();
    let g1 = e.graph.add("Grain", NodeKind::DigitalFilm(Box::new(gp.clone())), vec![Some(rd)], [0.0, 0.0]);
    let mut dp = gp.grain_only_params();
    dp.grain_only = false;
    let d1 = e.graph.add("DF", NodeKind::DigitalFilm(Box::new(dp)), vec![Some(rd)], [0.0, 0.0]);
    let (x, y) = (grab(&mut e, g1, w, h), grab(&mut e, d1, w, h));
    let same = x.iter().zip(&y).filter(|(p, q)| p == q).count();
    let moved = x.iter().zip(&base).filter(|(p, q)| p != q).count();
    println!("grain on: identical to Digital Film on {:.2} % of the values; values changed by the grain: {:.1} %", same as f64 * 100.0 / x.len() as f64, moved as f64 * 100.0 / x.len() as f64);
    Ok(())
}
