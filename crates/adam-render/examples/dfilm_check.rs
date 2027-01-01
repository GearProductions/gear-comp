//! Digital Film ↔ GearFilm parity: renders an image with the node (exact export) and writes
//! the input and output as raw f32 (rgba), plus the matrices, for `dfilm_ref.py`.
//! `cargo run --release -p adam-render --example dfilm_check -- image.exr settings.json folder`
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{dfilm, Engine, NodeKind, RGBA};
use std::path::Path;

fn grab(e: &mut Engine, node: usize, w: u32, h: u32) -> Vec<f32> {
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let mut img = vec![0f32; (w * h * 4) as usize];
    let t = TILE as usize;
    for band in tiles.chunks(16) {
        e.begin_frame();
        let refs = e.eval(node, RGBA, 0, band);
        e.end_frame();
        assert!(refs.iter().all(|r| r[0] != adam_engine::NONE), "missing tile");
        for (tc, words) in band.iter().zip(e.read_tiles_half(&refs)) {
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
    img
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (inp, pjson, out) = (&a[1], &a[2], Path::new(&a[3]));
    let (mut e, _, _) = adam_render::headless_engine(12000).unwrap();
    let (src, keep) = e.read_file(Path::new(inp)).unwrap();
    let rd = e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    let pv: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(pjson).unwrap()).unwrap();
    let mut dp = dfilm::DigitalFilmParams::from_preset(&pv);
    // parity with GearFilm: linear exposure (unless the JSON asks for the display chain)
    dp.display_mode = pv.get("display_mode").and_then(|v| v.as_bool()).unwrap_or(false);
    let df = e.graph.add("DigitalFilm", NodeKind::DigitalFilm(Box::new(dp)), vec![Some(rd)], [0.0, 0.0]);
    let (w, h) = e.graph.size(rd, &e.sources);
    e.exact = true;
    let i0 = grab(&mut e, rd, w, h);
    let t0 = std::time::Instant::now();
    let (ow, oh) = e.graph.size(df, &e.sources);
    let o0 = grab(&mut e, df, ow, oh);
    println!("{w}×{h}: Digital Film in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let t0 = std::time::Instant::now();
    let _ = grab(&mut e, df, ow, oh);
    println!("cached: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    std::fs::create_dir_all(out).unwrap();
    std::fs::write(out.join("in.f32"), bytemuck::cast_slice(&i0)).unwrap();
    std::fs::write(out.join("out.f32"), bytemuck::cast_slice(&o0)).unwrap();
    let sp = dfilm::color::spaces();
    let meta = serde_json::json!({"w": w, "h": h, "ow": ow, "oh": oh, "acescg_to_work": sp.acescg_to_work, "work_to_acescg": sp.work_to_acescg});
    std::fs::write(out.join("meta.json"), meta.to_string()).unwrap();
}
