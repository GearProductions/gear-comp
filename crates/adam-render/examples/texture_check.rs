//! Texture without UI: map placed according to a part's USD UVs, reduced render as PNG.
//! `texture_check image.exr map.png "/ROOT/…/renderShape" out.png [level]`
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{NodeKind, TextureParams, RGBA};
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let level: u32 = a.get(5).and_then(|v| v.parse().ok()).unwrap_or(2);
    let (mut e, _, _) = adam_render::headless_engine(8000).unwrap();
    let (src, keep) = e.read_file(Path::new(&a[1])).unwrap();
    let rd = e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    let (ms, mk) = e.read_file(Path::new(&a[2])).unwrap();
    let mp = e.graph.add("Map", NodeKind::read(ms, mk), vec![], [0.0, 0.0]);
    let view: u32 = std::env::var("TEX_VIEW").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let rep: f32 = std::env::var("TEX_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let tp = TextureParams { selection: vec![a[3].clone()], view, repeat: [rep, rep], ..Default::default() };
    let dc = e.graph.add("Texture", NodeKind::Texture(Box::new(tp)), vec![Some(rd), Some(mp)], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    // exact export: the USD read is awaited
    e.exact = true;
    let (iw, ih) = e.graph.size(dc, &e.sources);
    let (lw, lh) = level_size(iw, ih, level);
    let (gx, gy) = tile_grid(lw, lh);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let t0 = std::time::Instant::now();
    e.begin_frame();
    let refs = e.eval(dc, RGBA, level, &tiles);
    e.end_frame();
    let words = e.read_tiles_half(&refs);
    println!("render level {level}: {:.1} s", t0.elapsed().as_secs_f64());
    if let Some(err) = e.texture_error() { println!("error: {err}"); }
    let t = TILE as usize;
    let mut img = vec![0u8; (lw * lh * 3) as usize];
    let enc = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        let s = if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0 + 0.5) as u8
    };
    for (tc, wd) in tiles.iter().zip(&words) {
        for py in 0..t.min(lh as usize - tc.ty as usize * t) {
            for px in 0..t.min(lw as usize - tc.tx as usize * t) {
                let i = (py * t + px) * 2;
                let o = ((tc.ty as usize * t + py) * lw as usize + tc.tx as usize * t + px) * 3;
                let hf = |b: u32| half::f16::from_bits(b as u16).to_f32();
                img[o] = enc(hf(wd[i]));
                img[o + 1] = enc(hf(wd[i] >> 16));
                img[o + 2] = enc(hf(wd[i + 1]));
            }
        }
    }
    let f = std::fs::File::create(&a[4]).unwrap();
    let mut pe = png::Encoder::new(std::io::BufWriter::new(f), lw, lh);
    pe.set_color(png::ColorType::Rgb);
    pe.set_depth(png::BitDepth::Eight);
    pe.write_header().unwrap().write_image_data(&img).unwrap();
}
