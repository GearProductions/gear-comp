//! Decal without UI: places a map on a part, adjusts, renders a reduced PNG.
//! `decal_check image.exr map.png "/ROOT/…/renderShape" out.png [level]`
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{DecalParams, NodeKind, RGBA};
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let level: u32 = a.get(5).and_then(|v| v.parse().ok()).unwrap_or(2);
    let (mut e, _, _) = adam_render::headless_engine(8000).unwrap();
    let (src, keep) = e.read_file(Path::new(&a[1])).unwrap();
    let rd = e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    let (ms, mk) = e.read_file(Path::new(&a[2])).unwrap();
    let mp = e.graph.add("Map", NodeKind::read(ms, mk), vec![], [0.0, 0.0]);
    let layer = std::env::var("DECAL_LAYER").unwrap_or_else(|_| "crypto_obj".into());
    let mode: u32 = std::env::var("DECAL_MODE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let dp = DecalParams { selection: vec![a[3].clone()], layer: layer.clone(), mode, ..Default::default() };
    let dc = e.graph.add("Decal", NodeKind::Decal(Box::new(dp)), vec![Some(rd), Some(mp)], [0.0, 0.0]);
    // DECAL_PICK=x,y: the part under this pixel (like Ctrl+click)
    if let Ok(pk) = std::env::var("DECAL_PICK") {
        let v: Vec<u32> = pk.split(',').map(|x| x.parse().unwrap()).collect();
        let name = e.crypto_pick(dc, v[0], v[1]).expect("nothing under the pixel");
        println!("part: {name}");
        if let Some(NodeKind::Decal(dp)) = e.graph.get_mut(dc).map(|n| &mut n.kind) {
            dp.selection = vec![name];
        }
    }
    e.graph.rehash(&e.sources);
    for m in &e.sources[src].crypto {
        println!("manifest {}: {} entries, e.g. {:?}", m.layer, m.entries.len(), m.entries.iter().filter(|(n, _)| n.contains("cushion")).take(3).map(|x| x.0.clone()).collect::<Vec<_>>());
    }

    println!("layers {:?}", e.graph.layers(rd, &e.sources).iter().map(|l| (l.name.clone(), l.float)).filter(|l| l.0.starts_with("crypto_obj") || l.0 == "P").collect::<Vec<_>>());
    let fit = e.decal_fit(dc).expect("fit");
    println!("fit: emissive = {}", fit.emissive);
    let (mw, mh) = e.graph.size(mp, &e.sources);
    let aspect = mw as f32 / mh as f32;
    let (ew, eh) = (fit.extent[0], fit.extent[1]);
    let (w, h) = if ew / eh > aspect { (eh * 0.9 * aspect, eh * 0.9) } else { (ew * 0.9, ew * 0.9 / aspect) };
    if let Some(NodeKind::Decal(dp)) = e.graph.get_mut(dc).map(|n| &mut n.kind) {
        dp.center = fit.center;
        dp.axis_u = fit.axis_u;
        dp.axis_v = fit.axis_v;
        dp.size = [w, h];
        dp.px_per_unit = fit.px_per_unit;
        dp.fitted = true;
        dp.view = std::env::var("DECAL_VIEW").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    }
    let (iw, ih) = e.graph.size(dc, &e.sources);
    let (lw, lh) = level_size(iw, ih, level);
    let (gx, gy) = tile_grid(lw, lh);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    e.begin_frame();
    let refs = e.eval(dc, RGBA, level, &tiles);
    e.end_frame();
    let words = e.read_tiles_half(&refs);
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
