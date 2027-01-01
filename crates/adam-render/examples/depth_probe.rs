//! A render's depth layer next to its image: PNGs to compare their edges (depth shown on a log
//! scale, near = bright). `depth_probe image.exr out_prefix [depth_layer] [x0 y0 size]`: the
//! whole frame reduced 4×, and with x0 y0 size a full-resolution crop of both.
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{NodeKind, RGBA};
use half::f16;

fn layer(e: &mut adam_engine::Engine, n: usize, name: &str, float: bool, w: u32, h: u32) -> Vec<[f32; 4]> {
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let t = TILE as usize;
    let mut px = vec![[0f32; 4]; (w * h) as usize];
    for b in tiles.chunks(32) {
        e.begin_frame();
        let refs = e.eval(n, name, 0, b);
        e.end_frame();
        let words = e.read_tiles_half(&refs);
        for (tc, wd) in b.iter().zip(words) {
            if wd.is_empty() {
                continue;
            }
            for y in 0..t {
                for x in 0..t {
                    let (ix, iy) = (tc.tx as usize * t + x, tc.ty as usize * t + y);
                    if ix >= w as usize || iy >= h as usize {
                        continue;
                    }
                    let i = y * t + x;
                    let g = |v: u32| f16::from_bits(v as u16).to_f32();
                    px[iy * w as usize + ix] = if float {
                        [f32::from_bits(wd[i * 2]), 0.0, 0.0, 1.0]
                    } else {
                        [g(wd[i * 2]), g(wd[i * 2] >> 16), g(wd[i * 2 + 1]), g(wd[i * 2 + 1] >> 16)]
                    };
                }
            }
        }
    }
    px
}

fn save(path: &str, w: usize, h: usize, rgb: &[[u8; 3]]) {
    let f = std::fs::File::create(path).unwrap();
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&rgb.iter().flatten().copied().collect::<Vec<u8>>()).unwrap();
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dname = a.get(3).cloned().unwrap_or_else(|| "depth".into());
    let (mut e, _, _) = adam_render::headless_engine(8000)?;
    let (src, keep) = e.read_file_as(std::path::Path::new(&a[1]), false)?;
    let rd = e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(rd, &e.sources);
    let float = e.layer_is_float(rd, &dname);
    let img = layer(&mut e, rd, RGBA, false, w, h);
    let dep = layer(&mut e, rd, &dname, float, w, h);
    let finite: Vec<f32> = dep.iter().map(|p| p[0]).filter(|d| d.is_finite() && *d > 0.0).collect();
    let (lo, hi) = finite.iter().fold((f32::MAX, f32::MIN), |(a, b), &d| (a.min(d), b.max(d)));
    println!("{w}x{h}, depth {dname} ({}): {} / {} pixels with a depth, from {lo} to {hi}", if float { "float" } else { "half" }, finite.len(), dep.len());
    let shade = |d: f32| -> u8 {
        if !(d.is_finite() && d > 0.0) {
            return 0;
        }
        (255.0 * (1.0 - ((d / lo).ln() / (hi / lo).ln().max(1e-6)))).clamp(0.0, 255.0) as u8
    };
    let tone = |v: f32| ((v.max(0.0) / (1.0 + v.max(0.0))).powf(1.0 / 2.2) * 255.0 * 1.6).clamp(0.0, 255.0) as u8;
    let (w, h) = (w as usize, h as usize);
    // whole frame / 4: image | depth
    let (qw, qh) = (w / 4, h / 4);
    let mut out = vec![[0u8; 3]; qw * 2 * qh];
    for y in 0..qh {
        for x in 0..qw {
            let p = img[(y * 4) * w + x * 4];
            out[y * qw * 2 + x] = [tone(p[0]), tone(p[1]), tone(p[2])];
            let s = shade(dep[(y * 4) * w + x * 4][0]);
            out[y * qw * 2 + qw + x] = [s, s, s];
        }
    }
    save(&format!("{}_frame.png", a[2]), qw * 2, qh, &out);
    if let (Some(x0), Some(y0), Some(n)) = (a.get(4).and_then(|v| v.parse::<usize>().ok()), a.get(5).and_then(|v| v.parse::<usize>().ok()), a.get(6).and_then(|v| v.parse::<usize>().ok())) {
        let mut out = vec![[0u8; 3]; n * 2 * n];
        for y in 0..n {
            for x in 0..n {
                let i = (y0 + y).min(h - 1) * w + (x0 + x).min(w - 1);
                let p = img[i];
                out[y * n * 2 + x] = [tone(p[0]), tone(p[1]), tone(p[2])];
                let s = shade(dep[i][0]);
                out[y * n * 2 + n + x] = [s, s, s];
            }
        }
        save(&format!("{}_crop.png", a[2]), n * 2, n, &out);
        // a row through the middle of the crop: alpha and depth
        let yy = y0 + n / 2;
        for x in (x0..x0 + n).step_by((n / 40).max(1)) {
            let i = yy * w + x;
            println!("x {x}: alpha {:.3}  depth {:.2}", img[i][3], dep[i][0]);
        }
    }
    Ok(())
}
