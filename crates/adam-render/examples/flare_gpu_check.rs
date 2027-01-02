//! Physical Flare: the card's result against the processor's (the reference), on an image
//! file, at a level: differences and times. `flare_gpu_check image.exr [level] [final]`
use adam_core::{level_size, tile_grid, TileCoord};
use adam_engine::{PhysicalFlareParams, PhysicalFlareQuality, PhysicalFlareView, NodeKind, RGBA};
use half::f16;

fn pixels(e: &mut adam_engine::Engine, n: usize, level: u32, tiles: &[TileCoord]) -> Vec<f32> {
    e.begin_frame();
    let refs = e.eval(n, RGBA, level, tiles);
    e.end_frame();
    e.read_tiles_half(&refs).iter().flat_map(|w| w.iter().flat_map(|v| [f16::from_bits(*v as u16).to_f32(), f16::from_bits((*v >> 16) as u16).to_f32()])).collect()
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let level: u32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(2);
    let fin = a.get(3).is_some_and(|s| s == "final");
    let (mut e, _, gpu) = adam_render::headless_engine(4000)?;
    println!("card: {gpu}");
    let (src, keep) = e.read_file_as(std::path::Path::new(&a[1]), false)?;
    let rd = e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    let mut lp = PhysicalFlareParams::default();
    lp.bloom.enabled = true;
    lp.quality = if fin { PhysicalFlareQuality::Final } else { PhysicalFlareQuality::Preview };
    let lf = e.graph.add("lf", NodeKind::PhysicalFlare(Box::new(lp.clone())), vec![Some(rd)], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    // FLARE_SAVE=scene.gcomp: the test scene saved (to open it in Gear Comp)
    if let Some(p) = std::env::var_os("FLARE_SAVE") {
        e.graph.set_viewed(Some(lf));
        e.graph.save(std::path::Path::new(&p))?;
    }
    let (w, h) = e.graph.size(lf, &e.sources);
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    println!("image {w} x {h}, level {level}: {lw} x {lh}, quality {:?}", lp.quality);
    let mut res = Vec::new();
    for (name, cpu) in [("processor", true), ("card", false)] {
        if cpu {
            std::env::set_var("GEAR_COMP_FLARE_CPU", "1");
        } else {
            std::env::remove_var("GEAR_COMP_FLARE_CPU");
        }
        // the pool emptied: the node computed again (its own caches are per way)
        e.clear_cache();
        let t0 = std::time::Instant::now();
        let p = pixels(&mut e, lf, level, &tiles);
        println!("{name}: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        res.push(p);
    }
    let src_px = pixels(&mut e, rd, level, &tiles);
    // the same view of the tiles: only the image's pixels (tile-major, rgba)
    let t = 256usize;
    let (mut n, mut sum_d, mut sum_ref, mut max_d, mut big) = (0usize, 0f64, 0f64, 0f32, 0usize);
    let mut sum_added = 0f64;
    for (k, tc) in tiles.iter().enumerate() {
        for y in 0..t {
            for x in 0..t {
                let (ix, iy) = (tc.tx as usize * t + x, tc.ty as usize * t + y);
                if ix >= lw as usize || iy >= lh as usize {
                    continue;
                }
                for c in 0..3 {
                    let i = (k * t * t + y * t + x) * 4 + c;
                    let (a, b, s) = (res[0][i], res[1][i], src_px[i]);
                    let d = (a - b).abs();
                    sum_d += d as f64;
                    sum_ref += a.abs() as f64;
                    sum_added += (a - s).abs() as f64;
                    max_d = max_d.max(d);
                    if d > 0.05 * a.abs().max(0.05) {
                        big += 1;
                    }
                    n += 1;
                }
            }
        }
    }
    println!("mean difference {:.3e} (mean value {:.4}, mean contribution of the flare {:.3e}), max difference {max_d:.4e}, values more than 5 % off: {:.3} %", sum_d / n as f64, sum_ref / n as f64, sum_added / n as f64, big as f64 * 100.0 / n as f64);
    // a setting changed: the card computes again (the processor's result no longer counts)
    for i in 0..3 {
        let mut lp2 = lp.clone();
        lp2.flare.intensity = 1.0 + 0.1 * (i + 1) as f32;
        lp2.view = PhysicalFlareView::Result;
        if let Some(n) = e.graph.get_mut(lf) {
            n.kind = NodeKind::PhysicalFlare(Box::new(lp2));
        }
        e.graph.rehash(&e.sources);
        let t0 = std::time::Instant::now();
        let _ = pixels(&mut e, lf, level, &tiles);
        println!("setting changed, card: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}
