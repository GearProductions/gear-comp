//! clip_check <file>...: each clip (video, Blackmagic RAW) opened by a Gear Comp Read,
//! frame 2 evaluated at level 2 (quarter resolution) by the engine; mean, minimum,
//! maximum and time. Checks camera format reading end to end.
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{NodeKind, RGBA};

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    let mut fails = 0;
    for path in std::env::args().skip(1) {
        let t = std::time::Instant::now();
        let r = (|| -> anyhow::Result<String> {
            let (src, keep) = e.read_file(std::path::Path::new(&path))?;
            let rd = e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
            e.graph.rehash(&e.sources);
            e.set_frame(2);
            e.graph.rehash(&e.sources);
            let (w, h) = e.graph.size(rd, &e.sources);
            let level = 2;
            let (lw, lh) = adam_core::level_size(w, h, level);
            let (gx, gy) = tile_grid(lw, lh);
            let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
            e.begin_frame();
            let refs = e.eval(rd, RGBA, level, &tiles);
            e.end_frame();
            let (mut sum, mut n, mut mn, mut mx) = ([0f64; 3], 0usize, f32::MAX, f32::MIN);
            let t_ = TILE as usize;
            for (tc, words) in tiles.iter().zip(e.read_tiles_half(&refs)) {
                let (x0, y0) = (tc.tx as usize * t_, tc.ty as usize * t_);
                for py in 0..(lh as usize - y0).min(t_) {
                    for px in 0..(lw as usize - x0).min(t_) {
                        let i = (py * t_ + px) * 2;
                        let v = [half::f16::from_bits(words[i] as u16).to_f32(), half::f16::from_bits((words[i] >> 16) as u16).to_f32(), half::f16::from_bits(words[i + 1] as u16).to_f32()];
                        for c in 0..3 {
                            sum[c] += v[c] as f64;
                            mn = mn.min(v[c]);
                            mx = mx.max(v[c]);
                        }
                        n += 1;
                    }
                }
            }
            e.graph.remove(rd);
            let range = e.frame_range();
            Ok(format!(
                "{w} x {h}, range {range:?}, mean ACEScg {:.4} {:.4} {:.4}, min {mn:.4}, max {mx:.4}",
                sum[0] / n as f64,
                sum[1] / n as f64,
                sum[2] / n as f64
            ))
        })();
        match r {
            Ok(s) => println!("OK     {:.1} s  {}\n       {s}", t.elapsed().as_secs_f64(), std::path::Path::new(&path).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or(path.clone())),
            Err(err) => {
                fails += 1;
                println!("FAILED  {path}: {err}");
            }
        }
    }
    println!("{}", if fails == 0 { "CLIPS: ALL READ" } else { "CLIPS: FAILURES" });
    Ok(())
}
