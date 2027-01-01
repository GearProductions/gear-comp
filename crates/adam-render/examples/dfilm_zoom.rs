//! 100 % view (level 0, a few tiles): we change the grain, the image must eventually show it
//! without changing zoom. `cargo run --release -p adam-render --example dfilm_zoom -- image.exr`
use adam_core::{TileCoord, TILE};
use adam_engine::{Engine, NodeKind, RGBA};
use std::path::Path;

fn hf(words: &[u32]) -> f64 {
    let t = TILE as usize;
    let g = |x: usize, y: usize| half::f16::from_bits((words[(y * t + x) * 2] >> 16) as u16).to_f32() as f64;
    let (mut s, mut n) = (0.0f64, 0.0f64);
    for y in 1..t - 1 {
        for x in 1..t - 1 {
            let d = g(x, y) - 0.25 * (g(x - 1, y) + g(x + 1, y) + g(x, y - 1) + g(x, y + 1));
            s += d * d;
            n += 1.0;
        }
    }
    (s / n).sqrt()
}

/// One viewer frame: mean fine detail of the view and a summary of the tiles.
fn frame(e: &mut Engine, view: usize, tiles: &[TileCoord]) -> f64 {
    e.begin_frame();
    let r = e.eval(view, RGBA, 0, tiles);
    e.end_frame();
    let w = e.read_tiles_half(&r);
    w.iter().map(|x| hf(x)).sum::<f64>() / w.len() as f64
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(6000).unwrap();
    let (src, keep) = e.read_file(Path::new(&a[1])).unwrap();
    let rd = e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    let df = e.graph.add("DigitalFilm", NodeKind::DigitalFilm(Box::default()), vec![Some(rd)], [0.0, 0.0]);
    let gr = e.graph.add("Grade", NodeKind::Grade, vec![Some(df)], [0.0, 0.0]);
    let view = if a.get(2).is_some_and(|s| s == "df") { df } else { gr };
    let tiles: Vec<TileCoord> = (0..9).map(|k| TileCoord { tx: 6 + k % 3, ty: 4 + k / 3 }).collect();
    let input = {
        e.begin_frame();
        let r = e.eval(rd, RGBA, 0, &tiles);
        e.end_frame();
        let w = e.read_tiles_half(&r);
        w.iter().map(|x| hf(x)).sum::<f64>() / w.len() as f64
    };
    println!("fine detail of the input: {input:.5}");
    let steps: Vec<(&str, Box<dyn Fn(&mut adam_engine::DigitalFilmParams)>)> = vec![
        ("start", Box::new(|_| {})),
        ("grain size 2", Box::new(|d| d.grain.size = 2.0)),
        ("stock Tri-X", Box::new(|d| d.film.stock = "kodak_trix_400".into())),
        ("seed 7", Box::new(|d| d.grain.seed = 7)),
        ("grain size 1", Box::new(|d| d.grain.size = 1.0)),
    ];
    let drag = a.get(3).is_some_and(|s| s == "drag");
    let steps = if drag { vec![("start", Box::new(|_: &mut adam_engine::DigitalFilmParams| {}) as Box<dyn Fn(&mut adam_engine::DigitalFilmParams)>)] } else { steps };
    for (what, f) in steps {
        if let Some(NodeKind::DigitalFilm(dp)) = e.graph.get_mut(df).map(|n| &mut n.kind) {
            f(dp);
        }
        let t0 = std::time::Instant::now();
        let mut log = Vec::new();
        // like the UI: poll then frame, every 100 ms, for at most 20 s
        for _ in 0..200 {
            let busy = e.dfilm_poll();
            log.push(frame(&mut e, view, &tiles));
            if !busy && log.len() > 3 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let last = *log.last().unwrap();
        if drag {
            // knob dragged: one value per frame (16 ms), from 1.0 to 2.0
            for k in 1..=12 {
                if let Some(NodeKind::DigitalFilm(dp)) = e.graph.get_mut(df).map(|n| &mut n.kind) {
                    dp.grain.size = 1.0 + k as f32 / 12.0;
                }
                e.dfilm_poll();
                frame(&mut e, view, &tiles);
                std::thread::sleep(std::time::Duration::from_millis(16));
            }
            let t1 = std::time::Instant::now();
            let mut n = 0;
            while e.dfilm_poll() && n < 1200 {
                frame(&mut e, view, &tiles);
                n += 1;
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            let d = frame(&mut e, view, &tiles);
            println!("after the drag: grain stable in {:.1} s ({n} frames), fine detail {d:.5}", t1.elapsed().as_secs_f64());
        }
        println!("{what}: {} frames, {:.1} s, fine detail start {:.5} → end {last:.5} {}", log.len(), t0.elapsed().as_secs_f64(), log[0], if last > 1.5 * input { "grain OK" } else { "NO GRAIN" });
    }
}
