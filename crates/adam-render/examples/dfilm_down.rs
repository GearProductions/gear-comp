//! Digital Film grain seen through a downstream node (Grade), as in the viewer: we change
//! film stock, disable / re-enable, and downstream must always show the final grain.
//! `cargo run --release -p adam-render --example dfilm_down -- image.exr`
use adam_core::{level_size, tile_grid, TileCoord};
use adam_engine::{Engine, NodeKind, RGBA};
use std::path::Path;

fn frame(e: &mut Engine, view: usize, df: usize, level: u32) -> f64 {
    let (w, h) = e.graph.size(view, &e.sources);
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    e.begin_frame();
    let a = e.eval(view, RGBA, level, &tiles);
    let b = e.eval(df, RGBA, level, &tiles);
    e.end_frame();
    let (wa, wb) = (e.read_tiles_half(&a), e.read_tiles_half(&b));
    let f = |x: u32| half::f16::from_bits(x as u16).to_f32() as f64;
    wa.iter().zip(&wb).flat_map(|(x, y)| x.iter().zip(y.iter())).map(|(x, y)| (f(*x) - f(*y)).abs().max((f(x >> 16) - f(y >> 16)).abs())).fold(0.0, f64::max)
}

/// Like the UI: frames while the grain is being computed, then two more.
fn settle(e: &mut Engine, view: usize, df: usize, level: u32, what: &str) {
    let t0 = std::time::Instant::now();
    let mut n = 0;
    while e.dfilm_poll() {
        frame(e, view, df, level);
        n += 1;
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    frame(e, view, df, level);
    let d = frame(e, view, df, level);
    println!("{what}: {n} frames of waiting ({:.1} s), downstream / Digital Film difference = {d:.5} {}", t0.elapsed().as_secs_f64(), if d < 1e-3 { "OK" } else { "STALE" });
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(6000).unwrap();
    let (src, keep) = e.read_file(Path::new(&a[1])).unwrap();
    let rd = e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    let df = e.graph.add("DigitalFilm", NodeKind::DigitalFilm(Box::default()), vec![Some(rd)], [0.0, 0.0]);
    let gr = e.graph.add("Grade", NodeKind::Grade, vec![Some(df)], [0.0, 0.0]);
    let level = 1;
    frame(&mut e, gr, df, level);
    settle(&mut e, gr, df, level, "added");
    for stock in ["kodak_gold_200", "fuji_velvia_50", "kodak_trix_400", "kodak_gold_200"] {
        if let Some(NodeKind::DigitalFilm(dp)) = e.graph.get_mut(df).map(|n| &mut n.kind) {
            dp.film.stock = stock.into();
        }
        frame(&mut e, gr, df, level);
        settle(&mut e, gr, df, level, &format!("stock {stock}"));
    }
    for on in [false, true] {
        e.graph.get_mut(df).unwrap().disabled = !on;
        frame(&mut e, gr, df, level);
        settle(&mut e, gr, df, level, if on { "re-enabled" } else { "disabled" });
    }
}
