//! Cost of each module of a scene's Digital Film: whole image at the given level, input
//! already computed; as is (1st computation then following ones), then one module off at a time.
//! `cargo run --release -p adam-render --example dfilm_profile -- scene.gcomp "Digital Film84" [level]`
use adam_core::{level_size, tile_grid, TileCoord};
use adam_engine::{Graph, NodeKind, RGBA};
use std::path::PathBuf;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let level: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let (mut e, device, _) = adam_render::headless_engine(14000)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    let _ = e.resolve_reads();
    for i in 0..e.sources.len() {
        e.preload_source(i);
    }
    let n = e.graph.ids().find(|&i| e.graph.get(i).map(|x| x.name == a[2]).unwrap_or(false)).expect("node not found");
    let NodeKind::DigitalFilm(dp0) = e.graph.get(n).unwrap().kind.clone() else { panic!("not a Digital Film") };
    let inp = e.graph.get(n).unwrap().inputs[0].unwrap();
    let (w0, h0) = e.graph.size(n, &e.sources);
    let (w, h) = level_size(w0, h0, level);
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let wait = || {
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    };
    let mut run = |e: &mut adam_engine::Engine, label: &str| {
        // input computed first (not counted)
        e.clear_cache();
        e.begin_frame();
        let _ = e.eval(inp, RGBA, level, &tiles);
        e.end_frame();
        wait();
        let t0 = Instant::now();
        e.begin_frame();
        let _ = e.eval(n, RGBA, level, &tiles);
        e.end_frame();
        wait();
        println!("{label:<34} {:>8.1} ms", t0.elapsed().as_secs_f64() * 1000.0);
    };
    println!("{} — level {level} ({w}×{h}, {} tiles)", a[2], tiles.len());
    // DF_COLD=<module>: this module off from the first computation (share of the start-up cost)
    if let Ok(m) = std::env::var("DF_COLD") {
        let mut v = serde_json::to_value(&*dp0)?;
        v[m.as_str()]["enabled"] = serde_json::Value::Bool(false);
        let dp: adam_engine::DigitalFilmParams = serde_json::from_value(v)?;
        e.graph.get_mut(n).unwrap().kind = NodeKind::DigitalFilm(Box::new(dp));
        e.graph.rehash(&e.sources);
        run(&mut e, &format!("without {m}, cold"));
        e.graph.get_mut(n).unwrap().kind = NodeKind::DigitalFilm(dp0.clone());
        e.graph.rehash(&e.sources);
    }
    run(&mut e, "as is (1st computation)");
    run(&mut e, "as is (2nd computation)");
    run(&mut e, "as is (3rd computation)");
    let v0 = serde_json::to_value(&*dp0)?;
    for m in ["film", "compression", "grain", "contrast", "color", "vignette"] {
        if v0[m]["enabled"] != serde_json::Value::Bool(true) {
            continue;
        }
        let mut v = v0.clone();
        v[m]["enabled"] = serde_json::Value::Bool(false);
        let dp: adam_engine::DigitalFilmParams = serde_json::from_value(v)?;
        e.graph.get_mut(n).unwrap().kind = NodeKind::DigitalFilm(Box::new(dp));
        e.graph.rehash(&e.sources);
        run(&mut e, &format!("without {m} (1st)"));
        run(&mut e, &format!("without {m} (2nd)"));
    }
    // micro-contrast alone off
    let mut v = v0.clone();
    v["contrast"]["micro"] = serde_json::json!(0.0);
    let dp: adam_engine::DigitalFilmParams = serde_json::from_value(v)?;
    e.graph.get_mut(n).unwrap().kind = NodeKind::DigitalFilm(Box::new(dp));
    e.graph.rehash(&e.sources);
    run(&mut e, "micro-contrast at 0 (2nd)");
    run(&mut e, "micro-contrast at 0 (3rd)");
    Ok(())
}
