//! Grade speed (all sections active) on an 8192 × 8192 image: each pass changes a
//! setting (real recompute) and waits for the GPU to finish. Used to compare two versions of the code.
//! `cargo run --release -p adam-render --example grade_bench`
use adam_core::{TileCoord, TILE};
use adam_engine::{GradeParams, NodeKind, Source, RGBA};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(6000)?;
    let (w, h) = (8192u32, 8192u32);
    e.sources.push(Source::synthetic(w, h));
    let rd = e.graph.add("Synth", NodeKind::read(e.sources.len() - 1, String::new()), vec![], [0.0, 0.0]);
    let mut gp = GradeParams { exposure: 0.7, whites: 0.4, shadows: 0.5, contrast: 0.6, temperature: 5200.0, tint: 0.3, saturation: 0.4, vibrance: 0.5, ..Default::default() };
    gp.mixer[1] = [0.3, 0.2, -0.1];
    gp.wheels[0] = [30.0, 0.2, 0.1];
    gp.cb[0] = [0.1, 0.0, -0.1];
    let g = e.graph.add("Grade", NodeKind::ColorGrade(Box::new(gp)), vec![Some(rd), None], [0.0, 0.0]);
    let tiles: Vec<TileCoord> = (0..h.div_ceil(TILE)).flat_map(|ty| (0..w.div_ceil(TILE)).map(move |tx| TileCoord { tx, ty })).collect();
    // source loaded and pipeline compiled before measuring
    e.begin_frame();
    let r = e.eval(rd, RGBA, 0, &tiles);
    let _ = e.read_tiles_half(&r[..1]);
    let mut times = Vec::new();
    for k in 0..12 {
        if let Some(NodeKind::ColorGrade(p)) = e.graph.get_mut(g).map(|n| &mut n.kind) {
            p.exposure = 0.7 + k as f32 * 0.01;
        }
        let t0 = Instant::now();
        e.begin_frame();
        let r = e.eval(g, RGBA, 0, &tiles);
        // waits for the GPU to finish (reading back a tile)
        let _ = e.read_tiles_half(&r[r.len() - 1..]);
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    // the first two passes are warm-up
    let mut t: Vec<f64> = times[2..].to_vec();
    t.sort_by(|a, b| a.total_cmp(b));
    println!("Grade 8192²: median {:.1} ms, min {:.1} ms, max {:.1} ms ({} passes)", t[t.len() / 2], t[0], t[t.len() - 1], t.len());
    Ok(())
}
