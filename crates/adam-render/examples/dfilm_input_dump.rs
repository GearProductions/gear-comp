//! Image entering a Digital Film node of a scene (ACEScg, reduced resolution level) and
//! its settings, for saturation analysis against another program's output.
//! `cargo run --release -p adam-render --example dfilm_input_dump -- scene.gcomp folder [level]`
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Graph, NodeKind, RGBA};
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let out = PathBuf::from(&a[2]);
    let level: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
    std::fs::create_dir_all(&out)?;
    let (mut e, _, _) = adam_render::headless_engine(12000)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    for x in e.resolve_reads() {
        println!("{x}");
    }
    let ids: Vec<usize> = e.graph.ids().collect();
    let df = ids.iter().copied().find(|&i| matches!(e.graph.get(i).map(|n| &n.kind), Some(NodeKind::DigitalFilm(_)))).ok_or_else(|| anyhow::anyhow!("no Digital Film"))?;
    let node = e.graph.get(df).unwrap().clone();
    let NodeKind::DigitalFilm(dp) = &node.kind else { unreachable!() };
    let inp = node.inputs.first().copied().flatten().ok_or_else(|| anyhow::anyhow!("Digital Film without input"))?;
    println!("Digital Film “{}”, input “{}”, preset “{}”", node.name, e.graph.get(inp).map(|n| n.name.clone()).unwrap_or_default(), dp.preset);
    let (w0, h0) = e.graph.size(inp, &e.sources);
    let (w, h) = level_size(w0, h0, level);
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let mut img = vec![0f32; (w * h * 4) as usize];
    let t = TILE as usize;
    e.exact = true;
    for band in tiles.chunks(16) {
        e.begin_frame();
        let refs = e.eval(inp, RGBA, level, band);
        e.end_frame();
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
    std::fs::write(out.join("in.f32"), bytemuck::cast_slice(&img))?;
    std::fs::write(out.join("params.json"), serde_json::to_string_pretty(&**dp)?)?;
    let sp = adam_engine::dfilm::color::spaces();
    std::fs::write(out.join("meta.json"), serde_json::json!({"w": w, "h": h, "acescg_to_work": sp.acescg_to_work}).to_string())?;
    println!("{w}×{h} written to {}", out.display());
    Ok(())
}
