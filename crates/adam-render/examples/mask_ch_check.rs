//! Mask channel: a Grade that darkens, masked by different channels of its
//! synthetic source; each channel must give a different result, rgba.alpha = the old one.
//! `cargo run --release -p adam-render --example mask_ch_check`
use adam_core::{tile_grid, TileCoord};
use adam_engine::{MaskChannel, NodeKind, Source, RGBA};

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(Source::synthetic(2048, 2048));
    let src = e.sources.len() - 1;
    let rd = e.graph.add("Read", NodeKind::read(src, String::new()), vec![], [0.0, 0.0]);
    let mut p = NodeKind::Grade.default_params();
    p[4] = 0.0; // multiply 0: black where the mask is 1
    let gr = e.graph.add("Grade", NodeKind::Grade, vec![Some(rd), Some(rd)], [0.0, 0.0]);
    e.graph.get_mut(gr).unwrap().params = p;
    let (gx, gy) = tile_grid(2048, 2048);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let mut seen = Vec::new();
    for (layer, ch) in [("", 3u8), ("", 0), ("", 1), ("", 4), ("P", 0), ("P", 1)] {
        e.graph.get_mut(gr).unwrap().mask_ch = MaskChannel { layer: layer.into(), channel: ch };
        e.graph.rehash(&e.sources);
        e.begin_frame();
        let refs = e.eval(gr, RGBA, 0, &tiles);
        e.end_frame();
        let data = e.read_tiles_half(&refs);
        let sum: u64 = data.iter().flatten().map(|&v| v as u64).sum();
        println!("{}.{ch}: sum {sum}", if layer.is_empty() { "rgba" } else { layer });
        seen.push(sum);
    }
    let mut u = seen.clone();
    u.sort();
    u.dedup();
    println!("{} different results out of {}", u.len(), seen.len());
    Ok(())
}
