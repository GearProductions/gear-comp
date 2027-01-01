//! Raw sums of octaves of the Noise node's base noises (what `raw_q` of a type is measured on):
//! each line of `candidates.txt` (family frequency octaves gain lacunarity) is computed raw at
//! 256 × 256, 32 px per unit, z = 0.37, and appended to `output.f32`.
//! `noise_search candidates.txt output.f32`
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{NodeKind, NoiseParams, RGBA};
use std::io::Write;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let cands: Vec<[f32; 5]> = std::fs::read_to_string(&a[1])?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Vec<f32> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
            [v[0], v[1], v[2], v[3], v[4]]
        })
        .collect();
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[2])?);
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(256, 256));
    e.graph.add("Synth", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let (gx, gy) = tile_grid(256, 256);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let t = TILE as usize;
    for c in &cands {
        let np = NoiseParams { scale: 32.0, z: 0.37, probe: Some(*c), ..Default::default() };
        let n = e.graph.add("n", NodeKind::Noise(Box::new(np)), vec![None, None], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        e.begin_frame();
        let refs = e.eval(n, RGBA, 0, &tiles);
        e.end_frame();
        let mut img = vec![0f32; 256 * 256];
        for (tc, wd) in tiles.iter().zip(e.read_tiles_half(&refs)) {
            let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
            for py in 0..(256 - y0).min(t) {
                for px in 0..(256 - x0).min(t) {
                    img[(y0 + py) * 256 + x0 + px] = half::f16::from_bits(wd[(py * t + px) * 2] as u16).to_f32();
                }
            }
        }
        e.graph.remove(n);
        e.clear_cache();
        for v in img {
            out.write_all(&v.to_le_bytes())?;
        }
    }
    println!("{} candidates", cands.len());
    Ok(())
}
