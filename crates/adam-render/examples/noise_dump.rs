//! Values of Gear Comp's Noise node, to compare two versions of it: each type, 256 × 256, 32 px per noise unit, 1 and 5 octaves, as float32.
//! `noise_dump folder`
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{NodeKind, NoiseParams, NOISE_TYPES, RGBA};

fn main() -> anyhow::Result<()> {
    let dir = std::env::args().nth(1).expect("folder");
    std::fs::create_dir_all(&dir)?;
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(256, 256));
    e.graph.add("Synth", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let (gx, gy) = tile_grid(256, 256);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    for (k, name) in NOISE_TYPES.iter().enumerate() {
        for oct in [1.0f32, 5.0] {
            let np = NoiseParams { kind: k as u32, octaves: oct, scale: 32.0, z: 0.37, ..Default::default() };
            let n = e.graph.add("n", NodeKind::Noise(Box::new(np)), vec![None, None], [0.0, 0.0]);
            e.graph.rehash(&e.sources);
            e.begin_frame();
            let refs = e.eval(n, RGBA, 0, &tiles);
            e.end_frame();
            let t = TILE as usize;
            let mut img = vec![0f32; 256 * 256];
            for (tc, wd) in tiles.iter().zip(e.read_tiles_half(&refs)) {
                let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
                for py in 0..(256 - y0).min(t) {
                    for px in 0..(256 - x0).min(t) {
                        img[(y0 + py) * 256 + x0 + px] = half::f16::from_bits(wd[(py * t + px) * 2] as u16).to_f32();
                    }
                }
            }
            let bytes: Vec<u8> = img.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/{}_o{}.f32", name.to_uppercase().replace(' ', "_"), oct as u32), bytes)?;
            e.graph.remove(n);
        }
    }
    println!("ok");
    Ok(())
}
