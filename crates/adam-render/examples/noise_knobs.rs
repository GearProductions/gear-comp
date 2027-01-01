//! Do the octaves, gain and lacunarity knobs change the image, for each Noise type?
use adam_core::{tile_grid, TileCoord};
use adam_engine::{NodeKind, NoiseParams, NOISE_TYPES, RGBA};

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(256, 256));
    e.graph.add("Synth", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let (gx, gy) = tile_grid(256, 256);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let mut render = |e: &mut adam_engine::Engine, np: NoiseParams| -> Vec<u32> {
        let n = e.graph.add("n", NodeKind::Noise(Box::new(np)), vec![None, None], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        e.begin_frame();
        let r = e.eval(n, RGBA, 0, &tiles);
        e.end_frame();
        let w = e.read_tiles_half(&r).concat();
        e.graph.remove(n);
        w
    };
    let mut fails = 0;
    for (k, name) in NOISE_TYPES.iter().enumerate() {
        let base = NoiseParams { kind: k as u32, scale: 32.0, z: 0.37, ..Default::default() };
        let b = render(&mut e, base.clone());
        let o = render(&mut e, NoiseParams { octaves: 8.0, ..base.clone() }) != b;
        let g = render(&mut e, NoiseParams { gain: 0.8, ..base.clone() }) != b;
        let l = render(&mut e, NoiseParams { lacunarity: 3.0, ..base.clone() }) != b;
        let ok = o && g && l;
        fails += (!ok && *name != "Static") as usize;
        println!("{name:<20} octaves {}  gain {}  lacunarity {}", if o { "yes" } else { "NO" }, if g { "yes" } else { "NO" }, if l { "yes" } else { "NO" });
    }
    println!("{}", if fails == 0 { "KNOBS: OK" } else { "KNOBS: NO EFFECT ON SOME TYPES" });
    Ok(())
}
