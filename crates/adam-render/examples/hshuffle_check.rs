//! HardShuffle: exact copies, checked pixel by pixel against the source (synthetic image:
//! rgba half + P float). `cargo run --release -p adam-render --example hshuffle_check`
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{HardShuffleParams, NodeKind, Source, NONE, RGBA};
use half::f16;

/// Pixels of a layer (4 channels as f32) on the given tiles.
fn pixels(e: &mut adam_engine::Engine, n: usize, layer: &str, tiles: &[TileCoord], float: bool) -> Vec<[f32; 4]> {
    e.begin_frame();
    let refs = e.eval(n, layer, 0, tiles);
    e.end_frame();
    let a = e.read_tiles_half(&refs);
    let b = if float { e.read_tiles_half(&refs.iter().map(|r| [r[1], NONE]).collect::<Vec<_>>()) } else { vec![] };
    let mut out = Vec::new();
    for (k, wa) in a.iter().enumerate() {
        let px = (TILE * TILE) as usize;
        for i in 0..px.min(wa.len() / 2) {
            if float {
                let wb = &b[k];
                out.push([f32::from_bits(wa[2 * i]), f32::from_bits(wa[2 * i + 1]), f32::from_bits(wb[2 * i]), f32::from_bits(wb[2 * i + 1])]);
            } else {
                let h = |w: u32, hi: bool| f16::from_bits(if hi { (w >> 16) as u16 } else { w as u16 }).to_f32();
                out.push([h(wa[2 * i], false), h(wa[2 * i], true), h(wa[2 * i + 1], false), h(wa[2 * i + 1], true)]);
            }
        }
    }
    out
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(Source::synthetic(512, 512));
    let src = e.sources.len() - 1;
    let rd = e.graph.add("Read", NodeKind::read(src, String::new()), vec![], [0.0, 0.0]);
    let (gx, gy) = tile_grid(512, 512);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    e.graph.rehash(&e.sources);
    let rgba = pixels(&mut e, rd, RGBA, &tiles, false);
    let p = pixels(&mut e, rd, "P", &tiles, true);
    let half = |v: f32| f16::from_f32(v).to_f32();
    let mut fails = 0;
    let mut check = |name: &str, got: &[[f32; 4]], want: &dyn Fn(usize) -> [f32; 4]| {
        let bad = (0..got.len()).filter(|&i| got[i] != want(i)).count();
        println!("{:<44} {} / {} pixels differ", name, bad, got.len());
        if bad > 0 {
            let i = (0..got.len()).find(|&i| got[i] != want(i)).unwrap();
            println!("    e.g. pixel {i}: {:?} instead of {:?}", got[i], want(i));
            fails += 1;
        }
    };
    let case = |e: &mut adam_engine::Engine, hp: HardShuffleParams| {
        let n = e.graph.add("HS", NodeKind::HardShuffle(Box::new(hp)), vec![Some(rd), Some(rd)], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        n
    };
    // 1. identity
    let n = case(&mut e, HardShuffleParams::default());
    let got = pixels(&mut e, n, RGBA, &tiles, false);
    check("identity rgba → rgba", &got, &|i| rgba[i]);
    // 2. red and blue swapped
    let n = case(&mut e, HardShuffleParams { map1: [2, 1, 0, 3], ..Default::default() });
    let got = pixels(&mut e, n, RGBA, &tiles, false);
    check("rgba: R ↔ B", &got, &|i| [rgba[i][2], rgba[i][1], rgba[i][0], rgba[i][3]]);
    // 3. P (float) to rgba (half), alpha at 1
    let n = case(&mut e, HardShuffleParams { in1: "P".into(), map1: [0, 1, 2, -2], ..Default::default() });
    let got = pixels(&mut e, n, RGBA, &tiles, false);
    check("P.xyz → rgba, alpha = 1", &got, &|i| [half(p[i][0]), half(p[i][1]), half(p[i][2]), 1.0]);
    // 4. rgba written into P (float), rgba passed through as is
    let n = case(&mut e, HardShuffleParams { out1: "P".into(), map1: [3, 2, 1, 0], ..Default::default() });
    let got = pixels(&mut e, n, "P", &tiles, true);
    check("rgba (A B G R) → P float", &got, &|i| [rgba[i][3], rgba[i][2], rgba[i][1], rgba[i][0]]);
    let got = pixels(&mut e, n, RGBA, &tiles, false);
    check("  … rgba downstream: unchanged", &got, &|i| rgba[i]);
    // 5. new layer, constants, two outputs (in2 = P from A)
    let n = case(
        &mut e,
        HardShuffleParams { out1: "mine".into(), map1: [-1, -2, 0, 3], in2: "P".into(), in2_src: 1, out2: RGBA.into(), map2: [4, 5, 6, -2], ..Default::default() },
    );
    let lay = e.graph.layers(n, &e.sources);
    println!("output layers: {:?}", lay.iter().map(|l| format!("{}{}", l.name, if l.float { " (float)" } else { "" })).collect::<Vec<_>>());
    let got = pixels(&mut e, n, "mine", &tiles, false);
    check("new layer “mine” = (0, 1, R, A)", &got, &|i| [0.0, 1.0, rgba[i][0], rgba[i][3]]);
    let got = pixels(&mut e, n, RGBA, &tiles, false);
    check("out2 rgba = P.xyz from A, alpha 1", &got, &|i| [half(p[i][0]), half(p[i][1]), half(p[i][2]), 1.0]);
    println!("{}", if fails == 0 { "ALL EXACT" } else { "FAILURES" });
    Ok(())
}
