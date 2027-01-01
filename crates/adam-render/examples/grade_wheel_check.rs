use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{Engine, GradeWheelParams, NodeKind, RGBA};

fn grab(e: &mut Engine, node: usize, w: u32, h: u32) -> Vec<f32> {
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let mut img = vec![0f32; (w * h * 4) as usize];
    let t = TILE as usize;
    e.begin_frame();
    let refs = e.eval(node, RGBA, 0, &tiles);
    e.end_frame();
    for (tc, words) in tiles.iter().zip(e.read_tiles_half(&refs)) {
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
    img
}

/// A GradeWheel of earlier test builds opened as a GradeClassic (GradeWheelParams::to_classic):
/// on the card, the same image as that node gave (GradeWheelParams::apply), then the mix; alpha
/// untouched. Not checked: an offset with a gamma (the order differs), values above 1.
fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(512, 512));
    let sy = e.graph.add("Synth", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let cases: Vec<(&str, GradeWheelParams)> = vec![
        ("neutral", GradeWheelParams::default()),
        ("lift", GradeWheelParams { lift: [0.05, 0.0, -0.05], ..Default::default() }),
        ("gamma", GradeWheelParams { gamma: [0.3, -0.2, 0.0], ..Default::default() }),
        ("gain", GradeWheelParams { gain: [-0.3, 0.0, 0.6], ..Default::default() }),
        ("offset", GradeWheelParams { offset: [0.02, -0.01, 0.0], ..Default::default() }),
        ("points", GradeWheelParams { blackpoint: [0.05, 0.0, 0.1], whitepoint: [0.8, 1.0, 0.9], ..Default::default() }),
        ("all, mix 0.5", GradeWheelParams { blackpoint: [0.02; 3], lift: [0.1; 3], gamma: [0.2, 0.0, -0.1], gain: [0.0, 0.2, 0.0], mix: 0.5, ..Default::default() }),
    ];
    // the synthetic image is above 1 everywhere: brought into 0..1 first
    let norm = e.graph.add("Norm", NodeKind::GradeClassic(Box::new(adam_engine::GradeClassicParams { multiply: [1.0 / 13.0, 1.0 / 13.0, 1.0 / 13.0, 1.0], ..Default::default() })), vec![Some(sy), None], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let src = grab(&mut e, norm, 512, 512);
    let mx = src.chunks(4).flat_map(|p| p[..3].to_vec()).fold(0f32, f32::max);
    let mn = src.chunks(4).flat_map(|p| p[..3].to_vec()).fold(f32::MAX, f32::min);
    println!("source rgb {mn} .. {mx}");
    let mut fails = 0;
    for (name, wp) in cases {
        let n = e.graph.add(name, NodeKind::GradeClassic(Box::new(wp.to_classic())), vec![Some(norm), None], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        let out = grab(&mut e, n, 512, 512);
        let mut worst = 0f32;
        let mut seen = 0usize;
        for (p, q) in src.chunks(4).zip(out.chunks(4)) {
            for c in 0..4 {
                if c < 3 && p[c] > 1.0 {
                    continue;
                }
                seen += 1;
                let want = if c < 3 { p[c] + (wp.apply(p[c], c) - p[c]) * wp.mix } else { p[c] };
                // half storage: relative error
                worst = worst.max((want - q[c]).abs() / want.abs().max(1.0));
            }
        }
        let ok = worst <= 2e-3;
        fails += (!ok) as usize;
        println!("{name:<14} {} (max deviation {worst:.6} over {seen} values)", if ok { "OK" } else { "DEVIATION" });
    }
    println!("{}", if fails == 0 { "GRADEWHEEL: OK" } else { "GRADEWHEEL: DEVIATIONS" });
    Ok(())
}
