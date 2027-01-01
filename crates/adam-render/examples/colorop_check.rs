//! Nodes for one Grade section (Exposure, Tone…) compared with the Grade set only on that
//! section: same computation (the Grade's neutral sections may round the last bit).
//! `cargo run --release -p adam-render --example colorop_check`
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{ColorOp, ColorOpParams, GradeParams, NodeKind, Source, RGBA};
use half::f16;

fn pixels(e: &mut adam_engine::Engine, n: usize, tiles: &[TileCoord]) -> Vec<f32> {
    e.begin_frame();
    let refs = e.eval(n, RGBA, 0, tiles);
    e.end_frame();
    let mut out = Vec::new();
    for w in e.read_tiles_half(&refs) {
        for i in 0..(TILE * TILE) as usize * 2 {
            let v = w.get(i).copied().unwrap_or(0);
            out.push(f16::from_bits(v as u16).to_f32());
            out.push(f16::from_bits((v >> 16) as u16).to_f32());
        }
    }
    out
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(Source::synthetic(512, 512));
    let rd = e.graph.add("Read", NodeKind::read(e.sources.len() - 1, String::new()), vec![], [0.0, 0.0]);
    let (gx, gy) = tile_grid(512, 512);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let d = GradeParams::default;
    let mut mixer = d();
    mixer.hue = 20.0;
    mixer.saturation = 0.5;
    mixer.luminosity = -0.1;
    mixer.mixer[2] = [0.3, -0.2, 0.1];
    let mut wheels = d();
    wheels.wheels = [[40.0, 0.2, 0.1], [-60.0, -0.1, 0.0], [120.0, 0.3, -0.1], [10.0, 0.1, 0.05]];
    wheels.wheels_balance = -0.3;
    let cases = [
        (ColorOp::Exposure, GradeParams { exposure: 1.3, exposure_rgb: [0.2, -0.4, 0.1], ..d() }),
        (ColorOp::Tone, GradeParams { whites: 0.6, midtone: -0.3, shadows: 0.4, blacks: -0.5, ..d() }),
        (ColorOp::Contrast, GradeParams { contrast: 0.5, contrast_rgb: [0.2, -0.1, 0.3], contrast_pivot: 0.25, ..d() }),
        (ColorOp::WhiteBalance, GradeParams { temperature: 4200.0, tint: 0.3, ..d() }),
        (ColorOp::ColorMixer, mixer),
        (ColorOp::Vibrance, GradeParams { vibrance: 0.7, ..d() }),
        (ColorOp::ColorGrading, wheels),
        (ColorOp::ColorBalance, GradeParams { cb: [[0.3, -0.2, 0.1], [-0.1, 0.2, 0.05], [0.2, 0.1, -0.3]], ..d() }),
        (ColorOp::HdrBalance, GradeParams { hdrb: [[-0.2, 0.1, 0.0], [0.1, 0.0, -0.1], [0.0, 0.3, 0.2]], ..d() }),
        (ColorOp::Vignette, GradeParams { vig_amount: 0.5, vig_midpoint: 0.4, vig_roundness: 0.3, vig_feather: 0.6, vig_highlights: 0.2, vig_center: [0.45, 0.55], ..d() }),
    ];
    let mut worst_all = 0f32;
    for (op, gp) in cases {
        let a = e.graph.add("op", NodeKind::ColorOp(Box::new(ColorOpParams { op, grade: gp.clone() })), vec![Some(rd), None], [0.0, 0.0]);
        let g = e.graph.add("grade", NodeKind::ColorGrade(Box::new(gp)), vec![Some(rd), None], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        let (pa, pg, src) = (pixels(&mut e, a, &tiles), pixels(&mut e, g, &tiles), pixels(&mut e, rd, &tiles));
        let same = pa.iter().zip(&pg).filter(|(x, y)| x == y).count();
        let worst = pa.iter().zip(&pg).map(|(x, y)| (x - y).abs() / y.abs().max(1.0)).fold(0f32, f32::max);
        let changed = pa.iter().zip(&src).filter(|(x, y)| x != y).count();
        worst_all = worst_all.max(worst);
        println!("{:<14} identical {:>6.2} %  max difference {:.6}  (values changed by the node: {})", op.name(), same as f64 * 100.0 / pa.len() as f64, worst, changed);
    }
    // ~1/1000: a last-bit rounding in half
    println!("{}", if worst_all <= 1e-3 { "SECTIONS: SAME COMPUTATION AS THE GRADE" } else { "SECTIONS: DIFFERS" });
    Ok(())
}
