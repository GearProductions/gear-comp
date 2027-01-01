use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{Engine, NodeKind, SaturationLuma, SaturationParams, RGBA};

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

/// Saturation: rgb = luma + (rgb − luma) × saturation with the chosen weights, alpha untouched,
/// blended by mix; compared with the same formula on the CPU (half rounding allowed).
fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(512, 512));
    let sy = e.graph.add("Synth", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let cases: Vec<(&str, SaturationParams)> = vec![
        ("default", SaturationParams::default()),
        ("grey", SaturationParams { saturation: 0.0, ..Default::default() }),
        ("x1.6", SaturationParams { saturation: 1.6, ..Default::default() }),
        ("rec709 0.4", SaturationParams { saturation: 0.4, luma: SaturationLuma::Rec709, ..Default::default() }),
        ("mix 0.5", SaturationParams { saturation: 0.0, mix: 0.5, ..Default::default() }),
    ];
    let src = grab(&mut e, sy, 512, 512);
    let h = |v: f32| half::f16::from_f32(v).to_f32();
    let mut fails = 0;
    for (name, sp) in cases {
        let n = e.graph.add(name, NodeKind::Saturation(Box::new(sp.clone())), vec![Some(sy), None], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        let out = grab(&mut e, n, 512, 512);
        let w = sp.luma.weights();
        let mut worst = 0f32;
        for (p, q) in src.chunks(4).zip(out.chunks(4)) {
            let y = p[0] * w[0] + p[1] * w[1] + p[2] * w[2];
            for c in 0..4 {
                let v = if c < 3 { y + (p[c] - y) * sp.saturation } else { p[c] };
                let want = h(p[c] + (v - p[c]) * sp.mix);
                worst = worst.max((want - q[c]).abs() / want.abs().max(1.0));
            }
        }
        let ok = worst <= 2e-3;
        fails += (!ok) as usize;
        println!("{name:<12} {} (max relative gap {worst:.6})", if ok { "OK" } else { "GAP" });
    }
    println!("{}", if fails == 0 { "SATURATION: OK" } else { "SATURATION: GAPS" });
    Ok(())
}
