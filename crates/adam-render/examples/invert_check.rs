use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{Engine, InvertParams, NodeKind, RGBA};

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

/// Invert: each chosen channel = 1 − value (rounded in half like the engine), the rest untouched.
fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(512, 512));
    let sy = e.graph.add("Synth", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let cases: Vec<(&str, InvertParams)> = vec![
        ("rgb", InvertParams::default()),
        ("rgba", InvertParams { channels: [true; 4], ..Default::default() }),
        ("g only", InvertParams { channels: [false, true, false, false], ..Default::default() }),
        ("unpremult", InvertParams { unpremult: true, ..Default::default() }),
        ("mix 0.5", InvertParams { mix: 0.5, ..Default::default() }),
    ];
    let src = grab(&mut e, sy, 512, 512);
    let h = |v: f32| half::f16::from_f32(v).to_f32();
    let mut fails = 0;
    for (name, ip) in cases {
        let n = e.graph.add(name, NodeKind::Invert(Box::new(ip.clone())), vec![Some(sy), None], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        let out = grab(&mut e, n, 512, 512);
        let mut bad = 0;
        let mut worst = 0f32;
        for (p, q) in src.chunks(4).zip(out.chunks(4)) {
            let a = p[3];
            let un = ip.unpremult && a > 0.0;
            for c in 0..4 {
                let x = if un && c < 3 { p[c] / a } else { p[c] };
                let mut v = if ip.channels[c] { 1.0 - x } else { x };
                if un && c < 3 {
                    v *= a;
                }
                let want = h(p[c] + (v - p[c]) * ip.mix.clamp(0.0, 1.0));
                if want.to_bits() != q[c].to_bits() {
                    bad += 1;
                    worst = worst.max((want - q[c]).abs());
                }
            }
        }
        // division / mix on the GPU: a few one-step half roundings allowed
        let ok = if ip.unpremult || ip.mix != 1.0 { worst <= 2e-3 } else { bad == 0 };
        fails += (!ok) as usize;
        println!("{name:<10} {} ({bad} values not bit-identical, max difference {worst:.6})", if ok { "OK" } else { "DIFFERS" });
    }
    println!("{}", if fails == 0 { "INVERT: CONFORMING" } else { "INVERT: DIFFERENCES" });
    Ok(())
}
