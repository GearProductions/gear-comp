//! expr_check: Expression node on the GPU against the CPU reference (expr::expr_pixel),
//! on the test image C:/adam-test/vb/synth/synth.exr (half and float layers), levels 0 and 1:
//! each operation and function of the language, coordinates, layers, unpremult, mix.
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::expr::{expr_pixel, Env};
use adam_engine::vectorblur::vb_raw;
use adam_engine::{Engine, ExpressionParams, NodeKind, NONE, RGBA};

fn tiles(lw: u32, lh: u32) -> Vec<TileCoord> {
    let (gx, gy) = tile_grid(lw, lh);
    (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect()
}

fn grab(e: &mut Engine, node: usize, w: u32, h: u32, level: u32) -> Vec<f32> {
    let (lw, lh) = level_size(w, h, level);
    let ts = tiles(lw, lh);
    let mut img = vec![0f32; (lw * lh * 4) as usize];
    let t = TILE as usize;
    e.begin_frame();
    let refs = e.eval(node, RGBA, level, &ts);
    e.end_frame();
    for (tc, words) in ts.iter().zip(e.read_tiles_half(&refs)) {
        let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
        for py in 0..(lh as usize - y0).min(t) {
            for px in 0..(lw as usize - x0).min(t) {
                let i = py * t + px;
                let o = ((y0 + py) * lw as usize + x0 + px) * 4;
                img[o..o + 4].copy_from_slice(&vb_raw(false, &words, None, i));
            }
        }
    }
    img
}

/// Raw values (4 components) of a layer, at the level.
fn grab_layer(e: &mut Engine, node: usize, layer: &str, float: bool, w: u32, h: u32, level: u32) -> Vec<[f32; 4]> {
    let (lw, lh) = level_size(w, h, level);
    let ts = tiles(lw, lh);
    let t = TILE as usize;
    e.begin_frame();
    let refs = e.eval(node, layer, level, &ts);
    e.end_frame();
    let d0 = e.read_tiles_half(&refs.iter().map(|r| [r[0], NONE]).collect::<Vec<_>>());
    let d1 = if float { e.read_tiles_half(&refs.iter().map(|r| [r[1], NONE]).collect::<Vec<_>>()) } else { Vec::new() };
    let mut out = vec![[0f32; 4]; (lw * lh) as usize];
    for (k, tc) in ts.iter().enumerate() {
        let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
        for py in 0..(lh as usize - y0).min(t) {
            for px in 0..(lw as usize - x0).min(t) {
                out[(y0 + py) * lw as usize + x0 + px] = vb_raw(float, &d0[k], d1.get(k).map(|v| v.as_slice()), py * t + px);
            }
        }
    }
    out
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::open_exr(std::path::Path::new("C:/adam-test/vb/synth/synth.exr"), None)?);
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    e.graph.frame = 12;
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(rd, &e.sources);
    let descs = e.graph.layers(rd, &e.sources);
    println!("{w} × {h}, layers {:?}", descs.iter().map(|l| (&l.name, &l.channels, l.float)).collect::<Vec<_>>());
    let vec_layer = descs.iter().find(|l| l.float).map(|l| l.name.clone()).unwrap_or_default();
    let half_layer = descs.iter().find(|l| !l.float && l.name != "rgba").map(|l| l.name.clone()).unwrap_or_default();
    let p = |prog: String| ExpressionParams { program: prog, ..Default::default() };
    let cases: Vec<(&str, ExpressionParams)> = vec![
        ("identity", ExpressionParams::default()),
        ("arith", p("t = r * 2 - g / 3 + b % 0.3
r = -t; g = t * t; b = (r + g) / (b + 1)".into())),
        ("comparisons", p("r = r > g ? 1 : 0; g = (g <= b) + (b == b) * 2 + (r != 0) * 4; b = !(r < 0.5) && g >= 1 || a > 2".into())),
        ("functions 1", p("r = abs(r - 0.5) + sign(g - 0.5) + floor(b * 7) + ceil(r * 3) + fract(g * 5) + round(b * 9.5) + trunc(-r * 4)
g = sqrt(g) + exp(r) + exp2(b) + log(g + 1) + log2(b + 1) + log10(r + 1) + inversesqrt(g + 0.5)
b = sin(r * 6) + cos(g * 6) + tan(b) + asin(r * 0.9) + acos(g * 0.9) + atan(b) + sinh(r) + cosh(g) + tanh(b) + radians(r * 90) + degrees(g) / 100".into())),
        ("functions 2", p("r = mod(r * 10, 3) + pow(g, 2.2) + atan(r - 0.5, g - 0.5) + step(0.5, b) + hypot(r, g)
g = clamp(g * 3 - 1, 0, 1) + mix(r, b, 0.3) + smoothstep(0.2, 0.8, b) + luma(r, g, b)
b = min(r, g, b) + max(r, g, b, 0.7) - min(a, 2)".into())),
        ("coordinates", p("r = x / width; g = v; b = u * 0.5 + y / height * 0.25; a = frame / 24 + pi / 10 + e / 10".into())),
        ("layers", p(format!("r = {vec_layer}.x * 0.1 + {vec_layer}.w
g = {half_layer}.r + {half_layer}.g * 2
b = {vec_layer}.y - {half_layer}.y")) ),
        ("unpremult", ExpressionParams { unpremult: true, ..p("r = r * 0.5; a = a * 0.8".into()) }),
        ("mix", ExpressionParams { mix: 0.35, ..p("r = 1 - r; g = g * g".into()) }),
    ];
    let mut fails = 0;
    for level in [0u32, 1] {
        let (lw, lh) = level_size(w, h, level);
        let img = grab(&mut e, rd, w, h, level);
        let sc = (1u32 << level) as f32;
        for (name, ep) in &cases {
            let prog = match e.expr_compile(ep, rd) {
                Ok(p) => p,
                Err(er) => {
                    println!("   {name}: line {} {}", er.line, er.msg);
                    fails += 1;
                    continue;
                }
            };
            let lays: Vec<Vec<[f32; 4]>> = prog.layers.iter().map(|l| {
                let fl = e.layer_is_float(rd, l);
                grab_layer(&mut e, rd, l, fl, w, h, level)
            }).collect();
            let node = e.graph.add("ex", NodeKind::Expression(Box::new(ep.clone())), vec![Some(rd), None], [0.0, 0.0]);
            e.graph.rehash(&e.sources);
            let got = grab(&mut e, node, w, h, level);
            e.graph.remove(node);
            let (mut worst, mut bad, mut changed) = (0f32, 0usize, 0usize);
            for py in 0..lh as usize {
                for px in 0..lw as usize {
                    let i = py * lw as usize + px;
                    let env = Env { x: (px as f32 + 0.5) * sc, y: h as f32 - (py as f32 + 0.5) * sc, width: w as f32, height: h as f32, frame: 12.0 };
                    let ls: Vec<[f32; 4]> = lays.iter().map(|l| l[i]).collect();
                    let src = [img[i * 4], img[i * 4 + 1], img[i * 4 + 2], img[i * 4 + 3]];
                    let want = expr_pixel(ep, &prog, src, &ls, &env, 1.0);
                    for c in 0..4 {
                        let wq = half::f16::from_f32(want[c]).to_f32();
                        let g = got[i * 4 + c];
                        let d = if wq.is_nan() && g.is_nan() || wq == g { 0.0 } else { (g - wq).abs() / wq.abs().max(1.0) };
                        let d = if d.is_nan() { f32::INFINITY } else { d };
                        worst = worst.max(d);
                        bad += (d > 2e-3) as usize;
                        changed += (wq != src[c]) as usize;
                    }
                }
            }
            let ok = bad == 0;
            fails += (!ok) as usize;
            println!("   level {level} {name:<13} {} (max difference {worst:.1e}, {bad} values > 2e-3, {changed} changed out of {})", if ok { "OK" } else { "DIFFERS" }, lw * lh * 4);
        }
    }
    println!("{}", if fails == 0 { "EXPRESSION: CONFORMING" } else { "EXPRESSION: DIFFERENCES" });
    Ok(())
}
