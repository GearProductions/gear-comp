//! vb_check: VectorBlur on the GPU against the CPU reference (vectorblur::vb_reference),
//! on the test image C:/adam-test/vb/synth/synth.exr (made by a script outside this repository),
//! forward passes (standard convention, half) and Vector (Blender, float), levels 0 and 1, several settings.
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::vectorblur::{vb_raw, vb_reference};
use adam_engine::{Engine, NodeKind, VectorBlurParams, NONE, RGBA};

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
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(rd, &e.sources);
    let layers: Vec<String> = e.graph.layers(rd, &e.sources).iter().map(|l| l.name.clone()).collect();
    println!("{w} × {h}, layers {layers:?}");
    let mut cases: Vec<(&str, VectorBlurParams)> = Vec::new();
    let mut st = VectorBlurParams::default();
    st.apply_preset("standard", &layers);
    cases.push(("standard", st.clone()));
    let mut bl = VectorBlurParams::default();
    bl.apply_preset("blender", &layers);
    cases.push(("blender", bl.clone()));
    cases.push(("180°", VectorBlurParams { amount: 0.5, ..st.clone() }));
    cases.push(("start", VectorBlurParams { shutter_offset: 0.0, ..st.clone() }));
    cases.push(("gauss", VectorBlurParams { profile: "gaussian".into(), samples: 24, ..st.clone() }));
    cases.push(("capped", VectorBlurParams { max_blur: 6.0, ..st.clone() }));
    cases.push(("x3", VectorBlurParams { multiplier: 3.0, ..st.clone() }));
    cases.push(("mix", VectorBlurParams { mix: 0.4, ..st.clone() }));
    let mut fails = 0;
    for level in [0u32, 1] {
        let (lw, lh) = level_size(w, h, level);
        let img = grab(&mut e, rd, w, h, level);
        for (name, p) in &cases {
            let float = e.layer_is_float(rd, &p.layer);
            let raw = grab_layer(&mut e, rd, &p.layer, float, w, h, level);
            let sc = 1.0 / (1u32 << level) as f32;
            let vecs: Vec<[f32; 2]> = raw.iter().map(|r| p.decode(*r).map(|v| v * sc)).collect();
            if level == 0 && (*name == "standard" || *name == "blender") {
                let mx = vecs.iter().map(|v| (v[0] * v[0] + v[1] * v[1]).sqrt()).fold(0f32, f32::max);
                let at = |x: usize, y: usize| vecs[y * lw as usize + x];
                println!("   {name}: longest vector {mx:.2}; object A {:?}; object B {:?}; background (10,10) {:?}", at(90, 80), at(210, 130), at(10, 10));
            }
            e.begin_frame();
            let radius = e.vb_radius(p, rd, w, h) * sc;
            e.end_frame();
            let mut want = vb_reference(p, &img, &vecs, lw as usize, lh as usize, radius);
            if p.mix < 1.0 {
                for (o, s) in want.iter_mut().zip(&img) {
                    *o = *s * (1.0 - p.mix) + *o * p.mix;
                }
            }
            let node = e.graph.add("vb", NodeKind::VectorBlur(Box::new(p.clone())), vec![Some(rd), None, None], [0.0, 0.0]);
            e.graph.rehash(&e.sources);
            let got = grab(&mut e, node, w, h, level);
            e.graph.remove(node);
            let (mut worst, mut bad, mut moved) = (0f32, 0usize, 0usize);
            for i in 0..want.len() {
                let wq = half::f16::from_f32(want[i]).to_f32();
                let d = (got[i] - wq).abs() / wq.abs().max(1.0);
                worst = worst.max(d);
                bad += (d > 4e-3) as usize;
                moved += ((want[i] - img[i]).abs() > 1e-3) as usize;
            }
            // tolerance: roundings at pixel boundaries (sample position within ½)
            let ok = bad * 2000 <= want.len();
            fails += (!ok) as usize;
            println!("   level {level} {name:<8} {} (max difference {worst:.1e}, {bad} values > 4e-3 out of {}, {moved} changed, radius {radius:.1})", if ok { "OK" } else { "DIFFERS" }, want.len());
        }
    }
    println!("{}", if fails == 0 { "VECTORBLUR: CONFORMING" } else { "VECTORBLUR: DIFFERENCES" });
    Ok(())
}
