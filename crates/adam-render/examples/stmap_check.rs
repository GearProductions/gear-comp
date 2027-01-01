//! stmap_check: STMap node on the GPU against a CPU reference, on the 1024 × 576
//! procedural test image and two float STMaps (made by a script outside this repository: same format, and a larger
//! one with overflow), levels 0 and 1, Impulse / Cubic / mix. Also checks the output format.
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::vectorblur::vb_raw;
use adam_engine::{Engine, NodeKind, STMapParams, NONE, RGBA, RGBA_F32};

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
                let o = ((y0 + py) * lw as usize + x0 + px) * 4;
                img[o..o + 4].copy_from_slice(&vb_raw(false, &words, None, py * t + px));
            }
        }
    }
    img
}

/// Transform Cubic (B = 0, C = 0).
fn cubic(x: f32) -> f32 {
    let x = x.abs();
    if x < 1.0 {
        (12.0 * x * x * x - 18.0 * x * x + 6.0) / 6.0
    } else {
        0.0
    }
}

fn sample(img: &[f32], w: usize, h: usize, p: [f32; 2], impulse: bool) -> [f32; 4] {
    let tex = |x: i32, y: i32| -> [f32; 4] {
        if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
            return [0.0; 4];
        }
        let o = (y as usize * w + x as usize) * 4;
        [img[o], img[o + 1], img[o + 2], img[o + 3]]
    };
    if impulse {
        return tex(p[0].floor() as i32, p[1].floor() as i32);
    }
    let (x0, x1) = ((p[0] - 2.5).floor() as i32 + 1, (p[0] - 0.5 + 2.0).floor() as i32);
    let (y0, y1) = ((p[1] - 2.5).floor() as i32 + 1, (p[1] - 0.5 + 2.0).floor() as i32);
    let (mut acc, mut ws) = ([0f32; 4], 0f32);
    for y in y0..=y1 {
        let wy = cubic(y as f32 + 0.5 - p[1]);
        for x in x0..=x1 {
            let wx = cubic(x as f32 + 0.5 - p[0]);
            ws += wx * wy;
            let c = tex(x, y);
            for k in 0..4 {
                acc[k] += wx * wy * c[k];
            }
        }
    }
    if ws != 0.0 {
        acc.map(|v| v / ws)
    } else {
        acc
    }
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
    e.sources.push(adam_engine::Source::synthetic(1024, 576));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let mut fails = 0;
    for (k, name) in ["same", "over"].iter().enumerate() {
        e.sources.push(adam_engine::Source::open_exr(std::path::Path::new(&format!("C:/adam-test/stmap/{name}.exr")), None)?);
        let mp = e.graph.add("Read", NodeKind::read(1 + k, String::new()), vec![], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        let (sw, sh) = e.graph.size(rd, &e.sources);
        let (ow, oh) = e.graph.size(mp, &e.sources);
        let descs = e.graph.layers(mp, &e.sources);
        println!("{name}: {ow} × {oh}, layers {:?}", descs.iter().map(|l| (&l.name, l.float)).collect::<Vec<_>>());
        for level in [0u32, 1] {
            let (slw, slh) = level_size(sw, sh, level);
            let (lw, lh) = level_size(ow, oh, level);
            let img = grab(&mut e, rd, sw, sh, level);
            let raw = grab_layer(&mut e, mp, RGBA_F32, true, ow, oh, level);
            let s = (1u32 << level) as f32;
            for (filt, mix) in [("Impulse", 1.0f32), ("Cubic", 1.0), ("Cubic", 0.5)] {
                let p = STMapParams { filter: filt.into(), mix, ..Default::default() };
                let node = e.graph.add("st", NodeKind::STMap(Box::new(p.clone())), vec![Some(rd), Some(mp), None], [0.0, 0.0]);
                e.graph.rehash(&e.sources);
                let size = e.graph.size(node, &e.sources);
                let got = grab(&mut e, node, ow, oh, level);
                e.graph.remove(node);
                let (mut worst, mut bad, mut black) = (0f32, 0usize, 0usize);
                for py in 0..lh as usize {
                    for px in 0..lw as usize {
                        let i = py * lw as usize + px;
                        let res = match p.source_pos(raw[i], sw, sh) {
                            Some(q) => sample(&img, slw as usize, slh as usize, [q[0] / s, q[1] / s], filt == "Impulse"),
                            None => [0.0; 4],
                        };
                        let base = if px < slw as usize && py < slh as usize { let o = (py * slw as usize + px) * 4; [img[o], img[o + 1], img[o + 2], img[o + 3]] } else { [0.0; 4] };
                        let mut pix_bad = false;
                        for c in 0..4 {
                            let want = base[c] + (res[c] - base[c]) * mix;
                            let wq = half::f16::from_f32(want).to_f32();
                            let d = (got[i * 4 + c] - wq).abs() / wq.abs().max(1.0);
                            worst = worst.max(d);
                            pix_bad |= d > 4e-3;
                        }
                        bad += pix_bad as usize;
                        black += (pix_bad && got[i * 4 + 3] == 0.0 && res[3] != 0.0) as usize;
                    }
                }
                let ok = size == (ow, oh) && bad * 1000 <= (lw * lh) as usize && black == 0;
                fails += (!ok) as usize;
                println!("   level {level} {filt:<7} mix {mix} {} (format {size:?}, max difference {worst:.1e}, {bad} pixels > 4e-3, {black} black ones too many, out of {})", if ok { "OK" } else { "DIFFERS" }, lw * lh);
            }
        }
    }
    println!("{}", if fails == 0 { "STMAP: CONFORMING" } else { "STMAP: DIFFERENCES" });
    Ok(())
}
