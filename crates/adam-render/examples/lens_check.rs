//! lens_check: LensDistortion on the GPU against a CPU reference (LensDistortionParams::map
//! then Impulse or Cubic sampling), on the 1024 × 576 procedural test image, levels 0 and 1:
//! three models, two directions, offset centre, focal length, zoom, mix. A missed input tile shows
//! as black (difference).
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::vectorblur::vb_raw;
use adam_engine::{Engine, LensDistortionParams, NodeKind, RGBA};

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

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(1024, 576));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(rd, &e.sources);
    let base = LensDistortionParams::default();
    let lp = |model: &str, dir: &str, k: [f32; 4], p: [f32; 2]| LensDistortionParams { model: model.into(), direction: dir.into(), k, p, ..base.clone() };
    let mut cases: Vec<(&str, LensDistortionParams)> = vec![
        ("brown undist", lp("brown", "undistort", [-0.15, 0.04, -0.005, 0.0], [0.003, -0.002])),
        ("brown dist", lp("brown", "distort", [-0.15, 0.04, -0.005, 0.0], [0.003, -0.002])),
        ("pincushion", lp("brown", "undistort", [0.12, 0.0, 0.0, 0.0], [0.0; 2])),
        ("fisheye undist", LensDistortionParams { norm: "focal".into(), focal: [400.0, 400.0], ..lp("fisheye", "undistort", [0.03, -0.01, 0.0, 0.0], [0.0; 2]) }),
        ("fisheye dist", LensDistortionParams { norm: "focal".into(), focal: [400.0, 400.0], ..lp("fisheye", "distort", [0.03, -0.01, 0.0, 0.0], [0.0; 2]) }),
        ("division undist", lp("division", "undistort", [-0.2, 0.03, 0.0, 0.0], [0.0; 2])),
        ("division dist", lp("division", "distort", [-0.2, 0.03, 0.0, 0.0], [0.0; 2])),
        ("centre + zoom", LensDistortionParams { center: [40.0, -25.0], scale: 1.2, norm: "width".into(), ..lp("brown", "undistort", [-0.2, 0.0, 0.0, 0.0], [0.0; 2]) }),
        ("mix", LensDistortionParams { mix: 0.4, ..lp("brown", "undistort", [-0.1, 0.0, 0.0, 0.0], [0.0; 2]) }),
    ];
    let cubic_cases: Vec<(&str, LensDistortionParams)> = cases.iter().map(|(n, p)| (*n, p.clone())).collect();
    for c in cases.iter_mut() {
        c.1.filter = "Impulse".into();
    }
    let mut fails = 0;
    for level in [0u32, 1] {
        let (lw, lh) = level_size(w, h, level);
        let img = grab(&mut e, rd, w, h, level);
        let s = (1u32 << level) as f32;
        for (impulse, list) in [(true, &cases), (false, &cubic_cases)] {
            for (name, p) in list {
                let node = e.graph.add("lens", NodeKind::LensDistortion(Box::new(p.clone())), vec![Some(rd), None], [0.0, 0.0]);
                e.graph.rehash(&e.sources);
                let got = grab(&mut e, node, w, h, level);
                e.graph.remove(node);
                let (mut worst, mut bad, mut black) = (0f32, 0usize, 0usize);
                for py in 0..lh as usize {
                    for px in 0..lw as usize {
                        let q = [(px as f32 + 0.5) * s, (py as f32 + 0.5) * s];
                        let res = match p.map(w, h, q) {
                            Some(m) => sample(&img, lw as usize, lh as usize, [m[0] / s, m[1] / s], impulse),
                            None => [0.0; 4],
                        };
                        let i = (py * lw as usize + px) * 4;
                        let mut pix_bad = false;
                        for c in 0..4 {
                            let want = img[i + c] + (res[c] - img[i + c]) * p.mix;
                            let wq = half::f16::from_f32(want).to_f32();
                            let d = (got[i + c] - wq).abs() / wq.abs().max(1.0);
                            worst = worst.max(d);
                            pix_bad |= d > 4e-3;
                        }
                        bad += pix_bad as usize;
                        black += (pix_bad && got[i + 3] == 0.0 && res[3] != 0.0) as usize;
                    }
                }
                // tolerance: pixels whose sampled position falls on a boundary (f32 GPU / CPU)
                let ok = bad * 1000 <= (lw * lh) as usize && black * 10000 <= (lw * lh) as usize;
                fails += (!ok) as usize;
                let filt = if impulse { "Impulse" } else { "Cubic" };
                println!("   level {level} {filt:<7} {name:<15} {} (max difference {worst:.1e}, {bad} pixels > 4e-3, {black} black ones too many, out of {})", if ok { "OK" } else { "DIFFERS" }, lw * lh);
            }
        }
    }
    println!("{}", if fails == 0 { "LENSDISTORTION: CONFORMING" } else { "LENSDISTORTION: DIFFERENCES" });
    Ok(())
}
