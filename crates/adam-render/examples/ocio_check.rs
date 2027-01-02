//! OCIO node on the GPU against its CPU reference (ocio_node::apply_pixel, the same stages as
//! the kernel), on an HDR half-float image (negatives, highlights, alphas 0 / 0.5 / 1), for
//! each kind of plan: exact matrix, curves, curves + matrix, CDL, a 3D LUT file, a baked view,
//! mix and unpremult. (The plans against OCIO's exact processor: adam-ocio's tests.)
//!
//! `cargo run --release -p adam-render --example ocio_check` (returns early without a GPU or an
//! ACES config: `GEAR_COMP_TEST_OCIO` or the OCIO variable).
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{Engine, NodeKind, OcioInterp, OcioMode, OcioParams, RGBA};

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

/// HDR test image as a half-float EXR: random colours over ±2 and 2^−10…2^10 (both signs),
/// alpha 1, 0.5 or 0.
fn write_test_exr(path: &std::path::Path, w: usize, h: usize) -> anyhow::Result<()> {
    use exr::prelude::*;
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut unit = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut px = Vec::with_capacity(w * h);
    for _ in 0..w * h {
        let mut c = [0f32; 4];
        for v in c.iter_mut().take(3) {
            let k = unit();
            let u = unit();
            *v = if k < 0.3 { u * 4.0 - 2.0 } else if k < 0.9 { (u * 20.0 - 10.0).exp2() } else { -(u * 12.0 - 14.0).exp2() };
        }
        let k = unit();
        let a = if k < 0.7 { 1.0 } else if k < 0.9 { 0.5 } else { 0.0 };
        px.push([c[0] * a, c[1] * a, c[2] * a, a]);
    }
    let ch = SpecificChannels::rgba(|Vec2(x, y): Vec2<usize>| {
        let c = px[y * w + x];
        (f16::from_f32(c[0]), f16::from_f32(c[1]), f16::from_f32(c[2]), f16::from_f32(c[3]))
    });
    Image::from_layer(Layer::new((w, h), LayerAttributes::default(), Encoding::FAST_LOSSLESS, ch)).write().to_file(path)?;
    Ok(())
}

fn write_cube(path: &std::path::Path, n: usize) -> anyhow::Result<()> {
    let mut s = format!("LUT_3D_SIZE {n}\n");
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let x = [r, g, b].map(|i| i as f32 / (n - 1) as f32);
                s += &format!("{} {} {}\n", 0.6 * x[0] + 0.4 * x[1] * x[1], x[1] * x[2], 0.25 + 0.5 * x[2] * x[0]);
            }
        }
    }
    std::fs::write(path, s)?;
    Ok(())
}

fn main() -> anyhow::Result<()> {
    if let Ok(c) = std::env::var("GEAR_COMP_TEST_OCIO") {
        std::env::set_var("OCIO", c);
    }
    let Some(cfg) = adam_engine::ocio_node::config_path() else {
        println!("no OCIO config: OCIO check skipped");
        return Ok(());
    };
    let (mut e, _, gpu) = match adam_render::headless_engine(2000) {
        Ok(x) => x,
        Err(err) => {
            println!("no GPU ({err}): OCIO check skipped");
            return Ok(());
        }
    };
    println!("{gpu}, config {cfg}");
    let dir = std::env::temp_dir().join(format!("adam_ocio_check_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let (w, h) = (300u32, 280u32);
    let exr = dir.join("hdr.exr");
    write_test_exr(&exr, w as usize, h as usize)?;
    let cube = dir.join("mix.cube");
    write_cube(&cube, 17)?;
    e.sources.push(adam_engine::Source::open_exr(&exr, None)?);
    let rd = e.graph.add("Read", NodeKind::read(0, exr.to_string_lossy()), vec![], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let src = grab(&mut e, rd, w, h);

    let cs = |s: &str, d: &str| OcioParams { src: s.into(), dst: d.into(), ..Default::default() };
    let cases: Vec<(&str, OcioParams)> = vec![
        ("ACEScg → ACES2065-1", cs("ACEScg", "ACES2065-1")),
        ("ACEScg → ACEScct", cs("ACEScg", "ACEScct")),
        ("ACEScct → ACEScg (inverse)", OcioParams { inverse: true, ..cs("ACEScg", "ACEScct") }),
        ("ACEScg → sRGB encoded", cs("ACEScg", "sRGB Encoded Rec.709 (sRGB)")),
        ("no unpremult", OcioParams { unpremult: false, ..cs("ACEScg", "ACEScct") }),
        ("mix 0.4", OcioParams { mix: 0.4, ..cs("ACEScg", "sRGB Encoded Rec.709 (sRGB)") }),
        ("CDL", OcioParams { mode: OcioMode::Cdl, slope: [1.2, 1.0, 0.8], offset: [0.01, 0.0, -0.02], power: [1.1, 1.0, 0.9], saturation: 0.8, ..Default::default() }),
        ("3D LUT file", OcioParams { mode: OcioMode::File, file: cube.to_string_lossy().into(), interp: OcioInterp::Tetrahedral, ..Default::default() }),
        (
            "ACES 2.0 view (baked)",
            OcioParams { mode: OcioMode::Display, display: "sRGB - Display".into(), view: "ACES 2.0 - SDR 100 nits (Rec.709)".into(), ..Default::default() },
        ),
    ];
    let hq = |v: f32| half::f16::from_f32(v).to_f32();
    let mut fails = 0;
    for (name, p) in cases {
        let prep = adam_engine::ocio_node::prepare(&p);
        let pr = match prep.as_ref() {
            Ok(pr) => pr,
            Err(err) => {
                println!("{name:<28} ERROR {err}");
                fails += 1;
                continue;
            }
        };
        let n = e.graph.add(name, NodeKind::Ocio(Box::new(p.clone())), vec![Some(rd), None], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        let out = grab(&mut e, n, w, h);
        // GPU against the CPU reference of the kernel: half-float rounding, GPU log2 / exp2
        let mut worst = 0f32;
        for (s, q) in src.chunks(4).zip(out.chunks(4)) {
            let want = adam_engine::ocio_node::apply_pixel(&pr.plan, &p, [s[0], s[1], s[2], s[3]], 1.0);
            for c in 0..4 {
                let wv = hq(want[c]);
                if wv.is_finite() || q[c].is_finite() {
                    let e = (wv - q[c]).abs() / (wv.abs().max(1e-2));
                    worst = worst.max(if wv == q[c] { 0.0 } else { e });
                }
            }
        }
        let ok = worst <= 2e-3;
        fails += (!ok) as usize;
        println!("{name:<28} {:<22} GPU / CPU: worst relative {worst:.1e} {}", pr.desc, if ok { "OK" } else { "MISMATCH" });
    }
    let _ = std::fs::remove_dir_all(&dir);
    println!("{}", if fails == 0 { "OCIO: GPU MATCHES CPU" } else { "OCIO: MISMATCHES" });
    Ok(())
}
