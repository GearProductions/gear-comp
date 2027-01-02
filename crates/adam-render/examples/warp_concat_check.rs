//! warp_concat_check: concatenation of stacked warp nodes and 2D motion blur, on the GPU.
//! (a) Transform scale 0.5 → Transform scale 2: concatenated, the input comes back (one
//!     resampling at the identity); separate (GEAR_COMP_NO_CONCAT's switch), the detail is lost;
//! (b) a concatenated chain equals one Transform with the composed settings;
//!     a Reformat upstream keeps its black bars once concatenated;
//! (c) motion blur with one instant, a closed shutter or a still chain equals no blur, bit for bit;
//! (d) a translating square smears over shutter × speed pixels (CPU reference, Impulse), and
//!     with Cubic the blur equals the average of the instants rendered one by one; the same
//!     through a concatenated chain whose upstream node moves.
//! Returns early (success) without a GPU.
use adam_engine::warp::set_concat;
use adam_engine::{ConstantParams, CropParams, Curve, Engine, Interp, NodeKind, ReformatParams, TransformParams, RGBA};

const W: u32 = 768;
const H: u32 = 432;

fn pixels(e: &mut Engine, n: usize) -> Vec<[f32; 4]> {
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(n, &e.sources);
    e.read_pixels(n, RGBA, 0, 0, w as i32, h as i32).2
}

/// Mean absolute difference over the rectangle [x0, x1) × [y0, y1), largest difference
/// relative to max(1, |b|) (the synthetic image has HDR values), and the number of values that
/// differ at all.
fn diff(a: &[[f32; 4]], b: &[[f32; 4]], w: u32, rect: [u32; 4]) -> (f64, f32, usize) {
    let (mut sum, mut worst, mut bad, mut n) = (0f64, 0f32, 0usize, 0usize);
    for y in rect[1]..rect[3] {
        for x in rect[0]..rect[2] {
            let i = (y * w + x) as usize;
            for c in 0..4 {
                let d = (a[i][c] - b[i][c]).abs();
                sum += d as f64;
                worst = worst.max(d / b[i][c].abs().max(1.0));
                bad += (a[i][c].to_bits() != b[i][c].to_bits()) as usize;
                n += 1;
            }
        }
    }
    (sum / n.max(1) as f64, worst, bad)
}

fn tr(tp: TransformParams) -> NodeKind {
    NodeKind::Transform(Box::new(tp))
}

fn linear(keys: &[(f32, f32)]) -> Curve {
    let mut c = Curve::default();
    for (f, v) in keys {
        c.set_key(*f, *v);
    }
    for k in &mut c.keys {
        k.interp = Interp::Linear;
    }
    c
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, gpu) = match adam_render::headless_engine(2000) {
        Ok(x) => x,
        Err(err) => {
            println!("no GPU ({err}): skipped");
            return Ok(());
        }
    };
    println!("GPU: {gpu}");
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    e.set_frame(5);
    let full = [0, 0, W, H];
    // away from the edges (the half-size image has its own border)
    let inner = [16, 16, W - 16, H - 16];
    let mut fails = 0;
    let mut check = |name: &str, ok: bool, detail: String| {
        fails += (!ok) as usize;
        println!("{name:<68} {} {detail}", if ok { "OK" } else { "MISMATCH" });
    };
    let src = pixels(&mut e, rd);

    // ---- (a) down then up
    let down = e.graph.add("Down", tr(TransformParams { scale: [0.5; 2], ..Default::default() }), vec![Some(rd)], [0.0, 0.0]);
    let up = e.graph.add("Up", tr(TransformParams { scale: [2.0; 2], ..Default::default() }), vec![Some(down)], [0.0, 0.0]);
    let conc = pixels(&mut e, up);
    set_concat(false);
    let sep = pixels(&mut e, up);
    set_concat(true);
    let (mc, wc, bc) = diff(&conc, &src, W, inner);
    let (ms, ws, _) = diff(&sep, &src, W, inner);
    println!("(a) scale 0.5 → 2 against the input: concatenated mean {mc:.6} max {wc:.4} ({bc} values differ), separate mean {ms:.6} max {ws:.4}");
    check("(a) concatenated is the input (identity resampling)", bc == 0, format!("{bc} values differ"));
    check("(a) concatenated much closer to the input than two resamplings", mc * 20.0 < ms && ms > 1e-3, format!("{:.1}× better", ms / mc.max(1e-9)));

    // ---- (b) a chain equals one Transform with the composed settings
    // rotations and uniform scales about the same centre compose; translations add
    let u = e.graph.add("U", tr(TransformParams { rotate: 20.0, scale: [0.8; 2], ..Default::default() }), vec![Some(rd)], [0.0, 0.0]);
    let d = e.graph.add("D", tr(TransformParams { translate: [12.5, -7.25], rotate: 15.0, scale: [1.25; 2], ..Default::default() }), vec![Some(u)], [0.0, 0.0]);
    let one = e.graph.add("One", tr(TransformParams { translate: [12.5, -7.25], rotate: 35.0, scale: [1.0; 2], ..Default::default() }), vec![Some(rd)], [0.0, 0.0]);
    let (m, w, b) = diff(&pixels(&mut e, d), &pixels(&mut e, one), W, full);
    check("(b) rotate+scale chain = one Transform (half-float tolerance)", w <= 2e-3, format!("mean {m:.2e} max {w:.2e}, {b} values differ"));
    let u2 = e.graph.add("U2", tr(TransformParams { translate: [10.5, 3.25], filter: "Impulse".into(), ..Default::default() }), vec![Some(rd)], [0.0, 0.0]);
    let d2 = e.graph.add("D2", tr(TransformParams { translate: [-4.125, 8.0], filter: "Lanczos4".into(), ..Default::default() }), vec![Some(u2)], [0.0, 0.0]);
    let one2 = e.graph.add("One2", tr(TransformParams { translate: [6.375, 11.25], filter: "Lanczos4".into(), ..Default::default() }), vec![Some(rd)], [0.0, 0.0]);
    let (_, w, b) = diff(&pixels(&mut e, d2), &pixels(&mut e, one2), W, full);
    check("(b) translations = one Transform, filter of the last node, bit for bit", b == 0, format!("max {w:.2e}, {b} values differ"));
    // Reformat (fit into a square: bars above and below) then a rotation
    let rf = e.graph.add("Rf", NodeKind::Reformat(Box::new(ReformatParams { width: 800, height: 800, resize: "fit".into(), ..Default::default() })), vec![Some(rd)], [0.0, 0.0]);
    let rot = e.graph.add("Rot", tr(TransformParams { rotate: 10.0, ..Default::default() }), vec![Some(rf)], [0.0, 0.0]);
    let conc = pixels(&mut e, rot);
    set_concat(false);
    let sep = pixels(&mut e, rot);
    set_concat(true);
    // the bars: the top and bottom 150 rows around the centre column, once rotated (y down)
    let bars = [(400u32, 60u32), (400, 740), (250, 120), (550, 690)];
    let bar_max = bars.iter().map(|&(x, y)| conc[(y * 800 + x) as usize].iter().fold(0f32, |a, v| a.max(v.abs()))).fold(0f32, f32::max);
    let sep_max = bars.iter().map(|&(x, y)| sep[(y * 800 + x) as usize].iter().fold(0f32, |a, v| a.max(v.abs()))).fold(0f32, f32::max);
    check("(b) Reformat then Transform: the bars stay black once concatenated", bar_max == 0.0 && sep_max == 0.0, format!("bars max {bar_max} (separate {sep_max})"));
    let (m, w, _) = diff(&conc, &sep, 800, [200, 260, 600, 540]);
    check("(b) Reformat then Transform: image close to the two resamplings", m < 0.02, format!("mean {m:.4} max {w:.3} (one resampling less)"));

    // ---- (c) motion blur that does not blur
    let tx = linear(&[(0.0, 0.0), (10.0, 100.0)]);
    let anim = |e: &mut Engine, tp: TransformParams| {
        let n = e.graph.add("M", tr(tp), vec![Some(rd)], [0.0, 0.0]);
        e.graph.get_mut(n).unwrap().anim.insert("/kind/Transform/translate/0".into(), tx.clone());
        e.set_frame(5);
        n
    };
    let still = e.graph.add("Still", tr(TransformParams { translate: [50.0, 0.0], ..Default::default() }), vec![Some(rd)], [0.0, 0.0]);
    let ref_still = pixels(&mut e, still);
    for (name, samples, shutter) in [("1 instant", 1, 0.5), ("16 instants, shutter 0", 16, 0.0)] {
        let n = anim(&mut e, TransformParams { motion_samples: samples, shutter, ..Default::default() });
        let (_, w, b) = diff(&pixels(&mut e, n), &ref_still, W, full);
        check(&format!("(c) {name} = no motion blur, bit for bit"), b == 0, format!("max {w:.2e}, {b} values differ"));
    }
    let n = e.graph.add("StillBlur", tr(TransformParams { translate: [50.0, 0.0], motion_samples: 16, shutter: 1.0, ..Default::default() }), vec![Some(rd)], [0.0, 0.0]);
    let (_, w, b) = diff(&pixels(&mut e, n), &ref_still, W, full);
    check("(c) 16 instants on a still Transform = no motion blur, bit for bit", b == 0, format!("max {w:.2e}, {b} values differ"));

    // ---- (d) a white square moving 10 pixels per frame, shutter 1 frame, 10 instants
    let white = e.graph.add("White", NodeKind::Constant(Box::new(ConstantParams { color: [1.0; 4], width: W, height: H })), vec![], [0.0, 0.0]);
    let sq = e.graph.add("Square", NodeKind::Crop(Box::new(CropParams { area: Some([300.0, 180.0, 360.0, 240.0]), softness: 0.0, reformat: false })), vec![Some(white)], [0.0, 0.0]);
    let sq_px = pixels(&mut e, sq);
    let n = e.graph.add("Smear", tr(TransformParams { filter: "Impulse".into(), motion_samples: 10, shutter: 1.0, ..Default::default() }), vec![Some(sq)], [0.0, 0.0]);
    e.graph.get_mut(n).unwrap().anim.insert("/kind/Transform/translate/0".into(), tx.clone());
    e.set_frame(5);
    let got = pixels(&mut e, n);
    // CPU: instants 4.55 … 5.45, offsets 45.5 … 54.5; Impulse: source pixel floor(x + 0.5 − offset)
    let offs: Vec<f64> = (0..10).map(|k| 10.0 * (4.5 + (k as f64 + 0.5) / 10.0)).collect();
    let want: Vec<[f32; 4]> = (0..(W * H) as i64)
        .map(|i| {
            let (x, y) = (i % W as i64, i / W as i64);
            let mut acc = [0f64; 4];
            for o in &offs {
                let sx = (x as f64 + 0.5 - o).floor() as i64;
                if (0..W as i64).contains(&sx) {
                    let p = sq_px[(y * W as i64 + sx) as usize];
                    for c in 0..4 {
                        acc[c] += p[c] as f64;
                    }
                }
            }
            acc.map(|v| half::f16::from_f64(v / offs.len() as f64).to_f32())
        })
        .collect();
    let (_, w, b) = diff(&got, &want, W, full);
    check("(d) translating square, Impulse, 10 instants = CPU reference", w <= 1e-3, format!("max {w:.2e}, {b} values differ"));
    // smear: along the middle row, the left edge ramps over 10 pixels (shutter × speed)
    let row = 432 - 210;
    let partial = (0..W).filter(|&x| (0.0..1.0).contains(&got[(row * W + x) as usize][0]) && got[(row * W + x) as usize][0] > 0.0).count();
    // two edges, 9 partial pixels each: 10 steps of 1 pixel
    check("(d) smear width = shutter × speed = 10 pixels per edge", partial == 18, format!("{} partial pixels per edge → {} pixels", partial / 2, partial / 2 + 1));
    // Cubic: the blur is the average of the instants, each rendered alone
    let cubic = e.graph.add("SmearC", tr(TransformParams { rotate: 7.0, motion_samples: 5, shutter: 0.5, ..Default::default() }), vec![Some(rd)], [0.0, 0.0]);
    e.graph.get_mut(cubic).unwrap().anim.insert("/kind/Transform/translate/0".into(), tx.clone());
    e.set_frame(5);
    let got = pixels(&mut e, cubic);
    let mut avg = vec![[0f64; 4]; (W * H) as usize];
    for k in 0..5 {
        let t = 5.0 - 0.25 + 0.5 * (k as f64 + 0.5) / 5.0;
        let one = e.graph.add("Inst", tr(TransformParams { rotate: 7.0, translate: [(10.0 * t) as f32, 0.0], ..Default::default() }), vec![Some(rd)], [0.0, 0.0]);
        for (a, p) in avg.iter_mut().zip(pixels(&mut e, one)) {
            for c in 0..4 {
                a[c] += p[c] as f64 / 5.0;
            }
        }
    }
    let avg: Vec<[f32; 4]> = avg.iter().map(|a| a.map(|v| v as f32)).collect();
    let (m, w, _) = diff(&got, &avg, W, full);
    check("(d) Cubic blur = average of the 5 instants rendered alone", w <= 4e-3, format!("mean {m:.2e} max {w:.2e}"));
    // through a chain: the upstream node moves, the downstream one blurs (and rotates)
    let mover = e.graph.add("Mover", tr(TransformParams::default()), vec![Some(rd)], [0.0, 0.0]);
    e.graph.get_mut(mover).unwrap().anim.insert("/kind/Transform/translate/0".into(), tx.clone());
    let blur = e.graph.add("Blur", tr(TransformParams { rotate: 7.0, motion_samples: 5, shutter: 0.5, ..Default::default() }), vec![Some(mover)], [0.0, 0.0]);
    e.set_frame(5);
    let got = pixels(&mut e, blur);
    let mut avg = vec![[0f64; 4]; (W * H) as usize];
    for k in 0..5 {
        let t = 5.0 - 0.25 + 0.5 * (k as f64 + 0.5) / 5.0;
        let a = e.graph.add("A", tr(TransformParams { translate: [(10.0 * t) as f32, 0.0], ..Default::default() }), vec![Some(rd)], [0.0, 0.0]);
        let b = e.graph.add("B", tr(TransformParams { rotate: 7.0, ..Default::default() }), vec![Some(a)], [0.0, 0.0]);
        for (acc, p) in avg.iter_mut().zip(pixels(&mut e, b)) {
            for c in 0..4 {
                acc[c] += p[c] as f64 / 5.0;
            }
        }
    }
    let avg: Vec<[f32; 4]> = avg.iter().map(|a| a.map(|v| v as f32)).collect();
    let (m, w, _) = diff(&got, &avg, W, full);
    check("(d) chain blurred downstream = average of the concatenated instants", w <= 4e-3, format!("mean {m:.2e} max {w:.2e}"));

    println!("{}", if fails == 0 { "WARP CONCATENATION / MOTION BLUR: OK" } else { "WARP CONCATENATION / MOTION BLUR: MISMATCHES" });
    if fails > 0 {
        std::process::exit(1);
    }
    Ok(())
}
