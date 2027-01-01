//! utility_check: the utility nodes on the GPU against their CPU reference (utility.rs).
//! Premult / Unpremult (rgba and a float layer, alpha 0 left alone), Dissolve, Keyer (every
//! operation and output), Sharpen (blur emulated pass by pass in half), Median, Copy, then the routing and time
//! nodes on an animated Constant: Switch, FrameHold, FrameRange (frames and reported range).
use adam_engine::{
    DissolveParams, Engine, ExpressionParams, FrameHoldParams, FrameRangeParams, KeyerParams, MedianParams, NodeKind, PremultParams, SharpenParams, SwitchParams, RGBA,
};

const W: u32 = 600;
const H: u32 = 400;

fn h(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}

fn pixels(e: &mut Engine, n: usize, layer: &str) -> Vec<[f32; 4]> {
    e.graph.rehash(&e.sources);
    e.read_pixels(n, layer, 0, 0, W as i32, H as i32).2
}

/// Largest difference, relative to max(1, |want|), and the number of differing values.
fn compare(got: &[[f32; 4]], want: &[[f32; 4]]) -> (f32, usize) {
    let mut worst = 0f32;
    let mut bad = 0;
    for (g, w) in got.iter().zip(want) {
        for c in 0..4 {
            if g[c].to_bits() == w[c].to_bits() || (g[c].is_nan() && w[c].is_nan()) {
                continue;
            }
            bad += 1;
            worst = worst.max((g[c] - w[c]).abs() / w[c].abs().max(1.0));
        }
    }
    (worst, bad)
}

/// The Blur node's blur as the GPU does it: horizontal pass, half, vertical pass, half (edges
/// clamped, support ±3.6 σ).
fn blur_ref(src: &[[f32; 4]], size: f32) -> Vec<[f32; 4]> {
    let sigma = size / adam_engine::FWHM_PER_SIGMA;
    if sigma < 0.05 {
        return src.to_vec();
    }
    let r = ((3.6 * sigma).ceil() as i32).min(255);
    let k = -0.5 / (sigma * sigma);
    let wts: Vec<f32> = (-r..=r).map(|d| ((d * d) as f32 * k).exp()).collect();
    let pass = |img: &[[f32; 4]], vertical: bool| -> Vec<[f32; 4]> {
        let mut out = vec![[0f32; 4]; img.len()];
        for y in 0..H as i32 {
            for x in 0..W as i32 {
                let mut acc = [0f32; 4];
                let mut ws = 0f32;
                for (i, d) in (-r..=r).enumerate() {
                    let (sx, sy) = if vertical { (x, (y + d).clamp(0, H as i32 - 1)) } else { ((x + d).clamp(0, W as i32 - 1), y) };
                    let p = img[(sy * W as i32 + sx) as usize];
                    for c in 0..4 {
                        acc[c] += p[c] * wts[i];
                    }
                    ws += wts[i];
                }
                out[(y * W as i32 + x) as usize] = acc.map(|v| h(v / ws));
            }
        }
        out
    };
    pass(&pass(src, false), true)
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    // alpha from 0 (left band, where Unpremult must leave the pixel alone) to 1, colour premultiplied
    let prog = "a = clamp((x - 100) / 300, 0, 1); r = r * a; g = g * a; b = b * a";
    let src = e.graph.add("Src", NodeKind::Expression(Box::new(ExpressionParams { program: prog.into(), ..Default::default() })), vec![Some(rd), None], [0.0, 100.0]);
    let mut fails = 0;
    let mut check = |name: &str, (worst, bad): (f32, usize), tol: f32| {
        let ok = worst <= tol;
        fails += (!ok) as usize;
        println!("{name:<44} {} ({bad} values not bit-identical, max difference {worst:.6})", if ok { "OK" } else { "DIFFERS" });
    };

    // ---- Premult / Unpremult
    let s_rgba = pixels(&mut e, src, RGBA);
    let s_p = pixels(&mut e, src, "P");
    for (unp, invert, all) in [(false, false, false), (true, false, false), (false, true, true), (true, false, true)] {
        let pp = PremultParams { all_layers: all, invert };
        let kind = if unp { NodeKind::Unpremult(Box::new(pp.clone())) } else { NodeKind::Premult(Box::new(pp.clone())) };
        let n = e.graph.add("P", kind, vec![Some(src)], [0.0, 0.0]);
        let got = pixels(&mut e, n, RGBA);
        let want: Vec<[f32; 4]> = s_rgba.iter().map(|p| pp.apply(*p, p[3], unp, 3).map(h)).collect();
        let name = format!("{} rgba{}", if unp { "Unpremult" } else { "Premult" }, if invert { " (1 − alpha)" } else { "" });
        // a division on the GPU may differ from the CPU's by one half step
        check(&name, compare(&got, &want), if unp { 1e-3 } else { 0.0 });
        let got_p = pixels(&mut e, n, "P");
        let want_p: Vec<[f32; 4]> = if all { s_p.iter().zip(&s_rgba).map(|(p, c)| pp.apply(*p, c[3], unp, 4)).collect() } else { s_p.clone() };
        check(&format!("{name}, P layer (float){}", if all { "" } else { " untouched" }), compare(&got_p, &want_p), if unp { 1e-6 } else { 0.0 });
        if unp {
            let zero_ok = got.iter().zip(&s_rgba).filter(|(_, s)| s[3] == 0.0).all(|(g, s)| g == s);
            check("Unpremult: alpha 0 left as is", (if zero_ok { 0.0 } else { 1.0 }, 0), 0.0);
        }
    }

    // ---- Dissolve (input 0: the premultiplied source, input 1: the Read; mask: the source's alpha)
    let s_rd = pixels(&mut e, rd, RGBA);
    for (which, masked) in [(0.0, false), (1.0, false), (0.3, false), (0.7, true)] {
        let dp = DissolveParams { which, mask_invert: false };
        let n = e.graph.add("D", NodeKind::Dissolve(Box::new(dp.clone())), vec![Some(src), Some(rd), masked.then_some(src)], [0.0, 0.0]);
        let got = pixels(&mut e, n, RGBA);
        let want: Vec<[f32; 4]> = s_rgba.iter().zip(&s_rd).map(|(a, b)| dp.apply(*a, *b, if masked { a[3] } else { 1.0 }).map(h)).collect();
        check(&format!("Dissolve {which}{}", if masked { " masked" } else { "" }), compare(&got, &want), if which == 0.0 || which == 1.0 { 0.0 } else { 2e-3 });
    }

    // ---- Keyer
    for op in 0..adam_engine::KEYER_OPS.len() as u32 {
        for (output, range, invert) in [(0u32, [0.1, 0.4, 0.8, 1.5], false), (1, [0.0, 0.5, 2.0, 2.0], true), (2, [0.2, 0.2, 0.6, 0.9], false)] {
            let kp = KeyerParams { operation: op, range, invert, output, mix: if output == 2 { 0.6 } else { 1.0 }, ..Default::default() };
            let n = e.graph.add("K", NodeKind::Keyer(Box::new(kp.clone())), vec![Some(src), None], [0.0, 0.0]);
            let got = pixels(&mut e, n, RGBA);
            let want: Vec<[f32; 4]> = s_rgba.iter().map(|p| kp.apply(*p, 1.0).map(h)).collect();
            // luminance (dot product) and ramps: rounding of the GPU's arithmetic
            check(&format!("Keyer {} → {}", adam_engine::KEYER_OPS[op as usize], adam_engine::KEYER_OUTPUTS[output as usize]), compare(&got, &want), 2e-3);
        }
    }

    // ---- Sharpen (on the Read: sharp checkerboard edges across tile borders)
    for sp in [SharpenParams::default(), SharpenParams { size: 12.0, amount: 0.6, channels: [true; 4], mix: 0.8, ..Default::default() }] {
        let n = e.graph.add("S", NodeKind::Sharpen(Box::new(sp.clone())), vec![Some(rd), None], [0.0, 0.0]);
        let got = pixels(&mut e, n, RGBA);
        let bl = blur_ref(&s_rd, sp.size);
        let want: Vec<[f32; 4]> = s_rd.iter().zip(&bl).map(|(p, b)| sp.apply(*p, *b, 1.0).map(h)).collect();
        check(&format!("Sharpen size {} amount {}", sp.size, sp.amount), compare(&got, &want), 4e-3);
    }

    // ---- Median (on the premultiplied source: the alpha ramp and the checkerboard edges)
    for mp in [MedianParams::default(), MedianParams { size: 3.0, channels: [true, false, true, true], mix: 0.5, ..Default::default() }] {
        let n = e.graph.add("M", NodeKind::Median(Box::new(mp.clone())), vec![Some(src), None], [0.0, 0.0]);
        let got = pixels(&mut e, n, RGBA);
        let r = mp.radius(0) as i32;
        let want: Vec<[f32; 4]> = (0..(W * H) as i32)
            .map(|i| {
                let (x, y) = (i % W as i32, i / W as i32);
                let mut med = [0f32; 4];
                for (c, m) in med.iter_mut().enumerate() {
                    let mut v: Vec<f32> = (-r..=r).flat_map(|dy| (-r..=r).map(move |dx| (dx, dy))).map(|(dx, dy)| s_rgba[((y + dy).clamp(0, H as i32 - 1) * W as i32 + (x + dx).clamp(0, W as i32 - 1)) as usize][c]).collect();
                    *m = MedianParams::median(&mut v);
                }
                mp.apply(s_rgba[i as usize], med, 1.0).map(h)
            })
            .collect();
        check(&format!("Median radius {}{}", mp.size, if mp.mix < 1.0 { " mix 0.5" } else { "" }), compare(&got, &want), if mp.mix < 1.0 { 2e-3 } else { 0.0 });
    }

    // ---- Copy (the catalogue's HardShuffle): rgb of B (the Read), alpha of A (the source)
    let copy = adam_engine::HardShuffleParams { in2: RGBA.into(), in2_src: 1, map1: [0, 1, 2, 7], ..Default::default() };
    let n = e.graph.add("Copy", NodeKind::HardShuffle(Box::new(copy)), vec![Some(rd), Some(src)], [0.0, 0.0]);
    let got = pixels(&mut e, n, RGBA);
    let want: Vec<[f32; 4]> = s_rd.iter().zip(&s_rgba).map(|(b, a)| [b[0], b[1], b[2], a[3]]).collect();
    check("Copy: rgb from B, alpha from A", compare(&got, &want), 0.0);

    // ---- routing and time nodes on a Constant whose red = the frame
    let c = e.graph.add("C", NodeKind::Constant(Box::new(adam_engine::ConstantParams { color: [0.0, 0.0, 0.0, 1.0], width: 64, height: 64 })), vec![], [0.0, 0.0]);
    let mut cv = adam_engine::Curve::default();
    for f in [1, 100] {
        cv.set_key(f as f32, f as f32);
    }
    cv.keys[0].interp = adam_engine::Interp::Linear;
    e.graph.get_mut(c).unwrap().anim.insert("/kind/Constant/color/0".into(), cv);
    let two = e.graph.add("C2", NodeKind::Constant(Box::new(adam_engine::ConstantParams { color: [0.5, 0.25, 0.0, 1.0], width: 64, height: 64 })), vec![], [0.0, 0.0]);
    let hold = e.graph.add("Hold", NodeKind::FrameHold(Box::new(FrameHoldParams { frame: 7.0, ..Default::default() })), vec![Some(c)], [0.0, 0.0]);
    let step = e.graph.add("Step", NodeKind::FrameHold(Box::new(FrameHoldParams { frame: 2.0, increment: 4.0, ..Default::default() })), vec![Some(c)], [0.0, 0.0]);
    let range = e.graph.add("Range", NodeKind::FrameRange(Box::new(FrameRangeParams { first: 10, last: 20, black_outside: false })), vec![Some(c)], [0.0, 0.0]);
    let black = e.graph.add("RangeB", NodeKind::FrameRange(Box::new(FrameRangeParams { first: 10, last: 20, black_outside: true })), vec![Some(c)], [0.0, 0.0]);
    let sw = e.graph.add("Switch", NodeKind::Switch(Box::new(SwitchParams { which: 1.0 })), vec![Some(c), Some(two)], [0.0, 0.0]);
    let red = |e: &mut Engine, n: usize, f: i32| {
        e.set_frame(f);
        e.graph.rehash(&e.sources);
        e.read_pixels(n, RGBA, 10, 10, 11, 11).2[0]
    };
    let mut expect = |name: &str, got: f32, want: f32| check(name, ((got - want).abs(), (got != want) as usize), 0.0);
    expect("FrameHold 7, frame 30", red(&mut e, hold, 30)[0], 7.0);
    expect("FrameHold 7, frame 1", red(&mut e, hold, 1)[0], 7.0);
    expect("FrameHold step 4 from 2, frame 9", red(&mut e, step, 9)[0], 6.0);
    expect("FrameHold step 4 from 2, frame 10", red(&mut e, step, 10)[0], 10.0);
    expect("FrameRange 10-20, frame 5 (held at the start)", red(&mut e, range, 5)[0], 10.0);
    expect("FrameRange 10-20, frame 15", red(&mut e, range, 15)[0], 15.0);
    expect("FrameRange 10-20, frame 40 (held at the end)", red(&mut e, range, 40)[0], 20.0);
    expect("FrameRange black outside, frame 40", red(&mut e, black, 40)[3], 0.0);
    expect("FrameRange black outside, frame 12", red(&mut e, black, 12)[0], 12.0);
    expect("Switch on input 1", red(&mut e, sw, 3)[1], 0.25);
    if let NodeKind::Switch(sp) = &mut e.graph.get_mut(sw).unwrap().kind {
        sp.which = 0.0;
    }
    expect("Switch on input 0, frame 3", red(&mut e, sw, 3)[0], 3.0);
    let r = e.frame_range_of(range);
    expect("FrameRange: announced range (start)", r.map_or(f32::NAN, |r| r.0 as f32), 10.0);
    expect("FrameRange: announced range (end)", r.map_or(f32::NAN, |r| r.1 as f32), 20.0);
    println!("{}", if fails == 0 { "UTILITIES: CONFORMING" } else { "UTILITIES: DIFFERENCES" });
    Ok(())
}
