//! retime_check: VectorGenerator and Retime on a texture sliding 5 pixels per frame (GPU).
//! (1) the vectors give the motion (+5 px towards the next frame, −5 towards the previous);
//! (2) Retime at half speed rebuilds the in-between frame (texture moved by 7.5 px, against a
//! Transform placed there); blending only gives a double image, much further away;
//! (3) on a frame, Retime gives the input frame exactly.
use adam_engine::warp::TransformParams;
use adam_engine::{NodeKind, RetimeParams, VectorGenParams};

const W: u32 = 960;
const H: u32 = 540;

fn mad(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / a.len().max(1) as f64
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let tex = e.graph.add("Tex", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program: "l = 0.5 + 0.2 * sin(x * 0.11 + 1.3) * cos(y * 0.09) + 0.15 * sin((x + y) * 0.03) + 0.1 * cos(x * 0.05 - y * 0.07)\nr = l; g = l * 0.9; b = 1 - l; a = 1".into(), ..Default::default() })), vec![Some(rd), None], [0.0, 100.0]);
    let slide = e.graph.add("Slide", NodeKind::Transform(Box::new(TransformParams::default())), vec![Some(tex)], [0.0, 200.0]);
    {
        let mut cv = adam_engine::anim::Curve::default();
        for k in -2..=8 {
            cv.set_key(k as f32, 5.0 * k as f32);
        }
        e.graph.get_mut(slide).unwrap().anim.insert("/kind/Transform/translate/0".into(), cv);
    }
    let vg = e.graph.add("Vectors", NodeKind::VectorGenerator(Box::new(VectorGenParams::default())), vec![Some(slide)], [0.0, 300.0]);
    let rt = e.graph.add("Retime", NodeKind::Retime(Box::new(RetimeParams { speed: 0.5, start: 1, ..Default::default() })), vec![Some(slide)], [0.0, 300.0]);
    let rt_blend = e.graph.add("RetimeB", NodeKind::Retime(Box::new(RetimeParams { speed: 0.5, start: 1, method: "blend".into(), ..Default::default() })), vec![Some(slide)], [0.0, 300.0]);
    // reference: the texture moved by 7.5 px (input time 1.5)
    let refx = e.graph.add("Ref", NodeKind::Transform(Box::new(TransformParams { translate: [7.5, 0.0], ..Default::default() })), vec![Some(tex)], [0.0, 400.0]);
    let at3 = e.graph.add("At3", NodeKind::Transform(Box::new(TransformParams { translate: [15.0, 0.0], ..Default::default() })), vec![Some(tex)], [0.0, 400.0]);
    let mut fails = 0;
    let mut check = |name: &str, v: f64, tol: f64| {
        let ok = v <= tol;
        fails += (!ok) as usize;
        println!("{name}: {v:.6} (tolerance {tol}) {}", if ok { "OK" } else { "DIFFERS" });
    };
    // (1) vectors at frame 3 (inside, away from the edge where the texture enters)
    e.set_frame(3);
    e.graph.rehash(&e.sources);
    let t0 = std::time::Instant::now();
    let (pw, ph, v) = e.read_pixels(vg, "forward", 200, 100, 760, 440);
    println!("vectors: {:.2} s", t0.elapsed().as_secs_f64());
    let n = (pw * ph) as f64;
    let mean = |k: usize| v.iter().map(|p| p[k] as f64).sum::<f64>() / n;
    check("VectorGenerator: motion towards the next frame, x (expected +5 px)", (mean(0) - 5.0).abs(), 0.1);
    check("VectorGenerator: y (expected 0)", mean(1).abs(), 0.1);
    check("VectorGenerator: towards the previous frame, x (expected −5 px)", (mean(2) + 5.0).abs(), 0.1);
    // (2) Retime at output frame 2 → input time 1.5
    e.set_frame(2);
    e.graph.rehash(&e.sources);
    let inner = |e: &mut adam_engine::Engine, n| e.read_luma(n, 200, 100, 760, 440).data;
    let t0 = std::time::Instant::now();
    let rm = inner(&mut e, rt);
    println!("retime (motion): {:.2} s", t0.elapsed().as_secs_f64());
    let rb = inner(&mut e, rt_blend);
    let rr = inner(&mut e, refx);
    let (dm, db) = (mad(&rm, &rr), mad(&rb, &rr));
    println!("difference from the real motion: by motion {dm:.6}, by blend {db:.6}");
    check("Retime by motion = in-between frame (mean difference)", dm, 2e-3);
    check("Retime by motion far better than the blend (ratio)", dm / db.max(1e-9), 0.2);
    // (3) output frame 5 → input frame 3 exactly
    e.set_frame(5);
    e.graph.rehash(&e.sources);
    let r3 = inner(&mut e, rt);
    let a3 = inner(&mut e, at3);
    check("Retime on a frame = the input frame (mean difference)", mad(&r3, &a3), 1e-6);
    println!("{}", if fails == 0 { "RETIME: CONFORMING" } else { "RETIME: DIFFERENCES" });
    Ok(())
}
