//! track_check: the Tracker on a synthetic shot whose motion is known exactly. A smooth texture
//! moves (translation, rotation, zoom, frame by frame), each frame computed exactly by an
//! Expression node (no resampling, so the true positions are exact); two tracks are placed
//! on the most textured spots (Shi-Tomasi score) and tracked with `TrackRun`, like the
//! interface does. Checks: tracked positions against the true ones, the match-move transform
//! against the true one, and stabilize (the image brought back onto frame 1).
use adam_engine::tracker::TrackRun;
use adam_engine::{NodeKind, Track, TrackSample, TransformParams};

const W: u32 = 1024;
const H: u32 = 576;
const FRAMES: i32 = 30;

/// True motion at frame f (y up), around the image centre; `rs`: with rotation and zoom.
fn motion_rs(f: i32, rs: bool) -> TransformParams {
    let t = (f - 1) as f32;
    let k = if rs { 1.0 } else { 0.0 };
    TransformParams {
        translate: [3.7 * t, -2.3 * t + 4.0 * (t * 0.4).sin()],
        rotate: 0.25 * t * k,
        scale: [1.0 + 0.003 * t * k; 2],
        center: Some([W as f32 / 2.0, H as f32 / 2.0]),
        ..Default::default()
    }
}

fn main() -> anyhow::Result<()> {
    let mut fails = 0;
    for (warp, rs) in [("translate", false), ("translate_rotate_scale", true), ("translate", true)] {
        println!("== type {warp}, motion {}", if rs { "translation + rotation + zoom" } else { "translation" });
        let (w, mm, mad, lost) = case(warp, rs)?;
        // translation only on a turning / zooming shot: shown for information, not judged
        let judged = !(warp == "translate" && rs);
        let ok = !lost && w < 0.15 && mm < 0.3 && mad < 0.02;
        if judged {
            fails += (!ok) as usize;
            println!("   {}", if ok { "OK" } else { "DIFFERS" });
        } else {
            println!("   (for information: the pattern turns and grows, translation alone drifts)");
        }
    }
    println!("{}", if fails == 0 { "TRACKER: CONFORMING" } else { "TRACKER: DIFFERENCES" });
    Ok(())
}

fn case(warp: &str, rs: bool) -> anyhow::Result<(f32, f32, f64, bool)> {
    let motion = |f: i32| motion_rs(f, rs);
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    // the moving shot, computed exactly at each frame (no resampling): a smooth texture seen
    // through the inverse of the motion
    let k = if rs { 1.0 } else { 0.0 };
    let program = format!(
        "t = frame - 1
dx = 3.7 * t; dy = -2.3 * t + 4 * sin(0.4 * t)
th = radians(0.25 * t * {k}); sc = 1 + 0.003 * t * {k}
px = x - {cx} - dx; py = y - {cy} - dy
su = (cos(th) * px + sin(th) * py) / sc + {cx}
sv = (-sin(th) * px + cos(th) * py) / sc + {cy}
l = 0.5 + 0.2 * sin(su * 0.21 + 1.3) * cos(sv * 0.17) + 0.15 * sin((su + sv) * 0.11) + 0.1 * cos(su * 0.05 - sv * 0.31) + 0.25 * exp(-((su - 300) * (su - 300) + (sv - 200) * (sv - 200)) / 800) - 0.2 * exp(-((su - 700) * (su - 700) + (sv - 350) * (sv - 350)) / 1200)
r = l; g = l; b = l; a = 1",
        cx = W / 2,
        cy = H / 2
    );
    let tf = e.graph.add("Shot", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program, ..Default::default() })), vec![Some(rd), None], [0.0, 100.0]);
    let tk = e.graph.add("Tracker", NodeKind::Tracker(Box::new(adam_engine::TrackerParams { warp: warp.into(), ..Default::default() })), vec![Some(tf)], [0.0, 200.0]);
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    if let Some(NodeKind::Expression(ep)) = e.graph.get(tf).map(|n| n.kind.clone()) {
        if let Err(er) = e.expr_compile(&ep, rd) {
            anyhow::bail!("program of the sequence refused: line {} {}", er.line, er.msg);
        }
    }
    // most textured points (minimum eigenvalue of the structure tensor, 15 × 15 window)
    let img = e.read_luma(tf, 0, 0, W as i32, H as i32);
    let at = |x: i32, y: i32| img.data[(y * W as i32 + x) as usize];
    let mut cands: Vec<(f32, i32, i32)> = Vec::new();
    for cy in (80..H as i32 - 80).step_by(8) {
        for cx in (80..W as i32 - 80).step_by(8) {
            let (mut a, mut b, mut c) = (0.0f32, 0.0f32, 0.0f32);
            for y in cy - 7..=cy + 7 {
                for x in cx - 7..=cx + 7 {
                    let gx = at(x + 1, y) - at(x - 1, y);
                    let gy = at(x, y + 1) - at(x, y - 1);
                    a += gx * gx;
                    b += gx * gy;
                    c += gy * gy;
                }
            }
            let l = 0.5 * (a + c) - (0.25 * (a - c) * (a - c) + b * b).sqrt();
            cands.push((l, cx, cy));
        }
    }
    cands.sort_by(|p, q| q.0.total_cmp(&p.0));
    let mut picks: Vec<(i32, i32)> = Vec::new();
    for (_, x, y) in &cands {
        if picks.iter().all(|(px, py)| (px - x).abs() + (py - y).abs() > 300) {
            picks.push((*x, *y));
        }
        if picks.len() == 2 {
            break;
        }
    }
    let starts: Vec<[f32; 2]> = picks.iter().map(|(x, y)| [*x as f32 + 0.5, H as f32 - (*y as f32 + 0.5)]).collect();
    println!("tracks placed at {starts:?} (y up)");
    if let Some(NodeKind::Tracker(tp)) = e.graph.get_mut(tk).map(|n| &mut n.kind) {
        for (i, p) in starts.iter().enumerate() {
            let mut tr = Track { name: format!("track{}", i + 1), use_r: true, use_s: true, ..Default::default() };
            tr.samples.insert(1, TrackSample { pos: *p, error: 0.0, key: true });
            tp.tracks.push(tr);
        }
    }
    // true position of a frame-1 point at frame f
    let truth = |p: [f32; 2], f: i32| -> [f32; 2] {
        let m0 = adam_engine::warp::transform_matrix(&motion(1), W, H);
        let mf = adam_engine::warp::transform_matrix(&motion(f), W, H);
        let src = adam_engine::warp::apply(&adam_engine::warp::inv(&m0).unwrap(), [p[0] as f64, p[1] as f64]);
        let q = adam_engine::warp::apply(&mf, src);
        [q[0] as f32, q[1] as f32]
    };
    let mut run = TrackRun::start(&mut e, tk, &[0, 1], 1, 1, None).expect("start of the tracking");
    let mut worst = 0f32;
    let mut lost = false;
    for f in 2..=FRAMES {
        e.set_frame(f);
        if !run.step(&mut e) {
            println!("   tracks lost at frame {f}");
            lost = true;
            break;
        }
    }
    let NodeKind::Tracker(tp) = e.graph.get(tk).unwrap().kind.clone() else { unreachable!() };
    for (i, tr) in tp.tracks.iter().enumerate() {
        let (mut w, mut errmax) = (0f32, 0f32);
        for f in 1..=FRAMES {
            let (Some(s), t) = (tr.samples.get(&f), truth(starts[i], f)) else { continue };
            w = w.max(((s.pos[0] - t[0]).powi(2) + (s.pos[1] - t[1]).powi(2)).sqrt());
            errmax = errmax.max(s.error);
        }
        println!("   {}: {} frames, max difference {w:.3} px, max correlation error {errmax:.4}", tr.name, tr.samples.len());
        if std::env::var_os("TRACK_DETAIL").is_some() {
            for f in [2, 3, 5, 10, 15, 20, 25, 30] {
                if let Some(s) = tr.samples.get(&f) {
                    let t = truth(starts[i], f);
                    println!("      frame {f:>2}: difference ({:+.3}, {:+.3}) px", s.pos[0] - t[0], s.pos[1] - t[1]);
                }
            }
        }
        worst = worst.max(w);
    }
    // match-move: transform from frame 1 to frame 30, against the true one
    let mut tp_mm = tp.clone();
    tp_mm.mode = "matchmove".into();
    tp_mm.reference_frame = 1;
    let mm = adam_engine::warp::transform_matrix(&tp_mm.transform_at(FRAMES), W, H);
    let mut mm_err = 0f32;
    for p in [[200.0f32, 150.0], [800.0, 400.0], [512.0, 288.0]] {
        let a = adam_engine::warp::apply(&mm, [p[0] as f64, p[1] as f64]);
        let b = truth(p, FRAMES);
        mm_err = mm_err.max(((a[0] as f32 - b[0]).powi(2) + (a[1] as f32 - b[1]).powi(2)).sqrt());
    }
    println!("   match-move (frame {FRAMES}): max difference {mm_err:.3} px on three points of the image");
    // stabilize: the tracker output at frame 30 ≈ the input at frame 1 (centre of the image)
    if let Some(NodeKind::Tracker(t)) = e.graph.get_mut(tk).map(|n| &mut n.kind) {
        t.mode = "stabilize".into();
        t.reference_frame = 1;
    }
    let stab = e.read_luma(tk, 312, 188, 712, 388);
    e.set_frame(1);
    let refi = e.read_luma(tf, 312, 188, 712, 388);
    let mut mad = 0f64;
    for (a, b) in stab.data.iter().zip(&refi.data) {
        mad += (a - b).abs() as f64;
    }
    mad /= stab.data.len() as f64;
    println!("   stabilize: mean difference {mad:.4} (luminance) at the centre of the image");
    Ok((worst, mm_err, mad, lost))
}
