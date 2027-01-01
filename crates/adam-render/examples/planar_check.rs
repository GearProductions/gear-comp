//! planar_check: the PlanarTracker on a synthetic shot whose motion is known exactly. A flat
//! textured surface moves in perspective (translation, rotation, zoom, increasing tilt), each
//! frame computed exactly by an Expression node; a polygon is placed on it and tracked with
//! `PlanarRun`, like the interface does. Checks: the polygon corners against the true ones at
//! every frame, the speed, and stabilize (frame 30 brought back onto frame 1).
use adam_engine::planar::PlanarRun;
use adam_engine::warp::{self, M3};
use adam_engine::{NodeKind, PlanarParams};

const W: u32 = 1024;
const H: u32 = 576;
const FRAMES: i32 = 30;

/// Image (y up, centred) → texture (centred) at frame f, as in the Expression below.
fn a_of(f: i32) -> M3 {
    let t = (f - 1) as f64;
    let th = (0.3 * t).to_radians();
    let sc = 1.0 + 0.004 * t;
    let (dx, dy) = (4.1 * t, -2.7 * t + 3.0 * (0.35 * t).sin());
    let (gg, hh) = (0.00001 * t, -0.000007 * t);
    let (c, s) = (th.cos(), th.sin());
    [[c / sc, s / sc, -(c * dx + s * dy) / sc], [-s / sc, c / sc, (s * dx - c * dy) / sc], [gg, hh, 1.0]]
}

/// True homography texture → image at frame f (y up, full-resolution pixels).
fn truth(f: i32) -> M3 {
    let (cx, cy) = (W as f64 / 2.0, H as f64 / 2.0);
    let tc = [[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]];
    let tm = [[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]];
    warp::mul(&tc, &warp::mul(&warp::inv(&a_of(f)).unwrap(), &tm))
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let program = format!(
        "t = frame - 1
th = radians(0.3 * t); sc = 1 + 0.004 * t
dx = 4.1 * t; dy = -2.7 * t + 3 * sin(0.35 * t)
gg = 0.00001 * t; hh = -0.000007 * t
px = x - {cx}; py = y - {cy}
w = gg * px + hh * py + 1
su = (cos(th) * px + sin(th) * py - (cos(th) * dx + sin(th) * dy)) / sc / w + {cx}
sv = (-sin(th) * px + cos(th) * py + (sin(th) * dx - cos(th) * dy)) / sc / w + {cy}
l = 0.5 + 0.2 * sin(su * 0.21 + 1.3) * cos(sv * 0.17) + 0.15 * sin((su + sv) * 0.11) + 0.1 * cos(su * 0.05 - sv * 0.31) + 0.25 * exp(-((su - 400) * (su - 400) + (sv - 250) * (sv - 250)) / 800) - 0.2 * exp(-((su - 640) * (su - 640) + (sv - 330) * (sv - 330)) / 1200)
r = l; g = l; b = l; a = 1",
        cx = W / 2,
        cy = H / 2
    );
    let shot = e.graph.add("Shot", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program, ..Default::default() })), vec![Some(rd), None], [0.0, 100.0]);
    let region = vec![[330.0f32, 170.0], [700.0, 160.0], [720.0, 420.0], [310.0, 400.0]];
    let pp = PlanarParams { region: region.clone(), surface: [region[0], region[1], region[2], region[3]], set: true, reference_frame: 1, ..Default::default() };
    let pt = e.graph.add("PlanarTracker", NodeKind::PlanarTracker(Box::new(pp)), vec![Some(shot)], [0.0, 200.0]);
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    if let Some(NodeKind::Expression(ep)) = e.graph.get(shot).map(|n| n.kind.clone()) {
        if let Err(er) = e.expr_compile(&ep, rd) {
            anyhow::bail!("program of the sequence refused: line {} {}", er.line, er.msg);
        }
    }
    let mut run = PlanarRun::start(&mut e, pt, 1, 1, None).expect("start of the tracking");
    let t0 = std::time::Instant::now();
    let mut lost = None;
    for f in 2..=FRAMES {
        e.set_frame(f);
        if !run.step(&mut e) {
            lost = Some(f);
            break;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let NodeKind::PlanarTracker(pp) = e.graph.get(pt).unwrap().kind.clone() else { unreachable!() };
    // the polygon corners at each frame against the true ones (frame 1 → frame f)
    let h1i = warp::inv(&truth(1)).unwrap();
    let mut worst = (0.0f64, 0);
    let mut errmax = 0f32;
    for f in 2..=FRAMES {
        let Some(s) = pp.samples.get(&f) else { continue };
        errmax = errmax.max(s.error);
        let tm = warp::mul(&truth(f), &h1i);
        for p in &region {
            let a = pp.map(f, *p);
            let b = warp::apply(&tm, [p[0] as f64, p[1] as f64]);
            let d = ((a[0] as f64 - b[0]).powi(2) + (a[1] as f64 - b[1]).powi(2)).sqrt();
            if d > worst.0 {
                worst = (d, f);
            }
        }
    }
    let frames = pp.samples.len() as i32 - 1;
    println!("{frames} frames tracked in {dt:.2} s ({:.1} frames/s), max correlation error {errmax:.4}", frames as f64 / dt.max(1e-6));
    println!("polygon corners: max difference {:.3} px (frame {})", worst.0, worst.1);
    if let Some(f) = lost {
        println!("surface lost at frame {f}");
    }
    // stabilize: the output at frame 30 ≈ the input at frame 1, inside the plane
    if let Some(NodeKind::PlanarTracker(p)) = e.graph.get_mut(pt).map(|n| &mut n.kind) {
        p.mode = "stabilize".into();
    }
    e.set_frame(FRAMES);
    let stab = e.read_luma(pt, 420, 200, 620, 360);
    e.set_frame(1);
    let refi = e.read_luma(shot, 420, 200, 620, 360);
    let mad = stab.data.iter().zip(&refi.data).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / stab.data.len() as f64;
    println!("stabilize: mean difference {mad:.4} (luminance) inside the plane");
    let ok = lost.is_none() && worst.0 < 0.15 && mad < 0.02;
    println!("{}", if ok { "PLANAR: CONFORMING" } else { "PLANAR: DIFFERENCES" });
    Ok(())
}
