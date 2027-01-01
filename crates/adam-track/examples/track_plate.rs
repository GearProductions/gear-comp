//! track_plate: the Tracker on a real picture moved by a known motion, by correlation only and
//! with the learned guide, against the truth.
//!
//!   track_plate <picture.exr> <model folder> [frames]
//!
//! The picture slides, turns and grows (a Transform, so the true position of every point is
//! known), and a flat disk passes over the first track for six frames (an Expression after the
//! Transform). Four tracks are placed on the most textured spots. For each run: the frames each
//! track got a position on, its largest and mean distance to the truth, the time per frame. Then
//! a PlanarTracker on a square around the first track (the disk covers part of it): the frames
//! tracked and the corners' distance to the truth.
use adam_engine::planar::{PlanarParams, PlanarRun};
use adam_engine::tracker::{PointGuide, StepRun, TrackRun};
use adam_engine::{NodeKind, Track, TrackSample, TransformParams};
use std::sync::{Arc, Mutex};

fn motion(f: i32, w: u32, h: u32) -> TransformParams {
    let t = (f - 1) as f32;
    TransformParams {
        translate: [9.0 * t, -4.0 * t + 12.0 * (t * 0.3).sin()],
        rotate: 0.2 * t,
        scale: [1.0 + 0.002 * t; 2],
        center: Some([w as f32 / 2.0, h as f32 / 2.0]),
        ..Default::default()
    }
}

fn truth(p: [f32; 2], f: i32, w: u32, h: u32) -> [f32; 2] {
    let m0 = adam_engine::warp::transform_matrix(&motion(1, w, h), w, h);
    let mf = adam_engine::warp::transform_matrix(&motion(f, w, h), w, h);
    let src = adam_engine::warp::apply(&adam_engine::warp::inv(&m0).unwrap(), [p[0] as f64, p[1] as f64]);
    let q = adam_engine::warp::apply(&mf, src);
    [q[0] as f32, q[1] as f32]
}

const OCCLUDED: std::ops::RangeInclusive<i32> = 14..=19;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let (pic, model_dir) = (args.get(1).expect("picture.exr"), args.get(2).expect("model folder"));
    let frames: i32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(40);
    let mut model = adam_track::Model::load(std::path::Path::new(model_dir))?;
    let t0 = std::time::Instant::now();
    model.warm()?;
    println!("model {} ({} px), warmed in {:.1} s", model.dir.display(), model.info.resolution, t0.elapsed().as_secs_f64());
    let model = Arc::new(Mutex::new(model));
    for guided in [false, true] {
        run(pic, frames, guided.then(|| model.clone()))?;
    }
    Ok(())
}

fn run(pic: &str, frames: i32, model: Option<Arc<Mutex<adam_track::Model>>>) -> anyhow::Result<()> {
    let (mut e, _, gpu) = adam_render::headless_engine(4000)?;
    e.sources.push(adam_engine::Source::open_exr(std::path::Path::new(pic), None)?);
    let rd = e.graph.add("Read", NodeKind::read(0, pic.to_string()), vec![], [0.0, 0.0]);
    let (w, h) = e.graph.size(rd, &e.sources);
    let tf = e.graph.add("Move", NodeKind::Transform(Box::new(motion(1, w, h))), vec![Some(rd)], [0.0, 100.0]);
    let disk = e.graph.add("Disk", NodeKind::Expression(Box::default()), vec![Some(tf), None], [0.0, 200.0]);
    let tk = e.graph.add("Tracker", NodeKind::Tracker(Box::default()), vec![Some(disk)], [0.0, 300.0]);
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    // the four most textured spots, apart from each other (minimum eigenvalue of the structure
    // tensor over the pattern)
    let img = e.read_luma(rd, 0, 0, w as i32, h as i32);
    let at = |x: i32, y: i32| img.data[(y * w as i32 + x) as usize];
    let m = (w.min(h) / 6) as i32;
    let mut cands: Vec<(f32, i32, i32)> = Vec::new();
    for cy in (m..h as i32 - m).step_by(12) {
        for cx in (m..w as i32 - m).step_by(12) {
            let (mut a, mut b, mut c) = (0f32, 0f32, 0f32);
            for y in cy - 15..=cy + 15 {
                for x in cx - 15..=cx + 15 {
                    let (gx, gy) = (at(x + 1, y) - at(x - 1, y), at(x, y + 1) - at(x, y - 1));
                    a += gx * gx;
                    b += gx * gy;
                    c += gy * gy;
                }
            }
            cands.push((0.5 * (a + c) - (0.25 * (a - c) * (a - c) + b * b).sqrt(), cx, cy));
        }
    }
    cands.sort_by(|p, q| q.0.total_cmp(&p.0));
    let mut picks: Vec<(i32, i32)> = Vec::new();
    for (_, x, y) in &cands {
        if picks.iter().all(|(px, py)| (px - x).abs() + (py - y).abs() > (w / 5) as i32) {
            picks.push((*x, *y));
        }
        if picks.len() == 4 {
            break;
        }
    }
    let starts: Vec<[f32; 2]> = picks.iter().map(|(x, y)| [*x as f32 + 0.5, h as f32 - (*y as f32 + 0.5)]).collect();
    if let Some(NodeKind::Tracker(tp)) = e.graph.get_mut(tk).map(|n| &mut n.kind) {
        for (i, p) in starts.iter().enumerate() {
            let mut tr = Track::sized_for(format!("track{}", i + 1), w, h);
            tr.samples.insert(1, TrackSample { pos: *p, error: 0.0, key: true });
            tp.tracks.push(tr);
        }
    }
    // the disk follows the first track's true position (the motion of `motion`, identity at
    // frame 1), one program for the whole shot
    let (c, p) = ([w as f32 / 2.0, h as f32 / 2.0], starts[0]);
    let program = format!(
        "t = frame - 1
th = radians(0.2 * t); s = 1 + 0.002 * t
qx = {cx} + 9 * t + s * (cos(th) * ({px} - {cx}) - sin(th) * ({py} - {cy}))
qy = {cy} - 4 * t + 12 * sin(0.3 * t) + s * (sin(th) * ({px} - {cx}) + cos(th) * ({py} - {cy}))
disk = step({a} - 0.5, frame) * step(frame, {b} + 0.5) * clamp(60 - hypot(x - qx, y - qy), 0, 1)
r = mix(r, 0.18, disk); g = mix(g, 0.18, disk); b = mix(b, 0.18, disk)",
        cx = c[0],
        cy = c[1],
        px = p[0],
        py = p[1],
        a = OCCLUDED.start(),
        b = OCCLUDED.end()
    );
    if let Some(n) = e.graph.get_mut(disk) {
        n.kind = NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program, ..Default::default() }));
    }
    e.graph.rehash(&e.sources);
    if let Some(NodeKind::Expression(ep)) = e.graph.get(disk).map(|n| n.kind.clone()) {
        e.expr_compile(&ep, tf).expect("disk program");
    }
    // each frame: the motion set, then tracked
    let set = |e: &mut adam_engine::Engine, f: i32| {
        if let Some(n) = e.graph.get_mut(tf) {
            n.kind = NodeKind::Transform(Box::new(motion(f, w, h)));
        }
        e.set_frame(f);
        e.graph.rehash(&e.sources);
    };
    set(&mut e, 1);
    let planar_guide: Option<Box<dyn PointGuide>> = model.clone().map(|m| Box::new(adam_track::Guide::new(m)) as Box<dyn PointGuide>);
    let guide: Option<Box<dyn PointGuide>> = model.map(|m| Box::new(adam_track::Guide::new(m)) as Box<dyn PointGuide>);
    let guided = guide.is_some();
    let mut run = TrackRun::start(&mut e, tk, &[0, 1, 2, 3], 1, 1, guide).expect("start");
    let t0 = std::time::Instant::now();
    let mut n = 0;
    for f in 2..=frames {
        set(&mut e, f);
        n += 1;
        if !run.step(&mut e) {
            break;
        }
    }
    let per = t0.elapsed().as_secs_f64() / n.max(1) as f64;
    println!("\n== {} ({w} × {h}, {gpu}): {:.0} ms a frame", if guided { "with the learned guide" } else { "correlation only" }, per * 1e3);
    if let (_, Some(why)) = run.guide() {
        println!("   the guide stopped: {why}");
    }
    for l in run.lost() {
        println!("   {} stopped at frame {} ({:?})", l.name, l.frame, l.why);
    }
    let NodeKind::Tracker(tp) = e.graph.get(tk).unwrap().kind.clone() else { unreachable!() };
    for (i, tr) in tp.tracks.iter().enumerate() {
        let d: Vec<f32> = tr.samples.iter().map(|(f, s)| {
            let q = truth(starts[i], *f, w, h);
            ((s.pos[0] - q[0]).powi(2) + (s.pos[1] - q[1]).powi(2)).sqrt()
        }).collect();
        let missing: Vec<i32> = (1..=frames).filter(|f| !tr.samples.contains_key(f)).collect();
        println!(
            "   {}: {} of {frames} frames, distance to the truth max {:.3} px, mean {:.3} px; without a position: {:?}",
            tr.name,
            tr.samples.len(),
            d.iter().copied().fold(0.0, f32::max),
            d.iter().sum::<f32>() / d.len().max(1) as f32,
            missing
        );
    }
    // the planar tracker on a square around the first track
    let (cx, cy) = (starts[0][0], starts[0][1]);
    let sq = [[cx - 150.0, cy - 150.0], [cx + 150.0, cy - 150.0], [cx + 150.0, cy + 150.0], [cx - 150.0, cy + 150.0]];
    let pt = e.graph.add("Planar", NodeKind::PlanarTracker(Box::new(PlanarParams { region: sq.to_vec(), surface: sq, set: true, base: 1, ..Default::default() })), vec![Some(disk)], [200.0, 300.0]);
    set(&mut e, 1);
    let t0 = std::time::Instant::now();
    let mut prun = PlanarRun::start(&mut e, pt, 1, 1, planar_guide).expect("planar start");
    let mut n = 0;
    for f in 2..=frames {
        set(&mut e, f);
        n += 1;
        if !prun.step(&mut e) {
            println!("   planar: lost at frame {f}");
            break;
        }
    }
    let NodeKind::PlanarTracker(pp) = e.graph.get(pt).unwrap().kind.clone() else { unreachable!() };
    let d: Vec<f32> = pp
        .samples
        .keys()
        .map(|f| sq.iter().map(|c| {
            let (a, b) = (pp.map(*f, *c), truth(*c, *f, w, h));
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
        }).fold(0.0, f32::max))
        .collect();
    let missing: Vec<i32> = (1..=frames).filter(|f| !pp.samples.contains_key(f)).collect();
    println!(
        "   planar: {} of {frames} frames ({:.0} ms a frame), corners' distance to the truth max {:.3} px, mean {:.3} px; without a sample: {:?}",
        pp.samples.len(),
        t0.elapsed().as_secs_f64() * 1e3 / n.max(1) as f64,
        d.iter().copied().fold(0.0, f32::max),
        d.iter().sum::<f32>() / d.len().max(1) as f32,
        missing
    );
    Ok(())
}
