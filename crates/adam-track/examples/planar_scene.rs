//! planar_scene: tracks a PlanarTracker of a saved scene again, from its base frame forward, the
//! way the interface does, and says how far it went and why it stopped.
//!
//!   planar_scene <scene.gcomp> <node name> [model folder | -] [last frame] [picture folder]
//!
//! The node's samples are dropped but its key frames. With a model folder the learned guide is
//! used (as with the node's guide set), with `-` correlation only. Every 12 frames and on the
//! last ones, a picture of the area around the outline (the outline drawn on it: green the new
//! run, orange the saved one where it has a sample) goes to the picture folder (PPM).
use adam_engine::planar::PlanarRun;
use adam_engine::tracker::{PointGuide, StepRun};
use adam_engine::{Graph, NodeKind};
use std::sync::{Arc, Mutex};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        anyhow::bail!("usage: planar_scene <scene.gcomp> <node name> [model folder | -] [last frame] [picture folder]");
    }
    let model_dir = a.get(3).filter(|s| *s != "-").cloned();
    let last_frame: Option<i32> = a.get(4).and_then(|s| s.parse().ok());
    let pics = a.get(5).map(std::path::PathBuf::from);
    if let Some(p) = &pics {
        std::fs::create_dir_all(p)?;
    }
    let (mut e, _, gpu) = adam_render::headless_engine(6000)?;
    e.graph = Graph::load(std::path::Path::new(&a[1]))?;
    e.resolve_reads();
    let node = e.graph.ids().find(|&i| e.graph.get(i).is_some_and(|n| n.name == a[2])).ok_or_else(|| anyhow::anyhow!("no node {}", a[2]))?;
    let Some(NodeKind::PlanarTracker(saved)) = e.graph.get(node).map(|n| n.kind.clone()) else { anyhow::bail!("{} is not a PlanarTracker", a[2]) };
    let base = saved.base;
    let input = e.graph.passthrough(node).ok_or_else(|| anyhow::anyhow!("no input"))?;
    let (w, h) = e.graph.size(input, &e.sources);
    let last_frame = last_frame.unwrap_or_else(|| e.frame_range().map_or(base + 400, |r| r.1));
    if let Some(NodeKind::PlanarTracker(pp)) = e.graph.get_mut(node).map(|n| &mut n.kind) {
        pp.samples.retain(|_, s| s.key);
    }
    let guide: Option<Box<dyn PointGuide>> = match &model_dir {
        Some(d) => {
            let mut m = adam_track::Model::load(std::path::Path::new(d))?;
            m.warm()?;
            Some(Box::new(adam_track::Guide::new(Arc::new(Mutex::new(m)))))
        }
        None => None,
    };
    println!("{} ({w} × {h}, {gpu}), base {base}, to {last_frame}, {}", a[2], if model_dir.is_some() { "with the learned guide" } else { "correlation only" });
    e.set_frame(base);
    let t0 = std::time::Instant::now();
    let mut run = PlanarRun::start(&mut e, node, base, 1, guide).ok_or_else(|| anyhow::anyhow!("the run does not start"))?;
    let area0 = outline_area(&e, node, base);
    let mut stopped = None;
    let mut f = base;
    while f < last_frame {
        f += 1;
        e.set_frame(f);
        if !run.step(&mut e) {
            stopped = Some(f);
            break;
        }
        if let Some(p) = &pics {
            if (f - base) % 12 == 0 {
                picture(&mut e, node, input, &saved, f, p)?;
            }
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let NodeKind::PlanarTracker(pp) = e.graph.get(node).unwrap().kind.clone() else { unreachable!() };
    let done = *pp.samples.keys().next_back().unwrap_or(&base);
    let n = (done - base).max(1);
    println!("tracked {base}..{done} ({} samples, {:.0} ms a frame)", pp.samples.len(), dt * 1e3 / n as f64);
    match stopped {
        Some(s) => println!("stopped at frame {s}"),
        None => println!("reached the last frame"),
    }
    println!("  templates read again: {}, second tries that kept it going: {}", run.regrabs, run.rescues);
    for l in run.lost() {
        println!("  why: {:?} at {}", l.why, l.frame);
    }
    for (name, g) in run.gaps() {
        println!("  frames without a sample {name}: {g}");
    }
    if let (_, Some(why)) = run.guide() {
        println!("  the guide stopped: {why}");
    }
    let errs: Vec<f32> = pp.samples.values().map(|s| s.error).collect();
    println!("  error: mean {:.4}, max {:.4}", errs.iter().sum::<f32>() / errs.len().max(1) as f32, errs.iter().copied().fold(0.0, f32::max));
    // the outline's size along the run
    let mut line = String::from("  outline area (share of the base):");
    for fr in (base..=done).step_by(24).chain(std::iter::once(done)) {
        if pp.samples.contains_key(&fr) {
            line += &format!(" {fr}:{:.2}", outline_area(&e, node, fr) / area0);
        }
    }
    println!("{line}");
    // against the saved run, where both have a sample
    let poly = pp.region.clone();
    let mut worst = (0.0f32, base);
    for (fr, _) in saved.samples.iter() {
        if !pp.samples.contains_key(fr) {
            continue;
        }
        for p in &poly {
            let (x, y) = (pp.map(*fr, *p), saved.map(*fr, *p));
            let d = ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2)).sqrt();
            if d > worst.0 {
                worst = (d, *fr);
            }
        }
    }
    println!("  largest corner distance to the saved run: {:.1} px (frame {})", worst.0, worst.1);
    if let Some(p) = &pics {
        for fr in (done - 2).max(base)..=done {
            e.set_frame(fr);
            picture(&mut e, node, input, &saved, fr, p)?;
        }
    }
    // there and back: tracked backward from the last frame reached to the base, the corners
    // at the base against where they were drawn (PLANAR_BACK set)
    if std::env::var_os("PLANAR_BACK").is_some() && done > base {
        let fwd = pp.clone();
        if let Some(NodeKind::PlanarTracker(p)) = e.graph.get_mut(node).map(|n| &mut n.kind) {
            p.samples.retain(|f, _| *f == done);
            if let Some(s) = p.samples.get_mut(&done) {
                s.key = true;
            }
        }
        e.set_frame(done);
        let mut back = PlanarRun::start(&mut e, node, done, -1, None).ok_or_else(|| anyhow::anyhow!("the backward run does not start"))?;
        let mut fr = done;
        while fr > base {
            fr -= 1;
            e.set_frame(fr);
            if !back.step(&mut e) {
                println!("backward: stopped at frame {fr} {:?}", back.lost());
                break;
            }
        }
        let NodeKind::PlanarTracker(bp) = e.graph.get(node).unwrap().kind.clone() else { unreachable!() };
        for probe in [base, base + (done - base) / 4, base + (done - base) / 2, base + 3 * (done - base) / 4] {
            if !bp.samples.contains_key(&probe) {
                continue;
            }
            let d = poly.iter().map(|p| {
                let (x, y) = (bp.map(probe, *p), fwd.map(probe, *p));
                ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2)).sqrt()
            }).fold(0.0f32, f32::max);
            let size = outline_area(&e, node, probe).sqrt();
            println!("  there and back at {probe}: corners {d:.1} px apart (outline about {size:.0} px across)");
        }
    }
    // the samples, for a later look (frame, 9 entries, error)
    if let Some(p) = &pics {
        let mut s = String::new();
        for (fr, sm) in &pp.samples {
            s += &format!("{fr} {} {}\n", sm.h.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "), sm.error);
        }
        std::fs::write(p.join("samples.txt"), s)?;
    }
    Ok(())
}

fn outline_area(e: &adam_engine::Engine, node: usize, f: i32) -> f64 {
    let Some(NodeKind::PlanarTracker(pp)) = e.graph.get(node).map(|n| &n.kind) else { return 1.0 };
    let q = pp.region_at(f);
    let n = q.len();
    ((0..n).map(|i| q[i][0] as f64 * q[(i + 1) % n][1] as f64 - q[(i + 1) % n][0] as f64 * q[i][1] as f64).sum::<f64>() / 2.0).abs()
}

/// The area around the outline at frame f (the engine there), outlines drawn, as a PPM.
fn picture(e: &mut adam_engine::Engine, node: usize, input: usize, saved: &adam_engine::PlanarParams, f: i32, dir: &std::path::Path) -> anyhow::Result<()> {
    let Some(NodeKind::PlanarTracker(pp)) = e.graph.get(node).map(|n| n.kind.clone()) else { return Ok(()) };
    let (_, h) = e.graph.size(input, &e.sources);
    let hf = h as f32;
    let now: Vec<[f32; 2]> = pp.region_at(f).iter().map(|p| [p[0], hf - p[1]]).collect();
    let old: Option<Vec<[f32; 2]>> = saved.samples.contains_key(&f).then(|| saved.region_at(f).iter().map(|p| [p[0], hf - p[1]]).collect());
    let xs = now.iter().map(|p| p[0]);
    let ys = now.iter().map(|p| p[1]);
    let (x0, x1) = (xs.clone().fold(f32::MAX, f32::min), xs.fold(f32::MIN, f32::max));
    let (y0, y1) = (ys.clone().fold(f32::MAX, f32::min), ys.fold(f32::MIN, f32::max));
    let m = 0.5 * (x1 - x0).max(y1 - y0);
    let (bx0, by0, bx1, by1) = ((x0 - m).max(0.0) as i32, (y0 - m).max(0.0) as i32, (x1 + m) as i32, (y1 + m) as i32);
    let img = e.read_luma(input, bx0, by0, bx1, by1);
    let (iw, ih) = (img.w as usize, img.h as usize);
    let mut rgb: Vec<u8> = img.data.iter().flat_map(|v| {
        let g = (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
        [g, g, g]
    }).collect();
    let mut draw = |poly: &[[f32; 2]], c: [u8; 3]| {
        let n = poly.len();
        for i in 0..n {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            let steps = ((b[0] - a[0]).abs().max((b[1] - a[1]).abs()) as usize).max(1);
            for s in 0..=steps {
                let t = s as f32 / steps as f32;
                let (x, y) = ((a[0] + (b[0] - a[0]) * t) as i32 - img.x0, (a[1] + (b[1] - a[1]) * t) as i32 - img.y0);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1)] {
                    let (px, py) = (x + dx, y + dy);
                    if px >= 0 && py >= 0 && (px as usize) < iw && (py as usize) < ih {
                        let k = 3 * (py as usize * iw + px as usize);
                        rgb[k..k + 3].copy_from_slice(&c);
                    }
                }
            }
        }
    };
    if let Some(o) = &old {
        draw(o, [255, 140, 0]);
    }
    draw(&now, [0, 255, 120]);
    let mut out = format!("P6\n{iw} {ih}\n255\n").into_bytes();
    out.extend_from_slice(&rgb);
    std::fs::write(dir.join(format!("f{f}.ppm")), out)?;
    Ok(())
}
