//! The Tracker with a learned guide, on a synthetic shot whose motion is known exactly: a smooth
//! texture sliding (Expression node, exact at every frame), and a flat disk that covers the
//! first track from frame 12 to 15. A stand-in guide gives the true positions off by a few
//! pixels (as a model looking at a 512-pixel picture would) and the first point hidden on those
//! frames. Without the guide the first track stops at the disk; with it, the frames under the
//! disk get no position and the track comes back after it, as precise as before.
use adam_engine::tracker::{PointGuide, StepRun, TrackRun};
use adam_engine::{Engine, NodeKind, Track, TrackSample};

const W: u32 = 1024;
const H: u32 = 576;
const FRAMES: i32 = 24;
/// The tracks' positions at frame 1 (y up).
const STARTS: [[f32; 2]; 2] = [[300.5, 376.5], [700.5, 226.5]];

/// True position at frame f of a point at `p` on frame 1 (y up).
fn truth(p: [f32; 2], f: i32) -> [f32; 2] {
    let t = (f - 1) as f32;
    [p[0] + 3.7 * t, p[1] - 2.3 * t + 4.0 * (t * 0.4).sin()]
}

fn occluded(f: i32) -> bool {
    (12..=15).contains(&f)
}

/// The stand-in guide: the truth (y down) off by up to 5 px, the first point hidden under the disk.
struct Guide {
    pts: usize,
}

impl PointGuide for Guide {
    fn start(&mut self, _: &mut Engine, _: usize, points: &[[f32; 2]]) -> Result<(), String> {
        self.pts = points.len();
        Ok(())
    }
    fn step(&mut self, e: &mut Engine, _: usize) -> Result<Vec<([f32; 2], bool)>, String> {
        let f = e.graph.frame;
        Ok((0..self.pts)
            .map(|i| {
                let q = truth(STARTS[i], f);
                let off = [5.0 * (f as f32 * 1.7 + i as f32).sin(), 4.0 * (f as f32 * 0.9).cos()];
                ([q[0] + off[0], H as f32 - q[1] + off[1]], !(i == 0 && occluded(f)))
            })
            .collect())
    }
}

/// Tracks the shot; returns the run's lost tracks count and, per track, the frames that got a
/// position and the largest distance to the truth.
fn run(guided: bool) -> (usize, Vec<(Vec<i32>, f32)>) {
    let (mut e, _, _) = adam_render::headless_engine(2000).expect("engine");
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let program = format!(
        "t = frame - 1
su = x - 3.7 * t; sv = y + 2.3 * t - 4 * sin(0.4 * t)
l = 0.5 + 0.2 * sin(su * 0.21 + 1.3) * cos(sv * 0.17) + 0.15 * sin((su + sv) * 0.11) + 0.1 * cos(su * 0.05 - sv * 0.31)
disk = step(11.5, frame) * step(frame, 15.5) * clamp(70 - hypot(su - {u}, sv - {v}), 0, 1)
l = mix(l, 0.3, disk)
r = l; g = l; b = l; a = 1",
        u = STARTS[0][0],
        v = STARTS[0][1]
    );
    let shot = e.graph.add("Shot", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program, ..Default::default() })), vec![Some(rd), None], [0.0, 100.0]);
    let tk = e.graph.add("Tracker", NodeKind::Tracker(Box::default()), vec![Some(shot)], [0.0, 200.0]);
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    if let Some(NodeKind::Expression(ep)) = e.graph.get(shot).map(|n| n.kind.clone()) {
        e.expr_compile(&ep, rd).expect("shot program");
    }
    if let Some(NodeKind::Tracker(tp)) = e.graph.get_mut(tk).map(|n| &mut n.kind) {
        for (i, p) in STARTS.iter().enumerate() {
            let mut tr = Track { name: format!("track{}", i + 1), ..Default::default() };
            tr.samples.insert(1, TrackSample { pos: *p, error: 0.0, key: true });
            tp.tracks.push(tr);
        }
    }
    let guide: Option<Box<dyn PointGuide>> = if guided { Some(Box::new(Guide { pts: 0 })) } else { None };
    let mut run = TrackRun::start(&mut e, tk, &[0, 1], 1, 1, guide).expect("start");
    for f in 2..=FRAMES {
        e.set_frame(f);
        if !run.step(&mut e) {
            break;
        }
    }
    assert_eq!(run.guide(), (guided, None));
    let NodeKind::Tracker(tp) = e.graph.get(tk).unwrap().kind.clone() else { unreachable!() };
    let per = tp
        .tracks
        .iter()
        .enumerate()
        .map(|(i, tr)| {
            let frames: Vec<i32> = tr.samples.keys().copied().collect();
            let worst = tr.samples.iter().map(|(f, s)| ((s.pos[0] - truth(STARTS[i], *f)[0]).powi(2) + (s.pos[1] - truth(STARTS[i], *f)[1]).powi(2)).sqrt()).fold(0.0, f32::max);
            (frames, worst)
        })
        .collect();
    (run.lost().len(), per)
}

#[test]
fn the_guide_carries_a_track_through_an_occlusion() {
    if let Err(e) = adam_render::headless_engine(64) {
        eprintln!("no graphics device ({e}): skipped");
        return;
    }
    // without the guide: the first track stops under the disk
    let (lost, per) = run(false);
    assert_eq!(lost, 1, "{per:?}");
    assert!(*per[0].0.last().unwrap() < 12, "{:?}", per[0].0);
    assert_eq!(per[1].0.len(), FRAMES as usize);
    // with it: no position under the disk, every other frame tracked, as precise as the second
    let (lost, per) = run(true);
    assert_eq!(lost, 0);
    let want: Vec<i32> = (1..=FRAMES).filter(|f| !occluded(*f)).collect();
    assert_eq!(per[0].0, want);
    assert_eq!(per[1].0.len(), FRAMES as usize);
    assert!(per[0].1 < 0.15 && per[1].1 < 0.15, "{per:?}");
}
