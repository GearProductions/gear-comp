//! camtrack_bench: the test bench on rendered plates. Each synthetic shot of `adam_solve::synth`
//! is drawn (half resolution, 960 × 540: the scene's points as soft dots), tracked
//! automatically like the CameraTracker does, then solved with the focal length unknown. The
//! table gives the 2D tracking drift against the true projections and the solve against the
//! known camera.
//!
//! cargo run --release -p adam-engine --example camtrack_bench [-- <shot name start>] [--verbose]

use adam_engine::camtrack::{render_synthetic, AutoSettings, AutoTrack, AutoTracker, CameraTrackerParams};
use adam_solve::synth::{measure, shot, Case, Corruption};

fn main() {
    let verbose = std::env::args().any(|a| a == "--verbose");
    let only = std::env::args().skip(1).find(|a| !a.starts_with("--"));
    println!("| shot | tracks | checked | drift median px | drift 90 % px | drifted > 2 px | solved tracks checked | their drift median px | 90 % px | drifted > 2 px | mode | frames | rms px | position % | rotation ° | focal % | focal σ % | time s |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    let scale = 2u32;
    for case in Case::ALL {
        if only.as_ref().is_some_and(|o| !case.name().starts_with(o.as_str())) {
            continue;
        }
        let s = shot(case, Corruption { noise: 0.0, outliers: 0.0, moving: 0.0 }, 7);
        let (w, h) = (s.width / scale, s.height / scale);
        let ids: Vec<usize> = (0..s.points.len()).collect();
        let params = CameraTrackerParams { features: 300, ..Default::default() };
        let t0 = std::time::Instant::now();
        let mut at = AutoTracker::new(AutoSettings::for_plate(&params, w, h), h);
        for f in 0..s.poses.len() {
            at.feed(f as i32 + 1, &render_synthetic(&s, f, scale, &ids), None);
        }
        let mut k = s.k;
        k.f /= scale as f64;
        k.cx /= scale as f64;
        k.cy /= scale as f64;
        let proj = |j: usize, f: i32| s.poses[(f - 1) as usize].project(&k, &s.points[j]).map(|q| [q[0] as f32, h as f32 - q[1] as f32]);
        // tracking drift: each track against the dot it started on, for the tracks that started
        // on one dot alone (dots drawn over each other blend): (checked, median, 90 %, drifted)
        let errors = |tracks: &[AutoTrack], keep: &dyn Fn(usize) -> bool| {
            let (mut errs, mut drifted, mut checked) = (Vec::new(), 0, 0);
            for (ti, tr) in tracks.iter().enumerate() {
                if !keep(ti) {
                    continue;
                }
                let p0 = tr.pos[0];
                let mut near: Vec<(usize, f32)> =
                    (0..s.points.len()).filter_map(|j| proj(j, tr.first).map(|q| (j, (q[0] - p0[0]).hypot(q[1] - p0[1])))).collect();
                near.sort_by(|a, b| a.1.total_cmp(&b.1));
                let (Some(&(j, d)), second) = (near.first(), near.get(1).map_or(f32::MAX, |n| n.1)) else { continue };
                if d > 1.0 || second < 6.0 {
                    continue;
                }
                checked += 1;
                let mut worst = 0.0f32;
                // drift: the track's motion against the dot's (a corner is found at a pixel
                // centre, up to half a pixel off the dot: that offset stays and does no harm)
                let Some(q0) = proj(j, tr.first) else { continue };
                for (i, p) in tr.pos.iter().enumerate() {
                    if let Some(q) = proj(j, tr.first + i as i32) {
                        let e = (q[0] - q0[0] - p[0] + p0[0]).hypot(q[1] - q0[1] - p[1] + p0[1]);
                        errs.push(e);
                        worst = worst.max(e);
                    }
                }
                if worst > 2.0 {
                    drifted += 1;
                }
            }
            errs.sort_by(f32::total_cmp);
            let pct = |q: f64| errs.get(((errs.len() as f64 - 1.0) * q) as usize).copied().unwrap_or(f32::NAN);
            format!("{checked} | {:.3} | {:.3} | {drifted}", pct(0.5), pct(0.9))
        };
        let all = errors(&at.tracks, &|_| true);
        let n_tracks = at.tracks.len();
        let mut cp = CameraTrackerParams { tracks: at.tracks, ..params };
        let solved = cp.run_solve(w, h);
        let dt = t0.elapsed().as_secs_f64();
        let kept = match cp.solve.as_ref() {
            Some(cs) => errors(&cp.tracks, &|i| cs.points.get(i).copied().flatten().is_some()),
            None => "| | |".into(),
        };
        if verbose {
            for l in cp.solve.as_ref().map(|c| c.log.clone()).unwrap_or_default() {
                eprintln!("    {l}");
            }
        }
        let head = format!("| {} | {} | {all} | {kept} |", case.name(), n_tracks);
        match (solved, cp.solve.as_ref()) {
            (Ok(()), Some(cs)) => {
                let mut sol = adam_solve::Solution {
                    k: cs.intrinsics(),
                    rms: cs.rms,
                    rotation_only: cs.rotation_only,
                    points: vec![None; s.points.len()],
                    ..Default::default()
                };
                for f in cs.poses.keys() {
                    sol.poses.insert(*f, cs.pose(*f).unwrap());
                }
                // the truth at half resolution
                let mut sh = s;
                sh.k = k;
                let m = measure(&sh, &sol);
                println!(
                    "{head} {} | {}/{} | {:.3} | {:.3} | {:.3} | {:.2} | {:.2} | {:.1} |",
                    if m.rotation_only { "rotation" } else { "general" },
                    m.frames_solved,
                    m.frames,
                    m.rms,
                    m.position_pct,
                    m.rotation_deg,
                    m.focal_pct,
                    100.0 * cs.focal_sigma / cs.focal,
                    dt
                );
            }
            (r, _) => println!("{head} failed: {} | | | | | | | {:.1} |", r.err().unwrap_or_default(), dt),
        }
    }
}
