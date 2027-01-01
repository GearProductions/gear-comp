//! camtrack_json: times the camera solve of a CameraTracker node saved as JSON (its node
//! details: the tracks and the settings), as the panel's Solve runs it. Prints the time, the
//! result and the progress sampled every half second (to check that the bar never stalls).
//!
//! cargo run --release -p adam-engine --example camtrack_json -- <node.json> <width> <height> [--log]
//!
//! The file may hold text around the JSON object: it is read from its first `{` to its last `}`.
//! The settings are taken at `value.kind.CameraTracker`, or at the top level.

use adam_engine::camtrack::{CameraTrackerParams, SolveProgress};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with("--")).collect();
    let show_log = std::env::args().any(|a| a == "--log");
    let (Some(path), Some(w), Some(h)) =
        (args.first(), args.get(1).and_then(|a| a.parse::<u32>().ok()), args.get(2).and_then(|a| a.parse::<u32>().ok()))
    else {
        eprintln!("usage: camtrack_json <node.json> <width> <height> [--log]");
        std::process::exit(2);
    };
    let text = std::fs::read_to_string(path).expect("read the file");
    let (a, b) = (text.find('{').expect("no JSON object"), text.rfind('}').expect("no JSON object"));
    let v: serde_json::Value = serde_json::from_str(&text[a..=b]).expect("parse the JSON");
    let node = v.pointer("/value/kind/CameraTracker").cloned().unwrap_or(v);
    let mut params: CameraTrackerParams = serde_json::from_value(node).expect("CameraTracker settings");
    let n = params.tracks.len();
    let mean = params.tracks.iter().map(|t| t.pos.len()).sum::<usize>() as f64 / n.max(1) as f64;
    println!("{n} tracks, mean length {mean:.1} frames, plate {w} × {h}, focal {}, motion {}", params.focal_mode, params.motion);
    let progress = Arc::new(SolveProgress::default());
    let t0 = Instant::now();
    let p = progress.clone();
    let job = std::thread::spawn(move || {
        let r = params.run_solve_with(w, h, Some(p));
        (r, params)
    });
    let mut samples: Vec<(f64, f32)> = Vec::new();
    let mut longest_stall = (0.0f64, 0.0f64);
    let mut last_change = (0.0f64, -1.0f32);
    while !job.is_finished() {
        std::thread::sleep(Duration::from_millis(500));
        let t = t0.elapsed().as_secs_f64();
        let f = progress.fraction().unwrap_or(0.0);
        if f < samples.last().map_or(0.0, |s| s.1) {
            println!("progress went back: {:.4} after {:.4}", f, samples.last().unwrap().1);
        }
        if f != last_change.1 {
            last_change = (t, f);
        } else if t - last_change.0 > longest_stall.1 - longest_stall.0 {
            longest_stall = (last_change.0, t);
        }
        samples.push((t, f));
    }
    let (r, params) = job.join().expect("solve thread");
    let dt = t0.elapsed().as_secs_f64();
    let line: Vec<String> = samples.iter().step_by((samples.len() / 24).max(1)).map(|(t, f)| format!("{t:.0}s {f:.3}")).collect();
    println!("progress: {}", line.join(", "));
    println!(
        "final progress {:.4}; longest stall {:.1} s (from {:.1} s, at {:.4})",
        progress.fraction().unwrap_or(0.0),
        longest_stall.1 - longest_stall.0,
        longest_stall.0,
        samples.iter().find(|s| s.0 >= longest_stall.0).map_or(0.0, |s| s.1)
    );
    match (r, params.solve) {
        (Ok(()), Some(s)) => {
            let solved = s.points.iter().filter(|p| p.is_some()).count();
            println!(
                "time {dt:.1} s: rms {:.3} px, focal {:.1} ± {:.1} px, k1 {:.4}, {} frames, {} of {} tracks solved, {}",
                s.rms,
                s.focal,
                s.focal_sigma,
                s.k1,
                s.poses.len(),
                solved,
                s.points.len(),
                if s.rotation_only { "rotation only" } else { "general motion" }
            );
            if show_log {
                for l in &s.log {
                    println!("  {l}");
                }
            }
        }
        (r, _) => println!("time {dt:.1} s: failed {r:?}"),
    }
}
