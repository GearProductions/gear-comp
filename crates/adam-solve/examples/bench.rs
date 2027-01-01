//! bench: the camera solve on the synthetic shots of the test bench, focal length known (as a
//! prior) and unknown; prints one table row per shot.
//!
//! cargo run --release -p adam-solve --example bench [-- --verbose]

use adam_solve::synth::{measure, shot, Case, Corruption};
use adam_solve::{solve, FocalMode, Mode, SolveInput};

fn main() {
    let verbose = std::env::args().any(|a| a == "--verbose");
    println!("| shot | focal | mode | frames | rms px | position % | position m | rotation ° | focal % | focal σ % | moving rejected | time s |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    for case in Case::ALL {
        let s = shot(case, Corruption::default(), 1);
        for (label, focal) in [("prior", FocalMode::Prior(s.k.f * 1.03)), ("unknown", FocalMode::Unknown)] {
            let mut input = SolveInput::new(s.width, s.height, s.tracks.clone());
            input.focal = focal;
            input.mode = Mode::Auto;
            let t0 = std::time::Instant::now();
            let sol = solve(&input);
            let dt = t0.elapsed().as_secs_f64();
            match sol {
                Some(sol) => {
                    let m = measure(&s, &sol);
                    println!(
                        "| {} | {} | {} | {}/{} | {:.3} | {:.3} | {:.4} | {:.3} | {:.2} | {:.2} | {}/{} | {:.1} |",
                        case.name(),
                        label,
                        if m.rotation_only { "rotation" } else { "general" },
                        m.frames_solved,
                        m.frames,
                        m.rms,
                        m.position_pct,
                        m.position,
                        m.rotation_deg,
                        m.focal_pct,
                        100.0 * sol.focal_sigma / sol.k.f,
                        m.moving_rejected,
                        m.moving_total,
                        dt
                    );
                    if verbose {
                        for l in &sol.log {
                            eprintln!("    {l}");
                        }
                    }
                }
                None => println!("| {} | {} | failed | 0/{} | | | | | | | | {:.1} |", case.name(), label, s.poses.len(), dt),
            }
        }
    }
}
