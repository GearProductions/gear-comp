//! Replays the plausibility check of the PlanarTracker on a run already saved in a scene: the
//! frames whose fit a new run would refuse (a corner jump, an outline that changed too much).
//! `cargo run --release -p adam-engine --example planar_replay -- <scene.gcomp> [node name]`
use adam_engine::{Graph, NodeKind};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: planar_replay <scene.gcomp> [node name]"))?;
    let g = Graph::load(std::path::Path::new(path))?;
    for i in 0..g.nodes.len() {
        let Some(n) = g.get(i) else { continue };
        let NodeKind::PlanarTracker(pp) = &n.kind else { continue };
        if args.get(2).is_some_and(|want| *want != n.name) {
            continue;
        }
        let (first, last) = (pp.samples.keys().next(), pp.samples.keys().next_back());
        println!("{}: {} samples, frames {:?}..{:?}", n.name, pp.samples.len(), first, last);
        let bad = adam_engine::planar::implausible_frames(pp);
        if bad.is_empty() {
            println!("  every fit plausible");
        }
        // the margin on the frames before the first refused one
        let stop = bad.first().map_or(i32::MAX, |b| b.0);
        let poly: Vec<[f64; 2]> = pp.region.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
        let hs: Vec<(i32, [f64; 9])> = pp.samples.iter().filter(|(f, _)| **f < stop).map(|(f, s)| (*f, s.h)).collect();
        let m = |h: &[f64; 9]| [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]];
        let (mut rmax, mut worst) = (1.0f64, 0.0f64);
        for i in 1..hs.len() {
            let prev = (i >= 2).then(|| m(&hs[i - 2].1));
            let (r, moved, limit) = adam_engine::planar::fit_change(&poly, &m(&hs[i - 1].1), prev.as_ref(), &m(&hs[i].1));
            rmax = rmax.max(r.max(1.0 / r));
            worst = worst.max(moved / limit);
        }
        println!("  before it: area change up to {rmax:.3}x (limit 1.6), corner move up to {:.0} % of the limit", worst * 100.0);
        for (f, why) in bad.iter().take(12) {
            println!("  frame {f}: {why:?}");
        }
    }
    Ok(())
}
