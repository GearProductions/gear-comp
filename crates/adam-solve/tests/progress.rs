//! The solve's progress: it reaches the end once, and a solve called off solves nothing.

use adam_solve::synth::{shot, Case, Corruption};
use adam_solve::{solve, FocalMode, Mode, Progress, SolveInput};
use std::sync::Arc;

fn input(progress: &Arc<Progress>) -> SolveInput {
    let s = shot(Case::Handheld, Corruption::default(), 1);
    let mut input = SolveInput::new(s.width, s.height, s.tracks.clone());
    input.focal = FocalMode::Prior(1600.0);
    input.mode = Mode::Auto;
    input.progress = Some(progress.clone());
    input
}

#[test]
fn progress_goes_to_the_end() {
    let p = Arc::new(Progress::default());
    assert_eq!(p.fraction(), None);
    assert!(solve(&input(&p)).is_some());
    assert_eq!(p.fraction(), Some(1.0));
}

#[test]
fn a_solve_called_off_solves_nothing() {
    let p = Arc::new(Progress::default());
    p.cancel();
    assert!(solve(&input(&p)).is_none());
}
