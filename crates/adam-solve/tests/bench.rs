//! The test bench: every synthetic shot solved, measured against its known camera.

use adam_solve::synth::{measure, shot, Case, Corruption, Measure};
use adam_solve::{solve, FocalMode, Mode, SolveInput};

fn run(case: Case, focal: Option<f64>) -> Measure {
    let s = shot(case, Corruption::default(), 1);
    let mut input = SolveInput::new(s.width, s.height, s.tracks.clone());
    input.focal = focal.map_or(FocalMode::Unknown, FocalMode::Prior);
    input.mode = Mode::Auto;
    let sol = solve(&input).unwrap_or_else(|| panic!("{}: no solve", case.name()));
    let m = measure(&s, &sol);
    eprintln!("{}: {m:?}", case.name());
    m
}

fn check(case: Case, m: &Measure, focal_pct: f64) {
    let name = case.name();
    assert_eq!(m.frames_solved, m.frames, "{name}: frames");
    // noise of 0.5 px per axis: 0.71 px expected
    assert!(m.rms < 0.8, "{name}: rms {}", m.rms);
    assert!(m.rotation_deg < 0.2, "{name}: rotation {}°", m.rotation_deg);
    assert_eq!(m.rotation_only, case == Case::TripodPan, "{name}: mode");
    if case != Case::TripodPan {
        assert!(m.position_pct < 1.5, "{name}: position {} %", m.position_pct);
    }
    assert!(m.focal_pct < focal_pct, "{name}: focal {} %", m.focal_pct);
    assert!(m.moving_rejected * 2 >= m.moving_total, "{name}: moving points {}/{}", m.moving_rejected, m.moving_total);
}

#[test]
fn banc_focale_connue() {
    for case in Case::ALL {
        // the prior is 3 % off, as a lens's marked focal length can be
        let s = shot(case, Corruption::default(), 1);
        let m = run(case, Some(s.k.f * 1.03));
        check(case, &m, 4.0);
    }
}

#[test]
fn banc_focale_inconnue() {
    for case in [Case::Handheld, Case::TripodPan, Case::Ground] {
        let m = run(case, None);
        check(case, &m, 2.0);
    }
}
