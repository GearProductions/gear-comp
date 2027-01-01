//! A Tracker whose track is sized past what the tracker takes (a scene edited by hand: a pattern
//! or search half size of a billion pixels): starting a run leaves that track out at once, and
//! the node says why, instead of a search that allocates gigabytes or never ends. A track at the
//! interface's largest sizes, and one at the defaults, still start and track.
use adam_engine::tracker::{TrackRun, PATTERN_MAX, SEARCH_MAX};
use adam_engine::{NodeKind, Track, TrackSample};
use std::time::Instant;

/// A textured 256 × 256 image (Expression node) and a Tracker under it with one track per
/// (pattern, search) given, placed at the centre on frame 1.
fn tracker(sizes: &[([f32; 2], [f32; 2])]) -> (adam_engine::Engine, usize) {
    let (mut e, _, _) = adam_render::headless_engine(2000).expect("engine");
    e.sources.push(adam_engine::Source::synthetic(256, 256));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let program = "l = 0.5 + 0.2 * sin(x * 0.21 + 1.3) * cos(y * 0.17) + 0.15 * sin((x + y) * 0.11)\nr = l; g = l; b = l; a = 1".to_string();
    let shot = e.graph.add("Shot", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program, ..Default::default() })), vec![Some(rd), None], [0.0, 100.0]);
    let tk = e.graph.add("Tracker", NodeKind::Tracker(Box::default()), vec![Some(shot)], [0.0, 200.0]);
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    if let Some(NodeKind::Expression(ep)) = e.graph.get(shot).map(|n| n.kind.clone()) {
        e.expr_compile(&ep, rd).expect("program");
    }
    if let Some(NodeKind::Tracker(tp)) = e.graph.get_mut(tk).map(|n| &mut n.kind) {
        for (i, (pattern, search)) in sizes.iter().enumerate() {
            let mut tr = Track { name: format!("track{}", i + 1), pattern: *pattern, search: *search, ..Default::default() };
            tr.samples.insert(1, TrackSample { pos: [128.5, 128.5], error: 0.0, key: true });
            tp.tracks.push(tr);
        }
    }
    e.graph.rehash(&e.sources);
    (e, tk)
}

#[test]
fn tracks_sized_past_the_limits_are_left_out() {
    for (pattern, search) in [([1e9, 1e9], [35.0, 35.0]), ([15.0, 15.0], [1e9, 1e9]), ([15.0, 15.0], [50000.0, 50000.0])] {
        let (mut e, tk) = tracker(&[(pattern, search)]);
        let t0 = Instant::now();
        let run = TrackRun::start(&mut e, tk, &[0], 1, 1, None);
        assert!(run.is_none(), "{pattern:?} {search:?}: the run started");
        assert!(t0.elapsed().as_secs_f64() < 5.0, "{pattern:?} {search:?}: {:?}", t0.elapsed());
        let issues = e.node_issues(tk);
        assert!(issues.iter().any(|i| i.text.starts_with("track1: ") && i.text.contains("past the largest")), "{pattern:?} {search:?}: {:?}", issues.iter().map(|i| &i.text).collect::<Vec<_>>());
    }
    // with a good track beside it: the run follows the good one only
    let (mut e, tk) = tracker(&[([15.0, 15.0], [1e9, 1e9]), ([15.0, 15.0], [35.0, 35.0])]);
    let mut run = TrackRun::start(&mut e, tk, &[0, 1], 1, 1, None).expect("the good track starts");
    assert_eq!(run.states.iter().map(|s| s.track).collect::<Vec<_>>(), vec![1]);
    e.set_frame(2);
    assert!(run.step(&mut e));
    let Some(NodeKind::Tracker(tp)) = e.graph.get(tk).map(|n| n.kind.clone()) else { panic!() };
    assert!(tp.tracks[1].samples.contains_key(&2) && !tp.tracks[0].samples.contains_key(&2));
}

#[test]
fn tracks_within_the_limits_start_as_before() {
    let (mut e, tk) = tracker(&[([PATTERN_MAX; 2], [SEARCH_MAX; 2]), ([3.0, 3.0], [5.0, 5.0]), ([15.0, 15.0], [35.0, 35.0])]);
    assert!(e.node_issues(tk).is_empty(), "{:?}", e.node_issues(tk).iter().map(|i| &i.text).collect::<Vec<_>>());
    let run = TrackRun::start(&mut e, tk, &[0, 1, 2], 1, 1, None).expect("start");
    assert_eq!(run.states.iter().map(|s| s.track).collect::<Vec<_>>(), vec![0, 1, 2]);
}
