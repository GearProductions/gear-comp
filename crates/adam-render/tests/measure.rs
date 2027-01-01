//! Measure node: an analysis over frames keys, at each one, the statistic of a point or a region
//! of the image read at full resolution (even after the engine computed it at a proxy level);
//! an expression of another node reads the value per frame; the keys are saved with the scene;
//! the agent tool gives the same values; the panel's freshness says when a value is out of date.
use adam_engine::measure::{analyze, Freshness, LUMA_ACESCG, VALUE_PATHS};
use adam_core::TileCoord;
use adam_engine::{Engine, ExpressionParams, Graph, MeasureParams, NodeKind, RGBA};
use serde_json::json;

const W: u32 = 64;
const H: u32 = 48;

/// A 64 × 48 image that changes with the frame: r = x + frame, g = y + 2 frame (pixel centres,
/// y up), b = 100 on the single pixel (10, 20) only, a = 1. Every value is exact in half floats.
/// Under it a Measure (named Measure1) and a Grade whose gain follows `Measure1.value.g`.
fn scene(mp: MeasureParams) -> Option<(Engine, usize, usize, usize)> {
    let (mut e, _, _) = adam_render::headless_engine(1000).ok()?;
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let program = "r = x + frame\ng = y + 2 * frame\nb = (floor(x) == 10 && floor(y) == 20) ? 100 : 0\na = 1".to_string();
    let shot = e.graph.add("Shot", NodeKind::Expression(Box::new(ExpressionParams { program, ..Default::default() })), vec![Some(rd), None], [0.0, 100.0]);
    let m = e.graph.add("Measure1", NodeKind::Measure(Box::new(mp)), vec![Some(shot)], [0.0, 200.0]);
    let grade = e.graph.add("Grade1", NodeKind::Grade, vec![Some(m), None], [0.0, 300.0]);
    e.graph.get_mut(grade).unwrap().params = NodeKind::Grade.default_params();
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    if let Some(NodeKind::Expression(ep)) = e.graph.get(shot).map(|n| n.kind.clone()) {
        e.expr_compile(&ep, rd).expect("program");
    }
    e.graph.set_expression(grade, "/params/3", "Measure1.value.g").expect("expression");
    Some((e, shot, m, grade))
}

/// The image's pixel (column i, row j counted from the bottom) at frame f.
fn pixel(i: u32, j: u32, f: i32) -> [f32; 4] {
    let (x, y) = (i as f32 + 0.5, j as f32 + 0.5);
    [x + f as f32, y + 2.0 * f as f32, if (i, j) == (10, 20) { 100.0 } else { 0.0 }, 1.0]
}

/// What each statistic gives over the pixels (columns `cols`, rows `rows`) at frame f, computed
/// here from the formula of the image.
fn expected(statistic: &str, cols: std::ops::Range<u32>, rows: std::ops::Range<u32>, f: i32) -> [f32; 4] {
    let px: Vec<[f32; 4]> = rows.flat_map(|j| cols.clone().map(move |i| pixel(i, j, f))).collect();
    let mean = |v: Vec<f32>| (v.iter().map(|x| *x as f64).sum::<f64>() / v.len() as f64) as f32;
    let ch = |k: usize| px.iter().map(|p| p[k]).collect::<Vec<f32>>();
    match statistic {
        "minimum" => [0, 1, 2, 3].map(|k| ch(k).into_iter().fold(f32::INFINITY, f32::min)),
        "maximum" => [0, 1, 2, 3].map(|k| ch(k).into_iter().fold(f32::NEG_INFINITY, f32::max)),
        "luminance" => {
            let l = mean(px.iter().map(|p| LUMA_ACESCG[0] * p[0] + LUMA_ACESCG[1] * p[1] + LUMA_ACESCG[2] * p[2]).collect());
            [l, l, l, mean(ch(3))]
        }
        _ => [0, 1, 2, 3].map(|k| mean(ch(k))),
    }
}

/// Every statistic, for a point and for a region, on frames 1 to 3: the exact value each frame,
/// read at full resolution although the viewer had computed the image at a quarter of it (the
/// single bright pixel is averaged away there).
#[test]
fn analysis_gives_each_frame_its_value_at_full_resolution() {
    let point = MeasureParams { mode: "point".into(), point: [10.5, 20.5], ..Default::default() };
    // columns 8 to 15, rows 4 to 11, and the bright pixel's column and row inside too
    let region = MeasureParams { mode: "region".into(), area: [8.0, 4.0, 16.0, 21.0], ..Default::default() };
    for (base, cols, rows) in [(point, 10..11, 20..21), (region, 8..16, 4..21)] {
        for statistic in adam_engine::measure::STATISTICS {
            let mp = MeasureParams { statistic: statistic.into(), ..base.clone() };
            let Some((mut e, _, m, _)) = scene(mp.clone()) else { return };
            // the viewer at a proxy level first: what it computed must not be what is measured
            e.begin_frame();
            let _ = e.eval(m, RGBA, 2, &[TileCoord { tx: 0, ty: 0 }]);
            e.end_frame();
            let frames = analyze(&mut e, m, 1, 3).expect("analysis");
            assert_eq!(e.graph.frame, 1, "the frame it was on");
            assert_eq!(frames.len(), 3);
            for (f, v) in frames {
                let want = expected(statistic, cols.clone(), rows.clone(), f);
                assert_eq!(v, Ok(want), "{} {statistic} frame {f}", mp.mode);
                // the key there gives it back, frame by frame
                let n = e.graph.get(m).unwrap();
                for (k, p) in VALUE_PATHS.iter().enumerate() {
                    assert_eq!(n.anim[*p].eval(f as f32), want[k], "{} {statistic} frame {f} key {k}", mp.mode);
                }
            }
        }
    }
}

/// A Grade's gain reads `Measure1.value.g` on every frame; the scene saved and opened again
/// keeps the keys and gives the same values; the image through the Measure is its input's.
#[test]
fn an_expression_follows_the_value_and_the_scene_keeps_it() {
    let mp = MeasureParams { mode: "point".into(), point: [3.5, 7.5], ..Default::default() };
    let Some((mut e, shot, m, grade)) = scene(mp) else { return };
    analyze(&mut e, m, 1, 3).expect("analysis");
    for f in 1..=3 {
        e.set_frame(f);
        let g = 7.5 + 2.0 * f as f32;
        assert_eq!(e.graph.get(grade).unwrap().params[3], g, "frame {f}");
        let NodeKind::Measure(mp) = &e.graph.get(m).unwrap().kind else { panic!() };
        assert_eq!(mp.value, [3.5 + f as f32, g, 0.0, 1.0], "frame {f}");
        assert_eq!(e.measure_freshness(m), Freshness::UpToDate, "frame {f}");
    }
    // the Measure passes its input through untouched
    e.set_frame(2);
    e.graph.rehash(&e.sources);
    let (_, _, through) = e.read_pixels(m, RGBA, 0, 0, W as i32, H as i32);
    let (_, _, input) = e.read_pixels(shot, RGBA, 0, 0, W as i32, H as i32);
    assert!(through == input, "the Measure changed the image");
    let dir = std::env::temp_dir().join(format!("adam_measure_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("measure.adam");
    e.graph.save(&path).expect("save");
    let mut g = Graph::load(&path).expect("load");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(g.get(m).unwrap().anim, e.graph.get(m).unwrap().anim, "the keys");
    for f in 1..=3 {
        g.apply_anim(f as f32);
        assert_eq!(g.get(grade).unwrap().params[3], 7.5 + 2.0 * f as f32, "reopened, frame {f}");
    }
    let (NodeKind::Measure(a), NodeKind::Measure(b)) = (&g.get(m).unwrap().kind, &e.graph.get(m).unwrap().kind) else { panic!() };
    assert_eq!(a.analysed, b.analysed, "the fingerprints");
}

/// Out of date: the image upstream changed, or the point moved to another pixel, since a frame
/// was analysed; not analysed: a frame outside the analysis. A point leaving the image leaves
/// its frame without a value (its old key goes).
#[test]
fn freshness_and_frames_without_a_value() {
    let mp = MeasureParams { mode: "point".into(), point: [3.5, 7.5], ..Default::default() };
    let Some((mut e, shot, m, _)) = scene(mp) else { return };
    analyze(&mut e, m, 1, 3).expect("analysis");
    e.set_frame(2);
    assert_eq!(e.measure_freshness(m), Freshness::UpToDate);
    e.set_frame(5);
    assert_eq!(e.measure_freshness(m), Freshness::NotAnalysed);
    e.set_frame(2);
    // a sub-pixel move inside the same pixel reads the same pixel: still up to date
    let set_point = |e: &mut Engine, p: [f32; 2]| {
        if let Some(NodeKind::Measure(mp)) = e.graph.get_mut(m).map(|n| &mut n.kind) {
            mp.point = p;
        }
    };
    set_point(&mut e, [3.9, 7.1]);
    assert_eq!(e.measure_freshness(m), Freshness::UpToDate);
    set_point(&mut e, [4.5, 7.5]);
    assert_eq!(e.measure_freshness(m), Freshness::Stale);
    set_point(&mut e, [3.5, 7.5]);
    if let Some(NodeKind::Expression(ep)) = e.graph.get_mut(shot).map(|n| &mut n.kind) {
        ep.mix = 0.5;
    }
    assert_eq!(e.measure_freshness(m), Freshness::Stale);
    // outside the image on frame 2: no value there any more, the frames around it give it
    set_point(&mut e, [-4.0, 7.5]);
    let frames = analyze(&mut e, m, 2, 2).expect("analysis");
    assert!(frames[0].1.as_ref().is_err_and(|why| why.contains("outside the image")), "{frames:?}");
    let n = e.graph.get(m).unwrap();
    assert_eq!(n.anim[VALUE_PATHS[0]].keys.iter().map(|k| k.frame).collect::<Vec<_>>(), vec![1.0, 3.0]);
    let NodeKind::Measure(mp) = &n.kind else { panic!() };
    assert!(!mp.analysed.contains_key(&2));
}

/// The agent's measure_analyze: each frame's value, the range by default from the in / out
/// points, the current frame kept; a node that is not a Measure, or one without input, refused.
#[test]
fn the_agent_tool() {
    let mp = MeasureParams { mode: "region".into(), statistic: "maximum".into(), area: [0.0, 0.0, 4.0, 4.0], ..Default::default() };
    let Some((mut e, _, m, grade)) = scene(mp) else { return };
    let cat = Vec::new();
    e.set_frame(7);
    let r = adam_engine::agent::call(&mut e, &cat, "measure_analyze", &json!({"id": m, "first": 1, "last": 3})).expect("tool");
    assert_eq!(r["measured"], 3);
    for (k, f) in (1..=3).enumerate() {
        assert_eq!(r["frames"][k]["frame"], f);
        assert_eq!(r["frames"][k]["value"], json!([3.5 + f as f32, 3.5 + 2.0 * f as f32, 0.0, 1.0]), "{r}");
    }
    assert_eq!(r["expression_names"][1], "Measure1.value.g");
    assert_eq!(e.graph.frame, 7, "the current frame stays");
    // without a range: the in / out points
    e.graph.in_out = Some((2, 4));
    let r = adam_engine::agent::call(&mut e, &cat, "measure_analyze", &json!({"id": m})).expect("tool");
    assert_eq!((r["first"].as_i64(), r["last"].as_i64(), r["measured"].as_u64()), (Some(2), Some(4), Some(3)), "{r}");
    // refused: not a Measure; a Measure without input
    let err = adam_engine::agent::call(&mut e, &cat, "measure_analyze", &json!({"id": grade})).unwrap_err();
    assert!(err.contains("not a Measure"), "{err}");
    let lone = e.graph.add("Measure2", NodeKind::Measure(Box::default()), vec![None], [200.0, 0.0]);
    let err = adam_engine::agent::call(&mut e, &cat, "measure_analyze", &json!({"id": lone})).unwrap_err();
    assert!(err.contains("nothing is connected"), "{err}");
}
