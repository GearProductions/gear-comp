//! The Matte node tracked without a window, on the processor when its renderer is installed
//! (lavapipe; else the default card, never skipped): a removed click
//! never stays a key of the model's memory, the mattes keep the clicks they come from (an
//! outdated one is tracked again), and a render computes only the Matte nodes it shows, each on
//! its own frames, the ones it reads first. A stand-in for the model
//! (adam_matte::track::DiscSegmenter) stands in: a disc around the key frame's click.
use adam_engine::{Engine, NodeKind};
use serde_json::json;
use std::path::Path;

const W: usize = 96;
const H: usize = 64;

fn engine() -> Option<Engine> {
    let e = adam_render::headless_engine_on(Some(256), Some("cpu")).or_else(|_| adam_render::headless_engine_on(Some(256), None));
    Some(e.expect("an engine, on the processor or a graphics card").0)
}

/// A folder of its own, a 5-frame plate and Read → Matte (no click), the stand-in given.
fn shot(e: &mut Engine, test: &str) -> (std::path::PathBuf, usize) {
    let dir = std::env::temp_dir().join(format!("adam_matte_cpu_{test}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("plate")).unwrap();
    for f in 1..=5 {
        image::RgbImage::from_fn(W as u32, H as u32, |x, _| image::Rgb([(x * 2) as u8, 40 + f as u8, 50])).save(dir.join("plate").join(format!("plate.{f:04}.png"))).unwrap();
    }
    let read = NodeKind::Read {
        source: 0,
        path: dir.join("plate").join("plate.####.png").display().to_string(),
        on_missing: adam_engine::MissingFrame::Hold,
        first: None,
        last: None,
        before: adam_engine::OutOfRange::Hold,
        after: adam_engine::OutOfRange::Hold,
        frame_offset: 0,
        psd_layers: Default::default(),
        raw: None,
        exr_space: String::new(),
    };
    let r = e.graph.add("Read 1", read, vec![], [0.0, 0.0]);
    let m = e.graph.add("Matte 1", NodeKind::Matte(Box::default()), vec![Some(r)], [0.0, 100.0]);
    e.scene_name = dir.join("shot.adam").display().to_string();
    e.resolve_reads();
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    e.matte_tracking_mut().set_segmenter(Box::new(adam_matte::track::DiscSegmenter::default()));
    e.matte_tracking_mut().keep_view(true);
    (dir, m)
}

fn call(e: &mut Engine, name: &str, args: serde_json::Value) -> serde_json::Value {
    let cat: adam_engine::agent::Catalog = Vec::new();
    adam_engine::agent::call(e, &cat, name, &args).unwrap_or_else(|err| panic!("{name}: {err}"))
}

fn file(e: &Engine, m: usize) -> std::path::PathBuf {
    match &e.graph.get(m).unwrap().kind {
        NodeKind::Matte(mp) => e.matte_path(&mp.objects[0].file),
        _ => unreachable!(),
    }
}

/// The matte of frame `f` at (x, y), y down.
fn alpha(e: &mut Engine, path: &Path, f: i32, x: usize, y: usize) -> f32 {
    let (w, h, a) = e.mattes.alpha(path, f).unwrap();
    assert_eq!((w as usize, h as usize), (W, H));
    a[y * W + x]
}

/// Clicks on frames 2 and 4, tracked; the click of frame 4 removed, then the clicked frames
/// computed again (`keys`: every key given anew) and frame 5 followed from frame 2: it takes
/// frame 2's disc. Before, the model's memory kept frame 4's key and frame 5 took its disc.
#[test]
fn a_removed_click_never_stays_a_key_of_the_model() {
    let Some(mut e) = engine() else { return };
    let (dir, m) = shot(&mut e, "removed");
    call(&mut e, "matte_click", json!({"id": m, "frame": 2, "x": 20, "y": 20}));
    call(&mut e, "matte_click", json!({"id": m, "frame": 4, "x": 70, "y": 44}));
    call(&mut e, "matte_track", json!({"id": m, "direction": "all"}));
    let path = file(&e, m);
    assert!(alpha(&mut e, &path, 5, 70, 44) > 0.9, "frame 5 follows frame 4's click");
    call(&mut e, "matte_clear", json!({"id": m, "frame": 4}));
    call(&mut e, "matte_track", json!({"id": m, "direction": "keys"}));
    call(&mut e, "matte_track", json!({"id": m, "direction": "forward", "from": 2}));
    assert!(alpha(&mut e, &path, 5, 20, 20) > 0.9 && alpha(&mut e, &path, 5, 70, 44) < 0.1, "frame 5 follows frame 2's click: frame 4's is gone");
    std::fs::remove_dir_all(&dir).ok();
}

/// A tracked object has every frame; another click makes its mattes outdated (all of them: the
/// whole track comes from every click), tracked again they are not; the clicks they come from
/// are in the file.
#[test]
fn mattes_from_other_clicks_are_outdated() {
    let Some(mut e) = engine() else { return };
    let (dir, m) = shot(&mut e, "outdated");
    call(&mut e, "matte_click", json!({"id": m, "frame": 2, "x": 20, "y": 20}));
    call(&mut e, "matte_track", json!({"id": m, "direction": "all"}));
    let frames: Vec<i32> = (1..=5).collect();
    assert!(e.matte_missing_objects(m, &frames).is_empty());
    call(&mut e, "matte_click", json!({"id": m, "frame": 2, "x": 30, "y": 22}));
    assert_eq!(e.matte_missing_objects(m, &frames), vec![(0, frames.clone())]);
    call(&mut e, "matte_track", json!({"id": m, "direction": "all"}));
    assert!(e.matte_missing_objects(m, &frames).is_empty());
    // read again from the file: the same
    let path = file(&e, m);
    e.mattes.reload(&path);
    assert!(e.matte_missing_objects(m, &frames).is_empty());
    // a matte from clicks not recorded (a file written before): taken as it is
    let fp = match &e.graph.get(m).unwrap().kind {
        NodeKind::Matte(mp) => adam_engine::matte_track::clicks_fingerprint(&mp.model, &mp.objects[0]),
        _ => unreachable!(),
    };
    assert_eq!(e.mattes.clicks(&path, 3), Some(fp));
    std::fs::remove_dir_all(&dir).ok();
}

/// What a render of `top` computes: only the input a Switch shows and the one a disabled Merge
/// passes on (B); a time node with animated settings on an input not shown asks nothing; one on
/// the way puts the Matte nodes behind it in `unknown`; a TimeOffset shifts the frames.
#[test]
fn a_render_computes_only_the_matte_nodes_it_shows() {
    let Some(mut e) = engine() else { return };
    let g = &mut e.graph;
    let c = g.add("Colour", NodeKind::Constant(Box::default()), vec![], [0.0, 0.0]);
    let shown = g.add("Shown", NodeKind::Matte(Box::default()), vec![Some(c)], [0.0, 1.0]);
    let hidden = g.add("Hidden", NodeKind::Matte(Box::default()), vec![Some(c)], [1.0, 1.0]);
    let mut curve = adam_engine::anim::Curve::default();
    for (f, v) in [(1.0, 0.0), (20.0, 5.0)] {
        curve.keys.push(adam_engine::anim::Key { frame: f, value: v, interp: adam_engine::anim::Interp::Linear, auto: false, ..Default::default() });
    }
    let moving = g.add("Moving", NodeKind::TimeOffset { offset: 0 }, vec![Some(hidden)], [1.0, 2.0]);
    g.get_mut(moving).unwrap().anim.insert("/kind/TimeOffset/offset".into(), curve.clone());
    let shift = g.add("Shift", NodeKind::TimeOffset { offset: 10 }, vec![Some(shown)], [0.0, 2.0]);
    let sw = g.add("Switch", NodeKind::Switch(Box::new(adam_engine::SwitchParams { which: 0.0 })), vec![Some(shift), Some(moving)], [0.0, 3.0]);
    let needs = e.matte_needs(sw, &[11, 12]);
    assert_eq!(needs.frames.keys().copied().collect::<Vec<_>>(), vec![shown]);
    assert_eq!(needs.frames[&shown].iter().copied().collect::<Vec<_>>(), vec![1, 2]);
    assert!(needs.unknown.is_empty(), "{:?}", needs.unknown);
    // the Switch on its other input: the animated time node, the Matte node behind it unknown
    if let NodeKind::Switch(sp) = &mut e.graph.get_mut(sw).unwrap().kind {
        sp.which = 1.0;
    }
    let needs = e.matte_needs(sw, &[11]);
    assert!(needs.frames.is_empty(), "{:?}", needs.frames);
    assert_eq!(needs.unknown.get(&hidden).map(String::as_str), Some("Moving"));
    // a disabled Merge: its B only
    let g = &mut e.graph;
    let a_side = g.add("A side", NodeKind::Matte(Box::default()), vec![Some(c)], [2.0, 1.0]);
    let b_side = g.add("B side", NodeKind::Matte(Box::default()), vec![Some(c)], [3.0, 1.0]);
    let merge = g.add("Merge", NodeKind::Merge, vec![Some(a_side), Some(b_side)], [2.0, 2.0]);
    g.get_mut(merge).unwrap().disabled = true;
    let needs = e.matte_needs(merge, &[3]);
    assert_eq!(needs.frames.keys().copied().collect::<Vec<_>>(), vec![b_side]);
    e.graph.get_mut(merge).unwrap().disabled = false;
    let needs = e.matte_needs(merge, &[3]);
    assert_eq!(needs.frames.keys().copied().collect::<Vec<_>>(), vec![a_side, b_side]);
}

/// A TemporalSmooth reads its image at the frames around the one it gives, those the shot has, and
/// its mask at that frame only; disabled, that frame only. An animated number of frames makes them
/// unknown before the render, its other settings do not.
#[test]
fn a_temporal_smooth_asks_for_the_mattes_around_its_frame() {
    let Some(mut e) = engine() else { return };
    let (dir, m) = shot(&mut e, "smooth");
    let read = e.graph.get(m).unwrap().inputs[0];
    let mask = e.graph.add("Mask", NodeKind::Matte(Box::default()), vec![read], [100.0, 100.0]);
    let tp = adam_engine::TemporalSmoothParams { radius: 2, ..Default::default() };
    let ts = e.graph.add("Smooth", NodeKind::TemporalSmooth(Box::new(tp)), vec![Some(m), Some(mask)], [0.0, 200.0]);
    let frames = |n: &adam_engine::matte_track::MatteNeeds, id: usize| n.frames.get(&id).map(|f| f.iter().copied().collect::<Vec<_>>()).unwrap_or_default();
    // the shot is 1-5: nothing asked past its last frame
    let needs = e.matte_needs(ts, &[4]);
    assert_eq!((frames(&needs, m), frames(&needs, mask)), (vec![2, 3, 4, 5], vec![4]));
    let mut curve = adam_engine::anim::Curve::default();
    for (f, v) in [(1.0, 0.5), (5.0, 1.0)] {
        curve.keys.push(adam_engine::anim::Key { frame: f, value: v, interp: adam_engine::anim::Interp::Linear, auto: false, ..Default::default() });
    }
    e.graph.get_mut(ts).unwrap().anim.insert("/kind/TemporalSmooth/mix".into(), curve.clone());
    let needs = e.matte_needs(ts, &[1]);
    assert_eq!((frames(&needs, m), needs.unknown.len()), (vec![1, 2, 3], 0));
    e.graph.get_mut(ts).unwrap().anim.insert("/kind/TemporalSmooth/radius".into(), curve);
    let needs = e.matte_needs(ts, &[1]);
    assert_eq!(needs.unknown.get(&m).map(String::as_str), Some("Smooth"));
    e.graph.get_mut(ts).unwrap().disabled = true;
    let needs = e.matte_needs(ts, &[4]);
    assert_eq!((frames(&needs, m), needs.unknown.len()), (vec![4], 0));
    std::fs::remove_dir_all(&dir).ok();
}

/// A Matte node fed by another one is tracked after it, whatever their order in the scene.
#[test]
fn a_matte_node_is_tracked_after_the_ones_it_reads() {
    let Some(mut e) = engine() else { return };
    let g = &mut e.graph;
    let c = g.add("Colour", NodeKind::Constant(Box::default()), vec![], [0.0, 0.0]);
    let below = g.add("Below", NodeKind::Matte(Box::default()), vec![None], [0.0, 2.0]);
    let above = g.add("Above", NodeKind::Matte(Box::default()), vec![Some(c)], [0.0, 1.0]);
    g.get_mut(below).unwrap().inputs[0] = Some(above);
    let other = g.add("Other", NodeKind::Matte(Box::default()), vec![Some(c)], [1.0, 1.0]);
    let order = e.matte_order([below, other, above]);
    let pos = |id: usize| order.iter().position(|&i| i == id).unwrap();
    assert!(pos(above) < pos(below), "{order:?}");
    assert_eq!(order.len(), 3);
}
