//! `gear-comp --track-mattes`: a scene whose Matte node has clicks but no matte file yet (clicked
//! in the window, or by an agent's matte_click) renders with the mattes the model computes first,
//! written beside the scene; without the option nothing is computed (the mattes are only read).
//! The Matte node is tracked on its own frames (a TimeOffset below it shifts the Write's), never
//! in a part of a render (each task would track on its own); mattes from other clicks than the
//! scene's are tracked again. A stand-in for the model (adam_matte::track::DiscSegmenter) stands
//! in here, and the processor renders when its renderer is installed (else the default card).
//! (Every test of this file installs the
//! same stand-in: none takes it away, the tests run side by side.)
use adam_engine::{MatteParams, NodeKind};
use std::path::{Path, PathBuf};

fn plate(dir: &Path, frames: i32) {
    std::fs::create_dir_all(dir).unwrap();
    for f in 1..=frames {
        let img = image::RgbImage::from_fn(64, 48, |x, y| if (20..36).contains(&x) && (10..26).contains(&y) { image::Rgb([220, 190, 40]) } else { image::Rgb([(x * 2) as u8, 30, 50]) });
        img.save(dir.join(format!("plate.{f:04}.png"))).unwrap();
    }
}

/// A folder of its own with a 4-frame plate and the scene Read → Matte (a click on the square at
/// frame 2, no file yet) → [TimeOffset `offset`, its offset animated with `animated`] → Write
/// (its input's range). Returns the folder, the scene and the Matte node's file.
fn scene(test: &str, offset: Option<i32>, animated: bool) -> (PathBuf, PathBuf, PathBuf) {
    adam_engine::matte_track::set_segmenter_factory(Some(|| Box::new(adam_matte::track::DiscSegmenter::default())));
    let dir = std::env::temp_dir().join(format!("adam_track_mattes_{test}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    plate(&dir.join("plate"), 4);
    let d = dir.to_string_lossy().replace('\\', "/");
    let mut g = adam_engine::Graph::default();
    let read = NodeKind::Read {
        source: 0,
        path: format!("{d}/plate/plate.####.png"),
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
    let r = g.add("Read 1", read, vec![], [0.0, 0.0]);
    // a click on the square at frame 2 (full-resolution pixels, y up)
    let mut mp = MatteParams::default();
    mp.add_object().keys.insert(2, vec![[28.0, 48.0 - 18.0, 1.0]]);
    let m = g.add("Matte 1", NodeKind::Matte(Box::new(mp)), vec![Some(r)], [0.0, 100.0]);
    let uid = g.get(m).unwrap().uid;
    let mut last = m;
    if let Some(offset) = offset {
        last = g.add("Shift", NodeKind::TimeOffset { offset }, vec![Some(m)], [0.0, 150.0]);
        if animated {
            let mut curve = adam_engine::anim::Curve::default();
            for (f, v) in [(1.0, 0.0), (20.0, offset as f32)] {
                curve.keys.push(adam_engine::anim::Key { frame: f, value: v, interp: adam_engine::anim::Interp::Linear, auto: false, ..Default::default() });
            }
            g.get_mut(last).unwrap().anim.insert("/kind/TimeOffset/offset".into(), curve);
        }
    }
    g.add(
        "Out",
        NodeKind::Write {
            path: format!("{d}/out/out.####"),
            format: "exr16".into(),
            display: String::new(),
            view: String::new(),
            extra: String::new(),
            proj_id: 0,
            cam_id: 2,
            follow_viewer: false,
            range: 0,
            exr_compression: String::new(),
            out_space: String::new(),
            custom_first: 1,
            custom_last: 4,
            skip_existing: false,
            keep_source: false,
        },
        vec![Some(last)],
        [0.0, 200.0],
    );
    let scene = dir.join("shot.adam");
    g.save(&scene).unwrap();
    let matte = dir.join("mattes").join(format!("Matte_1_{uid:016x}.gcmatte"));
    (dir, scene, matte)
}

fn run(scene: &Path, extra: &[&str]) -> i32 {
    let sc = scene.to_string_lossy().replace('\\', "/");
    let gpu: &[&str] = if adam_render::headless_engine_on(Some(64), Some("cpu")).is_ok() { &["--gpu", "cpu"] } else { &[] };
    let args: Vec<String> = [&["--scene", sc.as_str(), "--pool", "64"][..], gpu, extra].concat().into_iter().map(String::from).collect();
    adam_render::farm::run(&args)
}

/// The alpha of the square (28, 18) and of the background (60, 40) in a rendered frame.
fn alphas(file: &Path) -> (f32, f32) {
    let out = adam_exr::read_part_channels(file, 0, &["A"]).unwrap().0;
    (out[0].data[18 * 64 + 28], out[0].data[40 * 64 + 60])
}

#[test]
fn track_mattes_computes_what_the_render_lacks() {
    if adam_render::headless_engine_on(Some(64), Some("cpu")).is_err() && adam_render::headless_engine(64).is_err() {
        return;
    }
    let (dir, scene, matte) = scene("lacks", None, false);
    let before = std::fs::read(&scene).unwrap();
    // without the option: rendered, nothing computed
    assert_eq!(run(&scene, &[]), adam_render::farm::EXIT_OK);
    assert!(!matte.exists());
    assert!(adam_render::farm::USAGE.contains("--track-mattes"));
    // with it: every frame's matte computed and written beside the scene, the scene untouched
    assert_eq!(run(&scene, &["--track-mattes"]), adam_render::farm::EXIT_OK);
    let mut store = adam_engine::matte::Store::default();
    assert_eq!(store.frames(&matte), vec![1, 2, 3, 4]);
    let (w, h, a) = store.alpha(&matte, 3).unwrap();
    assert_eq!((w, h), (64, 48));
    assert!(a[18 * 64 + 28] > 0.9 && a[40 * 64 + 60] < 0.1);
    assert_eq!(std::fs::read(&scene).unwrap(), before);
    // the rendered frames carry the matte as alpha
    let (on, off) = alphas(&dir.join("out").join("out.0003.exr"));
    assert!(on > 0.9 && off < 0.1, "{on} {off}");
    // again: the file has every frame, nothing to compute (the file is found by its name), and
    // no temporary file left beside it
    let stamp = std::fs::metadata(&matte).unwrap().modified().unwrap();
    assert_eq!(run(&scene, &["--track-mattes"]), adam_render::farm::EXIT_OK);
    assert_eq!(std::fs::metadata(&matte).unwrap().modified().unwrap(), stamp);
    let left: Vec<_> = std::fs::read_dir(matte.parent().unwrap()).unwrap().flatten().map(|e| e.file_name()).collect();
    assert_eq!(left.len(), 1, "{left:?}");
    // the click moved in the scene (by hand, or matte_click): every matte is outdated, tracked
    // again around the new click
    let mut g = adam_engine::Graph::load(&scene).unwrap();
    let m = g.ids().find(|&i| matches!(g.get(i).unwrap().kind, NodeKind::Matte(_))).unwrap();
    if let NodeKind::Matte(mp) = &mut g.get_mut(m).unwrap().kind {
        mp.objects[0].keys.insert(2, vec![[50.0, 48.0 - 36.0, 1.0]]);
    }
    g.save(&scene).unwrap();
    assert_eq!(run(&scene, &["--track-mattes"]), adam_render::farm::EXIT_OK);
    let mut store = adam_engine::matte::Store::default();
    let (_, _, a) = store.alpha(&matte, 3).unwrap();
    assert!(a[36 * 64 + 50] > 0.9 && a[18 * 64 + 28] < 0.1, "the disc moved with the click");
    std::fs::remove_dir_all(&dir).ok();
}

/// A scene changed and saved under another name in another folder (`--set`, `--save`):
/// `--track-mattes` renders it, its mattes computed beside the scene saved. `--save` alone tracks
/// and renders nothing.
#[test]
fn track_mattes_renders_a_scene_changed_and_saved() {
    if adam_render::headless_engine_on(Some(64), Some("cpu")).is_err() && adam_render::headless_engine(64).is_err() {
        return;
    }
    let (dir, scene, matte) = scene("saved", None, false);
    let before = std::fs::read(&scene).unwrap();
    let other = dir.join("other");
    std::fs::create_dir_all(&other).unwrap();
    let saved = other.join("changed.gcomp");
    let to = saved.to_string_lossy().replace('\\', "/");
    let set = format!("Out.path={}/out2/out.####", dir.to_string_lossy().replace('\\', "/"));
    let mattes = other.join(matte.strip_prefix(&dir).unwrap());
    assert_eq!(run(&scene, &["--set", &set, "--save", &to]), adam_render::farm::EXIT_OK);
    assert!(saved.is_file() && !mattes.exists() && !matte.exists() && !dir.join("out2").exists());
    assert_eq!(run(&scene, &["--set", &set, "--save", &to, "--track-mattes"]), adam_render::farm::EXIT_OK);
    assert_eq!(adam_engine::matte::Store::default().frames(&mattes), vec![1, 2, 3, 4]);
    let (on, off) = alphas(&dir.join("out2").join("out.0003.exr"));
    assert!(on > 0.9 && off < 0.1, "{on} {off}");
    assert!(!matte.exists(), "nothing written beside the scene opened");
    assert_eq!(std::fs::read(&scene).unwrap(), before);
    std::fs::remove_dir_all(&dir).ok();
}

/// A TimeOffset of 10 below the Matte node: the Write renders 11-14, the Matte node is computed
/// at 1-4, and its mattes are put on 1-4. A part of the render (a chunk) does not track: refused
/// while a matte is missing, rendered once the whole range has its mattes.
#[test]
fn track_mattes_follows_the_matte_nodes_own_frames_and_never_a_part() {
    if adam_render::headless_engine_on(Some(64), Some("cpu")).is_err() && adam_render::headless_engine(64).is_err() {
        return;
    }
    let (dir, scene, matte) = scene("offset", Some(10), false);
    // a chunk: refused, nothing written
    assert_eq!(run(&scene, &["--track-mattes", "--chunk", "11-12"]), adam_render::farm::EXIT_RENDER);
    assert!(!matte.exists());
    assert!(!dir.join("out").join("out.0011.exr").exists());
    // the whole range: tracked on the Matte node's frames
    assert_eq!(run(&scene, &["--track-mattes"]), adam_render::farm::EXIT_OK);
    let mut store = adam_engine::matte::Store::default();
    assert_eq!(store.frames(&matte), vec![1, 2, 3, 4]);
    let (on, off) = alphas(&dir.join("out").join("out.0013.exr"));
    assert!(on > 0.9 && off < 0.1, "{on} {off}");
    // a chunk now: nothing missing, rendered, the file left as it was
    let stamp = std::fs::metadata(&matte).unwrap().modified().unwrap();
    std::fs::remove_dir_all(dir.join("out")).unwrap();
    assert_eq!(run(&scene, &["--track-mattes", "--chunk", "11-12"]), adam_render::farm::EXIT_OK);
    assert!(dir.join("out").join("out.0012.exr").exists());
    assert_eq!(std::fs::metadata(&matte).unwrap().modified().unwrap(), stamp);
    std::fs::remove_dir_all(&dir).ok();
}

/// A TimeOffset whose offset is animated: the frames the Matte node is computed at are not known
/// before the render, so nothing is tracked (no matte on a wrong frame) and the render stops.
#[test]
fn track_mattes_refuses_an_animated_time_node() {
    if adam_render::headless_engine_on(Some(64), Some("cpu")).is_err() && adam_render::headless_engine(64).is_err() {
        return;
    }
    let (dir, scene, matte) = scene("animated", Some(10), true);
    assert_eq!(run(&scene, &["--track-mattes"]), adam_render::farm::EXIT_RENDER);
    assert!(!matte.exists());
    std::fs::remove_dir_all(&dir).ok();
}

/// The same animated time node over a Matte node whose mattes are all there (tracked before,
/// the offset animated since): nothing to track, the render goes on.
#[test]
fn track_mattes_lets_an_animated_time_node_over_complete_mattes_render() {
    if adam_render::headless_engine_on(Some(64), Some("cpu")).is_err() && adam_render::headless_engine(64).is_err() {
        return;
    }
    let (dir, scene, matte) = scene("complete", Some(10), false);
    assert_eq!(run(&scene, &["--track-mattes"]), adam_render::farm::EXIT_OK);
    let stamp = std::fs::metadata(&matte).unwrap().modified().unwrap();
    let mut g = adam_engine::Graph::load(&scene).unwrap();
    let shift = g.ids().find(|&i| matches!(g.get(i).unwrap().kind, NodeKind::TimeOffset { .. })).unwrap();
    let mut curve = adam_engine::anim::Curve::default();
    for (f, v) in [(1.0, 10.0), (20.0, 12.0)] {
        curve.keys.push(adam_engine::anim::Key { frame: f, value: v, interp: adam_engine::anim::Interp::Linear, auto: false, ..Default::default() });
    }
    g.get_mut(shift).unwrap().anim.insert("/kind/TimeOffset/offset".into(), curve);
    g.save(&scene).unwrap();
    std::fs::remove_dir_all(dir.join("out")).unwrap();
    assert_eq!(run(&scene, &["--track-mattes"]), adam_render::farm::EXIT_OK);
    assert!(dir.join("out").join("out.0012.exr").exists());
    assert_eq!(std::fs::metadata(&matte).unwrap().modified().unwrap(), stamp);
    std::fs::remove_dir_all(&dir).ok();
}
