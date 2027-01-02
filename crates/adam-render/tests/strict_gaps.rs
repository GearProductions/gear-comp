//! A missing file stops a strict render wherever the image needs it: through a node that looks at
//! the frames around, a choice or an offset that differs per frame or per view, and in the renders
//! that check before computing (`--precache`, the older form). Engine with a graphics card;
//! skipped without one.

use adam_engine::{Curve, Engine, FrameHoldParams, Interp, NodeKind, SwitchParams, RGBA};
use adam_render::farm::{EXIT_MISSING, EXIT_OK};
use std::path::{Path, PathBuf};

fn png(path: &Path, v: u8) {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, 4, 2);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[v; 4 * 2 * 3]).unwrap();
    }
    std::fs::write(path, &buf).unwrap();
}

fn folder(name: &str) -> (PathBuf, String) {
    let dir = std::env::temp_dir().join(format!("adam_strict_gaps_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let d = dir.to_string_lossy().replace('\\', "/");
    (dir, d)
}

/// Value `a` before frame `at`, `b` from it on.
fn step(at: f32, a: f32, b: f32) -> Curve {
    let mut c = Curve::default();
    c.set_key(1.0, a);
    c.set_key(at, b);
    c.keys[0].interp = Interp::Constant;
    c
}

fn missing_after(e: &mut Engine, n: usize, layer: &str, frame: i32) -> Vec<String> {
    e.forget_missing_frames();
    e.set_frame(frame);
    e.graph.rehash(&e.sources);
    let _ = e.read_pixels(n, layer, 0, 0, 1, 1);
    e.missing_inputs(n)
}

/// The motion at the last frame of a shot is computed from the next frame too, after the cut.
#[test]
fn motion_across_a_cut() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let (dir, d) = folder("motion");
    for f in 1..=6 {
        png(&dir.join(format!("a.{f:04}.png")), 60);
        if f != 4 {
            png(&dir.join(format!("b.{f:04}.png")), 120);
        }
    }
    let a = e.graph.add("A", NodeKind::read(0, format!("{d}/a.####.png")), vec![], [0.0, 0.0]);
    let b = e.graph.add("B", NodeKind::read(0, format!("{d}/b.####.png")), vec![], [0.0, 0.0]);
    let s = e.graph.add("Cut", NodeKind::Switch(Box::new(SwitchParams::default())), vec![Some(a), Some(b)], [0.0, 0.0]);
    e.graph.get_mut(s).unwrap().anim.insert("/kind/Switch/which".into(), step(4.0, 0.0, 1.0));
    let v = e.graph.add("Motion", NodeKind::VectorGenerator(Box::default()), vec![Some(s)], [0.0, 0.0]);
    e.resolve_reads();
    assert!(missing_after(&mut e, v, "forward", 2).is_empty());
    assert_eq!(missing_after(&mut e, v, "forward", 3), vec![format!("{d}/b.0004.png")]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An offset that changes: none at the frame held, some at the frame rendered.
#[test]
fn a_keyed_offset_under_a_hold() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let (dir, d) = folder("keyed");
    for f in [1, 3, 4, 5, 6] {
        png(&dir.join(format!("a.{f:04}.png")), 60);
    }
    let a = e.graph.add("A", NodeKind::read(0, format!("{d}/a.####.png")), vec![], [0.0, 0.0]);
    let t = e.graph.add("Shift", NodeKind::TimeOffset { offset: 0 }, vec![Some(a)], [0.0, 0.0]);
    e.graph.get_mut(t).unwrap().anim.insert("/kind/TimeOffset/offset".into(), step(4.0, 0.0, 1.0));
    let h = e.graph.add(
        "Hold",
        NodeKind::FrameHold(Box::new(FrameHoldParams { frame: 2.0, first_of_input: false, increment: 0.0 })),
        vec![Some(t)],
        [0.0, 0.0],
    );
    e.resolve_reads();
    assert_eq!(missing_after(&mut e, h, RGBA, 6), vec![format!("{d}/a.0002.png")]);
    // a disabled Switch still passes the input it selects: the one of the frame held
    let whole = e.graph.add("Whole", NodeKind::read(0, format!("{d}/a.0001.png")), vec![], [0.0, 0.0]);
    let s = e.graph.add("Cut", NodeKind::Switch(Box::new(SwitchParams::default())), vec![Some(a), Some(whole)], [0.0, 0.0]);
    e.graph.get_mut(s).unwrap().anim.insert("/kind/Switch/which".into(), step(4.0, 0.0, 1.0));
    e.graph.get_mut(s).unwrap().disabled = true;
    e.graph.get_mut(h).unwrap().inputs[0] = Some(s);
    e.resolve_reads();
    assert_eq!(missing_after(&mut e, h, RGBA, 6), vec![format!("{d}/a.0002.png")]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A setting of its own per view: what the view shown before the check needed counts.
#[test]
fn a_choice_and_an_offset_per_view() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let (dir, d) = folder("views");
    for f in 1..=4 {
        png(&dir.join(format!("a.{f:04}.png")), 60);
        if f != 3 {
            png(&dir.join(format!("b.{f:04}.png")), 120);
        }
    }
    let hole = vec![format!("{d}/b.0003.png")];
    let a = e.graph.add("A", NodeKind::read(0, format!("{d}/a.####.png")), vec![], [0.0, 0.0]);
    let b = e.graph.add("B", NodeKind::read(0, format!("{d}/b.####.png")), vec![], [0.0, 0.0]);
    e.graph.set_views(&["left".to_string(), "right".to_string()]);
    e.resolve_reads();
    let both = |e: &mut Engine, n: usize| {
        e.forget_missing_frames();
        for v in ["right", "left"] {
            e.set_view(v);
            e.set_frame(3);
            e.graph.rehash(&e.sources);
            let _ = e.read_pixels(n, RGBA, 0, 0, 1, 1);
        }
        e.missing_inputs(n)
    };
    // the right eye without the offset: the frame rendered, missing
    let t = e.graph.add("Shift", NodeKind::TimeOffset { offset: 1 }, vec![Some(b)], [0.0, 0.0]);
    e.set_view("right");
    assert!(e.graph.split_view(t, "/kind/TimeOffset/offset", "right"));
    let NodeKind::TimeOffset { offset } = &mut e.graph.get_mut(t).unwrap().kind else { unreachable!() };
    *offset = 0;
    assert_eq!(both(&mut e, t), hole, "offset per view");
    // the same with a linked node: the views are its master's
    let l = e.graph.add("Linked", NodeKind::TimeOffset { offset: 1 }, vec![Some(b)], [0.0, 0.0]);
    e.graph.link_to(l, t).unwrap();
    e.graph.sync_links();
    assert_eq!(both(&mut e, l), hole, "linked offset");
    // the right eye takes the other input, by a linked Switch
    let s = e.graph.add("Choice", NodeKind::Switch(Box::new(SwitchParams::default())), vec![Some(a), Some(b)], [0.0, 0.0]);
    e.set_view("right");
    assert!(e.graph.split_view(s, "/kind/Switch/which", "right"));
    let NodeKind::Switch(sp) = &mut e.graph.get_mut(s).unwrap().kind else { unreachable!() };
    sp.which = 1.0;
    assert_eq!(both(&mut e, s), hole, "choice per view");
    let m = e.graph.add("LinkedChoice", NodeKind::Switch(Box::new(SwitchParams::default())), vec![Some(a), Some(b)], [0.0, 0.0]);
    e.graph.link_to(m, s).unwrap();
    e.graph.sync_links();
    assert_eq!(both(&mut e, m), hole, "linked choice");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--precache` and the older form of `gear-comp`, through an offset: the plate stops at 4, then
/// starts again at 7. Frame 6 shows 5 and frame 7 shows 6, not there. So does a DiskCache whose
/// image was kept with the hole; the input a Switch leaves out stops nothing.
#[test]
fn the_renders_that_check_before_computing() {
    if adam_render::headless_engine(256).is_err() {
        return;
    }
    let (dir, d) = folder("early");
    // (this test binary's own folder: the user's is never touched)
    std::env::set_var("GEAR_COMP_NODE_CACHE", dir.join("nodes"));
    std::env::set_var("GEAR_COMP_NODE_CACHE_GB", "1");
    for f in [1, 2, 3, 4, 7, 8] {
        png(&dir.join(format!("a.{f:04}.png")), 60);
    }
    let mut g = adam_engine::Graph::default();
    let a = g.add("A", NodeKind::read(0, format!("{d}/a.####.png")), vec![], [0.0, 0.0]);
    let t = g.add("Shift", NodeKind::TimeOffset { offset: 1 }, vec![Some(a)], [0.0, 0.0]);
    let c = g.add("Cache", NodeKind::DiskCache(Box::default()), vec![Some(t)], [0.0, 0.0]);
    let w = |from: usize, name: &str, g: &mut adam_engine::Graph| {
        let kind = NodeKind::Write {
            path: format!("{d}/{name}.####.png"),
            format: "png8".into(),
            display: String::new(),
            view: String::new(),
            extra: String::new(),
            proj_id: 0,
            cam_id: 2,
            follow_viewer: false,
            range: 0,
            exr_compression: String::new(),
            out_space: String::new(),
            custom_first: 0,
            custom_last: 0,
            skip_existing: false,
            keep_source: false,
        };
        g.add(name, kind, vec![Some(from)], [0.0, 0.0]);
    };
    w(t, "Direct", &mut g);
    w(c, "Cached", &mut g);
    let whole = g.add("Whole", NodeKind::read(0, format!("{d}/a.0001.png")), vec![], [0.0, 0.0]);
    let s = g.add("Choice", NodeKind::Switch(Box::new(SwitchParams { which: 1.0 })), vec![Some(a), Some(whole)], [0.0, 0.0]);
    let t2 = g.add("Shift2", NodeKind::TimeOffset { offset: 1 }, vec![Some(s)], [0.0, 0.0]);
    let c2 = g.add("Cache2", NodeKind::DiskCache(Box::default()), vec![Some(t2)], [0.0, 0.0]);
    w(c2, "Chosen", &mut g);
    let scene = dir.join("s.adam");
    g.save(&scene).unwrap();
    let sc = scene.to_string_lossy().replace('\\', "/");
    let v = |a: &[&str]| a.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let farm = |a: &[&str]| adam_render::farm::run(&[v(&["--scene", &sc, "--pool", "256"]), v(a)].concat());
    let older = |f: &str| adam_render::farm::run_legacy(&v(&[&format!("{d}/a.0001.png"), &sc, "--write", "Direct", "--frames", f, "--pool", "256"]));
    let mut got = vec![
        ("direct 4", farm(&["--write", "Direct", "--frames", "4"]), EXIT_OK),
        ("direct 6", farm(&["--write", "Direct", "--frames", "6"]), EXIT_MISSING),
    ];
    got.push(("older 4", older("4"), EXIT_OK));
    got.push(("older 6", older("6"), EXIT_MISSING));
    got.push(("precache 4", farm(&["--precache", "Cache", "--frames", "4"]), EXIT_OK));
    got.push(("precache 6", farm(&["--precache", "Cache", "--frames", "6"]), EXIT_MISSING));
    got.push(("precache 6, already there", farm(&["--precache", "Cache", "--frames", "6"]), EXIT_MISSING));
    got.push(("precache 7", farm(&["--precache", "Cache", "--frames", "7"]), EXIT_MISSING));
    // (a frame kept by a render that does not stop at it, then served)
    got.push(("cached 6, not strict", farm(&["--write", "Cached", "--frames", "6", "--no-strict"]), EXIT_OK));
    got.push(("precached 6, not strict", farm(&["--precache", "Cache", "--frames", "6", "--no-strict"]), EXIT_OK));
    let _ = std::fs::remove_file(dir.join("Cached.0006.png"));
    got.push(("cached 6", farm(&["--write", "Cached", "--frames", "6"]), EXIT_MISSING));
    got.push(("cached 7", farm(&["--write", "Cached", "--frames", "7"]), EXIT_MISSING));
    got.push(("cached 4", farm(&["--write", "Cached", "--frames", "4"]), EXIT_OK));
    got.push(("chosen", farm(&["--write", "Chosen", "--frames", "6-7"]), EXIT_OK));
    got.push(("chosen, served", farm(&["--write", "Chosen", "--frames", "6-7"]), EXIT_OK));
    let wrong: Vec<_> = got.iter().filter(|g| g.1 != g.2).collect();
    assert!(wrong.is_empty(), "(render, exit code, expected): {wrong:?}; Direct.0006 written: {}", dir.join("Direct.0006.png").exists());
    let _ = std::fs::remove_dir_all(&dir);
}
