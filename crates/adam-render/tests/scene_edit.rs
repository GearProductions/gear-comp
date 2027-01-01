//! A scene changed from the command line: `--set`, `--apply`, `--save` (no window; skipped without
//! a graphics card nor a processor device).
use adam_engine::scene_edit::{set_by_name, Change};
use adam_engine::{ConstantParams, Graph, NodeKind};
use adam_render::farm::{run, EXIT_OK, EXIT_USAGE};
use serde_json::json;
use std::path::{Path, PathBuf};

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("adam_scene_edit_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn text(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

fn cli(args: &[&str]) -> i32 {
    let mut a: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    a.extend(["--pool".to_string(), "64".to_string()]);
    run(&a)
}

fn write(path: &str) -> NodeKind {
    let mut k = adam_render::catalog::builtin(&adam_render::headless_engine(64).unwrap().0).into_iter().find(|(n, _)| *n == "Write").unwrap().1;
    if let NodeKind::Write { path: p, format, display, .. } = &mut k {
        // linear, as the plates are
        display.clear();
        *p = path.into();
        *format = "exr32".into();
    }
    k
}

/// Constant (32 x 16) → Write "out" beside the scene.
fn scene(dir: &Path) -> PathBuf {
    let mut g = Graph::default();
    let c = g.add("Constant", NodeKind::Constant(Box::new(ConstantParams { width: 32, height: 16, ..Default::default() })), vec![], [0.0, 0.0]);
    g.add("Out", write("out"), vec![Some(c)], [0.0, 100.0]);
    let p = dir.join("shot.adam");
    g.save(&p).unwrap();
    p
}

fn node<'g>(g: &'g Graph, name: &str) -> &'g adam_engine::Node {
    g.ids().filter_map(|i| g.get(i)).find(|n| n.name == name).unwrap_or_else(|| panic!("no node {name}"))
}

fn width(p: &Path) -> u32 {
    let g = Graph::load(p).unwrap();
    let NodeKind::Constant(c) = &node(&g, "Constant").kind else { panic!() };
    c.width
}

fn exrs(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> =
        std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "exr")).collect();
    v.sort();
    v
}

#[test]
fn a_setting_is_changed_in_a_copy_and_the_scene_stays() {
    if adam_render::headless_engine(64).is_err() {
        return;
    }
    let dir = folder("set");
    let (shot, out) = (scene(&dir), dir.join("new.gcomp"));
    let before = std::fs::read(&shot).unwrap();
    assert_eq!(cli(&["--scene", &text(&shot), "--set", "Constant.width=48", "--set=Out.path=renders/b=1", "--save", &text(&out)]), EXIT_OK);
    assert_eq!(std::fs::read(&shot).unwrap(), before, "the scene given is not written");
    assert_eq!(width(&out), 48);
    let g = Graph::load(&out).unwrap();
    assert!(matches!(&node(&g, "Out").kind, NodeKind::Write { path, .. } if path == "renders/b=1"));
    assert!(exrs(&dir).is_empty() && !dir.join("renders").exists(), "--save alone renders nothing");

    // rendered too, when asked; the scene written over when it is the one named
    assert_eq!(cli(&["--scene", &text(&shot), "--set", "Constant.width=40", "--save", &text(&shot), "--render"]), EXIT_OK);
    assert_eq!(width(&shot), 40);
    let made = exrs(&dir);
    assert_eq!(made.len(), 1, "{made:?}");
    assert_eq!(adam_exr::info(&made[0]).unwrap().parts[0].data_window.width(), 40);

    // without --save: rendered changed, nothing written to the scene
    assert_eq!(cli(&["--scene", &text(&shot), "--set", "Constant.width=24"]), EXIT_OK);
    assert_eq!((width(&shot), adam_exr::info(&made[0]).unwrap().parts[0].data_window.width()), (40, 24));
    // a dry run writes no scene either
    assert_eq!(cli(&["--scene", &text(&shot), "--set", "Constant.width=8", "--save", &text(&shot), "--dry-run"]), EXIT_OK);
    assert_eq!(width(&shot), 40);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_first_failure_leaves_nothing_behind() {
    if adam_render::headless_engine(64).is_err() {
        return;
    }
    let dir = folder("fail");
    let (shot, out, steps) = (scene(&dir), dir.join("new.gcomp"), dir.join("steps.json"));
    let good = ["--scene", &text(&shot), "--set", "Constant.width=48", "--save", &text(&out), "--render"].map(str::to_string);
    let with = |more: &[&str]| cli(&good.iter().map(String::as_str).chain(more.iter().copied()).collect::<Vec<_>>());
    for bad in ["Constnt.width=1", "Constant.widht=1", "Constant.width=wide", "Constant.width=1,2"] {
        assert_eq!(with(&["--set", bad]), EXIT_USAGE, "{bad}");
    }
    let apply = |v: serde_json::Value| {
        std::fs::write(&steps, v.to_string()).unwrap();
        with(&["--apply", &text(&steps)])
    };
    assert_eq!(apply(json!([{"tool": "no_such_tool"}])), EXIT_USAGE);
    assert_eq!(apply(json!([{"tool": "create_node", "args": {"type": "Blurr"}}])), EXIT_USAGE);
    assert_eq!(apply(json!([{"tool": "save"}])), EXIT_USAGE, "--save writes the scene");
    assert_eq!(apply(json!([{"tool": "batch", "args": {"calls": [{"tool": "delete_node", "args": {"id": 99}}]}}])), EXIT_USAGE, "a call of a batch");
    assert_eq!(with(&["--write", "Nope"]), EXIT_USAGE);
    assert_eq!(with(&["--precache", "Nope"]), EXIT_USAGE);
    assert_eq!(with(&["--set", "Out.path=x", "--apply", &text(&steps)]), EXIT_USAGE);
    // (`good` asks for a render: no Write left, the scene is not written either)
    assert_eq!(apply(json!([{"tool": "delete_node", "args": {"id": 1}}])), EXIT_USAGE, "nothing to render");
    let go_on = json!([{"tool": "batch", "args": {"stop_on_error": false, "calls": [{"tool": "delete_node", "args": {"id": 99}}]}}]);
    assert_eq!(apply(go_on), EXIT_USAGE, "a failed call, whatever the batch does next");
    std::fs::write(&steps, "{}").unwrap();
    assert_eq!(with(&["--apply", &text(&steps)]), EXIT_USAGE, "not a list");
    assert!(!out.exists() && exrs(&dir).is_empty());
    // options that do not read
    for bad in [&["--set", "width=1"][..], &["--set", "Constant.width"], &["--save", "a.txt"], &["--save", "a.adam"], &["--set"]] {
        assert_eq!(with(bad), EXIT_USAGE, "{bad:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// From no scene at all: a Read made by its type, given a plate by its path, and rendered.
#[test]
fn a_scene_is_made_with_a_read_and_rendered() {
    if adam_render::headless_engine(64).is_err() {
        return;
    }
    let dir = folder("make");
    std::fs::create_dir_all(dir.join("plates")).unwrap();
    let pixels: Vec<f32> = (0..32 * 16).flat_map(|i| [i as f32 / 100.0, 0.25, 2.0, 1.0]).collect();
    adam_exr::write_rgba(&dir.join("plates/a.exr"), 32, 16, &pixels, false).unwrap();
    let (steps, out) = (dir.join("steps.json"), dir.join("made.gcomp"));
    let list = json!([
        {"tool": "create_node", "args": {"type": "Read", "name": "Plate"}, "label": "plate"},
        {"tool": "set_params", "args": {"id": "$plate.id", "changes": [{"path": "/kind/Read/path", "value": "plates/a.exr"}]}},
        {"tool": "create_node", "args": {"type": "Write", "name": "Out", "inputs": ["$plate.id"]}, "label": "out"},
    ]);
    std::fs::write(&steps, format!("\u{feff}{list}")).unwrap();
    let args = [
        "--apply",
        &text(&steps),
        "--set",
        "Out.path=result",
        "--set",
        "Out.format=exr32",
        "--set",
        "Out.display=",
        "--save",
        &text(&out),
        "--write",
        "Out",
    ];
    assert_eq!(cli(&args), EXIT_OK);
    let g = Graph::load(&out).unwrap();
    assert!(matches!(&node(&g, "Plate").kind, NodeKind::Read { path, .. } if path == "plates/a.exr"));
    let made = exrs(&dir);
    assert_eq!(made.len(), 1, "{made:?}");
    let part = adam_exr::find_beauty_part(&adam_exr::info(&made[0]).unwrap()).unwrap();
    let (planes, _) = adam_exr::read_part_channels(&made[0], part, &["R", "G", "B"]).unwrap();
    let got: Vec<f32> = planes[0].data.iter().zip(&planes[1].data).zip(&planes[2].data).flat_map(|((r, g), b)| [*r, *g, *b]).collect();
    let want: Vec<f32> = pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    assert_eq!(got.len(), want.len());
    let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(worst <= 0.002, "the plate's pixels: {worst}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Read without a file stays without one: neither a new one nor the scene's own takes the
/// plate another Read opened.
#[test]
fn a_read_without_a_file_stays_so() {
    if adam_render::headless_engine(64).is_err() {
        return;
    }
    let dir = folder("blank");
    adam_exr::write_rgba(&dir.join("a.exr"), 8, 8, &[0.5; 8 * 8 * 4], false).unwrap();
    let mut g = Graph::default();
    g.add("Plate", NodeKind::read(0, "a.exr"), vec![], [0.0, 0.0]);
    g.add("Blank", NodeKind::read(0, ""), vec![], [100.0, 0.0]);
    let (shot, out, steps) = (dir.join("shot.adam"), dir.join("new.gcomp"), dir.join("steps.json"));
    g.save(&shot).unwrap();
    std::fs::write(&steps, json!([{"tool": "create_node", "args": {"type": "Read", "name": "New"}}]).to_string()).unwrap();
    assert_eq!(cli(&["--scene", &text(&shot), "--apply", &text(&steps), "--save", &text(&out)]), EXIT_OK);
    let g = Graph::load(&out).unwrap();
    for (name, want) in [("Plate", "a.exr"), ("Blank", ""), ("New", "")] {
        let NodeKind::Read { path, .. } = &node(&g, name).kind else { panic!() };
        assert_eq!(path, want, "{name}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// What `--set` answers: the setting, its value before and after; and its refusals.
#[test]
fn a_set_tells_what_it_changed() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
    let cat = adam_render::catalog::with_reads(adam_render::catalog::builtin(&e));
    let add = |e: &mut adam_engine::Engine, ty: &str| {
        let k = cat.iter().find(|(n, _)| *n == ty).unwrap().1.clone();
        let n = k.input_names().len();
        e.graph.add(ty, k, vec![None; n], [0.0, 0.0])
    };
    for ty in ["Transform", "Merge", "Read", "Constant"] {
        add(&mut e, ty);
    }
    let mut set = |s: &str| set_by_name(&mut e, &cat, s);
    let one = |v: Vec<Change>| match &v[..] {
        [Change::Setting { node, knob, old, new, .. }] => (node.clone(), knob.clone(), old.clone(), new.clone()),
        v => panic!("one setting expected: {v:?}"),
    };
    assert_eq!(one(set("Transform.translate.x=12.5").unwrap()), ("Transform".into(), "translate[0]".into(), json!(0.0), json!(12.5)));
    // a list, only the values that differ are told
    assert_eq!(one(set("Transform.translate=12.5,-3").unwrap()).1, "translate[1]");
    assert_eq!(set("Transform.translate=12.5,-3").unwrap(), vec![], "it held these values");
    // a Merge's mode by its name; a setting left out of the value at its default
    assert_eq!(one(set("Merge.params[0]=plus").unwrap()).1, "params[0]");
    assert_eq!(one(set("Read.first=1001").unwrap()), ("Read".into(), "first".into(), json!(null), json!(1001)));
    assert_eq!(one(set("Read.on_missing=black").unwrap()).3, json!("black"));
    // refused, the near names given
    let err = set("Transfrom.translate.x=1").unwrap_err();
    assert!(err.contains("Transform"), "{err}");
    let err = set("Constant.widht=1").unwrap_err();
    assert!(err.contains("nearest: width"), "{err}");
    assert!(set("Read.on_missing=Perhaps").is_err());
    assert!(set("Read.source=3").is_err(), "a number of the session, not a setting");
    // an animated setting would not keep the value
    let id = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == "Constant").unwrap();
    adam_engine::agent::call(&mut e, &cat, "set_expression", &json!({"id": id, "path": "width", "expression": "40"})).unwrap();
    let err = set_by_name(&mut e, &cat, "Constant.width=8").unwrap_err();
    assert!(err.contains("animated"), "{err}");
}

/// An agent's tools, called on an open scene: a new Read is black until it is given a file, then
/// opens it as a file the user picks (an sRGB picture in the space that shows it as a player does).
#[test]
fn an_agent_gives_a_new_read_its_file() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
    let dir = folder("agent_read");
    let (first, second) = (dir.join("first.png"), dir.join("second.png"));
    image::RgbImage::from_pixel(20, 10, image::Rgb([90, 120, 150])).save(&first).unwrap();
    image::RgbImage::from_pixel(30, 12, image::Rgb([90, 120, 150])).save(&second).unwrap();
    e.viewer_ocio = Some(("sRGB - Display".into(), "ACES 2.0 - SDR 100 nits (Rec.709)".into()));
    let cat = adam_render::catalog::with_reads(adam_render::catalog::builtin(&e));
    let mut call = |tool: &str, a: serde_json::Value| adam_engine::agent::call(&mut e, &cat, tool, &a).unwrap();
    let ids = ["A", "B"].map(|n| call("create_node", json!({"type": "Read", "name": n}))["id"].clone());
    let set = |id: &serde_json::Value, path: String| json!({"id": id, "changes": [{"path": "/kind/Read/path", "value": path}]});
    assert_eq!(call("set_params", set(&ids[0], text(&first))), json!({"ok": true}));
    let seen =
        |v: serde_json::Value| (v["size"].clone(), v["value"]["params"][0].as_f64().unwrap() as f32, v["value"]["kind"]["Read"]["path"].clone());
    let space = adam_engine::image_io::InputSpace::OutputAcesSrgb.code();
    assert_eq!(seen(call("node_details", json!({"id": ids[0]}))), (json!([20, 10]), space, json!(text(&first))));
    // the other one has no file, and does not take the first one's
    let b = seen(call("node_details", json!({"id": ids[1]})));
    assert!(b.0 != json!([20, 10]) && b.1 == 0.0 && b.2 == json!(""), "{b:?}");
    // another file; the space the user chose stays
    call("set_params", set(&ids[0], text(&second)));
    assert_eq!(seen(call("node_details", json!({"id": ids[0]}))).0, json!([30, 12]));
    // a file that is not there: said, the path kept
    let gone = text(&dir.join("gone.png"));
    let answer = call("set_params", set(&ids[1], gone.clone()));
    assert!(answer["not_opened"].as_str().is_some_and(|m| m.contains("gone.png")), "{answer}");
    assert_eq!(seen(call("node_details", json!({"id": ids[1]}))).2, json!(gone));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every type of the Node menu a scene can be given without a window, and the window's agent list
/// built on the same entries: each once.
#[test]
fn the_catalog_has_each_type_once() {
    let Ok((e, _, _)) = adam_render::headless_engine(64) else { return };
    let cat = adam_render::catalog::with_reads(adam_render::catalog::builtin(&e));
    let mut names: Vec<&str> = cat.iter().map(|(n, _)| *n).collect();
    assert!(["Read", "ReadGeo", "Write", "Merge"].iter().all(|n| names.contains(n)));
    let count = names.len();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), count);
}
