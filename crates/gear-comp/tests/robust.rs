//! Robustness and agent glue on a real graphics card (skipped without one): pixels exchanged
//! with NumPy files, checkpoints, batches, GPU errors and a lost device (no panic, errors
//! reported, the farm retries on a new device).

use adam_engine::agent::{self, Catalog};
use adam_engine::{ConstantParams, Engine, NodeKind};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn catalog() -> Catalog {
    vec![("Constant", NodeKind::Constant(Box::default())), ("Blur", NodeKind::Blur), ("Grade", NodeKind::Grade)]
}

fn folder(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("adam_robust_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A float EXR of w x h with a different value in every pixel (x, y: top row first).
fn gradient_exr(path: &Path, w: usize, h: usize) -> Vec<f32> {
    let mut px = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            px.extend([x as f32 / w as f32, y as f32 / h as f32, (x + y) as f32 * 0.01, 0.25 + 0.5 * ((x * 7 + y * 3) % 11) as f32 / 11.0]);
        }
    }
    adam_exr::write_rgba(path, w, h, &px, false).unwrap();
    px
}

fn read_node(e: &mut Engine, path: &Path, name: &str) -> usize {
    let (src, keep) = e.read_file_as(path, false).unwrap();
    e.graph.add(name, NodeKind::read(src, keep), vec![], [0.0, 0.0])
}

fn call(e: &mut Engine, tool: &str, args: Value) -> Result<Value, String> {
    agent::call(e, &catalog(), tool, &args)
}

fn pick(e: &mut Engine, id: usize, x: i64, y: i64) -> [f32; 4] {
    let v = call(e, "pick_pixel", json!({"id": id, "x": x, "y": y})).unwrap();
    serde_json::from_value(v["value"].clone()).unwrap()
}

/// export_pixels writes what pick_pixel reads (top row first, rect and level as image_stats),
/// import_pixels brings it back as a Read with the same pixels; shapes and dtypes it does not
/// take are refused with what to do.
#[test]
fn pixels_round_trip() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("pixels");
    let (w, h) = (300usize, 270usize); // more than one tile each way
    gradient_exr(&dir.join("grad.exr"), w, h);
    let rd = read_node(&mut e, &dir.join("grad.exr"), "Grad");
    let out = dir.join("all.npy");
    let r = call(&mut e, "export_pixels", json!({"id": rd, "path": out.to_string_lossy()})).unwrap();
    assert_eq!(
        (r["width"].as_u64(), r["height"].as_u64(), r["channels"].as_u64(), r["dtype"].as_str()),
        (Some(w as u64), Some(h as u64), Some(4), Some("float32"))
    );
    let arr = adam_engine::npy::read(&out).unwrap();
    assert_eq!(arr.shape, vec![h, w, 4]);
    for (x, y) in [(0usize, 0usize), (299, 0), (0, 269), (257, 261), (13, 140)] {
        let want = pick(&mut e, rd, x as i64, y as i64);
        let got = &arr.data[(y * w + x) * 4..(y * w + x) * 4 + 4];
        assert_eq!(got, &want[..], "pixel {x}, {y}");
    }
    // a rect [x0, y0, x1, y1], y down, x1 / y1 excluded
    let r = call(&mut e, "export_pixels", json!({"id": rd, "rect": [10, 20, 14, 23], "path": dir.join("rect.npy").to_string_lossy()})).unwrap();
    assert_eq!((r["width"].as_u64(), r["height"].as_u64()), (Some(4), Some(3)));
    let sub = adam_engine::npy::read(&dir.join("rect.npy")).unwrap();
    assert_eq!(&sub.data[..4], &pick(&mut e, rd, 10, 20)[..]);
    assert_eq!(&sub.data[(2 * 4 + 3) * 4..(2 * 4 + 3) * 4 + 4], &pick(&mut e, rd, 13, 22)[..]);
    // half resolution: the size halves, the default file lands in the exchange folder
    let r = call(&mut e, "export_pixels", json!({"id": rd, "level": 1})).unwrap();
    assert_eq!((r["width"].as_u64(), r["height"].as_u64()), (Some(150), Some(135)));
    assert!(r["path"].as_str().unwrap().contains("/exchange/"));
    let _ = std::fs::remove_file(r["path"].as_str().unwrap());
    // errors
    assert!(call(&mut e, "export_pixels", json!({"id": rd, "layer": "nope"})).unwrap_err().contains("no layer"));
    assert!(call(&mut e, "export_pixels", json!({"id": rd, "rect": [5000, 5000, 6000, 6000]})).unwrap_err().contains("outside"));
    assert!(call(&mut e, "export_pixels", json!({"id": 999})).is_err());
    // the path: a .npy only, an existing file only with overwrite (replaced whole)
    let scene = dir.join("shot.adam");
    std::fs::write(&scene, "scene").unwrap();
    for ow in [false, true] {
        let err = call(&mut e, "export_pixels", json!({"id": rd, "path": scene.to_string_lossy(), "overwrite": ow})).unwrap_err();
        assert!(err.contains("must be a .npy file"), "{err}");
    }
    assert_eq!(std::fs::read_to_string(&scene).unwrap(), "scene");
    let rect = dir.join("rect.npy");
    assert!(call(&mut e, "export_pixels", json!({"id": rd, "rect": [0, 0, 2, 2], "path": rect.to_string_lossy()})).unwrap_err().contains("overwrite: true"));
    assert_eq!(adam_engine::npy::read(&rect).unwrap().shape, vec![3, 4, 4], "the file refused is untouched");
    call(&mut e, "export_pixels", json!({"id": rd, "rect": [0, 0, 2, 2], "path": rect.to_string_lossy(), "overwrite": true})).unwrap();
    assert_eq!(adam_engine::npy::read(&rect).unwrap().shape, vec![2, 2, 4]);

    // back into the scene: a Read of the same pixels
    let r = call(&mut e, "import_pixels", json!({"path": out.to_string_lossy(), "name": "Back", "x": 300, "y": 10})).unwrap();
    let back = r["id"].as_u64().unwrap() as usize;
    assert_eq!((r["width"].as_u64(), r["height"].as_u64(), r["name"].as_str()), (Some(w as u64), Some(h as u64), Some("Back")));
    assert_eq!(e.graph.get(back).unwrap().pos, [300.0, 10.0]);
    assert!(Path::new(r["path"].as_str().unwrap()).is_file());
    for (x, y) in [(0i64, 0i64), (299, 269), (128, 7)] {
        assert_eq!(pick(&mut e, back, x, y), pick(&mut e, rd, x, y), "pixel {x}, {y}");
    }
    // one channel: a matte r = g = b = a; three: alpha 1; float16 files too
    adam_engine::npy::write_f32(&dir.join("matte.npy"), &[2, 3], &[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]).unwrap();
    let m = call(&mut e, "import_pixels", json!({"path": dir.join("matte.npy").to_string_lossy()})).unwrap();
    let m = m["id"].as_u64().unwrap() as usize;
    let v = pick(&mut e, m, 2, 1);
    assert!(v.iter().all(|c| (c - 0.5).abs() < 1e-3), "{v:?}");
    adam_engine::npy::write_f32(&dir.join("rgb.npy"), &[1, 2, 3], &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap();
    let c = call(&mut e, "import_pixels", json!({"path": dir.join("rgb.npy").to_string_lossy()})).unwrap();
    let v = pick(&mut e, c["id"].as_u64().unwrap() as usize, 1, 0);
    assert!((v[0] - 0.4).abs() < 1e-3 && (v[2] - 0.6).abs() < 1e-3 && v[3] == 1.0, "{v:?}");
    adam_engine::npy::write_f32(&dir.join("bad.npy"), &[2, 2, 2], &[0.0; 8]).unwrap();
    assert!(call(&mut e, "import_pixels", json!({"path": dir.join("bad.npy").to_string_lossy()})).unwrap_err().contains("not supported"));
    assert!(call(&mut e, "import_pixels", json!({"path": dir.join("none.npy").to_string_lossy()})).is_err());
    // more than 8192 x 8192 pixels, or less data than the header declares: refused from the header
    let crafted = |shape: &str, body: usize| {
        let mut d = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape}, }}").into_bytes();
        d.resize((d.len() + 11).next_multiple_of(64) - 11, b' ');
        d.push(b'\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend((d.len() as u16).to_le_bytes());
        b.extend(d);
        b.extend(vec![0u8; body]);
        b
    };
    std::fs::write(dir.join("huge.npy"), crafted("(8193, 8192)", 16)).unwrap();
    let err = call(&mut e, "import_pixels", json!({"path": dir.join("huge.npy").to_string_lossy()})).unwrap_err();
    assert!(err.contains("more than 67108864 pixels"), "{err}");
    std::fs::write(dir.join("short.npy"), crafted("(64, 64, 4)", 16)).unwrap();
    let err = call(&mut e, "import_pixels", json!({"path": dir.join("short.npy").to_string_lossy()})).unwrap_err();
    assert!(err.contains("truncated .npy data"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// revert puts back exactly the graph of the checkpoint (same RON as undo keeps) and attaches
/// its Reads to their files again; checkpoints of another scene are refused; the oldest go.
#[test]
fn checkpoint_and_revert() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("checkpoint");
    gradient_exr(&dir.join("a.exr"), 64, 32);
    adam_exr::write_rgba(&dir.join("b.exr"), 64, 32, &[0.9; 64 * 32 * 4], false).unwrap();
    let rd = read_node(&mut e, &dir.join("a.exr"), "Read1");
    let gr = e.graph.add("Blur1", NodeKind::Blur, vec![Some(rd), None], [0.0, 60.0]);
    e.graph.get_mut(gr).unwrap().params[0] = 3.0;
    // a linked copy with an overridden setting: the link and the override come back too
    let linked = e.graph.add("Blur2", NodeKind::Blur, vec![Some(rd), None], [200.0, 60.0]);
    e.graph.link_to(linked, gr).unwrap();
    e.graph.get_mut(linked).unwrap().overrides.insert("/params/1".into());
    e.graph.rehash(&e.sources);
    e.set_frame(5);
    let before = e.graph.to_ron_string();
    let a_pixel = pick(&mut e, gr, 10, 10);
    let cp = call(&mut e, "checkpoint", json!({"label": "before trying"})).unwrap();
    assert_eq!((cp["label"].as_str(), cp["nodes"].as_u64()), (Some("before trying"), Some(3)));
    let id = cp["id"].as_u64().unwrap();
    // changes: a setting, a new node, a deleted node, the Read on another file, another frame
    call(&mut e, "set_params", json!({"id": gr, "changes": [{"path": "/params/0", "value": 9.0}]})).unwrap();
    call(&mut e, "create_node", json!({"type": "Blur", "inputs": [gr]})).unwrap();
    call(
        &mut e,
        "set_params",
        json!({"id": rd, "changes": [{"path": "/kind/Read/path", "value": dir.join("b.exr").to_string_lossy().replace('\\', "/")}]}),
    )
    .unwrap();
    e.resolve_reads();
    assert_ne!(pick(&mut e, gr, 10, 10), a_pixel);
    e.graph.unlink(linked);
    e.set_frame(9);
    let r = call(&mut e, "revert", json!({"id": id})).unwrap();
    assert_eq!(r["ok"], true);
    // the frame stays; at the checkpoint's frame, exactly the checkpoint's graph
    assert_eq!(e.graph.frame, 9);
    e.set_frame(5);
    assert_eq!(e.graph.to_ron_string(), before);
    assert_eq!(e.graph.master_of(linked), Some(gr));
    assert!(e.graph.get(linked).unwrap().overrides.contains("/params/1"));
    assert_eq!(pick(&mut e, gr, 10, 10), a_pixel);
    // the Read's file opened again even when the session's sources changed (its slot now holds
    // another image)
    call(&mut e, "set_params", json!({"id": gr, "changes": [{"path": "/params/0", "value": 0.0}]})).unwrap();
    let a_slot = e.sources.iter().position(|s| s.name.replace('\\', "/").ends_with("a.exr")).expect("a.exr opened");
    e.sources.replace(a_slot, adam_engine::Source::synthetic(64, 32));
    call(&mut e, "revert", json!({"id": id})).unwrap();
    assert_eq!(pick(&mut e, gr, 10, 10), a_pixel);
    let Some(NodeKind::Read { source, .. }) = e.graph.get(rd).map(|n| n.kind.clone()) else { panic!("Read") };
    assert!(e.sources[source].name.replace('\\', "/").ends_with("a.exr"), "{}", e.sources[source].name);
    // listed, kept after a revert; unknown ids and other scenes refused
    let l = call(&mut e, "list_checkpoints", json!({})).unwrap();
    assert_eq!(l["checkpoints"][0]["id"].as_u64(), Some(id));
    assert_eq!(l["checkpoints"][0]["this_scene"], true);
    assert!(call(&mut e, "revert", json!({"id": 777})).unwrap_err().contains("no checkpoint"));
    // another scene opened: refused; two untitled scenes in turn are not the same scene either
    e.scene_name = "X:/other.adam".into();
    e.new_scene_session();
    assert!(call(&mut e, "revert", json!({"id": id})).unwrap_err().contains("another scene (untitled)"));
    e.scene_name.clear();
    let first = call(&mut e, "checkpoint", json!({"label": "untitled 1"})).unwrap()["id"].as_u64().unwrap();
    e.new_scene_session();
    let err = call(&mut e, "revert", json!({"id": first})).unwrap_err();
    assert!(err.contains("an earlier untitled scene"), "{err}");
    let l = call(&mut e, "list_checkpoints", json!({})).unwrap();
    assert_eq!(l["checkpoints"].as_array().unwrap().last().unwrap()["this_scene"], false);
    // undo-like replacements of the graph keep the scene: its checkpoints still apply
    let second = call(&mut e, "checkpoint", json!({"label": "untitled 2"})).unwrap()["id"].as_u64().unwrap();
    e.graph = adam_engine::Graph::from_ron_str(&e.graph.to_ron_string()).unwrap();
    assert_eq!(call(&mut e, "revert", json!({"id": second})).unwrap()["ok"], true);
    // the last 50 kept
    for k in 0..55 {
        call(&mut e, "checkpoint", json!({"label": format!("c{k}")})).unwrap();
    }
    let l = call(&mut e, "list_checkpoints", json!({})).unwrap();
    let list = l["checkpoints"].as_array().unwrap();
    assert_eq!(list.len(), 50);
    assert_eq!(list.last().unwrap()["label"], "c54");
    assert!(list.iter().all(|c| c["id"].as_u64() != Some(id)));
    let _ = std::fs::remove_dir_all(&dir);
}

/// batch runs each call as alone, stops at the first failure (or not), refuses a nested batch,
/// and the graph is rehashed once for the whole batch.
#[test]
fn batch_calls() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
    let c = e.graph.add("C", NodeKind::Constant(Box::new(ConstantParams { width: 32, height: 32, ..Default::default() })), vec![], [0.0, 0.0]);
    let set =
        |k: usize, v: f64| json!({"tool": "set_params", "args": {"id": c, "changes": [{"path": format!("/kind/Constant/color/{k}"), "value": v}]}});
    let before = adam_engine::agent_robust::tool_rehashes();
    let r = call(&mut e, "batch", json!({"calls": [set(0, 0.5), set(1, 0.25), set(2, 0.125), {"tool": "scene_overview"}]})).unwrap();
    assert_eq!(adam_engine::agent_robust::tool_rehashes() - before, 1, "one rehash per batch");
    assert_eq!((r["ran"].as_u64(), r["failed"].as_u64(), r.get("stopped_at")), (Some(4), Some(0), None));
    assert_eq!(r["results"][3]["result"]["nodes"][0]["id"].as_u64(), Some(c as u64));
    let v = pick(&mut e, c, 3, 3);
    assert_eq!(&v[..3], &[0.5, 0.25, 0.125]);
    // stop on the failed call (the ones before stay done)
    let r = call(&mut e, "batch", json!({"calls": [set(0, 1.0), {"tool": "set_params", "args": {"id": 999, "changes": []}}, set(1, 1.0)]})).unwrap();
    assert_eq!((r["ran"].as_u64(), r["failed"].as_u64(), r["stopped_at"].as_u64()), (Some(2), Some(1), Some(1)));
    assert_eq!(r["results"][1]["ok"], false);
    assert!(r["results"][1]["error"].as_str().unwrap().contains("no node"));
    assert_eq!(pick(&mut e, c, 3, 3)[..2], [1.0, 0.25]);
    // or go on
    let r = call(
        &mut e,
        "batch",
        json!({"stop_on_error": false, "calls": [{"tool": "nope"}, {"tool": "batch", "args": {"calls": []}}, {"tool": "list_ui"}, set(1, 1.0)]}),
    )
    .unwrap();
    assert_eq!((r["ran"].as_u64(), r["failed"].as_u64()), (Some(4), Some(3)));
    assert!(r["results"][1]["error"].as_str().unwrap().contains("cannot contain another batch"));
    assert!(r["results"][2]["error"].as_str().unwrap().contains("window"));
    assert_eq!(r["results"][3]["ok"], true);
    assert!(call(&mut e, "batch", json!({"calls": []})).is_err());
    assert!(call(&mut e, "batch", json!({})).unwrap_err().contains("calls"));
}

/// A batch holds 128 slots. Missing mask tiles on both sides of the boundary stay empty,
/// and the next mapped batch continues at the right index even with repeated references.
#[test]
fn borrowed_tiles_keep_their_indices_across_batches() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
    let image = NodeKind::Constant(Box::new(ConstantParams { width: 256, height: 256, color: [0.125, 0.25, 0.5, 1.0] }));
    let c = e.graph.add("C", image, vec![], [0.0, 0.0]);
    e.set_frame(1);
    e.begin_frame();
    let r = e.eval(c, adam_engine::RGBA, 0, &[adam_core::TileCoord { tx: 0, ty: 0 }])[0];
    let expected = e.try_read_tile(r).unwrap();
    assert!(expected.iter().any(|&v| v != 0));
    let mut refs = [adam_engine::NO_TILE; 130];
    for i in [0, 126, 129] {
        refs[i] = r;
    }
    let mut next = 0;
    e.visit_tiles_half(&refs, |i, words| {
        assert_eq!(i, next);
        if refs[i] == adam_engine::NO_TILE {
            assert!(words.is_empty());
        } else {
            assert!(words == expected.as_slice(), "wrong data at index {i}");
        }
        next += 1;
    });
    assert_eq!(next, refs.len());
}

/// A validation error on the device (wgpu's default: a panic) is recorded, reported as the
/// frame's GPU error, and nothing panics.
#[test]
fn uncaptured_error_recorded() {
    let Ok((e, device, _)) = adam_render::headless_engine(64) else { return };
    let mark = e.gpu_mark();
    assert!(e.gpu_failure_since(mark).is_none());
    // a mapped buffer whose size is not a multiple of 4: refused by validation
    let _bad =
        device.create_buffer(&wgpu::BufferDescriptor { label: Some("bad"), size: 3, usage: wgpu::BufferUsages::MAP_WRITE, mapped_at_creation: true });
    let f = e.gpu_failure_since(mark).expect("error recorded");
    assert!(f.starts_with("GPU error: "), "{f}");
    assert!(!e.gpu_lost());
    assert!(!e.gpu_errors().is_empty());
}

/// A lost device (destroyed, as a driver reset loses it): no panic anywhere, measurements and
/// renders fail with "GPU device lost", tools are refused at once.
#[test]
fn device_loss_without_panic() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
    let dir = folder("loss");
    let c =
        e.graph.add("C", NodeKind::Constant(Box::new(ConstantParams { width: 300, height: 200, color: [0.5, 0.5, 0.5, 1.0] })), vec![], [0.0, 0.0]);
    let wr = e.graph.add(
        "W",
        NodeKind::Write {
            path: dir.join("out").to_string_lossy().replace('\\', "/"),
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
            custom_first: 0,
            custom_last: 0,
            skip_existing: false,
            keep_source: false,
        },
        vec![Some(c)],
        [0.0, 60.0],
    );
    assert!(call(&mut e, "image_stats", json!({"id": c})).is_ok());
    let mark = e.gpu_mark();
    e.simulate_device_loss();
    assert!(e.gpu_lost());
    // evaluation and read back on the lost device: black, no panic
    e.graph.get_mut(c).unwrap().kind = NodeKind::Constant(Box::new(ConstantParams { width: 300, height: 200, color: [0.7, 0.5, 0.5, 1.0] }));
    e.begin_frame();
    let refs = e.eval(c, adam_engine::RGBA, 0, &[adam_core::TileCoord { tx: 0, ty: 0 }]);
    e.end_frame();
    let _ = e.read_tile(refs[0]);
    let fallback = e.read_tiles_half(&[refs[0], adam_engine::NO_TILE]);
    assert_eq!(fallback[0].len(), adam_engine::SLOT_U32 as usize);
    assert!(fallback[0].iter().all(|&v| v == 0));
    assert!(fallback[1].is_empty());
    assert!(e.try_read_tile(refs[0]).unwrap_err().starts_with("GPU device lost"));
    assert!(e.gpu_failure_since(mark).unwrap().starts_with("GPU device lost"));
    // a render fails with the reason, no file
    let err = adam_render::render_write(&mut e, wr, None, 1).unwrap_err().to_string();
    assert!(err.contains("GPU device lost"), "{err}");
    assert!(!dir.join("out.exr").exists());
    // tools: refused at once with the reason
    for (tool, args) in [("image_stats", json!({"id": c})), ("scene_overview", json!({})), ("export_pixels", json!({"id": c}))] {
        let err = call(&mut e, tool, args).unwrap_err();
        assert!(err.starts_with("GPU device lost: "), "{tool}: {err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The farm: a device lost during a frame prints `Error:` with the reason, renders the frame
/// again on a new device and succeeds (`GEAR_COMP_TEST_DEVICE_LOSS=once`); lost again on the new
/// device (`always`): exit code 1.
#[test]
fn farm_retries_on_a_new_device() {
    if adam_render::headless_engine(64).is_err() {
        return;
    }
    let dir = folder("farm");
    let fwd = |p: &Path| p.to_string_lossy().replace('\\', "/");
    let mut g = adam_engine::Graph::default();
    let c = g.add("C", NodeKind::Constant(Box::new(ConstantParams { width: 64, height: 48, color: [0.25, 0.5, 0.75, 1.0] })), vec![], [0.0, 0.0]);
    g.add(
        "Out",
        NodeKind::Write {
            path: format!("{}/out.####", fwd(&dir)),
            format: "exr16".into(),
            display: String::new(),
            view: String::new(),
            extra: String::new(),
            proj_id: 0,
            cam_id: 2,
            follow_viewer: false,
            range: 1,
            exr_compression: String::new(),
            out_space: String::new(),
            custom_first: 0,
            custom_last: 0,
            skip_existing: false,
            keep_source: false,
        },
        vec![Some(c)],
        [0.0, 100.0],
    );
    let scene = dir.join("loss.adam");
    g.save(&scene).unwrap();
    let farm = |mode: &str, json: bool| {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_gear-comp"));
        cmd.args(["--scene", &fwd(&scene), "--pool", "64", "--frames", "1-2"]).env("GEAR_COMP_TEST_DEVICE_LOSS", mode);
        if json {
            cmd.arg("--json");
        }
        cmd.output().unwrap()
    };
    let o = farm("once", false);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(0), "{err}");
    assert!(err.contains("Error: Out frame 1: GPU device lost") && err.contains("again on a new GPU device"), "{err}");
    assert!(dir.join("out.0001.exr").is_file() && dir.join("out.0002.exr").is_file());
    let px = adam_exr::read_part_channels(&dir.join("out.0001.exr"), 0, &["R", "G", "B"]).unwrap().0;
    assert!((px[1].data[0] - 0.5).abs() < 1e-3, "frame rendered right after the retry");
    // --json: an error event marked retrying, then the frames
    let o = farm("once", true);
    let out = String::from_utf8_lossy(&o.stdout);
    let events: Vec<Value> = out.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    assert!(
        events.iter().any(|v| v["event"] == "error" && v["retrying"] == true && v["message"].as_str().unwrap_or("").contains("GPU device lost")),
        "{out}"
    );
    assert_eq!(events.iter().filter(|v| v["event"] == "rendered").count(), 2, "{out}");
    // lost again: exit code 1, the reason given
    let o = farm("always", false);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(err.contains("again on a new GPU device"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The farm's retry on a new device keeps the graph as the hooks left it: a hook script changes
/// a setting before the first frame, the device is lost at that frame (`GEAR_COMP_TEST_DEVICE_LOSS=once`)
/// and the frame rendered again, and every later one, shows the change, not the file's value
/// (skipped without a Python: set GEAR_COMP_PYTHON).
#[test]
fn farm_retry_keeps_hook_changes() {
    if adam_engine::script_host::python().is_err() {
        eprintln!("skipped: no Python (GEAR_COMP_PYTHON)");
        return;
    }
    if adam_render::headless_engine(64).is_err() {
        return;
    }
    let dir = folder("farm_hooks");
    let fwd = |p: &Path| p.to_string_lossy().replace('\\', "/");
    let mut g = adam_engine::Graph::default();
    let c = g.add("C", NodeKind::Constant(Box::new(ConstantParams { width: 64, height: 48, color: [0.25, 0.5, 0.75, 1.0] })), vec![], [0.0, 0.0]);
    g.add(
        "Out",
        NodeKind::Write {
            path: format!("{}/out.####", fwd(&dir)),
            format: "exr16".into(),
            display: String::new(),
            view: String::new(),
            extra: String::new(),
            proj_id: 0,
            cam_id: 2,
            follow_viewer: false,
            range: 1,
            exr_compression: String::new(),
            out_space: String::new(),
            custom_first: 0,
            custom_last: 0,
            skip_existing: false,
            keep_source: false,
        },
        vec![Some(c)],
        [0.0, 100.0],
    );
    let scene = dir.join("hooked.adam");
    g.save(&scene).unwrap();
    let hook = dir.join("green.py");
    std::fs::write(
        &hook,
        "import gear_comp\nc = [n for n in gear_comp.tools.scene_overview()['nodes'] if n['name'] == 'C'][0]['id']\ngear_comp.tools.set_params(id=c, changes=[{'path': '/kind/Constant/color/1', 'value': 0.875}])\n",
    )
    .unwrap();
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_gear-comp"))
        .args(["--scene", &fwd(&scene), "--pool", "64", "--frames", "1-2", "--script", &fwd(&hook)])
        .env("GEAR_COMP_TEST_DEVICE_LOSS", "once")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(0), "{err}");
    assert!(err.contains("Error: Out frame 1: GPU device lost") && err.contains("again on a new GPU device"), "{err}");
    for f in ["out.0001.exr", "out.0002.exr"] {
        let px = adam_exr::read_part_channels(&dir.join(f), 0, &["R", "G", "B"]).unwrap().0;
        assert!((px[1].data[0] - 0.875).abs() < 1e-3, "{f}: green {} (the file says 0.5, the hook 0.875)", px[1].data[0]);
        assert!((px[0].data[0] - 0.25).abs() < 1e-3, "{f}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The tools that do what the user does in the graph and the timeline: one key deleted or its
/// interpolation set, the project's fps and range, linked clones, the nodes' look, a backdrop;
/// the menus' tools are refused outside the window.
#[test]
fn user_parity_tools() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
    let g = call(&mut e, "create_node", json!({"type": "Grade"})).unwrap()["id"].as_u64().unwrap() as usize;
    let b = call(&mut e, "create_node", json!({"type": "Grade"})).unwrap()["id"].as_u64().unwrap() as usize;
    let path = "/params/4";
    call(&mut e, "set_key", json!({"id": g, "path": path, "frame": 1, "value": 1.0})).unwrap();
    call(&mut e, "set_key", json!({"id": g, "path": path, "frame": 10, "value": 2.0, "interp": "constant"})).unwrap();
    call(&mut e, "set_key", json!({"id": g, "path": path, "frame": 20, "value": 3.0})).unwrap();
    let curve = &e.graph.get(g).unwrap().anim[path];
    assert_eq!(curve.keys[curve.key_at(10.0).unwrap()].interp, adam_engine::anim::Interp::Constant);
    assert!(call(&mut e, "set_key", json!({"id": g, "path": path, "frame": 2, "value": 1.0, "interp": "wobbly"})).is_err());
    assert!(call(&mut e, "delete_key", json!({"id": g, "path": path, "frame": 5})).unwrap_err().contains("no key"));
    assert_eq!(call(&mut e, "delete_key", json!({"id": g, "path": path, "frame": 10})).unwrap()["keys_left"], 2);
    // project
    let r = call(&mut e, "set_project", json!({"fps": 24, "first": 1001, "last": 1100})).unwrap();
    assert_eq!((r["fps"].as_f64(), r["first"].as_i64(), r["last"].as_i64()), (Some(24.0), Some(1001), Some(1100)));
    assert!(call(&mut e, "set_project", json!({"first": 50, "last": 10})).is_err());
    // linked clones
    let r = call(&mut e, "link_nodes", json!({"action": "duplicate", "id": g})).unwrap();
    let clone = r["id"].as_u64().unwrap() as usize;
    assert_eq!(e.graph.get(clone).unwrap().link, Some(e.graph.get(g).unwrap().uid));
    call(&mut e, "link_nodes", json!({"action": "link", "id": b, "master": g})).unwrap();
    assert!(e.graph.get(b).unwrap().link.is_some());
    call(&mut e, "link_nodes", json!({"action": "unlink", "id": b})).unwrap();
    assert!(e.graph.get(b).unwrap().link.is_none());
    // look
    call(&mut e, "node_style", json!({"ids": [g, b], "color": [200, 10, 10], "hide_input": true, "hide_mask": true, "thumbnail": false})).unwrap();
    let n = e.graph.get(b).unwrap();
    assert_eq!((n.color, n.hide_input, n.hide_mask, n.thumb), (Some([200, 10, 10]), true, true, false));
    call(&mut e, "node_style", json!({"ids": [b], "color": null})).unwrap();
    assert_eq!(e.graph.get(b).unwrap().color, None);
    call(&mut e, "node_style", json!({"ids": [b], "bookmark": true})).unwrap();
    assert!(e.graph.get(b).unwrap().bookmark && !e.graph.get(g).unwrap().bookmark);
    let overview = call(&mut e, "scene_overview", json!({})).unwrap();
    assert!(overview["nodes"].as_array().unwrap().iter().any(|n| n["id"] == b && n["bookmark"] == true), "{overview}");
    // backdrop around both
    let before = e.graph.notes.len();
    call(&mut e, "add_backdrop", json!({"ids": [g, b], "title": "Key"})).unwrap();
    let bd = &e.graph.notes[before];
    assert!(bd.backdrop && bd.text == "Key");
    for i in [g, b] {
        let p = e.graph.get(i).unwrap().pos;
        assert!(p[0] > bd.pos[0] && p[1] > bd.pos[1] && p[0] < bd.pos[0] + bd.size[0] && p[1] < bd.pos[1] + bd.size[1]);
    }
    for t in ["save_scene", "new_scene", "history", "render"] {
        assert!(call(&mut e, t, json!({"action": "status"})).unwrap_err().contains("window"), "{t}");
    }
}

/// create_node / insert_node refuse a node id given as text or as 1.0 in `inputs` and `only_into`,
/// and change nothing: taken for "no input" or "not given", the node was made unconnected, or put
/// before every node its `after` fed instead of the one asked, and the tool answered ok.
#[test]
fn node_ids_that_are_not_numbers_are_refused() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
    let id = |r: Value| r["id"].as_u64().unwrap() as usize;
    let c = id(call(&mut e, "create_node", json!({"type": "Constant"})).unwrap());
    let g1 = id(call(&mut e, "create_node", json!({"type": "Grade", "inputs": [c]})).unwrap());
    let g2 = id(call(&mut e, "create_node", json!({"type": "Grade", "inputs": [c]})).unwrap());
    let nodes = e.graph.ids().count();
    for inputs in [json!([c.to_string()]), json!([c as f64])] {
        let err = call(&mut e, "create_node", json!({"type": "Blur", "inputs": inputs})).unwrap_err();
        assert!(err.contains("not a node id"), "{inputs}: {err}");
    }
    for only in [json!(g2.to_string()), json!(g2 as f64)] {
        let err = call(&mut e, "insert_node", json!({"type": "Blur", "after": c, "only_into": only})).unwrap_err();
        assert!(err.contains("only_into"), "{only}: {err}");
    }
    assert_eq!(e.graph.ids().count(), nodes);
    assert_eq!((e.graph.get(g1).unwrap().inputs[0], e.graph.get(g2).unwrap().inputs[0]), (Some(c), Some(c)));
    // as integers: wired as asked
    let b = id(call(&mut e, "create_node", json!({"type": "Blur", "inputs": [c]})).unwrap());
    assert_eq!(e.graph.get(b).unwrap().inputs[0], Some(c));
    let n = id(call(&mut e, "insert_node", json!({"type": "Blur", "after": c, "only_into": g2})).unwrap());
    assert_eq!((e.graph.get(g1).unwrap().inputs[0], e.graph.get(g2).unwrap().inputs[0]), (Some(c), Some(n)));
}
