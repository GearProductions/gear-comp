//! Render queue end to end on a real graphics card (skipped without one): a job submitted with
//! the farm_submit tool is taken by the worker's loop (`gear-comp --worker`), rendered by
//! gear-comp into its three files and moved to done/ with its status; farm_status follows it;
//! a `--stop-file` that exists stops gear-comp before its first frame.

use adam_engine::farm_queue as fq;
use adam_engine::{ConstantParams, NodeKind};
use adam_render::queue::{local_cards, ChildRender, Step, Worker};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU8;
use std::sync::Arc;

fn folder(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("adam_farm_queue_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn fwd(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// A Constant into a Write of EXR frames `dir/out.####.exr`, saved as `dir/shot.adam`.
fn scene(dir: &Path) -> PathBuf {
    scene_of(dir, [0.25, 0.5, 0.75, 1.0])
}

fn scene_of(dir: &Path, color: [f32; 4]) -> PathBuf {
    scene_with_glows(dir, color, &[])
}

fn scene_with_glows(dir: &Path, color: [f32; 4], sizes: &[f32]) -> PathBuf {
    let glow = |&size: &f32| NodeKind::Glow(Box::new(adam_engine::GlowParams { size, octaves: 5, ..Default::default() }));
    scene_with_chain(dir, color, sizes.iter().map(glow))
}

fn scene_with_chain(dir: &Path, color: [f32; 4], nodes: impl Iterator<Item = NodeKind>) -> PathBuf {
    let mut g = adam_engine::Graph::default();
    let mut c = g.add("C", NodeKind::Constant(Box::new(ConstantParams { width: 64, height: 48, color })), vec![], [0.0, 0.0]);
    for (i, kind) in nodes.enumerate() {
        let mut inputs = vec![None; kind.input_names().len()];
        inputs[0] = Some(c);
        c = g.add(&format!("N{i}"), kind, inputs, [0.0, 30.0 + 30.0 * i as f32]);
    }
    g.add(
        "Out",
        NodeKind::Write {
            path: format!("{}/out.####", fwd(dir)),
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
    let scene = dir.join("shot.adam");
    g.save(&scene).unwrap();
    scene
}

/// A full-frame Glow reduction happens before the first output band. Its time
/// belongs to the same frame and must not disappear from the JSON report.
#[test]
fn the_frame_reports_its_glow_preparation() {
    if adam_render::cpu_gpu().is_none() {
        eprintln!("no software adapter, skipping Glow timing check");
        return;
    }
    let dir = folder("prepare");
    let shot = scene_with_glows(&dir, [3.0, 1.5, 0.5, 1.0], &[15.8, 102.0]);
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_gear-comp"))
        .args(["--scene", &fwd(&shot), "--gpu", "cpu", "--pool", "128", "--frames", "1-2", "--json"])
        .output()
        .unwrap();
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success(), "{out}{}", String::from_utf8_lossy(&o.stderr));
    let mut frames = Vec::new();
    for line in out.lines() {
        let r: serde_json::Value = serde_json::from_str(line).unwrap();
        if r["event"] == "rendered" {
            let frame = r["frame"].as_i64().unwrap();
            frames.push(frame);
            let prepare = r["prepare_s"].as_f64().unwrap();
            let bands = r["gpu_s"].as_f64().unwrap();
            let total = r["seconds"].as_f64().unwrap();
            assert!(prepare > 0.0 && prepare + bands <= total, "{r}");
            assert!(dir.join(format!("out.{frame:04}.exr")).is_file());
        }
    }
    assert_eq!(frames, [1, 2]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The program's own stack holds a scene of hundreds of nodes in one chain (Windows ended it with
/// a stack overflow at 200 to 300).
#[test]
fn a_long_chain_of_nodes_renders() {
    if adam_render::cpu_gpu().is_none() {
        eprintln!("no software adapter, skipping the long chain");
        return;
    }
    let dir = folder("chain");
    // (an unoptimised build takes several times the stack for each node)
    let nodes = if cfg!(debug_assertions) { 40 } else { 600 };
    let shot = scene_with_chain(&dir, [0.25, 0.5, 0.75, 1.0], (0..nodes).map(|_| NodeKind::Dot));
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_gear-comp"))
        .args(["--scene", &fwd(&shot), "--gpu", "cpu", "--pool", "128", "--frames", "1"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert!(dir.join("out.0001.exr").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_queued_job_is_rendered_by_a_worker() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
    let dir = folder("e2e");
    let shot = scene(&dir);
    let queue = dir.join("queue");
    // submitted as an agent does, through the tools
    adam_render::load_scene(&mut e, &shot).unwrap();
    e.scene_name = shot.to_string_lossy().to_string();
    let call = |e: &mut adam_engine::Engine, tool: &str, a: serde_json::Value| adam_engine::agent::call(e, &Vec::new(), tool, &a);
    let refused = call(&mut e, "farm_submit", json!({"queue": fwd(&queue), "args": ["--script", "hook.py"]})).unwrap_err();
    assert!(refused.contains("--script"), "{refused}");
    let r = call(&mut e, "farm_submit", json!({"queue": fwd(&queue), "outputs": ["Out"], "frames": "1-3", "args": ["--pool", "64"]})).unwrap();
    let id = r["id"].as_str().unwrap().to_string();
    let s = call(&mut e, "farm_status", json!({"queue": fwd(&queue)})).unwrap();
    assert_eq!(s["jobs"].as_array().unwrap().len(), 1);
    assert_eq!(s["jobs"][0]["state"], "queued");
    drop(e);

    let cards = local_cards(None);
    if cards().is_empty() {
        return;
    }
    let exe = PathBuf::from(env!("CARGO_BIN_EXE_gear-comp"));
    let mut w = Worker::new(queue.clone(), "render-test".into(), Arc::new(cards), Box::new(ChildRender { exe }), Box::leak(Box::new(AtomicU8::new(0))));
    assert_eq!(w.step(), Step::Processed { id: id.clone(), state: "done".into() });
    assert!(queue.join(fq::DONE).join(format!("{id}.json")).is_file());
    let st = fq::status(&queue, &id).unwrap();
    assert_eq!((st.state.as_str(), st.frames_done, st.frames_total, st.machine.as_str(), st.error.as_deref()), ("done", 3, 3, "render-test", None));
    assert_eq!(st.outputs.len(), 3, "{:?}", st.outputs);
    for f in 1..=3 {
        assert!(dir.join(format!("out.{f:04}.exr")).is_file(), "frame {f}");
    }
    let worker: fq::WorkerFile = fq::read_json(&queue.join(fq::WORKERS).join("render-test.json")).unwrap();
    assert!(!worker.devices.is_empty() && worker.job.is_none());
    // farm_status without a scene open: the job done, the worker listed
    let (mut e, _, _) = adam_render::headless_engine(64).unwrap();
    let s = call(&mut e, "farm_status", json!({"queue": fwd(&queue), "id": id})).unwrap();
    assert_eq!((s["job"]["folder"].as_str(), s["job"]["state"].as_str()), (Some("done"), Some("done")));
    assert_eq!(s["workers"][0]["machine"], "render-test");
    assert_eq!(w.step(), Step::Idle);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A shot corrected and sent again to the same folder: its frames are rendered again. A job
/// resumed (`--written-list`) leaves the frames it wrote and renders the others, even where an
/// older render left a file.
#[test]
fn a_shot_sent_again_is_rendered_again() {
    if adam_render::headless_engine(64).is_err() {
        return;
    }
    let dir = folder("again");
    let queue = dir.join("queue");
    let cards = Arc::new(local_cards(None));
    if cards().is_empty() {
        return;
    }
    let exe = PathBuf::from(env!("CARGO_BIN_EXE_gear-comp"));
    let mut w = Worker::new(queue.clone(), "render-test".into(), cards, Box::new(ChildRender { exe }), Box::leak(Box::new(AtomicU8::new(0))));
    let frame = |f: i32| std::fs::read(dir.join(format!("out.{f:04}.exr"))).unwrap();
    let job = |shot: &Path| fq::Job {
        version: 1,
        app: fq::APP.into(),
        scene: fwd(shot),
        frames: "1-2".into(),
        args: vec!["--pool".into(), "64".into()],
        ..Default::default()
    };
    let shot = scene(&dir);
    let id = fq::submit(&queue, job(&shot)).unwrap();
    assert_eq!(w.step(), Step::Processed { id, state: "done".into() });
    let old = [frame(1), frame(2)];
    // corrected, sent again: new pixels
    let shot = scene_of(&dir, [0.75, 0.5, 0.25, 1.0]);
    let id = fq::submit(&queue, job(&shot)).unwrap();
    assert_eq!(w.step(), Step::Processed { id, state: "done".into() });
    assert!(frame(1) != old[0] && frame(2) != old[1], "the old frames were kept");
    // interrupted after frame 1: that one stays, frame 2 is rendered over the old file
    std::fs::write(dir.join("out.0001.exr"), b"written by this job").unwrap();
    std::fs::write(dir.join("out.0002.exr"), &old[1]).unwrap();
    let id = fq::submit(&queue, job(&shot)).unwrap();
    let mut st = fq::status(&queue, &id).unwrap();
    st.outputs = vec![fwd(&dir.join("out.0001.exr"))];
    fq::write_json(&fq::status_path(&queue, &id), &st).unwrap();
    assert_eq!(w.step(), Step::Processed { id, state: "done".into() });
    assert_eq!(frame(1), b"written by this job");
    assert!(frame(2) != old[1], "an older render's frame was kept");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A stop file that exists: gear-comp stops before its first frame, exit code 4, no file.
#[test]
fn a_stop_file_stops_before_the_next_frame() {
    if adam_render::headless_engine(64).is_err() {
        return;
    }
    let dir = folder("stop");
    let shot = scene(&dir);
    let stop = dir.join("cancel");
    std::fs::write(&stop, "").unwrap();
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_gear-comp"))
        .args(["--scene", &fwd(&shot), "--pool", "64", "--frames", "1-3", "--json", "--stop-file", &fwd(&stop)])
        .output()
        .unwrap();
    let out = String::from_utf8_lossy(&o.stdout);
    assert_eq!(o.status.code(), Some(adam_render::farm::EXIT_STOPPED), "{out}{}", String::from_utf8_lossy(&o.stderr));
    assert!(out.contains("\"event\":\"stopped\""), "{out}");
    assert!(!dir.join("out.0001.exr").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// With one extra image in flight, completions still form an ordered prefix of the job.
/// Refusing to publish an earlier file must also discard the later frame in memory.
#[test]
fn overlapping_image_output_preserves_bytes_and_drains_in_order() {
    if adam_render::headless_engine(64).is_err() {
        eprintln!("no adapter, skipping sequence check");
        return;
    }
    let dir = folder("overlap");
    let shot = dir.join("shot.adam");
    let d = fwd(&dir);
    let params = "(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)";
    let doc = format!(
        r#"(format_version: 1, nodes: [
            Some((name: "Plate", kind: Read(source: 0, path: "{d}/plate.####.png", first: Some(1), last: Some(3), on_missing: error),
                inputs: [], params: {params}, disabled: false, pos: (0.0,0.0), thumb: false, hide_input: false, uid: 1)),
            Some((name: "Out", kind: Write(path: "{d}/out.####.png", format: "png16", display: "", view: ""),
                inputs: [Some(0)], params: {params}, disabled: false, pos: (0.0,100.0), thumb: false, hide_input: false, uid: 2)),
        ], viewer: (Some(0), None, None, None), viewer_active: 0, viewer_locked: (false, false, false, false),
        fps: 24.0, in_out: None, anim_range: None, notes: [], annotations: [])"#
    );
    std::fs::write(&shot, doc).unwrap();
    let plate = |i| dir.join(format!("plate.{i:04}.png"));
    let make_plate = |i: u8| {
        let mut enc = png::Encoder::new(std::fs::File::create(plate(i)).unwrap(), 64, 48);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(&[i * 60; 64 * 48 * 3]).unwrap();
    };
    (1..=3).for_each(make_plate);
    let run = |args: &[&str], code| {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_gear-comp"))
            .args(["--scene", &fwd(&shot), "--pool", "128", "--frames", "1-3", "--json"])
            .args(args)
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&o.stdout);
        assert_eq!(o.status.code(), Some(code), "{out}{}", String::from_utf8_lossy(&o.stderr));
        let rows: Vec<serde_json::Value> = out.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        let progress: Vec<_> = rows.iter().filter_map(|r| r["percent"].as_u64()).collect();
        assert!(progress.windows(2).all(|p| p[0] <= p[1]), "{out}");
        let frames = |event: &str| rows.iter().filter(|r| r["event"] == event).map(|r| r["frame"].as_i64().unwrap()).collect::<Vec<_>>();
        let published: Vec<_> = rows
            .iter()
            .filter(|r| r["event"] == "rendered" || r["event"] == "skipped")
            .map(|r| r["frame"].as_i64().unwrap())
            .collect();
        assert_eq!(published, frames("frame_done"), "{out}");
        if code != 0 {
            assert_eq!(rows.last().unwrap()["event"], "error", "{out}");
        }
        (frames("rendered"), frames("skipped"), frames("frame_done"))
    };
    let files = [1, 2, 3].map(|i| dir.join(format!("out.{i:04}.png")));
    let bytes = || files.each_ref().map(|p| std::fs::read(p).unwrap());
    assert_eq!(run(&[], 0).2, [1, 2, 3]);
    let serial = bytes();
    assert!(serial.windows(2).all(|p| p[0] != p[1]));
    for file in &files {
        std::fs::remove_file(file).unwrap();
    }
    assert_eq!(run(&["--overlap-output"], 0), (vec![1, 2, 3], vec![], vec![1, 2, 3]));
    assert_eq!(bytes(), serial);
    std::fs::remove_file(&files[0]).unwrap();
    std::fs::remove_file(&files[2]).unwrap();
    assert_eq!(run(&["--overlap-output", "--skip-existing"], 0), (vec![1, 3], vec![2], vec![1, 2, 3]));
    assert_eq!(bytes(), serial);
    for file in &files {
        std::fs::remove_file(file).unwrap();
    }
    std::fs::remove_file(plate(2)).unwrap();
    assert_eq!(run(&["--overlap-output", "--strict"], 3), (vec![1], vec![], vec![1]));
    assert_eq!(std::fs::read(&files[0]).unwrap(), serial[0]);
    assert!(!files[1].exists() && !files[2].exists());
    make_plate(2);
    std::fs::remove_file(&files[0]).unwrap();
    std::fs::create_dir(&files[0]).unwrap();
    std::fs::write(files[0].join("keep"), b"keep").unwrap();
    assert_eq!(run(&["--overlap-output"], 1), (vec![], vec![], vec![]));
    assert!(!files[1].exists() && !files[2].exists());
    assert_eq!(std::fs::read(files[0].join("keep")).unwrap(), b"keep");
    // A resumed second frame must not report a skip ahead of the first frame's failed writer.
    let written = dir.join("written.txt");
    std::fs::write(&files[1], &serial[1]).unwrap();
    std::fs::write(&written, fwd(&files[1])).unwrap();
    assert_eq!(run(&["--overlap-output", "--written-list", &fwd(&written)], 1), (vec![], vec![], vec![]));
    assert_eq!(std::fs::read(&files[1]).unwrap(), serial[1]);
    assert!(!files[2].exists());
    let _ = std::fs::remove_dir_all(dir);
}
