//! Output naming on a machine without plates or a working graphics device.
use adam_engine::{Graph, NodeKind};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Folder(PathBuf);
impl Folder {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("adam_paths_{label}_{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn call(&self, g: &Graph, args: &[&str], expected: i32) -> Vec<Value> {
        let path = self.0.join("scene_v002.adam");
        fs::write(&path, g.to_ron_string()).unwrap();
        let before = fs::read(&path).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_gear-comp"))
            .current_dir(&self.0)
            .args(["--scene", "scene_v002.adam", "--json", "--paths-only"])
            .args(args)
            .output()
            .unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert_eq!(out.status.code(), Some(expected), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(before, fs::read(path).unwrap());
        let events: Vec<Value> = stdout.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        assert!(!events.iter().any(|e| e["message"].as_str().is_some_and(|m| m.contains("GPU ") || m.contains("Read not found"))));
        if expected == 0 {
            assert!(events.iter().any(|e| e["event"] == "info" && e["message"].as_str().is_some_and(|m| m.contains("Output paths only"))));
            assert!(events.iter().all(|e| matches!(e["event"].as_str(), Some("info" | "would_render" | "skipped"))));
        }
        let paths: Vec<_> = events.into_iter().filter(|e| e["event"] == "would_render" || e["event"] == "skipped").collect();
        if expected != 0 {
            assert!(paths.is_empty(), "no partial output on refusal");
        }
        paths
    }
}
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write(g: &mut Graph, name: &str, path: &str, format: &str, range: u8) -> usize {
    let kind = NodeKind::Write {
        path: path.into(),
        format: format.into(),
        display: String::new(),
        view: String::new(),
        extra: String::new(),
        proj_id: 0,
        cam_id: 2,
        follow_viewer: false,
        range,
        exr_compression: String::new(),
        out_space: String::new(),
        custom_first: 12,
        custom_last: 10,
        skip_existing: false,
        keep_source: false,
    };
    g.add(name, kind, vec![Some(0)], [0.0, 0.0])
}
fn graph() -> Graph {
    let mut g = Graph::default();
    g.add("Read", NodeKind::read(0, "missing/plate.####.exr"), vec![], [0.0, 0.0]);
    g
}
fn path(v: &Value) -> &Path {
    Path::new(v["path"].as_str().unwrap())
}

#[test]
fn own_range_overrides_in_out_and_stills_take_one_frame() {
    let t = Folder::new("range");
    let mut g = graph();
    g.in_out = Some((34, 37));
    write(&mut g, "Sequence", "prints/{vers}/take", "png16", 3);
    write(&mut g, "Cover", "cover", "exr16", 2);
    let muted = write(&mut g, "Muted", "muted", "png16", 1);
    g.get_mut(muted).unwrap().disabled = true;
    let out = t.call(&g, &["--dry-run", "--scene-name", "scene_v025.adam"], 0);
    assert_eq!(out.len(), 4);
    for (i, p) in out[..3].iter().enumerate() {
        assert_eq!(p["frame"], i + 10);
        assert_eq!(path(p), t.0.join(format!("prints/v025/take.{:04}.png", i + 10)));
    }
    assert_eq!(out[3]["frame"], 34);
    assert_eq!(path(&out[3]), t.0.join("cover.exr"));
    let out = t.call(&g, &["--dry-run", "--write", "Muted", "--frames", "3-9x2", "--chunk", "5-7"], 0);
    assert_eq!(out.len(), 2);
    assert_eq!(path(&out[0]), t.0.join("muted.0005.png"));
    assert_eq!(path(&out[1]), t.0.join("muted.0007.png"));
    assert_eq!(fs::read_dir(&t.0).unwrap().count(), 1);
}

#[test]
fn stereo_views_and_resume_need_all_files() {
    let t = Folder::new("views");
    let mut g = graph();
    g.views = vec!["left".into(), "right".into()];
    write(&mut g, "Eyes", "eye.####", "png16", 3);
    write(&mut g, "Stereo", "both.####", "exr16", 3);
    let opts = ["--dry-run", "--frames", "10", "--skip-existing"];
    let left = t.0.join("eye_left.0010.png");
    let right = t.0.join("eye_right.0010.png");
    fs::write(&left, b"done").unwrap();
    let a = t.call(&g, &opts, 0);
    assert_eq!(a.len(), 3);
    assert_eq!(path(&a[0]), left);
    assert_eq!(path(&a[1]), right);
    assert_eq!(path(&a[2]), t.0.join("both.0010.exr"));
    assert!(a.iter().all(|e| e["event"] == "would_render"));
    fs::write(&right, b"done").unwrap();
    let b = t.call(&g, &opts, 0);
    assert_eq!(b[0]["event"], "skipped");
    assert_eq!(b[1]["event"], "skipped");
    assert_eq!(b[2]["event"], "would_render");
    let out = t.call(&g, &["--dry-run", "--write", "Eyes", "--frames", "11", "--views", "RIGHT"], 0);
    assert_eq!(out.len(), 1);
    assert_eq!(path(&out[0]), t.0.join("eye.0011.png"));
    assert_eq!(fs::read(left).unwrap(), b"done");
}

#[test]
fn video_once_and_no_split_chunk() {
    let t = Folder::new("video");
    let mut g = graph();
    write(&mut g, "Film", "film.####", "mp4_h264", 3);
    let out = t.call(&g, &["--dry-run"], 0);
    assert_eq!(out.len(), 1);
    assert_eq!(path(&out[0]), t.0.join("film.mp4"));
    t.call(&g, &["--dry-run", "--chunk", "10-11"], 2);
    assert_eq!(t.call(&g, &["--dry-run", "--chunk", "10-12"], 0).len(), 1);
}

#[test]
fn fail_closed_when_media_or_another_action_would_be_required() {
    let t = Folder::new("refuse");
    let mut g = graph();
    write(&mut g, "Known", "out", "png16", 3);
    for opts in [
        &[][..],
        &["--dry-run", "--write", "Unknown"],
        &["--dry-run", "--views", "left"],
        &["--dry-run", "--set", "Known.range=1"],
        &["--dry-run", "--apply", "steps.json"],
        &["--dry-run", "--list-writes"],
        &["--dry-run", "--precache", "Cache"],
        &["--dry-run", "--save", "another.gcomp"],
        &["--dry-run", "--track-mattes"],
        &["--dry-run", "--script", "hook.py"],
        &["--dry-run", "--list-addons"],
        &["--dry-run", "--render"],
        &["--dry-run", "--frames", "15", "--chunk", "20-22"],
    ] {
        t.call(&g, opts, 2);
    }
    write(&mut g, "Sequence", "frames", "png16", 1);
    t.call(&g, &["--dry-run"], 2);
    assert_eq!(t.call(&g, &["--dry-run", "--write", "Sequence", "--frames", "17-19"], 0).len(), 3);
    write(&mut g, "Auto", "frames", "exr16", 0);
    write(&mut g, "Project", "{proj}/frames", "exr16", 3);
    write(&mut g, "Camera", "{cam}/frames", "exr16", 3);
    for name in ["Auto", "Project", "Camera"] {
        t.call(&g, &["--dry-run", "--write", "Known", "--write", name, "--frames", "12"], 2);
    }
    assert_eq!(fs::read_dir(&t.0).unwrap().count(), 1);
}

#[test]
fn written_list_and_skip_setting_require_a_nonempty_output() {
    let t = Folder::new("resume");
    let mut g = graph();
    let w = write(&mut g, "Print", "frame.####", "png16", 3);
    let known = t.0.join("frame.0010.png");
    let partial = t.0.join("frame.0011.png");
    let other = t.0.join("frame.0012.png");
    fs::write(&known, b"ok").unwrap();
    fs::write(&partial, b"").unwrap();
    fs::write(other, b"outside the list").unwrap();
    fs::write(t.0.join("done.txt"), format!("{}\n{}\n", known.display(), partial.display())).unwrap();
    let planned = t.call(&g, &["--dry-run", "--written-list", "done.txt"], 0);
    assert_eq!(planned.iter().map(|e| e["event"].as_str().unwrap()).collect::<Vec<_>>(), ["skipped", "would_render", "would_render"]);
    t.call(&g, &["--dry-run", "--written-list", "unknown.txt"], 2);
    let NodeKind::Write { skip_existing, .. } = &mut g.get_mut(w).unwrap().kind else { unreachable!() };
    *skip_existing = true;
    let out = t.call(&g, &["--dry-run"], 0);
    assert_eq!(out.iter().map(|e| e["event"].as_str().unwrap()).collect::<Vec<_>>(), ["skipped", "would_render", "skipped"]);
    assert_eq!(fs::read(known).unwrap(), b"ok");
    assert_eq!(fs::metadata(partial).unwrap().len(), 0);
}
