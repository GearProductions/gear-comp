//! Frames before 0 of a sequence Write (handles before a shot that starts at 0, `--frames -2-1`)
//! are rendered, each to its own file (`out.-002.exr`): gear-comp refused them ("negative frame
//! numbers cannot be written in a file name"), a guard of the time they were all written as frame 0.
use adam_engine::{ConstantParams, NodeKind};

#[test]
fn frames_before_0_are_rendered_each_to_its_own_file() {
    let Ok((_e, _, _)) = adam_render::headless_engine(64) else { return };
    let dir = std::env::temp_dir().join(format!("adam_negative_frames_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let d = dir.to_string_lossy().replace('\\', "/");
    let mut g = adam_engine::Graph::default();
    let c = g.add("Constant", NodeKind::Constant(Box::new(ConstantParams { width: 32, height: 16, ..Default::default() })), vec![], [0.0, 0.0]);
    g.add(
        "Out",
        NodeKind::Write {
            path: format!("{d}/out.####"),
            format: "exr16".into(),
            display: String::new(),
            view: String::new(),
            extra: String::new(),
            proj_id: 0,
            cam_id: 2,
            follow_viewer: false,
            // its own range, across 0
            range: 3,
            exr_compression: String::new(),
            out_space: String::new(),
            custom_first: -2,
            custom_last: 1,
            skip_existing: false,
            keep_source: false,
        },
        vec![Some(c)],
        [0.0, 100.0],
    );
    let scene = dir.join("shot.adam");
    g.save(&scene).unwrap();
    let sc = scene.to_string_lossy().replace('\\', "/");
    let args = |extra: &[&str]| [&["--scene", sc.as_str(), "--pool", "64"][..], extra].concat().into_iter().map(String::from).collect::<Vec<_>>();
    assert_eq!(adam_render::farm::run(&args(&[])), adam_render::farm::EXIT_OK);
    for f in ["-002", "-001", "0000", "0001"] {
        assert!(dir.join(format!("out.{f}.exr")).is_file(), "frame {f}");
    }
    // a frame list below 0 too
    std::fs::remove_file(dir.join("out.-002.exr")).unwrap();
    assert_eq!(adam_render::farm::run(&args(&["--frames", "-2"])), adam_render::farm::EXIT_OK);
    assert!(dir.join("out.-002.exr").is_file());
    let info = adam_exr::info(&dir.join("out.-002.exr")).unwrap();
    let frame = info.parts[0].text_attributes.iter().find(|(k, _)| k == "gear-comp/frame").map(|(_, v)| v.clone());
    assert_eq!(frame.as_deref(), Some("-2"));
    std::fs::remove_dir_all(&dir).ok();
}
