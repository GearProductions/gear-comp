//! A Write whose path names no file (empty, a folder, a tag that came out empty) writes
//! nothing: it wrote a file named only by its extension (".exr", ".0001.exr").
use adam_engine::{ConstantParams, NodeKind};

fn write(path: String, range: u8) -> NodeKind {
    NodeKind::Write {
        path,
        format: "exr16".into(),
        display: String::new(),
        view: String::new(),
        extra: String::new(),
        proj_id: 0,
        cam_id: 2,
        follow_viewer: false,
        range,
        exr_compression: String::new(),
        out_space: String::new(),
        custom_first: 1,
        custom_last: 1,
        skip_existing: false,
        keep_source: false,
    }
}

#[test]
fn a_write_naming_no_file_writes_nothing() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_write_no_file_name_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let d = dir.to_string_lossy().replace('\\', "/");
    // the scene lives in that folder: a relative path is written there
    e.scene_name = format!("{d}/shot.adam");
    let c = e.graph.add("Constant", NodeKind::Constant(Box::new(ConstantParams { width: 32, height: 16, ..Default::default() })), vec![], [0.0, 0.0]);
    // empty, a folder, a folder with a sequence, the {cam} tag of a plate outside the studio tree
    for (k, (path, range)) in [(String::new(), 2), (format!("{d}/out/"), 2), (format!("{d}/out/"), 3), (format!("{d}/out/{{cam}}"), 2)].into_iter().enumerate() {
        let w = e.graph.add(&format!("Write{k}"), write(path.clone(), range), vec![Some(c)], [0.0, 100.0]);
        let err = adam_render::render_write(&mut e, w, None, 1).expect_err(&path).to_string();
        assert!(err.contains("names no file"), "{path}: {err}");
    }
    let left: Vec<_> = walk(&dir).into_iter().filter(|p| p.extension().is_some_and(|x| x == "exr")).collect();
    assert!(left.is_empty(), "nothing written: {left:?}");
    // a name, or a frame number alone, is still written
    for (k, (path, range, file)) in [(format!("{d}/out/plate"), 2, "out/plate.exr"), (format!("{d}/out/####"), 3, "out/0001.exr"), ("rel".to_string(), 2, "rel.exr")].into_iter().enumerate() {
        let w = e.graph.add(&format!("Named{k}"), write(path.clone(), range), vec![Some(c)], [0.0, 200.0]);
        adam_render::render_write(&mut e, w, None, 1).unwrap();
        assert!(dir.join(file).is_file(), "{path}: {file}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else {
            out.push(p);
        }
    }
    out
}
