//! A Write is not rendered over the file its Read reads.
use adam_engine::{ConstantParams, NodeKind};

fn write(path: String) -> NodeKind {
    NodeKind::Write {
        path,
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
    }
}

#[test]
fn a_write_over_its_own_plate_is_refused() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_write_over_input_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let base = format!("{}/plate", dir.to_string_lossy().replace('\\', "/"));
    // the plate
    let c = e.graph.add("Constant", NodeKind::Constant(Box::new(ConstantParams { width: 32, height: 16, ..Default::default() })), vec![], [0.0, 0.0]);
    let w = e.graph.add("Write", write(base.clone()), vec![Some(c)], [0.0, 0.0]);
    adam_render::render_write(&mut e, w, None, 1).unwrap();
    let plate = dir.join("plate.exr");
    let before = std::fs::read(&plate).unwrap();
    // read, then written to the same path
    let r = e.graph.add("Read", NodeKind::read(0, format!("{base}.exr")), vec![], [0.0, 100.0]);
    e.resolve_reads();
    let over = e.graph.add("Write over", write(base.clone()), vec![Some(r)], [0.0, 200.0]);
    let err = adam_render::render_write(&mut e, over, None, 1).unwrap_err();
    assert!(err.to_string().contains("is a file it reads"), "{err}");
    assert_eq!(std::fs::read(&plate).unwrap(), before, "the plate is untouched");
    // the plate reached through another input than the main one (a Merge's A over a constant)
    let m = e.graph.add("Merge", NodeKind::Merge, vec![Some(r), Some(c), None], [200.0, 200.0]);
    let over_a = e.graph.add("Write over A", write(base.clone()), vec![Some(m)], [200.0, 300.0]);
    let err = adam_render::render_write(&mut e, over_a, None, 1).unwrap_err();
    assert!(err.to_string().contains("is a file it reads"), "{err}");
    assert_eq!(std::fs::read(&plate).unwrap(), before, "the plate is untouched");
    // another path is written
    let elsewhere = e.graph.add("Write elsewhere", write(format!("{base}_comp")), vec![Some(r)], [0.0, 300.0]);
    adam_render::render_write(&mut e, elsewhere, None, 1).unwrap();
    assert!(dir.join("plate_comp.exr").exists());
    std::fs::remove_dir_all(&dir).ok();
}
