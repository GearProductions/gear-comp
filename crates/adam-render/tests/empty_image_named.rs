//! A Write whose image is empty (a Shuffle to a layer its input does not have, a node with
//! nothing connected): the render names why (it said there was not enough video memory).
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
fn an_empty_image_is_named() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_shuffle_missing_layer_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let base = format!("{}/plate", dir.to_string_lossy().replace('\\', "/"));
    // the plate: rgba only
    let c = e.graph.add("Constant", NodeKind::Constant(Box::new(ConstantParams { width: 32, height: 16, ..Default::default() })), vec![], [0.0, 0.0]);
    let w = e.graph.add("Write", write(base.clone()), vec![Some(c)], [0.0, 0.0]);
    adam_render::render_write(&mut e, w, None, 1).unwrap();
    let r = e.graph.add("Read", NodeKind::read(0, format!("{base}.exr")), vec![], [0.0, 100.0]);
    e.resolve_reads();
    // straight into the Write, and through a Dot
    let s = e.graph.add("ShuffleN", NodeKind::Shuffle { layer: "N".into() }, vec![Some(r)], [0.0, 200.0]);
    let out = e.graph.add("Write N", write(format!("{base}_n")), vec![Some(s)], [0.0, 300.0]);
    let err = adam_render::render_write(&mut e, out, None, 1).unwrap_err().to_string();
    assert!(err.contains("ShuffleN") && err.contains("no layer N") && !err.contains("video memory"), "{err}");
    let d = e.graph.add("Dot", NodeKind::Dot, vec![Some(s)], [0.0, 300.0]);
    let out = e.graph.add("Write N dot", write(format!("{base}_nd")), vec![Some(d)], [0.0, 400.0]);
    let err = adam_render::render_write(&mut e, out, None, 1).unwrap_err().to_string();
    assert!(err.contains("ShuffleN") && err.contains("no layer N") && !err.contains("video memory"), "{err}");
    // a Grade with nothing connected, through a Dot
    let g = e.graph.add("GradeAlone", NodeKind::Grade, vec![None, None], [400.0, 200.0]);
    let d = e.graph.add("Dot2", NodeKind::Dot, vec![Some(g)], [400.0, 300.0]);
    let out = e.graph.add("Write alone", write(format!("{base}_alone")), vec![Some(d)], [400.0, 400.0]);
    let err = adam_render::render_write(&mut e, out, None, 1).unwrap_err().to_string();
    assert!(err.contains("GradeAlone: input not connected") && !err.contains("video memory"), "{err}");
    assert!(!dir.join("plate_n.exr").exists() && !dir.join("plate_nd.exr").exists() && !dir.join("plate_alone.exr").exists());
    // a layer the input has is rendered as before
    let ok = e.graph.add("ShuffleRgba", NodeKind::Shuffle { layer: "rgba".into() }, vec![Some(r)], [200.0, 200.0]);
    let out = e.graph.add("Write rgba", write(format!("{base}_rgba")), vec![Some(ok)], [200.0, 300.0]);
    adam_render::render_write(&mut e, out, None, 1).unwrap();
    assert!(dir.join("plate_rgba.exr").exists());
    std::fs::remove_dir_all(&dir).ok();
}
