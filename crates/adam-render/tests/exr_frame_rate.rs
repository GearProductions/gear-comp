//! The frame rate of what a Write renders: the one of the EXR its Read reads when the file has a
//! usable one, otherwise the scene's (engine with a graphics card; skipped without one).
use adam_engine::NodeKind;
use exr::prelude::*;
use std::path::Path;

fn exr_with_rate(path: &Path, fps: Option<(i32, u32)>) {
    let mut attrs = LayerAttributes::named("");
    attrs.frames_per_second = fps;
    let layer = Layer::new((4, 2), attrs, Encoding::FAST_LOSSLESS, SpecificChannels::rgba(|_: Vec2<usize>| (0.5f32, 0.5f32, 0.5f32, 1.0f32)));
    Image::from_layer(layer).write().to_file(path).unwrap();
}

fn write_node(path: String) -> NodeKind {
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

/// A rate of 0 frames, a negative one or one over 0 in the file gave
/// the render that rate as is: a clip at 24 fps instead of the scene's, the EXRs written with the
/// broken rate. The scene's rate is taken then; a usable rate of the file is kept.
#[test]
fn an_unusable_rate_in_the_file_gives_the_scenes() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_exr_frame_rate_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    e.graph.fps = 30.0;
    let cases = [
        (Some((0, 1)), Some((30, 1))),
        (Some((-24, 1)), Some((30, 1))),
        (Some((24, 0)), Some((30, 1))),
        (Some((0, 0)), Some((30, 1))),
        (None, Some((30, 1))),
        (Some((25, 1)), Some((25, 1))),
        (Some((24000, 1001)), Some((24000, 1001))),
        (Some((12500, 1000)), Some((12500, 1000))),
    ];
    for (k, (in_file, want)) in cases.into_iter().enumerate() {
        let src = dir.join(format!("plate_{k}.exr"));
        exr_with_rate(&src, in_file);
        let (source, keep) = e.read_file_as(&src, false).unwrap();
        let rd = e.graph.add("Read1", NodeKind::read(source, keep), vec![], [0.0, 0.0]);
        let out = format!("{}/out_{k}.exr", dir.to_string_lossy().replace('\\', "/"));
        let wr = e.graph.add("Write1", write_node(out), vec![Some(rd)], [0.0, 100.0]);
        assert_eq!(adam_render::output_meta(&e, wr).fps, want, "rate {in_file:?} in the file");
        e.graph.remove(wr);
        e.graph.remove(rd);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
