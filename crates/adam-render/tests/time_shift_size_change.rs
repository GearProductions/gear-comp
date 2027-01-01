//! A TimeOffset on a sequence whose frames differ in size (engine with a graphics card; skipped
//! without one): the frame keeps the size its input has at the frame rendered, and the engine
//! names the node whose other frame has another size (the farm render warns with it; the other
//! frame's picture was cut to the smaller size without a word).

use adam_engine::NodeKind;
use std::path::Path;

fn png(path: &Path, w: u32, h: u32, v: u8) {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut wr = enc.write_header().unwrap();
        wr.write_image_data(&vec![v; (w * h * 3) as usize]).unwrap();
    }
    std::fs::write(path, &buf).unwrap();
}

#[test]
fn time_shift_onto_another_size_is_named() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_time_shift_size_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // frames 1, 2: 4 x 2; frames 3, 4: 8 x 4
    for f in 1..=4 {
        let (w, h) = if f <= 2 { (4, 2) } else { (8, 4) };
        png(&dir.join(format!("mixed.{f:04}.png")), w, h, f as u8 * 50);
    }
    let d = dir.to_string_lossy().replace('\\', "/");
    let rd = e.graph.add("Read1", NodeKind::read(0, format!("{d}/mixed.####.png")), vec![], [0.0, 0.0]);
    let t = e.graph.add("TimeOffset1", NodeKind::TimeOffset { offset: -2 }, vec![Some(rd)], [0.0, 100.0]);
    let w = e.graph.add("Write1", NodeKind::Write { path: format!("{d}/out.####.png"), format: "png8".into(), display: String::new(), view: String::new(), extra: String::new(), proj_id: 0, cam_id: 2, follow_viewer: false, range: 0, exr_compression: String::new(), out_space: String::new(), custom_first: 0, custom_last: 0, skip_existing: false, keep_source: false }, vec![Some(t)], [0.0, 200.0]);
    e.resolve_reads();
    let render = |e: &mut adam_engine::Engine, f: i32| {
        e.forget_missing_frames();
        e.set_frame(f);
        e.graph.rehash(&e.sources);
        adam_render::render_write(e, w, None, f).unwrap();
        image::open(dir.join(format!("out.{f:04}.png"))).unwrap().to_rgba8().dimensions()
    };
    // frame 1 shows frame 3 (8 x 4) in frame 1's 4 x 2: written 4 x 2, as before, now named
    assert_eq!(render(&mut e, 1), (4, 2));
    let s = e.size_changes();
    assert_eq!(s.len(), 1, "{s:?}");
    assert!(s[0].starts_with("Read1 is 8 x 4 at frame 3 but 4 x 2 at frame 1: frame 1 shows frame 3 in 4 x 2"), "{s:?}");
    // frame 3 shows frame 5, past the files: the last held (8 x 4), the same size: nothing said
    assert_eq!(render(&mut e, 3), (8, 4));
    assert!(e.size_changes().is_empty(), "{:?}", e.size_changes());
    // frames of one size: nothing said
    if let Some(NodeKind::TimeOffset { offset }) = e.graph.get_mut(t).map(|n| &mut n.kind) {
        *offset = 1;
    }
    assert_eq!(render(&mut e, 4), (8, 4));
    assert!(e.size_changes().is_empty(), "{:?}", e.size_changes());
    let _ = std::fs::remove_dir_all(&dir);
}
