//! A TimeOffset or a Read's frame offset typed near the 32-bit limits, on a real graphics card
//! (skipped without one): the frame a TimeOffset asks for and the range the timeline shows are
//! held at the limits instead of coming back from the other end.

use adam_engine::agent::{self, Catalog};
use adam_engine::{Engine, FrameRangeParams, NodeKind, OutOfRange};
use serde_json::json;
use std::path::{Path, PathBuf};

fn png(path: &Path, v: u8) {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, 4, 2);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[v; 4 * 2 * 3]).unwrap();
    }
    std::fs::write(path, &buf).unwrap();
}

/// Folder with `short.####.png` frames 1..3, each a different grey.
fn folder(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("adam_time_shift_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in 1..=3 {
        png(&dir.join(format!("short.{f:04}.png")), f as u8 * 60);
    }
    dir
}

/// Red of node `id`'s pixel (1, 1) at frame `f`.
fn red(e: &mut Engine, id: usize, f: i32) -> f64 {
    e.set_frame(f);
    let cat: Catalog = Vec::new();
    let v = agent::call(e, &cat, "pick_pixel", &json!({"id": id, "x": 1, "y": 1})).unwrap();
    v["value"][0].as_f64().unwrap()
}

#[test]
fn time_shifts_near_the_limits_are_held() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("limits");
    let d = dir.to_string_lossy().replace('\\', "/");
    let rd = e.graph.add("Read1", NodeKind::read(0, format!("{d}/short.####.png")), vec![], [0.0, 0.0]);
    e.resolve_reads();
    // black before the files' range, the last file held after it
    if let Some(NodeKind::Read { before, after, .. }) = e.graph.get_mut(rd).map(|n| &mut n.kind) {
        (*before, *after) = (OutOfRange::Black, OutOfRange::Hold);
    }
    let (one, three) = (red(&mut e, rd, 1), red(&mut e, rd, 3));
    assert!(one > 0.0 && three > one);
    let t = e.graph.add("TimeOffset1", NodeKind::TimeOffset { offset: 2 }, vec![Some(rd)], [0.0, 100.0]);
    e.graph.rehash(&e.sources);
    // ordinary offsets as before: frame 3 shows file 1, the range is 3..5
    assert_eq!(red(&mut e, t, 3), one);
    assert_eq!(e.frame_range_of(t), Some((3, 5)));
    // frame -2^31 + 1 less 2 is before the files: black (it came back as a frame far after them:
    // the last file, held)
    assert_eq!(red(&mut e, t, i32::MIN + 1), 0.0);
    // the other way: 2^31 - 2 plus 2 is after the files: the last file held (it came back as a
    // frame far before them: black)
    set_offset(&mut e, t, -2);
    assert_eq!(red(&mut e, t, i32::MAX - 1), three);
    // the range seen through a TimeOffset stops at the last frame there is (it came back from
    // the other end, first after last)
    set_offset(&mut e, t, i32::MAX - 1);
    assert_eq!(e.frame_range_of(t), Some((i32::MAX, i32::MAX)));
    assert_eq!(e.frame_range(), Some((i32::MAX, i32::MAX)));
    // a Read's own offset added to a TimeOffset's: held the same way
    if let Some(NodeKind::Read { frame_offset, .. }) = e.graph.get_mut(rd).map(|n| &mut n.kind) {
        *frame_offset = i32::MAX;
    }
    set_offset(&mut e, t, 5);
    assert_eq!(e.frame_range_of(t), Some((i32::MAX, i32::MAX)));
    // a FrameRange's range shifted below the first frame there is: held at the first one
    let fp = FrameRangeParams { first: -10, last: -1, black_outside: false };
    let fr = e.graph.add("FrameRange1", NodeKind::FrameRange(Box::new(fp)), vec![Some(rd)], [0.0, 200.0]);
    let t2 = e.graph.add("TimeOffset2", NodeKind::TimeOffset { offset: i32::MIN }, vec![Some(fr)], [0.0, 300.0]);
    e.graph.rehash(&e.sources);
    assert_eq!(e.frame_range_of(t2), Some((i32::MIN, i32::MIN)));
    let _ = std::fs::remove_dir_all(&dir);
}

fn set_offset(e: &mut Engine, id: usize, o: i32) {
    if let Some(NodeKind::TimeOffset { offset }) = e.graph.get_mut(id).map(|n| &mut n.kind) {
        *offset = o;
    }
    e.graph.rehash(&e.sources);
}
