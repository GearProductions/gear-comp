//! Text's {tc} on a clip with a start timecode (engine with a graphics card; skipped without
//! one): the timecode is counted at the scene's frame rate of the moment, not the one of the
//! first look.

use adam_engine::{NodeKind, TextParams};
use adam_video::{preset, VideoWriter, WriterSettings};

/// A 4-frame 64 x 36 ProRes clip starting at 01:00:00:00.
fn clip(tag: &str) -> String {
    let dir = std::env::temp_dir().join(format!("adam_text_tc_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("clip.mov");
    let s = WriterSettings { width: 64, height: 36, fps: (25, 1), timecode: Some("01:00:00:00".into()), ..Default::default() };
    let mut w = VideoWriter::open(&path, preset("mov_prores_lt").unwrap(), &s).unwrap();
    for _ in 0..4 {
        w.push_frame(&vec![0.5f32; 64 * 36 * 4]).unwrap();
    }
    w.finish().unwrap();
    path.to_string_lossy().replace('\\', "/")
}

#[test]
fn clip_timecode_follows_the_scene_frame_rate() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else {
        eprintln!("no graphics card: test skipped");
        return;
    };
    let path = clip("rate");
    let read = e.graph.add("Read1", NodeKind::read(0, path), vec![], [0.0, 0.0]);
    e.resolve_reads();
    let tp = TextParams { message: "{tc}".into(), ..Default::default() };
    let text = e.graph.add("Text1", NodeKind::Text(Box::new(tp)), vec![Some(read), None], [0.0, 0.0]);
    let first = e.frame_range().map_or(1, |r| r.0);
    e.set_frame(first);
    e.graph.fps = 25.0;
    assert_eq!(e.text_message(text).as_deref(), Some("01:00:00:00"));
    // the scene's rate changed afterwards: the clip still starts at 01:00:00:00
    e.graph.fps = 24.0;
    assert_eq!(e.text_message(text).as_deref(), Some("01:00:00:00"));
    e.set_frame(first + 1);
    assert_eq!(e.text_message(text).as_deref(), Some("01:00:00:01"));
}
