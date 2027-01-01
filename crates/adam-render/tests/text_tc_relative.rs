//! Text's {tc} on a clip a Read names relative to the scene's folder (engine with a graphics
//! card; skipped without one): the clip's start timecode is read from the file the Read opens
//! (it was looked for under the path as written, not found, and {tc} counted from 00:00:00:00).

use adam_engine::{NodeKind, TextParams};
use adam_video::{preset, VideoWriter, WriterSettings};

#[test]
fn clip_timecode_of_a_relative_path() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else {
        eprintln!("no graphics card: test skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("adam_text_tc_relative_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let s = WriterSettings { width: 64, height: 36, fps: (25, 1), timecode: Some("01:00:00:00".into()), ..Default::default() };
    let mut w = VideoWriter::open(&dir.join("clip.mov"), preset("mov_prores_lt").unwrap(), &s).unwrap();
    for _ in 0..4 {
        w.push_frame(&vec![0.5f32; 64 * 36 * 4]).unwrap();
    }
    w.finish().unwrap();
    // a scene in that folder, its Read naming the clip by its name alone
    e.scene_name = dir.join("shot.adam").to_string_lossy().replace('\\', "/");
    let read = e.graph.add("Read1", NodeKind::read(0, "clip.mov"), vec![], [0.0, 0.0]);
    e.resolve_reads();
    let tp = TextParams { message: "{tc}".into(), ..Default::default() };
    let text = e.graph.add("Text1", NodeKind::Text(Box::new(tp)), vec![Some(read), None], [0.0, 0.0]);
    e.graph.fps = 25.0;
    let first = e.frame_range().map(|r| r.0);
    assert_eq!(first, Some(1), "the clip is found from the scene's folder");
    e.set_frame(1);
    assert_eq!(e.text_message(text).as_deref(), Some("01:00:00:00"));
    e.set_frame(3);
    assert_eq!(e.text_message(text).as_deref(), Some("01:00:00:02"));
    let _ = std::fs::remove_dir_all(&dir);
}
