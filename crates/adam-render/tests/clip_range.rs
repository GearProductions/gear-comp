//! Clip Reads whose frame range is set past the clip's own frames (engine with a graphics card;
//! skipped without one): those frames are missing, with the Read's rule, as a sequence's are.

use adam_engine::{Engine, MissingFrame, NodeKind};
use adam_video::{preset, VideoWriter, WriterSettings};

/// A 4-frame 64 x 36 ProRes clip.
fn clip(tag: &str) -> String {
    let dir = std::env::temp_dir().join(format!("adam_clip_range_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("clip.mov");
    let s = WriterSettings { width: 64, height: 36, fps: (24, 1), ..Default::default() };
    let mut w = VideoWriter::open(&path, preset("mov_prores_lt").unwrap(), &s).unwrap();
    for _ in 0..4 {
        w.push_frame(&vec![0.5f32; 64 * 36 * 4]).unwrap();
    }
    w.finish().unwrap();
    path.to_string_lossy().replace('\\', "/")
}

/// At frame `f`: the clip frame Read `id` shows ("black" for a stand-in), and whether the frame
/// is missing / an error.
fn at(e: &mut Engine, id: usize, f: i32) -> (String, bool, bool) {
    e.set_frame(f);
    let Some(NodeKind::Read { source, .. }) = e.graph.get(id).map(|n| n.kind.clone()) else { panic!("not a Read") };
    let s = &e.sources[source];
    let shown = if s.is_missing() { "black".to_string() } else { s.name.rsplit("?frame=").next().unwrap_or("").to_string() };
    (shown, e.missing_reads.contains_key(&id), e.frame_errors.iter().any(|(r, _)| *r == id))
}

fn set_range(e: &mut Engine, id: usize, a: Option<i32>, b: Option<i32>, rule: MissingFrame) {
    if let Some(NodeKind::Read { first, last, on_missing, .. }) = e.graph.get_mut(id).map(|n| &mut n.kind) {
        (*first, *last, *on_missing) = (a, b, rule);
    }
}

/// A clip of 4 frames given the range 0..6: frames 0, 5 and 6 are not in the clip. They showed the
/// clip's first or last frame whatever the missing-frame rule (black and error included) and
/// were never counted missing (a farm render went on without a word).
#[test]
fn clip_frames_past_its_own_are_missing() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else {
        eprintln!("no graphics card: test skipped");
        return;
    };
    let path = clip("past");
    let id = e.graph.add("Read1", NodeKind::read(0, path), vec![], [0.0, 0.0]);
    e.resolve_reads();
    // the clip's own range: every frame there, none missing
    for f in 1..=4 {
        assert_eq!(at(&mut e, id, f), (f.to_string(), false, false), "frame {f}");
    }
    set_range(&mut e, id, Some(0), Some(6), MissingFrame::Black);
    assert_eq!(e.frame_range(), Some((0, 6)));
    assert_eq!(at(&mut e, id, 2), ("2".into(), false, false));
    for f in [0, 5, 6] {
        assert_eq!(at(&mut e, id, f), ("black".into(), true, false), "black, frame {f}");
    }
    set_range(&mut e, id, Some(0), Some(6), MissingFrame::Error);
    assert_eq!(at(&mut e, id, 6), ("black".into(), true, true));
    assert_eq!(at(&mut e, id, 3), ("3".into(), false, false));
    // hold and nearest: the clip's first or last frame, counted missing
    for rule in [MissingFrame::Hold, MissingFrame::Nearest] {
        set_range(&mut e, id, Some(0), Some(6), rule);
        assert_eq!(at(&mut e, id, 0), ("1".into(), true, false), "{rule:?}");
        assert_eq!(at(&mut e, id, 6), ("4".into(), true, false), "{rule:?}");
        assert_eq!(at(&mut e, id, 4), ("4".into(), false, false), "{rule:?}");
    }
    // a range inside the clip's: nothing missing
    set_range(&mut e, id, Some(2), Some(3), MissingFrame::Error);
    assert_eq!(at(&mut e, id, 1), ("2".into(), false, false));
    assert_eq!(at(&mut e, id, 5), ("3".into(), false, false));
}
