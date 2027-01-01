//! Clip Reads whose file is missing or cannot be opened, with a first and last frame typed in
//! (engine with a graphics card; skipped without one): each frame is ready at once, shown with the
//! Read's missing-frame rule and counted missing, as a sequence with no file is.

use adam_engine::{Engine, MissingFrame, NodeKind};

fn dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("adam_clip_missing_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Is frame `f` ready within two seconds, and is it then missing / an error?
fn at(e: &mut Engine, id: usize, f: i32) -> (bool, bool, bool) {
    e.set_frame(f);
    let t0 = std::time::Instant::now();
    let mut ready = e.frame_is_ready(f);
    while !ready && t0.elapsed().as_secs_f64() < 2.0 {
        std::thread::sleep(std::time::Duration::from_millis(20));
        ready = e.frame_is_ready(f);
    }
    (ready, e.missing_reads.contains_key(&id), e.frame_errors.iter().any(|(r, _)| *r == id))
}

/// A clip moved away, an empty .mov and a text file named .mp4, each given frames 1..3, and a
/// sequence with no file for comparison: playback waited for ever on the clips (never ready, with
/// nothing said), the sequence's frames were ready at once.
#[test]
fn missing_clip_frames_are_ready_and_missing() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else {
        eprintln!("no graphics card: test skipped");
        return;
    };
    let d = dir("cases");
    std::fs::write(d.join("empty.mov"), b"").unwrap();
    std::fs::write(d.join("text.mp4"), b"not a movie at all\n").unwrap();
    let p = |n: &str| d.join(n).to_string_lossy().replace('\\', "/");
    let mut wrong = Vec::new();
    for path in [p("gone.mov"), p("empty.mov"), p("text.mp4"), p("gone.####.png")] {
        for rule in [MissingFrame::Black, MissingFrame::Error, MissingFrame::Hold, MissingFrame::Nearest] {
            let id = e.graph.add("Read1", NodeKind::read(0, path.clone()), vec![], [0.0, 0.0]);
            if let Some(NodeKind::Read { first, last, on_missing, .. }) = e.graph.get_mut(id).map(|n| &mut n.kind) {
                (*first, *last, *on_missing) = (Some(1), Some(3), rule);
            }
            e.resolve_reads();
            assert_eq!(e.frame_range(), Some((1, 3)), "{path} {rule:?}");
            for f in 1..=3 {
                let (ready, missing, error) = at(&mut e, id, f);
                eprintln!("{path} {rule:?} frame {f}: ready {ready}, missing {missing}, error {error}");
                if !ready || !missing || error != (rule == MissingFrame::Error) {
                    wrong.push(format!("{path} {rule:?} frame {f}: ready {ready}, missing {missing}, error {error}"));
                }
            }
            e.graph.remove(id);
        }
    }
    let _ = std::fs::remove_dir_all(&d);
    assert!(wrong.is_empty(), "{wrong:#?}");
}
