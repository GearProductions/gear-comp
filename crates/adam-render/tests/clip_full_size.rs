//! A movie's frame at full size, asked in the background: the read-ahead only prepared half-size
//! frames, so a paused movie looked at up close stayed at half resolution and `--capture` waited for
//! its full-size frame for ever. Engine with a graphics card, FFmpeg; skipped without either.

use adam_engine::{ConstantParams, Graph, NodeKind};
use std::time::{Duration, Instant};

#[test]
fn a_movie_frame_comes_at_full_size() {
    if !adam_video::available() {
        return;
    }
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_clip_full_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let d = dir.to_string_lossy().replace('\\', "/");
    let mut g = Graph::default();
    let c = g.add("Plate", NodeKind::Constant(Box::new(ConstantParams { width: 320, height: 180, color: [0.2, 0.4, 0.6, 1.0] })), vec![], [0.0, 0.0]);
    let out = NodeKind::Write {
        path: format!("{d}/clip.mov"),
        format: "mov_prores422".into(),
        display: String::new(),
        view: String::new(),
        extra: String::new(),
        proj_id: 0,
        cam_id: 2,
        follow_viewer: false,
        range: 1,
        exr_compression: String::new(),
        out_space: String::new(),
        custom_first: 1,
        custom_last: 1,
        skip_existing: false,
        keep_source: false,
    };
    g.add("Out", out, vec![Some(c)], [0.0, 100.0]);
    g.in_out = Some((1, 12));
    let scene = dir.join("make.gcomp");
    g.save(&scene).unwrap();
    let args = ["--scene", &scene.to_string_lossy(), "--pool", "64"].map(String::from);
    assert_eq!(adam_render::farm::run(&args), adam_render::farm::EXIT_OK);

    e.graph.add("Movie", NodeKind::read(0, format!("{d}/clip.mov")), vec![], [0.0, 0.0]);
    e.resolve_reads();
    let (first, last) = e.frame_range().unwrap();
    assert_eq!(last - first, 11);
    // as the window does at each pass: the frame set (which orders the read-ahead), then its full size
    let wait = |e: &mut adam_engine::Engine, f: i32, full: bool| {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(20) {
            e.set_frame(f);
            if e.frame_is_ready_at(f, if full { 0 } else { 1 }) {
                return true;
            }
            if full {
                e.prefetch_full_videos(f);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        false
    };
    // any frame, back and forth
    for f in [first, first + 1, last, first + 5] {
        assert!(wait(&mut e, f, true), "frame {f} never came at full size");
    }
    // and the frames that follow are still prepared for playback
    for f in first..=last {
        assert!(wait(&mut e, f, false), "frame {f} never came at half size");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
