//! A sequence frame that is missing counts once among a render's missing inputs, whatever the
//! Read's rule for it (engine with a graphics card; skipped without one).

use adam_engine::{MissingFrame, NodeKind};

fn png(path: &std::path::Path) {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, 4, 2);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[90; 4 * 2 * 3]).unwrap();
    }
    std::fs::write(path, &buf).unwrap();
}

/// Frames 1 2 4 of `t.####.png` (3 missing): at frame 3 the black and error rules showed a
/// stand-in, listed both under the sequence's name and under the frame's file ("2 missing
/// input(s)", where the hold rule said 1).
#[test]
fn a_missing_sequence_frame_is_one_missing_input() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_missing_frame_once_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in [1, 2, 4] {
        png(&dir.join(format!("t.{f:04}.png")));
    }
    let d = dir.to_string_lossy().replace('\\', "/");
    let id = e.graph.add("Read1", NodeKind::read(0, format!("{d}/t.####.png")), vec![], [0.0, 0.0]);
    let grade = e.graph.add("Grade1", NodeKind::Grade, vec![Some(id), None], [0.0, 0.0]);
    e.resolve_reads();
    for rule in [MissingFrame::Hold, MissingFrame::Nearest, MissingFrame::Black, MissingFrame::Error] {
        if let Some(NodeKind::Read { on_missing, .. }) = e.graph.get_mut(id).map(|n| &mut n.kind) {
            *on_missing = rule;
        }
        e.forget_missing_frames();
        e.set_frame(3);
        assert_eq!(e.missing_inputs(grade), vec![format!("{d}/t.0003.png")], "{rule:?}");
        // a frame that is there: nothing new
        e.set_frame(4);
        assert_eq!(e.missing_inputs(grade), vec![format!("{d}/t.0003.png")], "{rule:?}");
    }
    // A render still in flight. File discovery sees only 1..4 and a hold
    // beyond either end is intentional, including in strict farm renders.
    for f in [0, 5] {
        e.forget_missing_frames();
        e.set_frame(f);
        assert!(e.missing_inputs(grade).is_empty());
    }
    // Declaring the expected range makes both missing ends detectable.
    let NodeKind::Read { first, last, .. } = &mut e.graph.get_mut(id).unwrap().kind else { unreachable!() };
    (*first, *last) = (Some(0), Some(5));
    for f in [0, 5] {
        e.forget_missing_frames();
        e.set_frame(f);
        assert_eq!(e.missing_inputs(grade), vec![format!("{d}/t.{f:04}.png")]);
    }
    // a sequence without a single file is still a missing input
    let none = e.graph.add("Read2", NodeKind::read(0, format!("{d}/none.####.png")), vec![], [0.0, 0.0]);
    e.resolve_reads();
    e.forget_missing_frames();
    e.set_frame(3);
    assert!(!e.missing_inputs(none).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}
