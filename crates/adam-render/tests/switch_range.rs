//! A Switch's frame range is the range of the input it passes on, as its format and layers are
//! (the timeline and a Write's default range took every input's: a Switch showing a 3-frame
//! sequence rendered 9 frames because another input had 9). Engine with a graphics card;
//! skipped without one.

use adam_engine::{Curve, Interp, NodeKind, SwitchParams};
use std::path::Path;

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

#[test]
fn switch_range_is_its_inputs() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_switch_range_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in 1..=9 {
        png(&dir.join(format!("long.{f:04}.png")), f as u8 * 10);
    }
    for f in 1..=3 {
        png(&dir.join(format!("short.{f:04}.png")), f as u8);
    }
    let d = dir.to_string_lossy().replace('\\', "/");
    let short = e.graph.add("Read1", NodeKind::read(0, format!("{d}/short.####.png")), vec![], [0.0, 0.0]);
    let long = e.graph.add("Read2", NodeKind::read(0, format!("{d}/long.####.png")), vec![], [0.0, 0.0]);
    let s = e.graph.add("Switch1", NodeKind::Switch(Box::new(SwitchParams { which: 0.0 })), vec![Some(short), Some(long)], [0.0, 0.0]);
    e.resolve_reads();
    let which = |e: &mut adam_engine::Engine, w: f32| {
        if let Some(NodeKind::Switch(sp)) = e.graph.get_mut(s).map(|n| &mut n.kind) {
            sp.which = w;
        }
    };
    // the short sequence passed on: its range, the timeline's too (the Switch ends the tree)
    assert_eq!(e.frame_range_of(s), Some((1, 3)));
    assert_eq!(e.frame_range(), Some((1, 3)));
    which(&mut e, 1.0);
    assert_eq!(e.frame_range_of(s), Some((1, 9)));
    // an input with nothing connected: no range
    which(&mut e, 4.0);
    assert_eq!(e.frame_range_of(s), None);
    // disabled, a Switch still passes its chosen input on
    which(&mut e, 0.0);
    e.graph.get_mut(s).unwrap().disabled = true;
    assert_eq!(e.frame_range_of(s), Some((1, 3)));
    e.graph.get_mut(s).unwrap().disabled = false;
    // a choice that changes over time: every input it can pass on
    let mut c = Curve::default();
    c.set_key(1.0, 0.0);
    c.set_key(5.0, 1.0);
    c.keys[0].interp = Interp::Constant;
    e.graph.get_mut(s).unwrap().anim.insert("/kind/Switch/which".into(), c);
    assert_eq!(e.frame_range_of(s), Some((1, 9)));
    // so does one an expression gives
    let c = Curve { expr: "frame > 2 ? 1 : 0".into(), ..Default::default() };
    e.graph.get_mut(s).unwrap().anim.insert("/kind/Switch/which".into(), c);
    assert_eq!(e.frame_range_of(s), Some((1, 9)));
    // a Write after it renders the range of what it shows
    e.graph.get_mut(s).unwrap().anim.clear();
    let w = e.graph.add("Write1", NodeKind::Write { path: format!("{d}/out.####.png"), format: "png8".into(), display: String::new(), view: String::new(), extra: String::new(), proj_id: 0, cam_id: 2, follow_viewer: false, range: 0, exr_compression: String::new(), out_space: String::new(), custom_first: 0, custom_last: 0, skip_existing: false, keep_source: false }, vec![Some(s)], [0.0, 0.0]);
    assert_eq!(adam_render::farm::write_range(&mut e, w), Some((1, 3)));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A cut between sequences: the next shot's unfinished frames outside the cut
/// do not stop the current one. A hole in the shot on screen still does.
#[test]
fn switch_checks_only_the_sources_it_can_show() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_switch_inputs_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for frame in [1, 2, 3] {
        png(&dir.join(format!("a.{frame:04}.png")), 64);
    }
    for frame in [1, 3] {
        png(&dir.join(format!("b.{frame:04}.png")), 128);
    }
    let d = dir.to_string_lossy().replace('\\', "/");
    let a = e.graph.add("A", NodeKind::read(0, format!("{d}/a.####.png")), vec![], [0.0, 0.0]);
    let b = e.graph.add("B", NodeKind::read(0, format!("{d}/b.####.png")), vec![], [0.0, 0.0]);
    let offset = e.graph.add("Later", NodeKind::TimeOffset { offset: 3 }, vec![Some(b)], [0.0, 0.0]);
    let s = e.graph.add("Cut", NodeKind::Switch(Box::new(SwitchParams::default())), vec![Some(a), Some(offset)], [0.0, 0.0]);
    let out = e.graph.add("Dot", NodeKind::Dot, vec![Some(s)], [0.0, 0.0]);
    let mut c = Curve::default();
    c.set_key(1.0, 0.0);
    c.set_key(4.0, 1.0);
    c.keys[0].interp = Interp::Constant;
    e.graph.get_mut(s).unwrap().anim.insert("/kind/Switch/which".into(), c);
    e.resolve_reads();
    let hole = vec![format!("{d}/b.0002.png")];
    e.forget_missing_frames();
    e.set_frame(2);
    assert_eq!(e.missing_inputs(b), hole);
    assert!(e.missing_inputs(out).is_empty());
    // The same switch reached via a time node can choose another input.
    let shifted = e.graph.add("Earlier", NodeKind::TimeOffset { offset: -3 }, vec![Some(s)], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let _ = e.read_pixels(shifted, adam_engine::RGBA, 0, 0, 1, 1);
    assert_eq!(e.missing_inputs(shifted), hole);
    // Disabled time nodes pass through unchanged.
    e.graph.get_mut(shifted).unwrap().disabled = true;
    assert!(e.missing_inputs(shifted).is_empty());
    // Check an input that really is missing, including after a cut.
    e.forget_missing_frames();
    e.set_frame(5);
    e.graph.rehash(&e.sources);
    assert!(e.missing_inputs(out).is_empty());
    let _ = e.read_pixels(out, adam_engine::RGBA, 0, 0, 1, 1);
    assert_eq!(e.missing_inputs(out), hole);
    // A branch shared with another input is still required by it.
    e.forget_missing_frames();
    e.set_frame(2);
    let merge = e.graph.add("Mix", NodeKind::Merge, vec![Some(out), Some(b), None], [0.0, 0.0]);
    assert_eq!(e.missing_inputs(merge), hole);
    e.graph.get_mut(merge).unwrap().disabled = true;
    assert_eq!(e.missing_inputs(merge), hole);
    // At 2 a one-frame delay needs B's first frame. The gap at 2 has
    // nothing to do with this result, before or after evaluating the image.
    let delay = e.graph.add("Delay", NodeKind::TimeOffset { offset: 1 }, vec![Some(b)], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    assert!(e.missing_inputs(delay).is_empty());
    let red = e.read_pixels(delay, adam_engine::RGBA, 0, 0, 1, 1).2[0][0];
    assert!(red > 0.1);
    assert!(e.missing_inputs(delay).is_empty());
    assert_eq!(e.missing_inputs(b), hole);
    e.graph.get_mut(delay).unwrap().disabled = true;
    assert_eq!(e.missing_inputs(delay), hole);
    let _ = std::fs::remove_dir_all(&dir);
}
