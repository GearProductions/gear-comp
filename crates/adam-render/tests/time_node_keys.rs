//! A node below a FrameHold, viewed at frame 50, shows its input as it is at frame 10: a key
//! edited at frame 1 changes that image, and the node below must show the change. Before, its
//! hash only held the input's hash at frame 50, which the edit leaves alone, and its old tiles
//! were shown again. Engine with a graphics card; skipped without one.
use adam_engine::{ConstantParams, Curve, FrameHoldParams, Interp, Key, NodeKind};

#[test]
fn a_key_seen_through_a_frame_hold_changes_the_image_below_it() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let color = ConstantParams { color: [0.25, 0.25, 0.25, 1.0], width: 64, height: 64 };
    let c = e.graph.add("Constant1", NodeKind::Constant(Box::new(color)), vec![], [0.0, 0.0]);
    let grade = e.graph.add("Grade1", NodeKind::Grade, vec![Some(c)], [0.0, 100.0]);
    let mut curve = Curve::default();
    for (frame, value) in [(1.0, 1.0), (20.0, 2.0), (100.0, 3.0)] {
        curve.keys.push(Key { frame, value, interp: Interp::Linear, auto: false, ..Default::default() });
    }
    e.graph.get_mut(grade).unwrap().anim.insert("/params/4".into(), curve);
    let held = FrameHoldParams { frame: 10.0, ..Default::default() };
    let hold = e.graph.add("FrameHold1", NodeKind::FrameHold(Box::new(held)), vec![Some(grade)], [0.0, 200.0]);
    let below = e.graph.add("Grade2", NodeKind::Grade, vec![Some(hold)], [0.0, 300.0]);
    e.graph.get_mut(below).unwrap().params[4] = 2.0;
    e.set_frame(50);
    let red = |e: &mut adam_engine::Engine| e.read_pixels(below, adam_engine::RGBA, 8, 8, 9, 9).2[0][0];
    // frame 10: multiply 1 + 9 / 19, then 2
    let before = red(&mut e);
    assert!((before - 0.25 * (1.0 + 9.0 / 19.0) * 2.0).abs() < 2e-3, "{before}");
    // the key at frame 1 to 0: at frame 10 the multiply is 18 / 19
    e.graph.get_mut(grade).unwrap().anim.get_mut("/params/4").unwrap().keys[0].value = 0.0;
    let after = red(&mut e);
    assert!((after - 0.25 * (18.0 / 19.0) * 2.0).abs() < 2e-3, "frame 1's key edited: {before} -> {after}");
}
