//! A Retime whose input time is past the last 32-bit frame (an input frame typed as 3e9, or a
//! huge speed) shows the last frame there is, whatever the method: before, the blend and motion
//! methods asked for the frame after it, which wrapped round to the first 32-bit frame.
use adam_engine::{NodeKind, RetimeParams};

/// The red and green of the centre pixel of a Retime set by `rp` over an Expression whose red is
/// the frame it is computed at times 1e-10 (0.2147 at the last 32-bit frame, -0.2147 at the
/// first) and green the frame times 0.1 (for the ordinary frames).
fn red_green(rp: RetimeParams, frame: i32) -> (f32, f32) {
    let (mut e, _, _) = adam_render::headless_engine(2000).expect("engine");
    e.sources.push(adam_engine::Source::synthetic(64, 64));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let program = "r = frame * 1e-10; g = frame * 0.1; b = 0; a = 1".to_string();
    let ex = e.graph.add("Frame", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program, ..Default::default() })), vec![Some(rd), None], [0.0, 100.0]);
    let rt = e.graph.add("Retime", NodeKind::Retime(Box::new(rp)), vec![Some(ex)], [0.0, 200.0]);
    e.set_frame(frame);
    e.graph.rehash(&e.sources);
    if let Some(NodeKind::Expression(ep)) = e.graph.get(ex).map(|n| n.kind.clone()) {
        e.expr_compile(&ep, rd).expect("program");
    }
    let (_, _, px) = e.read_pixels(rt, adam_engine::RGBA, 32, 32, 33, 33);
    (px[0][0], px[0][1])
}

#[test]
fn an_input_time_past_the_last_frame_holds_the_last_frame() {
    for method in ["nearest", "blend", "motion"] {
        for (timing, input_frame, speed, frame) in [("frame", 3e9f32, 1.0f32, 1), ("frame", 2147483647.5, 1.0, 1), ("speed", 1.0, 1e9, 5)] {
            let rp = RetimeParams { timing: timing.into(), input_frame, speed, method: method.into(), ..Default::default() };
            let (r, _) = red_green(rp, frame);
            assert!((r - 0.2147).abs() < 0.001, "{method} {timing} {input_frame} {speed}: red {r} (frame {})", r * 1e10);
        }
    }
    // ordinary times are as before: frame 3, and halfway between 2 and 3 (blend)
    let at = |input_frame: f32, method: &str| red_green(RetimeParams { timing: "frame".into(), input_frame, method: method.into(), ..Default::default() }, 1).1;
    assert!((at(3.0, "blend") - 0.3).abs() < 0.001, "{}", at(3.0, "blend"));
    assert!((at(2.5, "blend") - 0.25).abs() < 0.001, "{}", at(2.5, "blend"));
    assert!((at(2.5, "nearest") - 0.3).abs() < 0.001, "{}", at(2.5, "nearest"));
}
