//! Digital Film's frame drawn outside the image enlarges the canvas: a frame scale below zero
//! draws as 0 (the canvas was smaller than the image, the image placed past its edge), and the
//! canvas stays within the largest side the engine draws (the render part on a real graphics
//! card; skipped without one).

use adam_engine::agent::{self, Catalog};
use adam_engine::dfilm::effects::frame_geometry;
use adam_engine::dfilm::params::Frame;
use adam_engine::{warp, ConstantParams, DigitalFilmParams, NodeKind};
use serde_json::json;

const KINDS: [&str; 4] = ["35mm", "instant", "darkroom", "white"];

#[test]
fn frame_canvas_counted_without_wrapping() {
    let most = warp::MAX_SIDE;
    for kind in KINDS {
        // below zero: no frame
        for scale in [-1.0, -1e30, f32::NEG_INFINITY] {
            assert_eq!(frame_geometry(true, kind, true, scale, 64, 48), (64, 48, 0, 0), "{kind} {scale}");
        }
        // a huge image or a huge scale: held to the largest side, the image's corner inside the canvas
        for (scale, w, h) in [(1.0, most, most), (2.5, most, 7), (1e30, 64, 48), (f32::INFINITY, 64, 48)] {
            let (cw, ch, x, y) = frame_geometry(true, kind, true, scale, w, h);
            assert!(cw <= most && ch <= most && x <= cw && y <= ch, "{kind} {scale}: {cw} x {ch} at {x}, {y}");
        }
        // ordinary frames as before: larger than the image, the image inside
        let (cw, ch, x, y) = frame_geometry(true, kind, true, 1.0, 64, 48);
        assert!(cw > 64 && ch > 48 && x + 64 <= cw && y + 48 <= ch, "{kind}: {cw} x {ch} at {x}, {y}");
    }
}

fn film(kind: &str, scale: f32) -> NodeKind {
    let frame = Frame { enabled: true, kind: kind.into(), outside: true, scale, ..Default::default() };
    NodeKind::DigitalFilm(Box::new(DigitalFilmParams { frame, ..Default::default() }))
}

/// A frame scale below zero draws as a scale of 0: the image in its own format, laid out as with
/// no thickness of frame.
#[test]
fn frame_scale_below_zero_draws_as_zero() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let c = e.graph.add("Constant1", NodeKind::Constant(Box::new(ConstantParams { color: [0.5, 0.25, 0.125, 1.0], width: 64, height: 48 })), vec![], [0.0, 0.0]);
    let cat: Catalog = Vec::new();
    let pick = |e: &mut adam_engine::Engine, id: usize, x: u32, y: u32| agent::call(e, &cat, "pick_pixel", &json!({"id": id, "x": x, "y": y})).unwrap()["value"].clone();
    for kind in KINDS {
        let zero = e.graph.add("DigitalFilm0", film(kind, 0.0), vec![Some(c)], [0.0, 100.0]);
        let d = e.graph.add("DigitalFilm1", film(kind, -1.0), vec![Some(c)], [0.0, 200.0]);
        e.graph.rehash(&e.sources);
        assert_eq!(e.graph.size(zero, &e.sources), (64, 48), "{kind}");
        assert_eq!(e.graph.size(d, &e.sources), (64, 48), "{kind}");
        for (x, y) in [(32, 24), (1, 1), (62, 46)] {
            assert_eq!(pick(&mut e, d, x, y), pick(&mut e, zero, x, y), "{kind} at {x}, {y}");
        }
        e.graph.remove(d);
        e.graph.remove(zero);
    }
}
