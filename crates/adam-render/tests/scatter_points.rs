//! Scatter Points drawn by Render3D on a real graphics card (skipped without one): each point
//! where the camera sees it, as wide as its size in scene units at its depth (a nearer point
//! larger), hidden by a card in front of it, its depth in the depth pass, and moving from frame
//! to frame with its velocity.

use adam_engine::points3d::ScatterPointsParams;
use adam_engine::{CameraParams, CardParams, ConstantParams, Engine, NodeKind, Render3DParams};

const W: u32 = 256;

/// A Scatter Points node whose points all sit at `at` (a box of no size), drawn as squares.
fn point_at(e: &mut Engine, at: [f32; 3], velocity: [f32; 3]) -> usize {
    let sp = ScatterPointsParams { count: 1, center: at, size: [0.0; 3], point_size: 0.1, colour: [1.0, 0.5, 0.25], shape: "square".into(), velocity, ..Default::default() };
    e.graph.add("ScatterPoints", NodeKind::ScatterPoints(Box::new(sp)), vec![None], [0.0, 0.0])
}

/// The points' red (1 × their coverage over the black background) summed along row `y` over
/// [x0, x1), and its centre (pixel centres weighted by it).
fn row(e: &mut Engine, node: usize, y: i32, x0: i32, x1: i32) -> (f64, f64) {
    let (_, _, px) = e.read_pixels(node, "rgba", x0, y, x1, y + 1);
    let sum: f64 = px.iter().map(|p| p[0] as f64).sum();
    let centre = px.iter().enumerate().map(|(i, p)| (x0 as f64 + i as f64 + 0.5) * p[0] as f64).sum::<f64>() / sum.max(1e-12);
    (sum, centre)
}

#[test]
fn scattered_points_in_render3d() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(512) else { return };
    let constant = |e: &mut Engine, color: [f32; 4], side: u32| e.graph.add("Constant", NodeKind::Constant(Box::new(ConstantParams { color, width: side, height: side })), vec![], [0.0, 0.0]);
    let bg = constant(&mut e, [0.0, 0.0, 0.0, 1.0], W);
    let green = constant(&mut e, [0.0, 1.0, 0.0, 1.0], 64);
    // camera at z = 5, focal = aperture: k = 256 pixels per unit at depth 1
    let cam = e.graph.add("Camera", NodeKind::Camera(Box::new(CameraParams { translate: [0.0, 0.0, 5.0], focal: 24.576, haperture: 24.576, ..Default::default() })), vec![], [0.0, 0.0]);
    // A: depth 5, moving right 0.1 a frame; B: depth 2.5; C: depth 6, behind a card at depth 5
    let a = point_at(&mut e, [-1.0, 0.0, 0.0], [0.1, 0.0, 0.0]);
    let b = point_at(&mut e, [0.5, 0.0, 2.5], [0.0; 3]);
    let c = point_at(&mut e, [0.0, 1.0, -1.0], [0.0; 3]);
    let card = e.graph.add("Card", NodeKind::Card(Box::new(CardParams { translate: [0.0, 1.0, 0.0], uniform_scale: 0.5, ..Default::default() })), vec![Some(green)], [0.0, 0.0]);
    let scene = e.graph.add("Scene", NodeKind::Scene, vec![Some(a), Some(b), Some(c), Some(card)], [0.0, 0.0]);
    let r3 = e.graph.add("Render3D", NodeKind::Render3D(Box::new(Render3DParams::default())), vec![Some(bg), Some(scene), Some(cam)], [0.0, 0.0]);
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    assert_eq!(e.graph.size(r3, &e.sources), (W, W));
    // where the camera sees them: x = 128 + 256 × X / depth, on row 128
    let (sa, ca) = row(&mut e, r3, 128, 60, 100);
    let (sb, cb) = row(&mut e, r3, 128, 160, 200);
    let (want_a, want_b) = (128.0 - 256.0 / 5.0, 128.0 + 256.0 * 0.5 / 2.5);
    assert!((ca - want_a).abs() < 0.05, "A at {ca}, expected {want_a}");
    assert!((cb - want_b).abs() < 0.05, "B at {cb}, expected {want_b}");
    // as wide as 0.1 units at their depth: 5.12 and 10.24 pixels, the nearer one larger
    assert!((sa - 0.1 * 256.0 / 5.0).abs() < 0.05, "A {sa} pixels wide");
    assert!((sb - 0.1 * 256.0 / 2.5).abs() < 0.05, "B {sb} pixels wide");
    // their colour, not lit, over the background
    let (_, _, mid) = e.read_pixels(r3, "rgba", 179, 128, 180, 129);
    assert!((mid[0][0] - 1.0).abs() < 1e-3 && (mid[0][1] - 0.5).abs() < 1e-3 && (mid[0][2] - 0.25).abs() < 1e-3, "{:?}", mid[0]);
    // C behind the card: the card's green where C would be (x = 128, y = 128 − 256 / 6)
    let (_, _, hid) = e.read_pixels(r3, "rgba", 128, 85, 129, 86);
    assert!(hid[0][0] < 1e-3 && (hid[0][1] - 1.0).abs() < 1e-3, "{:?}", hid[0]);
    // the same point without the card is seen
    let open = e.graph.add("Scene", NodeKind::Scene, vec![Some(c)], [0.0, 0.0]);
    let r3c = e.graph.add("Render3D", NodeKind::Render3D(Box::new(Render3DParams::default())), vec![Some(bg), Some(open), Some(cam)], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let (_, _, seen) = e.read_pixels(r3c, "rgba", 128, 85, 129, 86);
    assert!((seen[0][0] - 1.0).abs() < 1e-3 && (seen[0][1] - 0.5).abs() < 1e-3, "{:?}", seen[0]);
    // the depth pass holds the points' depth
    let (_, _, da) = e.read_pixels(r3, "depth", want_a as i32, 128, want_a as i32 + 1, 129);
    let (_, _, db) = e.read_pixels(r3, "depth", want_b as i32, 128, want_b as i32 + 1, 129);
    assert!((da[0][0] - 5.0).abs() < 1e-3 && (db[0][0] - 2.5).abs() < 1e-3, "{:?} {:?}", da[0], db[0]);
    // a frame later, A has moved 0.1 units: 5.12 pixels to the right
    e.set_frame(2);
    e.graph.rehash(&e.sources);
    let (sa2, ca2) = row(&mut e, r3, 128, 60, 100);
    assert!((ca2 - (want_a + 0.1 * 256.0 / 5.0)).abs() < 0.05 && (sa2 - sa).abs() < 0.05, "A at frame 2: {ca2}, {sa2} wide");
    // with motion blur over a whole frame, A is spread over its path (the same light)
    let mb = e.graph.add("Render3D", NodeKind::Render3D(Box::new(Render3DParams { motion_samples: 16, shutter: 1.0, ..Default::default() })), vec![Some(bg), Some(scene), Some(cam)], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let (sm, cm) = row(&mut e, mb, 128, 60, 110);
    assert!((sm - sa).abs() < 0.1 && (cm - ca2).abs() < 0.1, "blurred A: {sm} wide at {cm}");
    let (_, _, px) = e.read_pixels(mb, "rgba", 60, 128, 110, 129);
    let spread = px.iter().filter(|p| p[0] > 0.01).count();
    assert!(spread as f64 > sa + 3.0, "blurred over {spread} pixels");
}
