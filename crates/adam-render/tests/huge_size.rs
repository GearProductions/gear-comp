//! A format typed huge (Crop Factor, Reformat, Constant), on a real graphics card (skipped without
//! one): its pixels are read without a panic, and drawn, held to the largest side the engine
//! draws right. That side (`warp::MAX_SIDE`) was measured here: every node family below is right
//! at it, on a card and on the processor's renderer (`GEAR_COMP_GPU=cpu`), where a Crop reads black
//! one pixel more a side (on a card, from 5793 tiles a side).

use adam_engine::agent::{self, Catalog};
use adam_engine::{warp, ConstantParams, CropFactorParams, CropParams, Engine, NodeKind, ReformatParams, Severity, TransformParams};
use serde_json::json;

const COL: [f32; 4] = [0.5, 0.25, 0.125, 1.0];
const BG: [f32; 4] = [0.125, 0.5, 0.25, 1.0];
const BLACK: [f32; 4] = [0.0; 4];

fn px(e: &mut Engine, id: usize, x: u32, y: u32) -> [f32; 4] {
    e.graph.rehash(&e.sources);
    let (_, _, v) = e.read_pixels(id, "rgba", x as i32, y as i32, x as i32 + 1, y as i32 + 1);
    v.first().copied().unwrap_or([-1.0; 4])
}

fn near(a: [f32; 4], b: [f32; 4]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 2e-3)
}

/// A Constant of `side` a side, and a Crop of it (same format) to a square of 100 pixels whose
/// first pixel is at (side - 200, side - 200) from the top left: something to look at in the far corner.
fn far_square(e: &mut Engine, side: u32) -> (usize, usize) {
    let c = e.graph.add("Constant1", NodeKind::Constant(Box::new(ConstantParams { color: COL, width: side, height: side })), vec![], [0.0, 0.0]);
    let (x0, x1) = ((side - 200) as f32, (side - 100) as f32);
    let sq = e.graph.add("Crop1", NodeKind::Crop(Box::new(CropParams { area: Some([x0, 100.0, x1, 200.0]), softness: 0.0, reformat: false })), vec![Some(c)], [0.0, 100.0]);
    (c, sq)
}

#[test]
fn a_pixel_of_an_image_past_2_31_a_side_is_read() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let c = e.graph.add("Constant1", NodeKind::Constant(Box::new(ConstantParams { color: [0.5, 0.25, 0.125, 1.0], width: 64, height: 48 })), vec![], [0.0, 0.0]);
    let crop = e.graph.add("CropFactor1", NodeKind::CropFactor(Box::new(CropFactorParams { scale: 1e9, ..Default::default() })), vec![Some(c)], [0.0, 100.0]);
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(crop, &e.sources);
    assert_eq!((w, h), (warp::MAX_SIDE, warp::MAX_SIDE));
    // (the sides were once past 2^31, read as signed numbers -1: `clamp(0, -1)` stopped the program)
    let cat: Catalog = Vec::new();
    let v = agent::call(&mut e, &cat, "pick_pixel", &json!({"id": crop, "x": 5, "y": 5})).unwrap();
    assert_eq!(v["value"].as_array().map(Vec::len), Some(4));
    let (rw, rh, px) = e.read_pixels(crop, "rgba", -3, -3, 2, 2);
    assert_eq!((rw, rh, px.len()), (2, 2, 4));
    let r = e.read_luma(crop, 0, 0, 4, 4);
    assert_eq!((r.w, r.h), (4, 4));
}

/// A Reformat to a format past 2^31 a side gave a black image (the kernels' signed pixel
/// coordinates wrapped): it is held to the largest side drawn, and the middle shows the input.
#[test]
fn a_reformat_past_2_31_a_side_shows_its_input() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let c = e.graph.add("Constant1", NodeKind::Constant(Box::new(ConstantParams { color: [0.5, 0.25, 0.125, 1.0], width: 64, height: 48 })), vec![], [0.0, 0.0]);
    let rp = ReformatParams { mode: "format".into(), width: u32::MAX, height: u32::MAX, ..Default::default() };
    let r = e.graph.add("Reformat1", NodeKind::Reformat(Box::new(rp)), vec![Some(c)], [0.0, 100.0]);
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(r, &e.sources);
    assert_eq!((w, h), (warp::MAX_SIDE, warp::MAX_SIDE));
    let cat: Catalog = Vec::new();
    let v = agent::call(&mut e, &cat, "pick_pixel", &json!({"id": r, "x": w / 2, "y": h / 2})).unwrap();
    assert_eq!(v["value"], json!([0.5, 0.25, 0.125, 1.0]));
}

/// A Constant typed past 2^31 a side was a black image: it is held to the largest side drawn.
#[test]
fn a_constant_past_2_31_a_side_shows_its_colour() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let cp = ConstantParams { color: [0.5, 0.25, 0.125, 1.0], width: u32::MAX, height: u32::MAX };
    let c = e.graph.add("Constant1", NodeKind::Constant(Box::new(cp)), vec![], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(c, &e.sources);
    let cat: Catalog = Vec::new();
    let v = agent::call(&mut e, &cat, "pick_pixel", &json!({"id": c, "x": w / 2, "y": h / 2})).unwrap();
    assert_eq!(v["value"], json!([0.5, 0.25, 0.125, 1.0]));
}

/// The largest side is one every node family draws right, to the pixel, in the far corner: a
/// Crop, a Transform, a Blur, a Merge, a read across tiles and a Write of a small crop. (The
/// measure behind `warp::MAX_SIDE`: past it the Crop is black, and all after it.)
#[test]
fn every_node_family_is_right_at_the_largest_side() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let n = warp::MAX_SIDE;
    let (c, sq) = far_square(&mut e, n);
    assert_eq!(e.graph.size(sq, &e.sources), (n, n));
    let y = n - 150;
    // Constant, then the Crop's edges
    assert!(near(px(&mut e, c, n - 1, n - 1), COL) && near(px(&mut e, c, n / 2, n / 2), COL));
    for (x, want) in [(n - 201, BLACK), (n - 200, COL), (n - 101, COL), (n - 100, BLACK)] {
        assert!(near(px(&mut e, sq, x, y), want), "Crop at {x}: {:?}", px(&mut e, sq, x, y));
    }
    // Transform: the square 7 pixels to the right
    let t = e.graph.add("Transform1", NodeKind::Transform(Box::new(TransformParams { translate: [7.0, 0.0], ..Default::default() })), vec![Some(sq)], [0.0, 200.0]);
    for (x, want) in [(n - 194, BLACK), (n - 193, COL), (n - 94, COL), (n - 93, BLACK)] {
        assert!(near(px(&mut e, t, x, y), want), "Transform at {x}: {:?}", px(&mut e, t, x, y));
    }
    // Blur (2 pixels): the square's inside and far outside untouched, its edge between the two
    let bl = e.graph.add("Blur1", NodeKind::Blur, vec![Some(sq)], [200.0, 200.0]);
    e.graph.get_mut(bl).unwrap().params[0] = 2.0;
    assert!(near(px(&mut e, bl, n - 150, y), COL) && near(px(&mut e, bl, n - 230, y), BLACK));
    let (inside, outside) = (px(&mut e, bl, n - 200, y)[0], px(&mut e, bl, n - 201, y)[0]);
    assert!(0.25 < inside && inside < 0.5 && 0.0 < outside && outside < 0.25, "Blur at the edge: {inside} {outside}");
    // Merge: the square over another Constant
    let bg = e.graph.add("Constant2", NodeKind::Constant(Box::new(ConstantParams { color: BG, width: n, height: n })), vec![], [400.0, 0.0]);
    let m = e.graph.add("Merge1", NodeKind::Merge, vec![Some(sq), Some(bg), None], [400.0, 200.0]);
    for (x, want) in [(n - 201, BG), (n - 200, COL), (n / 2, BG)] {
        assert!(near(px(&mut e, m, x, y), want), "Merge at {x}: {:?}", px(&mut e, m, x, y));
    }
    // the tile pool: 512 x 512 pixels across tile borders, the square's 100 x 100 lit and nothing else
    e.graph.rehash(&e.sources);
    let o = (n - 520) as i32;
    let (rw, rh, v) = e.read_pixels(sq, "rgba", o, o, o + 512, o + 512);
    assert_eq!((rw, rh), (512, 512));
    assert_eq!(v.iter().filter(|p| near(**p, COL)).count(), 100 * 100);
    assert_eq!(v.iter().filter(|p| near(**p, BLACK)).count(), 512 * 512 - 100 * 100);
    assert_eq!(v.iter().position(|p| near(*p, COL)), Some(320 * 512 + 320));
    // a Write of a small crop: 64 x 64 around the square's first corner, read back
    let dir = std::env::temp_dir().join(format!("adam_huge_size_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let base = format!("{}/corner", dir.to_string_lossy().replace('\\', "/"));
    let small = e.graph.add("Crop2", NodeKind::Crop(Box::new(CropParams { area: Some([(n - 232) as f32, 168.0, (n - 168) as f32, 232.0]), softness: 0.0, reformat: true })), vec![Some(sq)], [0.0, 300.0]);
    let w = e.graph.add(
        "Write1",
        NodeKind::Write {
            path: base.clone(),
            format: "exr16".into(),
            display: String::new(),
            view: String::new(),
            extra: String::new(),
            proj_id: 0,
            cam_id: 2,
            follow_viewer: false,
            range: 0,
            exr_compression: String::new(),
            out_space: String::new(),
            custom_first: 0,
            custom_last: 0,
            skip_existing: false,
            keep_source: false,
        },
        vec![Some(small)],
        [0.0, 400.0],
    );
    let wrote = adam_render::render_write(&mut e, w, None, 1).map(|_| ()).map_err(|err| err.to_string());
    let r = e.graph.add("Read1", NodeKind::read(0, format!("{base}.exr")), vec![], [200.0, 400.0]);
    e.resolve_reads();
    e.graph.rehash(&e.sources);
    let read = (e.graph.size(r, &e.sources), [px(&mut e, r, 32, 32), px(&mut e, r, 31, 32), px(&mut e, r, 32, 31), px(&mut e, r, 63, 63), px(&mut e, r, 0, 0)]);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(wrote, Ok(()));
    assert_eq!(read.0, (64, 64));
    for (got, want) in read.1.iter().zip([COL, BLACK, BLACK, COL, BLACK]) {
        assert!(near(*got, want), "Write: {:?}", read.1);
    }
}

/// A Constant typed past the largest side (a zero too many in its width) is held to a format the
/// nodes after it draw (a Crop of it read black), and its issues say it was held.
#[test]
fn a_constant_typed_past_the_largest_side_is_drawn_and_says_it_is_held() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let n = warp::MAX_SIDE;
    let (c, sq) = far_square(&mut e, n);
    if let Some(NodeKind::Constant(cp)) = e.graph.get_mut(c).map(|nd| &mut nd.kind) {
        (cp.width, cp.height) = (2_000_000, 1_920_000);
    }
    e.graph.rehash(&e.sources);
    assert_eq!(e.graph.size(c, &e.sources), (n, n));
    for (x, want) in [(n - 201, BLACK), (n - 200, COL), (n - 101, COL), (n - 100, BLACK)] {
        assert!(near(px(&mut e, sq, x, n - 150), want), "Crop at {x}: {:?}", px(&mut e, sq, x, n - 150));
    }
    let issues = e.node_issues(c);
    assert_eq!(issues.len(), 1, "{issues:?}");
    assert_eq!((issues[0].severity, issues[0].text.as_str()), (Severity::Warning, "format held to 1048576 x 1048576 (the largest side drawn is 1048576)"));
    // the Crop after it makes no format of its own, and a format that fits says nothing
    assert!(e.node_issues(sq).is_empty());
    if let Some(NodeKind::Constant(cp)) = e.graph.get_mut(c).map(|nd| &mut nd.kind) {
        (cp.width, cp.height) = (1920, 1080);
    }
    e.graph.rehash(&e.sources);
    assert!(e.node_issues(c).is_empty(), "{:?}", e.node_issues(c));
}
