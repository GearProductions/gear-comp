//! The camera_from_exr agent tool through the agent's dispatch, as a script or the Assistant
//! calls it: a Read of a render whose EXR headers carry its camera gets a Camera beside it, which
//! the engine then places at each frame as the render's camera was. An engine needs a graphics
//! device: skipped without one, and while Gear Comp's window runs (its card is not shared with
//! tests).

use adam_engine::geo3d::{self, inv4, mul4, trs, M4};
use adam_engine::{MissingFrame, NodeKind, OutOfRange};
use serde_json::json;

fn window_running() -> bool {
    std::process::Command::new("tasklist")
        .args(["/FI", "IMAGENAME eq gear-comp.exe"])
        .output()
        .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).to_ascii_lowercase().contains("gear-comp.exe"))
}

/// A 16 × 9 frame whose header carries the camera `world` (35 mm on a 36 mm film, 16:9), and the
/// given numeric attributes.
fn write_frame(path: &std::path::Path, world: &M4, numbers: &[(&str, f32)]) {
    use exr::meta::attribute::{AttributeValue, Text};
    use exr::prelude::*;
    let w2c = inv4(world).unwrap();
    let sx = 2.0 * 35.0 / 36.0;
    let sy = sx * 16.0 / 9.0;
    let clip: M4 = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, -1.0, -0.2], [0.0, 0.0, -1.0, 0.0]];
    // row vectors, as EXR writes them: the transpose
    let row = |m: &M4| -> [f32; 16] { std::array::from_fn(|k| m[k % 4][k / 4] as f32) };
    let mut attrs = LayerAttributes::default();
    attrs.world_to_camera = Some(row(&w2c));
    attrs.world_to_normalized_device = Some(row(&mul4(&clip, &w2c)));
    for (k, v) in numbers {
        attrs.other.insert(Text::new_or_panic(*k), AttributeValue::F32(*v));
    }
    let ch = SpecificChannels::rgba(|_: Vec2<usize>| (0.2f32, 0.2f32, 0.2f32, 1.0f32));
    Image::from_layer(Layer::new((16, 9), attrs, Encoding::FAST_LOSSLESS, ch)).write().to_file(path).unwrap();
}

#[test]
fn camera_from_exr_through_the_agent() {
    if window_running() {
        eprintln!("Gear Comp's window is running: skipped");
        return;
    }
    let Ok((mut e, _, gpu)) = adam_render::headless_engine(64) else {
        eprintln!("no graphics card: skipped");
        return;
    };
    eprintln!("on {gpu}");
    let dir = std::env::temp_dir().join(format!("adam_camera_from_exr_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let worlds = [
        trs([0.0, 1.5, 8.0], [-5.0, 10.0, 0.0], [1.0; 3], 1.0, "ZXY", [0.0; 3]),
        trs([0.5, 1.6, 7.5], [-6.0, 14.0, 1.0], [1.0; 3], 1.0, "ZXY", [0.0; 3]),
    ];
    write_frame(&dir.join("shot.0101.exr"), &worlds[0], &[]);
    write_frame(&dir.join("shot.0102.exr"), &worlds[1], &[("focalLength", 35.0), ("fStop", 4.0), ("focusDistance", 7.5)]);
    let pattern = dir.join("shot.####.exr").to_string_lossy().replace('\\', "/");
    let read = e.graph.add(
        "Read1",
        NodeKind::Read {
            source: 0,
            path: pattern.clone(),
            on_missing: MissingFrame::Hold,
            first: None,
            last: None,
            before: OutOfRange::Hold,
            after: OutOfRange::Hold,
            frame_offset: -100,
            psd_layers: Default::default(),
            raw: None,
            exr_space: String::new(),
        },
        vec![],
        [0.0, 0.0],
    );
    let cat: adam_engine::agent::Catalog = Vec::new();
    let r = adam_engine::agent::call(&mut e, &cat, "camera_from_exr", &json!({"read_id": read})).unwrap();
    assert_eq!(
        (r["created"].clone(), r["frames"].clone(), r["first"].clone(), r["last"].clone()),
        (json!(true), json!(2), json!(1), json!(2)),
        "{r}"
    );
    assert!(r["summary"].as_str().unwrap().contains("focal length"), "{r}");
    let cam = r["camera"].as_u64().unwrap() as usize;
    for (f, w) in [(1, &worlds[0]), (2, &worlds[1])] {
        let c = geo3d::camera_at(&e.graph, cam, f).unwrap();
        let d = (0..4).flat_map(|i| (0..4).map(move |j| (i, j))).map(|(i, j)| (c.world[i][j] - w[i][j]).abs()).fold(0.0, f64::max);
        assert!(d < 1e-4, "frame {f}: {d}");
        assert!((c.focal - 35.0).abs() < 0.01, "frame {f}: {}", c.focal);
    }
    let c2 = geo3d::camera_at(&e.graph, cam, 2).unwrap();
    assert_eq!((c2.fstop, c2.focus_distance), (4.0, 7.5));
    // node_details shows the Camera using the render's sequence
    let d = adam_engine::agent::call(&mut e, &cat, "node_details", &json!({"id": cam})).unwrap();
    assert_eq!(d["value"]["kind"]["Camera"]["file"], json!(pattern), "{d}");
    let _ = std::fs::remove_dir_all(&dir);
}
