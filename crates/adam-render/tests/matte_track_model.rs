//! The Matte node tracked without a window by the real segmentation model: a click on an object
//! of a short synthetic shot (and one on the background, not it: on so plain a picture the model's
//! largest answer to a lone click, which the node keeps, is the whole frame), three frames followed
//! forward, each matte on the object and only there.
//!
//! The model is read where Gear Comp looks for it (`models/matte/small` in a data folder), in
//! place and never written to: this run's data folder, else the one named by
//! GEAR_COMP_TEST_MATTE_DATA (a test whose own data folder is empty), else the account's usual one.
//! Skipped without the helper or model files, or while Gear Comp's window uses the card.
#[path = "../examples/matte_helper/mod.rs"]
mod matte_helper;

use adam_engine::{MatteParams, NodeKind};
use adam_matte::track::{ModelSegmenter, Segmenter};
use serde_json::json;
use std::path::PathBuf;
use std::sync::OnceLock;

/// The data folder whose `models/matte/small` the test reads.
static DATA: OnceLock<PathBuf> = OnceLock::new();

fn data_with_the_model() -> Option<PathBuf> {
    let usual = std::env::var_os("USERPROFILE").map(|h| PathBuf::from(h).join("AppData").join("Local").join("GearComp"));
    [Some(adam_core::platform::data_dir()), std::env::var_os("GEAR_COMP_TEST_MATTE_DATA").map(PathBuf::from), usual]
        .into_iter()
        .flatten()
        .find(|d| adam_matte::find_model("small", d).is_some())
}

fn segmenter() -> Box<dyn Segmenter> {
    Box::new(ModelSegmenter::new(DATA.get().cloned().unwrap_or_else(adam_core::platform::data_dir)))
}

fn window_open() -> bool {
    std::process::Command::new("tasklist")
        .args(["/FI", "IMAGENAME eq gear-comp.exe"])
        .output()
        .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).to_lowercase().contains("gear-comp.exe"))
}

/// Disc of the object on frame `f` (64 + 12 f, 128), radius 40.
fn centre(f: i32) -> (f32, f32) {
    (64.0 + 12.0 * f as f32, 128.0)
}

#[test]
fn the_model_follows_a_clicked_object() {
    if let Err(why) = matte_helper::register() {
        eprintln!("skipped: {why}");
        return;
    }
    let Some(data) = data_with_the_model() else {
        eprintln!("skipped: no Matte model here (GEAR_COMP_TEST_MATTE_DATA names a data folder holding models/matte/small)");
        return;
    };
    if window_open() {
        eprintln!("skipped: Gear Comp's window runs (its graphics card)");
        return;
    }
    let Ok((mut e, _, _)) = adam_render::headless_engine(512) else { return };
    DATA.set(data).unwrap();
    adam_engine::matte_track::set_segmenter_factory(Some(segmenter));
    let dir = std::env::temp_dir().join(format!("adam_matte_model_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // a shaded red ball moving right before a sky over grass
    for f in 1..=4 {
        let (cx, cy) = centre(f);
        let img = image::RgbImage::from_fn(320, 256, |x, y| {
            let (dx, dy) = (x as f32 - cx, y as f32 - cy);
            let d = (dx * dx + dy * dy).sqrt();
            if d < 40.0 {
                let light = 1.0 - 0.5 * ((dx + 15.0).powi(2) + (dy + 15.0).powi(2)).sqrt() / 70.0;
                image::Rgb([(220.0 * light) as u8, (40.0 * light) as u8, (30.0 * light) as u8])
            } else if y < 170 {
                image::Rgb([120 + (y / 4) as u8, 160 + (y / 5) as u8, 230])
            } else {
                image::Rgb([60, 120 + ((x * 7 + y * 3) % 20) as u8, 50])
            }
        });
        img.save(dir.join(format!("plate.{f:04}.png"))).unwrap();
    }
    let read = NodeKind::Read {
        source: 0,
        path: dir.join("plate.####.png").display().to_string(),
        on_missing: adam_engine::MissingFrame::Hold,
        first: None,
        last: None,
        before: adam_engine::OutOfRange::Hold,
        after: adam_engine::OutOfRange::Hold,
        frame_offset: 0,
        psd_layers: Default::default(),
        raw: None,
        exr_space: String::new(),
    };
    let r = e.graph.add("Read 1", read, vec![], [0.0, 0.0]);
    let mp = MatteParams { model: "small".into(), ..Default::default() };
    let m = e.graph.add("Matte 1", NodeKind::Matte(Box::new(mp)), vec![Some(r)], [0.0, 100.0]);
    e.scene_name = dir.join("shot.adam").display().to_string();
    e.resolve_reads();
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    let cat: adam_engine::agent::Catalog = Vec::new();
    let (cx, cy) = centre(1);
    adam_engine::agent::call(&mut e, &cat, "matte_click", &json!({"id": m, "frame": 1, "x": cx, "y": cy})).unwrap();
    adam_engine::agent::call(&mut e, &cat, "matte_click", &json!({"id": m, "frame": 1, "x": 250, "y": 220, "positive": false})).unwrap();
    let res = adam_engine::agent::call(&mut e, &cat, "matte_track", &json!({"id": m, "direction": "forward", "from": 1, "first": 1, "last": 4})).unwrap();
    assert_eq!(res["frames"], json!([1, 2, 3, 4]), "{res}");
    let file = match &e.graph.get(m).unwrap().kind {
        NodeKind::Matte(mp) => e.matte_path(&mp.objects[0].file),
        _ => unreachable!(),
    };
    for f in 1..=4 {
        let (w, h, a) = e.mattes.alpha(&file, f).expect("a matte on every frame");
        assert_eq!((w, h), (320, 256));
        let (cx, cy) = centre(f);
        // the object where the matte is over one half (as the node firms it up: the model leaves
        // a low haze over what it is unsure of, far below that)
        let (mut inside, mut outside, mut haze) = (0usize, 0usize, 0.0f32);
        for (i, v) in a.iter().enumerate() {
            let (dx, dy) = ((i % 320) as f32 - cx, (i / 320) as f32 - cy);
            let near = dx * dx + dy * dy < 44.0 * 44.0;
            match (near, *v > 0.5) {
                (true, true) => inside += 1,
                (false, true) => outside += 1,
                (false, false) => haze = haze.max(*v),
                _ => {}
            }
        }
        let disc = (std::f32::consts::PI * 40.0 * 40.0) as usize;
        eprintln!("frame {f}: {inside} pixels of the ball's {disc} in the matte, {outside} outside it (haze at most {haze:.2})");
        assert!(inside * 10 > disc * 8, "frame {f}: the matte misses the ball ({inside} of {disc})");
        assert!(outside * 20 < disc, "frame {f}: the matte spills ({outside})");
    }
    adam_engine::matte_track::set_segmenter_factory(None);
    std::fs::remove_dir_all(&dir).ok();
}
