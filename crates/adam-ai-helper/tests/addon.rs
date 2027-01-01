//! Whole passes through a registered stand-in, including builds with ONNX Runtime.
//! Only builds without it try loading before registration.

use adam_matte::helper::{set_helper, Program, CRYPTO, EDGES, GUIDE, MATTE, SLOTS};
#[cfg(not(feature = "onnx"))]
use adam_matte::NoRuntime;
use std::path::{Path, PathBuf};
use std::sync::Once;

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("adam_ai_addon_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Every test starts here because the registry belongs to the process.
fn registered() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        #[cfg(not(feature = "onnx"))]
        {
            for slot in SLOTS {
                assert_eq!(adam_matte::no_runtime_of(slot), Some(NoRuntime::NotInstalled), "{slot}");
            }
            assert_eq!(adam_matte::no_runtime(), Some(NoRuntime::NotInstalled));
            assert_eq!(adam_track::no_runtime(), Some(NoRuntime::NotInstalled));
            let dir = folder("none");
            std::fs::write(dir.join("consts.bin"), vec![0u8; (7 * 64 + 256) * 4]).unwrap();
            let e = format!("{:#}", adam_matte::Model::load(&dir).err().unwrap());
            assert!(e.contains("not installed"), "{e}");
            let e = format!("{:#}", adam_matte::birefnet::Edges::load(Path::new("x")).err().unwrap());
            assert!(e.contains("not installed"), "{e}");
        }

        let program =
            Program { path: PathBuf::from(env!("CARGO_BIN_EXE_gear-comp-masks")), args: vec!["--stand-in".into()], app: "gear-comp".into() };
        // one model only: the others stay not installed
        set_helper(MATTE, Some(program.clone()));
        assert_eq!(adam_matte::no_runtime(), None);
        #[cfg(not(feature = "onnx"))]
        {
            assert_eq!(adam_matte::no_runtime_of(CRYPTO), Some(NoRuntime::NotInstalled));
            assert_eq!(adam_track::no_runtime(), Some(NoRuntime::NotInstalled));
        }
        for slot in [CRYPTO, EDGES, GUIDE] {
            set_helper(slot, Some(program.clone()));
        }
        for slot in SLOTS {
            assert_eq!(adam_matte::no_runtime_of(slot), None, "{slot}");
        }
        assert_eq!(adam_track::no_runtime(), None);
    });
}

#[test]
fn the_matte_node_clicks_and_follows() {
    registered();
    let dir = folder("matte");
    std::fs::write(dir.join("consts.bin"), vec![0u8; (7 * 64 + 256) * 4]).unwrap();
    let mut model = adam_matte::Model::load(&dir).unwrap();
    // what the window does first: every part once on a blank frame
    model.warm().unwrap();

    let img = adam_matte::prepare_display(vec![0.5; 3 * 64 * 64], 64, 64);
    let mut tracker = adam_matte::Tracker::new(8);
    let f0 = model.encode(&img).unwrap();
    // a click a quarter in, three quarters down: the stand-in draws its discs there
    let out = tracker.click(&mut model, 0, &img, &f0, &[[16.0, 48.0, 1.0]]).unwrap();
    let low = adam_matte::LOW;
    assert!(out.present && out.low.len() == low * low);
    assert!(out.low[192 * low + 64] > 0.0, "the mask is not under the click");
    assert!(out.low[10 * low + 200] < 0.0);
    // a second click on the same frame refines the first (the mask so far goes back in)
    let out = tracker.click(&mut model, 0, &img, &f0, &[[16.0, 48.0, 1.0], [40.0, 10.0, 0.0]]).unwrap();
    assert!(out.low[192 * low + 64] > 0.0);
    assert!(tracker.has_key(0));
    // then the next frames: the memory, its pointers, the decoder and the new memory, each a call
    for frame in 1..4 {
        let f = model.encode(&img).unwrap();
        let out = tracker.follow(&mut model, frame, &f, false).unwrap();
        assert!(out.present && out.low.len() == low * low, "frame {frame}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A text features file for some prompts: the stand-in reads a prompt's score in its first
/// feature and its colour channel in the second.
fn text_bin(prompts: &[(&str, f32, f32)]) -> Vec<u8> {
    let mut b = b"GCTXT1\0\0".to_vec();
    b.extend((prompts.len() as u32).to_le_bytes());
    for (name, score, channel) in prompts {
        b.extend((name.len() as u32).to_le_bytes());
        b.extend(name.as_bytes());
        b.extend([1u8; 32]);
        let mut features = vec![0f32; 32 * 256];
        (features[0], features[1]) = (*score, *channel);
        b.extend(features.iter().flat_map(|v| v.to_le_bytes()));
    }
    b
}

#[test]
fn the_ai_cryptomatte_analyses_a_frame() {
    use adam_matte::crypto;
    registered();
    let dir = folder("crypto");
    std::fs::write(dir.join("text.bin"), text_bin(&[("sky", 0.9, 2.0), ("tree", 0.8, 1.0), ("car", 0.3, 0.0)])).unwrap();
    let mut model = crypto::Model::load(&dir).unwrap();
    assert!(!model.has_hd());
    // blue above, green below on the left, red below on the right
    let (w, h) = (96usize, 64usize);
    let mut disp = vec![0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let channel = if y < h / 2 { 2 } else if x < w / 2 { 1 } else { 0 };
            disp[(y * w + x) * 3 + channel] = 1.0;
        }
    }
    let settings = crypto::Settings { objects: vec!["sky".into(), "tree".into(), "car".into()], parts: Vec::new(), fallback: Vec::new(), shapes: Vec::new(), threshold: 0.5, english: true };
    let mut steps = Vec::new();
    let an = crypto::analyse(&mut model, &disp, w, h, &settings, &mut |done, total| steps.push((done, total))).unwrap();
    assert_eq!(steps.last(), Some(&(3, 3)));
    let matte = |word: &str| an.mattes.iter().find(|(n, _)| n.contains(word)).map(|(_, m)| m);
    let at = |m: &Vec<f32>, x: usize, y: usize| m[(y * an.h / h) * an.w + x * an.w / w];
    let sky = matte("sky").unwrap_or_else(|| panic!("no sky in {:?}", an.mattes.iter().map(|(n, _)| n).collect::<Vec<_>>()));
    assert!(at(sky, 48, 10) > 0.9 && at(sky, 10, 50) < 0.1);
    let tree = matte("tree").expect("a tree");
    assert!(at(tree, 10, 50) > 0.9 && at(tree, 80, 50) < 0.1 && at(tree, 48, 10) < 0.1);
    // below the threshold: not an object
    assert!(matte("car").is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_edge_model_cuts_a_subject() {
    registered();
    let mut edges = adam_matte::birefnet::Edges::load(Path::new("no/such/file")).unwrap();
    // a red square on black, and the analysis' matte of it
    let (w, h) = (128usize, 96usize);
    let (mut disp, mut analysis) = (vec![0f32; w * h * 3], vec![0f32; w * h]);
    for y in 30..60 {
        for x in 40..90 {
            disp[(y * w + x) * 3] = 1.0;
            analysis[y * w + x] = 1.0;
        }
    }
    let m = edges.subject(&disp, w, h, &analysis).unwrap().expect("a matte");
    assert_eq!(m.len(), w * h);
    // the stand-in's alpha follows the red channel: full inside the square, nothing far from it
    assert!(m[45 * w + 65] > 0.9, "{}", m[45 * w + 65]);
    assert_eq!(m[5 * w + 5], 0.0);
    assert!(edges.subject(&disp, w, h, &vec![0.0; w * h]).unwrap().is_none());
}

#[test]
fn the_tracking_guide_follows_points() {
    registered();
    let dir = folder("guide");
    std::fs::write(dir.join("info.json"), r#"{"resolution":64,"grid":8,"width":4,"depth":2,"query_space":64.0}"#).unwrap();
    let mut model = adam_track::Model::load(&dir).unwrap();
    model.warm().unwrap();
    let mut points = adam_track::Points::new(&model.info, &[[0.25, 0.5], [0.95, 0.5]]);
    let frame = vec![0.0; 64 * 64 * 3];
    for step in 0..3 {
        let seen = model.step(&mut points, &frame).unwrap();
        assert_eq!(seen.len(), 2);
        // the stand-in moves every point 2 of the 64 to the right a frame
        let x = 0.25 + step as f32 * 2.0 / 64.0;
        assert!((seen[0].pos[0] - x).abs() < 1e-6 && (seen[0].pos[1] - 0.5).abs() < 1e-6 && seen[0].visible, "{:?}", seen[0]);
        // and the second one leaves the picture at its second frame
        assert_eq!(seen[1].visible, step < 2, "{:?}", seen[1]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
