//! Models a render cannot read (the USD file gone or damaged, Python not found): gear-comp wrote the
//! frames without them and ended with exit code 0, and a DiskCache below kept that image under the
//! key of the right one. Now the render stops and nothing is written; `--no-strict` renders anyway,
//! and the cache keeps nothing. Engine with a graphics card; skipped without one.

use adam_engine::geo3d::ReadGeoParams;
use adam_engine::{CameraParams, CausticsParams, ConstantParams, Graph, NodeKind, TextureParams};
use adam_render::farm::{EXIT_MISSING, EXIT_OK};

fn write(path: String) -> NodeKind {
    NodeKind::Write {
        path,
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
        custom_first: 1,
        custom_last: 1,
        skip_existing: false,
        keep_source: false,
    }
}

#[test]
fn models_that_cannot_be_read_stop_the_render() {
    let dir = std::env::temp_dir().join(format!("adam_geo_missing_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // (this test binary's own folder: the user's cache is never touched)
    std::env::set_var("GEAR_COMP_NODE_CACHE", dir.join("nodes"));
    let Ok((_e, _, _)) = adam_render::headless_engine(64) else { return };
    let d = dir.to_string_lossy().replace('\\', "/");
    // there, and not a USD scene (nor is there anything to read it with where Python is not found)
    std::fs::write(dir.join("damaged.usda"), "not a scene").unwrap();
    image::RgbImage::from_pixel(8, 8, image::Rgb([90, 90, 90])).save(dir.join("map.png")).unwrap();

    let mut g = Graph::default();
    let at = [0.0, 0.0];
    let plate = g.add("Plate", NodeKind::Constant(Box::new(ConstantParams { width: 32, height: 16, color: [0.2, 0.4, 0.6, 1.0] })), vec![], at);
    let cam = g.add("Cam", NodeKind::Camera(Box::new(CameraParams { translate: [0.0, 0.0, 3.0], ..Default::default() })), vec![], at);
    // a Render3D of one ReadGeo, over the plate
    let model = |g: &mut Graph, name: &str, gp: ReadGeoParams, disabled: bool| {
        let geo = g.add(name, NodeKind::ReadGeo(Box::new(gp)), vec![], at);
        g.get_mut(geo).unwrap().disabled = disabled;
        let scene = g.add(&format!("Scene{name}"), NodeKind::Scene, vec![Some(geo)], at);
        g.add(&format!("Render{name}"), NodeKind::Render3D(Box::default()), vec![Some(plate), Some(scene), Some(cam)], at)
    };
    let file = |f: &str| ReadGeoParams { file: format!("{d}/{f}"), ..Default::default() };
    let gone = model(&mut g, "Gone", file("gone.usd"), false);
    let damaged = model(&mut g, "Damaged", file("damaged.usda"), false);
    let animated = model(&mut g, "Animated", ReadGeoParams { animated: true, ..file("gone.usd") }, false);
    let later = g.add("Later", NodeKind::TimeOffset { offset: 1 }, vec![Some(animated)], at);
    let cache = g.add("Cache1", NodeKind::DiskCache(Box::default()), vec![Some(gone)], at);
    let cache_later = g.add("Cache2", NodeKind::DiskCache(Box::default()), vec![Some(later)], at);
    let tp = TextureParams { usd: format!("{d}/gone.usd"), selection: vec!["/car".into()], ..Default::default() };
    let texture = g.add("Texture1", NodeKind::Texture(Box::new(tp)), vec![Some(plate)], at);
    let map = g.add("Map", NodeKind::read(0, format!("{d}/map.png")), vec![], at);
    let caustics = g.add("Caustics1", NodeKind::Caustics(Box::new(CausticsParams::default())), vec![Some(plate), Some(map)], at);
    let bad = [
        ("OutGone", gone),
        ("OutDamaged", damaged),
        ("OutLater", later),
        ("OutCache", cache),
        ("OutCacheLater", cache_later),
        ("OutTexture", texture),
        ("OutCaustics", caustics),
    ];
    // not set up, or switched off: nothing is left out
    let nothing = model(&mut g, "Nothing", ReadGeoParams { prims: vec!["/-".into()], ..file("gone.usd") }, false);
    let off = model(&mut g, "Off", file("gone.usd"), true);
    let unset =
        g.add("Texture2", NodeKind::Texture(Box::new(TextureParams { usd: format!("{d}/gone.usd"), ..Default::default() })), vec![Some(plate)], at);
    let good = [("OutNothing", nothing), ("OutOff", off), ("OutUnset", unset)];
    for (name, n) in bad.iter().chain(&good) {
        g.add(*name, write(format!("{d}/{name}.####")), vec![Some(*n)], at);
    }
    let scene = dir.join("shot.gcomp");
    g.save(&scene).unwrap();
    let sc = scene.to_string_lossy().replace('\\', "/");
    let render = |extra: &[&str]| {
        let args: Vec<String> =
            [&["--scene", sc.as_str(), "--pool", "64", "--frames", "1"][..], extra].concat().into_iter().map(String::from).collect();
        adam_render::farm::run(&args)
    };
    let written = |name: &str| dir.join(format!("{name}.0001.exr")).is_file();
    let cached = || {
        let files = std::fs::read_dir(dir.join("nodes")).into_iter().flatten().flatten();
        files.filter(|e| e.path().extension().is_some_and(|x| x == adam_engine::node_cache::EXT)).count()
    };

    let strict: Vec<(&str, i32, bool)> = bad.iter().chain(&good).map(|(name, _)| (*name, render(&["--write", name]), written(name))).collect();
    let want: Vec<(&str, i32, bool)> =
        bad.iter().map(|(name, _)| (*name, EXIT_MISSING, false)).chain(good.iter().map(|(name, _)| (*name, EXIT_OK, true))).collect();
    assert_eq!(strict, want);
    for c in ["Cache1", "Cache2"] {
        assert_eq!(render(&["--precache", c]), EXIT_MISSING, "{c}");
    }
    assert_eq!(cached(), 0, "the image without its models was cached");

    // asked for anyway: written, still not cached
    assert_eq!(render(&["--no-strict"]), EXIT_OK);
    assert!(bad.iter().all(|(name, _)| written(name)));
    assert_eq!(cached(), 0, "the image without its models was cached");
    let _ = std::fs::remove_dir_all(&dir);
}
