//! An OpenFX plug-in that this computer lacks, on the farm: gear-comp wrote the frames without
//! the effect and ended with exit code 0, and a DiskCache below the node kept that image under the
//! key of the right one. Now the render stops and nothing is written; `--no-strict` renders
//! anyway, and the cache keeps nothing. Engine with a graphics card; skipped without one.

use adam_engine::{ConstantParams, NodeKind, OfxParams};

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
fn a_missing_plugin_stops_the_render_and_is_never_cached() {
    let dir = std::env::temp_dir().join(format!("adam_ofx_missing_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // (this test binary's own folder: the user's cache is never touched)
    std::env::set_var("GEAR_COMP_NODE_CACHE", dir.join("nodes"));
    let Ok((_e, _, _)) = adam_render::headless_engine(64) else { return };
    // no plug-in on this computer, whatever is installed on it
    adam_ofx::registry::set(Default::default());
    let d = dir.to_string_lossy().replace('\\', "/");
    let mut g = adam_engine::Graph::default();
    let c =
        g.add("Constant", NodeKind::Constant(Box::new(ConstantParams { width: 32, height: 16, color: [0.2, 0.4, 0.6, 1.0] })), vec![], [0.0, 0.0]);
    let params = OfxParams { plugin: "com.example.missing".into(), version: [1, 0], label: "Missing".into(), ..Default::default() };
    let o = g.add("Missing1", NodeKind::Ofx(Box::new(params)), vec![Some(c)], [0.0, 100.0]);
    // a node of an add-on that is not installed: the same
    let params = OfxParams { plugin: "example.missing/node".into(), version: [1, 0], label: "Missing".into(), ..Default::default() };
    let a = g.add("Missing2", NodeKind::Addon(Box::new(params)), vec![Some(c)], [200.0, 100.0]);
    g.add("OutAddon", write(format!("{d}/addon.####")), vec![Some(a)], [200.0, 300.0]);
    let k = g.add("Cache1", NodeKind::DiskCache(Box::default()), vec![Some(o)], [0.0, 200.0]);
    g.add("Out", write(format!("{d}/out.####")), vec![Some(o)], [0.0, 300.0]);
    g.add("OutCached", write(format!("{d}/cached.####")), vec![Some(k)], [100.0, 300.0]);
    let render = |g: &adam_engine::Graph, extra: &[&str]| {
        let scene = dir.join("shot.adam");
        g.save(&scene).unwrap();
        let sc = scene.to_string_lossy().replace('\\', "/");
        let args: Vec<String> =
            [&["--scene", sc.as_str(), "--pool", "64", "--frames", "1"][..], extra].concat().into_iter().map(String::from).collect();
        adam_render::farm::run(&args)
    };
    let cached = || {
        std::fs::read_dir(dir.join("nodes"))
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == adam_engine::node_cache::EXT))
            .count()
    };
    let (out, out_cached, out_addon) = (dir.join("out.0001.exr"), dir.join("cached.0001.exr"), dir.join("addon.0001.exr"));

    for name in ["Out", "OutCached", "OutAddon"] {
        assert_eq!(render(&g, &["--write", name]), adam_render::farm::EXIT_RENDER, "{name}");
    }
    assert!(!out.exists() && !out_cached.exists() && !out_addon.exists(), "a frame without the effect was written");
    assert_eq!(render(&g, &["--precache", "Cache1"]), adam_render::farm::EXIT_RENDER);
    assert_eq!(cached(), 0, "the image without the effect was cached");

    // asked for anyway: written, still not cached
    assert_eq!(render(&g, &["--no-strict"]), adam_render::farm::EXIT_OK);
    assert!(out.is_file() && out_cached.is_file() && out_addon.is_file());
    assert_eq!(cached(), 0, "the image without the effect was cached");

    // a disabled node asks nothing of its plug-in
    std::fs::remove_file(&out_cached).unwrap();
    g.get_mut(o).unwrap().disabled = true;
    assert_eq!(render(&g, &["--write", "OutCached"]), adam_render::farm::EXIT_OK);
    assert!(out_cached.is_file());
    assert_eq!(cached(), 1);
    std::fs::remove_dir_all(&dir).ok();
}
