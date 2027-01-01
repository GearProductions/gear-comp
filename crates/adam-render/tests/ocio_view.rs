use adam_engine::{ocio_node, ConstantParams, NodeKind, OcioMode, OcioParams};

#[test]
fn studio_aces_21_display_alias_reaches_the_write() -> anyhow::Result<()> {
    let config = "ocio://studio-config-v5.0.0_aces-v2.1_ocio-v2.6";
    let viewer = adam_ocio::open_default(Some(config))?;
    let view = "ACES 2.0 - SDR 100 nits (Rec.709)";
    let mut pixel = [0.4, 0.5, 0.6, 1.0];
    adam_ocio::transform_colorspace(config, "Apple Log 2", "ACEScg", &mut pixel)?;
    let mut preview = pixel;
    viewer.apply("sRGB - Display", view, &mut preview)?;
    assert!(preview[0] > 0.0 && preview[0] < preview[1] && preview[1] < preview[2] && preview[2] < 1.0);
    let file = std::env::temp_dir().join(format!("adam-studio-view-{}.png", std::process::id()));
    let stats = adam_render::finish_write(
        &file.to_string_lossy(),
        "png8",
        "srgb_display",
        view,
        Some(config),
        1,
        1,
        1,
        pixel.to_vec(),
        0.0,
        0.0,
        std::time::Instant::now(),
        &Default::default(),
    )?;
    let image = image::open(&stats.path)?.to_rgba8();
    assert_eq!(image.get_pixel(0, 0).0, preview.map(|v| (v * 255.0).round() as u8));
    std::fs::remove_file(stats.path)?;
    Ok(())
}

#[test]
fn write_follows_viewer_with_a_view_alias_and_look() -> anyhow::Result<()> {
    let dir = std::env::temp_dir().join(format!("adam-ocio-view-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let config = dir.join("config.ocio");
    std::fs::write(
        &config,
        r#"
ocio_profile_version: 2.6
search_path: luts
roles: {scene_linear: lin}
colorspaces: [!<ColorSpace> {name: lin}]
named_transforms:
  - !<NamedTransform> {name: lift, aliases: [plus], transform: !<MatrixTransform> {offset: [0.125, 0, 0, 0]}}
looks:
  - !<Look> {name: green, process_space: lin, transform: !<MatrixTransform> {offset: [0, 0.25, 0, 0]}}
displays:
  screen:
    - !<View> {name: plain, colorspace: lin}
    - !<View> {name: graded, aliases: [preview], colorspace: lin, looks: green}
"#,
    )?;
    let viewer = adam_ocio::OcioDisplay::open(&config)?;
    let mut pixel = [0.25, 0.25, 0.75, 1.0];
    viewer.apply("screen", "preview", &mut pixel)?;
    assert_eq!(pixel, [0.25, 0.5, 0.75, 1.0]);
    let cube = viewer.bake("screen", "preview", 3)?;
    assert_eq!(cube.data[1], adam_ocio::SHAPER_LO.exp2() + 0.25);

    adam_ocio::set_process_config(viewer.path.clone()).unwrap();
    // Both the transform and its cache key must follow the config's search path.
    std::fs::create_dir(dir.join("luts"))?;
    let file = dir.join("luts/flat.cube");
    let lut = OcioParams { mode: OcioMode::File, file: "flat.cube".into(), ..Default::default() };
    for level in [1.0, 0.5] {
        std::fs::write(&file, format!("LUT_1D_SIZE 2\n{level} {level} {level}\n{level} {level} {level}\n"))?;
        let prepared = ocio_node::prepare(&lut);
        let plan = &prepared.as_ref().as_ref().unwrap().plan;
        assert_eq!(plan.apply([0.0; 3]), [level; 3]);
    }

    let (mut engine, _, _) = adam_render::headless_engine(256)?;
    engine.viewer_ocio = Some(("screen".into(), "preview".into()));
    let source = ConstantParams { width: 16, height: 16, color: [0.125, 0.25, 0.75, 1.0] };
    let input = engine.graph.add("Input", NodeKind::Constant(Box::new(source)), vec![], [0.0; 2]);
    let lift = OcioParams { src: "plus".into(), dst: "lin".into(), ..Default::default() };
    let node = engine.graph.add("Lift", NodeKind::Ocio(Box::new(lift)), vec![Some(input), None], [0.0; 2]);
    let mut write = adam_render::catalog::builtin(&engine).into_iter().find(|(name, _)| *name == "Write").unwrap().1;
    let NodeKind::Write { path, follow_viewer, format, .. } = &mut write else { unreachable!() };
    *path = dir.join("output.png").to_string_lossy().into_owned();
    *follow_viewer = true;
    *format = "png8".into();
    let output = engine.graph.add("Write", write, vec![Some(node)], [0.0; 2]);
    engine.graph.rehash(&engine.sources);
    let stats = adam_render::render_write(&mut engine, output, None, 1)?;
    let image = image::open(stats.path)?.to_rgba8();
    assert_eq!(image.dimensions(), (16, 16));
    assert!(image.pixels().all(|p| p.0 == [64, 128, 191, 255]));
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
