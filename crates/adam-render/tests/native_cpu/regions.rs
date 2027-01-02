//! A cold cache on both sides: no whole tile from the reference can serve a small read.
use super::{other, plate, Cases, Fit};
use adam_engine::{NodeKind::*, *};

fn compare(e: &mut Engine, n: usize, layer: &str, name: &str) {
    let (w, h) = e.graph.size(n, &e.sources);
    let (w, h) = (w as i32, h as i32);
    assert!(w > 0 && h > 0);
    e.clear_cache();
    e.whole_tiles = true;
    let (_, _, want, holes) = e.read_pixels_with(n, layer, [0, 0, w, h], false);
    assert_eq!(holes, 0, "{name}");
    // TemporalSmooth also holds a whole frame in RAM.
    if matches!(e.graph.get(n).unwrap().kind, TemporalSmooth(_)) {
        assert_eq!(e.temporal_smooth_used(n).unwrap().0, 3);
        e.clear_memory();
    } else {
        e.clear_cache();
    }
    e.whole_tiles = false;
    // Uneven strips cut through tile interiors and across their boundaries.
    for y in (0..h).step_by(113) {
        for x in (0..w).step_by(137) {
            let (cols, _, got, holes) = e.read_pixels_with(n, layer, [x, y, x + 137, y + 113], false);
            assert_eq!(holes, 0, "{name} at {x},{y}");
            for (i, p) in got.iter().enumerate() {
                let (u, v) = (x + i as i32 % cols, y + i as i32 / cols);
                assert_eq!(*p, want[(v * w + u) as usize], "{name} at {u},{v}");
            }
        }
    }
    assert!(e.gpu_errors().is_empty(), "{name}: {:?}", e.gpu_errors());
    assert!(e.frame_errors.is_empty(), "{name}: {:?}", e.frame_errors);
}

fn more(c: &mut Cases) {
    let (a, b) = (c.plate, c.other);
    let mut pin = CornerPinParams::default();
    pin.init(700, 390);
    pin.to[0] = [23., 12.];
    let mut track = Track::default();
    for (f, x) in [(1, 125.), (2, 146.)] {
        track.samples.insert(f, TrackSample { pos: [x, 83.], ..Default::default() });
    }
    let mut planar = PlanarParams { mode: "matchmove".into(), base: 1, reference_frame: 1, ..Default::default() };
    planar.init(700, 390);
    let mut sample = PlanarSample::default();
    sample.h[2] = 17.;
    planar.samples.insert(1, PlanarSample::default());
    planar.samples.insert(2, sample);
    let probe = "// @input A
// @reach 7
// @probe refpx = A at (639, 51)
fn kernel(p: vec2<i32>) -> vec4<f32> { return (A(p + vec2<i32>(-7, 5)) + P.refpx) * 0.5; }";
    let write: NodeKind = serde_json::from_value(serde_json::json!({"Write":{"path":"","format":"exr16","display":"","view":""}})).unwrap();
    // External results are absent: exercise their live input. Unknown routes a newer scene's image.
    for kind in [
        Remove(Box::default()),
        Noise(Box::default()),
        Chromatic(Box::new(ChromaticParams { amount: 1.4, radial: 0.3, softness: 3., ..Default::default() })),
        TimeOffset { offset: 1 },
        Flare(Box::new(FlareParams { hotspot: [200., 130.], star_model: 1, ..Default::default() })),
        Reformat(Box::new(ReformatParams { width: 351, height: 193, ..Default::default() })),
        CropFactor(Box::new(CropFactorParams { rotate: 7., ..Default::default() })),
        PhysicalFlare(Box::default()),
        Bokeh(Box::new(BokehParams { edge_fix: 0., no_depth_far: true, multiplier: 30., ..Default::default() })),
        Kernel(Box::new(KernelParams::with_source(probe))),
        Workflow(Box::default()),
        Tracker(Box::new(TrackerParams { mode: "matchmove".into(), reference_frame: 1, tracks: vec![track], ..Default::default() })),
        CornerPin(Box::new(pin)),
        PlanarTracker(Box::new(planar)),
        CameraTracker(Box::default()),
        ReadGeo(Box::default()),
        Dot,
        write,
        Switch(Box::default()),
        FrameHold(Box::default()),
        FrameRange(Box::default()),
        AiCryptomatte(Box::default()),
        Unknown { kind: "Future".into(), ron: "Future".into(), inputs: 1 },
        Text(Box::default()),
        DiskCache(Box::new(DiskCacheParams { bypass: true, ..Default::default() })),
        JoinViews(Box::default()),
        OneView(Box::default()),
        ShuffleViews(Box::default()),
        Measure(Box::new(MeasureParams { mode: "region".into(), area: [240., 100., 274., 158.], ..Default::default() })),
    ] {
        let label = kind.label();
        let n = c.node(label, kind, &[a]);
        c.check(label, n, Fit::Exact);
    }
    let moving = c.node("Moving", Noise(Box::new(NoiseParams { movement: [100., -60.], ..Default::default() })), &[a]);
    let smooth = TemporalSmooth(Box::new(TemporalSmoothParams { radius: 1, softness: 5., detail: 192, ..Default::default() }));
    let n = c.node("Smooth", smooth, &[moving]);
    c.check("TemporalSmooth", n, Fit::Exact);
    let vectors = c.node("Motion", VectorGenerator(Box::default()), &[moving]);
    c.check_layer("VectorGenerator", vectors, "forward", Fit::Exact);
    for kind in [
        AddMix(Box::default()),
        ZMerge(Box::new(ZMergeParams { depth_a: RGBA_F32.into(), depth_b: RGBA_F32.into(), softness: 0.2, ..Default::default() })),
        Decal(Box::new(DecalParams { p_layer: RGBA.into(), fitted: true, ..Default::default() })),
        Texture(Box::default()),
    ] {
        let label = kind.label();
        let n = c.node(label, kind, &[a, b]);
        c.check(label, n, Fit::Exact);
        if matches!(c.e.graph.get(n).unwrap().kind, ZMerge(_)) {
            c.check_layer("Nearest depth", n, RGBA_F32, Fit::Exact);
        }
    }
    // Do not scan or launch external plug-ins in the test.
    let ofx = c.node("OFX", Ofx(Box::default()), &[a]);
    c.e.graph.get_mut(ofx).unwrap().disabled = true;
    c.check("OFX bypass", ofx, Fit::Exact);
    let dot = c.node("Inside", Dot, &[a]);
    let group = c.e.graph.collapse_to_group(&[dot]).unwrap();
    c.check("Group with Input and Output", group, Fit::Exact);
    // Geometry nodes have no image of their own. Render them through a camera.
    let axis = c.node("Axis", Axis(Box::default()), &[]);
    let points =
        c.node("Points", PositionToPoints(Box::new(PositionToPointsParams { position: RGBA_F32.into(), step: 12, ..Default::default() })), &[a]);
    let dust = ScatterPointsParams { size: [2., 1., 1.], count: 128, point_size: 0.04, drift: 0.1, ..Default::default() };
    let scatter = c.node("Dust", ScatterPoints(Box::new(dust)), &[axis]);
    let scene = c.node("Scene", Scene, &[scatter, points]);
    let cam = c.node("Camera", Camera(Box::new(CameraParams { translate: [0., 0., 3.], ..Default::default() })), &[]);
    let r = c.node("Particles", Render3D(Box::default()), &[b, scene, cam]);
    c.check("Scatter Points", r, Fit::Exact);
}

#[test]
fn small_regions_match_whole_images() {
    let _guard = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Ok((mut e, _, _)) = adam_render::headless_engine_on(Some(512), Some("cpu")) else { return };
    let dir = std::env::temp_dir().join(format!("adam_regions_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let size = (700, 390);
    e.set_frame(2);
    let mut c = Cases { e: &mut e, plate: 0, other: 0, dir: dir.clone(), size, full: true, checks: vec![] };
    let rd = c.image("Plate", size.0, size.1, |x, y| plate(x, y, size.0, size.1));
    c.check("Read", rd, Fit::Exact);
    c.other = c.image("Other", size.0, size.1, |x, y| other(x, y, size.0, size.1));
    // A producer that can leave pixels undefined makes an understated reach visible.
    let adj = c.node("Exposure", PhotoAdjust(Box::new(PhotoAdjustParams { exposure: 0.35, ..Default::default() })), &[rd]);
    c.check("PhotoAdjust", adj, Fit::Exact);
    let blend = c.node("Blend", LayerBlend(Box::new(LayerBlendParams { opacity: 0.7, ..Default::default() })), &[adj, c.other]);
    c.check("LayerBlend", blend, Fit::Exact);
    let shift = "// @input A\n// @reach 3\nfn kernel(p: vec2<i32>) -> vec4<f32> { return A(p + vec2<i32>(3, -2)); }";
    c.plate = c.node("Shift", Kernel(Box::new(KernelParams::with_source(shift))), &[blend]);
    c.check("Shift", c.plate, Fit::Exact);
    super::basic::cases(&mut c);
    super::filters::cases(&mut c);
    super::color::cases(&mut c);
    super::render3d::cases(&mut c);
    super::mattes::cases(&mut c);
    // Only full mode has the camera decoder for the synthetic DNG.
    c.full = std::env::var("GEAR_COMP_TEST_NATIVE").as_deref() == Ok("full");
    super::effects::cases(&mut c);
    more(&mut c);
    let mut seen = std::collections::HashSet::new();
    for (name, _, n, layer) in c.checks {
        let kind = &c.e.graph.get(n).unwrap().kind;
        let extra = matches!(kind, Kernel(_) | Bokeh(_) | Render3D(_) | Relight(_) | ColorGrade(_) | ZMerge(_) | Noise(_) | Chromatic(_))
            || name.starts_with("Blur 3 ")
            || name.starts_with("Grain on a lattice")
            || name.starts_with("Digital Film halo");
        if !seen.insert(std::mem::discriminant(kind)) && !extra {
            continue;
        }
        eprintln!("{name}");
        if matches!(kind, Measure(_)) {
            c.e.whole_tiles = true;
            let expected = c.e.measure_now(n).unwrap().0;
            c.e.clear_cache();
            c.e.whole_tiles = false;
            assert_eq!(expected, c.e.measure_now(n).unwrap().0);
        }
        compare(c.e, n, &layer, &name);
    }
    // Eight 3D inputs render through Render3D, GroupInput and GroupOutput through Group.
    assert_eq!(seen.len(), 98 - 10 - usize::from(!c.full));
    let _ = std::fs::remove_dir_all(dir);
}
