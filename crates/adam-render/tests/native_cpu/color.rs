//! The colour nodes: the Grade's single sections (each with its settings moved, a mask), the
//! Grade (several sections, the detail, Black & White, the vignette), Saturation, HueShift,
//! Invert, Clamp, Chromatic, OCIO (a CDL, a 3D LUT file), Light Mix (half and float lights and
//! output), Relight (directional, point, spot, specular), the lobe nodes, the grain.
use super::{Cases, Fit, RGBA_F32};
use adam_engine::{
    CameraParams, ChromaticParams, ClampParams, ColorOp, ColorOpParams, DigitalFilmParams, GradeParams, HueShiftParams, InvertParams, LightEntry,
    LightMixParams, LightType, MixerMode, NodeKind, OcioInterp, OcioMode, OcioParams, RelightParams, SaturationLuma, SaturationParams,
};

/// Settings that move every section of the Grade away from its neutral values.
fn busy() -> GradeParams {
    let mut g = GradeParams {
        exposure: 0.4,
        exposure_rgb: [0.1, -0.2, 0.3],
        whites: 0.5,
        midtone: -0.3,
        shadows: 0.4,
        blacks: -0.2,
        contrast: 15.0,
        contrast_rgb: [3.0, -2.0, 1.0],
        temperature: 4800.0,
        tint: 0.3,
        hue: 20.0,
        saturation: 1.5,
        luminosity: 0.1,
        cb_master: 1.2,
        hdrb_master: 0.9,
        wheels_balance: 0.3,
        vibrance: 0.4,
        curve_pc: [0.3, -0.2, 0.2, -0.4],
        vig_amount: 0.6,
        vig_roundness: 0.4,
        vig_highlights: 0.3,
        vig_center: [0.45, 0.55],
        ..Default::default()
    };
    g.mixer[0] = [0.4, -0.3, 0.2];
    g.mixer[3] = [-0.5, 0.4, -0.1];
    g.mixer[5] = [0.2, 0.6, 0.3];
    g.cb = [[0.3, -0.2, 0.1], [-0.4, 0.2, 0.3], [0.5, 0.1, -0.3]];
    g.hdrb = [[-0.2, 0.4, 0.1], [0.3, -0.1, 0.2], [0.2, 0.3, -0.5]];
    g.wheels = [[40.0, 0.2, -0.1], [-30.0, -0.1, 0.05], [60.0, 0.3, 0.1], [10.0, 0.05, 0.02]];
    g
}

pub fn cases(c: &mut Cases) {
    let (rd, other) = (c.plate, c.other);
    let ops: &[ColorOp] = if c.full() {
        &ColorOp::ALL
    } else {
        &[ColorOp::Exposure, ColorOp::Tone, ColorOp::ColorMixer, ColorOp::ColorGrading, ColorOp::HdrBalance, ColorOp::Vignette]
    };
    for (k, &op) in ops.iter().enumerate() {
        let grade = GradeParams { mix: 0.85, ..busy() };
        let n = c.node(&format!("ColorOp{k}"), NodeKind::ColorOp(Box::new(ColorOpParams { op, grade })), &[rd, other]);
        c.check(&format!("{} (Color node)", op.name()), n, Fit::Exact);
    }
    // every section after a strong contrast: hues of near-grey colours (Fit::Hue)
    // (the perceptual Color Mixer, the default)
    let gr = c.node("CGrade1", NodeKind::ColorGrade(Box::new(busy())), &[rd]);
    c.check("ColorGrade", gr, Fit::Oklab);
    // the global HSL and the Color Mixer with the formulas of older scenes
    let classic = GradeParams { mixer_mode: MixerMode::Classic, mix: 0.85, ..busy() };
    let cm = c.node("ColorOpClassic", NodeKind::ColorOp(Box::new(ColorOpParams { op: ColorOp::ColorMixer, grade: classic.clone() })), &[rd, other]);
    c.check("Color Mixer, classic (Color node)", cm, Fit::Exact);
    let gc = c.node("CGrade5", NodeKind::ColorGrade(Box::new(GradeParams { mix: 1.0, ..classic })), &[rd]);
    c.check("ColorGrade, classic Color Mixer", gc, Fit::Hue);
    if c.full() {
        // without the operations on hues: the rest of the chain to the last bit
        let mut g = busy();
        (g.hue, g.saturation, g.luminosity, g.mixer, g.wheels) = (0.0, 0.0, 0.0, [[0.0; 3]; 8], [[0.0; 3]; 4]);
        let gn = c.node("CGrade2", NodeKind::ColorGrade(Box::new(g)), &[rd]);
        c.check("ColorGrade without hue operations", gn, Fit::Exact);
        // the detail against the blurs of the input, Black & White, a mask
        let g = GradeParams { detail: [0.4, -0.3, 0.5], bw: true, mask_invert: true, ..busy() };
        let gd = c.node("CGrade3", NodeKind::ColorGrade(Box::new(g)), &[rd, other]);
        c.check("ColorGrade detail, B&W, mask", gd, Fit::Hue);
        // the volumes, at both scales and with the small shapes alone
        for (k, volumes) in [[0.8, 0.6], [-0.5, 0.0]].into_iter().enumerate() {
            let g = GradeParams { volumes, volumes_size: [6.0, 40.0], ..Default::default() };
            let gv = c.node(&format!("CGradeVolumes{k}"), NodeKind::ColorGrade(Box::new(g)), &[rd]);
            c.check("ColorGrade volumes", gv, Fit::Exact);
        }
        // the highlights rounded
        let g = GradeParams { exposure: 2.5, rolloff: 0.9, rolloff_start: 0.3, ..Default::default() };
        let gh = c.node("CGradeRolloff", NodeKind::ColorGrade(Box::new(g)), &[rd]);
        c.check("ColorGrade highlight rolloff", gh, Fit::Exact);
        // the defaults: every section at its neutral value
        let g0 = c.node("CGrade4", NodeKind::ColorGrade(Box::default()), &[rd]);
        c.check("ColorGrade neutral", g0, Fit::Exact);
    }
    let sp = SaturationParams { saturation: 1.7, luma: SaturationLuma::Rec709, mix: 0.9, mask_invert: false };
    let sa = c.node("Saturation1", NodeKind::Saturation(Box::new(sp)), &[rd, other]);
    c.check("Saturation", sa, Fit::Exact);
    let hp = HueShiftParams { saturation: 1.4, hue_rotation: 35.0, brightness: 1.1, color_saturation: 0.7, unpremult: true, ..Default::default() };
    let hs = c.node("HueShift1", NodeKind::HueShift(Box::new(hp)), &[rd, other]);
    c.check("HueShift", hs, Fit::Exact);
    let ip = InvertParams { channels: [true, false, true, true], unpremult: true, mix: 0.8, mask_invert: true };
    let iv = c.node("Invert1", NodeKind::Invert(Box::new(ip)), &[rd, other]);
    c.check("Invert", iv, Fit::Exact);
    let cps: Vec<ClampParams> = {
        let base = ClampParams { minimum: [0.05, 0.2, 0.1, 0.6], maximum: [0.7, 0.75, 0.9, 0.95], mix: 0.9, ..Default::default() };
        let mut v = vec![ClampParams { unpremult: true, fringe: true, ..base.clone() }];
        if c.full() {
            v.push(ClampParams {
                min_clamp_to_enable: true,
                max_clamp_to_enable: true,
                min_clamp_to: [0.5; 4],
                max_clamp_to: [0.0; 4],
                ..base.clone()
            });
            v.push(ClampParams { maximum_enable: false, unpremult: true, invert_unpremult: true, mask_invert: true, ..base });
        }
        v
    };
    for (k, cp) in cps.into_iter().enumerate() {
        let cl = c.node(&format!("Clamp{k}"), NodeKind::Clamp(Box::new(cp)), &[rd, other]);
        c.check(&format!("Clamp {k}"), cl, Fit::Exact);
    }
    // branches not moved: a Transform (computed in Rust too) would bring its own 1/64 pixel
    // differences
    let chp = ChromaticParams { amount: 0.0, radial: 0.0, saturation: 0.7, mix: 0.9, ..Default::default() };
    let ch = c.node("Chromatic1", NodeKind::Chromatic(Box::new(chp)), &[rd, other]);
    c.check("Chromatic", ch, Fit::Exact);
    ocio(c);
    light(c);
    // the grain (its film chain through lavapipe in both renders): coarse (Gaussian terms over
    // windows of noise), and fine (white noise per pixel)
    let sizes: &[f32] = if c.full() { &[3.0, 1.0, 0.2] } else { &[3.0] };
    for (k, &size) in sizes.iter().enumerate() {
        let mut gp = DigitalFilmParams::grain_node();
        gp.grain.size = size;
        let gn = c.node(&format!("Grain{k}"), NodeKind::DigitalFilm(Box::new(gp)), &[rd]);
        c.check(&format!("Grain size {size}"), gn, Fit::Exact);
    }
    // a grain wider than the direct window (a 1 mm format: a few µm a pixel): on a lattice
    let mut gp = DigitalFilmParams::grain_node();
    gp.grain.model = 1;
    gp.grain.size = 3.0;
    gp.grain.format = "custom".into();
    gp.grain.custom_mm = 1.0;
    let gn = c.node("GrainLattice", NodeKind::DigitalFilm(Box::new(gp)), &[rd]);
    c.check("Grain on a lattice", gn, Fit::Exact);
}

/// A 3D LUT file of size n with cross-talk between the channels.
fn cube(path: &std::path::Path, n: usize) {
    let mut t = format!(
        "LUT_3D_SIZE {n}
"
    );
    let k = (n - 1) as f32;
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let (r, g, b) = (r as f32 / k, g as f32 / k, b as f32 / k);
                let o = [0.8 * r + 0.2 * g * g, 0.7 * g + 0.2 * b + 0.1 * r * b, b * b * 0.6 + 0.3 * r];
                t.push_str(&format!(
                    "{} {} {}
",
                    o[0], o[1], o[2]
                ));
            }
        }
    }
    std::fs::write(path, t).unwrap();
}

fn ocio(c: &mut Cases) {
    let (rd, other) = (c.plate, c.other);
    let cdl = OcioParams {
        mode: OcioMode::Cdl,
        slope: [1.1, 1.0, 0.9],
        offset: [0.01, 0.0, -0.02],
        power: [1.2, 0.9, 1.0],
        saturation: 0.8,
        ..Default::default()
    };
    let oc = c.node("OCIOCDL1", NodeKind::Ocio(Box::new(cdl)), &[rd]);
    c.check("OCIO CDL", oc, Fit::Exact);
    let path = c.dir().join("cross.cube");
    cube(&path, 9);
    let interps: &[OcioInterp] = if c.full() { &[OcioInterp::Tetrahedral, OcioInterp::Linear] } else { &[OcioInterp::Tetrahedral] };
    for (k, &interp) in interps.iter().enumerate() {
        let p = OcioParams { mode: OcioMode::File, file: path.to_string_lossy().into(), interp, mix: 0.8, ..Default::default() };
        let ol = c.node(&format!("OCIOFile{k}"), NodeKind::Ocio(Box::new(p)), &[rd, other]);
        c.check(&format!("OCIO 3D LUT {}", interp.name()), ol, Fit::Exact);
    }
}

fn light(c: &mut Cases) {
    let (rd, other) = (c.plate, c.other);
    // the plate's layers as lights: rgba (half) and rgba_f32 (float)
    let entry = |layer: &str, exposure_ev: f32, color: [f32; 3]| LightEntry { exposure_ev, color, ..LightEntry::new(layer) };
    let lp = LightMixParams {
        lights: vec![entry("rgba", 0.5, [1.0, 0.8, 0.6]), entry("rgba_f32", -0.7, [0.3, 0.9, 1.2])],
        all_passes: true,
        ..Default::default()
    };
    let lm = c.node("LightMix1", NodeKind::LightMix(Box::new(lp)), &[rd]);
    c.check("Light Mix", lm, Fit::Exact);
    c.check_layer("Light Mix", lm, RGBA_F32, Fit::Exact);
    // N: the float plate, P: the plate (half)
    let rl = |light: LightType| RelightParams {
        light,
        color: [1.0, 0.9, 0.7],
        exposure: 0.5,
        position: [0.3, 0.8, 1.5],
        falloff_ref: 1.0,
        cone: 60.0,
        softness: 20.0,
        wrap: 0.2,
        normal_layer: "rgba_f32".into(),
        position_layer: "rgba".into(),
        ..Default::default()
    };
    let mut rls = vec![("point", rl(LightType::Point), false)];
    if c.full() {
        rls.push((
            "directional, albedo, alone",
            RelightParams { albedo_layer: "rgba".into(), light_only: true, ..rl(LightType::Directional) },
            false,
        ));
        rls.push(("spot", RelightParams { cone: 120.0, softness: 50.0, azimuth: 180.0, elevation: -20.0, ..rl(LightType::Spot) }, false));
        let relief = |light| RelightParams { shape: 0.8, edges: 0.7, edge_light: 0.4, hollows: 0.9, hollow_size: 6.0, ..rl(light) };
        rls.push(("relief", RelightParams { add_light: false, from_camera: true, ..relief(LightType::Directional) }, true));
        rls.push(("relief, spot, light added", RelightParams { hollow_reach: 0.4, cone: 120.0, softness: 50.0, ..relief(LightType::Spot) }, true));
        rls.push(("specular", RelightParams { specular: 0.8, roughness: 1.0, ..rl(LightType::Point) }, true));
    }
    for (k, (name, p, cam)) in rls.into_iter().enumerate() {
        let inputs = if cam {
            vec![
                rd,
                c.node(&format!("RelightCam{k}"), NodeKind::Camera(Box::new(CameraParams { translate: [0.5, 0.4, 3.0], ..Default::default() })), &[]),
            ]
        } else {
            vec![rd]
        };
        let n = c.node(&format!("Relight{k}"), NodeKind::Relight(Box::new(p)), &inputs);
        c.check(&format!("Relight {name}"), n, Fit::Exact);
    }
    let ll = c.node("LobeLight1", NodeKind::LobeLight, &[rd, other, other]);
    c.check("Lobe light", ll, Fit::Exact);
    let lr = c.node("LobeRebuild1", NodeKind::LobeRebuild, &[rd, other]);
    c.check("Lobe rebuild", lr, Fit::Exact);
}
