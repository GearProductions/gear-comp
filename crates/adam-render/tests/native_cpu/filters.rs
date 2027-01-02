//! Filters and distortions: Erode (filters, erosion and dilation, the fast square), MaskEdge, Median, Bokeh
//! (depth slices, blades, large blurs through the reduced version, the depth edges), VectorBlur
//! (half and float vectors, a mask, the vectors output), STMap (float and half maps, filters),
//! LensDistortion (models, both directions), GridWarp (a warp over the input, a morph), Grid (over
//! the image, over the scene through a P pass), Retime (between two frames: motion, cross-fade).
use super::{Cases, Fit, RGBA_F32};
use adam_engine::{
    BokehParams, ErodeParams, GridParams, GridPoint, GridWarpParams, LensDistortionParams, MaskEdgeParams, MedianParams, NodeKind, RetimeParams,
    STMapParams, VectorBlurParams,
};

pub fn cases(c: &mut Cases) {
    let rd = c.plate;
    let mut erodes = vec![("box", "filter", 2.5, "alpha"), ("gaussian", "filter", -4.0, "rgba")];
    if c.full() {
        erodes.extend([
            ("triangle", "filter", 3.0, "rgb"),
            ("quadratic", "filter", -2.2, "rgba"),
            ("box", "fast", 3.0, "rgba"),
            ("box", "fast", -2.0, "alpha"),
        ]);
    }
    for (k, (filter, mode, size, channels)) in erodes.into_iter().enumerate() {
        let p = ErodeParams { mode: mode.into(), size, filter: filter.into(), channels: channels.into() };
        let n = c.node(&format!("Erode{k}"), NodeKind::Erode(Box::new(p)), &[c.other]);
        c.check(&format!("Erode {mode} {filter} {size} {channels}"), n, Fit::Exact);
    }
    for (k, size) in if c.full() { vec![12.0, 60.0] } else { vec![30.0] }.into_iter().enumerate() {
        let p = MaskEdgeParams { size, sharp: 4.0, mix: 0.9 };
        let n = c.node(&format!("MaskEdge{k}"), NodeKind::MaskEdge(Box::new(p)), &[rd, c.other]);
        c.check(&format!("MaskEdge {size}"), n, Fit::Exact);
    }
    let sizes: &[f32] = if c.full() { &[1.0, 2.0, 3.0] } else { &[3.0] };
    for (k, &size) in sizes.iter().enumerate() {
        let p = MedianParams { size, channels: [true, true, false, true], mix: 0.8, ..Default::default() };
        let specks = MedianParams { specks_only: true, speck_ratio: 1.5, speck_margin: 0.02, ..p.clone() };
        let n = c.node(&format!("Median{k}"), NodeKind::Median(Box::new(p)), &[rd, c.other]);
        c.check(&format!("Median {size}"), n, Fit::Exact);
        let n = c.node(&format!("MedianSpecks{k}"), NodeKind::Median(Box::new(specks)), &[rd, c.other]);
        c.check(&format!("Median specks {size}"), n, Fit::Exact);
    }
    bokeh_cases(c);
    vectorblur_cases(c);
    distort_cases(c);
    gridwarp_cases(c);
    grid_cases(c);
    retime_cases(c);
}

/// Bokeh: a depth image (R: a ramp from near to far, a near box and a far box), read as the depth
/// layer `rgba` (half) or `rgba_f32` (float).
pub fn bokeh_cases(c: &mut Cases) {
    let (w, h) = c.size;
    let depth = c.image("Depth", w, h, |x, y| {
        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
        let d = if (0.2..0.35).contains(&fx) && (0.3..0.7).contains(&fy) {
            70.0
        } else if (0.6..0.8).contains(&fx) && (0.2..0.5).contains(&fy) {
            400.0
        } else {
            60.0 + 240.0 * fx
        };
        [d, 0.0, 0.0, 1.0]
    });
    let base = BokehParams { depth_layer: "rgba".into(), focal_plane: 120.0, focus_region: 10.0, multiplier: 24.0, ..Default::default() };
    let mut cases = vec![
        ("circular", base.clone()),
        ("blades, float depth", BokehParams { depth_layer: RGBA_F32.into(), kernel: "blades".into(), rotation: 20.0, softness: 0.0, ..base.clone() }),
    ];
    if c.full() {
        cases.extend([
            ("large", BokehParams { multiplier: 150.0, slices: 6, ..base.clone() }),
            ("real lens", BokehParams { real_lens: true, focal_length: 50.0, fstop: 2.8, ..base.clone() }),
            ("blades curved", BokehParams { kernel: "blades".into(), blades: 7.0, curvature: 0.6, aspect: 1.4, ..base.clone() }),
            (
                "inverse, quadratic, front",
                BokehParams { depth_style: "inverse".into(), falloff: "quadratic".into(), focus_output: "front".into(), ..base.clone() },
            ),
            ("focal", BokehParams { output: "focal".into(), ..base.clone() }),
            ("shape", BokehParams { output: "shape".into(), kernel: "blades".into(), ..base.clone() }),
            ("matte", BokehParams { output: "matte".into(), ..base.clone() }),
            ("no depth", BokehParams { depth_layer: "none".into(), no_depth_far: true, ..base.clone() }),
        ]);
    }
    for (k, (name, p)) in cases.into_iter().enumerate() {
        let n = c.node(&format!("Bokeh{k}"), NodeKind::Bokeh(Box::new(p)), &[c.plate, depth]);
        c.check(&format!("Bokeh {name}"), n, Fit::Exact);
    }
}

/// VectorBlur: vectors (R, G) swirling up to 14 pixels, still in a band, read from `rgba` (half)
/// or `rgba_f32` (float).
pub fn vectorblur_cases(c: &mut Cases) {
    let (w, h) = c.size;
    let vecs = c.image("Vectors", w, h, |x, y| {
        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
        if (0.45..0.55).contains(&fx) {
            return [0.0, 0.0, 0.0, 1.0];
        }
        [14.0 * (fy * 6.0).sin(), 9.0 * (fx * 5.0).cos(), 0.0, 1.0]
    });
    let base = VectorBlurParams { layer: "rgba".into(), ..Default::default() };
    let mut cases = vec![("half", base.clone(), false), ("float, mask", VectorBlurParams { layer: RGBA_F32.into(), mix: 0.8, ..base.clone() }, true)];
    if c.full() {
        cases.extend([
            ("vectors", VectorBlurParams { output: "vectors".into(), ..base.clone() }, false),
            (
                "reverse, offset, gaussian",
                VectorBlurParams { reverse: true, shutter_offset: 0.0, profile: "gaussian".into(), samples: 9, ..base.clone() },
                false,
            ),
            ("capped", VectorBlurParams { amount: 2.5, max_blur: 20.0, y_up: false, ..base.clone() }, false),
        ]);
    }
    for (k, (name, p, mask)) in cases.into_iter().enumerate() {
        let inputs: Vec<usize> = if mask { vec![c.plate, vecs, c.other] } else { vec![c.plate, vecs] };
        let n = c.node(&format!("VectorBlur{k}"), NodeKind::VectorBlur(Box::new(p)), &inputs);
        c.check(&format!("VectorBlur {name}"), n, Fit::Exact);
    }
}

/// STMap (a map that waves the plate, larger than it on the right) and LensDistortion.
pub fn distort_cases(c: &mut Cases) {
    let (w, h) = c.size;
    let map = c.image("STMap", w, h, |x, y| {
        let (u, v) = ((x as f32 + 0.5) / w as f32, 1.0 - (y as f32 + 0.5) / h as f32);
        [u * 1.1 - 0.03 + 0.02 * (y as f32 / 30.0).sin(), v + 0.015 * (x as f32 / 40.0).cos(), 0.0, 1.0]
    });
    let mut maps = vec![
        ("float", STMapParams::default()),
        ("half, Impulse, mask", STMapParams { layer: "rgba".into(), filter: "Impulse".into(), mix: 0.7, ..Default::default() }),
    ];
    if c.full() {
        for f in ["Lanczos6", "Mitchell", "Sinc4"] {
            maps.push((f, STMapParams { filter: f.into(), ..Default::default() }));
        }
    }
    for (k, (name, p)) in maps.into_iter().enumerate() {
        let n = c.node(&format!("STMap{k}"), NodeKind::STMap(Box::new(p)), &[c.plate, map, c.other]);
        c.check(&format!("STMap {name}"), n, Fit::Exact);
    }
    let brown = LensDistortionParams { k: [-0.12, 0.03, 0.0, 0.0], p: [0.004, -0.002], center: [12.0, -5.0], ..Default::default() };
    let division = LensDistortionParams { model: "division".into(), k: [-0.08, 0.0, 0.0, 0.0], ..Default::default() };
    let mut lenses = vec![
        ("brown undistort", brown.clone()),
        (
            "division distort, Lanczos4",
            LensDistortionParams { direction: "distort".into(), filter: "Lanczos4".into(), scale: 1.1, ..division.clone() },
        ),
    ];
    if c.full() {
        // (the inverse directions and the fisheye model run through lavapipe: distort::lens_accepts)
        lenses.extend([
            ("brown distort", LensDistortionParams { direction: "distort".into(), mix: 0.6, ..brown.clone() }),
            ("division undistort", LensDistortionParams { norm: "width".into(), ..division.clone() }),
            ("fisheye", LensDistortionParams { model: "fisheye".into(), k: [0.05, -0.01, 0.0, 0.0], ..Default::default() }),
        ]);
    }
    for (k, (name, p)) in lenses.into_iter().enumerate() {
        let n = c.node(&format!("Lens{k}"), NodeKind::LensDistortion(Box::new(p)), &[c.plate, c.other]);
        c.check(&format!("LensDistortion {name}"), n, Fit::Exact);
    }
}

/// GridWarp: the regular 5 × 5 grid as source, its inner points moved as destination.
pub fn gridwarp_cases(c: &mut Cases) {
    let (w, h) = (c.size.0 as f32, c.size.1 as f32);
    let n = 5;
    let grid = |shift: f32| -> Vec<GridPoint> {
        let (cw, ch) = (w / (n - 1) as f32, h / (n - 1) as f32);
        let mut g = Vec::new();
        for r in 0..n {
            for col in 0..n {
                let inner = r > 0 && r < n - 1 && col > 0 && col < n - 1;
                let d =
                    if inner { [shift * ((r * 7 + col * 3) % 5) as f32 - 2.0 * shift, shift * ((r * 3 + col) % 3) as f32 - shift] } else { [0.0; 2] };
                g.push(GridPoint {
                    pos: [col as f32 * cw + d[0], r as f32 * ch + d[1]],
                    tan: [[0.0, ch / 3.0], [0.0, -ch / 3.0], [cw / 3.0, 0.0], [-cw / 3.0, 0.0]],
                });
            }
        }
        g
    };
    let base = GridWarpParams { divisions: n as u32, src: grid(0.0), dst: grid(9.0), ..Default::default() };
    let mut cases = vec![("warp", base.clone())];
    if c.full() {
        cases.push(("morph", GridWarpParams { output: 4, warp: 0.5, morph_mix: 0.4, background_mix: 0.2, ..base.clone() }));
        cases.push(("Impulse, on black", GridWarpParams { filter: "Impulse".into(), background: 0, mix: 0.7, ..base.clone() }));
    }
    for (k, (name, p)) in cases.into_iter().enumerate() {
        let nd = c.node(&format!("GridWarp{k}"), NodeKind::GridWarp(Box::new(p)), &[c.plate, c.other]);
        c.check(&format!("GridWarp {name}"), nd, Fit::Exact);
    }
}

/// Grid: over the image (a gradient, a mask), over a tilted ground whose P pass is the input itself (float and half).
pub fn grid_cases(c: &mut Cases) {
    let (w, h) = c.size;
    let pos = c.image("Pos", w, h, |x, y| {
        if y < h / 5 {
            return [0.0; 4];
        }
        let (fx, fy) = (x as f32 - w as f32 * 0.5, y as f32);
        [fx * (0.4 + fy * 0.004), 0.0, 900.0 - fy * 2.1, 1.0]
    });
    let base = GridParams { number: [12.0, 7.0], size: [2.5, 1.5], translate: [3.0, 1.0], ramp: 4, mix: 0.9, ..Default::default() };
    let scene = GridParams { source: 1, layer: RGBA_F32.into(), spacing: [40.0, 40.0, 25.0], rotate: 15.0, major_every: 4, ..Default::default() };
    let mut cases = vec![("image", base.clone(), vec![c.plate, c.other]), ("scene, float P", scene.clone(), vec![pos, c.other])];
    if c.full() {
        cases.extend([
            ("image, alpha only, premult", GridParams { output: 2, premult: 1, invert: true, ramp: 2, ..base.clone() }, vec![c.plate]),
            (
                "scene, half P, xyz",
                GridParams { layer: "rgba".into(), plane: 3, width_px: false, line_width: 3.0, ..scene.clone() },
                vec![pos, c.other],
            ),
            ("scene, replace", GridParams { replace: true, plane: 1, output: 1, ..scene.clone() }, vec![pos, c.other]),
        ]);
    }
    for (k, (name, p, inputs)) in cases.into_iter().enumerate() {
        let n = c.node(&format!("Grid{k}"), NodeKind::Grid(Box::new(p)), &inputs);
        c.check(&format!("Grid {name}"), n, Fit::Exact);
    }
}

/// Retime half-way between two frames of a still (its flow is the analysis' own: about 0).
pub fn retime_cases(c: &mut Cases) {
    let mut cases = vec![("motion", RetimeParams { timing: "frame".into(), input_frame: 1.5, ..Default::default() })];
    if c.full() {
        cases.push((
            "blend, Lanczos6",
            RetimeParams { timing: "frame".into(), input_frame: 1.3, method: "blend".into(), filter: "Lanczos6".into(), ..Default::default() },
        ));
        cases.push(("motion, Impulse", RetimeParams { timing: "frame".into(), input_frame: 1.7, filter: "Impulse".into(), ..Default::default() }));
    }
    for (k, (name, p)) in cases.into_iter().enumerate() {
        let n = c.node(&format!("Retime{k}"), NodeKind::Retime(Box::new(p)), &[c.plate]);
        c.check(&format!("Retime {name}"), n, Fit::Exact);
    }
}
