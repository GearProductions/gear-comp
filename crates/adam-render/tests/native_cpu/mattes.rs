//! Mattes, keys and channels: Crop (hard and soft box, reformat), Constant, the Shuffle of a float
//! layer, Roto (curved, subtracted, feathered shapes; combined with a connected mask), RotoPaint
//! (brush, clone, eraser), the Mask node (shapes and strokes, its outputs), a mask's channel,
//! the classic Shuffle (half and float), Merge's other layers, Dissolve, Keyer, Chroma Keyer,
//! Ramp (linear, radial, free form), Ramp_P, DataMask (sphere, cube, gradient, a mask, the
//! filter), Cryptomatte (a selection, paint strokes, the preview) and Matte (a stored matte refined
//! by its colour maps, strokes, decontamination).
use super::{Cases, Fit, RGBA_F32};
use adam_engine::{
    ChromaKeyParams, ConstantParams, CropParams, DataMaskParams, DataShape, DissolveParams, EdgeMaps, FreeMode, HardShuffleParams, KeyerParams,
    Lifetime, MaskChannel, MaskParams, MatteObject, MatteParams, MatteStroke, NodeKind, PaintStroke, PaintTool, RampInterp, RampPParams, RampParams,
    RampPoint, RampShape, RotoPoint, RotoShape, Stroke,
};

/// A Read of a float EXR of the plate's size: layers (name, "" for rgba) of `f(x, y)` (y down),
/// with text attributes (a Cryptomatte manifest).
fn exr(c: &mut Cases, name: &str, layers: &[(&str, &dyn Fn(usize, usize) -> [f32; 4])], attrs: &[(&str, String)]) -> usize {
    use exr::prelude::*;
    let (w, h) = c.size;
    let mut chans = Vec::new();
    for (layer, f) in layers {
        let mut planes = vec![vec![0f32; w * h]; 4];
        for y in 0..h {
            for x in 0..w {
                let v = f(x, y);
                for k in 0..4 {
                    planes[k][y * w + x] = v[k];
                }
            }
        }
        // an Auto Cryptomatte's edge colours are half, as Gear Comp writes them (an image layer)
        let half = layer.ends_with("edge0") || layer.ends_with("edge1");
        for (k, plane) in planes.into_iter().enumerate() {
            let ch = ["R", "G", "B", "A"][k];
            let n = if layer.is_empty() { ch.to_string() } else { format!("{layer}.{ch}") };
            let data = if half { FlatSamples::F16(plane.into_iter().map(f16::from_f32).collect()) } else { FlatSamples::F32(plane) };
            chans.push(AnyChannel::new(n.as_str(), data));
        }
    }
    let mut layer = Layer::new((w, h), LayerAttributes::default(), Encoding::FAST_LOSSLESS, AnyChannels::sort(SmallVec::from_vec(chans)));
    for (k, v) in attrs {
        layer.attributes.other.insert(Text::from(*k), AttributeValue::Text(Text::from(v.as_str())));
    }
    let path = c.dir.join(format!("{name}.exr"));
    Image::from_layer(layer).write().to_file(&path).unwrap();
    let (src, keep) = c.e.read_file_as(&path, false).unwrap();
    c.e.graph.add(name, NodeKind::read(src, keep), vec![], [0.0, 0.0])
}

fn pt(x: f32, y: f32, tin: [f32; 2], tout: [f32; 2], feather: [f32; 2]) -> RotoPoint {
    RotoPoint { p: [x, y], tin, tout, feather, tension: 0.0 }
}

/// A stroke across the image (positions as fractions of its size).
fn stroke(c: &Cases, add: bool, radius: f32, hardness: f32, pts: &[[f32; 2]]) -> Stroke {
    let (w, h) = (c.size.0 as f32, c.size.1 as f32);
    Stroke { add, radius, hardness, opacity: 0.9, flow: 0.7, spacing: 0.25, points: pts.iter().map(|p| [p[0] * w, p[1] * h]).collect() }
}

/// The Roto shapes: a curved one, a subtracted one with a uniform feather, one with a feather
/// curve (positions as fractions of the image's size).
fn shapes(c: &Cases) -> Vec<RotoShape> {
    let (w, h) = (c.size.0 as f32, c.size.1 as f32);
    let s = w / 700.0;
    let curved = RotoShape {
        points: vec![
            pt(0.15 * w, 0.2 * h, [-30.0 * s, 10.0 * s], [30.0 * s, -10.0 * s], [0.0; 2]),
            pt(0.55 * w, 0.15 * h, [-20.0 * s, -15.0 * s], [20.0 * s, 15.0 * s], [0.0; 2]),
            pt(0.6 * w, 0.7 * h, [25.0 * s, -20.0 * s], [-25.0 * s, 20.0 * s], [0.0; 2]),
            pt(0.2 * w, 0.8 * h, [0.0; 2], [0.0; 2], [0.0; 2]),
        ],
        closed: true,
        opacity: 0.9,
        ..Default::default()
    };
    let cut = RotoShape {
        points: vec![
            pt(0.3 * w, 0.3 * h, [0.0; 2], [0.0; 2], [0.0; 2]),
            pt(0.5 * w, 0.35 * h, [0.0; 2], [0.0; 2], [0.0; 2]),
            pt(0.4 * w, 0.6 * h, [0.0; 2], [0.0; 2], [0.0; 2]),
        ],
        closed: true,
        feather: 12.0 * s,
        subtract: true,
        ..Default::default()
    };
    let feathered = RotoShape {
        points: vec![
            pt(0.65 * w, 0.25 * h, [0.0; 2], [0.0; 2], [-15.0 * s, -10.0 * s]),
            pt(0.9 * w, 0.4 * h, [-10.0 * s, -20.0 * s], [10.0 * s, 20.0 * s], [20.0 * s, 0.0]),
            pt(0.75 * w, 0.9 * h, [0.0; 2], [0.0; 2], [5.0 * s, 25.0 * s]),
        ],
        closed: true,
        ..Default::default()
    };
    vec![curved, cut, feathered]
}

pub fn cases(c: &mut Cases) {
    let rd = c.plate;
    let (w, h) = (c.size.0 as f32, c.size.1 as f32);
    // Crop: a hard box, a soft one reformatted
    let crops: &[(&str, f32, bool)] =
        if c.full() { &[("hard", 0.0, false), ("soft reformat", 14.0, true)] } else { &[("soft reformat", 14.0, true)] };
    for (k, &(name, softness, reformat)) in crops.iter().enumerate() {
        let cp = CropParams { area: Some([0.07 * w + 0.3, 0.1 * h, 0.86 * w + 0.7, 0.9 * h + 0.2]), softness, reformat };
        let n = c.node(&format!("Crop{k}"), NodeKind::Crop(Box::new(cp)), &[rd]);
        c.check(&format!("Crop {name}"), n, Fit::Exact);
    }
    let k = c.node(
        "Constant1",
        NodeKind::Constant(Box::new(ConstantParams { color: [0.2, 0.5, 0.9, 0.7], width: c.size.0 as u32, height: c.size.1 as u32 })),
        &[],
    );
    c.check("Constant", k, Fit::Exact);
    let sh = c.node("Shuffle1", NodeKind::Shuffle { layer: RGBA_F32.into() }, &[rd]);
    c.check("Shuffle float to half", sh, Fit::Exact);

    // Roto over the plate, alone, combined with a connected mask (add, subtract, intersect)
    let ro = c.node("Roto1", NodeKind::Roto { shapes: shapes(c), invert: false }, &[rd]);
    c.check("Roto", ro, Fit::Exact);
    let ri = c.node("Roto3", NodeKind::Roto { shapes: shapes(c), invert: true }, &[rd]);
    c.check("Roto inverted", ri, Fit::Exact);
    if c.full() {
        let ra = c.node("Roto2", NodeKind::Roto { shapes: shapes(c), invert: false }, &[]);
        c.check("Roto alone", ra, Fit::Exact);
    }
    let modes: &[f32] = if c.full() { &[0.0, 1.0, 2.0] } else { &[1.0] };
    for &mode in modes {
        let rm = c.node(&format!("Roto mask {mode}"), NodeKind::Roto { shapes: shapes(c)[..1].to_vec(), invert: false }, &[rd, c.other]);
        c.params(rm)[adam_engine::MASK_MODE] = mode;
        c.check(&format!("Roto with a mask, mode {mode}"), rm, Fit::Exact);
    }

    // RotoPaint: brush, clone, eraser
    let ps = |tool, s: Stroke, color, offset| PaintStroke { tool, stroke: s, color, offset, lifetime: Lifetime::All, effect: 0.0 };
    let strokes = vec![
        ps(PaintTool::Paint, stroke(c, true, 18.0, 0.4, &[[0.1, 0.3], [0.5, 0.35], [0.8, 0.7]]), [0.9, 0.2, 0.1, 1.0], [0.0; 2]),
        ps(PaintTool::Clone, stroke(c, true, 30.0, 0.8, &[[0.3, 0.8], [0.6, 0.2]]), [0.0; 4], [-60.0, 25.5]),
        ps(PaintTool::Reveal, stroke(c, true, 10.0, 0.0, &[[0.2, 0.2], [0.7, 0.75]]), [0.0; 4], [0.0; 2]),
    ];
    let sourced = c.node("CloneSource", NodeKind::RotoPaint { strokes: strokes.clone() }, &[rd, c.other]);
    c.check("RotoPaint clone source", sourced, Fit::Exact);
    let rp = c.node("RotoPaint1", NodeKind::RotoPaint { strokes }, &[rd]);
    c.check("RotoPaint", rp, Fit::Exact);
    // the retouching brushes: dodge, burn, blur, sharpen, smear (the last three read the image
    // the strokes before them left)
    let fx = |tool, s: Stroke, effect| PaintStroke { tool, stroke: s, color: [0.0; 4], offset: [0.0; 2], lifetime: Lifetime::All, effect };
    let strokes = vec![
        fx(PaintTool::Dodge, stroke(c, true, 22.0, 0.5, &[[0.1, 0.2], [0.6, 0.3]]), 1.5),
        fx(PaintTool::Burn, stroke(c, true, 16.0, 0.2, &[[0.2, 0.7], [0.7, 0.6]]), 0.0),
        fx(PaintTool::Blur, stroke(c, true, 26.0, 0.6, &[[0.3, 0.1], [0.4, 0.9]]), 5.0),
        fx(PaintTool::Sharpen, stroke(c, true, 20.0, 0.4, &[[0.8, 0.1], [0.5, 0.8]]), 3.0),
        fx(PaintTool::Smear, stroke(c, true, 18.0, 0.7, &[[0.1, 0.5], [0.9, 0.45]]), 12.0),
    ];
    let rx = c.node("RotoPaint2", NodeKind::RotoPaint { strokes }, &[rd]);
    c.check("RotoPaint retouching brushes", rx, Fit::Exact);

    // Mask: shapes and strokes, its outputs
    let outputs: &[(&str, bool)] = if c.full() { &[("mask", false), ("alpha", true), ("overlay", false)] } else { &[("alpha", true)] };
    for &(output, invert) in outputs {
        let mp = MaskParams {
            shapes: shapes(c)[..2].to_vec(),
            strokes: vec![stroke(c, true, 25.0, 0.5, &[[0.1, 0.1], [0.9, 0.5]]), stroke(c, false, 12.0, 0.9, &[[0.2, 0.6], [0.6, 0.3]])],
            invert,
            output: output.into(),
            ..Default::default()
        };
        let m = c.node(&format!("Mask {output}"), NodeKind::Mask(Box::new(mp)), &[rd]);
        c.check(&format!("Mask {output}"), m, Fit::Exact);
    }

    // a mask's channel (half luminance, a float channel), through a Dissolve's mask
    let chans: &[(&str, u8)] = if c.full() { &[("", 4), (RGBA_F32, 0), (RGBA_F32, 4)] } else { &[(RGBA_F32, 4)] };
    for &(layer, channel) in chans {
        let d = c.node(
            &format!("Dissolve {layer} {channel}"),
            NodeKind::Dissolve(Box::new(DissolveParams { which: 0.7, mask_invert: false })),
            &[rd, c.other, c.other],
        );
        c.e.graph.get_mut(d).unwrap().mask_ch = MaskChannel { layer: layer.into(), channel };
        c.check(&format!("Dissolve, mask channel {channel} of {layer:?}"), d, Fit::Exact);
    }
    if c.full() {
        let d = c.node("Dissolve inverted", NodeKind::Dissolve(Box::new(DissolveParams { which: 0.4, mask_invert: true })), &[rd, c.other, c.other]);
        c.check("Dissolve inverted mask", d, Fit::Exact);
    }

    // classic Shuffle: half rgba; a float layer from a float and a half one
    let hp = HardShuffleParams { in2: "rgba".into(), map1: [4, 1, -2, 7], ..Default::default() };
    if c.full() {
        let hs = c.node("HardShuffle1", NodeKind::HardShuffle(Box::new(hp)), &[rd, c.other]);
        c.check("classic Shuffle", hs, Fit::Exact);
    }
    let hp = HardShuffleParams { in1: RGBA_F32.into(), in2: "rgba".into(), out1: RGBA_F32.into(), map1: [1, 4, 2, -1], ..Default::default() };
    let hf = c.node("HardShuffle2", NodeKind::HardShuffle(Box::new(hp)), &[rd, c.other]);
    c.check_layer("classic Shuffle float", hf, RGBA_F32, Fit::Exact);

    // Merge's other layers (float), with a mask
    let merges: &[f32] = if c.full() { &[0.0, 3.0, 6.0, 18.0] } else { &[3.0] };
    for &mode in merges {
        let m = c.node(&format!("MergeLayer {mode}"), NodeKind::Merge, &[c.other, rd, c.other]);
        let p = c.params(m);
        p[0] = mode;
        p[1] = 0.8;
        p[adam_engine::MERGE_ALL_LAYERS] = 1.0;
        c.check_layer(&format!("Merge mode {mode}"), m, RGBA_F32, Fit::Exact);
    }

    // Keyer: luminance, saturation, a channel difference
    let ops: &[(u32, u32)] = if c.full() { &[(0, 0), (5, 1), (8, 2), (4, 0)] } else { &[(5, 1)] };
    for &(operation, output) in ops {
        let kp = KeyerParams { operation, range: [0.1, 0.3, 0.6, 0.9], output, mix: 0.8, ..Default::default() };
        let kn = c.node(&format!("Keyer {operation}"), NodeKind::Keyer(Box::new(kp)), &[c.other, rd]);
        c.check(&format!("Keyer operation {operation} output {output}"), kn, Fit::Exact);
    }

    // Chroma Keyer on a green screen: a subject, a soft edge, a spill
    let gs = c.image("GreenScreen", c.size.0, c.size.1, move |x, y| {
        let (u, v) = (x as f32 / w, y as f32 / h);
        let d = ((u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5) * 0.6).sqrt();
        let t = ((0.3 - d) / 0.05).clamp(0.0, 1.0);
        let subject = [0.6 + 0.3 * u, 0.4 + 0.2 * v, 0.3, 1.0];
        let screen = [0.1 + 0.05 * v, 0.7 - 0.1 * u, 0.15, 1.0];
        std::array::from_fn(|k| screen[k] * (1.0 - t) + subject[k] * t)
    });
    let views: &[(u32, u32)] = if c.full() { &[(0, 0), (0, 2), (2, 1), (3, 0)] } else { &[(0, 2)] };
    for &(view, replace) in views {
        let cp =
            ChromaKeyParams { screen: [0.1, 0.7, 0.15], view, replace, white_point: 0.9, black_point: 0.05, premultiply: true, ..Default::default() };
        let ck = c.node(&format!("ChromaKeyer {view} {replace}"), NodeKind::ChromaKeyer(Box::new(cp)), &[gs, rd, c.other]);
        c.check(&format!("Chroma Keyer view {view} replace {replace}"), ck, Fit::Exact);
    }

    // Ramp: linear (smooth, a midpoint), radial over the plate, free form
    let mut ramps = vec![
        (
            "linear",
            RampParams { p0: [0.1 * w, 0.2 * h], p1: [0.8 * w, 0.9 * h], interp: RampInterp::Smooth, midpoint: 0.3, ..Default::default() },
            false,
        ),
        (
            "radial",
            RampParams {
                shape: RampShape::Radial,
                p0: [0.5 * w, 0.5 * h],
                p1: [0.8 * w, 0.5 * h],
                interp: RampInterp::Smooth1,
                color0: [1.0, 0.5, 0.2, 0.9],
                ..Default::default()
            },
            true,
        ),
    ];
    let pts = vec![
        RampPoint { p: [0.2 * w, 0.3 * h], color: [1.0, 0.1, 0.1, 1.0], spread: 150.0, ..Default::default() },
        RampPoint { p: [0.6 * w, 0.2 * h], color: [0.1, 1.0, 0.2, 0.8], spread: 250.0, ..Default::default() },
        RampPoint { p: [0.7 * w, 0.8 * h], color: [0.2, 0.3, 1.0, 1.0], spread: 200.0, ..Default::default() },
    ];
    let free = |soft, free_mode, fade| RampParams { shape: RampShape::Path, points: pts.clone(), soft, free_mode, fade, ..Default::default() };
    ramps.push(("free form lines soft fade", free(true, FreeMode::Lines, true), false));
    if c.full() {
        ramps.push(("free form points", free(false, FreeMode::Points, false), true));
        ramps.push(("free form points soft", free(true, FreeMode::Points, true), true));
        ramps.push(("free form lines", free(false, FreeMode::Lines, false), true));
    }
    for (k, (name, rp, over)) in ramps.into_iter().enumerate() {
        let inputs: Vec<usize> = if over { vec![rd] } else { vec![] };
        let n = c.node(&format!("Ramp{k}"), NodeKind::Ramp(Box::new(rp)), &inputs);
        c.check(&format!("Ramp {name}"), n, Fit::Exact);
    }

    // a position pass (float P), for Ramp_P and DataMask
    let pp = move |x: usize, y: usize| -> [f32; 4] {
        let (u, v) = (x as f32 / w, y as f32 / h);
        [u * 6.0 - 3.0, 2.0 - v * 4.0, (u * 9.0).sin() * 0.8 + v, 1.0]
    };
    let plate_px = move |x: usize, y: usize| -> [f32; 4] { [x as f32 / w, 0.5, 0.3, 0.5 + 0.5 * (y as f32 / h)] };
    let pn = exr(c, "PositionPass", &[("", &plate_px), ("P", &pp)], &[]);
    let rpps: &[(RampShape, bool)] = if c.full() { &[(RampShape::Linear, false), (RampShape::Radial, true)] } else { &[(RampShape::Radial, false)] };
    for &(shape, matte) in rpps {
        let rp = RampPParams {
            p0: [-1.0, 0.5, 0.0],
            p1: [2.0, -1.0, 0.5],
            shape,
            interp: RampInterp::Smooth0,
            midpoint: 0.6,
            matte,
            ..Default::default()
        };
        let n = c.node(&format!("RampP {shape:?}"), NodeKind::RampP(Box::new(rp)), &[pn]);
        c.check(&format!("Ramp_P {shape:?} matte {matte}"), n, Fit::Exact);
    }
    let mut dms = vec![("sphere, a mask, the filter", DataShape::Sphere, true)];
    if c.full() {
        dms.push(("cube", DataShape::Cube, false));
        dms.push(("gradient, a mask", DataShape::Gradient, true));
        dms.push(("sphere", DataShape::Sphere, false));
    }
    for (k, (name, shape, masked)) in dms.into_iter().enumerate() {
        let dp = DataMaskParams {
            shape,
            rmin: 0.4,
            rmax: 1.6,
            pos: [0.5, 0.2, 0.3],
            size: [1.0, 0.7, 1.3],
            rotate: [10.0, 25.0, -5.0],
            threshold: 0.6,
            alpha_to_rgb: k % 2 == 0,
            ..Default::default()
        };
        let inputs = if masked { vec![pn, c.other] } else { vec![pn] };
        let n = c.node(&format!("DataMask{k}"), NodeKind::DataMask(Box::new(dp)), &inputs);
        c.check(&format!("DataMask {name}"), n, Fit::Exact);
    }

    // Cryptomatte: two ranks of four objects, a selection of two, a paint stroke, the preview
    let ids: [u32; 4] = [0x3e8a_1b2c, 0x41c3_5f10, 0xbf12_3456, 0x2a7b_9c01];
    let obj = move |x: usize, y: usize| -> (usize, usize, f32) {
        let (u, v) = (x as f32 / w, y as f32 / h);
        let a = if u + 0.3 * v < 0.5 { 0 } else { 1 } + if v > 0.55 { 2 } else { 0 };
        let b = (a + 1) % 4;
        // a soft boundary: coverage from 0.5 to 1 near the lines
        let e = ((u + 0.3 * v - 0.5).abs().min((v - 0.55).abs()) * w / 6.0).min(1.0);
        (a, b, 0.5 + 0.5 * e)
    };
    let r0 = move |x: usize, y: usize| -> [f32; 4] {
        let (a, b, cov) = obj(x, y);
        [f32::from_bits(ids[a]), cov, f32::from_bits(ids[b]), (1.0 - cov) * 0.8]
    };
    let r1 = move |x: usize, y: usize| -> [f32; 4] {
        let (a, b, cov) = obj(x, y);
        [f32::from_bits(ids[(a + 2) % 4]), (1.0 - cov) * 0.2, f32::from_bits(ids[(b + 2) % 4]), 0.0]
    };
    // the edge colours of ranks 0 and 1 (how far each object's own colour is from the plate's)
    let e0 = move |x: usize, y: usize| -> [f32; 4] { [0.2 * (x % 7) as f32 / 7.0 - 0.1, 0.05, -0.15 * (y % 5) as f32 / 5.0, 0.0] };
    let e1 = move |x: usize, y: usize| -> [f32; 4] { [-0.08, 0.1 * ((x + y) % 9) as f32 / 9.0, 0.12, 0.0] };
    let manifest = format!(r#"{{"/car":"{:08x}","/floor":"{:08x}","/tree":"{:08x}","/sky":"{:08x}"}}"#, ids[0], ids[1], ids[2], ids[3]);
    let cn = exr(
        c,
        "Crypto",
        &[("", &plate_px), ("CryptoObject00", &r0), ("CryptoObject01", &r1), ("CryptoObjectedge0", &e0), ("CryptoObjectedge1", &e1)],
        &[("cryptomatte/a1b2c3d/name", "CryptoObject".into()), ("cryptomatte/a1b2c3d/manifest", manifest)],
    );
    let mut cryptos = vec![("strokes, matte only", true, true, false, false), ("image + alpha, edge colours", false, false, false, true)];
    if c.full() {
        cryptos.push(("matte", false, false, false, false));
        cryptos.push(("preview", true, false, true, false));
    }
    for (k, (name, with_strokes, matte_only, preview, edge_colours)) in cryptos.into_iter().enumerate() {
        let strokes = if with_strokes {
            vec![stroke(c, true, 20.0, 0.6, &[[0.1, 0.8], [0.4, 0.9]]), stroke(c, false, 15.0, 0.3, &[[0.6, 0.1], [0.7, 0.5]])]
        } else {
            Vec::new()
        };
        let kind = NodeKind::Cryptomatte {
            layer: "CryptoObject".into(),
            selection: vec!["/car".into(), "/tree".into()],
            matte_only,
            preview,
            strokes,
            edge_colours,
        };
        let n = c.node(&format!("Cryptomatte{k}"), kind, &[cn]);
        c.check(&format!("Cryptomatte {name}"), n, Fit::Exact);
    }

    // Matte: an object's stored matte (a soft disc at half the image's size), its zone where the
    // colours decide and its colour maps (the object's warm, the rest's cool), strokes; outputs
    let (mw, mh) = ((c.size.0 / 2) as u32, (c.size.1 / 2) as u32);
    let disc = |x: u32, y: u32| {
        let (u, v) = (x as f32 / mw as f32 - 0.45, y as f32 / mh as f32 - 0.5);
        ((0.3 - (u * u + v * v * 0.5).sqrt()) / 0.06).clamp(0.0, 1.0)
    };
    let alpha: Vec<f32> = (0..mh).flat_map(|y| (0..mw).map(move |x| disc(x, y))).collect();
    let mixed: Vec<f32> = alpha.iter().map(|&a| (1.0 - (2.0 * a - 1.0).abs()) * 0.9).collect();
    let (cw, ch) = (16u32, 9u32);
    let colours: Vec<f32> = (0..cw * ch)
        .flat_map(|cell| {
            let (u, v) = ((cell % cw) as f32 / cw as f32, (cell / cw) as f32 / ch as f32);
            let warm = [[0.9, 0.5, 0.2], [0.7, 0.75, 0.3], [0.95, 0.2 + 0.5 * u, 0.4], [0.6, 0.6, 0.1 + 0.3 * v]];
            let cool = [[0.1, 0.8, 0.3], [0.2, 0.2, 0.9 - 0.4 * u], [0.05, 0.1, 0.5], [0.3, 0.5 + 0.3 * v, 0.7]];
            warm.into_iter().chain(cool).flatten().collect::<Vec<f32>>()
        })
        .collect();
    let file = c.dir.join("Object.gcmatte").to_string_lossy().into_owned();
    let frame = c.e.graph.frame;
    let path = c.e.matte_path(&file);
    c.e.mattes.set(&path, frame, mw, mh, &alpha, Some(&EdgeMaps { cw, ch, colours: &colours, mixed: &mixed }));
    let mstroke = |refine, s| MatteStroke { refine, stroke: s };
    let paint = vec![
        mstroke(true, stroke(c, true, 30.0, 0.5, &[[0.2, 0.3], [0.5, 0.6]])),
        mstroke(false, stroke(c, false, 15.0, 0.2, &[[0.4, 0.2], [0.6, 0.8]])),
    ];
    let mut mattes = vec![("premultiplied, decontaminated", 1, false, 1.0)];
    if c.full() {
        mattes.push(("alpha, inverted", 0, true, 0.6));
        mattes.push(("matte only", 2, false, 0.0));
    }
    for (k, (name, output, invert, decontaminate)) in mattes.into_iter().enumerate() {
        let ob = MatteObject { file: file.clone(), edges: 0.8, choke: 0.1, softness: 0.7, ..Default::default() };
        let mp = MatteParams {
            objects: vec![ob],
            output,
            invert,
            decontaminate,
            decontaminate_alpha: decontaminate,
            paint: [(frame, paint.clone())].into(),
            ..Default::default()
        };
        let n = c.node(&format!("Matte{k}"), NodeKind::Matte(Box::new(mp)), &[rd]);
        c.check(&format!("Matte {name}"), n, Fit::Exact);
    }
}
