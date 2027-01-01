//! Digital Film (its film stock, grain, display chain, halo, bloom, halation, emulsion and optical
//! blurs at every reduction, micro-contrast, B&W, vignetting, light leak, textures and frames) and
//! Expression (arithmetic, conditions, coordinates, functions, unpremultiplied, mask and mix),
//! Caustics (band mix, softness, threshold and dispersion, ripple, glow, ground transform, camera
//! and ground textures, the views, mask), Raw (the quads at full resolution and below, highlights, white
//! balance) on a DNG written here.
use super::{Cases, Fit};
use adam_engine::dfilm::DigitalFilmParams;
use adam_engine::expr::ExpressionParams;
use adam_engine::raw::RawParams;
use adam_engine::{CausticsParams, NodeKind};

/// A layer of a multi-layer EXR: its name ("" for the image's R G B A), float or half, its pixels.
type ExrLayer<'a> = (&'a str, bool, &'a dyn Fn(usize, usize) -> [f32; 4]);

/// A Read of a single-part EXR of w × h made of `layers` (channels `layer.R` …), with `json`
/// written next to it when given; in the folder the harness removes at the end.
fn exr_layers(c: &mut Cases, name: &str, w: usize, h: usize, layers: &[ExrLayer], json: Option<&str>) -> usize {
    use exr::prelude::*;
    let path = c.dir().join(format!("{name}.exr"));
    let mut chans: Vec<AnyChannel<FlatSamples>> = Vec::new();
    for (layer, float, f) in layers {
        for (k, ch) in ["R", "G", "B", "A"].into_iter().enumerate() {
            let v = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| f(x, y)[k]);
            let samples = if *float { FlatSamples::F32(v.collect()) } else { FlatSamples::F16(v.map(f16::from_f32).collect()) };
            let full = if layer.is_empty() { ch.to_string() } else { format!("{layer}.{ch}") };
            chans.push(AnyChannel::new(full.as_str(), samples));
        }
    }
    let layer = Layer::new((w, h), LayerAttributes::default(), Encoding::FAST_LOSSLESS, AnyChannels::sort(chans.into()));
    Image::from_layer(layer).write().to_file(&path).unwrap();
    if let Some(j) = json {
        std::fs::write(path.with_extension("json"), j).unwrap();
    }
    let (src, keep) = c.e.read_file_as(&path, false).unwrap();
    c.e.graph.add(name, NodeKind::read(src, keep), vec![], [0.0, 0.0])
}

/// A Read of a DNG of w × h photosites (RGGB, 16 bits, black 256, white 16383) of a scene with
/// edges, colours and clipped highlights; in the folder the harness removes at the end.
fn dng(c: &mut Cases, name: &str, w: usize, h: usize) -> usize {
    let (black, white) = (256f32, 16383f32);
    let scene = |x: usize, y: usize| -> [f32; 3] {
        let (fx, fy) = (x as f32, y as f32);
        let edge = if (x / 37 + y / 29) % 2 == 0 { 0.7 } else { 0.15 };
        let spot = if (fx - 0.3 * w as f32).hypot(fy - 0.4 * h as f32) < 25.0 { 3.0 } else { 0.0 };
        [edge * (0.6 + 0.4 * (fx * 0.031).sin()) + spot, 0.2 + 0.5 * edge * (fy * 0.017).cos().abs() + spot, 0.1 + 0.6 * (fx / w as f32) + spot * 0.5]
    };
    let mut px: Vec<u8> = Vec::with_capacity(w * h * 2);
    for y in 0..h {
        for x in 0..w {
            let k = [[0, 1], [1, 2]][y % 2][x % 2];
            let v = (black + scene(x, y)[k] * (white - black)).min(white) as u16;
            px.extend_from_slice(&v.to_le_bytes());
        }
    }
    // TIFF entries: (tag, type, count, value bytes); written sorted, values over 4 bytes after the IFD
    let le16 = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let le32 = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let srat = |v: &[f32]| v.iter().flat_map(|x| [((x * 10000.0).round() as i32 as u32), 10000]).collect::<Vec<u32>>();
    let mut e: Vec<(u16, u16, u32, Vec<u8>)> = vec![
        (254, 4, 1, le32(&[0])),
        (256, 4, 1, le32(&[w as u32])),
        (257, 4, 1, le32(&[h as u32])),
        (258, 3, 1, le16(&[16])),
        (259, 3, 1, le16(&[1])),
        (262, 3, 1, le16(&[32803])),
        (271, 2, 5, b"Gear\0".to_vec()),
        (272, 2, 5, b"Test\0".to_vec()),
        (273, 4, 1, le32(&[0])),
        (274, 3, 1, le16(&[1])),
        (277, 3, 1, le16(&[1])),
        (278, 4, 1, le32(&[h as u32])),
        (279, 4, 1, le32(&[(w * h * 2) as u32])),
        (284, 3, 1, le16(&[1])),
        (33421, 3, 2, le16(&[2, 2])),
        (33422, 1, 4, vec![0, 1, 1, 2]),
        (50706, 1, 4, vec![1, 4, 0, 0]),
        (50708, 2, 10, b"Gear Test\0".to_vec()),
        (50714, 4, 1, le32(&[black as u32])),
        (50717, 4, 1, le32(&[white as u32])),
        (50721, 10, 9, le32(&srat(&[0.72, -0.16, -0.06, -0.41, 1.22, 0.19, -0.09, 0.21, 0.63]))),
        (50728, 5, 3, le32(&srat(&[0.48, 1.0, 0.69]))),
        (50778, 3, 1, le16(&[21])),
    ];
    let ifd_len = 2 + 12 * e.len() + 4;
    let extra: usize = e.iter().map(|x| if x.3.len() > 4 { x.3.len() + x.3.len() % 2 } else { 0 }).sum();
    let data_off = 8 + ifd_len + extra;
    e.iter_mut().find(|x| x.0 == 273).unwrap().3 = le32(&[data_off as u32]);
    let mut f: Vec<u8> = b"II*\0".to_vec();
    f.extend_from_slice(&8u32.to_le_bytes());
    f.extend_from_slice(&(e.len() as u16).to_le_bytes());
    let mut more: Vec<u8> = Vec::new();
    for (tag, ty, n, v) in &e {
        f.extend_from_slice(&tag.to_le_bytes());
        f.extend_from_slice(&ty.to_le_bytes());
        f.extend_from_slice(&n.to_le_bytes());
        if v.len() <= 4 {
            let mut b = v.clone();
            b.resize(4, 0);
            f.extend_from_slice(&b);
        } else {
            f.extend_from_slice(&((8 + ifd_len + more.len()) as u32).to_le_bytes());
            more.extend_from_slice(v);
            if more.len() % 2 == 1 {
                more.push(0);
            }
        }
    }
    f.extend_from_slice(&0u32.to_le_bytes());
    f.extend_from_slice(&more);
    assert_eq!(f.len(), data_off);
    f.extend_from_slice(&px);
    let path = c.dir().join(format!("{name}.dng"));
    std::fs::write(&path, f).unwrap();
    let (src, keep) = c.e.read_file_as(&path, false).unwrap();
    let id = c.e.graph.add(name, NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    // a Read left undeveloped, for the Raw node below it: the engine's own photosites
    c.e.reattach_raw_read(id).unwrap();
    id
}

/// The baked texture of 4 groups × 3 bands: spots and lines of different sizes per layer.
fn caustics_texture(c: &mut Cases, name: &str, json: &str) -> usize {
    let (w, h) = c.size;
    let band = |g: usize, b: usize| {
        move |x: usize, y: usize| {
            let (fx, fy) = (x as f32, y as f32);
            let s = ((fx * 0.07 * (g + 1) as f32 + fy * 0.05 * (b + 1) as f32).sin() * (fy * 0.09 - fx * 0.02 * b as f32).cos()).max(0.0);
            let v = s * s * s * (1.0 + g as f32) * 0.6;
            [v, v * 0.8 + 0.01 * b as f32, v * (0.5 + 0.2 * g as f32), 1.0]
        }
    };
    let names: Vec<String> = (0..12).map(|k| adam_engine::caustics::band_layer(k / 3, k % 3)).collect();
    let fns: Vec<Box<dyn Fn(usize, usize) -> [f32; 4]>> =
        (0..12).map(|k| Box::new(band(k / 3, k % 3)) as Box<dyn Fn(usize, usize) -> [f32; 4]>).collect();
    let rgba = |_: usize, _: usize| [0.0, 0.0, 0.0, 1.0];
    let mut layers: Vec<ExrLayer> = vec![("", false, &rgba)];
    for k in 0..12 {
        layers.push((names[k].as_str(), false, fns[k].as_ref()));
    }
    exr_layers(c, name, w, h, &layers, Some(json))
}

/// Arithmetic, comparisons, conditions, coordinates, variables and the exact functions.
const PROGRAM: &str = "t = u * 4 - floor(u * 4)
d = sqrt((x - width / 2) * (x - width / 2) + (y - height / 2) * (y - height / 2)) / height
r = r > 0.5 ? mix(r, g, t) : clamp(r * 2, 0, 1)
g = smoothstep(0.1, 0.9, g) + mod(x, 7) / 7 - fract(y / 13)
b = max(b, d, 0.2) - min(r, g) + (x > 300 && !(y < 100) || frame == 3) * round(v * 5) / 9
a = hypot(u, v) % 0.7 + step(0.5, u) * sign(b - 0.5) + abs(trunc(-v * 3)) + ceil(u)";

/// The transcendental functions (sums kept away from 0, where a last-bit difference of `sin`
/// would be a large relative one), but the inverse trigonometric ones: lavapipe approximates those
/// more coarsely than a half's precision (asin one half's last bit off in 9 % of the values, atan
/// in 1 %), where Rust's are exact to the last bit of an f32.
const FUNCTIONS: &str = "d = (x - 350) / 200
r = 2 + sin(x * 0.05) * exp(-d * d) + cos(y * 0.03) * 0.5 + tan(u - 0.5) * 0.5
g = pow(abs(g), 2.2) + log(b + 1) + log10(r + 2) + exp2(-u) + log2(v + 1) + inversesqrt(u + 0.1)
b = radians(x) + degrees(v) + pow(u, 0) + pow(0, v)
a = 2 + tanh(u * 3 - 1.5) + sinh(v - 0.5) + cosh(u)";

fn expression(c: &mut Cases, name: &str, inputs: &[usize], p: ExpressionParams) {
    let n = c.node(name, NodeKind::Expression(Box::new(p)), inputs);
    c.check(name, n, Fit::Exact);
}

/// A Digital Film node on `input`; with a film stock, its arcsine shaping (`Fit::Arcsine`).
fn film(c: &mut Cases, name: &str, input: usize, p: DigitalFilmParams) {
    let fit = if p.film.enabled { Fit::Arcsine } else { Fit::Exact };
    let n = c.node(name, NodeKind::DigitalFilm(Box::new(p)), &[input]);
    c.check(name, n, fit);
}

pub fn cases(c: &mut Cases) {
    let rd = c.plate;
    // the default: Portra 400 on the displayed image, its grain
    film(c, "Digital Film", rd, DigitalFilmParams::default());
    // linear exposure; a film stock with a halo, bloom, halation, intensity below 100 %,
    // micro-contrast, optical blur, vignetting, light leak, stains
    let mut p = DigitalFilmParams { display_mode: false, ..Default::default() };
    p.film.stock = "cinestill_800t".into();
    p.film.intensity = 70.0;
    p.bloom.enabled = true;
    p.halation.enabled = true;
    p.contrast.enabled = true;
    p.contrast.micro = 40.0;
    p.blur.enabled = true;
    p.vignette.enabled = true;
    p.light_leak.enabled = true;
    p.texture.enabled = true;
    p.texture.kind = "stains".into();
    p.grain.enabled = false;
    film(c, "Digital Film halo", rd, p);
    // the glows where no level two down exists (an image of one tile): computed at the level itself,
    // the bloom's wide blur reduced first (DfArea); on the plate they come from two levels down. No
    // film stock: its arcsine shaping is checked above, here the steps compare exactly
    let (sw, sh) = (256, 144);
    let small = c.image("Small", sw, sh, |x, y| super::plate(x, y, sw, sh));
    let mut p = DigitalFilmParams { display_mode: false, ..Default::default() };
    p.film.enabled = false;
    p.bloom.enabled = true;
    p.bloom.radius = 100.0;
    p.grain.enabled = false;
    film(c, "Digital Film bloom one tile", small, p);
    // a B&W film stock that measures the image (infrared, mixer), dust, the 35 mm frame
    let mut p = DigitalFilmParams::default();
    p.film.stock = "ilford_sfx_200".into();
    p.bw_mixer.enabled = true;
    p.bw_mixer.red = 30.0;
    p.texture.enabled = true;
    p.texture.kind = "dust".into();
    p.frame.enabled = true;
    film(c, "Digital Film B&W", rd, p);
    if c.full() {
        // a colour stock converted to B&W (filter, mixer), soft focus, the other textures and frames
        for (k, (tex, frame)) in [("scratches", "instant"), ("paper", "darkroom"), ("plate", "white"), ("dust", "rounded")].into_iter().enumerate() {
            let mut p = DigitalFilmParams::default();
            p.bw_filter.enabled = k % 2 == 0;
            p.bw_mixer.enabled = true;
            p.bw_mixer.blue = -40.0;
            p.bw_mixer.yellow = 25.0;
            p.blur.enabled = true;
            p.blur.mode = "softfocus".into();
            p.texture.enabled = true;
            p.texture.kind = tex.into();
            p.frame.enabled = true;
            p.frame.kind = frame.into();
            p.film.curve = k != 1;
            film(c, &format!("Digital Film {tex} {frame}"), rd, p);
        }
        let mut p = DigitalFilmParams { display_mode: false, ..Default::default() };
        p.film.enabled = false;
        p.grain.mono = true;
        film(c, "Digital Film no stock", rd, p);
    }
    let ep = |program: &str, unpremult: bool, mix: f32| ExpressionParams { program: program.into(), unpremult, mix, mask_invert: false };
    expression(c, "Expression", &[rd, c.other], ep(PROGRAM, true, 0.8));
    if c.full() {
        expression(c, "Expression plain", &[rd], ep(PROGRAM, false, 1.0));
        expression(c, "Expression functions", &[rd], ep(FUNCTIONS, false, 1.0));
        expression(c, "Expression no input", &[], ep("r = u; g = v; b = x / 1000; a = 1", false, 1.0));
    }
    // caustics in the render's image space, every step of the look, the texture view
    let (w, h) = c.size;
    let cam = format!(
        r#"{{"mode": "camera", "x0": -300, "x1": 300, "z0": -200, "z1": 200, "y": 0, "texel": 1, "width": {w}, "height": {h}, "car_px": [330, 210], "ref_level": 0.8}}"#
    );
    let tex = caustics_texture(c, "CausticsCamera", &cam);
    let look = CausticsParams {
        sharpness: 0.4,
        exposure: 0.5,
        softness: 2.0,
        threshold: 0.1,
        contrast: 1.6,
        dispersion: 0.04,
        ripple_amount: 3.0,
        ripple_size: 30.0,
        glow_amount: 0.6,
        glow_size: 10.0,
        xf_tx: 12.0,
        xf_tz: -7.0,
        xf_rotate: 8.0,
        xf_scale: 1.1,
        view: 2,
        mix: 0.9,
        ..Default::default()
    };
    let cn = c.node("Caustics1", NodeKind::Caustics(Box::new(look.clone())), &[rd, tex]);
    c.check("Caustics camera", cn, Fit::Exact);
    // a ground map read through the P pass (float), the albedos, the glow added on the render, a mask
    let ground = format!(r#"{{"mode": "ground", "x0": -300, "x1": 300, "z0": -200, "z1": 200, "y": 0, "texel": 1, "width": {w}, "height": {h}}}"#);
    let gtex = caustics_texture(c, "CausticsGround", &ground);
    let p = move |x: usize, y: usize| {
        let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
        [-340.0 + 680.0 * u, 2.0 * (x as f32 * 0.03).sin() * (y as f32 * 0.02).cos(), 220.0 - 440.0 * v, 1.0]
    };
    let albedo = |x: usize, y: usize| [0.3 + 0.002 * (x % 200) as f32, 0.5, 0.2 + 0.001 * (y % 300) as f32, 1.0];
    let spec = |_: usize, y: usize| [0.04, 0.04 + 0.0001 * y as f32, 0.05, 1.0];
    let aov = exr_layers(
        c,
        "CausticsAovs",
        w,
        h,
        &[("", false, &albedo), ("P", true, &p), ("diffuse_albedo", false, &albedo), ("specular_albedo", false, &spec)],
        None,
    );
    let gp = |view: u32, albedo_mode: u32| CausticsParams {
        glow_amount: 0.8,
        dispersion: -0.03,
        floor_tol: 1.5,
        albedo_mode,
        view,
        mix: 0.85,
        mask_invert: true,
        ..Default::default()
    };
    let gn = c.node("Caustics2", NodeKind::Caustics(Box::new(gp(0, 0))), &[rd, gtex, aov, c.other]);
    c.check("Caustics ground", gn, Fit::Exact);
    if c.full() {
        let gn = c.node("Caustics3", NodeKind::Caustics(Box::new(gp(1, 1))), &[rd, gtex, aov]);
        c.check("Caustics ground caustics only", gn, Fit::Exact);
        let gn = c.node("Caustics4", NodeKind::Caustics(Box::new(gp(0, 2))), &[rd, gtex, aov]);
        c.check("Caustics ground constant albedo", gn, Fit::Exact);
        let cn = c.node("Caustics5", NodeKind::Caustics(Box::new(CausticsParams { xf_scale: 0.7, xf_rotate: -20.0, ..look })), &[rd, tex]);
        c.check("Caustics camera reduced", cn, Fit::Exact);
    }
    // the Raw node on a DNG: the quads enlarged at full resolution, as they are below it; full
    // mode only (it needs the RAW decoding library: `FULL_ONLY` in main.rs)
    if c.full() {
        let (w, h) = c.size;
        let raw = dng(c, "Raw", w, h);
        let rn = c.node("Raw1", NodeKind::Raw(Box::default()), &[raw]);
        c.check("Raw", rn, Fit::Exact);
        let rp = |demosaic: &str, highlights: &str, wb_mode: &str| RawParams {
            demosaic: demosaic.into(),
            highlights: highlights.into(),
            wb_mode: wb_mode.into(),
            exposure: 0.7,
            ..Default::default()
        };
        for (k, p) in [rp("fast", "clip", "camera"), rp("fast", "none", "custom"), rp("gear", "clip", "daylight")].into_iter().enumerate() {
            let name = format!("Raw {} {} {}", p.demosaic, p.highlights, p.wb_mode);
            let rn = c.node(&format!("Raw{}", k + 2), NodeKind::Raw(Box::new(p)), &[raw]);
            c.check(&name, rn, Fit::Exact);
        }
    }
}
