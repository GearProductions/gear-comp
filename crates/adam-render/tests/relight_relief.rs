//! The relief of a Relight (engine with a graphics card or the processor renderer; skipped without
//! one): a floor and a wall meeting in a corner, and a ball in front, written as a render writes
//! them (N and P passes). Settings at 0 give the image to the bit; a surface facing the light is
//! brighter, one turned away darker, whether the angles are the scene's or the camera's; the
//! corner and the foot of the ball darken; the ball's edge brightens; highlights are not pushed.

use adam_engine::{CameraParams, Engine, LightType, NodeKind, RelightParams};
use exr::prelude::*;

const W: usize = 320;
const H: usize = 300;
/// The camera: at 10 in front of the origin, a view 4 wide at the origin.
const EYE: [f32; 3] = [0.0, 0.0, 10.0];
const BALL: [f32; 3] = [0.0, -0.4, 0.8];
const RADIUS: f32 = 0.6;

/// The surface seen at a pixel: its position and its normal. A wall at z = 0 above a floor at
/// y = −1, a ball standing on the floor.
fn hit(x: usize, y: usize) -> ([f32; 3], [f32; 3]) {
    let d = [(x as f32 + 0.5) / W as f32 * 0.4 - 0.2, (H as f32 / 2.0 - y as f32 - 0.5) / W as f32 * 0.4, -1.0];
    let at = |t: f32| [EYE[0] + d[0] * t, EYE[1] + d[1] * t, EYE[2] + d[2] * t];
    let to = [EYE[0] - BALL[0], EYE[1] - BALL[1], EYE[2] - BALL[2]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (a, b) = (dot(d, d), dot(d, to));
    let disc = b * b - a * (dot(to, to) - RADIUS * RADIUS);
    if disc > 0.0 {
        let p = at((-b - disc.sqrt()) / a);
        return (p, [0, 1, 2].map(|k| (p[k] - BALL[k]) / RADIUS));
    }
    let wall = at(10.0);
    if wall[1] > -1.0 {
        (wall, [0.0, 0.0, 1.0])
    } else {
        (at(-1.0 / d[1]), [0.0, 1.0, 0.0])
    }
}

fn layer(name: &str, ch: [&str; 3], f: impl Fn(usize, usize) -> [f32; 3]) -> Layer<AnyChannels<FlatSamples>> {
    let ch: Vec<AnyChannel<FlatSamples>> =
        (0..3).map(|c| AnyChannel::new(ch[c], FlatSamples::F32((0..W * H).map(|p| f(p % W, p / W)[c]).collect()))).collect();
    Layer::new((W, H), LayerAttributes::named(name), Encoding::FAST_LOSSLESS, AnyChannels::sort(ch.into()))
}

struct Shot {
    e: Engine,
    read: usize,
    node: usize,
}

/// The scene in a plain grey, its Relight connected to its camera or not.
fn shot(name: &str, grey: f32, with_camera: bool) -> Option<Shot> {
    shot_of(name, grey, with_camera, false)
}

/// `header`: the camera written in the EXR.
fn shot_of(name: &str, grey: f32, with_camera: bool, header: bool) -> Option<Shot> {
    let (mut e, _, _) = adam_render::headless_engine(256).ok()?;
    let path = write_render(name, grey, header.then_some(EYE[2]));
    let read = e.graph.add("Read1", NodeKind::read(0, path.to_string_lossy().replace('\\', "/")), vec![], [0.0, 0.0]);
    e.resolve_reads();
    let camera = CameraParams { translate: EYE.map(|v| v as _), focal: 50.0, haperture: 20.0, ..Default::default() };
    let cam = with_camera.then(|| e.graph.add("Camera1", NodeKind::Camera(Box::new(camera)), vec![], [200.0, 0.0]));
    let node = e.graph.add("Relight1", NodeKind::Relight(Box::default()), vec![Some(read), cam], [0.0, 100.0]);
    Some(Shot { e, read, node })
}

/// The render's EXR; `camera`: how far in front of the origin its header says the camera is.
fn write_render(name: &str, grey: f32, camera: Option<f32>) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("adam_relief_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("render.exr");
    let mut layers = vec![
        layer("rgba", ["R", "G", "B"], |_, _| [grey; 3]),
        layer("N", ["X", "Y", "Z"], |x, y| hit(x, y).1),
        layer("P", ["X", "Y", "Z"], |x, y| hit(x, y).0),
    ];
    if let Some(z) = camera {
        // the same camera as the EXR standard writes it: row vectors, 0..1, y down
        let (sx, sy) = (1.0 / 0.4, W as f32 / H as f32 / 0.4);
        let to_camera = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -z, 1.0];
        let to_ndc = [sx, 0.0, 0.0, 0.0, 0.0, -sy, 0.0, 0.0, -0.5, -0.5, -1.0, -1.0, 0.5 * z, 0.5 * z, z - 0.01, z];
        layers[0].attributes.world_to_camera = Some(to_camera);
        layers[0].attributes.world_to_normalized_device = Some(to_ndc);
    }
    Image::from_layers(ImageAttributes::new(IntegerBounds::from_dimensions((W, H))), layers).write().to_file(&path).unwrap();
    path
}

impl Shot {
    fn relit(&mut self, rp: RelightParams) -> Vec<[f32; 4]> {
        self.e.graph.get_mut(self.node).unwrap().kind = NodeKind::Relight(Box::new(rp));
        self.pixels(self.node)
    }

    fn pixels(&mut self, n: usize) -> Vec<[f32; 4]> {
        self.e.graph.rehash(&self.e.sources);
        self.e.read_pixels(n, "rgba", 0, 0, W as i32, H as i32).2
    }
}

/// A relief alone: no light added.
fn relief() -> RelightParams {
    RelightParams { light: LightType::Directional, add_light: false, ..Default::default() }
}

/// The red of the pixel that sees a point.
fn at(px: &[[f32; 4]], p: [f32; 3]) -> f32 {
    let t = EYE[2] - p[2];
    let x = ((p[0] / t + 0.2) / 0.4 * W as f32) as usize;
    let y = (H as f32 / 2.0 - p[1] / t / 0.4 * W as f32) as usize;
    px[y * W + x][0]
}

const LEFT: [f32; 3] = [-0.35, -0.4, 1.28];
const RIGHT: [f32; 3] = [0.35, -0.4, 1.28];

#[test]
fn at_0_the_image_to_the_bit_and_the_light_as_before() {
    let Some(mut s) = shot("zero", 0.2, true) else { return };
    let input = s.pixels(s.read);
    assert!(s.relit(relief()) == input);
    // added as it always was: grey × (1 + how much the wall faces the light)
    let lit = s.relit(RelightParams { azimuth: 60.0, elevation: 0.0, ..Default::default() });
    let wall = at(&lit, [-1.5, 1.0, 0.0]);
    assert!((wall - 0.2 * 1.5).abs() < 1e-3, "{wall}");
}

#[test]
fn faces_the_light_from_the_scene_or_the_camera() {
    let Some(mut s) = shot("shape", 0.2, true) else { return };
    let from_right = RelightParams { shape: 1.0, azimuth: 90.0, elevation: 0.0, ..relief() };
    let px = s.relit(from_right.clone());
    assert!(at(&px, RIGHT) > 0.21 && at(&px, LEFT) < 0.15, "{} {}", at(&px, LEFT), at(&px, RIGHT));
    // this camera looks along the scene's −z: its axes are the scene's
    let seen = s.relit(RelightParams { from_camera: true, ..from_right.clone() });
    assert!(seen.iter().zip(&px).all(|(a, b)| (a[0] - b[0]).abs() < 1e-3));
    // turned half around, its right is the scene's left
    let turned = CameraParams { translate: EYE.map(|v| v as _), rotate: [0.0, 180.0, 0.0], ..Default::default() };
    let cam = s.e.graph.get(s.node).unwrap().inputs[1].unwrap();
    s.e.graph.get_mut(cam).unwrap().kind = NodeKind::Camera(Box::new(turned));
    let back = s.relit(RelightParams { from_camera: true, ..from_right });
    assert!(at(&back, LEFT) > 0.21 && at(&back, RIGHT) < 0.15);
}

/// Without a camera connected, the one the render wrote in its EXR.
#[test]
fn seen_from_the_camera_of_the_render() {
    let Some(mut s) = shot("connected", 0.2, true) else { return };
    let rp = RelightParams { shape: 1.0, edges: 1.0, hollows: 1.0, from_camera: true, azimuth: 50.0, elevation: 40.0, ..relief() };
    let want = s.relit(rp.clone());
    let Some(mut s) = shot_of("header", 0.2, false, true) else { return };
    assert!(s.e.relight_camera(s.node).is_some());
    let got = s.relit(rp);
    let worst = got.iter().zip(&want).map(|(a, b)| (a[0] - b[0]).abs()).fold(0.0, f32::max);
    assert!(worst < 2e-3, "{worst}");
}

/// The file rendered again with its camera elsewhere: a Reload sees it there.
#[test]
fn a_new_render_brings_its_own_camera() {
    let Some(mut s) = shot_of("again", 0.2, false, true) else { return };
    assert!((s.e.relight_camera(s.node).unwrap().eye[2] - 10.0).abs() < 1e-3);
    let path = write_render("again", 0.3, Some(12.0));
    // (the files' dates are compared in whole seconds)
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
    std::fs::File::options().write(true).open(path).unwrap().set_modified(later).unwrap();
    assert_eq!(s.e.reload_read(s.read), 1);
    assert!((s.e.relight_camera(s.node).unwrap().eye[2] - 12.0).abs() < 1e-3);
}

/// Pixels infinite in the file (a highlight past what a half holds) stay the brightest there are.
#[test]
fn an_infinite_pixel_stays_a_number() {
    let Some(mut s) = shot("infinite", f32::INFINITY, true) else { return };
    let input = s.pixels(s.read);
    assert!(input[0][0].is_infinite(), "the file's own value");
    let rp = RelightParams { shape: 1.0, edges: 2.0, edge_light: 0.5, hollows: 1.0, azimuth: 90.0, elevation: 0.0, ..relief() };
    // the light added too: what turns away from it gets none
    for rp in [rp.clone(), RelightParams { add_light: true, ..rp }] {
        let px = s.relit(rp);
        let odd = px.iter().filter(|p| p.iter().any(|v| !v.is_finite())).count();
        assert_eq!(odd, 0, "pixels that are not a number, or infinite");
    }
}

#[test]
fn folds_darken_and_edges_brighten() {
    let Some(mut s) = shot("hollows", 0.2, true) else { return };
    let px = s.relit(RelightParams { hollows: 1.0, hollow_size: 5.0, ..relief() });
    let (corner, wall) = (at(&px, [-1.5, -0.97, 0.0]), at(&px, [-1.5, 1.0, 0.0]));
    assert!(corner < 0.195, "the corner: {corner}");
    assert!((wall - 0.2).abs() < 1e-4, "a flat wall: {wall}");
    let px = s.relit(RelightParams { edges: 2.0, ..relief() });
    let (edge, middle) = (at(&px, [-0.58, -0.4, 0.95]), at(&px, [0.0, -0.4, 1.4]));
    assert!(edge > 0.3 && (middle - 0.2).abs() < 1e-3, "{edge} {middle}");
    // as light of their own colour
    let red = s.relit(RelightParams { edges: 2.0, edge_light: 1.0, edge_color: [1.0, 0.0, 0.0], ..relief() });
    let i = red.iter().enumerate().max_by(|a, b| a.1[0].total_cmp(&b.1[0])).unwrap().0;
    assert!(red[i][0] > 0.25 && (red[i][1] - 0.2).abs() < 1e-3, "{:?}", red[i]);
    // without a camera, no edge can be told
    let Some(mut s) = shot("no_camera", 0.2, false) else { return };
    let input = s.pixels(s.read);
    assert!(s.e.relight_camera(s.node).is_none());
    let px = s.relit(RelightParams { edges: 2.0, ..relief() });
    assert!(px.iter().zip(&input).all(|(a, b)| (a[0] - b[0]).abs() < 1e-4));
}

#[test]
fn highlights_are_not_pushed_further() {
    let Some(mut s) = shot("bright", 4.0, true) else { return };
    let px = s.relit(RelightParams { shape: 2.0, edges: 4.0, azimuth: 90.0, elevation: 0.0, ..relief() });
    assert!(px.iter().all(|p| p[0] <= 4.001), "a highlight went up");
    assert!(at(&px, LEFT) < 2.0, "what turns away still darkens");
}
