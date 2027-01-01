//! relight_check: Relight on the GPU, fed by a Render3D (a card facing the camera: its N and P
//! passes). Checks: a light from the front doubles the image (N·L = 1), a grazing one leaves
//! it, one at 60° adds half; a point light at its full-strength distance doubles it, twice as
//! far adds a quarter; a spot aimed elsewhere adds nothing; "the light alone" is the image.
use adam_engine::{CameraParams, CardParams, LightType, NodeKind, Render3DParams, RelightParams};

const W: u32 = 640;
const H: u32 = 360;

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let tex = e.graph.add("Tex", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program: "r = 0.4; g = 0.3; b = 0.2; a = 1".into(), ..Default::default() })), vec![Some(rd), None], [0.0, 0.0]);
    // the card fills the frame, at z = 0, seen from z = 1: N = +z, P = (x, y, 0)
    let cam = e.graph.add("Camera", NodeKind::Camera(Box::new(CameraParams { translate: [0.0, 0.0, 1.0], focal: 24.576, ..Default::default() })), vec![], [0.0, 0.0]);
    let card = e.graph.add("Card", NodeKind::Card(Box::new(CardParams { uniform_scale: 1.5, ..Default::default() })), vec![Some(tex)], [0.0, 0.0]);
    let r3 = e.graph.add("Render3D", NodeKind::Render3D(Box::new(Render3DParams::default())), vec![None, Some(card), Some(cam)], [0.0, 0.0]);
    let light = |e: &mut adam_engine::Engine, p: RelightParams| e.graph.add("Relight", NodeKind::Relight(Box::new(p)), vec![Some(r3), None], [0.0, 0.0]);
    let front = light(&mut e, RelightParams { azimuth: 0.0, elevation: 0.0, ..Default::default() });
    let grazing = light(&mut e, RelightParams { azimuth: 90.0, elevation: 0.0, ..Default::default() });
    let sixty = light(&mut e, RelightParams { azimuth: 60.0, elevation: 0.0, ..Default::default() });
    let point = light(&mut e, RelightParams { light: LightType::Point, position: [0.0, 0.0, 2.0], falloff_ref: 2.0, ..Default::default() });
    let far = light(&mut e, RelightParams { light: LightType::Point, position: [0.0, 0.0, 4.0], falloff_ref: 2.0, ..Default::default() });
    // a spot at the centre aiming up: the centre is out of its cone
    let spot = light(&mut e, RelightParams { light: LightType::Spot, position: [0.0, 0.0, 2.0], azimuth: 0.0, elevation: 90.0, cone: 30.0, softness: 0.0, falloff_ref: 0.0, ..Default::default() });
    let alone = light(&mut e, RelightParams { azimuth: 0.0, elevation: 0.0, light_only: true, ..Default::default() });
    // a spot aimed at the centre (towards −z), no falloff: the image doubled
    let spot_on = light(&mut e, RelightParams { light: LightType::Spot, position: [0.0, 0.0, 2.0], azimuth: 180.0, elevation: 0.0, cone: 30.0, softness: 0.0, falloff_ref: 0.0, ..Default::default() });
    // specular from the front, seen by the camera: (shininess + 8) / 8π added on white light
    let shiny = e.graph.add("Relight", NodeKind::Relight(Box::new(RelightParams { azimuth: 0.0, elevation: 0.0, specular: 1.0, roughness: 0.4, ..Default::default() })), vec![Some(r3), Some(cam)], [0.0, 0.0]);
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    let mut fails = 0;
    let mut check = |name: &str, v: f64, tol: f64| {
        let ok = v <= tol;
        fails += (!ok) as usize;
        println!("{name}: {v:.6} (tolerance {tol}) {}", if ok { "OK" } else { "DIFFERS" });
    };
    // centre pixel (the card's centre, straight in front of the lights)
    let at = |e: &mut adam_engine::Engine, n| e.read_luma(n, W as i32 / 2, H as i32 / 2, W as i32 / 2 + 1, H as i32 / 2 + 1).data[0] as f64;
    let base = at(&mut e, r3);
    println!("image: {base:.5}");
    check("light from the front: image × 2 (relative difference)", (at(&mut e, front) / base - 2.0).abs(), 0.002);
    check("grazing light: image unchanged", (at(&mut e, grazing) / base - 1.0).abs(), 0.002);
    check("light at 60°: image × 1.5", (at(&mut e, sixty) / base - 1.5).abs(), 0.002);
    check("point light at its distance: image × 2", (at(&mut e, point) / base - 2.0).abs(), 0.002);
    check("point light twice as far: image × 1.25", (at(&mut e, far) / base - 1.25).abs(), 0.002);
    check("spot aimed elsewhere: image unchanged", (at(&mut e, spot) / base - 1.0).abs(), 0.002);
    check("the light alone = the image", (at(&mut e, alone) / base - 1.0).abs(), 0.002);
    check("spot aimed at the centre: image × 2", (at(&mut e, spot_on) / base - 2.0).abs(), 0.002);
    let shin = 2.0 / 0.4f64.powi(4) - 2.0;
    check("highlight seen from the camera = (s + 8) / 8π (relative difference)", ((at(&mut e, shiny) - 2.0 * base) / ((shin + 8.0) / 25.1327) - 1.0).abs(), 0.002);
    println!("{}", if fails == 0 { "RELIGHT: CONFORMING" } else { "RELIGHT: DIFFERENCES" });
    Ok(())
}
