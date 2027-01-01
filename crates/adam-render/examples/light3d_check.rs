//! light3d_check: Light nodes lighting a Render3D on the GPU. A grey card facing the camera
//! (normal +z): a directional light from the front keeps it (N·L = 1), at 60° halves it, with
//! 0.1 ambient adds 0.1; a point light at its full-strength distance keeps it, twice as far a
//! quarter; a spot aimed at it keeps it, turned away leaves black; a small card in front casts its
//! shadow (ambient only there), not without shadows; lighting off: the image as before.
use adam_engine::geo3d::{self, LightParams};
use adam_engine::{CameraParams, CardParams, LightType, NodeKind, Render3DParams};

const W: u32 = 640;
const H: u32 = 360;

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let grey = e.graph.add("Grey", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program: "r = 0.5; g = 0.5; b = 0.5; a = 1".into(), ..Default::default() })), vec![Some(rd), None], [0.0, 0.0]);
    let cam = e.graph.add("Camera", NodeKind::Camera(Box::new(CameraParams { translate: [0.0, 0.0, 1.0], focal: 24.576, ..Default::default() })), vec![], [0.0, 0.0]);
    let wall = e.graph.add("Wall", NodeKind::Card(Box::new(CardParams { uniform_scale: 3.0, ..Default::default() })), vec![Some(grey)], [0.0, 0.0]);
    let blocker = e.graph.add("Blocker", NodeKind::Card(Box::new(CardParams { translate: [0.0, 0.0, 0.2], uniform_scale: 0.1, ..Default::default() })), vec![Some(grey)], [0.0, 0.0]);
    let render = |e: &mut adam_engine::Engine, lp: Option<LightParams>, rp: Render3DParams, with_blocker: bool| {
        let mut ins = vec![Some(wall)];
        if with_blocker {
            ins.push(Some(blocker));
        }
        if let Some(lp) = lp {
            ins.push(Some(e.graph.add("Light", NodeKind::Light(Box::new(lp)), vec![None], [0.0, 0.0])));
        }
        let scene = e.graph.add("Scene", NodeKind::Scene, ins, [0.0, 0.0]);
        e.graph.add("Render3D", NodeKind::Render3D(Box::new(rp)), vec![None, Some(scene), Some(cam)], [0.0, 0.0])
    };
    let lit = Render3DParams { lighting: true, ambient: 0.0, ..Default::default() };
    let dirl = |ry: f32| LightParams { light: LightType::Directional, translate: [0.0, 0.0, 3.0], rotate: [0.0, ry, 0.0], ..Default::default() };
    let front = render(&mut e, Some(dirl(0.0)), lit.clone(), false);
    let sixty = render(&mut e, Some(dirl(60.0)), lit.clone(), false);
    let amb = render(&mut e, Some(dirl(0.0)), Render3DParams { ambient: 0.1, ..lit.clone() }, false);
    let pointl = |z: f32| LightParams { light: LightType::Point, translate: [0.0, 0.0, z], falloff_ref: 2.0, ..Default::default() };
    let near = render(&mut e, Some(pointl(2.0)), lit.clone(), false);
    let far = render(&mut e, Some(pointl(4.0)), lit.clone(), false);
    let spotl = |ry: f32| LightParams { light: LightType::Spot, translate: [0.0, 0.0, 2.0], rotate: [0.0, ry, 0.0], cone: 30.0, softness: 0.0, falloff_ref: 0.0, ..Default::default() };
    let spot_on = render(&mut e, Some(spotl(0.0)), lit.clone(), false);
    let spot_off = render(&mut e, Some(spotl(90.0)), lit.clone(), false);
    let shadow = render(&mut e, Some(dirl(45.0)), lit.clone(), true);
    let no_shadow = render(&mut e, Some(dirl(45.0)), Render3DParams { shadows: false, ..lit.clone() }, true);
    let unlit = render(&mut e, Some(dirl(60.0)), Render3DParams::default(), false);
    // two lights: their contributions add up (front 0.5 + 60° 0.25 = 0.75), each read whole
    let two = {
        let l1 = e.graph.add("Light", NodeKind::Light(Box::new(dirl(0.0))), vec![None], [0.0, 0.0]);
        let l2 = e.graph.add("Light", NodeKind::Light(Box::new(LightParams { color: [1.0, 0.0, 0.0], ..dirl(60.0) })), vec![None], [0.0, 0.0]);
        let scene = e.graph.add("Scene", NodeKind::Scene, vec![Some(wall), Some(l1), Some(l2)], [0.0, 0.0]);
        e.graph.add("Render3D", NodeKind::Render3D(Box::new(lit.clone())), vec![None, Some(scene), Some(cam)], [0.0, 0.0])
    };
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    let mut fails = 0;
    let mut check = |name: &str, v: f64, tol: f64| {
        let ok = v <= tol;
        fails += (!ok) as usize;
        println!("{name}: {v:.6} (tolerance {tol}) {}", if ok { "OK" } else { "DIFFERS" });
    };
    let c = geo3d::camera_of(&e.graph, cam).unwrap();
    let px = |p: [f64; 3]| {
        let (q, _) = c.project(p, W, H).unwrap();
        (q[0] as i32, (H as f64 - q[1]) as i32)
    };
    let at = |e: &mut adam_engine::Engine, n, (x, y): (i32, i32)| e.read_luma(n, x, y, x + 1, y + 1).data[0] as f64;
    // a point of the wall off the centre (clear of the blocker)
    let mid = px([0.0, 0.2, 0.0]);
    // the blocker's shadow on the wall (z = 0), along the light's real direction
    let l = geo3d::LightInst::of(0, &dirl(45.0), &dirl(45.0).matrix()).dir;
    let t = 0.2 / l[2];
    let sh = px([-t * l[0], -t * l[1], 0.0]);
    let clear = px([t * l[0], t * l[1], 0.0]);
    println!("direction of the light: {l:?}");
    if std::env::var_os("LIGHT_DEBUG").is_some() {
        let row = |e: &mut adam_engine::Engine, n| e.read_luma(n, 0, sh.1, W as i32, sh.1 + 1).data;
        let (a, b) = (row(&mut e, shadow), row(&mut e, no_shadow));
        let dark: Vec<usize> = (0..W as usize).filter(|&x| a[x] < b[x] - 0.1).collect();
        println!("dark pixels (shadow): {:?}…{:?} ({}), sh = {sh:?}, clear = {clear:?}, centre = {:?}", dark.first(), dark.last(), dark.len(), px([0.0, 0.0, 0.0]));
    }
    check("from the front: grey unchanged (0.5)", (at(&mut e, front, mid) - 0.5).abs(), 0.002);
    check("at 60°: half (0.25)", (at(&mut e, sixty, mid) - 0.25).abs(), 0.002);
    check("ambient 0.1: 0.5 × 1.1", (at(&mut e, amb, mid) - 0.55).abs(), 0.002);
    check("point light at its distance: 0.5", (at(&mut e, near, px([0.0, 0.0, 0.0])) - 0.5).abs(), 0.002);
    check("twice as far: 0.125", (at(&mut e, far, px([0.0, 0.0, 0.0])) - 0.125).abs(), 0.002);
    check("spot aimed at it: 0.5", (at(&mut e, spot_on, px([0.0, 0.0, 0.0])) - 0.5).abs(), 0.002);
    check("spot turned away: black", at(&mut e, spot_off, px([0.0, 0.0, 0.0])).abs(), 0.002);
    check("shadow of the small card: black (ambient 0)", at(&mut e, shadow, sh).abs(), 0.002);
    check("without shadows: lit (0.5 × cos 45°)", (at(&mut e, no_shadow, sh) - 0.5 * 45f64.to_radians().cos()).abs(), 0.003);
    check("out of the shadow: lit", (at(&mut e, shadow, clear) - 0.5 * 45f64.to_radians().cos()).abs(), 0.003);
    check("lighting off: the image (0.5)", (at(&mut e, unlit, mid) - 0.5).abs(), 0.002);
    // second light red only: (0.5 + 0.25, 0.5, 0.5) → luminance from the ACEScg weights
    let expect = 0.272229 * 0.75 + 0.674082 * 0.5 + 0.0536895 * 0.5;
    check("two lights: each read whole (the 2nd red, at 60°)", (at(&mut e, two, mid) - expect).abs(), 0.002);
    println!("{}", if fails == 0 { "3D LIGHTS: CONFORMING" } else { "3D LIGHTS: DIFFERENCES" });
    Ok(())
}
