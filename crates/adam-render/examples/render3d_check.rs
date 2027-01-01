//! render3d_check: Camera + Card + Scene + Render3D on the GPU. Checks: (1) a card filling the
//! frame gives back its image; (2) a turned card equals a CornerPin through its projected
//! corners (same homography, same filter; inside the card); (3) depth order of two cards
//! whatever their order in the Scene, composited over "bg"; (4) clipping planes; (5) Axis on a
//! card and as a camera's parent; (6) Project: an image projected from the render camera
//! gives itself back, and a card between the projector and the wall shadows it (occlusion).
use adam_engine::geo3d::{self, CardInst};
use adam_engine::{AxisParams, CameraParams, CardParams, CornerPinParams, NodeKind, ProjectParams, Render3DParams};

const W: u32 = 960;
const H: u32 = 540;

fn mad(a: &adam_engine::tracker::Region, b: &adam_engine::tracker::Region) -> f64 {
    a.data.iter().zip(&b.data).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / a.data.len() as f64
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let expr = |e: &mut adam_engine::Engine, program: &str| e.graph.add("Tex", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program: program.into(), ..Default::default() })), vec![Some(rd), None], [0.0, 100.0]);
    let tex = expr(&mut e, "l = 0.5 + 0.2 * sin(x * 0.21 + 1.3) * cos(y * 0.17) + 0.15 * sin((x + y) * 0.03) + 0.1 * cos(x * 0.05 - y * 0.11)\nr = l; g = l * 0.9; b = 1 - l; a = 1");
    let red = expr(&mut e, "r = 1; g = 0; b = 0; a = 1");
    let blue_half = expr(&mut e, "r = 0; g = 0; b = 0.5; a = 0.5");
    let grey = expr(&mut e, "r = 0.2; g = 0.2; b = 0.2; a = 1");
    // camera at z = 1, focal = aperture: a 1-unit card at z = 0 fills the width
    let cp = CameraParams { translate: [0.0, 0.0, 1.0], focal: 24.576, ..Default::default() };
    let cam = e.graph.add("Camera", NodeKind::Camera(Box::new(cp.clone())), vec![], [0.0, 0.0]);
    let card = |e: &mut adam_engine::Engine, img, p: CardParams| e.graph.add("Card", NodeKind::Card(Box::new(p)), vec![Some(img)], [0.0, 0.0]);
    let render = |e: &mut adam_engine::Engine, bg: Option<usize>, scn| e.graph.add("Render3D", NodeKind::Render3D(Box::new(Render3DParams::default())), vec![bg, Some(scn), Some(cam)], [0.0, 0.0]);
    // (1) facing card
    let c1 = card(&mut e, tex, CardParams::default());
    let r1 = render(&mut e, Some(grey), c1);
    // (2) turned card, against a CornerPin through its projected corners
    let turned = CardParams { translate: [0.05, -0.03, -0.4], rotate: [18.0, -25.0, 7.0], ..Default::default() };
    let c2 = card(&mut e, tex, turned.clone());
    let r2 = render(&mut e, None, c2);
    let inst = CardInst { node: c2, world: turned.matrix(), image: Some(tex), size: (W, H), proj: None };
    let camv = cp.at(1);
    let to = inst.corners().map(|p| {
        let (q, _) = camv.project(p, W, H).unwrap();
        [q[0] as f32, q[1] as f32]
    });
    let pin = e.graph.add("CornerPin", NodeKind::CornerPin(Box::new(CornerPinParams { to, from: CornerPinParams::corners(W, H), set: true, ..Default::default() })), vec![Some(tex)], [0.0, 0.0]);
    // (3) a red card behind a half-transparent blue one, given in both Scene orders
    let back = card(&mut e, red, CardParams { translate: [0.0, 0.0, -0.5], ..Default::default() });
    let front = card(&mut e, blue_half, CardParams { translate: [0.1, 0.0, -0.2], uniform_scale: 0.4, ..Default::default() });
    let s_a = e.graph.add("Scene", NodeKind::Scene, vec![Some(back), Some(front)], [0.0, 0.0]);
    let s_b = e.graph.add("Scene", NodeKind::Scene, vec![Some(front), Some(back)], [0.0, 0.0]);
    let r3a = render(&mut e, Some(grey), s_a);
    let r3b = render(&mut e, Some(grey), s_b);
    // (5) Axis: on a card, and as the parent of a camera
    let ax = e.graph.add("Axis", NodeKind::Axis(Box::new(AxisParams { translate: [0.3, 0.2, -0.5], ..Default::default() })), vec![Some(c2)], [0.0, 0.0]);
    let r5a = render(&mut e, None, ax);
    let moved = card(&mut e, tex, CardParams { translate: [0.35, 0.17, -0.9], ..turned.clone() });
    let r5b = render(&mut e, None, moved);
    let cam_ax = e.graph.add("Axis", NodeKind::Axis(Box::new(AxisParams { translate: [0.0, 0.0, 0.5], ..Default::default() })), vec![], [0.0, 0.0]);
    let cam_child = e.graph.add("Camera", NodeKind::Camera(Box::new(cp.clone())), vec![Some(cam_ax)], [0.0, 0.0]);
    let cam_far = e.graph.add("Camera", NodeKind::Camera(Box::new(CameraParams { translate: [0.0, 0.0, 1.5], ..cp.clone() })), vec![], [0.0, 0.0]);
    let rnd = |e: &mut adam_engine::Engine, scn, c| e.graph.add("Render3D", NodeKind::Render3D(Box::new(Render3DParams::default())), vec![None, Some(scn), Some(c)], [0.0, 0.0]);
    let r5c = rnd(&mut e, c1, cam_child);
    let r5d = rnd(&mut e, c1, cam_far);
    // (6) projection from the render camera onto a large card behind: the image itself
    let proj_self = e.graph.add("Project", NodeKind::Project(Box::new(ProjectParams::default())), vec![Some(tex), Some(cam)], [0.0, 0.0]);
    let wall_self = card(&mut e, proj_self, CardParams { translate: [0.0, 0.0, -1.0], uniform_scale: 3.0, ..Default::default() });
    let r6a = render(&mut e, None, wall_self);
    // projector in front of a wall, a small plain card between them; seen from the side
    let projector = e.graph.add("Camera", NodeKind::Camera(Box::new(CameraParams { translate: [0.0, 0.0, 5.0], focal: 24.576, ..Default::default() })), vec![], [0.0, 0.0]);
    let side = e.graph.add("Camera", NodeKind::Camera(Box::new(CameraParams { translate: [6.0, 0.0, 5.0], rotate: [0.0, 6f32.atan2(5.0).to_degrees(), 0.0], focal: 24.576, ..Default::default() })), vec![], [0.0, 0.0]);
    let prj = |e: &mut adam_engine::Engine, occlusion: bool| {
        let p = e.graph.add("Project", NodeKind::Project(Box::new(ProjectParams { occlusion, ..Default::default() })), vec![Some(tex), Some(projector)], [0.0, 0.0]);
        let wall = e.graph.add("Card", NodeKind::Card(Box::new(CardParams { uniform_scale: 4.0, ..Default::default() })), vec![Some(p)], [0.0, 0.0]);
        let blocker = e.graph.add("Card", NodeKind::Card(Box::new(CardParams { translate: [0.0, 0.0, 2.5], uniform_scale: 0.5, ..Default::default() })), vec![], [0.0, 0.0]);
        let scn = e.graph.add("Scene", NodeKind::Scene, vec![Some(wall), Some(blocker)], [0.0, 0.0]);
        e.graph.add("Render3D", NodeKind::Render3D(Box::new(Render3DParams::default())), vec![Some(grey), Some(scn), Some(side)], [0.0, 0.0])
    };
    let r6_occ = prj(&mut e, true);
    let r6_all = prj(&mut e, false);
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    let mut fails = 0;
    let mut check = |name: &str, v: f64, tol: f64| {
        let ok = v <= tol;
        fails += (!ok) as usize;
        println!("{name}: {v:.6} (tolerance {tol}) {}", if ok { "OK" } else { "DIFFERS" });
    };
    let full = |e: &mut adam_engine::Engine, n| e.read_luma(n, 0, 0, W as i32, H as i32);
    check("card facing the camera = input image (mean difference)", mad(&full(&mut e, r1), &full(&mut e, tex)), 1e-4);
    // inside the turned card: a box around the centre of its projection
    let (cx, cy) = ((to.iter().map(|p| p[0]).sum::<f32>() / 4.0) as i32, (H as f32 - to.iter().map(|p| p[1]).sum::<f32>() / 4.0) as i32);
    let inner = |e: &mut adam_engine::Engine, n| e.read_luma(n, cx - 120, cy - 80, cx + 120, cy + 80);
    check("turned card = CornerPin by its corners (mean difference)", mad(&inner(&mut e, r2), &inner(&mut e, pin)), 1e-4);
    let a = full(&mut e, r3a);
    let b = full(&mut e, r3b);
    check("depth order independent of the Scene (mean difference)", mad(&a, &b), 1e-6);
    // pixel in both cards: blue (alpha 0.5, premultiplied 0.5) over red → luma of (1·0.5, 0, 0.5)
    let at = |r: &adam_engine::tracker::Region, x: i32, y: i32| r.data[(y * W as i32 + x) as usize];
    let lum = |c: [f32; 3]| 0.272229 * c[0] + 0.674082 * c[1] + 0.0536895 * c[2];
    let expect_both = lum([0.5, 0.0, 0.5]);
    let front_px = geo3d::camera_of(&e.graph, cam).unwrap().project([0.1, 0.0, -0.2], W, H).unwrap().0;
    let (fx, fy) = (front_px[0] as i32, (H as f64 - front_px[1]) as i32);
    check("half-transparent blue in front of the red", (at(&a, fx, fy) - expect_both).abs() as f64, 1e-3);
    check("background visible outside the cards", (at(&a, 5, 5) - lum([0.2, 0.2, 0.2])).abs() as f64, 1e-4);
    // (4) clipping: far plane before the cards → only the background
    if let Some(NodeKind::Camera(c)) = e.graph.get_mut(cam).map(|n| &mut n.kind) {
        c.far = 1.1;
    }
    e.graph.rehash(&e.sources);
    let clipped = full(&mut e, r3a);
    check("far plane: the back card disappears", (at(&clipped, 200, H as i32 / 2) - lum([0.2, 0.2, 0.2])).abs() as f64, 1e-4);
    if let Some(NodeKind::Camera(c)) = e.graph.get_mut(cam).map(|n| &mut n.kind) {
        c.far = 10000.0;
    }
    e.graph.rehash(&e.sources);
    check("Axis on a card = card moved (mean difference)", mad(&full(&mut e, r5a), &full(&mut e, r5b)), 1e-5);
    check("Axis parent of a camera = camera moved (mean difference)", mad(&full(&mut e, r5c), &full(&mut e, r5d)), 1e-5);
    check("projection from the render camera = the image (mean difference)", mad(&full(&mut e, r6a), &full(&mut e, tex)), 1e-4);
    // the wall's centre is in the blocker's shadow; a point off the shadow receives the image
    let sidec = geo3d::camera_of(&e.graph, side).unwrap();
    let projc = geo3d::camera_of(&e.graph, projector).unwrap();
    let px = |p: [f64; 3]| {
        let (q, _) = sidec.project(p, W, H).unwrap();
        (q[0] as i32, (H as f64 - q[1]) as i32)
    };
    let (ox, oy) = px([0.0, 0.0, 0.0]);
    let occ = full(&mut e, r6_occ);
    let all = full(&mut e, r6_all);
    let texi = full(&mut e, tex);
    check("cast shadow: centre of the wall without projection (background)", (at(&occ, ox, oy) - lum([0.2, 0.2, 0.2])).abs() as f64, 1e-3);
    // without occlusion, the projector's centre pixel lands there
    check("without occlusion: the centre receives the image", (at(&all, ox, oy) - at(&texi, W as i32 / 2, H as i32 / 2)).abs() as f64, 0.03);
    let lit = [1.0, 0.5, 0.0];
    let (lx, ly) = px(lit);
    let (pq, _) = projc.project(lit, W, H).unwrap();
    let expect = at(&texi, pq[0] as i32, (H as f64 - pq[1]) as i32);
    check("out of the shadow: the wall receives the image", (at(&occ, lx, ly) - expect).abs() as f64, 0.03);
    // (7) data passes of the turned card: P reprojects onto its pixel, depth is its camera
    // depth, N is the card's normal turned towards the camera; nothing outside
    let (pw, ph, pp) = e.read_pixels(r2, "P", cx - 120, cy - 80, cx + 120, cy + 80);
    let (_, _, dp) = e.read_pixels(r2, "depth", cx - 120, cy - 80, cx + 120, cy + 80);
    let (_, _, np) = e.read_pixels(r2, "N", cx - 120, cy - 80, cx + 120, cy + 80);
    let (mut e_px, mut e_d, mut e_n) = (0.0f64, 0.0f64, 0.0f64);
    let m = turned.matrix();
    let nrm = {
        let v = [m[0][2], m[1][2], m[2][2]];
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        v.map(|x| x / l)
    };
    for y in 0..ph {
        for x in 0..pw {
            let i = (y * pw + x) as usize;
            let p = [pp[i][0] as f64, pp[i][1] as f64, pp[i][2] as f64];
            let (q, d) = camv.project(p, W, H).unwrap();
            let (ex, ey) = ((cx - 120 + x) as f64 + 0.5, H as f64 - ((cy - 80 + y) as f64 + 0.5));
            e_px = e_px.max((q[0] - ex).hypot(q[1] - ey));
            e_d = e_d.max((dp[i][0] as f64 - d).abs());
            // facing the camera at (0, 0, 1)
            let s = if (0..3).map(|k| nrm[k] * ([0.0, 0.0, 1.0][k] - p[k])).sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
            e_n = e_n.max((0..3).map(|k| (np[i][k] as f64 - s * nrm[k]).abs()).fold(0.0, f64::max));
        }
    }
    check("pass P: each point falls back on its pixel (max difference, px)", e_px, 0.02);
    check("pass depth = camera depth of the point (max difference)", e_d, 1e-4);
    check("pass N = normal of the card towards the camera (max difference)", e_n, 1e-4);
    let r2i = e.graph.add("Render3D", NodeKind::Render3D(Box::new(Render3DParams { depth_style: "inverse".into(), ..Default::default() })), vec![None, Some(c2), Some(cam)], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let (_, _, di) = e.read_pixels(r2i, "depth", cx - 120, cy - 80, cx + 120, cy + 80);
    check("pass depth inverse = 1 / depth (max relative difference)", di.iter().zip(&dp).map(|(a, b)| ((a[0] * b[0]) as f64 - 1.0).abs()).fold(0.0, f64::max), 1e-5);
    let (_, _, out) = e.read_pixels(r2, "P", 2, 2, 4, 4);
    check("passes: nothing outside the cards", out.iter().map(|v| v.iter().map(|x| x.abs()).fold(0.0f32, f32::max)).fold(0.0f32, f32::max) as f64, 0.0);
    // (8) a red card sliding along x by 0.1 per frame (keys from −2 to 4: steady speed)
    let black = expr(&mut e, "r = 0; g = 0; b = 0; a = 1");
    let slide = card(&mut e, red, CardParams { translate: [0.0, 0.0, -0.4], uniform_scale: 0.3, ..Default::default() });
    {
        let mut cv = adam_engine::anim::Curve::default();
        for k in -2..=4 {
            cv.set_key(k as f32, 0.1 * k as f32);
        }
        e.graph.get_mut(slide).unwrap().anim.insert("/kind/Card/translate/0".into(), cv);
    }
    let r8 = render(&mut e, Some(black), slide);
    let r8b = e.graph.add("Render3D", NodeKind::Render3D(Box::new(Render3DParams { motion_samples: 32, shutter: 1.0, shutter_offset: -0.5, ..Default::default() })), vec![Some(black), Some(slide), Some(cam)], [0.0, 0.0]);
    let r8s = e.graph.add("Render3D", NodeKind::Render3D(Box::new(Render3DParams { motion_samples: 32, shutter: 1.0, shutter_offset: -0.5, ..Default::default() })), vec![Some(grey), Some(c1), Some(cam)], [0.0, 0.0]);
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    let camf = geo3d::camera_of(&e.graph, cam).unwrap();
    let pix = |p: [f64; 3]| camf.project(p, W, H).unwrap().0;
    let (c0, c1p, cm) = (pix([0.1, 0.0, -0.4]), pix([0.2, 0.0, -0.4]), pix([0.0, 0.0, -0.4]));
    let (mx, my) = (c0[0] as i32, (H as f64 - c0[1]) as i32);
    let (_, _, fw) = e.read_pixels(r8, "forward", mx, my, mx + 1, my + 1);
    check("pass forward: motion towards the next frame (difference, px)", ((fw[0][0] as f64 - (c1p[0] - c0[0])).abs()).max((fw[0][1] as f64 - (c1p[1] - c0[1])).abs()), 0.01);
    check("pass forward: towards the previous frame (difference, px)", ((fw[0][2] as f64 - (cm[0] - c0[0])).abs()).max((fw[0][3] as f64 - (cm[1] - c0[1])).abs()), 0.01);
    check("motion blur of a still scene = no blur (mean difference)", mad(&full(&mut e, r8s), &full(&mut e, r1)), 1e-5);
    // blurred: same total light along the row, edges spread over one frame of motion
    let row = |e: &mut adam_engine::Engine, n| e.read_luma(n, 0, my, W as i32, my + 1).data;
    let (sharp, blur) = (row(&mut e, r8), row(&mut e, r8b));
    let (ss, sb) = (sharp.iter().sum::<f32>() as f64, blur.iter().sum::<f32>() as f64);
    check("motion blur: light kept along the row (relative difference)", (sb / ss - 1.0).abs(), 0.01);
    // expected: the sharp row averaged over the 32 instants (shifted by the motion, the card
    // moving at constant speed; linear interpolation between pixels)
    let speed = c1p[0] - c0[0];
    let at = |r: &[f32], x: f64| {
        let x0 = x.floor();
        let i = x0 as i64;
        let g = |i: i64| if i < 0 || i >= r.len() as i64 { 0.0 } else { r[i as usize] as f64 };
        g(i) + (g(i + 1) - g(i)) * (x - x0)
    };
    let expect: Vec<f64> = (0..W as usize).map(|x| (0..32).map(|k| at(&sharp, x as f64 - speed * ((k as f64 + 0.5) / 32.0 - 0.5))).sum::<f64>() / 32.0).collect();
    let dev = blur.iter().zip(&expect).map(|(a, b)| (*a as f64 - b).abs()).sum::<f64>() / W as f64;
    check("motion blur = sharp image averaged along the motion (mean difference)", dev, 2e-3);
    // the image again after the passes were viewed (viewer: rgba, depth, forward, rgba)
    let before = full(&mut e, r1);
    for layer in ["depth", "forward", "P", "N"] {
        let _ = e.read_pixels(r1, layer, 0, 0, W as i32, H as i32);
    }
    check("rgba viewed again after the passes = rgba before (mean difference)", mad(&full(&mut e, r1), &before), 0.0);
    println!("{}", if fails == 0 { "RENDER3D: CONFORMING" } else { "RENDER3D: DIFFERENCES" });
    Ok(())
}
