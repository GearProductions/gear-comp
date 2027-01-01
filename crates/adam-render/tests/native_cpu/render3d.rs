//! Render3D: textured, plain and projected cards (cropped, occluded), lit with shadows or not,
//! motion blur, and the data passes (depth, P, N, motion).
use super::{Cases, Fit};
use adam_engine::geo3d::LightParams;
use adam_engine::{CameraParams, CardParams, LightType, NodeKind, ProjectParams, Render3DParams};

pub fn cases(c: &mut Cases) {
    let (plate, other) = (c.plate, c.other);
    let cam = c.node(
        "Cam1",
        NodeKind::Camera(Box::new(CameraParams { translate: [0.1, -0.05, 3.0], rotate: [2.0, -3.0, 0.0], ..Default::default() })),
        &[],
    );
    let projector =
        c.node("Cam2", NodeKind::Camera(Box::new(CameraParams { translate: [0.6, 0.3, 4.0], rotate: [-4.0, 8.0, 1.0], ..Default::default() })), &[]);
    let card = |c: &mut Cases, name: &str, cp: CardParams, input: &[usize]| c.node(name, NodeKind::Card(Box::new(cp)), input);
    let c1 = card(c, "Card1", CardParams { rotate: [10.0, 25.0, 5.0], ..Default::default() }, &[plate]);
    let c2 = card(
        c,
        "Card2",
        CardParams { translate: [0.3, 0.2, -0.5], rotate: [0.0, -20.0, 0.0], scale: [1.5, 1.5, 1.0], ..Default::default() },
        &[other],
    );
    let c3 = card(c, "Card3", CardParams { translate: [-0.6, -0.4, 0.3], rotate: [30.0, 0.0, 0.0], uniform_scale: 0.4, ..Default::default() }, &[]);
    let pr =
        c.node("Project1", NodeKind::Project(Box::new(ProjectParams { crop: true, occlusion: true, ..Default::default() })), &[other, projector]);
    let c4 = card(c, "Card4", CardParams { translate: [0.0, 0.0, -1.2], scale: [3.0, 2.0, 1.0], ..Default::default() }, &[pr]);
    let sun = c.node("Light1", NodeKind::Light(Box::default()), &[]);
    let spot = c.node(
        "Light2",
        NodeKind::Light(Box::new(LightParams {
            light: LightType::Spot,
            translate: [0.5, 1.0, 2.0],
            rotate: [-25.0, 10.0, 0.0],
            color: [1.0, 0.8, 0.6],
            ..Default::default()
        })),
        &[],
    );
    let scene = c.node("Scene1", NodeKind::Scene, &[c1, c2, c3, c4, sun, spot]);
    let r3 = |c: &mut Cases, name: &str, rp: Render3DParams| c.node(name, NodeKind::Render3D(Box::new(rp)), &[other, scene, cam]);
    let plain = r3(c, "Render3D1", Render3DParams::default());
    c.check("Render3D", plain, Fit::Coverage);
    let lit = r3(c, "Render3D2", Render3DParams { lighting: true, shadows: true, ..Default::default() });
    c.check("Render3D lit", lit, Fit::Coverage);
    for pass in ["depth", "P", "N", "forward"] {
        // the nearest card's value: its edges move as the colour's do
        c.check_layer("Render3D pass", plain, pass, Fit::Coverage);
    }
    if c.full() {
        let mb = r3(c, "Render3D3", Render3DParams { motion_samples: 3, antialiasing: 2, filter: "Lanczos4".into(), ..Default::default() });
        c.check("Render3D motion blur", mb, Fit::Coverage);
        let imp =
            r3(c, "Render3D4", Render3DParams { filter: "Impulse".into(), antialiasing: 1, lighting: true, shadows: false, ..Default::default() });
        c.check("Render3D Impulse", imp, Fit::Coverage);
    }
}
