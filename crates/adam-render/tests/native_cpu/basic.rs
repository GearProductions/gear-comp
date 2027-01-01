//! Blur (sizes from below a pixel to the widest kernel), Glow (its octaves blurred black outside
//! the image, mip levels), Grade, the classic Grade, Sharpen, Merge (modes, a mask) and Transform
//! (filters, widened when reducing, a sharp edge, edges extended, corners, motion blur), Premult
//! and Unpremult (half and float).
use super::{Cases, Fit, RGBA_F32};
use adam_engine::{GradeClassicParams, NodeKind, PremultParams, SharpenParams, TransformParams};

pub fn cases(c: &mut Cases) {
    let rd = c.plate;
    let sizes: &[f32] = if c.full() { &[0.02, 0.7, 3.0, 25.0, 140.0] } else { &[0.02, 3.0, 140.0] };
    for (k, &size) in sizes.iter().enumerate() {
        let b = c.node(&format!("Blur{k}"), NodeKind::Blur, &[rd]);
        c.params(b)[0] = size;
        c.check(&format!("Blur {size}"), b, Fit::Exact);
    }
    // the layer styles' blur (a triangle of that half-width) and spread (the alpha grown round)
    for (k, (style, size)) in [(1.0, 0.6), (1.0, 7.0), (2.0, 5.0)].into_iter().enumerate() {
        let b = c.node(&format!("BlurStyle{k}"), NodeKind::Blur, &[rd]);
        c.params(b)[0] = size;
        c.params(b)[3] = style;
        c.check(&format!("Blur style {style} size {size}"), b, Fit::Exact);
    }
    let g = c.node("Glow1", NodeKind::Glow(Box::default()), &[rd]);
    c.check("Glow", g, Fit::Exact);
    let gr = c.node("Grade1", NodeKind::Grade, &[rd, rd]);
    c.params(gr)[..9].copy_from_slice(&[0.02, 0.9, 0.05, 1.3, 1.1, 0.01, 2.2, 0.8, 0.0]);
    c.check("Grade", gr, Fit::Exact);
    let cg = GradeClassicParams { gamma: [2.2, 1.8, 0.7, 1.0], gain: [1.3; 4], lift: [0.05; 4], unpremult: true, ..Default::default() };
    let ng = c.node("Grade2", NodeKind::GradeClassic(Box::new(cg.clone())), &[rd]);
    c.check("classic Grade", ng, Fit::Exact);
    let rv = c.node("Grade3", NodeKind::GradeClassic(Box::new(GradeClassicParams { reverse: true, alpha: true, black_clamp: false, ..cg })), &[rd]);
    c.check("classic Grade reverse", rv, Fit::Exact);
    let sh = c.node("Sharpen1", NodeKind::Sharpen(Box::new(SharpenParams { amount: 1.5, mix: 0.6, ..Default::default() })), &[rd]);
    c.check("Sharpen", sh, Fit::Exact);
    let modes: &[f32] = if c.full() { &[0.0, 2.0, 3.0, 4.0, 9.0, 18.0, 22.0, 27.0] } else { &[0.0, 9.0, 22.0] };
    for (k, &mode) in modes.iter().enumerate() {
        // A and B images, not computed by other kernels: their own last-bit differences would add up
        let m = c.node(&format!("Merge{k}"), NodeKind::Merge, &[c.other, rd, c.other]);
        let p = c.params(m);
        p[0] = mode;
        p[1] = 0.7;
        c.check(&format!("Merge mode {mode}"), m, Fit::Exact);
    }
    for (k, invert) in [false, true].into_iter().enumerate() {
        let pp = || Box::new(PremultParams { all_layers: true, invert });
        let pm = c.node(&format!("Premult{k}"), NodeKind::Premult(pp()), &[c.other]);
        c.check(&format!("Premult invert {invert}"), pm, Fit::Exact);
        c.check_layer(&format!("Premult invert {invert}"), pm, RGBA_F32, Fit::Exact);
        let um = c.node(&format!("Unpremult{k}"), NodeKind::Unpremult(pp()), &[c.other]);
        c.check(&format!("Unpremult invert {invert}"), um, Fit::Exact);
        c.check_layer(&format!("Unpremult invert {invert}"), um, RGBA_F32, Fit::Exact);
    }
    let xf = |rotate: f32, scale: [f32; 2], filter: &str| TransformParams {
        rotate,
        scale,
        translate: [13.3, -7.6],
        filter: filter.into(),
        ..Default::default()
    };
    let mut xfs = vec![
        ("rotate", xf(17.0, [1.2, 0.9], "Cubic")),
        ("reduce", xf(-33.0, [0.4, 0.3], "Cubic")),
        ("Impulse", xf(5.0, [2.5, 2.5], "Impulse")),
        ("motion blur", TransformParams { motion_samples: 4, ..xf(9.0, [1.0, 1.0], "Cubic") }),
    ];
    if c.full() {
        xfs.push(("offset", TransformParams { translate: [40.5, 0.0], ..Default::default() }));
        xfs.push(("edges extended", TransformParams { black_outside: false, ..xf(12.0, [0.8, 1.1], "Cubic") }));
        xfs.push(("corners", TransformParams { corners: Some([[10.0, 20.0], [650.0, 5.0], [690.0, 380.0], [30.0, 300.0]]), ..Default::default() }));
        for f in ["Rifman", "Mitchell", "Parzen", "Notch", "Lanczos4", "Lanczos6", "Sinc4"] {
            xfs.push((f, xf(23.0, [0.7, 1.3], f)));
        }
    }
    for (k, (name, p)) in xfs.into_iter().enumerate() {
        let nearest = p.filter == "Impulse";
        let t = c.node(&format!("Transform{k}"), NodeKind::Transform(Box::new(p)), &[rd]);
        c.check(&format!("Transform {name}"), t, Fit::Resampled { nearest });
    }
}
