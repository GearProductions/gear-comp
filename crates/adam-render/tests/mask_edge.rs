//! MaskEdge in a graph (engine with a graphics card or the processor renderer; skipped without
//! one): a dark object out of focus in front of a blue sky, graded through its mask. The grade
//! alone draws a line along the edge; the node gives the mix of the graded object and the sky. The
//! rest of the image, a sharp edge and a mix of 0 are left to the bit.
use adam_engine::kernel::KernelParams;
use adam_engine::{Engine, MaskEdgeParams, NodeKind};

/// (600 x 300: tiles of 256, so the edge and its spread cross several of them.)
const W: u32 = 600;
const H: u32 = 300;
const OBJECT: [f32; 3] = [0.06, 0.05, 0.04];
const SKY: [f32; 3] = [0.10, 0.22, 0.45];

fn kernel(source: &str, size: (u32, u32)) -> NodeKind {
    let mut kp = KernelParams::with_source(source);
    (kp.width, kp.height) = size;
    NodeKind::Kernel(Box::new(kp))
}

/// What the grade of the object does to a colour: more contrast.
fn graded(c: [f32; 3]) -> [f32; 3] {
    c.map(|v| 6.0 * v * v)
}

struct Shot {
    e: Engine,
    grade: usize,
    edge: usize,
}

/// The object on the left, its slanted edge `width` pixels wide, and its grade through the mask.
fn shot(width: f32, mp: MaskEdgeParams) -> Option<Shot> {
    let (mut e, _, _) = adam_render::headless_engine(512).ok()?;
    let matte = format!("let m = 1.0 - smoothstep(0.0, 1.0, (G.x - 250.0 - 0.3 * G.y) / {width:?} + 0.5);");
    let v3 = |c: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]);
    let plate = format!(
        "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {{\n    {matte}\n    return vec4<f32>({} * m + {} * (1.0 - m), m);\n}}\n",
        v3(OBJECT),
        v3(SKY)
    );
    let plate = e.graph.add("Plate", kernel(&plate, (W, H)), vec![None], [0.0, 0.0]);
    let grade = "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let c = A(p);\n    return vec4<f32>(mix(c.rgb, 6.0 * c.rgb * c.rgb, c.a), c.a);\n}\n";
    let grade = e.graph.add("Graded", kernel(grade, (W, H)), vec![Some(plate)], [0.0, 100.0]);
    let edge = e.graph.add("MaskEdge1", NodeKind::MaskEdge(Box::new(mp)), vec![Some(grade), Some(plate)], [0.0, 200.0]);
    Some(Shot { e, grade, edge })
}

impl Shot {
    fn pixels(&mut self, n: usize) -> Vec<f32> {
        let f = self.e.graph.frame;
        let (w, h, px) = self.e.rgba_at(n, f, 0).expect("image");
        assert_eq!((w, h), (W as usize, H as usize));
        px
    }
}

/// Largest difference with the graded object mixed with the sky.
fn error(px: &[f32]) -> f32 {
    let object = graded(OBJECT);
    px.chunks(4).fold(0.0, |e, p| (0..3).fold(e, |e: f32, c| e.max((p[c] - object[c] * p[3] - SKY[c] * (1.0 - p[3])).abs())))
}

#[test]
fn a_blurred_edge_is_mixed_again_from_its_two_sides() {
    let Some(mut s) = shot(80.0, MaskEdgeParams { size: 60.0, ..Default::default() }) else { return };
    let (before, after) = (s.pixels(s.grade), s.pixels(s.edge));
    let (line, left) = (error(&before), error(&after));
    println!("away from the right mix: {line:.4} -> {left:.4}");
    assert!(line > 0.05, "the grade alone draws its line: {line}");
    assert!(left < line / 10.0, "{line} -> {left}");
    for (a, b) in before.chunks(4).zip(after.chunks(4)) {
        assert_eq!(a[3], b[3], "the alpha is the image's");
        if a[3] == 0.0 || a[3] == 1.0 {
            assert_eq!(a, b, "a pixel wholly on one side");
        }
    }
}

#[test]
fn a_sharp_edge_and_a_mix_of_0_change_nothing() {
    for (width, mp) in [(3.0, MaskEdgeParams::default()), (80.0, MaskEdgeParams { mix: 0.0, ..Default::default() })] {
        let Some(mut s) = shot(width, mp) else { return };
        assert!(s.pixels(s.grade) == s.pixels(s.edge), "edge of {width} pixels");
    }
}

/// Without a mask the image goes through.
#[test]
fn without_a_mask_nothing_changes() {
    let Some(mut s) = shot(80.0, MaskEdgeParams::default()) else { return };
    s.e.graph.get_mut(s.edge).unwrap().inputs[1] = None;
    assert!(s.pixels(s.grade) == s.pixels(s.edge));
}
