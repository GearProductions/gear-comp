//! warp_digest: fingerprint of several warps (Transform with each filter, free corners,
//! CornerPin, Reformat), to check that a change of the warp kernel leaves them bit for bit
//! unchanged (run before and after, compare the printed lines).
use adam_engine::{CornerPinParams, NodeKind, ReformatParams, TransformParams};

const W: u32 = 700;
const H: u32 = 400;

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let program = "l = 0.5 + 0.3 * sin(x * 0.37) * cos(y * 0.23) + 0.2 * step(0.5, fract(x / 37 + y / 53))
r = l; g = l * 0.8; b = 1 - l; a = 0.5 + 0.5 * sin(x * 0.05)"
        .to_string();
    let src = e.graph.add("Tex", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program, ..Default::default() })), vec![Some(rd), None], [0.0, 100.0]);
    let mut nodes = Vec::new();
    for f in adam_engine::warp::FILTERS {
        for (rot, sc, bo) in [(17.0f32, [0.7f32, 1.3f32], true), (0.0, [1.0, 1.0], true), (-33.0, [2.4, 0.4], false)] {
            let tp = TransformParams { translate: [13.25, -7.5], rotate: rot, scale: sc, filter: f.to_string(), black_outside: bo, ..Default::default() };
            nodes.push((format!("transform {f} {rot} {sc:?} {bo}"), e.graph.add("T", NodeKind::Transform(Box::new(tp)), vec![Some(src)], [0.0, 0.0])));
        }
    }
    let quad = [[40.0f32, 30.0], [690.0, 60.0], [620.0, 380.0], [10.0, 350.0]];
    nodes.push(("corners".into(), e.graph.add("T", NodeKind::Transform(Box::new(TransformParams { corners: Some(quad), ..Default::default() })), vec![Some(src)], [0.0, 0.0])));
    let cp = CornerPinParams { to: quad, from: CornerPinParams::corners(W, H), set: true, ..Default::default() };
    nodes.push(("cornerpin".into(), e.graph.add("C", NodeKind::CornerPin(Box::new(cp)), vec![Some(src)], [0.0, 0.0])));
    let rf = ReformatParams { mode: "size".into(), width: 512, height: 512, ..Default::default() };
    nodes.push(("reformat".into(), e.graph.add("R", NodeKind::Reformat(Box::new(rf)), vec![Some(src)], [0.0, 0.0])));
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    for (name, n) in nodes {
        let (w, h) = e.graph.size(n, &e.sources);
        let img = e.read_luma(n, 0, 0, w as i32, h as i32);
        // FNV-1a over the bits of every value
        let mut hs: u64 = 0xcbf29ce484222325;
        for v in &img.data {
            for b in v.to_bits().to_le_bytes() {
                hs = (hs ^ b as u64).wrapping_mul(0x100000001b3);
            }
        }
        println!("{name}: {hs:016x}");
    }
    Ok(())
}
