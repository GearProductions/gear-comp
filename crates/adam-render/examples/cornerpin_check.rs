//! cornerpin_check: the CornerPin node rendered on the GPU. Checks: (1) image corners → a quad
//! gives the same image as the Transform free corners (same homography); (2) a pure offset of
//! the four points equals a Transform translation; (3) CornerPin then its inverse gives back the
//! image (centre, resampling twice); (4) the "from" quad: from = to gives the image unchanged.
use adam_engine::{CornerPinParams, NodeKind, TransformParams};

const W: u32 = 1024;
const H: u32 = 576;

fn mad(a: &adam_engine::tracker::Region, b: &adam_engine::tracker::Region) -> f64 {
    a.data.iter().zip(&b.data).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / a.data.len() as f64
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let program = "l = 0.5 + 0.2 * sin(x * 0.21 + 1.3) * cos(y * 0.17) + 0.15 * sin((x + y) * 0.03) + 0.1 * cos(x * 0.05 - y * 0.11)
r = l; g = l; b = l; a = 1"
        .to_string();
    let src = e.graph.add("Tex", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program, ..Default::default() })), vec![Some(rd), None], [0.0, 100.0]);
    let quad = [[60.0f32, 40.0], [990.0, 90.0], [930.0, 520.0], [110.0, 500.0]];
    let corners = CornerPinParams::corners(W, H);
    let cp = |e: &mut adam_engine::Engine, to, from, invert, input| {
        let p = CornerPinParams { to, from, set: true, invert, ..Default::default() };
        e.graph.add("CornerPin", NodeKind::CornerPin(Box::new(p)), vec![Some(input)], [0.0, 200.0])
    };
    let a1 = cp(&mut e, quad, corners, false, src);
    let t1 = e.graph.add("Transform", NodeKind::Transform(Box::new(TransformParams { corners: Some(quad), ..Default::default() })), vec![Some(src)], [0.0, 200.0]);
    let off = corners.map(|p| [p[0] + 23.25, p[1] - 11.5]);
    let a2 = cp(&mut e, off, corners, false, src);
    let t2 = e.graph.add("Transform", NodeKind::Transform(Box::new(TransformParams { translate: [23.25, -11.5], ..Default::default() })), vec![Some(src)], [0.0, 200.0]);
    let a3 = cp(&mut e, quad, corners, true, a1);
    let a4 = cp(&mut e, quad, quad, false, src);
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    let full = |e: &mut adam_engine::Engine, n| e.read_luma(n, 0, 0, W as i32, H as i32);
    let centre = |e: &mut adam_engine::Engine, n| e.read_luma(n, 312, 188, 712, 388);
    let checks = [
        ("image corners → quad = free transform", mad(&full(&mut e, a1), &full(&mut e, t1)), 1e-4),
        ("offset of the four points = translation", mad(&full(&mut e, a2), &full(&mut e, t2)), 1e-4),
        ("CornerPin then its inverse = original image (centre)", mad(&centre(&mut e, a3), &centre(&mut e, src)), 0.01),
        ("from = to: image unchanged", mad(&full(&mut e, a4), &full(&mut e, src)), 1e-4),
    ];
    if std::env::var_os("CP_DETAIL").is_some() {
        let (a, b) = (full(&mut e, a2), full(&mut e, t2));
        let mut rows = vec![0f64; H as usize];
        let mut cols = vec![0f64; W as usize];
        for y in 0..H as usize {
            for x in 0..W as usize {
                let d = (a.data[y * W as usize + x] - b.data[y * W as usize + x]).abs() as f64;
                rows[y] += d;
                cols[x] += d;
            }
        }
        let top = |v: &[f64]| { let mut i: Vec<usize> = (0..v.len()).collect(); i.sort_by(|p, q| v[*q].total_cmp(&v[*p])); i.into_iter().take(6).map(|k| (k, v[k])).collect::<Vec<_>>() };
        println!("rows that differ most: {:?}", top(&rows));
        println!("columns that differ most: {:?}", top(&cols));
        println!("centre: {:.6}", mad(&centre(&mut e, a2), &centre(&mut e, t2)));
    }
    let mut fails = 0;
    for (name, v, tol) in checks {
        let ok = v <= tol;
        fails += (!ok) as usize;
        println!("{name}: mean difference {v:.6} (tolerance {tol}) {}", if ok { "OK" } else { "DIFFERS" });
    }
    println!("{}", if fails == 0 { "CORNERPIN: CONFORMING" } else { "CORNERPIN: DIFFERENCES" });
    Ok(())
}
