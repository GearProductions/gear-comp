//! Merge without B: A merged onto nothing (transparent black), its mask and mix still applied,
//! in A's format (an Expression without input: the format of what it is merged with); without
//! A, B passes through.
//! `cargo run --release -p adam-render --example merge_no_b_check`
use adam_engine::{ConstantParams, NodeKind, RGBA};

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    let constant = |e: &mut adam_engine::Engine, name: &str, color: [f32; 4]| {
        e.graph.add(name, NodeKind::Constant(Box::new(ConstantParams { color, width: 600, height: 400 })), vec![], [0.0, 0.0])
    };
    let a = constant(&mut e, "A", [0.8, 0.4, 0.2, 1.0]);
    let mask = constant(&mut e, "mask", [0.0, 0.0, 0.0, 0.5]);
    // an Expression without input writing an alpha of 1 (sized by what it is merged with)
    let ex = e.graph.add("Expr", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program: "a = 1
".into(), ..Default::default() })), vec![], [0.0, 0.0]);
    let mut fails = 0;
    let cases: [(&str, Vec<Option<usize>>, [f32; 4]); 4] = [
        ("A alone", vec![Some(a), None], [0.8, 0.4, 0.2, 1.0]),
        ("A + mask (alpha 0.5)", vec![Some(a), None, Some(mask)], [0.4, 0.2, 0.1, 0.5]),
        ("B alone", vec![None, Some(a)], [0.8, 0.4, 0.2, 1.0]),
        ("Expression a=1 + mask", vec![Some(ex), None, Some(mask)], [0.0, 0.0, 0.0, 0.5]),
    ];
    for (name, inputs, want) in cases {
        let m = e.graph.add("Merge", NodeKind::Merge, inputs, [0.0, 0.0]);
        let size = e.graph.size(m, &e.sources);
        e.graph.rehash(&e.sources);
        let (w, h, px) = e.read_pixels(m, RGBA, 0, 0, 600, 400);
        let worst = px.iter().flat_map(|p| (0..4).map(move |c| (p[c] - want[c]).abs())).fold(0f32, f32::max);
        if std::env::var_os("MERGE_CHECK_DEBUG").is_some() {
            println!("  {name}: pixel 0 {:?}, expression alone {:?}", px[0], e.read_pixels(ex, RGBA, 0, 0, 1, 1).2.first());
        }
        let ok = size == (600, 400) && (w, h) == (600, 400) && worst < 2e-3;
        fails += (!ok) as usize;
        println!("Merge {name:<22} {} (format {size:?}, max difference {worst:.4})", if ok { "OK" } else { "DIFFERS" });
    }
    println!("{}", if fails == 0 { "everything conforms" } else { "differences" });
    Ok(())
}
