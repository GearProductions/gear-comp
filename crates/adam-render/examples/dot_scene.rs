//! Small test scene for Dot thumbnails: Read → Shuffle → Dot → Grade → Dot, plus a labelled
//! Dot. `dot_scene source.exr layer out.gcomp`
use adam_engine::{Graph, NodeKind};
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let mut g = Graph::default();
    let rd = g.add("Read1", NodeKind::read(0, a[1].clone()), vec![], [0.0, 0.0]);
    let sh = g.add("Shuffle1", NodeKind::Shuffle { layer: a[2].clone() }, vec![Some(rd)], [0.0, 120.0]);
    let d1 = g.add("Dot1", NodeKind::Dot, vec![Some(sh)], [60.0, 240.0]);
    let gr = g.add("Grade1", NodeKind::ColorGrade(Box::default()), vec![Some(d1), None], [0.0, 420.0]);
    let d2 = g.add("Dot2", NodeKind::Dot, vec![Some(gr)], [60.0, 560.0]);
    let d3 = g.add("Dot3", NodeKind::Dot, vec![Some(rd)], [400.0, 240.0]);
    for (d, l) in [(d1, ""), (d2, ""), (d3, "custom background")] {
        let n = g.get_mut(d).unwrap();
        n.stamp = true;
        n.label = l.into();
    }
    g.set_viewed(Some(d2));
    g.save(&PathBuf::from(&a[3]))?;
    println!("{} written", a[3]);
    Ok(())
}
