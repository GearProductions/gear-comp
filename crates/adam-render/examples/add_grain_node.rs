//! Copy of a scene with a Grain node on `Node`, viewed in the viewer.
//! `add_grain_node scene.gcomp Node out.gcomp`
use adam_engine::dfilm::DigitalFilmParams;
use adam_engine::{Graph, NodeKind};
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let mut g = Graph::load(&PathBuf::from(&a[1]))?;
    let base = g.ids().find(|&i| g.get(i).unwrap().name == a[2]).expect("node");
    let pos = g.get(base).unwrap().pos;
    let n = g.add("GrainTest", NodeKind::DigitalFilm(Box::new(DigitalFilmParams::grain_node())), vec![Some(base)], [pos[0] + 150.0, pos[1]]);
    g.set_viewed(Some(n));
    g.save(&PathBuf::from(&a[3]))?;
    println!("ok: GrainTest = {n}");
    Ok(())
}
