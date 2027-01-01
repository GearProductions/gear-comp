//! Does a scene go through the network? `wire_check scene.gcomp`: each node as JSON, round trip.
use adam_collab::*;

fn main() -> anyhow::Result<()> {
    let p = std::env::args().nth(1).expect("scene");
    let g = adam_engine::Graph::load(std::path::Path::new(&p))?;
    let nodes = wire_graph(&g);
    let mut bad = 0;
    for w in nodes.values() {
        match serde_json::to_string(w) {
            Ok(s) => {
                if let Err(e) = serde_json::from_str::<WireNode>(&s) {
                    println!("{}: cannot be read back: {e}", w.name);
                    bad += 1;
                }
            }
            Err(e) => {
                println!("{} ({}): cannot be written as JSON: {e}", w.name, w.kind.label());
                bad += 1;
            }
        }
    }
    let hello = ClientMsg::Hello { user: "x".into(), seed: Some(nodes.values().cloned().collect()), notes: g.notes.clone(), key: String::new() };
    println!("Hello: {}", serde_json::to_string(&hello).map(|s| format!("{} bytes", s.len())).unwrap_or_else(|e| format!("FAILED {e}")));
    println!("{} nodes, {bad} failed", nodes.len());
    Ok(())
}
