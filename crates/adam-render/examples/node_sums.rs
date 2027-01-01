//! Exact (export) evaluation of every node upstream of a Write, one checksum per tile, to find the
//! first node whose result changes between two runs. `node_sums scene.gcomp WriteName out.txt`
use adam_core::{tile_grid, TileCoord};
use adam_engine::{Graph, RGBA};
use std::io::Write as _;
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(14000)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    e.resolve_reads();
    let w = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == a[2]).expect("node");
    e.graph.rehash(&e.sources);
    // upstream nodes, inputs first
    let mut order = Vec::new();
    let mut seen = std::collections::HashSet::new();
    fn visit(g: &Graph, n: usize, seen: &mut std::collections::HashSet<usize>, out: &mut Vec<usize>) {
        if !seen.insert(n) {
            return;
        }
        if let Some(nd) = g.get(n) {
            for i in nd.inputs.iter().flatten() {
                visit(g, *i, seen, out);
            }
        }
        out.push(n);
    }
    visit(&e.graph, w, &mut seen, &mut order);
    order.pop(); // the Write itself
    let mut out = std::fs::File::create(&a[3])?;
    e.exact = true;
    for n in order {
        let name = e.graph.get(n).map(|x| x.name.clone()).unwrap_or_default();
        e.prepare_exact(n)?;
        if matches!(e.graph.get(n).map(|x| &x.kind), Some(adam_engine::NodeKind::ReadGeo(..) | adam_engine::NodeKind::Camera(..))) {
            continue;
        }
        let (wd, ht) = e.graph.size(n, &e.sources);
        let (gx, gy) = tile_grid(wd, ht);
        let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let mut sums = Vec::with_capacity(tiles.len());
        let mut band = 64usize;
        let mut next = 0;
        while next < tiles.len() {
            let b = &tiles[next..(next + band).min(tiles.len())];
            e.begin_frame();
            let refs = e.eval(n, RGBA, 0, b);
            e.end_frame();
            if refs.iter().any(|r| r[0] == adam_engine::NONE) || e.stats.out_of_memory > 0 {
                e.discard_frame();
                if band == 1 {
                    // not an image (geometry, camera) or too big alone
                    sums.clear();
                    break;
                }
                band /= 2;
                continue;
            }
            for words in e.read_tiles_half(&refs) {
                sums.push(words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3)));
            }
            next += b.len();
        }
        writeln!(out, "{n}\t{name}\t{wd}x{ht}\t{}", sums.iter().map(|s| format!("{s:x}")).collect::<Vec<_>>().join(","))?;
        println!("{name}");
    }
    e.exact = false;
    Ok(())
}
