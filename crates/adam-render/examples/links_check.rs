//! Linked nodes: a Grade linked to a master follows the master's changes in its output, keeps
//! an override, and a branch duplicated for another shot reads that shot's render.
//! `cargo run --release -p adam-render --example links_check [render file of a shot]`
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::links::ShotPath;
use adam_engine::{GradeClassicParams, NodeKind, Source, RGBA};
use half::f16;

fn pixels(e: &mut adam_engine::Engine, n: usize, tiles: &[TileCoord]) -> Vec<f32> {
    e.begin_frame();
    let refs = e.eval(n, RGBA, 0, tiles);
    e.end_frame();
    let mut out = Vec::new();
    for w in e.read_tiles_half(&refs) {
        for i in 0..(TILE * TILE) as usize * 2 {
            let v = w.get(i).copied().unwrap_or(0);
            out.push(f16::from_bits(v as u16).to_f32());
            out.push(f16::from_bits((v >> 16) as u16).to_f32());
        }
    }
    out
}

fn gp(e: &mut adam_engine::Engine, id: usize) -> &mut GradeClassicParams {
    match &mut e.graph.get_mut(id).unwrap().kind {
        NodeKind::GradeClassic(p) => p,
        _ => panic!("not a Grade"),
    }
}

fn mean(v: &[f32]) -> f64 {
    v.iter().map(|&x| x as f64).sum::<f64>() / v.len().max(1) as f64
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(Source::synthetic(256, 256));
    let rd = e.graph.add("Read", NodeKind::read(e.sources.len() - 1, ""), vec![], [0.0, 0.0]);
    let (gx, gy) = tile_grid(256, 256);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let master = e.graph.add("Grade1", NodeKind::GradeClassic(Box::default()), vec![Some(rd), None], [0.0, 100.0]);
    let linked = e.graph.duplicate_linked(master, [200.0, 0.0]).unwrap();
    let mut ok = true;
    let a0 = pixels(&mut e, linked, &tiles);
    gp(&mut e, master).gain = [2.0, 2.0, 2.0, 1.0];
    let m1 = pixels(&mut e, master, &tiles);
    let a1 = pixels(&mut e, linked, &tiles);
    println!("linked output mean: before {:.4}, after master gain x2 {:.4} (master {:.4})", mean(&a0), mean(&a1), mean(&m1));
    ok &= a1 == m1 && a1 != a0;
    // override on the linked node: its own gamma, the master's gain still applies
    gp(&mut e, linked).gamma = [0.5, 0.5, 0.5, 1.0];
    let a2 = pixels(&mut e, linked, &tiles);
    gp(&mut e, master).gain = [3.0, 3.0, 3.0, 1.0];
    let m3 = pixels(&mut e, master, &tiles);
    let a3 = pixels(&mut e, linked, &tiles);
    let ov = e.graph.get(linked).unwrap().overrides.clone();
    println!("overrides {ov:?}; linked mean with its gamma {:.4} → master gain x3 {:.4} (master {:.4})", mean(&a2), mean(&a3), mean(&m3));
    ok &= ov.len() == 3 && a3 != a2 && a3 != m3;
    println!("{}", if ok { "LINKS: OK" } else { "LINKS: FAILED" });

    // a shot's branch duplicated for its siblings (read only on the render disk)
    if let Some(file) = std::env::args().nth(1) {
        let t = std::time::Instant::now();
        let (src, keep) = e.read_file(std::path::Path::new(&file))?;
        let r = e.graph.add("Read_shot", NodeKind::read(src, keep.clone()), vec![], [600.0, 0.0]);
        let g = e.graph.add("Grade_shot", NodeKind::GradeClassic(Box::default()), vec![Some(r), None], [600.0, 100.0]);
        let sp = ShotPath::parse(&keep).ok_or_else(|| anyhow::anyhow!("no shot folder in {keep}"))?;
        let sib = sp.siblings();
        println!("shot {}: {} siblings in {:.1} s", sp.shot_name(), sib.len(), t.elapsed().as_secs_f32());
        for s in sib.iter().filter(|s| s.file.is_some()).take(12) {
            println!("  {:<12} {:<4} same version {:<5} {:?}", s.shot, s.version, s.same_version, s.file);
        }
        for s in sib.iter().filter(|s| s.file.is_some()).take(2) {
            let made = e.duplicate_branch_for_shot(&[r, g], r, s.file.as_ref().unwrap(), &s.shot)?;
            for &m in &made {
                let n = e.graph.get(m).unwrap();
                println!("  created {} {:?} link {:?}", n.name, n.pos, n.link.map(|u| e.graph.find_uid(u)));
            }
        }
    }
    Ok(())
}
