//! Builds test scenes for linked nodes: a shot's branch (Read, Grade, Write) duplicated for
//! sibling shots, the copies linked to the original, one override on a copy.
//! `cargo run --release -p adam-render --example links_scene <out dir> [scene to extend]`, the
//! shot's render frame in `GEAR_COMP_TEST_SHOT`.
use adam_engine::links::ShotPath;
use adam_engine::{GradeClassicParams, NodeKind};


fn write_kind() -> NodeKind {
    NodeKind::Write {
        path: adam_render::new_write_path(),
        format: "png8".into(),
        display: "Rec.1886 Rec.709 - Display".into(),
        view: "ACES 2.0 - SDR 100 nits (Rec.709)".into(),
        extra: String::new(),
        proj_id: 0,
        cam_id: 2,
        follow_viewer: true,
        range: 0,
        exr_compression: String::new(),
        out_space: String::new(),
        custom_first: 0,
        custom_last: 0,
        skip_existing: false,
        keep_source: false,
    }
}

fn duplicate(e: &mut adam_engine::Engine, ids: &[usize], read: usize, shots: &[&str]) -> anyhow::Result<Vec<Vec<usize>>> {
    let path = match &e.graph.get(read).unwrap().kind {
        NodeKind::Read { path, .. } => path.clone(),
        _ => unreachable!(),
    };
    let sp = ShotPath::parse(&path).ok_or_else(|| anyhow::anyhow!("no shot in {path}"))?;
    let sib = sp.siblings();
    let mut out = Vec::new();
    for s in shots {
        let m = sib.iter().find(|m| m.shot == *s).ok_or_else(|| anyhow::anyhow!("no {s}"))?;
        println!("{s}: {} (same version {}) {:?}", m.version, m.same_version, m.file);
        out.push(e.duplicate_branch_for_shot(ids, read, m.file.as_ref().unwrap(), s)?);
    }
    Ok(out)
}

fn main() -> anyhow::Result<()> {
    let out = std::path::PathBuf::from(std::env::args().nth(1).expect("out dir"));
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    // small scene: Read → Grade → Write, for two more shots
    let shot = std::env::var("GEAR_COMP_TEST_SHOT").map_err(|_| anyhow::anyhow!("GEAR_COMP_TEST_SHOT: the shot's render frame"))?;
    let (src, keep) = e.read_file(std::path::Path::new(&shot))?;
    let rd = e.graph.add("Read_SHA06", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    let gr = e.graph.add("Grade1", NodeKind::GradeClassic(Box::new(GradeClassicParams { gain: [1.3, 1.2, 1.0, 1.0], ..Default::default() })), vec![Some(rd), None], [0.0, 160.0]);
    let wr = e.graph.add("Write1", write_kind(), vec![Some(gr)], [0.0, 260.0]);
    e.graph.set_viewed(Some(gr));
    let made = duplicate(&mut e, &[rd, gr, wr], rd, &["cam_SHA19", "cam_SHA30"])?;
    // an override on the first copy's Grade (its own gamma)
    let g19 = made[0].iter().copied().find(|&i| matches!(e.graph.get(i).unwrap().kind, NodeKind::GradeClassic(_))).unwrap();
    e.graph.sync_links();
    if let NodeKind::GradeClassic(p) = &mut e.graph.get_mut(g19).unwrap().kind {
        p.gamma = [1.4, 1.4, 1.4, 1.0];
    }
    e.graph.sync_links();
    for id in e.graph.ids().collect::<Vec<_>>() {
        let n = e.graph.get(id).unwrap();
        println!("  {:<22} {:?} link {:?} overrides {:?}", n.name, n.pos, n.link.and_then(|u| e.graph.find_uid(u)).map(|m| e.graph.get(m).unwrap().name.clone()), n.overrides);
    }
    e.graph.save(&out.join("links_small").with_extension(adam_core::scene::EXT))?;

    // a full recompose scene: its whole tree plus a Grade and a Write, for one more shot
    if let Some(scene) = std::env::args().nth(2) {
        let (mut e, _, _) = adam_render::headless_engine(2000)?;
        e.graph = adam_engine::Graph::load(std::path::Path::new(&scene))?;
        e.resolve_reads();
        let fin = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == "recompose").unwrap();
        let p = e.graph.get(fin).unwrap().pos;
        let gr = e.graph.add("Grade1", NodeKind::GradeClassic(Box::default()), vec![Some(fin), None], [p[0], p[1] + 120.0]);
        let wr = e.graph.add("Write1", write_kind(), vec![Some(gr)], [p[0], p[1] + 220.0]);
        let _ = wr;
        let ids: Vec<usize> = e.graph.ids().collect();
        let read = ids.iter().copied().find(|&i| matches!(e.graph.get(i).unwrap().kind, NodeKind::Read { .. })).unwrap();
        let made = duplicate(&mut e, &ids, read, &["cam_SHA21"])?;
        println!("recompose scene: {} nodes, {} created", ids.len(), made[0].len());
        e.graph.save(&out.join("links_recompose").with_extension(adam_core::scene::EXT))?;
    }
    Ok(())
}
