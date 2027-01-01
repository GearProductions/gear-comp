//! Ramp check in path mode: renders fixed cases as 32-bit EXR. `ref`: renders the references;
//! `cmp`: renders and compares with the references (a path from before per-point size must stay
//! identical).
//! `cargo run --release -p adam-render --example ramp_check -- ref|cmp C:/adam-test/ramp`
use adam_engine::{NodeKind, RampInterp, RampParams, RampPoint, RampShape};
use std::path::Path;

fn read(p: &Path) -> anyhow::Result<Vec<f32>> {
    let (planes, _) = adam_exr::read_part_channels(p, 0, &["R", "G", "B", "A"])?;
    Ok((0..planes[0].data.len()).flat_map(|i| (0..4).map(move |c| (i, c))).map(|(i, c)| planes[c].data[i]).collect())
}

fn cases() -> Vec<(&'static str, RampParams)> {
    let pt = |x: f32, y: f32, c: [f32; 4], smooth: bool| RampPoint { p: [x, y], color: c, smooth, ..Default::default() };
    let pts = vec![
        pt(200.0, 300.0, [1.0, 0.2, 0.1, 1.0], false),
        pt(900.0, 150.0, [0.1, 0.9, 0.3, 1.0], true),
        pt(1500.0, 800.0, [0.2, 0.3, 1.0, 1.0], false),
        pt(600.0, 950.0, [1.0, 1.0, 0.2, 0.6], true),
    ];
    let base = RampParams { shape: RampShape::Path, points: pts, ..Default::default() };
    vec![
        ("sharp", base.clone()),
        ("soft", RampParams { soft: true, ..base.clone() }),
        ("soft_smooth", RampParams { soft: true, interp: RampInterp::Smooth, ..base.clone() }),
        ("linear", RampParams { shape: RampShape::Linear, p0: [100.0, 100.0], p1: [1700.0, 900.0], ..Default::default() }),
    ]
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let mode = a.get(1).map(String::as_str).unwrap_or("cmp");
    let dir = Path::new(a.get(2).map(String::as_str).unwrap_or("C:/adam-test/ramp")).to_path_buf();
    std::fs::create_dir_all(&dir)?;
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    let mut worst = 0f32;
    for (name, rp) in cases() {
        let c = e.graph.add("Constant", NodeKind::Constant(Box::new(adam_engine::ConstantParams { width: 1920, height: 1080, ..Default::default() })), vec![], [0.0, 0.0]);
        let r = e.graph.add("Ramp", NodeKind::Ramp(Box::new(rp)), vec![Some(c), None], [0.0, 0.0]);
        let file = if mode == "ref" { format!("ref_{name}.exr") } else { format!("new_{name}.exr") };
        let out = dir.join(&file).to_string_lossy().replace('\\', "/");
        let w = e.graph.add(
            "Write",
            NodeKind::Write { path: out.clone(), format: "exr32".into(), display: String::new(), view: String::new(), extra: String::new(), proj_id: 0, cam_id: 2, follow_viewer: false, range: 2, exr_compression: String::new(), out_space: String::new(), custom_first: 0, custom_last: 0, skip_existing: false, keep_source: false },
            vec![Some(r)],
            [0.0, 0.0],
        );
        adam_render::render_write(&mut e, w, None, 1)?;
        if mode != "ref" {
            let (x, y) = (read(Path::new(&out))?, read(&dir.join(format!("ref_{name}.exr")))?);
            let d = x.iter().zip(&y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
            worst = worst.max(d);
            println!("{name:<12} max difference {d}");
        }
    }
    if mode != "ref" {
        println!("{}", if worst == 0.0 { "IDENTICAL" } else { "DIFFERENT" });
    }
    Ok(())
}
