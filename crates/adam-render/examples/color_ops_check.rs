//! Non-regression check of the colour operations (refactor into shared functions):
//! renders fixed cases of the Grade, the old classic Grade (gradeclassic), Digital Film and Chromatic as 32-bit EXR.
//! `ref`: renders the references (with the previous version); `cmp`: renders and compares bit for bit.
//! `cargo run --release -p adam-render --example color_ops_check -- ref|cmp C:/adam-test/color_ops`
//! Inputs: a synthetic chart and the grid of HDR / negative values from the Merge check
//! (C:/adam-test/merge/merge_A.exr).
use adam_engine::{ChromaticParams, DigitalFilmParams, GradeParams, MixerMode, NodeKind, Source};
use std::path::Path;

fn read(p: &Path) -> anyhow::Result<Vec<u32>> {
    let (planes, _) = adam_exr::read_part_channels(p, 0, &["R", "G", "B", "A"])?;
    Ok((0..planes[0].data.len()).flat_map(|i| (0..4).map(move |c| (i, c))).map(|(i, c)| planes[c].data[i].to_bits()).collect())
}

fn grade_cases() -> Vec<(String, GradeParams)> {
    let d = GradeParams::default;
    let mut all = d();
    all.exposure = 0.7;
    all.exposure_rgb = [0.2, -0.1, 0.3];
    all.whites = 0.4;
    all.midtone = -0.3;
    all.shadows = 0.5;
    all.blacks = -0.2;
    all.contrast = 0.6;
    all.contrast_rgb = [0.1, 0.0, -0.2];
    all.temperature = 5200.0;
    all.tint = 0.3;
    all.hue = 12.0;
    all.saturation = 0.4;
    all.luminosity = 0.1;
    all.mixer[1] = [0.3, 0.2, -0.1];
    all.mixer[5] = [-0.2, 0.4, 0.2];
    all.cb[0] = [0.1, 0.0, -0.1];
    all.hdrb[2] = [-0.1, 0.05, 0.2];
    all.wheels[0] = [30.0, 0.2, 0.1];
    all.wheels[2] = [200.0, -0.1, 0.05];
    all.wheels_balance = 0.3;
    all.vibrance = 0.5;
    // the references were rendered before the perceptual mode: the formulas they hold
    all.mixer_mode = MixerMode::Classic;
    vec![
        ("default".into(), d()),
        ("exposure".into(), GradeParams { exposure: 1.5, ..d() }),
        ("exposure_rgb".into(), GradeParams { exposure: -0.8, exposure_rgb: [0.5, -0.3, 0.1], ..d() }),
        ("tone".into(), GradeParams { whites: 0.8, midtone: -0.5, shadows: 0.6, blacks: -0.4, ..d() }),
        ("all".into(), all),
        ("warm".into(), GradeParams { temperature: 3200.0, tint: -0.4, ..d() }),
        ("cold".into(), GradeParams { temperature: 11000.0, tint: 0.5, ..d() }),
        ("contrast_rgb".into(), GradeParams { contrast: -0.4, contrast_rgb: [0.6, -0.3, 0.2], contrast_pivot: 0.3, ..d() }),
        ("balances".into(), GradeParams { cb_master: 0.8, cb_amount: [1.2, 0.7, 1.0], cb: [[0.3, -0.2, 0.1], [-0.1, 0.2, 0.05], [0.2, 0.1, -0.3]], hdrb: [[-0.2, 0.1, 0.0], [0.1, 0.0, -0.1], [0.0, 0.3, 0.2]], ..d() }),
    ]
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let mode = a.get(1).map(String::as_str).unwrap_or("cmp");
    let dir = Path::new(a.get(2).map(String::as_str).unwrap_or("C:/adam-test/color_ops")).to_path_buf();
    std::fs::create_dir_all(&dir)?;
    let (mut e, _, _) = adam_render::headless_engine(3000)?;
    // inputs: synthetic chart, HDR / negative grid
    e.sources.push(Source::synthetic(512, 512));
    let syn = e.graph.add("Synth", NodeKind::read(e.sources.len() - 1, String::new()), vec![], [0.0, 0.0]);
    let mut inputs = vec![("syn", syn)];
    if let Ok((src, keep)) = e.read_file(Path::new("C:/adam-test/merge/merge_A.exr")) {
        inputs.push(("hdr", e.graph.add("Grid", NodeKind::read(src, keep), vec![], [0.0, 0.0])));
    }
    let mut cases: Vec<(String, NodeKind, bool)> = Vec::new();
    for (name, gp) in grade_cases() {
        cases.push((format!("grade_{name}"), NodeKind::ColorGrade(Box::new(gp)), true));
    }
    cases.push(("gradeclassic".into(), NodeKind::Grade, true));
    // Digital Film: a few presets, with exposure
    let presets = adam_engine::dfilm::params::presets();
    for k in [0usize, 3, 7] {
        if let Some(p) = presets.get(k) {
            let mut dp = DigitalFilmParams::from_preset(&p.params);
            dp.exposure = 0.6;
            cases.push((format!("dfilm_{k}"), NodeKind::DigitalFilm(Box::new(dp)), true));
        }
    }
    cases.push(("chromatic".into(), NodeKind::Chromatic(Box::new(ChromaticParams { saturation: 0.6, ..Default::default() })), true));
    let mut diffs = 0;
    for (iname, inp) in &inputs {
        for (cname, kind, _) in &cases {
            let mut kind = kind.clone();
            let n_in = kind.input_names().len();
            let mut ins = vec![None; n_in];
            if n_in > 0 {
                ins[0] = Some(*inp);
            }
            if let NodeKind::Grade = kind {
                // Classic Grade: non-zero settings
                kind = NodeKind::Grade;
            }
            let node = e.graph.add(cname, kind, ins, [0.0, 0.0]);
            if cname == "gradeclassic" {
                e.graph.get_mut(node).unwrap().params[..9].copy_from_slice(&[0.05, 0.9, 0.02, 1.3, 1.2, 0.01, 1.4, 1.0, 0.0]);
            }
            let tag = if mode == "ref" { "ref" } else { "new" };
            let out = dir.join(format!("{tag}_{iname}_{cname}.exr")).to_string_lossy().replace('\\', "/");
            let w = e.graph.add(
                "Write",
                NodeKind::Write { path: out.clone(), format: "exr32".into(), display: String::new(), view: String::new(), extra: String::new(), proj_id: 0, cam_id: 2, follow_viewer: false, range: 2, exr_compression: String::new(), out_space: String::new(), custom_first: 0, custom_last: 0, skip_existing: false, keep_source: false },
                vec![Some(node)],
                [0.0, 0.0],
            );
            adam_render::render_write(&mut e, w, None, 1)?;
            if mode != "ref" {
                let (x, y) = (read(Path::new(&out))?, read(&dir.join(format!("ref_{iname}_{cname}.exr")))?);
                let n = x.iter().zip(&y).filter(|(p, q)| p != q).count() + x.len().abs_diff(y.len());
                println!("{iname:<4} {cname:<20} {}", if n == 0 { "identical".to_string() } else { format!("{n} different values") });
                diffs += (n > 0) as usize;
            }
        }
    }
    if mode != "ref" {
        println!("{}", if diffs == 0 { "ALL BIT-IDENTICAL" } else { "DIFFERENCES" });
    }
    Ok(())
}
