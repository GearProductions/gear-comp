//! Build gear-comp-masks and this example together with --release --no-default-features.
//! Times start before writing inputs and end after reading outputs. Count array payloads
//! in both directions, excluding JSON framing and model loads.
use adam_matte::helper::Program;
use adam_matte::serve::probe::{self, measure, Trip};
use anyhow::Result;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

fn report(name: &str, frames: &[Vec<Trip>]) {
    let mut rows = BTreeMap::<&str, Vec<(Duration, usize)>>::new();
    for frame in frames {
        for t in frame {
            rows.entry(&t.method).or_default().push((t.time, t.bytes));
        }
        let total = |skip: &str| frame.iter().filter(|t| t.method != skip).fold((Duration::ZERO, 0), |(d, b), t| (d + t.time, b + t.bytes));
        rows.entry("total").or_default().push(total(""));
        if name == "Matte" {
            rows.entry("without encode").or_default().push(total("matte.encode"));
        }
    }
    println!("{name} ({} samples)     median ms    array bytes", frames.len());
    for (label, mut samples) in rows {
        let mid = samples.len() / 2;
        samples.sort_by_key(|s| s.0);
        let ms = samples[mid].0.as_secs_f64() * 1000.0;
        samples.sort_by_key(|s| s.1);
        println!("  {label:20} {ms:10.3} {:14}", samples[mid].1);
    }
}

fn main() -> Result<()> {
    let exe = std::env::current_exe()?;
    let path = exe.parent().unwrap().parent().unwrap().join(format!("gear-comp-masks{}", std::env::consts::EXE_SUFFIX));
    let program = Program { path, args: vec!["--stand-in".into()], app: "transport".into() };
    let dir = Path::new("x");
    let mut frames = Vec::new();
    let mut model = probe::model(program.clone())?;
    let img = adam_matte::prepare_display(vec![0.5; 3 * 64 * 64], 64, 64);
    let mut tracker = adam_matte::Tracker::new(42);
    {
        let f = model.encode(&img)?;
        tracker.click(&mut model, 0, &img, &f, &[[16.0, 32.0, 1.0]])?;
    }
    for i in 1..42 {
        frames.push(measure(|| {
            let f = model.encode(&img)?;
            tracker.follow(&mut model, i, &f, false)?;
            Ok(())
        })?);
    }
    report("Matte", &frames);
    drop((model, tracker));

    let mut guide = adam_track::serve::probe::Guide::load(program.clone(), dir)?;
    adam_track::set_helper(adam_track::GUIDE, Some(program.clone()));
    for s in [256, 512] {
        let info = adam_track::Info { resolution: s, grid: s / 8, width: 768, depth: 12, query_space: 256.0, conv_dtype: "float16".into() };
        let mut points = adam_track::Points::new(&info, &[[0.25, 0.5]]);
        let frame = vec![0.25; 3 * s * s];
        frames.clear();
        for _ in 0..41 {
            frames.push(measure(|| guide.step(&info, &mut points, &frame).map(drop))?);
        }
        report(&format!("Guide {s}"), &frames);
    }

    let mut crypto = probe::Crypto::load(program.clone(), dir, false)?;
    let prompts = vec![(vec![true; 32], vec![0.75; 32 * 256]); 4];
    frames.clear();
    for _ in 0..9 {
        let image = vec![180; 3 * adam_matte::crypto::SIDE.pow(2)];
        frames.push(measure(|| {
            let f = crypto.encode(image)?;
            crypto.decode(&f, &prompts, 0.5)?;
            Ok(())
        })?);
    }
    report("Auto Cryptomatte (4 prompts)", &frames);

    let mut edges = probe::Edges::load(program, dir)?;
    frames.clear();
    for _ in 0..9 {
        let image = vec![0.25; 3 * adam_matte::birefnet::SIDE.pow(2)];
        frames.push(measure(|| edges.run(image).map(drop))?);
    }
    report("Edges", &frames);
    Ok(())
}
