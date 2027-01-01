use anyhow::Result;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn setup(name: &str, samples: i32, bits: u16) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("adam_conform_{name}_{}", std::process::id()));
    fs::create_dir(&dir)?;
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: bits, sample_format: hound::SampleFormat::Int };
    let mut wav = hound::WavWriter::create(dir.join("film.wav"), spec)?;
    for v in 1..=samples {
        let v = if bits == 24 { v * 257 } else { v };
        wav.write_sample(v)?;
        wav.write_sample(-v)?;
    }
    wav.finalize()?;
    Ok(dir)
}

fn run(dir: &Path, plan: &Value, out: &str, options: &[&str]) -> Result<Value> {
    fs::write(dir.join("plan.json"), format!("\u{feff}{plan}"))?;
    let result = Command::new(env!("CARGO_BIN_EXE_gear-comp-review"))
        .current_dir(dir)
        .args(["--conform-wav", "plan.json", "film.wav", out])
        .args(options)
        .output()?;
    let report: Value = serde_json::from_slice(&result.stdout)?;
    assert_eq!(report["ok"], result.status.success());
    Ok(report)
}

fn check(dir: &Path, name: &str, bits: u16, indices: impl Iterator<Item = i32>) -> Result<()> {
    let mut wav = hound::WavReader::open(dir.join(name))?;
    assert_eq!(wav.spec().bits_per_sample, bits);
    let mut data = wav.samples::<i32>();
    for i in indices {
        let value = if bits == 24 { (i + 1) * 257 } else { i + 1 };
        assert_eq!(data.next().unwrap()?, value);
        assert_eq!(data.next().unwrap()?, -value);
    }
    assert!(data.next().is_none());
    Ok(())
}

#[test]
fn film_windows_are_inclusive_and_use_the_selection_even_on_holds() -> Result<()> {
    for bits in [16, 24] {
        let dir = setup(&format!("integer{bits}"), 12000, bits)?;
        let plan = json!({"ok":true,"length":6,"rate":24,"selected":3,"windows":[[1,2],[5,5]],"pictures":2,"jobs":[]});
        let report = run(&dir, &plan, "out.wav", &[])?;
        assert_eq!(report["samples"], 6000, "{report}");
        assert_eq!(report["frames"], 3);
        check(&dir, "out.wav", bits, (2000..6000).chain(10000..12000))?;
        fs::remove_dir_all(dir)?;
    }
    Ok(())
}

#[test]
fn cumulative_fractional_rounding_never_borrows_a_sample_from_an_omitted_frame() -> Result<()> {
    let dir = setup("fraction", 16016, 16)?;
    let rate = ["--fps", "30000/1001"];
    let mut plan = json!({"ok":true,"length":10,"rate":29.97,"selected":5,"windows":[[1,1],[3,3],[5,5],[6,6],[9,9]]});
    assert_eq!(run(&dir, &plan, "out.wav", &[])?["ok"], false);
    assert_eq!(run(&dir, &plan, "out.wav", &rate)?["samples"], 8008);
    let samples = (1602..3203).chain([3202]).chain(4805..6406).chain(8008..11211).chain(14414..16016);
    check(&dir, "out.wav", 16, samples)?;
    plan["windows"] = json!([[0, 0], [2, 2]]);
    plan["selected"] = json!(2);
    assert_eq!(run(&dir, &plan, "trim.wav", &rate)?["samples"], 3203);
    check(&dir, "trim.wav", 16, (0..1602).chain(3203..4804))?;
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn invalid_plans_sources_and_existing_outputs_leave_no_changes() -> Result<()> {
    let dir = setup("bad", 6000, 16)?;
    let plan = json!({"ok":true,"length":3,"rate":24,"selected":3,"windows":[[0,2]]});
    let source = fs::read(dir.join("film.wav"))?;
    for (field, bad) in [
        ("length", json!(6)),
        ("selected", json!(2)),
        ("ok", json!(false)),
        ("rate", json!(0)),
        ("windows", json!([[1, 2], [0, 0]])),
        ("windows", json!([[1, 3]])),
        ("windows", json!([[0, 1], [1, 1]])),
    ] {
        let mut job = plan.clone();
        job[field] = bad;
        assert_eq!(run(&dir, &job, "clip.wav", &[])?["ok"], false);
    }
    assert_eq!(run(&dir, &plan, "clip.wav", &["--fps", "25"])?["ok"], false);
    assert_eq!(run(&dir, &plan, "film.wav", &[])?["ok"], false);
    assert_eq!(fs::read(dir.join("film.wav"))?, source);
    fs::write(dir.join("film.wav"), &source[..source.len() - 2])?;
    assert_eq!(run(&dir, &plan, "clip.wav", &[])?["ok"], false);
    assert!(!dir.join("clip.wav").try_exists()?);
    fs::remove_dir_all(dir)?;
    Ok(())
}
