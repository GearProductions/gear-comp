use anyhow::Result;
use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};

fn clicks(dir: &Path, args: &[&str]) -> Result<(bool, Value)> {
    let out = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).arg("--clicks").args(args).current_dir(dir).output()?;
    Ok((out.status.success(), serde_json::from_slice(&out.stdout)?))
}

fn read(path: &Path) -> Result<(hound::WavSpec, Vec<i32>)> {
    let mut wav = hound::WavReader::open(path)?;
    Ok((wav.spec(), wav.samples::<i32>().collect::<Result<_, _>>()?))
}

fn scratch(name: &str) -> Result<std::path::PathBuf> {
    // Persistent runners reuse process IDs. A previous run's c.wav would trigger the overwrite guard.
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("adam_clicks_{name}_{}_{nonce}", std::process::id()));
    fs::create_dir(&dir)?;
    Ok(dir)
}

#[test]
fn onsets_sit_on_the_exact_sample_of_each_picture() -> Result<()> {
    let dir = scratch("onsets")?;
    // (fps text, length, frames, expected onsets, expected length)
    let cases: [(&str, u32, &str, Vec<u32>, u32); 3] = [
        ("25", 200, "76,91,119", vec![145_920, 174_720, 228_480], 384_000),
        ("24", 100, "0,1,50-51", vec![0, 2000, 100_000, 102_000], 200_000),
        ("24000/1001", 30, "0,7,29", vec![0, 14_014, 58_058], 60_060),
    ];
    for (fps, length, frames, onsets, total) in cases {
        for bits in ["16", "24"] {
            let (ok, summary) = clicks(&dir, &[frames, "--fps", fps, "--length", &length.to_string(), "--bits", bits, "--output", "c.wav", "--force"])?;
            assert!(ok, "{summary}");
            assert_eq!(summary["onsets"], json!(onsets));
            assert_eq!(summary["samples"], total);
            let (spec, data) = read(&dir.join("c.wav"))?;
            assert_eq!((spec.channels, spec.sample_rate, spec.bits_per_sample.to_string()), (2, 48000, bits.to_string()));
            assert_eq!(data.len(), total as usize * 2);
            // Identical channels; the first non-zero pair of each burst is its onset, and nothing sounds elsewhere.
            assert!(data.chunks(2).all(|p| p[0] == p[1]));
            let mut found = Vec::new();
            let mut last_end = 0usize;
            for (i, p) in data.chunks(2).enumerate() {
                if p[0] != 0 && i >= last_end {
                    found.push(i as u32);
                    last_end = i + 96;
                }
            }
            assert_eq!(found, onsets, "{fps} {bits}");
            let peak = (1i64 << (bits.parse::<u32>()? - 1)) - 1;
            let at = onsets[0] as usize * 2;
            let expect = (peak as f64 * 10f64.powf(-6.0 / 20.0)).round() as i32;
            assert_eq!(data[at], expect);
        }
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn the_extract_job_accepts_the_track() -> Result<()> {
    let dir = scratch("accept")?;
    // 200 pictures at 25 fps, checked by the same rule the extract job applies.
    let (ok, summary) = clicks(&dir, &["76,91,119", "--fps", "25", "--length", "200", "--output", "c.wav"])?;
    assert!(ok, "{summary}");
    adam_video::check_soundtrack(&dir.join("c.wav"), 200, (25, 1))?;
    assert!(adam_video::check_soundtrack(&dir.join("c.wav"), 201, (25, 1)).is_err());
    // And end to end through --extract --check on the 6-picture fractional-rate fixture.
    fs::write(dir.join("source.mp4"), include_bytes!("data/reordered.mp4"))?;
    let (ok, summary) = clicks(&dir, &["0,5", "--fps", "30000/1001", "--length", "6", "--output", "six.wav"])?;
    assert!(ok, "{summary}");
    let job = json!({"source":"source.mp4","output":"out.mp4","fps":[30000,1001],"windows":[[0,5]],"soundtrack":"six.wav"});
    fs::write(dir.join("job.json"), job.to_string())?;
    let out = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).args(["--extract", "--check"]).arg(dir.join("job.json")).output()?;
    assert!(out.status.success(), "{out:?}");
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn bad_requests_are_refused_and_nothing_is_written() -> Result<()> {
    let dir = scratch("errors")?;
    let base = ["--fps", "25", "--length", "200", "--output", "c.wav"];
    let with = |frames: &str| -> Result<(bool, Value)> { clicks(&dir, &[&[frames][..], &base].concat()) };
    for bad in ["200", "250", "-5", "", "x", "5-2", "0-4294967295"] {
        let (ok, summary) = with(bad)?;
        assert!(!ok && summary["ok"] == false, "{bad}: {summary}");
    }
    for (flag, value) in [("--bits", "8"), ("--level", "3"), ("--fps", "0"), ("--length", "0"), ("--rate", "100")] {
        let (ok, _) = clicks(&dir, &[&["10"][..], &base, &[flag, value]].concat())?;
        assert!(!ok, "{flag} {value}");
    }
    assert!(!dir.join("c.wav").exists());
    assert!(with("10")?.0);
    let before = fs::read(dir.join("c.wav"))?;
    let (ok, summary) = with("11")?;
    assert!(!ok && summary["error"].as_str().unwrap().contains("--force"), "{summary}");
    assert_eq!(fs::read(dir.join("c.wav"))?, before);
    assert!(clicks(&dir, &[&["11"][..], &base, &["--force"]].concat())?.0);
    let after = fs::read(dir.join("c.wav"))?;
    assert_ne!(after, before);
    // longer than a WAV can say (its bytes are counted in 32 bits): refused, the old file stays
    let (ok, summary) = clicks(&dir, &["10", "--fps", "25", "--length", "400000", "--output", "c.wav", "--force"])?;
    assert!(!ok && summary["error"].as_str().unwrap().contains("too long"), "{summary}");
    assert_eq!(fs::read(dir.join("c.wav"))?, after);
    // a destination that cannot be replaced: an error, and nothing left beside it
    fs::create_dir_all(dir.join("folder.wav/kept"))?;
    assert!(!clicks(&dir, &["10", "--fps", "25", "--length", "200", "--output", "folder.wav", "--force"])?.0);
    assert!(dir.join("folder.wav/kept").is_dir() && !dir.join("folder.wav.part").exists());
    fs::remove_dir_all(dir)?;
    Ok(())
}
