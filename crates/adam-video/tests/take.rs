use anyhow::Result;
use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};

fn run(dir: &Path, args: &[&str], success: bool) -> Result<Value> {
    let output = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(dir).arg("--take").args(args).output()?;
    let result: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(output.status.success(), success, "{result}");
    Ok(result)
}

#[test]
fn import_measure_verify_and_refuse_overwrite() -> Result<()> {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("adam_take_{}_{nonce}", std::process::id()));
    fs::create_dir(&dir)?;
    let schema = run(&dir, &["--schema"], true)?;
    assert_eq!(schema["properties"]["window_ms"]["minimum"], 5);
    assert_eq!(schema["properties"]["measure_mix"]["default"], false);
    let mut wav = hound::WavWriter::create(
        dir.join("input.wav"),
        hound::WavSpec { channels: 2, sample_rate: 44100, bits_per_sample: 16, sample_format: hound::SampleFormat::Int },
    )?;
    for i in 0..442 {
        wav.write_sample(if i == 0 { 16384_i16 } else { 0 })?;
        wav.write_sample(if i == 441 { -8192_i16 } else { 0 })?;
    }
    wav.finalize()?;
    let manifest = dir.join("take.json");
    let mut job = json!({"source":"input.wav","output":"out.wav","window_ms":5});
    fs::write(&manifest, job.to_string())?;
    let checked = run(&dir, &["--check", "take.json"], true)?;
    assert!(!dir.join("out.wav").exists());
    let saved = run(&dir, &["take.json"], true)?;
    let take = &saved["take"];
    assert!(take.get("mix").is_none());
    assert_eq!(&checked["take"], take);
    assert_eq!(take["peak"], 0.5);
    assert_eq!(take["samples"], 442);
    assert_eq!(take["levels"][1][0], 221);
    assert_eq!(take["levels"][2][0], 441);
    assert_eq!(take["levels"][2][1].as_f64().unwrap() as f32, 0.25_f32 / 2_f32.sqrt());
    let samples = hound::WavReader::open(dir.join("out.wav"))?.into_samples::<f32>().collect::<Result<Vec<_>, _>>()?;
    assert_eq!((samples.len(), samples[0], samples[883]), (884, 0.5, -0.25));
    assert!(samples[1..883].iter().all(|&x| x == 0.));
    assert_eq!(run(&dir, &["--verify", "take.json"], true)?["verified"], true);
    run(&dir, &["take.json"], false)?;
    let mut bytes = fs::read(dir.join("out.wav"))?;
    *bytes.last_mut().unwrap() ^= 128;
    fs::write(dir.join("out.wav"), &bytes)?;
    assert!(run(&dir, &["--verify", "take.json"], false)?["error"].as_str().unwrap().contains("441"));
    job["output"] = json!("new.wav");
    job["measure_mix"] = json!(true);
    fs::write(&manifest, job.to_string())?;
    assert!(run(&dir, &["take.json"], false)?["error"].as_str().unwrap().contains("48000"));
    job["measure_mix"] = json!(false);
    job["window_ms"] = json!(0);
    fs::write(&manifest, job.to_string())?;
    run(&dir, &["take.json"], false)?;
    job["source"] = json!("file:input.wav");
    job["window_ms"] = json!(5);
    fs::write(&manifest, job.to_string())?;
    run(&dir, &["take.json"], false)?;
    assert!(!dir.join("new.wav").exists());
    for name in ["take.json", "out.wav", "input.wav"] {
        fs::remove_file(dir.join(name))?;
    }
    fs::remove_dir(dir)?;
    Ok(())
}

#[test]
fn check_mix_meter_against_tones_and_silence() -> Result<()> {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("adam_take_mix_{}_{nonce}", std::process::id()));
    fs::create_dir(&dir)?;
    let manifest = dir.join("meter.json");
    let job = json!({"source":"mix.wav","output":"out.wav","window_ms":17,"measure_mix":true});
    fs::write(&manifest, job.to_string())?;
    let make = |channels, frames, signal: fn(u32) -> [f32; 2]| -> Result<Value> {
        let spec = hound::WavSpec { channels, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut wav = hound::WavWriter::create(dir.join("mix.wav"), spec)?;
        for i in 0..frames {
            for sample in &signal(i)[..usize::from(channels)] {
                wav.write_sample(*sample)?;
            }
        }
        wav.finalize()?;
        let result = run(&dir, &["--check", "meter.json"], true)?;
        assert!(!dir.join("out.wav").exists());
        Ok(result["take"].clone())
    };
    let silent = make(2, 19_200, |_| [0., 0.])?;
    let mix = &silent["mix"];
    assert_eq!(mix["blocks"], 1);
    assert_eq!(mix["gated_blocks"], 0);
    assert_eq!(mix["peak_4x"], 0.);
    assert!(mix["integrated_lufs"].is_null() && mix["peak_4x_dbfs"].is_null() && mix["correlation"].is_null());

    fn tone(i: u32) -> f32 {
        (0.1 * (std::f64::consts::TAU * 997. * f64::from(i) / 48000.).sin()) as f32
    }
    let mono = make(1, 48_000, |i| [tone(i), 0.])?;
    assert!((mono["mix"]["integrated_lufs"].as_f64().unwrap() + 23.01).abs() < 0.01);
    assert_eq!(mono["rms"], mono["mix"]["mono_rms"]);
    assert!(mono["mix"]["correlation"].is_null());

    let stereo = make(2, 48_001, |i| [tone(i), -tone(i)])?;
    let mix = &stereo["mix"];
    assert_eq!(mix["blocks"], 7);
    assert_eq!(mix["gated_blocks"], 7);
    assert!((mix["integrated_lufs"].as_f64().unwrap() + 20.).abs() < 0.01);
    assert_eq!(mix["correlation"], -1.);
    assert_eq!(mix["mono_rms"], 0.);

    // Sample a 12 kHz sinusoid at 45 degrees. The peaks sit halfway between
    // sample positions. A taper keeps the edges out of the measurement.
    let bright = make(2, 4800, |i| {
        let blend = f64::from(i.min(4799 - i).min(960)) / 960.;
        let v = (0.7 * blend * (std::f64::consts::FRAC_PI_2 * (f64::from(i) + 0.5)).sin()) as f32;
        [v * 0.5, v]
    })?;
    let mix = &bright["mix"];
    assert!(mix["integrated_lufs"].is_null());
    assert_eq!(mix["correlation"], 1.);
    assert!(bright["peak"].as_f64().unwrap() < 0.50);
    assert!((mix["peak_4x"].as_f64().unwrap() - 0.7).abs() < 0.001);
    assert_eq!(mix["peak_channel"], 1);
    assert_eq!(mix["peak_4x_quarter"].as_u64().unwrap() % 4, 2);
    assert_eq!(run(&dir, &["meter.json"], true)?["take"], bright);
    assert_eq!(run(&dir, &["--verify", "meter.json"], true)?["take"], bright);
    for name in ["meter.json", "mix.wav", "out.wav"] {
        fs::remove_file(dir.join(name))?;
    }
    fs::remove_dir(dir)?;
    Ok(())
}
