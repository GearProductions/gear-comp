use anyhow::Result;
use serde_json::{json, Value};
use std::{f64::consts::TAU, fs, path::Path, process::Command};

// Six pictures at 30000/1001. The mix ends 394 samples into the final AAC frame.
const SAMPLES: usize = 9610;

fn run(dir: &Path, args: &[&str], success: bool) -> Result<Value> {
    let output = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(dir).args(args).output()?;
    let text = String::from_utf8_lossy(&output.stdout);
    assert_eq!(output.status.success(), success, "{args:?} {text} {}", String::from_utf8_lossy(&output.stderr));
    let reply: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(reply["ok"], success);
    Ok(reply)
}

fn write_mix(dir: &Path, bits: u16, count: usize, pair: impl Fn(usize) -> [i32; 2]) -> Result<()> {
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: bits, sample_format: hound::SampleFormat::Int };
    let mut wav = hound::WavWriter::create(dir.join("mix.wav"), spec)?;
    for i in 0..count {
        for sample in pair(i) {
            wav.write_sample(sample)?;
        }
    }
    Ok(wav.finalize()?)
}

#[test]
fn read_movie_mix_without_a_second_movie() -> Result<()> {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("adam_readback_{}_{nonce}", std::process::id()));
    fs::create_dir(&dir)?;
    image::RgbImage::new(64, 32).save(dir.join("plate.png"))?;
    let job = json!({"frames":vec!["plate.png";6],"fps":[30000,1001],"soundtrack":"mix.wav","preset":"mov_prores422hq","output":"out.mov"});
    fs::write(dir.join("job.json"), job.to_string())?;
    let verify = |movie: &str, pass| run(&dir, &["--verify-audio", movie, "mix.wav"], pass);
    let measure = |movie: &str| run(&dir, &["--verify-audio", movie, "mix.wav", "--measure-mix"], true);
    let take = || -> Result<Value> {
        fs::write(dir.join("take.json"), r#"{"source":"mix.wav","output":"unused.wav","measure_mix":true}"#)?;
        let reply = run(&dir, &["--take", "--check", "take.json"], true)?;
        assert!(!dir.join("unused.wav").exists());
        Ok(reply["take"]["mix"].clone())
    };
    for bits in [16, 24] {
        let pair = |i| [if i == 20 { -(1 << (bits - 1)) } else { i as i32 }, 0];
        write_mix(&dir, bits, SAMPLES, pair)?;
        run(&dir, &["job.json"], true)?;
        let before = fs::read(dir.join("out.mov"))?;
        let reply = verify("out.mov", true)?;
        let audio = &reply["audio"];
        assert_eq!(reply["audio_verified"], true);
        assert_eq!(audio["samples"], SAMPLES);
        assert_eq!(audio["wav_bits"], bits);
        assert_eq!(audio["audio_hz"], 48000);
        assert_eq!(audio["padding"], 0);
        assert!(reply.get("mix").is_none());
        let measured = measure("out.mov")?;
        assert_eq!(&measured["audio"], audio);
        assert_eq!(measured["mix"]["wav"], take()?);
        assert_eq!(measured["mix"]["movie"], measured["mix"]["wav"]);
        assert_eq!(measured["mix"]["movie"]["peak_4x"], 1.0);
        run(&dir, &["--verify-audio", "out.mov", "mix.wav", "--measure-mix", "--measure-mix"], false)?;
        assert_eq!(audio["channels"][0]["error_rms"], 0.);
        assert_eq!(audio["channels"][0]["full_scale_samples"], 1);
        assert_eq!(audio["channels"][1]["silent"], true);
        run(&dir, &["--verify-audio", "out.mov", "mix.wav", "--exact-aac"], false)?;
        write_mix(&dir, bits, SAMPLES, |i| [pair(i)[0], i32::from(i == SAMPLES - 1)])?;
        run(&dir, &["--verify-audio", "out.mov", "mix.wav", "--measure-mix"], false)?;
        assert!(verify("out.mov", false)?["error"].as_str().unwrap().contains("sample pair 9609, channel 1"));
        assert_eq!(before, fs::read(dir.join("out.mov"))?);
    }

    // Reuse the B-picture fixture. No H.264 encoder or GPU required.
    fs::write(dir.join("base.mp4"), include_bytes!("data/reordered.mp4"))?;
    let job = json!({"source":"base.mp4","windows":[[0,5]],"fps":[30000,1001],"soundtrack":"mix.wav","output":"out.mp4"});
    fs::write(dir.join("job.json"), job.to_string())?;
    // Levels the encoder codes alike on every processor: at 2e6 the right tone lost 2 % on x86_64
    // and 22 % on aarch64, over the 20 % allowed.
    let tone = |i: usize| {
        let t = i as f64 * TAU / 48000.;
        [(4e6 * (440. * t).sin()) as i32, (3e6 * (673. * t).sin()) as i32]
    };
    write_mix(&dir, 24, SAMPLES, tone)?;
    run(&dir, &["--extract", "job.json"], true)?;
    let before = fs::read(dir.join("out.mp4"))?;
    let reply = verify("out.mp4", true)?;
    let audio = &reply["audio"];
    let strict = |pass| run(&dir, &["--verify-audio", "out.mp4", "mix.wav", "--exact-aac"], pass);
    assert_eq!(strict(true)?["audio"]["aac_packets_verified"], true);
    assert_eq!(audio["codec"], "aac");
    assert_eq!(audio["samples"], SAMPLES);
    assert_eq!(audio["packets"], 11);
    assert_eq!(audio["priming"], 1024);
    assert!(matches!(audio["decoded_samples"].as_u64(), Some(9610 | 10240)));
    assert_eq!(audio["padding"], 630);
    let measured = measure("out.mp4")?;
    assert_eq!(&measured["audio"], audio);
    assert_eq!(measured["mix"]["wav"], take()?);
    let playback = &measured["mix"]["movie"];
    assert_eq!(playback["blocks"], 0);
    assert!(playback["integrated_lufs"].is_null());
    assert!(playback["peak_4x_quarter"].as_u64().unwrap() < 4 * SAMPLES as u64);
    assert_ne!(playback["peak_4x"], measured["mix"]["wav"]["peak_4x"]);
    // Reconstruct the mono RMS from the independently checked channel levels.
    // Including the 630 samples of AAC padding would give a different value.
    let rms = |i: usize| audio["channels"][i]["rms"].as_f64().unwrap();
    let (a, b) = (rms(0), rms(1));
    let cross = a * b * playback["correlation"].as_f64().unwrap();
    let mono = (a * a + b * b + 2. * cross).sqrt() / 2.;
    assert!((playback["mono_rms"].as_f64().unwrap() - mono).abs() < 1e-12);
    for flags in [["--exact-aac", "--measure-mix"], ["--measure-mix", "--exact-aac"]] {
        let both = run(&dir, &["--verify-audio", "out.mp4", "mix.wav", flags[0], flags[1]], true)?;
        assert_eq!(both["audio"]["aac_packets_verified"], true);
        assert_eq!(both["mix"], measured["mix"]);
    }
    for ch in [0, 1] {
        assert!(audio["channels"][ch]["correlation"].as_f64().unwrap() > 0.99);
        assert_eq!(audio["channels"][ch]["within_tolerance"], true);
    }
    fs::write(dir.join("renamed.mov"), &before)?;
    assert_eq!(verify("renamed.mov", true)?["audio"]["codec"], "aac");
    verify("base.mp4", false)?;
    write_mix(&dir, 24, SAMPLES, |i| tone(i).map(|x| x * 99 / 100))?;
    verify("out.mp4", true)?;
    assert!(strict(false)?["error"].as_str().unwrap().contains("packet mismatch"));
    write_mix(&dir, 24, SAMPLES, |i| tone(i + 1))?;
    assert!(verify("out.mp4", false)?["error"].as_str().unwrap().contains("shift"));
    write_mix(&dir, 24, SAMPLES, |i| tone(i.saturating_sub(1)))?;
    assert!(verify("out.mp4", false)?["error"].as_str().unwrap().contains("shift"));
    write_mix(&dir, 24, SAMPLES, |i| [tone(i)[0], 0])?;
    verify("out.mp4", false)?;
    write_mix(&dir, 24, SAMPLES, |i| tone(i).map(|x| x / 2))?;
    verify("out.mp4", false)?;
    write_mix(&dir, 24, SAMPLES - 1, tone)?;
    verify("out.mp4", false)?;
    assert_eq!(before, fs::read(dir.join("out.mp4"))?);
    write_mix(&dir, 16, SAMPLES, |_| [0, 0])?;
    run(&dir, &["--extract", "job.json"], true)?;
    assert_eq!(strict(true)?["audio"]["channels"][0]["silent"], true);
    write_mix(&dir, 24, SAMPLES, tone)?;
    assert!(verify("out.mp4", false)?["error"].as_str().unwrap().contains("silence"));

    // At roughly -70 dBFS, noise substitution can make the residual exceed
    // the decoded tolerance. The same encoder still produces identical bytes.
    let mut state = 17u32;
    let mut noise = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state as i32) / 480000
    };
    let pairs = (0..SAMPLES).map(|_| [noise(), noise()]).collect::<Vec<_>>();
    write_mix(&dir, 24, SAMPLES, |i| pairs[i])?;
    run(&dir, &["--extract", "job.json"], true)?;
    let result = strict(true)?;
    assert_eq!(result["audio"]["aac_packets_verified"], true);
    assert_eq!(result["audio"]["channels"][0]["silent"], false);
    // The encoder can change across releases. If the decoded residual
    // fails, keep the signal check strict and point to packet verification.
    if result["audio"]["channels"].as_array().unwrap().iter().any(|c| c["within_tolerance"] == false) {
        assert!(verify("out.mp4", false)?["error"].as_str().unwrap().contains("--exact-aac"));
    }
    // At about -70 dBFS a clean tone passes the signal check. Silence
    // only its right channel in the movie and both comparisons must fail.
    let quiet = |i| tone(i).map(|x| x / 1024);
    write_mix(&dir, 24, SAMPLES, quiet)?;
    run(&dir, &["--extract", "job.json"], true)?;
    verify("out.mp4", true)?;
    write_mix(&dir, 24, SAMPLES, |i| [quiet(i)[0], 0])?;
    run(&dir, &["--extract", "job.json"], true)?;
    write_mix(&dir, 24, SAMPLES, quiet)?;
    assert!(verify("out.mp4", false)?["error"].as_str().unwrap().contains("channel 1"));
    assert!(strict(false)?["error"].as_str().unwrap().contains("packet mismatch"));
    // A longer PCM movie includes complete loudness blocks.
    let long = json!({"frames":vec!["plate.png";12],"fps":[24,1],"soundtrack":"mix.wav","preset":"mov_prores422hq","output":"out.mov"});
    fs::write(dir.join("job.json"), long.to_string())?;
    write_mix(&dir, 24, 24000, tone)?;
    run(&dir, &["job.json"], true)?;
    let measured = measure("out.mov")?;
    assert_eq!(measured["mix"]["movie"]["blocks"], 2);
    assert!(measured["mix"]["movie"]["integrated_lufs"].is_number());
    assert_eq!(measured["mix"]["movie"], take()?);
    for file in ["take.json", "mix.wav", "base.mp4", "out.mov", "out.mp4", "plate.png", "job.json", "renamed.mov"] {
        fs::remove_file(dir.join(file))?;
    }
    Ok(fs::remove_dir(dir)?)
}
