use anyhow::Result;
use serde_json::{json, Value};
use std::{
    f64::consts::TAU,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn scratch(tag: &str) -> Result<PathBuf> {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("adam_score_{tag}_{}_{nonce}", std::process::id()));
    fs::create_dir(&dir)?;
    Ok(dir)
}

fn finish(dir: PathBuf) -> Result<()> {
    fs::remove_file(dir.join("test.wav"))?;
    fs::remove_file(dir.join("score.json"))?;
    Ok(fs::remove_dir(dir)?)
}

fn run(dir: &Path, args: &[&str], success: bool) -> Result<Value> {
    let out = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(dir).args(args).output()?;
    let report: Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(out.status.success(), success, "{args:?} {report}");
    Ok(report)
}

fn pcm(dir: &Path) -> Result<Vec<i32>> {
    let mut wav = hound::WavReader::open(dir.join("test.wav"))?;
    let spec = wav.spec();
    assert_eq!((spec.bits_per_sample, spec.sample_rate, spec.channels, spec.sample_format), (24, 48000, 2, hound::SampleFormat::Int));
    Ok(wav.samples::<i32>().collect::<Result<_, _>>()?)
}

#[test]
fn bowed_score_schema_and_export_match_the_preview() -> Result<()> {
    let dir = scratch("bow")?;
    let schema = run(&dir, &["--score", "--schema"], true)?;
    let cue = &schema["properties"]["cues"]["items"];
    assert_eq!(cue["properties"]["bow"]["properties"]["keys"]["items"]["additionalProperties"], false);
    assert_eq!(cue["allOf"][0]["then"]["properties"]["hz"]["minimum"], 60);
    let mut job = json!({
        "fps":[24,1],"length":12,"math":"portable","output":"test.wav",
        "cues":[{"frame":0,"hz":440,"duration_ms":500,"gain_db":-5,"bow":{"speed":0.65,"pressure":0.35,
            "keys":[{"at_ms":230,"hz":487,"speed":0,"pressure":0.2},{"at_ms":310,"hz":520,"speed":-0.65,"pressure":0.41}]
        }}]
    });
    fs::write(dir.join("score.json"), job.to_string())?;
    let score: adam_video::ReviewScore = serde_json::from_slice(&fs::read(dir.join("score.json"))?)?;
    let (stats, wav) = score.preview_wav(&dir)?;
    assert!(!dir.join("test.wav").exists());
    assert!(stats.peak > 0.05 && stats.samples == 24000);
    run(&dir, &["--score", "score.json"], true)?;
    run(&dir, &["--score", "--verify", "score.json"], true)?;
    let data = pcm(&dir)?;
    let mut preview = hound::WavReader::new(std::io::Cursor::new(wav))?;
    assert!(preview.samples::<i16>().zip(&data).all(|(a, b)| (i32::from(a.unwrap()) * 256 - b).abs() <= 128));
    job["cues"][0]["bow"]["keys"][1]["pressure"] = json!(0.58);
    fs::write(dir.join("score.json"), job.to_string())?;
    run(&dir, &["--score", "--verify", "score.json"], false)?;
    assert_eq!(pcm(&dir)?, data);
    finish(dir)
}

#[test]
fn mixer_renders_a_new_file_without_replacing_another_wav() -> Result<()> {
    let dir = scratch("new")?;
    let score: adam_video::ReviewScore = serde_json::from_value(json!({
        "fps":[24,1],"length":1,"output":"test.wav",
        "cues":[{"frame":0,"hz":100,"gain_db":-10,"duration_ms":15}]
    }))?;
    score.export_new(&dir)?;
    assert!(pcm(&dir)?.iter().any(|&v| v != 0));
    fs::write(dir.join("test.wav"), b"another export")?;
    assert!(score.export_new(&dir).is_err());
    assert_eq!(fs::read(dir.join("test.wav"))?, b"another export");
    // The existing command-line export still replaces its own output.
    score.run(&dir, adam_video::ScoreMode::Export)?;
    score.run(&dir, adam_video::ScoreMode::Verify)?;
    fs::remove_file(dir.join("test.wav"))?;
    fs::remove_dir(dir)?;
    Ok(())
}

#[test]
fn fractional_clock_subframe_pan_and_remix() -> Result<()> {
    let dir = scratch("cut")?;
    let schema = run(&dir, &["--score", "--schema"], true)?;
    assert_eq!(schema["properties"]["cues"]["items"]["additionalProperties"], false);
    let job = json!({
        "fps":[30000,1001], "length":6, "output":"test.wav",
        "cues":[
            {"frame":4,"offset":29,"hz":1000,"phase":0.25,"pan":1,"duration_ms":1,"gain_db":0},
            {"frame":2,"hz":1000,"phase":0.25,"pan":-1,"duration_ms":1,"gain_db":-6}
        ]
    });
    fs::write(dir.join("score.json"), job.to_string())?;
    let pre = run(&dir, &["--score", "--check", "score.json"], true)?;
    assert_eq!(pre["preview"], true);
    assert!(!dir.join("test.wav").exists());
    let done = run(&dir, &["--score", "score.json"], true)?;
    assert_eq!(done["samples"], 9610);
    assert_eq!(done["peak"], pre["peak"]);
    assert_eq!(done["rms"], pre["rms"]);
    assert_eq!(run(&dir, &["--score", "--verify", "score.json"], true)?["verified"], true);
    let data = pcm(&dir)?;
    assert_eq!(data.len(), 9610 * 2);
    for (i, onset) in [3203_usize, 6406 + 29].into_iter().enumerate() {
        let channel = data.iter().skip(i).step_by(2).copied().collect::<Vec<_>>();
        assert!(channel[..onset].iter().all(|&x| x == 0));
        assert_eq!(channel[onset], if i == 0 { (8_388_607. * 10f64.powf(-0.3)).round() as i32 } else { 8_388_607 });
        assert!(channel[onset + 48..].iter().all(|&x| x == 0));
    }
    fs::write(dir.join("source.mp4"), include_bytes!("data/reordered.mp4"))?;
    let remix = json!({"source":"source.mp4","output":"out.mp4","fps":[30000,1001],"windows":[[0,5]],"soundtrack":"test.wav"});
    fs::write(dir.join("remix.json"), remix.to_string())?;
    run(&dir, &["--extract", "--check", "remix.json"], true)?;
    let before = fs::read(dir.join("test.wav"))?;
    let mut revision = job;
    revision["cues"][0]["offset"] = json!(30);
    fs::write(dir.join("score.json"), revision.to_string())?;
    let error = run(&dir, &["--score", "--verify", "score.json"], false)?;
    assert!(error["error"].as_str().unwrap().contains("sample 6435, channel 1"));
    assert_eq!(fs::read(dir.join("test.wav"))?, before);
    fs::remove_file(dir.join("source.mp4"))?;
    fs::remove_file(dir.join("remix.json"))?;
    finish(dir)
}

#[test]
fn original_scores_keep_native_math_and_portable_noise_has_fixed_pcm() -> Result<()> {
    let dir = scratch("math")?;
    // Narrow swept noise carries the filter state through several blocks.
    // On Windows a different rotation can move pair 31840 by one PCM count.
    let mut job = json!({
        "fps":[24,1],"length":25,"output":"test.wav",
        "cues":[{"frame":0,"offset":1280,"hz":1656,"end_hz":14575,"duration_ms":990,
            "gain_db":-10,"seed":135,"decay_ms":4180,"bandwidth_hz":0.875}]
    });
    let render = |job: &Value| -> Result<Vec<i32>> {
        fs::write(dir.join("score.json"), job.to_string())?;
        run(&dir, &["--score", "score.json"], true)?;
        pcm(&dir)
    };
    let original = render(&job)?;
    job["math"] = json!("native");
    assert_eq!(render(&job)?, original);
    job["math"] = json!("portable");
    let data = render(&job)?;
    run(&dir, &["--score", "--verify", "score.json"], true)?;
    for (i, value) in [(1280, 11578), (4095, -130608), (4096, -264075), (8192, -37380), (31840, -435664), (48799, -369694), (48800, 0)] {
        assert_eq!(&data[2 * i..2 * i + 2], &[value, value], "pair {i}");
    }
    finish(dir)
}

#[test]
fn schema_describes_the_accepted_defaults_and_conditional_fields() -> Result<()> {
    let dir = scratch("schema")?;
    let schema = run(&dir, &["--score", "--schema"], true)?;
    let cue = &schema["properties"]["cues"]["items"];
    assert_eq!(cue["properties"]["muted"]["default"], false);
    assert_eq!(schema["properties"]["recordings"]["items"]["properties"]["muted"]["default"], false);
    assert_eq!(schema["properties"]["math"]["default"], "native");
    assert_eq!(cue["properties"]["end_hz"]["type"], json!(["number", "null"]));
    assert_eq!(cue["then"]["properties"]["phase"]["const"], 0);
    assert_eq!(cue["else"]["properties"]["seed"]["const"], 0);
    assert_eq!(schema["then"]["properties"]["cues"]["items"]["properties"]["send"]["const"], 0);
    let minimum = cue["properties"]["duration_ms"]["minimum"].as_f64().unwrap();
    let mut job = json!({
        "length":1,"fps":[24,1],"output":"test.wav",
        "cues":[{"frame":0,"hz":440,"end_hz":null,"duration_ms":minimum,"gain_db":-6,"phase":0,"seed":0,"send":0}]
    });
    let check = |job: &Value| -> Result<()> {
        let score: adam_video::ReviewScore = serde_json::from_value(job.clone())?;
        score.run(&dir, adam_video::ScoreMode::Check)?;
        Ok(())
    };
    check(&job)?;
    for field in ["attack_ms", "release_ms"] {
        job["cues"][0][field] = json!(minimum * 2.);
        assert!(check(&job).is_err());
        job["cues"][0][field] = json!(minimum);
    }
    check(&job)?;
    job["cues"][0]["duration_ms"] = json!(minimum / 2.);
    assert!(format!("{:#}", check(&job).unwrap_err()).contains("at least one sample"));
    job["cues"][0]["duration_ms"] = json!(1.);
    job["cues"][0]["bandwidth_hz"] = json!(100);
    job["cues"][0]["phase"] = json!(0.1);
    assert!(check(&job).is_err());
    job["cues"][0]["phase"] = json!(0);
    check(&job)?;
    job["math"] = json!("unknown");
    assert!(check(&job).is_err());
    Ok(fs::remove_dir(dir)?)
}

#[test]
fn a_stale_temp_is_untouched_and_clipping_reports_onset_and_peak() -> Result<()> {
    use adam_video::{ReviewScore, ScoreMode};
    let dir = scratch("temp")?;
    let output = dir.join("test.wav");
    let stale = adam_video::temp_video_path(&output);
    fs::write(&stale, b"keep")?;
    let mut job = json!({"length":1,"fps":[24,1],"output":"test.wav",
        "cues":[{"frame":0,"offset":11,"phase":0.25,"pan":1,"hz":1000,"duration_ms":0.25,"gain_db":0}]});
    let render = |job: &Value| serde_json::from_value::<ReviewScore>(job.clone())?.run(&dir, ScoreMode::Export);
    render(&job)?;
    let before = pcm(&dir)?;
    job["cues"][0]["gain_db"] = json!(3);
    let mut second = job["cues"][0].clone();
    second["offset"] = json!(75);
    second["gain_db"] = json!(9);
    job["cues"].as_array_mut().unwrap().push(second);
    let message = render(&job).unwrap_err().to_string();
    assert!(message.contains("from sample 11 (peak at sample 75)"), "{message}");
    assert_eq!(pcm(&dir)?, before);
    assert_eq!(fs::read(&stale)?, b"keep");
    fs::remove_file(stale)?;
    fs::remove_file(output)?;
    Ok(fs::remove_dir(dir)?)
}

#[test]
fn dense_overlap_is_independent_of_thread_count() -> Result<()> {
    let dir = scratch("dense")?;
    let mut cues = Vec::new();
    for frame in 0..=564 {
        for voice in 1..=5 {
            let hz = 110 * voice + frame % 7;
            cues.push(json!({
                "frame":frame, "hz":hz, "end_hz":hz+3, "duration_ms":500, "gain_db":-38, "pan":0.36 * (voice-3) as f64,
                "attack_ms":25, "decay_ms":210, "release_ms":90, "bandwidth_hz":if voice==5 {120} else {0}, "send":0.22
            }));
        }
    }
    let job = json!({"output":"test.wav","length":576,"fps":[24,1],"room_seconds":1.6,"fade_out_ms":180,"cues":cues});
    fs::write(dir.join("score.json"), job.to_string())?;
    for (threads, mode) in [("1", vec!["--score", "score.json"]), ("4", vec!["--score", "--verify", "score.json"])] {
        let out = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).env("RAYON_NUM_THREADS", threads).args(mode).output()?;
        let report: Value = serde_json::from_slice(&out.stdout)?;
        assert!(out.status.success(), "{report}");
        assert_eq!(report["samples"], 1_152_000);
        assert_eq!(report["peak_sample"], 24_007);
        // The slow reference evaluated the integrated phase and noise filter at each sample.
        assert!((report["peak"].as_f64().unwrap() - 0.06384031716186546).abs() < 1e-8);
        assert!((report["rms"].as_f64().unwrap() - 0.016575546169880523).abs() < 1e-8);
    }
    finish(dir)
}

#[test]
fn sweep_matches_integrated_phase_across_blocks() -> Result<()> {
    let dir = scratch("sweep")?;
    let job = json!({
        "fps":[24,1],"length":25,"output":"test.wav",
        "cues":[{"frame":0,"offset":109,"hz":19120,"end_hz":23,"phase":0.75,"pan":1,"duration_ms":1000,"gain_db":0}]
    });
    fs::write(dir.join("score.json"), job.to_string())?;
    run(&dir, &["--score", "score.json"], true)?;
    let data = pcm(&dir)?;
    for i in 0..48000 {
        let t = i as f64 / 48000.;
        let expected = ((TAU * (0.75 + 19120. * t + (23. - 19120.) * 0.5 * t * t)).sin() * 8_388_607.).round() as i32;
        assert!((data[(109 + i) * 2 + 1] - expected).abs() <= 1, "sample {i}");
    }
    finish(dir)
}

#[test]
fn noise_is_reproducible_and_the_room_decays_in_stereo() -> Result<()> {
    let dir = scratch("room")?;
    let mut job = json!({
        "fps":[24,1],"length":24,"output":"test.wav","room_seconds":0.7,"fade_out_ms":100,
        "cues":[{"frame":0,"hz":430,"end_hz":1700,"duration_ms":16,"gain_db":-15,"bandwidth_hz":125,"seed":3,
                 "pan":-1,"attack_ms":1,"release_ms":3,"decay_ms":7,"send":0.5}]
    });
    let render = |job: &Value| -> Result<Vec<i32>> {
        fs::write(dir.join("score.json"), job.to_string())?;
        run(&dir, &["--score", "score.json"], true)?;
        pcm(&dir)
    };
    let first = render(&job)?;
    assert_eq!(render(&job)?, first);
    job["cues"][0]["seed"] = json!(4);
    assert_ne!(render(&job)?, first);
    assert_eq!(&first[..2], &[0, 0]);
    assert!(first[1536..2554].iter().all(|&x| x == 0));
    assert!(first[2554..].as_chunks::<2>().0.iter().any(|p| p[0] != p[1] && p[1] != 0));
    let peak = |s: &[i32]| s.iter().map(|x| x.abs()).max().unwrap();
    assert!(peak(&first[72000..]) < peak(&first[2554..24000]) / 100);
    assert_eq!(&first[95998..], &[0, 0]);
    finish(dir)
}

#[test]
fn invalid_jobs_and_clipping_leave_the_previous_mix_intact() -> Result<()> {
    let dir = scratch("errors")?;
    let good = json!({
        "fps":[24,1],"length":24,"output":"test.wav",
        "cues":[{"frame":0,"hz":440,"duration_ms":1000,"gain_db":-6}]
    });
    fs::write(dir.join("test.wav"), b"keep")?;
    for (key, value) in [
        ("frame", json!(24)),
        ("offset", json!(2000)),
        ("hz", json!(0)),
        ("end_hz", json!(24000)),
        ("pan", json!(2)),
        ("attack_ms", json!(-1)),
        ("release_ms", json!(1100)),
        ("duration_ms", json!(1001)),
        ("seed", json!(2)),
        ("send", json!(1)),
        ("bandwidth_hz", json!(-1)),
        ("gain_db", json!(12)),
        ("unknown", json!(1)),
    ] {
        let mut job = good.clone();
        job["cues"][0][key] = value;
        fs::write(dir.join("score.json"), job.to_string())?;
        let pre = run(&dir, &["--score", "--check", "score.json"], false)?;
        let error = run(&dir, &["--score", "score.json"], false)?;
        assert_eq!(pre["error"], error["error"]);
        if key == "gain_db" {
            assert!(error["error"].as_str().unwrap().contains("Lower gain_db"));
        }
        assert_eq!(fs::read(dir.join("test.wav"))?, b"keep");
        assert_eq!(fs::read_dir(&dir)?.count(), 2);
    }
    for (key, value) in [
        ("length", json!(u32::MAX)),
        ("length", json!(0)),
        ("cues", json!([])),
        ("fps", json!([24, 0])),
        ("output", json!("out.mov")),
        ("room_seconds", json!(-1)),
        ("fade_out_ms", json!(1200)),
    ] {
        let mut job = good.clone();
        job[key] = value;
        fs::write(dir.join("score.json"), job.to_string())?;
        run(&dir, &["--score", "score.json"], false)?;
        assert_eq!(fs::read(dir.join("test.wav"))?, b"keep");
    }
    finish(dir)
}

/// A WAV of raw PCM codes, or of floats when `bits` is 32.
fn record(path: &Path, rate: u32, channels: u16, bits: u16, values: &[f64]) -> Result<()> {
    let sample_format = if bits == 32 { hound::SampleFormat::Float } else { hound::SampleFormat::Int };
    let mut wav = hound::WavWriter::create(path, hound::WavSpec { channels, sample_rate: rate, bits_per_sample: bits, sample_format })?;
    for &v in values {
        if bits == 32 {
            wav.write_sample(v as f32)?;
        } else {
            wav.write_sample(v as i32)?;
        }
    }
    Ok(wav.finalize()?)
}

#[test]
fn muting_a_cue_or_recording_also_stops_its_send() -> Result<()> {
    let dir = scratch("mute")?;
    let source = dir.join("hit.wav");
    record(&source, 48000, 1, 16, &[8000.; 48])?;
    let mut job = json!({
        "fps":[24,1],"length":4,"math":"portable","room_seconds":1.1,"output":"test.wav",
        "cues":[{"frame":0,"offset":400,"hz":440,"duration_ms":1,"gain_db":-6.75,"send":0.8,"muted":true}],
        "recordings":[{"frame":0,"file":"hit.wav","duration_ms":1,"gain_db":-3.1,"send":0.7,"muted":true}]
    });
    for (cue, recording) in [(true, true), (true, false), (false, true)] {
        job["cues"][0]["muted"] = json!(cue);
        job["recordings"][0]["muted"] = json!(recording);
        fs::write(dir.join("score.json"), job.to_string())?;
        run(&dir, &["--score", "score.json"], true)?;
        run(&dir, &["--score", "--verify", "score.json"], true)?;
        let data = pcm(&dir)?;
        assert_eq!(data[..96].iter().all(|v| *v == 0), recording);
        assert_eq!(data[800..896].iter().all(|v| *v == 0), cue);
        assert_eq!(data[5000..].iter().all(|v| *v == 0), cue && recording);
        if cue && recording {
            assert!(data.iter().all(|v| *v == 0));
        }
    }
    job["recordings"][0]["gain_db"] = json!(25);
    fs::write(dir.join("score.json"), job.to_string())?;
    run(&dir, &["--score", "--check", "score.json"], false)?;
    fs::remove_file(source)?;
    finish(dir)
}

/// Make the header claim `bytes` of sound, whatever the file holds.
fn claim(path: &Path, bytes: u32) -> Result<()> {
    let mut file = fs::read(path)?;
    let at = file.windows(4).position(|s| s == b"data").unwrap() + 4;
    file[at..at + 4].copy_from_slice(&bytes.to_le_bytes());
    file[4..8].copy_from_slice(&(bytes + at as u32 - 4).to_le_bytes());
    Ok(fs::write(path, file)?)
}

#[test]
fn recordings_play_their_own_samples_on_the_film_clock() -> Result<()> {
    let dir = scratch("takes")?;
    fs::create_dir(dir.join("sounds"))?;
    let stereo: Vec<f64> =
        (0..60).flat_map(|i| [(i * 1_234_577 % 8_388_608) as f64, if i == 10 { -8_388_608. } else { (i * 7919 - 4_000_000) as f64 }]).collect();
    let mono: Vec<f64> = (0..40).map(|i| (i * 1000 - 12_000) as f64).collect();
    let float: Vec<f64> = (0..40).map(|i| i as f64 / 64. - 0.4).collect();
    record(&dir.join("sounds/stereo.wav"), 48_000, 2, 24, &stereo)?;
    record(&dir.join("sounds/mono.wav"), 48_000, 1, 16, &mono)?;
    record(&dir.join("sounds/float.wav"), 48_000, 1, 32, &float)?;
    let job = json!({
        "fps":[30000,1001],"length":6,"output":"test.wav",
        "recordings":[
            {"frame":4,"offset":29,"file":"sounds/mono.wav","duration_ms":0.5,"pan":1},
            {"frame":2,"offset":7,"file":"sounds/stereo.wav","source_in":3,"duration_ms":1},
            {"frame":5,"file":"sounds/float.wav","source_in":16,"duration_ms":0.5,"pan":-1}
        ]
    });
    fs::write(dir.join("score.json"), job.to_string())?;
    let pre = run(&dir, &["--score", "--check", "score.json"], true)?;
    assert!(!dir.join("test.wav").exists());
    let done = run(&dir, &["--score", "score.json"], true)?;
    assert_eq!((&done["cues"], &done["recordings"]), (&json!(0), &json!(3)));
    assert_eq!((&done["peak"], &done["rms"]), (&pre["peak"], &pre["rms"]));
    assert_eq!(run(&dir, &["--score", "--verify", "score.json"], true)?["verified"], true);
    let mut expected = vec![0; 9610 * 2];
    for i in 0..48 {
        for c in 0..2 {
            expected[(3203 + 7 + i) * 2 + c] = (stereo[(3 + i) * 2 + c] as i32).max(-8_388_607);
        }
    }
    for i in 0..24 {
        expected[(6406 + 29 + i) * 2 + 1] = mono[i] as i32 * 256;
        expected[(8008 + i) * 2] = (f64::from(float[16 + i] as f32) * 8_388_607.).round() as i32;
    }
    let data = pcm(&dir)?;
    assert_eq!(data.len(), expected.len());
    for (i, (got, want)) in data.iter().zip(&expected).enumerate() {
        assert_eq!(got, want, "pair {}, channel {}", i / 2, i % 2);
    }
    // A changed recording no longer matches the mix.
    record(&dir.join("sounds/mono.wav"), 48_000, 1, 16, &mono.iter().map(|v| v + 1.).collect::<Vec<_>>())?;
    let error = run(&dir, &["--score", "--verify", "score.json"], false)?;
    assert!(error["error"].as_str().unwrap().contains("sample 6435, channel 1"), "{error}");
    fs::remove_dir_all(dir.join("sounds"))?;
    finish(dir)
}

#[test]
fn recordings_fade_pan_and_leave_the_cues_alone() -> Result<()> {
    let dir = scratch("blend")?;
    record(&dir.join("mono.wav"), 48_000, 1, 32, &[0.25; 6000])?;
    record(&dir.join("stereo.wav"), 48_000, 2, 32, &[0.25; 6000])?;
    let mut job = json!({
        "fps":[24,1],"length":24,"output":"test.wav","room_seconds":0.7,
        "cues":[
            {"frame":0,"hz":430,"end_hz":1700,"duration_ms":600,"gain_db":-25,"bandwidth_hz":125,"seed":3,"send":0.5},
            {"frame":1,"hz":220,"duration_ms":800,"gain_db":-25,"pan":-0.4,"send":0.2}
        ]
    });
    let render = |job: &Value| -> Result<Vec<i32>> {
        fs::write(dir.join("score.json"), job.to_string())?;
        run(&dir, &["--score", "score.json"], true)?;
        pcm(&dir)
    };
    let cues = render(&job)?;
    job["recordings"] = json!([]);
    assert_eq!(render(&job)?, cues);
    job["recordings"] = json!([
        {"frame":6,"file":"mono.wav","duration_ms":100,"gain_db":-6,"attack_ms":5,"release_ms":20},
        {"frame":12,"file":"stereo.wav","duration_ms":50,"pan":0.5}
    ]);
    let mixed = render(&job)?;
    let smooth = |x: f64| x * x * (3. - 2. * x);
    for (i, (a, b)) in cues.iter().zip(&mixed).enumerate() {
        let (pair, right) = (i / 2, i % 2 == 1);
        let added = match pair {
            12_000..16_800 => {
                let k = (pair - 12_000) as f64;
                let fade = smooth((k / 240.).min(1.)) * smooth(((4799. - k) / 960.).min(1.));
                0.25 * 10f64.powf(-0.3) * 0.5f64.sqrt() * fade
            }
            24_000..26_400 => 0.25 * if right { 1. } else { 0.5f64.sqrt() },
            _ => {
                assert_eq!(a, b, "pair {pair}");
                continue;
            }
        };
        assert!((f64::from(b - a) - added * 8_388_607.).abs() <= 1.5, "pair {pair}: {a} {b}");
    }
    // The room keeps sounding after the recording that feeds it.
    job["recordings"][1]["send"] = json!(0.5);
    let wet = render(&job)?;
    assert_eq!(wet[..24_000 * 2], mixed[..24_000 * 2]);
    assert_ne!(wet[27_000 * 2..], mixed[27_000 * 2..]);
    fs::remove_file(dir.join("mono.wav"))?;
    fs::remove_file(dir.join("stereo.wav"))?;
    finish(dir)
}

#[test]
fn resampled_recordings_keep_pitch_and_reject_aliases() -> Result<()> {
    let dir = scratch("resample")?;
    // The last tone lands at 30 kHz, past what the mix can hold.
    for (rate, speed, hz, math) in [
        (44_100, 1., 1000., "native"),
        (44_100, 1.5, 440., "portable"),
        (48_000, 0.5, 3000., "native"),
        (48_000, 2., 1000., "portable"),
        (96_000, 1., 5000., "native"),
        (48_000, 2., 15_000., "native"),
    ] {
        let rate_hz = f64::from(rate);
        let tone: Vec<f64> = (0..24_000).map(|i| 0.5 * (TAU * hz * f64::from(i) / rate_hz).sin()).collect();
        record(&dir.join("tone.wav"), rate, 1, 32, &tone)?;
        let job = json!({
            "fps":[24,1],"length":6,"output":"test.wav","math":math,
            "recordings":[{"frame":1,"offset":11,"file":"tone.wav","source_in":500,"duration_ms":150,"speed":speed,"pan":1}]
        });
        fs::write(dir.join("score.json"), job.to_string())?;
        run(&dir, &["--score", "score.json"], true)?;
        let verify = Command::new(env!("CARGO_BIN_EXE_gear-comp-review"))
            .current_dir(&dir)
            .env("RAYON_NUM_THREADS", "1")
            .args(["--score", "--verify", "score.json"])
            .output()?;
        assert!(verify.status.success(), "{}", String::from_utf8_lossy(&verify.stdout));
        let data = pcm(&dir)?;
        let level = if hz * speed < 24_000. { 0.5 } else { 0. };
        for i in 0..7200 {
            let t = (500. + f64::from(i) * rate_hz * speed / 48_000.) / rate_hz;
            let got = f64::from(data[(2011 + i as usize) * 2 + 1]) / 8_388_607.;
            assert!((got - level * (TAU * hz * t).sin()).abs() < 1e-4, "{rate} Hz, speed {speed}, {hz} Hz, sample {i}: {got}");
        }
        assert!(data[..2011 * 2].iter().chain(&data[9211 * 2..]).all(|&x| x == 0));
    }
    fs::remove_file(dir.join("tone.wav"))?;
    finish(dir)
}

#[test]
fn invalid_recordings_stop_every_mode_and_keep_the_previous_mix() -> Result<()> {
    let dir = scratch("refused")?;
    let schema = run(&dir, &["--score", "--schema"], true)?;
    let item = &schema["properties"]["recordings"]["items"];
    assert_eq!(item["additionalProperties"], false);
    assert_eq!(item["required"], json!(["frame", "file", "duration_ms"]));
    assert_eq!(schema["then"]["properties"]["recordings"]["items"]["properties"]["send"]["const"], 0);
    // exactly 100 ms at 44.1 kHz
    record(&dir.join("take.wav"), 44_100, 1, 16, &[1000.; 4410])?;
    let good = json!({
        "fps":[24,1],"length":24,"output":"test.wav",
        "recordings":[{"frame":0,"file":"take.wav","duration_ms":100}]
    });
    fs::write(dir.join("score.json"), good.to_string())?;
    run(&dir, &["--score", "--check", "score.json"], true)?;
    fs::write(dir.join("test.wav"), b"keep")?;
    let refused = |job: &Value, message: &str| -> Result<()> {
        fs::write(dir.join("score.json"), job.to_string())?;
        for args in [&["--score", "--check", "score.json"][..], &["--score", "score.json"], &["--score", "--verify", "score.json"]] {
            let report = run(&dir, args, false)?;
            assert!(report["error"].as_str().unwrap().contains(message), "{args:?}: {report}, expected {message}");
        }
        assert_eq!(fs::read(dir.join("test.wav"))?, b"keep");
        Ok(())
    };
    for (key, value, message) in [
        ("frame", json!(24), "recording 0: frame 24 outside the cut"),
        ("offset", json!(2000), "offset outside frame 0"),
        ("file", json!("missing.wav"), "missing.wav"),
        ("file", json!("test.wav"), "is also the output"),
        ("source_in", json!(4410), "past the end of the file (4410 samples)"),
        ("source_in", json!(1), "runs past the end of the file"),
        ("duration_ms", json!(101), "100.000 ms after source_in"),
        ("duration_ms", json!(0), "at least one sample"),
        ("speed", json!(1.1), "runs past the end of the file"),
        ("speed", json!(0), "speed must be"),
        ("speed", json!(4.5), "speed must be"),
        ("gain_db", json!(25), "gain_db must be"),
        ("pan", json!(-1.5), "pan must be"),
        ("attack_ms", json!(100.5), "attack_ms outside recording"),
        ("release_ms", json!(-1), "release_ms outside recording"),
        ("send", json!(0.5), "set room_seconds"),
        ("hz", json!(440), "unknown field"),
    ] {
        let mut job = good.clone();
        job["recordings"][0][key] = value;
        refused(&job, message)?;
    }
    let mut job = good.clone();
    job["recordings"] = json!([]);
    refused(&job, "empty score")?;

    let take = dir.join("take.wav");
    for (rate, channels, bits) in [(48_000, 1, 8), (48_000, 3, 16), (4_000, 1, 16)] {
        record(&take, rate, channels, bits, &[1.; 6000])?;
        refused(&good, "expected a mono or stereo WAV")?;
    }
    fs::write(&take, b"not a sound")?;
    refused(&good, "take.wav")?;
    let mut broken = vec![0.; 6000];
    broken[1234] = f64::NAN;
    record(&take, 48_000, 1, 32, &broken)?;
    refused(&good, "sample 1234 is not a finite number")?;
    record(&take, 48_000, 1, 16, &[1000.; 3000])?;
    claim(&take, 12_000)?;
    refused(&good, "take.wav")?;

    // Too loud is known only from the mix, so this one is not compared with --verify.
    record(&take, 48_000, 2, 16, &[32_767.; 12_000])?;
    let mut job = good.clone();
    job["recordings"][0]["gain_db"] = json!(6);
    fs::write(dir.join("score.json"), job.to_string())?;
    for args in [&["--score", "--check", "score.json"][..], &["--score", "score.json"]] {
        assert!(run(&dir, args, false)?["error"].as_str().unwrap().contains("Lower gain_db"));
    }
    assert_eq!(fs::read(dir.join("test.wav"))?, b"keep");
    fs::remove_file(take)?;
    finish(dir)
}

/// The size of a job is known from the headers: refused before any sound is read.
#[test]
fn oversized_recordings_are_refused_from_their_headers() -> Result<()> {
    let dir = scratch("oversized")?;
    record(&dir.join("long.wav"), 48_000, 1, 16, &[0.; 100])?;
    claim(&dir.join("long.wav"), 268_800_000 * 2)?;
    let refused = |takes: Value, message: &str| -> Result<()> {
        let job = json!({"fps":[24,1],"length":134_400,"output":"test.wav","recordings":takes});
        fs::write(dir.join("score.json"), job.to_string())?;
        let report = run(&dir, &["--score", "--check", "score.json"], false)?;
        assert!(report["error"].as_str().unwrap().contains(message), "{report}");
        Ok(())
    };
    let take = json!({"frame":0,"file":"long.wav","duration_ms":5_600_000});
    refused(json!([take]), "source samples in memory")?;
    let mut slow = take;
    slow["speed"] = json!(0.25);
    refused(json!([slow, slow]), "samples to compute")?;
    fs::remove_file(dir.join("long.wav"))?;
    fs::remove_file(dir.join("score.json"))?;
    Ok(fs::remove_dir(dir)?)
}

/// A few lines of score cannot ask for days of work: refused before anything is computed.
#[test]
fn too_much_work_is_refused_before_computing() -> Result<()> {
    let dir = scratch("work")?;
    // 4 h at 24 fps, 30 cues as long as the cut: 2e10 samples to compute
    let cue = json!({"frame":0,"hz":440,"duration_ms":14_399_000,"gain_db":-40});
    let job = json!({"fps":[24,1], "length":345_600, "output":"test.wav", "cues":vec![cue; 30]});
    fs::write(dir.join("score.json"), job.to_string())?;
    let started = std::time::Instant::now();
    let refused = run(&dir, &["--score", "--check", "score.json"], false)?;
    assert!(refused["error"].as_str().unwrap_or_default().contains("samples to compute"), "{refused}");
    assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
    fs::remove_file(dir.join("score.json"))?;
    Ok(fs::remove_dir(dir)?)
}

#[test]
fn pluck_velocity_matches_its_partial_series_across_blocks() -> Result<()> {
    let dir = scratch("pluck")?;
    let schema = run(&dir, &["--score", "--schema"], true)?;
    let cue = &schema["properties"]["cues"]["items"];
    assert_eq!(cue["properties"]["pluck"]["required"][0], "position");
    let mut job = json!({
        "fps":[24,1],"length":12,"math":"portable","output":"test.wav",
        "cues":[{"frame":1,"offset":1983,"hz":3000,"pan":-1,"duration_ms":355,"gain_db":0,
            "pluck":{"position":0.5,"pickup":0.21,"width":0.4,"ring_seconds":1.5,"stiffness":0,"damping":0.01}
        }]
    });
    let path = dir.join("score.json");
    fs::write(&path, job.to_string())?;
    let score: adam_video::ReviewScore = serde_json::from_value(job.clone())?;
    let (stats, _) = score.preview_wav(&dir)?;
    assert_eq!(stats, score.run(&dir, adam_video::ScoreMode::Check)?);
    run(&dir, &["--score", "score.json"], true)?;
    run(&dir, &["--score", "--verify", "score.json"], true)?;
    let data = pcm(&dir)?;
    let onset = 2000 + 1983;
    assert!(data[..onset * 2].iter().all(|&y| y == 0));
    assert!(data[(onset + 355 * 48) * 2..].iter().all(|&y| y == 0));
    assert!(data.iter().skip(1).step_by(2).all(|&y| y == 0));

    // The eighth partial is at Nyquist. Even modes vanish for a central pull.
    // Average many point loads as an independent check of the contact integral.
    let mut modes = Vec::new();
    for n in [1., 3., 5., 7.] {
        let k = n * TAU / 2.;
        let force = (0..16384).map(|i| (k * (0.3 + 0.4 * (f64::from(i) + 0.5) / 16384.)).sin()).sum::<f64>() / 16384.;
        modes.push((n, force * (k * 0.21).sin() / n));
    }
    let peak = modes.iter().map(|(_, weight)| weight.abs()).sum::<f64>();
    for i in [1, 21, 112, 113, 4096, 8413, 17022] {
        let t = i as f64 / 48000.;
        let value = modes.iter().map(|(n, weight)| {
            let gain = 0.001f64.powf(t * (1. + 0.01 * (n * n - 1.)) / 1.5);
            weight * (TAU * n * 3000. * t).sin() * gain
        }).sum::<f64>() / peak;
        assert!((value * 8388607. - f64::from(data[2 * (onset + i)])).abs() < 1., "sample {i}");
    }
    job["cues"][0]["pluck"]["stiffness"] = json!(0.002);
    fs::write(&path, job.to_string())?;
    run(&dir, &["--score", "--verify", "score.json"], false)?;
    finish(dir)
}

#[test]
fn plucks_validate_geometry_and_share_the_mixer_limits() -> Result<()> {
    let dir = Path::new(".");
    let check = |job| -> Result<_> {
        let score: adam_video::ReviewScore = serde_json::from_value(job)?;
        score.run(dir, adam_video::ScoreMode::Check)
    };
    let job = json!({
        "fps":[24,1],"length":24,"output":"test.wav",
        "cues":[{"frame":0,"hz":92,"duration_ms":100,"gain_db":0,"pluck":{"position":0.25}}]
    });
    let mut changed = job.clone();
    changed["cues"][0]["pluck"]["width"] = json!(0);
    let stats = check(job.clone())?;
    assert!(stats.peak > 0.01 && stats.peak <= 1.);
    assert_eq!(stats, check(changed.clone())?);
    changed["cues"][0]["muted"] = json!(true);
    assert_eq!(check(changed)?.peak, 0.);
    for (field, value) in [("width", -0.01), ("width", 0.5), ("position", 0.), ("pickup", 1.), ("stiffness", 0.02), ("damping", -1.), ("ring_seconds", 0.)] {
        let mut bad = job.clone();
        bad["cues"][0]["pluck"][field] = json!(value);
        assert!(check(bad).is_err(), "{field} {value}");
    }
    for (field, value) in [("bow", json!({"speed":0,"pressure":0})), ("hz", json!(6001)), ("end_hz", json!(99)), ("phase", json!(0.5)), ("bandwidth_hz", json!(1))] {
        let mut bad = job.clone();
        bad["cues"][0][field] = value;
        assert!(check(bad).is_err(), "{field}");
    }
    let mut huge = job.clone();
    huge["length"] = json!(10000);
    huge["cues"][0]["duration_ms"] = json!(400000);
    huge["cues"] = Value::Array(vec![huge["cues"][0].clone(); 30]);
    assert!(check(huge).unwrap_err().to_string().contains("samples to compute"));
    Ok(())
}
