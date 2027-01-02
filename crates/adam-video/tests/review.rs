use anyhow::Result;
use ffmpeg_next as ff;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::process::Command;

#[test]
fn prores4444_keeps_the_png_alpha_and_pcm_in_master_and_companion() -> Result<()> {
    for profile in ["mov_prores4444", "mov_prores4444xq"] {
        master_and_companion(profile)?;
    }
    Ok(())
}

fn master_and_companion(profile: &str) -> Result<()> {
    let dir = std::env::temp_dir().join(format!("adam_chroma_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 24, sample_format: hound::SampleFormat::Int };
    let mut wav = hound::WavWriter::create(dir.join("track.wav"), spec)?;
    for i in 0..4000i32 {
        wav.write_sample(i * 427)?;
        wav.write_sample(-i * 193)?;
    }
    wav.finalize()?;
    // Each band has constant alpha across each 2x2 footprint.
    let alpha = [0u16, 16384, 49151, 65535];
    for (n, reverse) in [(1, false), (2, true)] {
        let img = image::ImageBuffer::from_fn(192, 112, |x, _| {
            let band = (x / 48) as usize;
            image::Rgba([50000, 30000, 10000, alpha[if reverse { 3 - band } else { band }]])
        });
        img.save(dir.join(format!("plate{n}.png")))?;
    }
    // Both the pinned and ordinary PNG paths must preserve 16-bit alpha.
    let first = format!("{:x}", Sha256::digest(std::fs::read(dir.join("plate1.png"))?));
    let mut job = json!({
        "frames":["plate1.png","plate2.png"],"frame_sha256":[first,null],"fps":[24,1],"soundtrack":"track.wav",
        "preset":profile,"output":"master.mov",
        "extra_outputs":[{"preset":profile,"output":"copy.mov","half_size":true}]
    });
    let path = dir.join("job.json");
    std::fs::write(&path, job.to_string())?;
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(args).output();
    let schema: Value = serde_json::from_slice(&run(&["--schema"])?.stdout)?;
    let choices = &schema["properties"]["preset"]["enum"];
    assert_eq!(*choices, schema["properties"]["extra_outputs"]["items"]["properties"]["preset"]["enum"]);
    assert!(choices.as_array().unwrap().contains(&job["preset"]));
    for args in [&["--check", "job.json"][..], &["job.json"]] {
        let result = run(args)?;
        assert!(result.status.success(), "{result:?}");
    }
    for (name, width, height) in [("master.mov", 192, 112), ("copy.mov", 96, 56)] {
        let mut reader = adam_video::Reader::open(&dir.join(name))?;
        let info = reader.info();
        assert_eq!((info.width, info.height, info.frames), (width, height, 2));
        assert!(info.has_alpha);
        assert_eq!(info.chroma, "4:4:4");
        for n in 1..=2 {
            let rgba = reader.frame(n)?.to_rgba();
            for (i, p) in rgba.chunks_exact(4).enumerate() {
                let band = (i % width as usize) * 4 / width as usize;
                let wanted = alpha[if n == 1 { band } else { 3 - band }] as f32 / 65535.;
                assert!((p[3] - wanted).abs() <= 1. / 1023., "{name} frame {n} pixel {i}");
            }
        }
        let check = run(&["--verify-audio", name, "track.wav"])?;
        assert!(check.status.success(), "{check:?}");
        let report: Value = serde_json::from_slice(&check.stdout)?;
        assert_eq!(report["audio"]["codec"], "pcm_s24le");
        assert_eq!(report["audio_verified"], true);
    }
    let verified = run(&["--verify", "job.json"])?;
    assert!(verified.status.success(), "{verified:?}");
    // The sample layout alone cannot distinguish the two profiles. Check
    // both directions, for the master and for an extra output.
    let other = if profile == "mov_prores4444" { "mov_prores4444xq" } else { "mov_prores4444" };
    for main in [true, false] {
        let field = if main { &mut job["preset"] } else { &mut job["extra_outputs"][0]["preset"] };
        *field = json!(other);
        std::fs::write(&path, job.to_string())?;
        let wrong = run(&["--verify", "job.json"])?;
        assert_eq!(wrong.status.code(), Some(1), "{wrong:?}");
        assert!(String::from_utf8_lossy(&wrong.stdout).contains("expected ProRes 4444"), "{wrong:?}");
        job["preset"] = json!(profile);
    }
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn picture_measurement_compares_the_ordered_edit_and_each_companion_at_delivery_size() -> Result<()> {
    use std::fs;
    let dir = std::env::temp_dir().join(format!("adam_measure_{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let path = dir.join("job.json");
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(args).output();
    let plate = dir.join("plate.png");
    // All full-resolution values are neutral. A checkerboard of 0.125 and
    // 0.625 averages to 0.375 in both scaled outputs, with 0.5 alpha.
    image::ImageBuffer::from_fn(192, 112, |x, y| {
        let v = if (x + y) % 2 == 0 { 8192u16 } else { 40960 };
        image::Rgba([v, v, v, 32768])
    })
    .save(&plate)?;
    image::ImageBuffer::from_pixel(192, 112, image::Rgba([60000u16, 60000, 60000, 65535])).save(dir.join("white.png"))?;
    let pin = format!("{:x}", Sha256::digest(fs::read(&plate)?));
    let mut job = json!({
        "frames":["plate.png", "white.png", "plate.png"], "fps":[24,1], "silent":true,
        "frame_sha256":[pin, null, null], "decode_workers":2,
        "preset":"mov_prores4444", "output":"master.mov",
        "extra_outputs":[
            {"preset":"mov_prores422hq","output":"half.mov","half_size":true},
            {"preset":"mov_prores4444","output":"quarter.mov","quarter_size":true}
        ]
    });
    fs::write(&path, job.to_string())?;
    let export = run(&["job.json"])?;
    assert!(export.status.success(), "{export:?}");
    let movie = fs::read(dir.join("master.mov"))?;
    let plain = run(&["--verify", "job.json"])?;
    assert!(plain.status.success(), "{plain:?}");
    assert!(serde_json::from_slice::<Value>(&plain.stdout)?.get("pictures").is_none());
    let measure = || -> Result<Value> {
        let output = run(&["--verify", "--measure-pictures", "job.json"])?;
        assert!(output.status.success(), "{output:?}");
        Ok(serde_json::from_slice(&output.stdout)?)
    };
    let correct = measure()?;
    assert_eq!(correct["frames_sha256_verified"], 1);
    for (item, scale, alpha) in [(&correct, 1, true), (&correct["extra_outputs"][0], 2, false), (&correct["extra_outputs"][1], 4, true)] {
        let picture = &item["pictures"];
        assert_eq!(picture["frames"], 3);
        assert_eq!(picture["pixels"], 192 * 112 * 3 / (scale * scale));
        assert!(picture["rgb"]["rmse"].as_f64().unwrap() < 0.03, "{picture}");
        assert_eq!(picture.get("alpha").is_some(), alpha);
        if alpha {
            assert!(picture["alpha"]["max_abs"].as_f64().unwrap() < 0.002, "{picture}");
        }
    }
    // Same packet timing and dimensions, but an entirely different second plate.
    job["frames"][1] = json!("plate.png");
    fs::write(&path, job.to_string())?;
    let changed = measure()?;
    for item in [&changed, &changed["extra_outputs"][0], &changed["extra_outputs"][1]] {
        assert_eq!(item["pictures"]["worst_rgb"]["index"], 1);
        assert!(item["pictures"]["worst_rgb"]["rmse"].as_f64().unwrap() > 0.5);
    }
    assert!(changed["pictures"]["alpha"]["max_abs"].as_f64().unwrap() > 0.49);
    job["frames"][0] = json!("white.png");
    fs::write(&path, job.to_string())?;
    let wrong = run(&["--verify", "job.json", "--measure-pictures"])?;
    assert_eq!(wrong.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&wrong.stdout).contains("SHA-256 mismatch"));
    assert_eq!(fs::read(dir.join("master.mov"))?, movie);
    fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn pin_pngs_by_edit_position_before_publishing_any_movie() -> Result<()> {
    use std::fs;

    let dir = std::env::temp_dir().join(format!("adam_pins_{}", std::process::id()));
    fs::create_dir_all(dir.join("approved"))?;
    fs::create_dir_all(dir.join("new"))?;
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut wav = hound::WavWriter::create(dir.join("mix.wav"), spec)?;
    for _ in 0..4 * 2000 * 2 {
        wav.write_sample(0i16)?;
    }
    wav.finalize()?;
    let plate = |path: &str, red: u16| -> Result<String> {
        let path = dir.join(path);
        image::ImageBuffer::from_pixel(192, 112, image::Rgba([red, 15000, 30000, 65535])).save(&path)?;
        Ok(format!("{:x}", Sha256::digest(fs::read(path)?)))
    };
    let a = plate("approved/a.png", 40000)?;
    let b = plate("approved/b.png", 50000)?;
    let c = plate("new/c.png", 60000)?;
    let mut job = json!({
        "frames":["approved/a.png","new/c.png","approved/a.png","approved/b.png"],
        "fps":[24,1],"soundtrack":"mix.wav","preset":"mov_prores422hq","output":"master.mov",
        "extra_outputs":[{"preset":"mov_prores422hq","output":"half.mov","half_size":true}]
    });
    let run = |job: &Value, args: &[&str], code| -> Result<Value> {
        fs::write(dir.join("job.json"), job.to_string())?;
        let out = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(args).output()?;
        assert_eq!(out.status.code(), Some(code), "{args:?} {job}: {out:?}");
        // This short edit emits only the summary or the error.
        Ok(serde_json::from_slice(&out.stdout)?)
    };
    let schema = run(&job, &["--schema"], 0)?;
    let pins = &schema["properties"]["frame_sha256"];
    assert_eq!(pins["type"], "array");
    assert_eq!(pins["contains"]["type"], "string");
    assert_eq!(pins["items"]["type"], json!(["string", "null"]));
    assert_eq!(pins["items"]["maxLength"], 64);
    for invalid in [
        Value::Null,
        json!([]),
        json!([a]),
        json!([a, null, null, b, b]),
        json!([null, null, null, null]),
        json!([a, 123, null, b]),
        json!([a, "f".repeat(63), null, b]),
        json!([a, "g".repeat(64), null, b]),
    ] {
        job["frame_sha256"] = invalid;
        let error = run(&job, &["--check", "job.json"], 1)?;
        assert!(error["error"].as_str().unwrap().contains("frame_sha256"), "{error}");
    }
    let master = dir.join("master.mov");
    let half = dir.join("half.mov");
    assert!(!master.exists() && !half.exists());

    for (workers, hashes, expected) in [(0, json!([a, c, a, b]), 4), (4, json!([a, null, a.to_uppercase(), b]), 3)] {
        job["decode_workers"] = json!(workers);
        job["frame_sha256"] = hashes;
        let summary = run(&job, &["job.json"], 0)?;
        assert_eq!(summary["frames_sha256_verified"], expected);

        // Both wrong files have valid headers. Only export checks the source bytes.
        job["frames"].as_array_mut().unwrap().swap(2, 3);
        for mode in ["--check", "--verify"] {
            let report = run(&job, &[mode, "job.json"], 0)?;
            assert!(report.get("frames_sha256_verified").is_none());
        }
        let before = (fs::read(&master)?, fs::read(&half)?);
        let failed = run(&job, &["job.json"], 1)?;
        let error = failed["error"].as_str().unwrap().to_ascii_lowercase();
        for detail in ["frame 3", "b.png", "sha-256", a.as_str(), b.as_str()] {
            assert!(error.contains(detail), "{error}");
        }
        assert_eq!(fs::read(&master)?, before.0);
        assert_eq!(fs::read(&half)?, before.1);
        assert!(!fs::read_dir(&dir)?.any(|entry| entry.unwrap().file_name().to_string_lossy().contains(".tmp-")));
        job["frames"].as_array_mut().unwrap().swap(2, 3);
    }

    // Hash the entire file even when the PNG decoder stops at IEND.
    let last = dir.join("approved/b.png");
    let mut stale = fs::read(&last)?;
    stale.push(0);
    fs::write(last, stale)?;
    let error = run(&job, &["job.json"], 1)?;
    let message = error["error"].as_str().unwrap();
    assert!(message.contains("frame 4") && message.contains("SHA-256 mismatch"), "{error}");
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn export_and_recover() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("adam_review_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let dest = dir.join("review.mov");
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut wav = hound::WavWriter::create(dir.join("track.wav"), spec)?;
    for i in 0..8008i16 {
        wav.write_sample(i)?;
        wav.write_sample(-i)?;
    }
    wav.finalize()?;
    let png = dir.join("plate.png");
    image::RgbImage::new(192, 108).save(&png)?;
    let mut job = json!({"frames":vec!["plate.png";5],"fps":[30000,1001],"soundtrack":"track.wav","preset":"mov_prores422hq","output":"review.mov"});
    let path = dir.join("job.json");
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(args).output();
    let schema: Value = serde_json::from_slice(&run(&["--schema"])?.stdout)?;
    assert_eq!(schema["properties"]["fps"]["minItems"], 2);
    assert_eq!(schema["properties"]["intra_frames"]["items"]["minimum"], 0);
    let primary = &schema["properties"]["h264_kbps"];
    assert_eq!(primary["maximum"], adam_video::MAX_H264_KBPS);
    let extras = &schema["properties"]["extra_outputs"];
    assert_eq!(primary, &extras["items"]["properties"]["h264_kbps"]);
    let quality = &schema["properties"]["h264_mf_quality"];
    assert_eq!(quality["minimum"], 1);
    assert_eq!(quality["maximum"], 100);
    assert_eq!(quality, &extras["items"]["properties"]["h264_mf_quality"]);
    assert_eq!(extras["maxItems"], 3);
    assert_eq!(extras["items"]["properties"]["quarter_size"]["default"], false);
    std::fs::write(&path, job.to_string())?;
    std::fs::write(&dest, b"old")?;
    assert_eq!(schema["properties"]["decode_workers"]["default"], 0);

    // Check the requests without assuming an H.264 encoder on the test machine.
    let mut rates = job.clone();
    rates["h264_kbps"] = json!(80000);
    std::fs::write(&path, rates.to_string())?;
    let bad = run(&["--check", "job.json"])?;
    assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stdout).contains("h264_kbps"));
    rates["preset"] = json!("mp4_h264");
    rates["output"] = json!("review.mp4");
    rates["extra_outputs"] = json!([{"preset":"mp4_h264","output":"proxy.mp4","half_size":true,"h264_kbps":6000}]);
    std::fs::write(&path, rates.to_string())?;
    let preview = run(&["--check", "job.json"])?;
    assert!(preview.status.success(), "{preview:?}");
    let info: Value = serde_json::from_slice(&preview.stdout)?;
    assert_eq!(info["h264_kbps"], 80000);
    assert_eq!(info["extra_outputs"][0]["h264_kbps"], 6000);
    let mut quality = rates.clone();
    quality["h264_mf_quality"] = json!(100);
    std::fs::write(&path, quality.to_string())?;
    let conflict = run(&["--check", "job.json"])?;
    assert!(!conflict.status.success() && String::from_utf8_lossy(&conflict.stdout).contains("h264_mf_quality"));
    quality["h264_kbps"] = Value::Null;
    std::fs::write(&path, quality.to_string())?;
    let info: Value = serde_json::from_slice(&run(&["--check", "job.json"])?.stdout)?;
    assert_eq!(info["h264_mf_quality"], 100);
    assert_eq!(info["extra_outputs"][0]["h264_kbps"], 6000);
    assert!(info.get("h264_kbps").is_none());
    quality["extra_outputs"][0]["h264_mf_quality"] = json!(1);
    std::fs::write(&path, quality.to_string())?;
    let conflict = run(&["--check", "job.json"])?;
    assert!(!conflict.status.success() && String::from_utf8_lossy(&conflict.stdout).contains("h264_mf_quality"));
    quality["extra_outputs"][0]["h264_kbps"] = Value::Null;
    std::fs::write(&path, quality.to_string())?;
    let info: Value = serde_json::from_slice(&run(&["--check", "job.json"])?.stdout)?;
    assert_eq!(info["extra_outputs"][0]["h264_mf_quality"], 1);
    for invalid in [0, 101] {
        quality["extra_outputs"][0]["h264_mf_quality"] = json!(invalid);
        std::fs::write(&path, quality.to_string())?;
        let bad = run(&["--check", "job.json"])?;
        assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stdout).contains("h264_mf_quality"));
    }
    let mut wrong = job.clone();
    wrong["h264_mf_quality"] = json!(80);
    std::fs::write(&path, wrong.to_string())?;
    let bad = run(&["--check", "job.json"])?;
    assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stdout).contains("h264_mf_quality"));

    for invalid in [0, adam_video::MAX_H264_KBPS + 1] {
        rates["extra_outputs"][0]["h264_kbps"] = json!(invalid);
        std::fs::write(&path, rates.to_string())?;
        let bad = run(&["--check", "job.json"])?;
        assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stdout).contains("h264_kbps"));
    }
    assert!(!dir.join("review.mp4").exists() && !dir.join("proxy.mp4").exists());

    job["decode_workers"] = json!(5);
    std::fs::write(&path, job.to_string())?;
    let invalid = run(&["--check", "job.json"])?;
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stdout).contains("decode_workers"));
    job["decode_workers"] = json!(3);
    std::fs::write(&path, job.to_string())?;
    let check = run(&["--check", "job.json"])?;
    assert!(check.status.success(), "{check:?}");
    assert_eq!(std::fs::read(&dest)?, b"old");
    for frames in [json!([5]), json!([2, 2]), json!([3, 1])] {
        job["intra_frames"] = frames;
        std::fs::write(&path, job.to_string())?;
        let bad = run(&["--check", "job.json"])?;
        assert!(!bad.status.success());
        assert!(String::from_utf8_lossy(&bad.stdout).contains("intra_frames"));
        assert_eq!(std::fs::read(&dest)?, b"old");
    }
    job["intra_frames"] = json!([0, 2, 4]);
    std::fs::write(&path, job.to_string())?;
    assert!(run(&["--check", "job.json"])?.status.success());
    job["frames"][3] = json!("absent.png");
    std::fs::write(&path, job.to_string())?;
    let failure = run(&["job.json"])?;
    assert!(!failure.status.success());
    assert!(String::from_utf8_lossy(&failure.stdout).contains("frame 4"));
    assert_eq!(std::fs::read(&dest)?, b"old");
    job["frames"][3] = json!("plate.png");
    job["fps"] = json!([24, 1]);
    std::fs::write(&path, job.to_string())?;
    let failure = run(&["job.json"])?;
    assert!(!failure.status.success());
    assert!(String::from_utf8_lossy(&failure.stdout).contains("10000 samples"));
    assert_eq!(std::fs::read(&dest)?, b"old");
    job["fps"] = json!([30000, 1001]);
    job["extra_outputs"] = json!([{"preset":"mov_prores422hq","output":"./review.mov"}]);
    std::fs::write(&path, job.to_string())?;
    assert!(!run(&["--check", "job.json"])?.status.success());
    assert_eq!(std::fs::read(&dest)?, b"old");
    job["extra_outputs"] = json!([{"preset":"mov_prores422hq","output":"half.mov","half_size":true}]);
    std::fs::write(&path, job.to_string())?;
    let preview = run(&["--check", "job.json"])?;
    assert!(preview.status.success(), "{preview:?}");
    let info: Value = serde_json::from_slice(&preview.stdout)?;
    assert_eq!(info["extra_outputs"][0]["width"], 96);
    assert_eq!(info["extra_outputs"][0]["height"], 54);
    assert!(!dir.join("half.mov").exists());
    let result = run(&["job.json"])?;
    assert!(result.status.success(), "{result:?}");
    assert!(serde_json::from_slice::<Value>(&result.stdout)?.get("frames_sha256_verified").is_none());
    let verified = run(&["--verify", "job.json"])?;
    assert!(verified.status.success(), "{verified:?}");
    let report: Value = serde_json::from_slice(&verified.stdout)?;
    for stream in [&report, &report["extra_outputs"][0]] {
        assert_eq!(stream["verification"]["audio_sample_pairs"], 8008);
        assert_eq!(stream["verification"]["pcm_exact"], true);
        assert_eq!(stream["verification"]["video_packets"], 5);
        assert!(stream["verification"].get("aac").is_none());
    }
    ff::init()?;
    for (file, width, height) in [(dest.clone(), 192, 108), (dir.join("half.mov"), 96, 54)] {
        let mut clip = ff::format::input(&file)?;
        let picture = clip.streams().best(ff::media::Type::Video).unwrap();
        let decoder = ff::codec::context::Context::from_parameters(picture.parameters())?.decoder().video()?;
        assert_eq!((decoder.width(), decoder.height()), (width, height));
        assert_eq!(picture.frames(), 5);
        let s = clip.streams().best(ff::media::Type::Audio).unwrap();
        assert_eq!(s.parameters().id(), ff::codec::Id::PCM_S16LE);
        let id = s.index();
        let data: Vec<_> = clip.packets().filter(|(st, _)| st.index() == id).flat_map(|(_, p)| p.data().unwrap().to_vec()).collect();
        assert_eq!(data.len(), 8008 * 4);
        for (i, pair) in data.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(pair[..2], (i as i16).to_le_bytes());
            assert_eq!(pair[2..], (-(i as i16)).to_le_bytes());
        }
    }
    let bytes = std::fs::read(&dest)?;
    std::fs::copy(&dest, dir.join("half.mov"))?;
    let swapped = run(&["--verify", "job.json"])?;
    assert!(!swapped.status.success() && String::from_utf8_lossy(&swapped.stdout).contains("96 by 54"), "{swapped:?}");
    let mut wav = hound::WavWriter::create(dir.join("track.wav"), spec)?;
    for i in 0..8008i16 {
        wav.write_sample(i)?;
        wav.write_sample(if i == 244 { 42 } else { -i })?;
    }
    wav.finalize()?;
    let wrong = run(&["--verify", "job.json"])?;
    assert!(!wrong.status.success() && String::from_utf8_lossy(&wrong.stdout).contains("pair 244, channel 1"), "{wrong:?}");
    assert_eq!(std::fs::read(&dest)?, bytes);
    // Quarter size needs even dimensions after both reductions. The first
    // fixture's height (108) has an even half and an odd quarter.
    let small = json!({"output":"small.mov","preset":"mov_prores422hq","quarter_size":true});
    job["extra_outputs"] = json!([small]);
    std::fs::write(&path, job.to_string())?;
    let bad = run(&["--check","job.json"])?;
    assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stdout).contains("divisible by eight"));
    assert!(!dir.join("small.mov").exists());
    image::RgbImage::new(192, 112).save(&png)?;
    job["extra_outputs"][0]["half_size"] = json!(true);
    std::fs::write(&path, job.to_string())?;
    let bad = run(&["--check","job.json"])?;
    assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stdout).contains("half_size or quarter_size"));
    job["extra_outputs"] = json!([small, {"output":"full.mov","preset":"mov_prores422hq"},
        {"output":"half.mov","preset":"mov_prores422hq","half_size":true}]);
    std::fs::write(&path, job.to_string())?;
    for args in [&["--check","job.json"][..], &["job.json"][..]] {
        let output = run(args)?;
        assert!(output.status.success(), "{output:?}");
        let report: Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(report["extra_outputs"][0]["width"], 48);
        assert_eq!(report["extra_outputs"][0]["height"], 28);
    }
    for (name, width, height) in [("review.mov",192,112), ("small.mov",48,28), ("full.mov",192,112), ("half.mov",96,56)] {
        let clip = ff::format::input(&dir.join(name))?;
        let picture = clip.streams().best(ff::media::Type::Video).unwrap();
        let decoder = ff::codec::context::Context::from_parameters(picture.parameters())?.decoder().video()?;
        assert_eq!((decoder.width(), decoder.height()), (width, height));
        assert_eq!(picture.frames(), 5);
        assert_eq!(clip.streams().best(ff::media::Type::Audio).unwrap().duration(), 8008);
    }
    // --verify checks each copy at its own size, the quarter-size one included
    let verified = run(&["--verify", "job.json"])?;
    assert!(verified.status.success(), "{verified:?}");
    let report: Value = serde_json::from_slice(&verified.stdout)?;
    assert_eq!(report["extra_outputs"].as_array().map(Vec::len), Some(3), "{report}");
    assert!(report["extra_outputs"].as_array().unwrap().iter().all(|o| o["verification"].is_object()), "{report}");
    job["extra_outputs"].as_array_mut().unwrap().push(json!({"output":"fourth.mov","preset":"mov_prores422hq"}));
    std::fs::write(&path, job.to_string())?;
    let bad = run(&["--check","job.json"])?;
    assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stdout).contains("at most three"));
    assert!(!dir.join("fourth.mov").exists());
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn export_pcm24_preserves_low_bits_and_extremes() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("adam_review_24_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 24, sample_format: hound::SampleFormat::Int };
    let mut wav = hound::WavWriter::create(dir.join("track.wav"), spec)?;
    let mut expected = Vec::new();
    for x in [-8388608i32, 8388607, 0, 1, -1, 0x123456, -0x789abc].into_iter().cycle().take(8008 * 2) {
        wav.write_sample(x)?;
        expected.extend_from_slice(&x.to_le_bytes()[..3]);
    }
    wav.finalize()?;
    image::RgbImage::new(192, 108).save(dir.join("plate.png"))?;
    let job = json!({"frames":vec!["plate.png";5],"fps":[30000,1001],"soundtrack":"track.wav","preset":"mov_prores422hq","output":"review.mov"});
    std::fs::write(dir.join("job.json"), job.to_string())?;
    for args in [vec!["--check", "job.json"], vec!["job.json"], vec!["--verify", "job.json"]] {
        let run = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(args).output()?;
        assert!(run.status.success(), "{run:?}");
    }
    ff::init()?;
    {
        let mut clip = ff::format::input(&dir.join("review.mov"))?;
        let sound = clip.streams().best(ff::media::Type::Audio).unwrap();
        assert_eq!(sound.parameters().id(), ff::codec::Id::PCM_S24LE);
        let id = sound.index();
        let data: Vec<_> = clip.packets().filter(|(st, _)| st.index() == id).flat_map(|(_, p)| p.data().unwrap().to_vec()).collect();
        assert_eq!(data, expected);
    }
    // Preserve the existing format checks on unapproved PCM formats and layouts.
    for bad in [
        hound::WavSpec { bits_per_sample: 32, sample_format: hound::SampleFormat::Float, ..spec },
        hound::WavSpec { bits_per_sample: 32, ..spec },
        hound::WavSpec { channels: 1, ..spec },
        hound::WavSpec { sample_rate: 44100, ..spec },
    ] {
        let path = dir.join("other.wav");
        let mut file = hound::WavWriter::create(&path, bad)?;
        for _ in 0..8008 * bad.channels as usize {
            match bad.sample_format {
                hound::SampleFormat::Int => file.write_sample(0i32)?,
                hound::SampleFormat::Float => file.write_sample(0f32)?,
            }
        }
        file.finalize()?;
        let err = adam_video::check_soundtrack(&path, 5, (30000, 1001)).unwrap_err();
        assert!(err.to_string().contains("PCM24"));
    }
    for file in ["review.mov", "track.wav", "plate.png", "job.json", "other.wav"] {
        std::fs::remove_file(dir.join(file))?;
    }
    std::fs::remove_dir(dir)?;
    Ok(())
}

/// Decode only the audio. The software H.264 path is optional in local FFmpeg installs.
#[test]
fn verify_aac_recovers_the_mix_clock_and_measures_error() -> Result<()> {
    ff::init()?;
    if ["libopenh264", "libx264"].iter().all(|n| ff::encoder::find_by_name(n).is_none()) {
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("adam_review_aac_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 24, sample_format: hound::SampleFormat::Int };
    let mut wav = hound::WavWriter::create(dir.join("track.wav"), spec)?;
    for i in 0..8008 {
        for phase in [0.07, 0.13] {
            wav.write_sample(((i as f64 * phase).sin() * 1200000.) as i32)?;
        }
    }
    wav.finalize()?;
    image::RgbImage::new(192, 108).save(dir.join("plate.png"))?;
    let job = json!({"frames":vec!["plate.png";5],"fps":[30000,1001],"soundtrack":"track.wav","preset":"mp4_h264","output":"review.mp4"});
    std::fs::write(dir.join("job.json"), job.to_string())?;
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).env("GEAR_COMP_H264_ENCODER", "libopenh264,libx264").args(args).output()
    };
    let export = run(&["job.json"])?;
    assert!(export.status.success(), "{export:?}");
    let result = run(&["--verify", "job.json"])?;
    assert!(result.status.success(), "{result:?}");
    let read: Value = serde_json::from_slice(&result.stdout)?;
    let info = &read["verification"];
    assert_eq!(info["audio_sample_pairs"], 8008);
    assert_eq!(info["pcm_exact"], false);
    assert_eq!(info["video_packets"], 5);
    for ch in [0, 1] {
        assert!(info["aac"]["snr_db"][ch].as_f64().unwrap() > 12., "{info}");
    }
    // An equal-length silent reference keeps the clock valid. The
    // residual must now include the whole signal. There is no SNR.
    let mut wav = hound::WavWriter::create(dir.join("track.wav"), spec)?;
    for _ in 0..16016 {
        wav.write_sample(0i32)?;
    }
    wav.finalize()?;
    let silent = run(&["--verify", "job.json"])?;
    assert!(silent.status.success(), "{silent:?}");
    let report: Value = serde_json::from_slice(&silent.stdout)?;
    let aac = &report["verification"]["aac"];
    assert_eq!(aac["signal_dbfs"], json!([null, null]));
    assert_eq!(aac["snr_db"], json!([null, null]));
    for ch in [0, 1] {
        assert!(aac["error_dbfs"][ch].as_f64().unwrap() > -28., "{aac}");
    }
    for file in ["review.mp4", "track.wav", "plate.png", "job.json"] {
        std::fs::remove_file(dir.join(file))?;
    }
    std::fs::remove_dir(dir)?;
    Ok(())
}

#[test]
fn header_workers_apply_only_to_the_png_check_and_keep_edit_order() -> Result<()> {
    use std::fs;
    let dir = std::env::temp_dir().join(format!("adam_png_headers_{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let path = dir.join("job.json");
    let run = |workers: &str| {
        Command::new(env!("CARGO_BIN_EXE_gear-comp-review"))
            .current_dir(&dir)
            .env("GEAR_COMP_REVIEW_HEADER_WORKERS", workers)
            .args(["--check", "job.json"])
            .output()
    };
    let mut job = json!({
        "frames":vec!["plate.png"; 32], "fps":[24,1], "silent":true,
        "preset":"mov_prores4444", "output":"master.mov", "decode_workers":0
    });
    image::RgbImage::new(192, 112).save(dir.join("plate.png"))?;
    fs::write(&path, job.to_string())?;
    for workers in ["0", "16"] {
        let r = run(workers)?;
        assert!(r.status.success(), "{r:?}");
        let report: Value = serde_json::from_slice(&r.stdout)?;
        assert_eq!(report["frames"], 32);
        assert_eq!(report["preview"], true);
    }
    for workers in ["-1", "17", "many"] {
        let r = run(workers)?;
        assert_eq!(r.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&r.stdout).contains("GEAR_COMP_REVIEW_HEADER_WORKERS"));
    }
    job["frames"][7] = json!("absent.png");
    job["frames"][9] = json!("wrong.ext");
    fs::write(&path, job.to_string())?;
    let r = run("16")?;
    assert_eq!(r.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&r.stdout).contains("frame 8: absent.png"), "{r:?}");
    job["decode_workers"] = json!(5);
    fs::write(&path, job.to_string())?;
    let r = run("16")?;
    assert_eq!(r.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&r.stdout).contains("decode_workers"));
    assert!(!dir.join("master.mov").exists());
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn silent_review_requires_an_explicit_choice_and_verifies_each_output() -> Result<()> {
    use std::fs;
    let dir = std::env::temp_dir().join(format!("adam_silent_{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let path = dir.join("job.json");
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(args).output();
    let mut job = json!({
        "frames":["plate.png", "plate.png"], "fps":[24,1], "silent":true,
        "preset":"mov_prores4444", "output":"master.mov",
        "extra_outputs":[{"preset":"mov_prores422hq","output":"copy.mov","half_size":true}]
    });
    let image = image::RgbImage::from_pixel(192, 112, image::Rgb([39, 68, 96]));
    image.save(dir.join("plate.png"))?;
    fs::write(&path, job.to_string())?;
    for args in [&["--check", "job.json"][..], &["job.json"], &["--verify", "job.json"]] {
        let result = run(args)?;
        assert!(result.status.success(), "{result:?}");
        let report: Value = serde_json::from_slice(result.stdout.split(|&v| v == b'\n').rfind(|v| !v.is_empty()).unwrap())?;
        assert_eq!(report["silent"], true);
        assert!(report.get("audio_hz").is_none());
        if args[0] == "--verify" {
            for item in [&report, &report["extra_outputs"][0]] {
                assert_eq!(item["verification"]["video_packets"], 2);
                assert_eq!(item["verification"]["audio_sample_pairs"], 0);
            }
        }
    }
    for name in ["master.mov", "copy.mov"] {
        let input = ff::format::input(&dir.join(name))?;
        assert_eq!(input.streams().count(), 1);
        assert!(input.streams().best(ff::media::Type::Video).is_some());
    }
    let schema: Value = serde_json::from_slice(&run(&["--schema"])?.stdout)?;
    assert_eq!(schema["properties"]["silent"]["type"], "boolean");
    // Omission, null and conflicting directions must never drop an intended mix.
    for patch in [json!({}), json!({"silent":false}), json!({"silent":true, "soundtrack":null}), json!({"silent":true, "soundtrack":"mix.wav"})] {
        let mut bad = job.clone();
        let data = bad.as_object_mut().unwrap();
        data.remove("silent");
        data.extend(patch.as_object().unwrap().clone());
        fs::write(&path, bad.to_string())?;
        for args in [&["--check", "job.json"][..], &["job.json"], &["--verify", "job.json"]] {
            let result = run(args)?;
            assert!(!result.status.success(), "{bad}: {result:?}");
        }
    }
    // Same size, codec, frame count and picture clock, but the companion now carries a mix.
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut wav = hound::WavWriter::create(dir.join("mix.wav"), spec)?;
    for _ in 0..8000 {
        wav.write_sample(0_i16)?;
    }
    wav.finalize()?;
    let mixed = json!({"frames":["half.png","half.png"], "fps":job["fps"], "soundtrack":"mix.wav", "preset":"mov_prores422hq", "output":"mix.mov"});
    image::RgbImage::new(96, 56).save(dir.join("half.png"))?;
    fs::write(&path, mixed.to_string())?;
    let result = run(&["job.json"])?;
    assert!(result.status.success(), "{result:?}");
    job["extra_outputs"][0]["output"] = json!("mix.mov");
    fs::write(&path, job.to_string())?;
    let verify = run(&["--verify", "job.json"])?;
    assert!(!verify.status.success());
    assert!(String::from_utf8_lossy(&verify.stdout).contains("unexpected audio"), "{verify:?}");
    fs::remove_dir_all(dir)?;
    Ok(())
}
