use anyhow::Result;
use ffmpeg_next as ff;
use serde_json::{json, Value};
use std::process::Command;

#[test]
fn copy_selected_packets_and_conform_pcm() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("adam_extract_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    for (name, pairs) in [("all", 8008i16), ("clip", 4805i16)] {
        let mut wav = hound::WavWriter::create(dir.join(format!("{name}.wav")), spec)?;
        for i in 0..pairs {
            wav.write_sample(-i)?;
            wav.write_sample(i)?;
        }
        wav.finalize()?;
    }
    let mut frames = vec![];
    for i in 0..5 {
        let file = format!("{i}.png");
        image::RgbImage::from_pixel(192, 108, image::Rgb([i * 40, 32, 144])).save(dir.join(&file))?;
        frames.push(file);
    }
    let write = |v: &Value| std::fs::write(dir.join("job.json"), v.to_string());
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(args).output();
    let schema: Value = serde_json::from_slice(&run(&["--extract", "--schema"])?.stdout)?;
    assert_eq!(schema["properties"]["windows"]["items"]["minItems"], 2);
    write(&json!({"frames":frames,"fps":[30000,1001],"soundtrack":"all.wav","preset":"mov_prores422hq","output":"all.mov"}))?;
    let make = run(&["job.json"])?;
    assert!(make.status.success(), "{make:?}");
    let dest = dir.join("clip.mov");
    std::fs::write(&dest, b"old")?;
    let job = json!({"source":"all.mov","output":"clip.mov","fps":[30000,1001],"windows":[[1,2],[4,4]],"soundtrack":"clip.wav"});
    for (key, bad) in [
        ("windows", json!([])),
        ("windows", json!([[3, 2]])),
        ("windows", json!([[3, 4], [1, 1]])),
        ("windows", json!([[1, 2], [2, 2]])),
        ("windows", json!([[0, 1], [5, 5]])),
        ("fps", json!([24, 1])),
        ("output", json!("all.mov")),
        ("soundtrack", json!("all.wav")),
    ] {
        let mut invalid = job.clone();
        invalid[key] = bad;
        write(&invalid)?;
        let result = run(&["--extract", "job.json"])?;
        assert!(!result.status.success(), "{invalid}");
        assert_eq!(std::fs::read(&dest)?, b"old");
    }
    write(&job)?;
    let check = run(&["--extract", "--check", "job.json"])?;
    assert!(check.status.success(), "{check:?}");
    assert_eq!(std::fs::read(&dest)?, b"old");
    let result = run(&["--extract", "job.json"])?;
    assert!(result.status.success(), "{result:?}");
    ff::init()?;
    let packets = |name: &str| -> Result<_> {
        let mut clip = ff::format::input(&dir.join(name))?;
        let mut v = vec![];
        let mut audio = vec![];
        for (stream, p) in clip.packets() {
            match stream.parameters().medium() {
                ff::media::Type::Video => {
                    assert!(p.is_key());
                    assert_eq!(p.pts(), Some(v.len() as i64 * p.duration()));
                    assert!(p.duration() > 0);
                    assert_eq!(stream.avg_frame_rate(), ff::Rational(30000, 1001));
                    v.push(p.data().unwrap().to_vec());
                }
                ff::media::Type::Audio => audio.extend_from_slice(p.data().unwrap()),
                _ => {}
            }
        }
        Ok((v, audio))
    };
    let verified = run(&["--extract", "--verify", "job.json"])?;
    assert!(verified.status.success(), "{verified:?}");
    assert_eq!(serde_json::from_slice::<Value>(&verified.stdout)?["verified"], true);
    let (master, _) = packets("all.mov")?;
    let (clip, audio) = packets("clip.mov")?;
    assert_eq!(clip.len(), 3);
    for (i, k) in [1, 2, 4].into_iter().enumerate() {
        assert!(clip[i] == master[k], "picture {i} should match {k}");
    }
    assert_eq!(audio.len(), 4805 * 4);
    for (i, pair) in audio.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(pair[..2], (-(i as i16)).to_le_bytes());
        assert_eq!(pair[2..], (i as i16).to_le_bytes());
    }
    let silent = json!({"source":"all.mov","output":"only.mov","fps":[30000,1001],"windows":[[1,2],[4,4]],"silent":true});
    write(&silent)?;
    assert!(run(&["--extract", "--check", "job.json"])?.status.success());
    assert!(run(&["--extract", "job.json"])?.status.success());
    assert!(run(&["--extract", "--verify", "job.json"])?.status.success());
    assert!(!run(&["--extract", "--verify-reuse", "job.json"])?.status.success());
    assert_eq!(packets("only.mov")?, (clip, vec![]));
    std::fs::copy(&dest, dir.join("only.mov"))?;
    assert!(!run(&["--extract", "--verify", "job.json"])?.status.success());
    write(&job)?;
    // PCM24 and the very last sample of the last block. Verification is read-only.
    let write_mix = |last: i32| -> Result<()> {
        let mut wav = hound::WavWriter::create(dir.join("clip.wav"), hound::WavSpec { bits_per_sample: 24, ..spec })?;
        for i in 0..4805 {
            wav.write_sample(-8_388_608 + i)?;
            wav.write_sample(if i == 4804 { last } else { 8_388_607 - i })?;
        }
        wav.finalize()?;
        Ok(())
    };
    write_mix(15)?;
    assert!(run(&["--extract", "job.json"])?.status.success());
    assert!(run(&["--extract", "--verify", "job.json"])?.status.success());
    let saved = std::fs::read(&dest)?;
    write_mix(16)?;
    let bad = run(&["--extract", "--verify", "job.json"])?;
    assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stdout).contains("sample pair 4804, channel 1"), "{bad:?}");
    assert_eq!(saved, std::fs::read(&dest)?);
    std::fs::remove_file(&dest)?;
    assert!(!run(&["--extract", "--verify", "job.json"])?.status.success());
    assert!(!dest.exists());
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

/// Exercise both a normal MOV write and a picture copy across multiple file writes.
/// The MOV trailer also has to seek back to fix up the header at the start of the file.
#[test]
fn large_mov_copy_preserves_picture_and_pcm_boundaries() -> Result<()> {
    use adam_video::{preset, ReviewExtract, VideoWriter, WriterSettings};
    let dir = std::env::temp_dir().join(format!("adam_extract_large_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let settings = WriterSettings { width: 768, height: 432, fps: (24, 1), ..Default::default() };
    let input = dir.join("master.mov");
    let mut movie = VideoWriter::open(&input, preset("mov_prores422hq").unwrap(), &settings)?;
    // A flat frame compresses to a few kilobytes. Give this one plenty of fine detail.
    let mut pixels = vec![1.0; 768 * 432 * 4];
    let mut state = 17u32;
    for rgba in pixels.as_chunks_mut::<4>().0 {
        for c in &mut rgba[..3] {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *c = (state >> 24) as f32 / 255.0;
        }
    }
    for i in 0..36 {
        pixels[..64 * 4].fill(i as f32 / 36.0);
        movie.push_frame(&pixels)?;
    }
    movie.finish()?;
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut mix = hound::WavWriter::create(dir.join("mix.wav"), spec)?;
    for i in 0..34 * 2000 {
        mix.write_sample(i as i16)?;
        mix.write_sample(!(i as i16))?;
    }
    mix.finalize()?;
    let job = ReviewExtract {
        source: "master.mov".into(),
        windows: vec![[0, 15], [18, 35]],
        fps: [24, 1],
        soundtrack: "mix.wav".into(),
        output: "cut.mov".into(),
        replacement: None,
    };
    assert_eq!(job.run(&dir, false)?, 34);
    assert!(dir.join("cut.mov").metadata()?.len() > 4 * 1024 * 1024);
    assert_eq!(job.verify(&dir)?, 34);
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

/// The other codecs whose pictures stand alone: DNxHR from a MOV and from an MXF master is copied
/// picture for picture, like ProRes.
#[test]
fn copy_other_intra_codecs() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("adam_extract_intra_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    // windows [1,2] and [4,4] at 24000/1001: 3 pictures, 6006 sample pairs
    let mut wav = hound::WavWriter::create(dir.join("clip.wav"), spec)?;
    for i in 0..6006i32 {
        wav.write_sample(-(i as i16))?;
        wav.write_sample(i as i16)?;
    }
    wav.finalize()?;
    let (w, h) = (256u32, 144u32);
    let mut tested = vec![];
    for name in ["mov_dnxhr_sq", "mxf_dnxhr_sq"] {
        let preset = adam_video::preset(name).unwrap();
        if let Err(e) = adam_video::preset_available(preset) {
            eprintln!("{name}: {e}: skipped");
            continue;
        }
        let master = format!("{name}.{}", preset.container.ext());
        let settings = adam_video::WriterSettings { width: w, height: h, fps: (24000, 1001), ..Default::default() };
        let mut writer = adam_video::VideoWriter::open(&dir.join(&master), preset, &settings)?;
        for i in 0..6 {
            let v = i as f32 / 6.0;
            writer.push_frame(&[v, 0.25, 1.0 - v, 1.0].repeat((w * h) as usize))?;
        }
        writer.finish()?;
        let output = format!("{name}_clip.mov");
        let job = json!({"source":master,"output":output,"fps":[24000,1001],"windows":[[1,2],[4,4]],"soundtrack":"clip.wav"});
        std::fs::write(dir.join("job.json"), job.to_string())?;
        let result = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(["--extract", "job.json"]).output()?;
        assert!(result.status.success(), "{name}: {result:?}");
        let verify = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(["--extract", "--verify", "job.json"]).output()?;
        assert!(verify.status.success(), "{name}: {verify:?}");
        let master_pictures = pictures(&dir.join(&master))?;
        assert_eq!(master_pictures.len(), 6, "{name}");
        let clip = pictures(&dir.join(&output))?;
        assert_eq!(clip.len(), 3, "{name}");
        for (i, k) in [1, 2, 4].into_iter().enumerate() {
            assert!(clip[i] == master_pictures[k], "{name}: picture {i} should match {k}");
        }
        tested.push(name);
    }
    assert!(tested.contains(&"mov_dnxhr_sq"), "{tested:?}");
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

/// A revision: pictures of a second MOV made like the master take the place of ranges of it, every
/// other picture stays the master's own packet, and a replacement that does not fit is refused
/// with the old output left as it was.
#[test]
fn replace_ranges_from_a_second_movie() -> Result<()> {
    use adam_video::{ColorTags, Matrix, WriterSettings};
    let dir = std::env::temp_dir().join(format!("adam_extract_replace_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    // windows [1,4] and [6,7] at 24000/1001: 6 pictures, 12012 sample pairs
    let mut wav = hound::WavWriter::create(dir.join("clip.wav"), spec)?;
    for i in 0..12012i32 {
        wav.write_sample(-(i as i16))?;
        wav.write_sample(i as i16)?;
    }
    wav.finalize()?;
    let alike = WriterSettings { width: 256, height: 144, fps: (24000, 1001), ..Default::default() };
    // distinct flat pictures: the master's have no blue, the replacements' are full of it
    let movie = |name: &str, preset: &str, settings: &WriterSettings, count: usize, blue: f32| -> Result<()> {
        let mut writer = adam_video::VideoWriter::open(&dir.join(name), adam_video::preset(preset).unwrap(), settings)?;
        for i in 0..count {
            let v = i as f32 / count as f32;
            writer.push_frame(&[v, 0.25, blue, 1.0].repeat((settings.width * settings.height) as usize))?;
        }
        writer.finish()?;
        Ok(())
    };
    movie("master.mov", "mov_prores422hq", &alike, 8, 0.0)?;
    movie("fix.mov", "mov_prores422hq", &alike, 4, 1.0)?;
    movie("profile.mov", "mov_prores422", &alike, 4, 1.0)?;
    movie("size.mov", "mov_prores422hq", &WriterSettings { width: 128, height: 72, ..alike.clone() }, 4, 1.0)?;
    movie("rate.mov", "mov_prores422hq", &WriterSettings { fps: (24, 1), ..alike.clone() }, 4, 1.0)?;
    let bt601 = ColorTags { matrix: Matrix::Bt601, ..ColorTags::rec709() };
    movie("matrix.mov", "mov_prores422hq", &WriterSettings { color: bt601, ..alike.clone() }, 4, 1.0)?;

    let write = |v: &Value| std::fs::write(dir.join("job.json"), v.to_string());
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(args).output();
    let schema: Value = serde_json::from_slice(&run(&["--extract", "--schema"])?.stdout)?;
    assert_eq!(schema["properties"]["replacement"]["required"], json!(["source", "windows"]));
    assert!(!schema["required"].as_array().unwrap().contains(&json!("replacement")));
    let dest = dir.join("clip.mov");
    std::fs::write(&dest, b"old")?;
    // fix.mov holds master pictures 0, 2, 3 and 6; the review shows 2, 3 and 6 of them
    let held = json!([[0, 0], [2, 3], [6, 6]]);
    let job = json!({"source":"master.mov","output":"clip.mov","fps":[24000,1001],"windows":[[1,4],[6,7]],"soundtrack":"clip.wav",
        "replacement":{"source":"fix.mov","windows":held}});
    for (bad, why) in [
        (json!({"source":"fix.mov","windows":[]}), "no windows"),
        (json!({"source":"fix.mov","windows":[[2,3],[0,0],[6,6]]}), "invalid window"),
        (json!({"source":"fix.mov","windows":[[0,0],[2,3],[3,3]]}), "invalid window"),
        (json!({"source":"fix.mov","windows":[[0,0],[2,3],[8,8]]}), "invalid window"),
        (json!({"source":"fix.mov","windows":[[2,3],[6,6]]}), "holds 4 pictures"),
        (json!({"source":"fix.mov","windows":[[0,0],[2,4],[6,6]]}), "holds 4 pictures"),
        (json!({"source":"profile.mov","windows":held}), "codec tag"),
        (json!({"source":"size.mov","windows":held}), "width"),
        (json!({"source":"rate.mov","windows":held}), "frame rate"),
        (json!({"source":"matrix.mov","windows":held}), "colour"),
        (json!({"source":"none.mov","windows":held}), "missing replacement"),
        (json!({"source":"clip.wav","windows":held}), "expected a MOV or MXF replacement"),
        (json!({"source":"clip.mov","windows":held}), "overwrite"),
        (json!({"source":"fix.mov","windows":held,"fps":[24000,1001]}), "unknown field"),
    ] {
        let mut invalid = job.clone();
        invalid["replacement"] = bad;
        write(&invalid)?;
        let result = run(&["--extract", "job.json"])?;
        let said = String::from_utf8_lossy(&result.stdout).into_owned();
        assert!(!result.status.success() && said.contains(why), "{invalid}: expected {why:?}, got {said}");
        assert_eq!(std::fs::read(&dest)?, b"old", "{invalid}");
    }
    for entry in std::fs::read_dir(&dir)? {
        let name = entry?.file_name();
        assert!(!name.to_string_lossy().contains(".tmp-"), "a refused revision left {name:?} behind");
    }
    write(&job)?;
    let check = run(&["--extract", "--check", "job.json"])?;
    assert!(check.status.success(), "{check:?}");
    assert_eq!(std::fs::read(&dest)?, b"old");
    let result = run(&["--extract", "job.json"])?;
    assert!(result.status.success(), "{result:?}");
    let master = pictures(&dir.join("master.mov"))?;
    let fix = pictures(&dir.join("fix.mov"))?;
    let clip = pictures(&dir.join("clip.mov"))?;
    assert_eq!((master.len(), fix.len(), clip.len()), (8, 4, 6));
    for (i, (from, k)) in [(&master, 1), (&fix, 1), (&fix, 2), (&master, 4), (&fix, 3), (&master, 7)].into_iter().enumerate() {
        assert!(clip[i] == from[k], "picture {i} should be picture {k} of its file");
    }
    let verified = run(&["--extract", "--verify", "job.json"])?;
    assert!(verified.status.success(), "{verified:?}");
    assert_eq!(serde_json::from_slice::<Value>(&verified.stdout)?["replaced"], 3);
    let planned = run(&["--extract", "--verify-reuse", "job.json"])?;
    assert!(planned.status.success(), "{planned:?}");
    let report: Value = serde_json::from_slice(&planned.stdout)?;
    assert_eq!(report["verified"], true);
    let plan = &report["reuse"];
    let result = std::fs::read(&dest)?;
    use sha2::Digest;
    assert_eq!(plan["source_bytes"], dir.join("master.mov").metadata()?.len());
    assert_eq!(plan["output_bytes"], result.len());
    assert_eq!(plan["output_sha256"], format!("{:x}", sha2::Sha256::digest(&result)));
    assert_eq!(plan["ranges"][0]["output_start"], 0);
    // without the replacement, the same job copies the master alone, as before
    let mut plain = job.clone();
    plain.as_object_mut().unwrap().remove("replacement");
    write(&plain)?;
    let saved = std::fs::read(&dest)?;
    let stale = run(&["--extract", "--verify-reuse", "job.json"])?;
    assert!(!stale.status.success());
    assert!(!String::from_utf8_lossy(&stale.stdout).contains("output_sha256"));
    let wrong = run(&["--extract", "--verify", "job.json"])?;
    assert!(!wrong.status.success() && String::from_utf8_lossy(&wrong.stdout).contains("output 1, master frame 2"), "{wrong:?}");
    assert_eq!(std::fs::read(&dest)?, saved);
    let result = run(&["--extract", "job.json"])?;
    assert!(result.status.success(), "{result:?}");
    let clip = pictures(&dir.join("clip.mov"))?;
    for (i, k) in [1, 2, 3, 4, 6, 7].into_iter().enumerate() {
        assert!(clip[i] == master[k], "picture {i} should match {k}");
    }
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

/// The video packets of a file, in order.
fn pictures(path: &std::path::Path) -> Result<Vec<Vec<u8>>> {
    ff::init()?;
    let mut file = ff::format::input(path)?;
    let mut v = vec![];
    for (stream, p) in file.packets() {
        if stream.parameters().medium() == ff::media::Type::Video {
            v.push(p.data().unwrap().to_vec());
        }
    }
    Ok(v)
}

/// A revision of a master that is not ProRes: DNxHR from a MOV and from an MXF master, a
/// replacement of another DNxHR profile refused, and an MXF master refusing a MOV replacement.
#[test]
fn replace_ranges_in_other_intra_codecs() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("adam_extract_replace_dnx_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    // windows [1,4] at 24000/1001: 4 pictures, 8008 sample pairs
    let mut wav = hound::WavWriter::create(dir.join("clip.wav"), spec)?;
    for i in 0..8008i32 {
        wav.write_sample(-(i as i16))?;
        wav.write_sample(i as i16)?;
    }
    wav.finalize()?;
    let settings = adam_video::WriterSettings { width: 256, height: 144, fps: (24000, 1001), ..Default::default() };
    let movie = |name: &str, preset: &str, count: usize, blue: f32| -> Result<()> {
        let mut writer = adam_video::VideoWriter::open(&dir.join(name), adam_video::preset(preset).unwrap(), &settings)?;
        for i in 0..count {
            let v = i as f32 / count as f32;
            writer.push_frame(&[v, 0.25, blue, 1.0].repeat((settings.width * settings.height) as usize))?;
        }
        writer.finish()?;
        Ok(())
    };
    let run = |job: &Value| -> Result<std::process::Output> {
        std::fs::write(dir.join("job.json"), job.to_string())?;
        Ok(Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(["--extract", "job.json"]).output()?)
    };
    let mut tested = vec![];
    for (ext, sq, hq) in [("mov", "mov_dnxhr_sq", "mov_dnxhr_hq"), ("mxf", "mxf_dnxhr_sq", "mxf_dnxhr_hq")] {
        if let Err(e) = adam_video::preset_available(adam_video::preset(sq).unwrap()) {
            eprintln!("{sq}: {e}: skipped");
            continue;
        }
        let (master, fix, other) = (format!("master.{ext}"), format!("fix.{ext}"), format!("hq.{ext}"));
        movie(&master, sq, 6, 0.0)?;
        movie(&fix, sq, 2, 1.0)?;
        movie(&other, hq, 2, 1.0)?;
        let output = format!("clip_{ext}.mov");
        // fix holds master pictures 2 and 4
        let job = json!({"source":master,"output":output,"fps":[24000,1001],"windows":[[1,4]],"soundtrack":"clip.wav",
            "replacement":{"source":fix,"windows":[[2,2],[4,4]]}});
        let mut profile = job.clone();
        profile["replacement"]["source"] = json!(other);
        let result = run(&profile)?;
        let said = String::from_utf8_lossy(&result.stdout).into_owned();
        assert!(!result.status.success() && said.contains("match"), "{ext}: another DNxHR profile was accepted: {said}");
        let result = run(&job)?;
        assert!(result.status.success(), "{ext}: {result:?}");
        let summary: Value = serde_json::from_slice(&result.stdout)?;
        assert_eq!((summary["frames"].as_u64(), summary["replaced"].as_u64()), (Some(4), Some(2)), "{ext}: {summary}");
        let (m, f, c) = (pictures(&dir.join(&master))?, pictures(&dir.join(&fix))?, pictures(&dir.join(&output))?);
        assert_eq!((m.len(), f.len(), c.len()), (6, 2, 4), "{ext}");
        for (i, (from, k)) in [(&m, 1), (&f, 0), (&m, 3), (&f, 1)].into_iter().enumerate() {
            assert!(c[i] == from[k], "{ext}: picture {i} should be picture {k} of its file");
        }
        tested.push(ext);
    }
    if tested.contains(&"mxf") {
        // an MXF master takes an MXF replacement only
        let job = json!({"source":"master.mxf","output":"clip.mov","fps":[24000,1001],"windows":[[1,4]],"soundtrack":"clip.wav",
            "replacement":{"source":"fix.mov","windows":[[2,2],[4,4]]}});
        let result = run(&job)?;
        let said = String::from_utf8_lossy(&result.stdout).into_owned();
        assert!(!result.status.success() && said.contains("master's container"), "{said}");
    }
    assert!(tested.contains(&"mov"), "{tested:?}");
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

/// A replacement picture whose own header disagrees with the master's is found while the movie is
/// being written, after the temporary file exists: the job stops, that file goes, and the
/// destination keeps what it held.
#[test]
fn a_picture_header_mismatch_found_during_export_leaves_the_destination() -> Result<()> {
    let preset = adam_video::preset("mov_dnxhr_sq").unwrap();
    if let Err(e) = adam_video::preset_available(preset) {
        eprintln!("mov_dnxhr_sq: {e}: skipped");
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("adam_extract_header_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    // windows [1,4] at 24000/1001: 4 pictures, 8008 sample pairs
    let mut wav = hound::WavWriter::create(dir.join("clip.wav"), spec)?;
    for i in 0..8008i32 {
        wav.write_sample(-(i as i16))?;
        wav.write_sample(i as i16)?;
    }
    wav.finalize()?;
    let settings = adam_video::WriterSettings { width: 256, height: 144, fps: (24000, 1001), ..Default::default() };
    for (name, count) in [("master.mov", 6), ("fix.mov", 2)] {
        let mut writer = adam_video::VideoWriter::open(&dir.join(name), preset, &settings)?;
        for i in 0..count {
            writer.push_frame(&[i as f32 / 6.0, 0.25, 0.5, 1.0].repeat((settings.width * settings.height) as usize))?;
        }
        writer.finish()?;
    }
    // the second replacement picture says it is another DNxHR profile (its compression id, at
    // 0x28 in the picture): the stream headers, made from the first picture, still match
    ff::init()?;
    let position = {
        let mut file = ff::format::input(&dir.join("fix.mov"))?;
        let positions: Vec<_> =
            file.packets().filter(|(s, _)| s.parameters().medium() == ff::media::Type::Video).map(|(_, p)| p.position()).collect();
        assert_eq!(positions.len(), 2);
        usize::try_from(positions[1])?
    };
    let mut bytes = std::fs::read(dir.join("fix.mov"))?;
    bytes[position + 0x2b] ^= 0x01;
    std::fs::write(dir.join("fix.mov"), bytes)?;
    let dest = dir.join("clip.mov");
    std::fs::write(&dest, b"old")?;
    let job = json!({"source":"master.mov","output":"clip.mov","fps":[24000,1001],"windows":[[1,4]],"soundtrack":"clip.wav",
        "replacement":{"source":"fix.mov","windows":[[2,2],[4,4]]}});
    std::fs::write(dir.join("job.json"), job.to_string())?;
    let check = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(["--extract", "--check", "job.json"]).output()?;
    assert!(check.status.success(), "the stream headers should match: {check:?}");
    let result = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).args(["--extract", "job.json"]).output()?;
    let said = String::from_utf8_lossy(&result.stdout).into_owned();
    assert!(!result.status.success() && said.contains("replacement of picture 4") && said.contains("picture header"), "{said}");
    assert_eq!(std::fs::read(&dest)?, b"old");
    assert!(!adam_video::temp_video_path(&dest).exists(), "temporary file left");
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
