// The fixture is six 32x32 grey frames, with two B pictures between references.
// Generated with FFmpeg in software, with the text and encoder SEI stripped:
// ffmpeg -f lavfi -i "color=size=32x32:rate=30000/1001" -vf "geq=lum=32+16*N:cb=128:cr=128" -frames:v 6 \
//   -c:v libx264 -x264-params "bframes=2:b-adapt=0:scenecut=0" -threads 1 -bsf:v filter_units=remove_types=6 \
//   -flags:v +bitexact -fflags +bitexact -color_primaries bt709 -color_trc bt709 -colorspace bt709 reordered.mp4
use anyhow::Result;
use ffmpeg_next as ff;
use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};

const FIXTURE: &[u8] = include_bytes!("data/reordered.mp4");

#[derive(PartialEq, Debug)]
struct Picture {
    pts: Option<i64>,
    dts: Option<i64>,
    ticks: i64,
    key: bool,
    data: Vec<u8>,
}

fn packets(path: &Path) -> Result<Vec<Picture>> {
    let mut file = ff::format::input(path)?;
    let video = file.stream(0).unwrap();
    assert_eq!(video.parameters().id(), ff::codec::Id::H264);
    assert_eq!(video.time_base(), ff::Rational(1, 30000));
    if let Some(audio) = file.stream(1) {
        assert_eq!(video.duration(), 6006);
        assert_eq!(audio.duration(), 9610);
        assert_eq!(audio.parameters().id(), ff::codec::Id::AAC);
        assert_eq!(audio.start_time(), 0);
        assert_eq!(audio.time_base(), ff::Rational(1, 48000));
    }
    Ok(file
        .packets()
        .filter(|(s, _)| s.index() == 0)
        .map(|(_, p)| Picture { pts: p.pts(), dts: p.dts(), ticks: p.duration(), key: p.is_key(), data: p.data().unwrap().to_vec() })
        .collect())
}

#[test]
fn change_the_entire_mp4_mix_without_reencoding_or_reordering() -> Result<()> {
    ff::init()?;
    let dir = std::env::temp_dir().join(format!("adam_mix_{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let source = dir.join("source.mp4");
    let dest = dir.join("review.mp4");
    fs::write(&source, FIXTURE)?;
    fs::write(&dest, b"approved")?;
    let write_mix = |length: i32, bits: u16| -> Result<()> {
        let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: bits, sample_format: hound::SampleFormat::Int };
        let mut wav = hound::WavWriter::create(dir.join("mix.wav"), spec)?;
        for i in 0..length {
            let sample = if bits == 24 { 250 * i } else { 0 };
            wav.write_sample(sample)?;
            wav.write_sample(-sample)?;
        }
        Ok(wav.finalize()?)
    };
    let run = |job: &Value, preview: bool, valid: bool| -> Result<Value> {
        fs::write(dir.join("job.json"), job.to_string())?;
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_gear-comp-review"));
        cmd.arg("--extract");
        if preview {
            cmd.arg("--check");
        }
        let result = cmd.arg(dir.join("job.json")).output()?;
        assert_eq!(result.status.success(), valid, "{result:?}");
        let summary: Value = serde_json::from_slice(&result.stdout)?;
        assert_eq!(summary["ok"], valid);
        Ok(summary)
    };
    let job = json!({"source":"source.mp4","output":"review.mp4","fps":[30000,1001],"windows":[[0,5]],"soundtrack":"mix.wav"});
    write_mix(9609, 24)?;
    run(&job, true, false)?;
    write_mix(9610, 24)?;
    assert_eq!(run(&job, true, true)?["frames"], 6);
    for (key, value) in [
        ("windows", json!([[1, 5]])),
        ("windows", json!([[0, 3], [4, 5]])),
        ("fps", json!([30, 1])),
        ("output", json!("review.mov")),
        ("output", json!("source.mp4")),
        ("replacement", json!({"source":"source.mp4","windows":[[0,5]]})),
    ] {
        let mut bad = job.clone();
        bad[key] = value;
        run(&bad, false, false)?;
    }
    assert_eq!(fs::read(&dest)?, b"approved");
    assert_eq!(fs::read(&source)?, FIXTURE);
    // A duplicate presentation slot has the same frame count, rate and duration.
    // Change the second composition offset so its packet presents at slot 2 instead of 3.
    let mut broken = FIXTURE.to_vec();
    let at = broken.windows(4).position(|w| w == b"ctts").unwrap() + 24;
    assert_eq!(&broken[at..at + 4], &4004u32.to_be_bytes());
    broken[at..at + 4].copy_from_slice(&3003u32.to_be_bytes());
    fs::write(&source, broken)?;
    run(&job, true, true)?;
    let failure = run(&job, false, false)?;
    assert!(failure["error"].as_str().unwrap().contains("presentation"), "{failure}");
    assert_eq!(fs::read(&dest)?, b"approved");
    assert!(!adam_video::temp_video_path(&dest).exists());
    fs::write(&source, FIXTURE)?;
    let pictures = packets(&source)?;
    assert_eq!(pictures.len(), 6);
    assert!(pictures[0].dts < Some(0) && pictures[1].pts > pictures[2].pts);
    assert_eq!(run(&job, false, true)?["video"], "packet_copy");
    // The full check requires exact PCM and refuses a lossy AAC track.
    let verify = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).args(["--extract", "--verify"]).arg(dir.join("job.json")).output()?;
    assert!(!verify.status.success() && String::from_utf8_lossy(&verify.stdout).contains("MP4 sound revision"), "{verify:?}");
    let verify_pictures = |valid: bool| -> Result<Value> {
        let result =
            Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).args(["--extract", "--verify-pictures"]).arg(dir.join("job.json")).output()?;
        assert_eq!(result.status.success(), valid, "{result:?}");
        let report: Value = serde_json::from_slice(&result.stdout)?;
        assert_eq!(report["ok"], valid);
        Ok(report)
    };
    let report = verify_pictures(true)?;
    assert_eq!(report["frames"], 6);
    assert_eq!(report["pictures_verified"], true);
    assert_eq!(report["audio_verified"], false);
    assert!(report.get("verified").is_none() && report.get("audio_hz").is_none());
    // Change the final coded picture in place, keeping all sample tables intact.
    let approved = fs::read(&dest)?;
    let mut damaged = approved.clone();
    let last = &pictures.last().unwrap().data;
    let pos = damaged.windows(last.len()).rposition(|w| w == last).unwrap();
    damaged[pos + last.len() - 1] ^= 1;
    fs::write(&dest, &damaged)?;
    let mismatch = verify_pictures(false)?;
    assert!(mismatch["error"].as_str().unwrap().contains("packet 5"), "{mismatch}");
    assert_eq!(fs::read(&dest)?, damaged);
    // Duplicate a presentation timestamp in the output only.
    let mut shifted = approved.clone();
    let ctts = shifted.windows(4).position(|w| w == b"ctts").unwrap() + 24;
    assert_eq!(&shifted[ctts..ctts + 4], &4004u32.to_be_bytes());
    shifted[ctts..ctts + 4].copy_from_slice(&3003u32.to_be_bytes());
    fs::write(&dest, &shifted)?;
    let mismatch = verify_pictures(false)?;
    assert!(mismatch["error"].as_str().unwrap().contains("timing mismatch"), "{mismatch}");
    assert_eq!(fs::read(&dest)?, shifted);
    fs::write(&dest, approved)?;
    assert_eq!(packets(&dest)?, pictures);
    let file = ff::format::input(&dest)?;
    assert_eq!(file.nb_streams(), 2);
    drop(file);
    // A subsequent revision drops the previous mix.
    write_mix(9610, 16)?;
    let mut again = job.clone();
    again["source"] = json!("review.mp4");
    again["output"] = json!("again.mp4");
    run(&again, false, true)?;
    verify_pictures(true)?;
    let path = dir.join("again.mp4");
    assert_eq!(packets(&path)?, pictures);
    assert_eq!(ff::format::input(&path)?.nb_streams(), 2);
    let audio = |file: &Path| -> Result<Vec<u8>> {
        let mut input = ff::format::input(file)?;
        Ok(input.packets().filter(|(s, _)| s.index() == 1).flat_map(|(_, p)| p.data().unwrap().to_vec()).collect())
    };
    assert_ne!(audio(&dest)?, audio(&path)?);
    fs::remove_dir_all(&dir)?;
    Ok(())
}

// Reuse an existing IDR without depending on an installed encoder. An optional
// filler NAL distinguishes the replacement payload. Copy a real dependent
// picture at a join in the rejection cases.
fn idr_reel(path: &Path, fixture: &Path, len: i64, patch: bool, dependent: Option<i64>) -> Result<()> {
    let source = ff::format::input(fixture)?;
    let v = source.stream(0).unwrap();
    let raw = packets(fixture)?;
    let mut out = ff::format::output(path)?;
    {
        let mut track = out.add_stream(ff::encoder::find(ff::codec::Id::None))?;
        track.set_parameters(v.parameters());
        track.set_time_base((1, 30000));
        track.set_rate((30000, 1001));
        track.set_avg_frame_rate((30000, 1001));
    }
    out.write_header()?;
    for i in 0..len {
        let key = Some(i) != dependent;
        let mut block = raw[if key { 0 } else { 1 }].data.clone();
        if patch {
            // A different amount of AVC filler makes each source position identifiable.
            block.extend_from_slice(&((3 + i) as u32).to_be_bytes());
            block.push(12);
            block.extend(std::iter::repeat_n(255, 1 + i as usize));
            block.push(128);
        }
        let mut packet = ff::Packet::copy(&block);
        if key {
            packet.set_flags(ff::packet::Flags::KEY)
        }
        packet.set_pts(Some(i * 1001));
        packet.set_dts(Some(i * 1001));
        packet.set_duration(1001);
        packet.set_stream(0);
        packet.write_interleaved(&mut out)?;
    }
    out.write_trailer()?;
    Ok(())
}

#[test]
fn splice_and_verify_only_from_closed_picture_boundaries() -> Result<()> {
    ff::init()?;
    let dir = std::env::temp_dir().join(format!("adam_avc_splice_{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let fixture = dir.join("fixture.mp4");
    fs::write(&fixture, FIXTURE)?;
    let main = dir.join("main.mp4");
    let patch = dir.join("patch.mp4");
    let output = dir.join("out.mp4");
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut wav = hound::WavWriter::create(dir.join("mix.wav"), spec)?;
    for _ in 0..19220 {
        wav.write_sample(0i16)?;
    }
    wav.finalize()?;
    let job: adam_video::ReviewExtract = serde_json::from_value(json!({
        "source":"main.mp4","output":"out.mp4","fps":[30000,1001],"windows":[[0,5]],"soundtrack":"mix.wav",
        "replacement":{"source":"patch.mp4","windows":[[0,1],[4,5]]}
    }))?;
    idr_reel(&main, &fixture, 6, false, None)?;
    idr_reel(&patch, &fixture, 4, true, None)?;
    assert_eq!(job.run(&dir, true)?, 6);
    assert!(!output.exists());
    assert_eq!(job.run(&dir, false)?, 6);
    assert_eq!(job.replaced(), 4);
    assert_eq!(job.verify_mp4_pictures(&dir)?, 6);
    let approved = fs::read(&output)?;
    let (a, b, result) = (packets(&main)?, packets(&patch)?, packets(&output)?);
    assert_ne!(a[0].data, b[0].data);
    for (i, p) in result.iter().enumerate() {
        let expected = match i {
            2 | 3 => &a[i],
            0 | 1 => &b[i],
            _ => &b[i - 2],
        };
        assert_eq!(p.data, expected.data);
        assert_eq!(p.pts, Some(i as i64 * 1001));
        assert_eq!(p.pts, p.dts);
    }
    // A verification pass must also consult the patch.
    idr_reel(&patch, &fixture, 4, false, None)?;
    assert!(job.verify_mp4_pictures(&dir).is_err());
    for (master_at, patch_at) in [(Some(2), None), (None, Some(2))] {
        idr_reel(&main, &fixture, 6, false, master_at)?;
        idr_reel(&patch, &fixture, 4, true, patch_at)?;
        for check in [true, false] {
            let error = job.run(&dir, check).unwrap_err();
            assert!(format!("{error:#}").contains("IDR"), "{error:#}");
            assert_eq!(fs::read(&output)?, approved);
            assert!(!adam_video::temp_video_path(&output).exists());
        }
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn copy_closed_excerpts_and_rebase_packet_times() -> Result<()> {
    ff::init()?;
    let dir = std::env::temp_dir().join(format!("adam_avc_excerpt_{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let fixture = dir.join("fixture.mp4");
    fs::write(&fixture, FIXTURE)?;
    let main = dir.join("main.mp4");
    let patch = dir.join("patch.mp4");
    let output = dir.join("out.mp4");
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut wav = hound::WavWriter::create(dir.join("mix.wav"), spec)?;
    // Exactly six frames at 30000/1001, rounded once for the complete selection.
    for _ in 0..19220 {
        wav.write_sample(0i16)?;
    }
    wav.finalize()?;
    let mut job: adam_video::ReviewExtract = serde_json::from_value(json!({
        "source":"main.mp4","output":"out.mp4","fps":[30000,1001],"windows":[[0,5]],"soundtrack":"mix.wav"
    }))?;
    idr_reel(&main, &fixture, 10, true, Some(3))?;
    let original = packets(&main)?;
    assert_eq!(job.run(&dir, true)?, 6);
    assert!(!output.exists());
    assert_eq!(job.run(&dir, false)?, 6);
    assert_eq!(job.verify_mp4_pictures(&dir)?, 6);
    assert_eq!(packets(&output)?, original[..6]);
    // The compare pass validates the rest of the master, even after the last
    // selected picture. Damage the filler NAL header of the final packet.
    let damage_filler = |path: &Path, i: usize, packet: &Picture| -> Result<Vec<u8>> {
        let clean = fs::read(path)?;
        let mut broken = clean.clone();
        let data = &packet.data;
        let at = broken.windows(data.len()).rposition(|w| w == data).unwrap();
        // idr_reel adds the NAL type, i + 1 filler bytes and a stop bit.
        let nal = at + data.len() - (i + 3);
        assert_eq!(broken[nal], 12);
        broken[nal] |= 0x80;
        fs::write(path, broken)?;
        Ok(clean)
    };
    let clean = damage_filler(&main, 9, &original[9])?;
    let err = job.verify_mp4_pictures(&dir).unwrap_err();
    assert!(format!("{err:#}").contains("master picture 9"), "{err:#}");
    fs::write(&main, clean)?;
    let mix = std::mem::replace(&mut job.soundtrack, "missing.wav".into());
    assert!(job.verify_mp4_pictures(&dir).is_err());
    job.soundtrack = mix;
    assert_eq!(job.verify_mp4_pictures(&dir)?, 6);
    job.windows = vec![[1, 3], [6, 8]];
    assert!(job.verify_mp4_pictures(&dir).is_err());
    assert_eq!(job.run(&dir, false)?, 6);
    assert_eq!(job.verify_mp4_pictures(&dir)?, 6);
    let result = packets(&output)?;
    for (i, j) in [1, 2, 3, 6, 7, 8].into_iter().enumerate() {
        let p = &result[i];
        assert_eq!(p.data, original[j].data);
        assert_eq!(p.key, original[j].key);
        assert_eq!(p.pts, Some(i as i64 * 1001));
        assert_eq!(p.pts, p.dts);
        assert_eq!(p.ticks, 1001);
    }
    let approved = fs::read(&output)?;
    // A dependent frame is valid inside a window, never as the first frame of either excerpt.
    for start in [1, 6] {
        idr_reel(&main, &fixture, 10, true, Some(start))?;
        for preview in [true, false] {
            let err = job.run(&dir, preview).unwrap_err();
            assert!(format!("{err:#}").contains("IDR"));
            assert_eq!(fs::read(&output)?, approved);
            assert!(!adam_video::temp_video_path(&output).exists());
        }
    }
    // Both excerpts start inside replacement intervals. Advance through the two
    // unselected patch packets and require independent starts on the edited track.
    idr_reel(&main, &fixture, 10, true, None)?;
    job.replacement = Some(serde_json::from_value(json!({"source":"patch.mp4","windows":[[0,1],[5,7]]}))?);
    idr_reel(&patch, &fixture, 5, false, Some(3))?;
    assert!(job.run(&dir, true).is_err());
    assert!(job.run(&dir, false).is_err());
    assert_eq!(fs::read(&output)?, approved);
    idr_reel(&patch, &fixture, 5, false, None)?;
    assert_eq!(job.replaced(), 3);
    assert_eq!(job.run(&dir, false)?, 6);
    assert_eq!(job.verify_mp4_pictures(&dir)?, 6);
    let picked = packets(&patch)?;
    let result = packets(&output)?;
    for (i, picture) in [0, 3, 4].into_iter().zip([1, 3, 4]) {
        assert_eq!(result[i].data, picked[picture].data);
    }
    assert_eq!(result[1].data, original[2].data);
    let silent = adam_video::ReviewExtract {
        source: job.source,
        output: "only.mp4".into(),
        soundtrack: (),
        fps: job.fps,
        windows: job.windows,
        replacement: job.replacement,
    };
    assert_eq!(silent.run_silent(&dir, false)?, 6);
    assert_eq!(silent.verify_silent(&dir)?, 6);
    assert_eq!(packets(&dir.join("only.mp4"))?, result);
    // Master frame 5 maps to patch packet 2, outside either excerpt. A
    // silent verification must still check this packet on the patch clock.
    let mut patched = silent;
    idr_reel(&patch, &fixture, 5, true, None)?;
    patched.output = "second.mp4".into();
    assert_eq!(patched.run_silent(&dir, false)?, 6);
    assert_eq!(patched.verify_silent(&dir)?, 6);
    let revised = packets(&patch)?;
    damage_filler(&patch, 2, &revised[2])?;
    let err = patched.verify_silent(&dir).unwrap_err();
    assert!(format!("{err:#}").contains("replacement picture 2 at master picture 5"), "{err:#}");
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn silent_review_copies_reordered_pictures_and_rejects_audio() -> Result<()> {
    ff::init()?;
    let dir = std::env::temp_dir().join(format!("adam_picture_only_{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("source.mp4"), FIXTURE)?;
    let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut wav = hound::WavWriter::create(dir.join("mix.wav"), spec)?;
    for _ in 0..9610 * 2 {
        wav.write_sample(0i16)?;
    }
    wav.finalize()?;
    let run = |job: &Value, flags: &[&str], valid: bool| -> Result<Value> {
        fs::write(dir.join("job.json"), job.to_string())?;
        let result = Command::new(env!("CARGO_BIN_EXE_gear-comp-review")).current_dir(&dir).arg("--extract").args(flags).arg("job.json").output()?;
        assert_eq!(result.status.success(), valid, "{result:?}");
        let report: Value = serde_json::from_slice(&result.stdout)?;
        assert_eq!(report["ok"], valid);
        Ok(report)
    };
    let sound = json!({"source":"source.mp4","output":"mix.mp4","fps":[30000,1001],"windows":[[0,5]],"soundtrack":"mix.wav"});
    run(&sound, &[], true)?;
    fs::remove_file(dir.join("mix.wav"))?;
    let job = json!({"source":"mix.mp4","output":"only.mp4","fps":[30000,1001],"windows":[[0,5]],"silent":true});
    let path = dir.join("only.mp4");
    fs::write(&path, b"before")?;
    let mut missing = job.clone();
    missing.as_object_mut().unwrap().remove("silent");
    run(&missing, &[], false)?;
    for (field, value) in [
        ("soundtrack", json!(null)),
        ("soundtrack", json!("mix.wav")),
        ("silent", json!(false)),
        ("silent", json!(null)),
        ("output", json!("mix.mp4")),
        ("windows", json!([[1, 5]])),
    ] {
        let mut bad = job.clone();
        bad[field] = value;
        run(&bad, &[], false)?;
    }
    let check = run(&job, &["--check"], true)?;
    assert_eq!(check["silent"], true);
    assert_eq!(check["frames"], 6);
    assert!(check.get("audio_hz").is_none());
    assert_eq!(fs::read(&path)?, b"before");
    run(&job, &[], true)?;
    let result = run(&job, &["--verify"], true)?;
    assert_eq!(result["pictures_verified"], true);
    assert_eq!(result["silence_verified"], true);
    assert_eq!(ff::format::input(&path)?.nb_streams(), 1);
    let source = dir.join("mix.mp4");
    assert_eq!(packets(&path)?, packets(&source)?);
    let mut damaged = fs::read(&path)?;
    let pictures = packets(&path)?;
    let last = &pictures.last().unwrap().data;
    let pos = damaged.windows(last.len()).rposition(|w| w == last).unwrap();
    damaged[pos + last.len() - 1] ^= 1;
    fs::write(&path, &damaged)?;
    run(&job, &["--verify"], false)?;
    assert_eq!(fs::read(&path)?, damaged);
    // Even digital zero is an audio track. A picture-only handoff must reject it.
    fs::copy(source, &path)?;
    let error = run(&job, &["--verify-pictures"], false)?;
    assert!(error["error"].as_str().unwrap().contains("extra track"));
    fs::remove_dir_all(dir)?;
    Ok(())
}
