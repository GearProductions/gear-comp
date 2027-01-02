//! Assemble display-ready PNG plates and a mix without starting the compositor.
use adam_video::{preset, ReviewH264, VideoWriter, WriterSettings};
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::json;
use sha2::Digest;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    frames: Vec<PathBuf>,
    #[serde(default, deserialize_with = "read_frame_sha256")]
    frame_sha256: Option<Vec<Option<String>>>,
    #[serde(default)]
    decode_workers: usize,
    #[serde(default)]
    intra_frames: Vec<u32>,
    fps: [i32; 2],
    #[serde(default, deserialize_with = "read_soundtrack")]
    soundtrack: Option<PathBuf>,
    #[serde(default)]
    silent: bool,
    preset: String,
    output: PathBuf,
    h264_kbps: Option<u32>,
    h264_mf_quality: Option<u32>,
    #[serde(default)]
    extra_outputs: Vec<ExtraOutput>,
}

// Only absence can mean no soundtrack. A null or broken path must fail even on a silent job.
fn read_soundtrack<'de, D: serde::Deserializer<'de>>(value: D) -> Result<Option<PathBuf>, D::Error> {
    PathBuf::deserialize(value).map(Some)
}

// Omission leaves the edit unpinned, but an explicit null is an error.
fn read_frame_sha256<'de, D: serde::Deserializer<'de>>(value: D) -> Result<Option<Vec<Option<String>>>, D::Error> {
    Vec::deserialize(value).map(Some).map_err(|e| serde::de::Error::custom(format_args!("frame_sha256: {e}")))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExtraOutput {
    preset: String,
    output: PathBuf,
    h264_kbps: Option<u32>,
    h264_mf_quality: Option<u32>,
    #[serde(default)]
    half_size: bool,
    #[serde(default)]
    quarter_size: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Size {
    Full,
    Half,
    Quarter,
}

impl ExtraOutput {
    fn size(&self) -> Result<Size> {
        match (self.half_size, self.quarter_size) {
            (false, false) => Ok(Size::Full),
            (true, false) => Ok(Size::Half),
            (false, true) => Ok(Size::Quarter),
            (true, true) => bail!("choose either half_size or quarter_size"),
        }
    }
}

impl Size {
    fn divisor(self) -> u32 {
        match self {
            Self::Full => 1,
            Self::Half => 2,
            Self::Quarter => 4,
        }
    }
}

const REVIEW_PRESETS: [&str; 4] = ["mp4_h264", "mov_prores422hq", "mov_prores4444", "mov_prores4444xq"];

fn resolve_output(dir: &Path, name: &str, output: &Path) -> Result<(PathBuf, &'static adam_video::Preset)> {
    ensure!(REVIEW_PRESETS.contains(&name), "unsupported review preset");
    let preset = preset(name).context("unknown preset")?;
    let output = dir.join(output);
    ensure!(output.extension().and_then(|s| s.to_str()) == Some(preset.container.ext()), "expected .{} output", preset.container.ext());
    Ok((output, preset))
}

// Compare resolved paths without creating any of their directories during --check.
fn destination_key(path: &Path) -> Result<PathBuf> {
    let path = std::path::absolute(path)?;
    let mut existing = path.as_path();
    let mut tail = Vec::new();
    while !existing.try_exists()? {
        tail.push(existing.components().next_back().context("missing output directory")?.as_os_str());
        existing = existing.parent().context("missing parent")?;
    }
    let mut key = existing.canonicalize()?;
    for part in tail.into_iter().rev() {
        if part == ".." {
            key.pop();
        } else {
            key.push(part);
        }
    }
    #[cfg(windows)]
    key.as_mut_os_string().make_ascii_lowercase();
    Ok(key)
}

// The input is already display ready. Integrate exactly one 2x2 footprint,
// once per source frame, regardless of how many outputs need the proxy.
fn half_rgba(source: &[f32], width: usize, target: &mut Vec<f32>) {
    use rayon::prelude::*;
    let stride = width * 4;
    target.resize(source.len() / 4, 0.0);
    target.par_chunks_exact_mut(stride / 2).zip(source.par_chunks_exact(2 * stride)).for_each(|(out, rows)| {
        for (x, pixel) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            for (c, sample) in pixel.iter_mut().enumerate() {
                let i = x * 8 + c;
                *sample = (rows[i] + rows[i + 4] + rows[i + stride] + rows[i + stride + 4]) * 0.25;
            }
        }
    });
}

fn schema() -> serde_json::Value {
    let path = json!({"type":"string","minLength":1});
    let rate = json!({"type":["integer","null"],"minimum":1,"maximum":adam_video::MAX_H264_KBPS,
        "description":"H.264 video target in kbit/s for this MP4 only. Omit to calculate the target from picture size and frame rate."});
    let quality = json!({"type":["integer","null"],"minimum":1,"maximum":100,
        "description":"Windows Media Foundation archive quality. Higher preserves more detail. Requires h264_mf and excludes h264_kbps on this output."});
    let quality_rule = json!({
        "if":{"required":["h264_mf_quality"],"properties":{"h264_mf_quality":{"type":"integer"}}},
        "then":{"properties":{"h264_kbps":{"type":"null"},"preset":{"const":"mp4_h264"}}}
    });
    json!({
        "type":"object","additionalProperties":false,"allOf":[quality_rule],
        "required":["frames","fps","preset","output"],
        "oneOf":[
            {"required":["soundtrack"],"properties":{"silent":{"const":false}}},
            {"required":["silent"],"properties":{"silent":{"const":true}},"not":{"required":["soundtrack"]}}
        ],
        "properties":{
            "frames":{"type":"array","minItems":1,"items":path,"description":"Display-ready PNGs, in play order"},
            "frame_sha256":{"type":"array","minItems":1,"contains":{"type":"string"},
                "items":{"type":["string","null"],"pattern":"^[0-9A-Fa-f]{64}$","maxLength":64},
                "description":"One PNG file SHA-256 per frame in play order. Use null to skip a frame. Export and --verify --measure-pictures compare file bytes with the digests."},
            "decode_workers":{"type":"integer","minimum":0,"maximum":4,"default":0,
                "description":"PNG decoding threads. Zero decodes inline. Each worker can hold one extra RGBA float frame."},
            "intra_frames":{"type":"array","uniqueItems":true,"items":{"type":"integer","minimum":0},
                "description":"Ask for independent pictures at these zero-based edit indices, in strictly increasing order. Encoder support varies."},
            "fps":{"type":"array","items":{"type":"integer","minimum":1,"maximum":2147483647},"minItems":2,"maxItems":2,"description":"Numerator and denominator"},
            "silent":{"type":"boolean","default":false,"description":"Explicitly omit the audio track on every output. Excludes soundtrack."},
            "soundtrack":{"description":"48 kHz stereo 16-bit or 24-bit PCM WAV, exactly as long as the frames","type":"string","minLength":1},
            "preset":{"enum":REVIEW_PRESETS},
            "output":path,"h264_kbps":rate,"h264_mf_quality":quality,
            "extra_outputs":{"type":"array","maxItems":3,
                "description":"Write up to three companions from the same PNG decodes, edit and soundtrack.",
                "items":{"type":"object","additionalProperties":false,"required":["preset","output"],"allOf":[quality_rule],
                    "not":{"required":["half_size","quarter_size"],"properties":{"half_size":{"const":true},"quarter_size":{"const":true}}},
                    "properties":{"preset":{"enum":REVIEW_PRESETS},"output":path,"h264_kbps":rate,"h264_mf_quality":quality,
                        "half_size":{"type":"boolean","default":false,"description":"Average each display-ready 2x2 pixel group. Both original dimensions must divide by four."},
                        "quarter_size":{"type":"boolean","default":false,"description":"Average each display-ready 4x4 pixel group. Both original dimensions must divide by eight."}}}}
        }
    })
}

// One rendezvous per lane keeps at most one prepared frame per worker.
// The writer stays on its calling thread and consumes results in edit order.
fn process_frames<T: Send>(
    count: usize,
    workers: usize,
    decode: impl Fn(usize) -> Result<T> + Sync,
    mut push: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    if workers == 0 {
        for i in 0..count {
            push(i, decode(i)?)?;
        }
        return Ok(());
    }
    let lanes = count.min(workers);
    std::thread::scope(|scope| {
        let decode = &decode;
        let mut queues = Vec::with_capacity(lanes);
        for lane in 0..lanes {
            let (send, recv) = std::sync::mpsc::sync_channel(0);
            queues.push(recv);
            scope.spawn(move || {
                for i in (lane..count).step_by(lanes) {
                    if send.send(decode(i)).is_err() {
                        return;
                    }
                }
            });
        }
        // Dropping the receivers here also unblocks producers on any error.
        for i in 0..count {
            let frame = queues[i % lanes].recv().context("review worker stopped")??;
            push(i, frame)?;
        }
        Ok(())
    })
}

// On shared storage the wait is in opening the PNGs. More concurrent header
// reads need no extra decoded RGBA plates and leave the export budget alone.
fn header_workers(fallback: usize) -> Result<usize> {
    let Some(value) = std::env::var_os("GEAR_COMP_REVIEW_HEADER_WORKERS") else {
        return Ok(fallback);
    };
    value
        .to_str()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n <= 16)
        .context("GEAR_COMP_REVIEW_HEADER_WORKERS must be in 0..=16")
}

#[path = "adam-review/pictures.rs"]
mod pictures;

enum Delivery {
    Check,
    Export,
    Verify,
    Measure,
}

// Export and readback use the same pinned decodes, ordered edit and box filters.
struct Plate<'a> {
    full: &'a [f32],
    half: &'a [f32],
    quarter: &'a [f32],
}

impl Plate<'_> {
    fn samples(&self, size: Size) -> &[f32] {
        match size {
            Size::Full => self.full,
            Size::Half => self.half,
            Size::Quarter => self.quarter,
        }
    }
}

// The header pass has already checked the PNG extension. Read a full plate
// in larger blocks on shared storage without holding a second copy of the
// compressed file. Pinned plates still decode the exact bytes we hashed.
fn read_png(path: &Path) -> image::ImageResult<image::DynamicImage> {
    let source = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(path)?);
    image::ImageReader::with_format(source, image::ImageFormat::Png).decode()
}

fn for_each_plate(
    job: &Job,
    dir: &Path,
    dimensions: (u32, u32),
    needs_half: bool,
    needs_quarter: bool,
    mut take: impl FnMut(usize, Plate<'_>) -> Result<()>,
) -> Result<()> {
    let (width, height) = dimensions;
    let mut half = Vec::new();
    let mut quarter = Vec::new();
    process_frames(
        job.frames.len(),
        job.decode_workers,
        |i| {
            let path = dir.join(&job.frames[i]);
            let place = || format!("frame {}: {}", i + 1, path.display());
            let img = if let Some(expected) = job.frame_sha256.as_ref().and_then(|pins| pins[i].as_ref()) {
                // Read once. Even if the path is replaced, decode exactly the bytes we checked.
                let bytes = std::fs::read(&path).with_context(place)?;
                let actual = format!("{:x}", sha2::Sha256::digest(&bytes));
                ensure!(actual.eq_ignore_ascii_case(expected), "{}: SHA-256 mismatch, expected {expected}, actual {actual}", place());
                image::load_from_memory_with_format(&bytes, image::ImageFormat::Png).with_context(place)?
            } else {
                read_png(&path).with_context(place)?
            };
            ensure!((img.width(), img.height()) == (width, height), "frame {}: size changed while reading", i + 1);
            Ok(img.into_rgba32f())
        },
        |i, frame| {
            if needs_half {
                half_rgba(&frame, width as usize, &mut half);
            }
            if needs_quarter {
                // A second floating-point box average reuses the half-size picture.
                half_rgba(&half, width as usize / 2, &mut quarter);
            }
            take(i, Plate { full: &frame, half: &half, quarter: &quarter })
        },
    )
}

fn run(manifest: &Path, mode: Delivery) -> Result<()> {
    let dir = manifest.parent().unwrap_or(Path::new("."));
    let job: Job = serde_json::from_slice(&std::fs::read(manifest).with_context(|| manifest.display().to_string())?)?;
    let count = u32::try_from(job.frames.len())?;
    ensure!(job.decode_workers <= 4, "decode_workers must be in 0..=4");
    ensure!(count > 0, "empty edit");
    ensure!(job.intra_frames.iter().all(|&i| i < count), "intra_frames must be in 0..{count} (exclusive)");
    ensure!(job.intra_frames.windows(2).all(|p| p[0] < p[1]), "intra_frames must be strictly increasing");
    if let Some(pins) = &job.frame_sha256 {
        ensure!(pins.len() == job.frames.len(), "frame_sha256 must have one entry per frame: {} for {count} frames", pins.len());
        ensure!(pins.iter().any(Option::is_some), "frame_sha256 must pin at least one frame");
        for (i, pin) in pins.iter().enumerate() {
            ensure!(
                pin.as_ref().is_none_or(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())),
                "frame_sha256 at frame {} must be 64 hex characters or null",
                i + 1
            );
        }
    }
    let [num, den] = job.fps;
    ensure!(num > 0 && den > 0, "invalid fps");
    let (output, primary) = resolve_output(dir, &job.preset, &job.output)?;
    let h264 = ReviewH264 { kbps: job.h264_kbps, mf_quality: job.h264_mf_quality };
    primary.check_review_h264(h264)?;
    ensure!(job.extra_outputs.len() <= 3, "at most three extra outputs");
    let mut companions = Vec::new();
    if !job.extra_outputs.is_empty() {
        let mut paths = std::collections::HashSet::from([destination_key(&output)?]);
        for extra in &job.extra_outputs {
            let (path, preset) = resolve_output(dir, &extra.preset, &extra.output)?;
            ensure!(paths.insert(destination_key(&path)?), "duplicate output: {}", path.display());
            let options = ReviewH264 { kbps: extra.h264_kbps, mf_quality: extra.h264_mf_quality };
            preset.check_review_h264(options)?;
            companions.push((path, preset, extra.size()?, options));
        }
    }
    let wav = match (&job.soundtrack, job.silent) {
        (Some(path), false) => Some(dir.join(path)),
        (None, true) => None,
        (None, false) => bail!("missing soundtrack: supply a WAV or set silent to true"),
        (Some(_), true) => bail!("silent and soundtrack are mutually exclusive"),
    };
    let mut size = None;
    process_frames(
        job.frames.len(),
        header_workers(job.decode_workers)?,
        |i| {
            let path = dir.join(&job.frames[i]);
            ensure!(path.extension().is_some_and(|s| s.eq_ignore_ascii_case("png")), "expected PNG at frame {}: {}", i + 1, path.display());
            image::image_dimensions(&path).with_context(|| format!("frame {}: {}", i + 1, path.display()))
        },
        |i, dims| {
            ensure!(*size.get_or_insert(dims) == dims, "frame {}: size changed at {}", i + 1, dir.join(&job.frames[i]).display());
            Ok(())
        },
    )?;
    let (width, height) = size.context("no frames")?;
    ensure!(width % 2 == 0 && height % 2 == 0, "use even dimensions for review media");
    let settings = WriterSettings { width, height, fps: (num, den), encoder_tag: "Gear Comp".into(), ..Default::default() };
    if let Some(wav) = &wav {
        adam_video::check_soundtrack(wav, count, settings.fps)?;
    }
    let needs_half = companions.iter().any(|entry| entry.2 != Size::Full);
    let needs_quarter = companions.iter().any(|entry| entry.2 == Size::Quarter);
    ensure!(!needs_quarter || (width % 8 == 0 && height % 8 == 0), "quarter-size outputs require dimensions divisible by eight");
    ensure!(!needs_half || (width % 4 == 0 && height % 4 == 0), "half-size outputs require dimensions divisible by four");
    let mut report = json!({"ok":true,"output":output,"width":width,"height":height,"frames":count,"fps":job.fps});
    if job.silent {
        report["silent"] = json!(true);
    } else {
        report["audio_hz"] = json!(48000);
    }
    let describe = |item: &mut serde_json::Value, options: ReviewH264| {
        if let Some(k) = options.kbps {
            item["h264_kbps"] = json!(k);
        }
        if let Some(q) = options.mf_quality {
            item["h264_mf_quality"] = json!(q);
        }
    };
    describe(&mut report, h264);
    if !companions.is_empty() {
        report["extra_outputs"] = json!(companions.iter().map(|(path, _, size, options)| {
            let scale = size.divisor();
            let mut item = json!({"output":path,"width":width/scale,"height":height/scale});
            describe(&mut item, *options);
            item
        }).collect::<Vec<_>>());
    }
    if matches!(mode, Delivery::Verify | Delivery::Measure) {
        let verify = |path: &Path, preset: &adam_video::Preset, scale| {
            let size = (width / scale, height / scale);
            match &wav {
                Some(wav) => adam_video::verify_delivery(path, preset, size, count, job.fps, wav),
                None => adam_video::verify_silent_delivery(path, preset, size, count, job.fps),
            }
            .with_context(|| format!("checking {}", path.display()))
        };
        report["verification"] = json!(verify(&output, primary, 1)?);
        for (i, (path, preset, size, _)) in companions.iter().enumerate() {
            report["extra_outputs"][i]["verification"] = json!(verify(path, preset, size.divisor())?);
        }
        if matches!(mode, Delivery::Measure) {
            let mut main = pictures::Measurement::open(&output, (width, height), count, job.fps, primary.has_alpha())?;
            let mut others = Vec::new();
            for (path, preset, size, _) in &companions {
                let dimensions = (width / size.divisor(), height / size.divisor());
                others.push((pictures::Measurement::open(path, dimensions, count, job.fps, preset.has_alpha())?, *size));
            }
            for_each_plate(&job, dir, (width, height), needs_half, needs_quarter, |i, frame| {
                main.push(i, frame.full)?;
                for (other, size) in &mut others {
                    other.push(i, frame.samples(*size))?;
                }
                Ok(())
            })?;
            report["pictures"] = main.result()?;
            for (i, (other, _)) in others.into_iter().enumerate() {
                report["extra_outputs"][i]["pictures"] = other.result()?;
            }
            if let Some(pins) = &job.frame_sha256 {
                report["frames_sha256_verified"] = json!(pins.iter().flatten().count());
            }
        }
        println!("{report}");
        return Ok(());
    }
    if matches!(mode, Delivery::Check) {
        report["preview"] = json!(true);
        println!("{report}");
        return Ok(());
    }
    let mix = wav.as_deref().map(|path| (path, count));
    let mut writer = VideoWriter::open_review_job(&output, primary, &settings, mix, h264)?;
    report["encoder"] = json!(writer.encoder_name());
    let mut writers = Vec::new();
    for (i, (path, preset, size, options)) in companions.iter().enumerate() {
        let scale = size.divisor();
        let settings = WriterSettings { width: width / scale, height: height / scale, fps: (num, den), encoder_tag: "Gear Comp".into(), ..Default::default() };
        let extra = VideoWriter::open_review_job(path, preset, &settings, mix, *options)?;
        report["extra_outputs"][i]["encoder"] = json!(extra.encoder_name());
        writers.push((extra, *size));
    }
    for_each_plate(&job, dir, (width, height), needs_half, needs_quarter, |i, frame| {
        let intra = job.intra_frames.binary_search(&(i as u32)).is_ok();
        writer.push_frame_with_intra_request(frame.full, intra)?;
        for (extra, size) in &mut writers {
            extra.push_frame_with_intra_request(frame.samples(*size), intra)?;
        }
        if (i + 1) % 24 == 0 {
            println!("{}", json!({"kind":"progress","written":i+1,"total":count}));
        }
        Ok(())
    })?;
    for (extra, _) in writers {
        extra.finish()?;
    }
    writer.finish()?;
    if let Some(pins) = &job.frame_sha256 {
        report["frames_sha256_verified"] = json!(pins.iter().flatten().count());
    }
    report["kind"] = json!("summary");
    println!("{report}");
    Ok(())
}
#[path = "adam-review/reuse.rs"]
mod reuse;

enum ExtractMode {
    Check,
    Export,
    Verify,
    VerifyPictures,
    VerifyReuse,
}

// Keep the command's input strict. A missing mix never opts into silence,
// and an explicit null cannot turn a failed soundtrack selection into a copy.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExtractFile {
    source: PathBuf,
    windows: Vec<[u32; 2]>,
    fps: [i32; 2],
    #[serde(default, deserialize_with = "read_soundtrack")]
    soundtrack: Option<PathBuf>,
    #[serde(default)]
    silent: bool,
    output: PathBuf,
    replacement: Option<adam_video::ReviewReplacement>,
}

impl ExtractFile {
    fn job<T>(self, soundtrack: T) -> adam_video::ReviewExtract<T> {
        adam_video::ReviewExtract {
            source: self.source,
            windows: self.windows,
            fps: self.fps,
            soundtrack,
            output: self.output,
            replacement: self.replacement,
        }
    }
}

fn extract(manifest: &Path, mode: ExtractMode) -> Result<()> {
    let mut input: ExtractFile = serde_json::from_slice(&std::fs::read(manifest).with_context(|| manifest.display().to_string())?)?;
    let dir = manifest.parent().unwrap_or(Path::new("."));
    let preview = matches!(mode, ExtractMode::Check);
    if input.silent {
        ensure!(input.soundtrack.is_none(), "silent and soundtrack are mutually exclusive");
        let job = input.job(());
        let count = match mode {
            ExtractMode::VerifyReuse => bail!("--verify-reuse requires a MOV and its PCM mix"),
            ExtractMode::VerifyPictures | ExtractMode::Verify => job.verify_silent(dir)?,
            ExtractMode::Check | ExtractMode::Export => job.run_silent(dir, preview)?,
        };
        let mut report = json!({
            "ok":true, "preview":preview, "output":dir.join(&job.output), "frames":count, "replaced":job.replaced(),
            "fps":job.fps, "video":"packet_copy", "silent":true
        });
        if matches!(mode, ExtractMode::VerifyPictures | ExtractMode::Verify) {
            report["verified"] = json!(true);
            report["pictures_verified"] = json!(true);
            report["silence_verified"] = json!(true);
        }
        println!("{report}");
        return Ok(());
    }
    let track = input.soundtrack.take().context("missing soundtrack: supply a WAV or set silent to true")?;
    let job = input.job(track);
    let source = dir.join(&job.source);
    let output = dir.join(&job.output);
    let before = if matches!(mode, ExtractMode::VerifyReuse) { Some([reuse::stamp(&source)?, reuse::stamp(&output)?]) } else { None };
    let count = match mode {
        ExtractMode::Verify | ExtractMode::VerifyReuse => job.verify(dir)?,
        ExtractMode::VerifyPictures => job.verify_mp4_pictures(dir)?,
        ExtractMode::Check | ExtractMode::Export => job.run(dir, preview)?,
    };
    let mut report = json!({
        "ok":true, "preview":preview, "output":dir.join(&job.output), "frames":count, "replaced":job.replaced(),
        "fps":job.fps, "audio_hz":48000, "video":"packet_copy"
    });
    if matches!(mode, ExtractMode::Verify | ExtractMode::VerifyReuse) {
        report["verified"] = json!(true);
    }
    if let Some(stamps) = before {
        report["reuse"] = serde_json::to_value(reuse::plan(&source, &output, stamps)?)?;
    }
    if matches!(mode, ExtractMode::VerifyPictures) {
        report.as_object_mut().unwrap().remove("audio_hz");
        report["pictures_verified"] = json!(true);
        report["audio_verified"] = json!(false);
    }
    println!("{report}");
    Ok(())
}

fn extract_schema() -> serde_json::Value {
    let range = json!({"type":"array","minItems":2,"maxItems":2,"items":{"type":"integer","minimum":0,"maximum":4294967295u64}});
    let replacement = json!({
        "type":"object","additionalProperties":false,"required":["source","windows"],
        "description":"Optional revised pictures that take the place of some of the source's. Every other picture is copied from the source as it is",
        "properties":{
            "source":{"type":"string","description":"Local file in the source's container (MOV, MXF or MP4) made like the source (codec and profile, size, pixel format, colour, rate), holding exactly the pictures of its windows, end to end"},
            "windows":{"type":"array","minItems":1,"items":range,
                "description":"Ascending disjoint inclusive zero-based frame ranges of the whole source that the replacement holds, selected for review or not"}
        }
    });
    json!({
        "type":"object","additionalProperties":false,
        "description":"--verify-reuse verifies a MOV extract including PCM and reports byte ranges reusable from source plus the output SHA-256",
        "required":["source","windows","fps","output"],
        "oneOf":[
            {"required":["soundtrack"],"properties":{"silent":{"const":false}}},
            {"required":["silent"],"properties":{"silent":{"const":true}},"not":{"required":["soundtrack"]}}
        ],
        "properties":{
            "source":{"type":"string","description":"One constant-rate video stream starting at zero. MOV or MXF with independent pictures, or an H.264 MP4 review"},
            "windows":{"type":"array","minItems":1,"description":"Ascending disjoint inclusive zero-based frame ranges from Gear Cut plan.windows. MP4 excerpts and replacements need matching avc1 without reordering and sync IDR pictures at every window start and join. A single whole-track sound revision may retain reordered pictures",
                "items":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"integer","minimum":0,"maximum":4294967295u64}}},
            "fps":{"type":"array","items":{"type":"integer","minimum":1,"maximum":2147483647},"minItems":2,"maxItems":2},
            "soundtrack":{"type":"string","minLength":1,"description":"48 kHz stereo PCM16 or PCM24 WAV conformed to the selected pictures"},
            "silent":{"type":"boolean","default":false,"description":"Copy only video. Excludes soundtrack. --verify checks all pictures and rejects extra streams."},
            "output":{"type":"string","minLength":1,"description":"MP4 for MP4 input, otherwise MOV. With a soundtrack these contain AAC or PCM respectively."},
            "replacement":replacement
        }
    })
}

fn score_schema() -> serde_json::Value {
    let gain = json!({"type":"number","minimum":-180,"maximum":24,"description":"Amplitude gain in dB"});
    let hz = json!({"type":"number","exclusiveMinimum":0,"exclusiveMaximum":24000});
    let envelope = json!({"type":"number","minimum":0,"default":0,"description":"Milliseconds, at most duration_ms"});
    let recording = json!({
        "type":"object","additionalProperties":false,
        "required":["frame","file","duration_ms"],
        "properties":{
            "frame":{"type":"integer","minimum":0,"maximum":u32::MAX,"description":"Zero-based picture before length"},
            "offset":{"type":"integer","minimum":0,"maximum":u32::MAX,"default":0,"description":"48 kHz samples after the start of this picture, within it"},
            "file":{"type":"string","minLength":1,"description":"Mono or stereo WAV relative to this job, in PCM16, PCM24 or 32-bit float, at 8 to 384 kHz. Never the output"},
            "source_in":{"type":"integer","minimum":0,"maximum":u32::MAX,"default":0,"description":"First sample of the file to play, zero-based at the file's own rate"},
            "duration_ms":{"type":"number","minimum":0.5/48.0,"description":"Time in the mix. Must round to at least one 48 kHz sample, fit in the cut and not run past the end of the file"},
            "speed":{"type":"number","minimum":0.25,"maximum":4,"default":1,"description":"Changes pitch and pace together. 2 plays an octave up and uses twice duration_ms of the file"},
            "gain_db":{"type":"number","minimum":-180,"maximum":24,"default":0,"description":"Amplitude gain in dB. Zero keeps the recorded level"},
            "muted":{"type":"boolean","default":false,"description":"Silence this recording and its room send without changing its gain"},
            "pan":{"type":"number","minimum":-1,"maximum":1,"default":0,"description":"Equal-power pan for mono. Balance for stereo, which keeps both channels as recorded at zero"},
            "attack_ms":envelope,
            "release_ms":envelope,
            "send":{"type":"number","minimum":0,"maximum":1,"default":0,"description":"Linear room send before pan, from the mean of the channels. A positive send needs positive room_seconds"}
        }
    });
    let fundamental = json!({"type":"number","minimum":60,"maximum":1600});
    let speed = json!({"type":"number","minimum":-1,"maximum":1,"description":"Signed bow velocity. Reverse sign to change direction"});
    let pressure = json!({"type":"number","minimum":0,"maximum":1,"description":"Bow pressure. Zero lifts the bow"});
    let position = json!({"type":["number","null"],"minimum":0.05,"maximum":0.4,"description":"Fraction of string length from bridge, default 0.13. An omitted key position uses the initial position"});
    let bow = json!({
        "type":["object","null"],"additionalProperties":false,
        "description":"One continuous bowed string, starting at cue hz. Interpolate between keys, then hold the last state",
        "required":["speed","pressure"],
        "properties":{
            "speed":speed, "pressure":pressure, "position":position,
            "grain":{"type":["number","null"],"minimum":0,"maximum":1,"default":0.35,"description":"Amount of irregularity in the friction"},
            "body_scale":{"type":["number","null"],"minimum":0.5,"maximum":2,"default":1,"description":"Scale of the body resonance frequencies"},
            "seed":{"type":"integer","minimum":0,"maximum":u32::MAX,"default":0,"description":"Seed of the bow grain"},
            "keys":{"type":"array","maxItems":65536,"items":{
                "type":"object","additionalProperties":false,"required":["at_ms","hz","speed","pressure"],
                "properties":{
                    "at_ms":{"type":"number","minimum":0.5/48.0,"description":"From cue onset. Rounded sample numbers must increase, up to cue length"},
                    "hz":fundamental, "speed":speed, "pressure":pressure, "position":position
                }
            }}
        }
    });
    let pluck = json!({
        "type":["object","null"],"additionalProperties":false,
        "description":"Release a stretched string from rest at the cue onset. Positions and width are fractions of string length",
        "required":["position"],
        "properties":{
            "position":{"type":"number","minimum":0.02,"maximum":0.98,"description":"Centre of the pull, measured from the bridge"},
            "width":{"type":["number","null"],"minimum":0,"exclusiveMaximum":1,"default":0,"description":"Full contact width. Both edges must be strictly inside the string"},
            "pickup":{"type":["number","null"],"minimum":0.02,"maximum":0.98,"default":0.21,"description":"Where to listen, measured from the bridge"},
            "stiffness":{"type":["number","null"],"minimum":0,"maximum":0.01,"default":0.0001,"description":"Inharmonicity coefficient. Zero gives harmonic partials"},
            "ring_seconds":{"type":["number","null"],"minimum":0.01,"maximum":30,"default":3,"description":"Seconds for the fundamental to fall by 60 dB"},
            "damping":{"type":["number","null"],"minimum":0,"maximum":1,"default":0.018,"description":"Additional loss at higher partials"}
        }
    });
    let cue = json!({
        "type":"object","additionalProperties":false,
        "required":["frame","hz","duration_ms","gain_db"],
        "if":{"required":["bandwidth_hz"],"properties":{"bandwidth_hz":{"exclusiveMinimum":0}}},
        "then":{"properties":{"phase":{"const":0}}},
        "else":{"properties":{"seed":{"const":0}}},
        "allOf":[{
            "if":{"required":["bow"],"properties":{"bow":{"type":"object"}}},
            "then":{"properties":{"hz":fundamental,"end_hz":{"type":"null"},"phase":{"const":0},"bandwidth_hz":{"const":0}}}
        },{
            "if":{"required":["pluck"],"properties":{"pluck":{"type":"object"}}},
            "then":{"properties":{"hz":{"type":"number","minimum":20,"maximum":6000},"end_hz":{"type":"null"},"phase":{"const":0},"bandwidth_hz":{"const":0},"bow":{"type":"null"}}}
        }],
        "properties":{
            "frame":{"type":"integer","minimum":0,"maximum":u32::MAX,"description":"Zero-based picture before length"},
            "offset":{"type":"integer","minimum":0,"maximum":u32::MAX,"default":0,"description":"Samples after the start of this picture, within it"},
            "hz":hz,
            "bow":bow,
            "pluck":pluck,
            "end_hz":{"type":["number","null"],"exclusiveMinimum":0,"exclusiveMaximum":24000,"description":"Omitted or null keeps hz constant"},
            "duration_ms":{"type":"number","minimum":0.5/48.0,"description":"Must round to at least one 48 kHz sample and fit in the cut from frame and offset"},
            "gain_db":gain,
            "muted":{"type":"boolean","default":false,"description":"Silence this cue and its room send without changing its gain"},
            "pan":{"type":"number","minimum":-1,"maximum":1,"default":0,"description":"Equal-power pan from left to right"},
            "attack_ms":envelope,
            "decay_ms":{"type":"number","minimum":0,"default":0,"description":"Exponential time constant after attack. Zero holds"},
            "release_ms":envelope,
            "phase":{"type":"number","minimum":0,"maximum":1,"default":0,"description":"Initial sine phase in cycles. Nonzero only on tones"},
            "bandwidth_hz":{"type":"number","minimum":0,"maximum":24000,"default":0,"description":"Positive for resonant noise, zero for sine, bow or pluck"},
            "seed":{"type":"integer","minimum":0,"maximum":u32::MAX,"default":0,"description":"Nonzero only on noise with positive bandwidth_hz"},
            "send":{"type":"number","minimum":0,"maximum":1,"default":0,"description":"Linear room send before pan. A positive send needs positive room_seconds"}
        }
    });
    json!({
        "type":"object","additionalProperties":false,
        "required":["length","fps","output"],
        "anyOf":[
            {"required":["cues"],"properties":{"cues":{"minItems":1}}},
            {"required":["recordings"],"properties":{"recordings":{"minItems":1}}}
        ],
        "if":{"properties":{"room_seconds":{"const":0}}},
        "then":{"properties":{
            "cues":{"items":{"properties":{"send":{"const":0}}}},
            "recordings":{"items":{"properties":{"send":{"const":0}}}}
        }},
        "properties":{
            "length":{"type":"integer","minimum":1,"maximum":u32::MAX,"description":"Total number of pictures"},
            "fps":{"type":"array","items":{"type":"integer","minimum":1,"maximum":i32::MAX},"minItems":2,"maxItems":2},
            "output":{"type":"string","pattern":"\\.[wW][aA][vV]$","description":"48 kHz stereo PCM24 WAV relative to this job"},
            "math":{"enum":["native","portable"],"default":"native","description":"Original platform math or fixed Rust math for portable PCM24 verification"},
            "gain_db":gain,
            "room_seconds":{"type":"number","minimum":0,"maximum":20,"default":0,"description":"Low-frequency decay to -60 dB. Zero disables the room"},
            "fade_out_ms":{"type":"number","minimum":0,"default":0,"description":"Rounded fade length cannot exceed the cut"},
            "cues":{"type":"array","items":cue,"description":"At most 17179869184 samples summed over cue and recording durations, counting overlaps. At most 1024 bowed cues (16 times their duration) and 4096 plucked cues (32 times their duration)"},
            "recordings":{"type":"array","items":recording,"description":"Parts of WAV files mixed with the cues. A resampled one counts at least 34 times in the sum of durations. All together hold at most 268435456 source samples in memory, counting channels"}
        }
    })
}

fn take(args: &[String]) -> Result<()> {
    use adam_video::ScoreMode;
    let (manifest, mode) = match args {
        [flag] if flag == "--schema" => {
            println!("{}", serde_json::to_string_pretty(&json!({
                "type":"object","additionalProperties":false,"required":["source","output"],
                "properties":{
                    "source":{"type":"string","description":"Local mono or stereo MP3 or PCM WAV, native rate, relative to the job"},
                    "output":{"type":"string","description":"New 32-bit float WAV usable directly in score recordings"},
                    "window_ms":{"type":["integer","null"],"minimum":5,"maximum":60000,"description":"Return [first sample, full, low, high] RMS windows, up to 1000000"},
                    "measure_mix":{"type":"boolean","default":false,"description":"48 kHz only. Return take.mix with gated integrated LUFS, estimated 4x peak, stereo correlation and mono RMS"}
                }
            }))?);
            return Ok(());
        }
        [flag, path] if flag == "--check" => (Path::new(path), ScoreMode::Check),
        [flag, path] if flag == "--verify" => (Path::new(path), ScoreMode::Verify),
        [path] if !path.starts_with("--") => (Path::new(path), ScoreMode::Export),
        _ => bail!("usage: gear-comp-review --take --schema | --take [--check | --verify] job.json"),
    };
    let job: adam_video::ReviewTake = serde_json::from_slice(&std::fs::read(manifest).with_context(|| manifest.display().to_string())?)?;
    let dir = manifest.parent().unwrap_or(Path::new("."));
    let summary = job.run(dir, mode)?;
    println!("{}", json!({
        "ok":true, "preview":mode==ScoreMode::Check, "verified":mode==ScoreMode::Verify,
        "output":dir.join(job.output), "take":summary
    }));
    Ok(())
}

fn score(args: &[String]) -> Result<()> {
    use adam_video::ScoreMode;
    let (manifest, mode) = match args {
        [flag] if flag == "--schema" => {
            println!("{}", serde_json::to_string_pretty(&score_schema())?);
            return Ok(());
        }
        [flag, path] if flag == "--check" => (Path::new(path), ScoreMode::Check),
        [flag, path] if flag == "--verify" => (Path::new(path), ScoreMode::Verify),
        [path] if !path.starts_with("--") => (Path::new(path), ScoreMode::Export),
        _ => bail!("usage: gear-comp-review --score --schema | --score [--check | --verify] job.json"),
    };
    let job: adam_video::ReviewScore = serde_json::from_slice(&std::fs::read(manifest).with_context(|| manifest.display().to_string())?)?;
    let dir = manifest.parent().unwrap_or(Path::new("."));
    let summary = job.run(dir, mode)?;
    println!(
        "{}",
        json!({
            "ok":true, "preview":mode==ScoreMode::Check, "verified":mode==ScoreMode::Verify,
            "output":dir.join(job.output), "length":job.length, "fps":job.fps,
            "cues":summary.cues, "recordings":summary.recordings, "audio_hz":48000, "bits":24, "samples":summary.samples,
            "peak":summary.peak, "peak_sample":summary.peak_sample, "rms":summary.rms
        })
    );
    Ok(())
}

// gear-comp-review --clicks 76,91,119 --fps 25 --length 200 --output clicks.wav [--rate N] [--bits 16|24] [--level dBFS] [--force]
fn clicks(args: &[String]) -> Result<()> {
    let (mut fps, mut length, mut output, mut rate, mut bits, mut level, mut force) = (None, None, None, 48000u32, 24u16, -6.0f64, false);
    let list = args.first().context("--clicks needs a frame list")?;
    let mut rest = args[1..].iter();
    while let Some(flag) = rest.next() {
        if flag == "--force" {
            force = true;
            continue;
        }
        let value = rest.next().with_context(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--fps" => fps = Some(adam_video::parse_fps(value)?),
            "--length" => length = Some(value.parse::<u32>().with_context(|| format!("invalid --length \"{value}\""))?),
            "--output" => output = Some(PathBuf::from(value)),
            "--rate" => rate = value.parse().with_context(|| format!("invalid --rate \"{value}\""))?,
            "--bits" => bits = value.parse().with_context(|| format!("invalid --bits \"{value}\""))?,
            "--level" => level = value.parse().with_context(|| format!("invalid --level \"{value}\""))?,
            _ => bail!("unknown option {flag}"),
        }
    }
    let fps = fps.context("--clicks needs --fps")?;
    let output = output.context("--clicks needs --output")?;
    let length = length.context("--clicks needs --length")?;
    let frames = adam_video::parse_frame_list(list, length)?;
    let track = adam_video::ClickTrack { frames: &frames, fps, length, rate, bits, level_db: level };
    let summary = adam_video::write_click_track(&output, &track, force)?;
    println!("{}", json!({
        "ok":true, "output":output, "frames":frames, "onsets":summary.onsets, "length":track.length,
        "fps":[fps.0, fps.1], "audio_hz":rate, "bits":bits, "level_db":level, "samples":summary.samples, "duration":summary.duration
    }));
    Ok(())
}

fn conform_wav(args: &[String]) -> Result<()> {
    let (plan, mix, output, fps) = match args {
        [plan, mix, output] => (plan, mix, output, None),
        [plan, mix, output, flag, rate] if flag == "--fps" => (plan, mix, output, Some(adam_video::parse_fps(rate)?)),
        _ => bail!("usage: gear-comp-review --conform-wav plan.json mix.wav output.wav [--fps 30000/1001]"),
    };
    let info = adam_video::conform_soundtrack(Path::new(plan), Path::new(mix), Path::new(output), fps)?;
    println!("{}", json!({
        "ok":true, "output":output, "frames":info.frames, "fps":info.fps, "audio_hz":48000, "bits":info.bits, "samples":info.samples
    }));
    Ok(())
}

fn verify_audio(args: &[String]) -> Result<()> {
    const USAGE: &str = "usage: gear-comp-review --verify-audio review.mov|review.mp4 mix.wav [--exact-aac] [--measure-mix]";
    let [movie, wav, flags @ ..] = args else { bail!("{USAGE}") };
    let (mut exact, mut measure) = (false, false);
    for flag in flags {
        match flag.as_str() {
            "--exact-aac" if !exact => exact = true,
            "--measure-mix" if !measure => measure = true,
            _ => bail!("{USAGE}"),
        }
    }
    let movie = Path::new(movie);
    let wav = Path::new(wav);
    let reply = if measure {
        let (report, mix) = adam_video::verify_soundtrack_mix(movie, wav, exact)?;
        json!({"ok":true, "audio_verified":true, "audio":report, "mix":mix})
    } else {
        let report = adam_video::verify_soundtrack(movie, wav, exact)?;
        json!({"ok":true, "audio_verified":true, "audio":report})
    };
    println!("{reply}");
    Ok(())
}

fn entry() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode, rest @ ..] if mode=="--verify-audio"=>verify_audio(rest)?,
        [mode, rest @ ..] if mode=="--conform-wav"=>conform_wav(rest)?,
        [mode, rest @ ..] if mode=="--clicks"=>clicks(rest)?,
        [mode, rest @ ..] if mode=="--take"=>take(rest)?,
        [mode, rest @ ..] if mode=="--score"=>score(rest)?,
        [mode,flag] if mode=="--extract" && flag=="--schema"=>println!("{}",serde_json::to_string_pretty(&extract_schema())?),
        [mode,flag,path] if mode=="--extract" && flag=="--check"=>extract(Path::new(path),ExtractMode::Check)?,
        [mode,flag,path] if mode=="--extract" && flag=="--verify"=>extract(Path::new(path),ExtractMode::Verify)?,
        [mode,flag,path] if mode=="--extract" && flag=="--verify-reuse"=>extract(Path::new(path),ExtractMode::VerifyReuse)?,
        [mode,flag,path] if mode=="--extract" && flag=="--verify-pictures"=>extract(Path::new(path),ExtractMode::VerifyPictures)?,
        [mode,path] if mode=="--extract"=>extract(Path::new(path),ExtractMode::Export)?,
        [flag] if flag=="--schema"=>println!("{}",serde_json::to_string_pretty(&schema())?),
        [flag] if flag=="--help"=>println!("gear-comp-review [--extract | --score | --take] --schema | --take [--check | --verify] job.json | [--extract] [--check | --verify] job.json | --verify --measure-pictures job.json | --score [--check | --verify] job.json | --extract (--verify | --verify-reuse | --verify-pictures) job.json | --verify-audio movie mix.wav [--exact-aac] [--measure-mix] | --conform-wav plan.json mix.wav output.wav [--fps N/D] | --clicks 76,91,119 --fps 25 --length 200 --output clicks.wav [--rate 48000] [--bits 16|24] [--level -6] [--force]\nPaths are relative to the job. PNG and extract jobs require a soundtrack or explicit silent=true for picture-only output. For silent extracts --verify checks the picture packets and absence of other tracks. --take imports an MP3 or WAV at native rate with optional meters. --score makes a stereo WAV from timed cues and recordings. --score --check measures the mix without writing. --score --verify compares the WAV with every rendered sample. --verify-audio compares the delivered sound with its WAV. --check reads headers and checks all MP4 splice packets. --extract --verify checks MOV pictures and PCM. --extract --verify-pictures checks H.264 against source and any replacement. MP4 excerpts and picture changes need matching avc1 without reordering and sync IDR pictures at window starts and joins. Export replaces the destination only on success."),
        [flag,path] if flag=="--check"=>run(Path::new(path),Delivery::Check)?,
        [flag,path] if flag=="--verify"=>run(Path::new(path),Delivery::Verify)?,
        [flag,measure,path] if flag=="--verify" && measure=="--measure-pictures"=>run(Path::new(path),Delivery::Measure)?,
        [flag,path,measure] if flag=="--verify" && measure=="--measure-pictures"=>run(Path::new(path),Delivery::Measure)?,
        [path]=>run(Path::new(path),Delivery::Export)?,
        _=>bail!("usage: gear-comp-review [--extract | --score | --take] --schema | --take [--check | --verify] job.json | [--extract] [--check | --verify] job.json | --verify --measure-pictures job.json | --score [--check | --verify] job.json | --extract (--verify | --verify-reuse | --verify-pictures) job.json | --verify-audio movie mix.wav [--exact-aac] [--measure-mix] | --conform-wav plan.json mix.wav output.wav [--fps N/D] | --clicks frames --fps rate --length n --output file.wav"),
    }
    Ok(())
}
fn main() {
    if let Err(e) = entry() {
        println!("{}", json!({"ok":false,"error":format!("{e:#}")}));
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpinned_plate_keeps_sixteen_bit_alpha_and_rejects_truncation() -> Result<()> {
        let path = std::env::temp_dir().join(format!("adam_review_plate_{}.PNG", std::process::id()));
        let mut f = std::fs::File::create_new(&path)?;
        let mut seed = 7u32;
        let src = image::ImageBuffer::from_fn(512, 384, |_, _| {
            image::Rgba(std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as u16
            }))
        });
        src.write_to(&mut f, image::ImageFormat::Png)?;
        assert!(f.metadata()?.len() > 1 << 20);
        assert!(read_png(&path)?.as_rgba16() == Some(&src));
        f.set_len(1 << 20)?;
        assert!(read_png(&path).is_err());
        drop(f);
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn half_size_keeps_channels_and_rows_separate() {
        let source: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let mut out = Vec::new();
        half_rgba(&source, 4, &mut out);
        assert_eq!(out, [10.,11.,12.,13.,18.,19.,20.,21.,42.,43.,44.,45.,50.,51.,52.,53.]);
        half_rgba(&[0.0; 64], 4, &mut out);
        assert_eq!(out, [0.0; 16]);
    }

    #[test]
    fn successive_halves_average_each_four_by_four_footprint() {
        let source: Vec<f32> = (0..256).map(|i| i as f32).collect();
        let mut half = Vec::new();
        let mut quarter = Vec::new();
        half_rgba(&source, 8, &mut half);
        half_rgba(&half, 4, &mut quarter);
        assert_eq!(quarter, [54.,55.,56.,57.,70.,71.,72.,73.,182.,183.,184.,185.,198.,199.,200.,201.]);
    }

    #[test]
    fn inline_and_threaded_decodes_deliver_the_same_edit() -> Result<()> {
        for workers in 0..=4 {
            for count in [1, 2, 7, 24] {
                let mut order = Vec::new();
                process_frames(count, workers, |i| Ok(i * 7), |i, frame| {
                    order.push((i, frame));
                    Ok(())
                })?;
                assert_eq!(order, (0..count).map(|i| (i, i * 7)).collect::<Vec<_>>());
            }
        }
        Ok(())
    }

    #[test]
    fn early_failures_release_waiting_workers() {
        for workers in [0, 1, 4] {
            let mut last = None;
            let err = process_frames(100, workers, |i| {
                ensure!(i != 3 && i != 4, "decode {i}");
                Ok(i)
            }, |i, _| {
                last = Some(i);
                Ok(())
            }).unwrap_err();
            assert_eq!(last, Some(2));
            assert_eq!(err.to_string(), "decode 3");
            let err = process_frames(100, workers, Ok, |i, _| {
                ensure!(i < 2, "encode {i}");
                Ok(())
            }).unwrap_err();
            assert_eq!(err.to_string(), "encode 2");
        }
    }
}
