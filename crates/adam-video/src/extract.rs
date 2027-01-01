//! Copy approved pictures with a newly conformed mix or as a silent review. Any codec whose every
//! picture stands alone (FFmpeg's intra-only codecs: ProRes, DNxHD/DNxHR, Motion JPEG, JPEG 2000,
//! PNG, uncompressed...) is copied as it is, from a MOV or an MXF master. H.264 MP4 edits
//! require matching AVC streams without reordering and a fresh IDR at each splice or window
//! start. A whole-track mix-only revision can retain reordered pictures.
mod avc;
mod verify;
mod delivery;
pub use delivery::{verify_delivery, verify_silent_delivery, AacComparison, DeliveryCheck};

use crate::{check_soundtrack, init, soundtrack::Soundtrack, temp_video_path, Container};
use anyhow::{bail, ensure, Context, Result};
use ffmpeg_next as ff;
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// Inclusive zero-based source windows in ascending order, e.g. Gear Cut plan.windows.
/// All paths are relative to the directory passed to run.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewExtract<Track = PathBuf> {
    pub source: PathBuf,
    pub windows: Vec<[u32; 2]>,
    pub fps: [i32; 2],
    /// A conformed WAV path for normal extracts, or () for pictures alone.
    pub soundtrack: Track,
    pub output: PathBuf,
    #[serde(default)]
    pub replacement: Option<ReviewReplacement>,
}

/// Pictures that replace some of the master's. `windows` are inclusive zero-based ranges of the
/// whole master, ascending and disjoint, whatever the review selects; `source` is a file in the
/// master's container (MOV, MXF or MP4) made like the master (codec, profile, size, pixel format, colour and rate) that holds
/// exactly the pictures of those ranges, end to end.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewReplacement {
    pub source: PathBuf,
    pub windows: Vec<[u32; 2]>,
}

/// Does every picture of this codec stand alone (FFmpeg's intra-only property)?
fn intra_only(id: ff::codec::Id) -> bool {
    // SAFETY: avcodec_descriptor_get returns a pointer into FFmpeg's static table, or null
    let d = unsafe { ff::ffi::avcodec_descriptor_get(id.into()) };
    !d.is_null() && unsafe { (*d).props } & ff::ffi::AV_CODEC_PROP_INTRA_ONLY != 0
}

pub(crate) fn step(tb: ff::Rational, fps: [i32; 2]) -> Result<i64> {
    let n = i64::from(tb.1) * i64::from(fps[1]);
    let d = i64::from(tb.0) * i64::from(fps[0]);
    ensure!(n > 0 && d > 0 && n % d == 0, "frame duration must be a whole number of stream ticks");
    Ok(n / d)
}

/// How many pictures ascending disjoint inclusive windows select in a file of `length`.
pub(crate) fn total(windows: &[[u32; 2]], length: u32) -> Result<u32> {
    let mut next = 0;
    let mut count = 0;
    for &[a, b] in windows {
        ensure!(a >= next && a <= b && b < length, "invalid window {a}-{b} for {length} pictures, expected ascending disjoint ranges");
        count += b - a + 1;
        next = b + 1;
    }
    Ok(count)
}

/// Where a master picture sits in a replacement file, which holds its windows end to end.
fn replaced(windows: &[[u32; 2]], frame: u32) -> Option<u32> {
    let mut before = 0;
    for &[a, b] in windows {
        if frame < a {
            break;
        }
        if frame <= b {
            return Some(before + frame - a);
        }
        before += b - a + 1;
    }
    None
}

/// What a stream declares about its pictures, by name, and its extradata.
fn layout(params: &ff::codec::Parameters) -> ([(&'static str, i64); 16], &[u8]) {
    // SAFETY: the parameters live as long as the borrow, and extradata holds extradata_size bytes
    let c = unsafe { &*params.as_ptr() };
    let extradata: &[u8] = match usize::try_from(c.extradata_size) {
        Ok(size) if !c.extradata.is_null() => unsafe { std::slice::from_raw_parts(c.extradata, size) },
        _ => &[],
    };
    let declared = [
        ("codec", c.codec_id as i64),
        ("codec tag", c.codec_tag.into()),
        ("profile", c.profile.into()),
        ("width", c.width.into()),
        ("height", c.height.into()),
        ("pixel format", c.format.into()),
        ("bits per coded sample", c.bits_per_coded_sample.into()),
        ("bits per raw sample", c.bits_per_raw_sample.into()),
        ("pixel aspect numerator", c.sample_aspect_ratio.num.into()),
        ("pixel aspect denominator", c.sample_aspect_ratio.den.into()),
        ("field order", c.field_order as i64),
        ("colour range", c.color_range as i64),
        ("colour primaries", c.color_primaries as i64),
        ("colour transfer", c.color_trc as i64),
        ("colour matrix", c.color_space as i64),
        ("chroma location", c.chroma_location as i64),
    ];
    (declared, extradata)
}

/// What a picture says of itself in its own header, for the codecs whose pictures carry one
/// that a stream header can leave out. ProRes: size, chroma and scan layout, primaries,
/// transfer, matrix and alpha depth. DNxHD/DNxHR: size, bit depth and compression id (the
/// profile). None for other codecs, and for a picture too short to hold its header.
fn picture_header(codec: ff::codec::Id, packet: &ff::Packet) -> Option<Vec<u8>> {
    let data = packet.data()?;
    match codec {
        ff::codec::Id::PRORES if data.len() >= 26 && data[4..8] == *b"icpf" => {
            let mut header = data[16..26].to_vec();
            // the high bits of the last byte only name the pixel format the encoder was given
            header[9] &= 0x0f;
            Some(header)
        }
        // height and width at 0x18, bit depth at 0x21, compression id at 0x28
        ff::codec::Id::DNXHD if data.len() >= 0x2c => Some([&data[0x18..0x1c], &data[0x21..0x22], &data[0x28..0x2c]].concat()),
        _ => None,
    }
}

/// Can this packet be copied as a picture of its own: a keyframe, not flagged corrupt, not empty?
fn good(packet: &ff::Packet) -> bool {
    packet.is_key() && !packet.is_corrupt() && packet.size() > 0
}

/// A master, replacement or review with one constant-rate video stream starting at zero.
struct Pictures {
    input: ff::format::context::Input,
    index: usize,
    params: ff::codec::Parameters,
    time_base: ff::Rational,
    fps: [i32; 2],
    /// Stream ticks per picture.
    ticks: i64,
    length: u32,
    mxf: bool,
    /// The picture the file stands at: reading it needs no seek.
    cursor: u32,
}

impl Pictures {
    /// Independent pictures only, for selection and verification of MOV or MXF.
    fn open(path: &Path, fps: [i32; 2]) -> Result<Pictures> {
        Self::open_track(path, fps, false)
    }

    fn open_track(path: &Path, fps: [i32; 2], mp4: bool) -> Result<Pictures> {
        let input = ff::format::input(path).with_context(|| format!("opening {}", path.display()))?;
        let format = input.format().name().to_string();
        let mxf = format == "mxf";
        ensure!((mxf && !mp4) || format.split(',').any(|s| s == "mov"), "expected a MOV, MXF or MP4 container");
        let (index, params, time_base, ticks, length) = {
            let mut streams = input.streams().filter(|s| s.parameters().medium() == ff::media::Type::Video);
            let video = streams.next().context("missing video stream")?;
            ensure!(streams.next().is_none(), "expected a single video stream");
            let codec = video.parameters().id();
            if mp4 {
                ensure!(codec == ff::codec::Id::H264, "expected an H.264 review MP4");
            } else {
                ensure!(
                    intra_only(codec),
                    "{codec:?} pictures depend on each other and cannot be copied from any picture: render the review from frames (PNG job) instead"
                );
            }
            ensure!(video.start_time() == 0, "expected video to start at zero");
            // FFmpeg leaves the average rate unknown (0/0) for a short MXF: the declared rate
            // stands for it, and the duration check below proves the rate constant
            let rate = match video.avg_frame_rate() {
                r if r.numerator() == 0 => video.rate(),
                r => r,
            };
            ensure!(rate == ff::Rational(fps[0], fps[1]), "frame rate does not match the review rate");
            let ticks = step(video.time_base(), fps)?;
            let length = match u32::try_from(video.frames())? {
                // MXF records no picture count: the duration gives it (checked whole below)
                0 if mxf && ticks > 0 => u32::try_from(video.duration() / ticks)?,
                n => n,
            };
            let duration = i64::from(length).checked_mul(ticks).context("picture duration overflow")?;
            // An older MP4 edit list can round the track length to milliseconds.
            // The packet pass still requires every exact timestamp and duration.
            let tb = video.time_base();
            let rounded = mp4 && i128::from(duration.abs_diff(video.duration())) * 2000 * i128::from(tb.0) <= i128::from(tb.1);
            ensure!(
                length > 0 && video.duration() > 0 && (duration == video.duration() || rounded),
                "expected known duration and constant frame rate"
            );
            (video.index(), video.parameters().clone(), video.time_base(), ticks, length)
        };
        Ok(Pictures { input, index, params, time_base, fps, ticks, length, mxf, cursor: 0 })
    }

    fn video_packet(&mut self) -> Result<Option<ff::Packet>> {
        self.next_video(&mut |_| Ok(()))
    }

    fn next_video(&mut self, other: &mut impl FnMut(&ff::Packet) -> Result<()>) -> Result<Option<ff::Packet>> {
        loop {
            let mut packet = ff::Packet::empty();
            match packet.read(&mut self.input) {
                Ok(()) if packet.stream() != self.index => other(&packet)?,
                Ok(()) => return Ok(Some(packet)),
                Err(ff::Error::Eof) => return Ok(None),
                Err(e) => return Err(e).context("reading review"),
            }
        }
    }

    /// The uncut MP4 stays in decode order. A B picture can put an earlier
    /// presentation time after a later one. Retain both timestamps and check
    /// that each presentation slot appears exactly once, including the tail.
    fn review_packets(&mut self, visit: impl FnMut(i64, ff::Packet) -> Result<()>) -> Result<i64> {
        self.review_streams(visit, |_| Ok(()))
    }

    fn review_streams(&mut self, mut visit: impl FnMut(i64, ff::Packet) -> Result<()>, mut other: impl FnMut(&ff::Packet) -> Result<()>) -> Result<i64> {
        let mut next_dts = None;
        let mut pending = std::collections::BTreeSet::new();
        let mut presented = 0i64;
        let mut written = 0i64;
        let count = i64::from(self.length);
        while let Some(packet) = self.next_video(&mut other)? {
            ensure!(written < count && !packet.is_corrupt() && packet.size() > 0 && (written > 0 || packet.is_key()), "bad video packet {written}");
            let pts = packet.pts().context("missing video presentation time")?;
            let dts = packet.dts().context("missing video decode time")?;
            ensure!(
                packet.duration() == self.ticks && dts <= pts && dts % self.ticks == 0 && next_dts.map_or(dts <= 0, |expected| dts == expected),
                "bad decode timing at video packet {written}"
            );
            next_dts = dts.checked_add(self.ticks);
            let frame = pts / self.ticks;
            ensure!(
                pts % self.ticks == 0 && (presented..count).contains(&frame) && pending.insert(frame),
                "bad presentation time at video packet {written}"
            );
            while pending.remove(&presented) {
                presented += 1;
            }
            visit(written, packet)?;
            written += 1;
        }
        ensure!(written == count && presented == count, "expected {count} pictures, found {written}");
        Ok(written)
    }

    fn copy_review(
        &mut self,
        windows: &[[u32; 2]],
        replacement: Option<(Pictures, &[[u32; 2]])>,
        out: &mut ff::format::context::Output,
        sound: &mut Option<Soundtrack>,
    ) -> Result<i64> {
        let tb = out.stream(0).context("missing output video")?.time_base();
        let source_tb = self.time_base;
        self.selected_packets(windows, replacement, |i, mut packet| {
            packet.rescale_ts(source_tb, tb);
            packet.set_stream(0);
            packet.set_position(-1);
            packet.write_interleaved(out)?;
            if let Some(track) = sound {
                track.through(out, i + 1)?;
            }
            Ok(())
        })
    }

    /// A replacement for pictures of this master: a file in its container made like it, exactly
    /// as long as its windows.
    fn open_replacement(&self, path: &Path, windows: &[[u32; 2]]) -> Result<Pictures> {
        ensure!(!windows.is_empty(), "no windows");
        let count = total(windows, self.length)?;
        let other = Pictures::open_track(path, self.fps, self.params.id() == ff::codec::Id::H264)?;
        // stream headers are compared below, and a MOV and an MXF of the same pictures declare
        // them differently
        ensure!(self.mxf == other.mxf, "expected a replacement in the master's container (MOV for a MOV master, MXF for an MXF one)");
        // the time bases may differ: each file's timing is checked in its own ticks, and every
        // packet is stamped again in the output's
        let (ours, theirs) = (layout(&self.params), layout(&other.params));
        if let Some((name, _)) = ours.0.iter().zip(&theirs.0).find(|(a, b)| a != b).map(|(a, _)| a) {
            bail!("{name} does not match the master");
        }
        ensure!(ours.1 == theirs.1, "extradata does not match the master");
        ensure!(other.length == count, "holds {} pictures, its windows select {count}", other.length);
        Ok(other)
    }

    /// The packet of one picture, its timing checked, and with `usable` its flags too (a
    /// keyframe, not flagged corrupt, not empty): the next of the file, or after a seek when the
    /// file stands elsewhere.
    fn read(&mut self, frame: u32, usable: bool) -> Result<ff::Packet> {
        let sought = self.cursor != frame;
        if sought {
            // Input::seek uses microseconds. Round down and check the exact stream
            // timestamp below, including when a fractional rate lands just before a key.
            let start = i64::try_from(i128::from(frame) * 1_000_000 * i128::from(self.fps[1]) / i128::from(self.fps[0]))?;
            self.input.seek(start, ..start).with_context(|| format!("seeking to picture {frame}"))?;
        }
        let expected = self.ticks * i64::from(frame);
        loop {
            let mut packet = ff::Packet::empty();
            packet.read(&mut self.input).with_context(|| format!("reading picture {frame}"))?;
            if packet.stream() != self.index {
                continue;
            }
            let pts = packet.pts().context("missing picture timestamp")?;
            if (sought || frame == 0) && pts < expected {
                continue;
            }
            ensure!(pts == expected && packet.dts() == Some(pts) && packet.duration() == self.ticks, "unexpected timing at picture {frame}");
            ensure!(!usable || good(&packet), "bad picture {frame}");
            self.cursor = frame + 1;
            return Ok(packet);
        }
    }
}

impl ReviewExtract {
    /// Check the edit and conformed mix. With preview=false, copy pictures and add the mix.
    pub fn run(&self, dir: &Path, preview: bool) -> Result<u32> {
        self.export(dir, preview, Some(dir.join(&self.soundtrack)))
    }
}

impl ReviewExtract<()> {
    /// Copy video packets alone. No source audio, mix, or empty audio stream.
    pub fn run_silent(&self, dir: &Path, preview: bool) -> Result<u32> {
        self.export(dir, preview, None)
    }
}

// Shared by preflight, export and verification. Keep the validated inputs at the
// first packet so the caller can check or compare their pictures in a single pass.
struct Prepared<'a> {
    master: Pictures,
    replacement: Option<(Pictures, &'a [[u32; 2]])>,
    output: PathBuf,
    container: Container,
    count: u32,
}

impl<Track> ReviewExtract<Track> {
    /// How many of the selected pictures come from the replacement (0 without one).
    pub fn replaced(&self) -> u32 {
        let Some(r) = &self.replacement else { return 0 };
        self.windows.iter().flat_map(|&[a, b]| a..=b).filter(|&frame| replaced(&r.windows, frame).is_some()).count() as u32
    }

    fn prepare(&self, dir: &Path, wav: Option<&Path>) -> Result<Prepared<'_>> {
        let source = dir.join(&self.source);
        let output = dir.join(&self.output);
        let replacement = self.replacement.as_ref().map(|r| (dir.join(&r.source), &r.windows[..]));
        let is_ext = |path: &Path, ext: &str| path.extension().is_some_and(|s| s.eq_ignore_ascii_case(ext));
        let mp4 = is_ext(&source, "mp4");
        let container = if mp4 { Container::Mp4 } else { Container::Mov };
        ensure!(mp4 || is_ext(&source, "mov") || is_ext(&source, "mxf"), "expected a MOV, MXF or MP4 source: {}", source.display());
        ensure!(is_ext(&output, container.ext()), "expected a .{} output: {}", container.ext(), output.display());
        ensure!(source.is_file(), "missing source: {}", source.display());
        if let Some((path, _)) = &replacement {
            if mp4 {
                ensure!(is_ext(path, "mp4"), "expected an MP4 replacement: {}", path.display());
            } else {
                ensure!(is_ext(path, "mov") || is_ext(path, "mxf"), "expected a MOV or MXF replacement: {}", path.display());
            }
            ensure!(path.is_file(), "missing replacement: {}", path.display());
        }
        if output.exists() {
            let real = output.canonicalize()?;
            ensure!(real != source.canonicalize()?, "output would overwrite an input");
            if let Some(wav) = wav {
                ensure!(real != wav.canonicalize()?, "output would overwrite an input");
            }
            if let Some((path, _)) = &replacement {
                ensure!(real != path.canonicalize()?, "output would overwrite an input");
            }
        }
        let [num, den] = self.fps;
        ensure!(num > 0 && den > 0, "invalid fps");
        ensure!(!self.windows.is_empty(), "no review windows");
        init()?;
        let master = Pictures::open_track(&source, self.fps, mp4)?;
        let count = total(&self.windows, master.length)?;
        let replacement = match &replacement {
            Some((path, windows)) => {
                let pictures = master.open_replacement(path, windows).with_context(|| format!("replacement {}", path.display()))?;
                Some((pictures, *windows))
            }
            None => None,
        };
        if let Some(path) = wav {
            check_soundtrack(path, count, (num, den))?;
        }
        Ok(Prepared { master, replacement, output, container, count })
    }

    fn export(&self, dir: &Path, preview: bool, wav: Option<PathBuf>) -> Result<u32> {
        let Prepared { mut master, mut replacement, output, container, count } = self.prepare(dir, wav.as_deref())?;
        let mp4 = container == Container::Mp4;
        let [num, den] = self.fps;
        if preview {
            if mp4 && (replacement.is_some() || self.windows != [[0, master.length - 1]]) {
                let checked = master.selected_packets(&self.windows, replacement, |_, _| Ok(()))?;
                ensure!(checked == i64::from(count), "expected {count} MP4 pictures, checked {checked}");
            }
            return Ok(count);
        }
        let codec = master.params.id();
        let mut params = master.params.clone();
        if master.mxf {
            // an MXF codec tag means nothing in a MOV: the MOV muxer chooses its own (a MOV
            // master keeps its tag, ProRes 4444's 'ap4h' for one)
            unsafe { (*params.as_mut_ptr()).codec_tag = 0 };
        }
        let time_base = master.time_base;
        let tmp = temp_video_path(&output);
        std::fs::OpenOptions::new().create_new(true).write(true).open(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        let result = (|| -> Result<()> {
            let mut out = container.open_output(&tmp)?;
            {
                let mut stream = out.add_stream(ff::encoder::find(ff::codec::Id::None))?;
                stream.set_parameters(params);
                stream.set_time_base(time_base);
                stream.set_rate((num, den));
                stream.set_avg_frame_rate((num, den));
                if mp4 {
                    // Keep the encoder credit on the unchanged video.
                    if let Some(name) = master.input.stream(master.index).and_then(|v| v.metadata().get("encoder").map(str::to_owned)) {
                        let mut tags = ff::Dictionary::new();
                        tags.set("encoder", &name);
                        stream.set_metadata(tags);
                    }
                }
            }
            let mut sound = wav.as_ref().map(|path| Soundtrack::open(&mut out, container, path, count, (num, den))).transpose()?;
            if mp4 {
                out.write_header_with(crate::write::mp4_header(num))?;
            } else {
                out.write_header()?;
            }
            let stride = step(out.stream(0).context("missing output stream")?.time_base(), self.fps)?;
            let written = if mp4 {
                master.copy_review(&self.windows, replacement, &mut out, &mut sound)?
            } else {
                let mut written = 0i64;
                // the picture header of the last usable master picture read: what a replacement must
                // repeat when the picture it replaces is itself unusable
                let mut last_header = None;
                for &[first, last] in &self.windows {
                    for frame in first..=last {
                        let at = replacement.as_ref().and_then(|(_, windows)| replaced(windows, frame));
                        // the master's own picture is read even when replaced: its timing is checked
                        // like the others, and its header is what the replacement must repeat. A
                        // replaced picture may be damaged (the revision can be its repair): its flags
                        // are not required then
                        let mut packet = master.read(frame, at.is_none())?;
                        if good(&packet) {
                            last_header = picture_header(codec, &packet);
                        }
                        if let (Some((pictures, _)), Some(at)) = (&mut replacement, at) {
                            let other = pictures.read(at, true).with_context(|| format!("replacement of picture {frame}"))?;
                            // the replaced picture's own header, or when it is unusable the last
                            // usable one's (with none read yet, the stream headers compared before
                            // stand alone)
                            let reference = if good(&packet) { Some(picture_header(codec, &packet)) } else { last_header.clone().map(Some) };
                            if let Some(reference) = reference {
                                ensure!(
                                    picture_header(codec, &other) == reference,
                                    "replacement of picture {frame}: its picture header does not match the master's (size, profile, layout, colour or alpha)"
                                );
                            }
                            packet = other;
                        }
                        let stamp = written.checked_mul(stride).context("review timestamp overflow")?;
                        packet.set_stream(0);
                        packet.set_position(-1);
                        packet.set_pts(Some(stamp));
                        packet.set_dts(Some(stamp));
                        packet.set_duration(stride);
                        packet.write_interleaved(&mut out)?;
                        written += 1;
                        if let Some(track) = &mut sound {
                            track.through(&mut out, written)?;
                        }
                    }
                }
                written
            };
            ensure!(written == i64::from(count), "expected {count} pictures, wrote {written}");
            if let Some(track) = &mut sound {
                track.finish(&mut out, written)?;
            }
            out.write_trailer()?;
            drop(out);
            adam_core::platform::rename_replacing(&tmp, &output).with_context(|| format!("publishing {}", output.display()))?;
            Ok(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(tmp);
        }
        result?;
        Ok(count)
    }
}
