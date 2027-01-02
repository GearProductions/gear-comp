//! Video reading through FFmpeg (ProRes, DNx, H.264 / H.265… in MOV, MXF, MP4).
//!
//! A video reads like a sequence: frames numbered from 1 to `frames` (usual
//! convention). Each frame comes out as rgba float, file values without colour conversion
//! (YCbCr goes to RGB through the stream's matrix and range, Rec.709 / video range by default).
//! One open decoder per file is kept: reading frames in order does not seek again.
//! Writing (ProRes, DNxHR, H.264): `VideoWriter`, in `write.rs`.

use anyhow::{anyhow, bail, Result};
use ff::ffi;
use ffmpeg_next as ff;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

mod readback;
pub use readback::ReviewReader;
mod extract;
pub use extract::{verify_delivery, verify_silent_delivery, AacComparison, DeliveryCheck, ReviewExtract, ReviewReplacement};
mod conform;
pub use conform::{conform_soundtrack, ConformedSound};
mod soundtrack;
pub use soundtrack::{check_soundtrack, verify_soundtrack, verify_soundtrack_mix, AudioCheck, ChannelCheck, SoundtrackMix};
mod take;
pub use take::{MixSummary, ReviewTake, TakeSummary};
mod score;
pub use score::{ReviewScore, ScoreMode, ScoreSummary};
mod clicks;
pub use clicks::{write_click_track, ClickTrack, ClickSummary, parse_frame_list, parse_fps};
mod write;
pub use write::*;

/// Extensions read as videos.
pub const VIDEO_EXTENSIONS: [&str; 9] = ["mov", "mxf", "mp4", "m4v", "avi", "mkv", "mts", "m2ts", "webm"];

pub fn is_video_path(path: &Path) -> bool {
    path.extension().map(|e| e.to_string_lossy().to_lowercase()).is_some_and(|e| VIDEO_EXTENSIONS.contains(&e.as_str()))
}

#[derive(Clone, Debug)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    /// Number of frames (numbered 1..=frames).
    pub frames: i32,
    pub fps: f64,
    /// Codec name ("prores", "dnxhd"…) and profile.
    pub codec: String,
    pub profile: String,
    pub pix_fmt: String,
    pub has_alpha: bool,
    /// YCbCr matrix, range, transfer and primaries declared by the file.
    pub matrix: String,
    pub range: String,
    pub transfer: String,
    pub primaries: String,
    /// Component depth (bits) and chroma subsampling ("4:2:2"…).
    pub bit_depth: u32,
    pub chroma: String,
    /// Container ("QuickTime / MOV", "MXF"…), bit rate (bit/s), duration (s), start timecode.
    pub container: String,
    pub bitrate: i64,
    pub duration: f64,
    pub timecode: Option<String>,
    /// All metadata of the file and the video stream (camera, lens, settings…).
    pub metadata: Vec<(String, String)>,
}

/// A decoded frame: interleaved rgba float, rows from top to bottom.
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<f32>,
}

/// FFmpeg DLLs: shipped next to the exe (the exe does not start without them; delay
/// loading is not possible with the import libraries of this FFmpeg version).
const DLLS: [&str; 4] = ["avutil-61.dll", "swscale-10.dll", "avcodec-63.dll", "avformat-63.dll"];

/// Do the FFmpeg DLLs load? (check before the first call)
pub fn available() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            extern "system" {
                fn LoadLibraryW(name: *const u16) -> *mut std::ffi::c_void;
            }
            DLLS.iter().all(|d| {
                let w: Vec<u16> = d.encode_utf16().chain(std::iter::once(0)).collect();
                !unsafe { LoadLibraryW(w.as_ptr()) }.is_null()
            })
        }
        #[cfg(not(windows))]
        true
    })
}

fn init() -> Result<()> {
    if !available() {
        bail!("video reading unavailable: FFmpeg DLLs missing ({})", DLLS.join(", "));
    }
    static INIT: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    INIT.get_or_init(|| {
        ff::init().map_err(|e| e.to_string())?;
        ff::util::log::set_level(ff::util::log::Level::Error);
        Ok(())
    })
    .clone()
    .map_err(|e| anyhow!("FFmpeg: {e}"))
}

struct Decoder {
    input: ff::format::context::Input,
    decoder: ff::decoder::Video,
    stream: usize,
    time_base: ff::Rational,
    /// Duration of a frame in the stream's time unit, and timestamp of frame 1.
    step: f64,
    start: i64,
    info: VideoInfo,
    /// Index (0..) of the next frame the decoder will return without seeking.
    next: i64,
    sws: *mut ffi::SwsContext,
}

// The decoder is only used under the lock of its entry in the open-files table.
unsafe impl Send for Decoder {}

impl Drop for Decoder {
    fn drop(&mut self) {
        unsafe { ffi::sws_free_context(&mut self.sws) };
    }
}

fn name_of<T: std::fmt::Debug>(v: T) -> String {
    format!("{v:?}")
}

impl Decoder {
    /// `frames`: several frames decoded at once (in-order reading: read-ahead decoding);
    /// otherwise one frame at a time, split into slices across cores (random access).
    fn open(path: &Path, frames: bool) -> Result<Decoder> {
        init()?;
        // files only: FFmpeg would also open a URL or one of its protocols (http:, concat:,
        // data:…) written as a scene path, reaching any server
        if is_protocol(&path.to_string_lossy()) {
            return Err(anyhow!("{}: not a file (URLs and FFmpeg protocols are not opened)", path.display()));
        }
        // local files only, whatever the file holds (a playlist, HLS or concat, listing network
        // addresses): FFmpeg already keeps a playlist read from a file to files, this says so
        // for every demuxer
        let mut opts = ff::Dictionary::new();
        opts.set("protocol_whitelist", "file");
        let mut input = ff::format::input_with_dictionary(&path, opts).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        // everything that comes from the stream, before borrowing the input to read packets
        let (stream, time_base, mut ctx, rate, st_frames, st_duration, st_start, codec_id, prof) = {
            let st = input.streams().best(ff::media::Type::Video).ok_or_else(|| anyhow!("{}: no video stream", path.display()))?;
            let ctx = ff::codec::context::Context::from_parameters(st.parameters())?;
            let (codec_id, prof) = unsafe {
                let p = &*st.parameters().as_ptr();
                (p.codec_id, p.profile)
            };
            let rate = if st.avg_frame_rate().numerator() > 0 { st.avg_frame_rate() } else { st.rate() };
            (st.index(), st.time_base(), ctx, rate, st.frames(), st.duration(), st.start_time(), codec_id, prof)
        };
        // header: declared pixel format (before any decoding), metadata
        let (par_fmt, par_bits) = unsafe {
            let p = &*ctx.as_ptr();
            (p.pix_fmt, p.bits_per_raw_sample)
        };
        let mut metadata: Vec<(String, String)> = input.metadata().iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let mut timecode = metadata.iter().find(|(k, _)| k == "timecode").map(|(_, v)| v.clone());
        for st in input.streams() {
            let video = st.index() == stream;
            for (k, v) in st.metadata().iter() {
                if k == "timecode" && timecode.is_none() {
                    timecode = Some(v.to_string());
                }
                if video {
                    metadata.push((format!("video: {k}"), v.to_string()));
                }
            }
        }
        let container = input.format().description().to_string();
        let bitrate = input.bit_rate();
        let mut codec_id = codec_id;
        // codec not identified by the container (Sony XAVC H / HS in MXF: HEVC that the
        // MXF demuxer does not recognize): from the first frame data
        if codec_id == ffi::AVCodecID::AV_CODEC_ID_NONE {
            if let Some(id) = sniff_codec(&mut input, stream) {
                unsafe { (*ctx.as_mut_ptr()).codec_id = id };
                codec_id = id;
            }
            input.seek(0, ..1)?;
        }
        // several threads for large formats (ProRes 4K / 8K)
        // GEAR_COMP_VIDEO_THREADS=frame: frame threading (experiments); by default slice threading (one frame
        // decoded at a time, split across all cores)
        let kind = if frames || std::env::var("GEAR_COMP_VIDEO_THREADS").is_ok_and(|v| v == "frame") { ff::threading::Type::Frame } else { ff::threading::Type::Slice };
        ctx.set_threading(ff::threading::Config { kind, count: 0 });
        let decoder = ctx.decoder().video().map_err(|e| anyhow!("{}: unsupported codec ({e})", path.display()))?;
        let fps = if rate.denominator() != 0 { rate.numerator() as f64 / rate.denominator() as f64 } else { 24.0 };
        let step = if time_base.numerator() > 0 { time_base.denominator() as f64 / (time_base.numerator() as f64 * fps) } else { 1.0 };
        let mut frames = st_frames;
        if frames <= 0 {
            // MXF and others: from the duration
            let dur = if st_duration > 0 {
                st_duration as f64 * time_base.numerator() as f64 / time_base.denominator() as f64
            } else {
                input.duration() as f64 / ffi::AV_TIME_BASE as f64
            };
            frames = (dur * fps).round() as i64;
        }
        let start = if st_start != ffi::AV_NOPTS_VALUE { st_start } else { 0 };
        let pix = decoder.format();
        // pixel format: the decoder's, otherwise the one declared by the stream
        let pix_raw: ffi::AVPixelFormat = if pix == ff::format::Pixel::None { par_fmt } else { pix.into() };
        let desc = unsafe { ffi::av_pix_fmt_desc_get(pix_raw) };
        let has_alpha = !desc.is_null() && unsafe { (*desc).flags } & ffi::AV_PIX_FMT_FLAG_ALPHA as u64 != 0;
        let profile = unsafe {
            let p = ffi::avcodec_profile_name(codec_id, prof);
            if p.is_null() {
                String::new()
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        let (bit_depth, chroma) = if desc.is_null() {
            (par_bits.max(0) as u32, String::new())
        } else {
            let d = unsafe { &*desc };
            let chroma = if d.nb_components < 3 || d.flags & ffi::AV_PIX_FMT_FLAG_RGB as u64 != 0 {
                if d.flags & ffi::AV_PIX_FMT_FLAG_RGB as u64 != 0 { "RGB".to_string() } else { "gray".to_string() }
            } else {
                match (d.log2_chroma_w, d.log2_chroma_h) {
                    (0, 0) => "4:4:4",
                    (1, 0) => "4:2:2",
                    (1, 1) => "4:2:0",
                    (2, 0) => "4:1:1",
                    (2, 2) => "4:1:0",
                    _ => "?",
                }
                .to_string()
            };
            (d.comp[0].depth as u32, chroma)
        };
        let pix_name = unsafe {
            let n = ffi::av_get_pix_fmt_name(pix_raw);
            if n.is_null() { String::new() } else { std::ffi::CStr::from_ptr(n).to_string_lossy().into_owned() }
        };
        let info = VideoInfo {
            width: decoder.width(),
            height: decoder.height(),
            // (a count past the 32-bit frames, from a damaged header, came out below zero: every
            // frame read then panicked)
            frames: frames.clamp(1, i32::MAX as i64) as i32,
            fps,
            codec: decoder.id().name().to_string(),
            profile,
            pix_fmt: pix_name,
            has_alpha,
            matrix: name_of(decoder.color_space()),
            range: name_of(decoder.color_range()),
            transfer: name_of(decoder.color_transfer_characteristic()),
            primaries: name_of(decoder.color_primaries()),
            bit_depth,
            chroma,
            container,
            bitrate,
            duration: frames.clamp(1, i32::MAX as i64) as f64 / fps.max(1e-3),
            timecode,
            metadata,
        };
        let sws = unsafe { ffi::sws_alloc_context() };
        if sws.is_null() {
            bail!("swscale: allocation failed");
        }
        unsafe {
            // exact conversion: accurate rounding, full-resolution chroma
            (*sws).flags = [ffi::SwsFlags::SWS_ACCURATE_RND, ffi::SwsFlags::SWS_FULL_CHR_H_INT, ffi::SwsFlags::SWS_FULL_CHR_H_INP, ffi::SwsFlags::SWS_BITEXACT].iter().map(|f| *f as u32).sum();
        }
        Ok(Decoder { input, decoder, stream, time_base, step, start, info, next: 0, sws })
    }

    fn pts_of(&self, index: i64) -> i64 {
        self.start + (index as f64 * self.step).round() as i64
    }

    fn index_of(&self, pts: i64) -> i64 {
        ((pts - self.start) as f64 / self.step).round() as i64
    }

    /// Frame `index` (0..), decoded, converted on demand.
    fn frame(&mut self, index: i64) -> Result<RawFrame> {
        let index = index.clamp(0, (self.info.frames as i64 - 1).max(0));
        let seek = index != self.next;
        // frames before `index` the seek aims at: MP4 / MOV find a keyframe by its decoding time,
        // and the B-frames shown just before a keyframe are decoded after it: a seek to one of
        // them lands on the keyframe after it, and they never come out (frame 24 showed frame
        // 25). The decoder's first frame past `index`: aimed further back, twice as far each time
        let mut back = 0i64;
        let got = loop {
            if seek {
                self.seek_to((index - back).max(0))?;
            }
            let (got, first) = self.decode_until(index)?;
            if seek && first.is_some_and(|f| f > index) && index - back > 0 {
                back = (back * 2).max(1);
                continue;
            }
            break got.ok_or_else(|| anyhow!("frame {} not found", index + 1))?;
        };
        self.raw(got)
    }

    fn raw(&mut self, mut got: ff::frame::Video) -> Result<RawFrame> {
        let (w, h) = (got.width(), got.height());
        if let Some(plan) = YuvPlan::new(&got, self.decoder.color_space(), self.decoder.color_range()) {
            return Ok(RawFrame { width: w, height: h, inner: RawInner::Yuv(got, plan) });
        }
        let f = self.convert_sws(&mut got)?;
        Ok(RawFrame { width: f.width, height: f.height, inner: RawInner::Rgba(f.rgba) })
    }

    /// Seeks to the keyframe before frame `index` (as the demuxer finds it), decoder emptied.
    fn seek_to(&mut self, index: i64) -> Result<()> {
        // in AV_TIME_BASE units
        let pts = self.pts_of(index) as i128;
        let ts = (pts * self.time_base.numerator() as i128 * ffi::AV_TIME_BASE as i128 / self.time_base.denominator().max(1) as i128) as i64;
        self.input.seek(ts, ..ts + 1)?;
        self.decoder.flush();
        Ok(())
    }

    /// Decodes up to frame `index` (the first frame at or past it; None at the end of the
    /// file), and the index of the first frame the decoder gave.
    fn decode_until(&mut self, index: i64) -> Result<(Option<ff::frame::Video>, Option<i64>)> {
        let mut got = ff::frame::Video::empty();
        let mut first = None;
        let mut eof = false;
        loop {
            while self.decoder.receive_frame(&mut got).is_ok() {
                let pts = got.timestamp().or(got.pts()).unwrap_or(self.pts_of(self.next));
                let i = self.index_of(pts);
                first.get_or_insert(i);
                if i >= index {
                    self.next = i + 1;
                    return Ok((Some(got), first));
                }
            }
            if eof {
                return Ok((None, first));
            }
            if let Some((_, packet)) = self.input.packets().find(|(st, _)| st.index() == self.stream) {
                self.decoder.send_packet(&packet)?;
            } else {
                self.decoder.send_eof()?;
                eof = true;
            }
        }
    }

    /// Other formats (RGB, interleaved YCbCr…): through swscale.
    fn convert_sws(&mut self, src: &mut ff::frame::Video) -> Result<Frame> {
        let (w, h) = (src.width(), src.height());
        let mut dst = ff::frame::Video::new(ff::format::Pixel::GBRAPF32LE, w, h);
        unsafe {
            let s = src.as_mut_ptr();
            let d = dst.as_mut_ptr();
            if (*s).colorspace == ffi::AVColorSpace::AVCOL_SPC_UNSPECIFIED {
                (*s).colorspace = ffi::AVColorSpace::AVCOL_SPC_BT709;
            }
            (*s).color_primaries = ffi::AVColorPrimaries::AVCOL_PRI_UNSPECIFIED;
            (*s).color_trc = ffi::AVColorTransferCharacteristic::AVCOL_TRC_UNSPECIFIED;
            (*d).color_range = ffi::AVColorRange::AVCOL_RANGE_JPEG;
            (*d).colorspace = ffi::AVColorSpace::AVCOL_SPC_RGB;
            (*d).color_primaries = ffi::AVColorPrimaries::AVCOL_PRI_UNSPECIFIED;
            (*d).color_trc = ffi::AVColorTransferCharacteristic::AVCOL_TRC_UNSPECIFIED;
            let r = ffi::sws_scale_frame(self.sws, d, s);
            if r < 0 {
                bail!("swscale: conversion failed ({r})");
            }
        }
        // G, B, R, A planes → interleaved rgba
        let mut rgba = vec![0f32; (w * h * 4) as usize];
        for (c, p) in [2usize, 0, 1, 3].into_iter().enumerate() {
            let stride = dst.stride(p) / 4;
            let bytes = dst.data(p);
            let data = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) };
            for y in 0..h as usize {
                for (x, v) in data[y * stride..y * stride + w as usize].iter().enumerate() {
                    rgba[(y * w as usize + x) * 4 + c] = *v;
                }
            }
        }
        if !self.info.has_alpha {
            for px in rgba.chunks_exact_mut(4) {
                px[3] = 1.0;
            }
        }
        Ok(Frame { width: w, height: h, rgba })
    }
}

/// Coefficients (Kr, Kb) of the YCbCr matrix; Rec.709 when unspecified.
fn kr_kb(space: ff::color::Space) -> (f64, f64) {
    use ff::color::Space as S;
    match space {
        S::BT470BG | S::SMPTE170M | S::FCC => (0.299, 0.114),
        S::BT2020NCL | S::BT2020CL => (0.2627, 0.0593),
        S::SMPTE240M => (0.212, 0.087),
        _ => (0.2126, 0.0722),
    }
}

/// Planar YCbCr (4:4:4, 4:2:2, 4:2:0, 4:1:1, 4:1:0; 8 to 16 bits, optional alpha) → rgba float, like the
/// reference mov reader (measured): stream matrix, video or full range,
/// horizontal chroma aligned on even pixels and linearly interpolated (vertical:
/// halfway between two rows in 4:2:0), values clamped to 0..1. Alpha: full range.
struct YuvPlan {
    wide: bool,
    be: bool,
    sx: usize,
    sy: usize,
    alpha: bool,
    cw: usize,
    ch: usize,
    y0: f64,
    ys: f64,
    cs: f64,
    c0: f64,
    amax: f64,
    kr: f64,
    kb: f64,
    kg: f64,
}

impl YuvPlan {
    /// None: non-planar format (goes through swscale).
    fn new(src: &ff::frame::Video, space: ff::color::Space, range: ff::color::Range) -> Option<YuvPlan> {
        let desc = unsafe { ffi::av_pix_fmt_desc_get(src.format().into()).as_ref()? };
        let flags = desc.flags;
        if flags & (ffi::AV_PIX_FMT_FLAG_RGB as u64 | ffi::AV_PIX_FMT_FLAG_PAL as u64 | ffi::AV_PIX_FMT_FLAG_FLOAT as u64 | ffi::AV_PIX_FMT_FLAG_BAYER as u64) != 0
            || flags & ffi::AV_PIX_FMT_FLAG_PLANAR as u64 == 0
            || desc.nb_components < 3
        {
            return None;
        }
        let comp = desc.comp;
        // each component in its own plane, no offset or packing (yuv4xxp / yuva4xxp)
        let depth = comp[0].depth as u32;
        if (0..desc.nb_components as usize).any(|c| comp[c].plane as usize != c || comp[c].shift != 0 || comp[c].offset != 0 || comp[c].depth as u32 != depth) || depth > 16 {
            return None;
        }
        let (sx, sy) = (desc.log2_chroma_w as usize, desc.log2_chroma_h as usize);
        let (w, h) = (src.width() as usize, src.height() as usize);
        let m = (1u32 << (depth - 8)) as f64;
        let full = range == ff::color::Range::JPEG;
        let (y0, ys, cs) = if full { (0.0, ((1u32 << depth) - 1) as f64, ((1u32 << depth) - 1) as f64) } else { (16.0 * m, 219.0 * m, 224.0 * m) };
        let (kr, kb) = kr_kb(space);
        Some(YuvPlan {
            wide: comp[0].step > 1,
            be: flags & ffi::AV_PIX_FMT_FLAG_BE as u64 != 0,
            sx,
            sy,
            alpha: desc.nb_components == 4,
            cw: (w + (1 << sx) - 1) >> sx,
            ch: (h + (1 << sy) - 1) >> sy,
            y0,
            ys,
            cs,
            c0: 128.0 * m,
            amax: ((1u32 << depth) - 1) as f64,
            kr,
            kb,
            kg: 1.0 - kr - kb,
        })
    }

    /// Useful rows of a plane (address and stride computed once per segment, not per pixel).
    #[inline]
    fn val(&self, row: &[u8], x: usize) -> f64 {
        if self.wide {
            let b = [row[2 * x], row[2 * x + 1]];
            (if self.be { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) }) as f64
        } else {
            row[x] as f64
        }
    }

    /// Horizontal chroma at pixel x on a chroma row (interpolation of neighbours).
    #[inline]
    fn chroma_h(&self, row: &[u8], x: usize) -> f64 {
        if self.sx == 0 {
            return self.val(row, x);
        }
        let k = x >> self.sx;
        let f = (x & ((1 << self.sx) - 1)) as f64 / (1 << self.sx) as f64;
        if f == 0.0 {
            self.val(row, k)
        } else {
            let a = self.val(row, k);
            let b = self.val(row, (k + 1).min(self.cw - 1));
            a + (b - a) * f
        }
    }

    /// Pixels x0.. of row y (as many as `out` holds, by 4) as rgba.
    fn span(&self, src: &ff::frame::Video, y: usize, x0: usize, out: &mut [f32]) {
        let line = |p: usize, row: usize| -> &[u8] {
            let d = src.data(p);
            &d[row * src.stride(p)..]
        };
        let ly = line(0, y);
        let la = if self.alpha { Some(line(3, y)) } else { None };
        // chroma rows: the two around the row, the nearer first, by distance (each chroma row sits
        // halfway along the rows it covers: 4:2:0 3/4 and 1/4, 4:1:0 from 7/8 to 5/8)
        let (k, other, wk) = if self.sy == 0 {
            (y, y, 1.0)
        } else {
            let pos = (y as f64 + 0.5) / (1usize << self.sy) as f64 - 0.5;
            let k0 = pos.floor();
            let t = pos - k0;
            let row = |r: f64| (r.max(0.0) as usize).min(self.ch - 1);
            if t >= 0.5 { (row(k0 + 1.0), row(k0), t) } else { (row(k0), row(k0 + 1.0), 1.0 - t) }
        };
        let (lu, lv) = (line(1, k), line(2, k));
        let (lu2, lv2) = (line(1, other), line(2, other));
        let chroma = |a: &[u8], b: &[u8], x: usize| -> f64 {
            if self.sy == 0 {
                self.chroma_h(a, x)
            } else {
                wk * self.chroma_h(a, x) + (1.0 - wk) * self.chroma_h(b, x)
            }
        };
        for (i, o) in out.chunks_exact_mut(4).enumerate() {
            let x = x0 + i;
            let yy = (self.val(ly, x) - self.y0) / self.ys;
            let u = (chroma(lu, lu2, x) - self.c0) / self.cs;
            let v = (chroma(lv, lv2, x) - self.c0) / self.cs;
            let r = yy + 2.0 * (1.0 - self.kr) * v;
            let b = yy + 2.0 * (1.0 - self.kb) * u;
            let g = (yy - self.kr * r - self.kb * b) / self.kg;
            let a = match la {
                Some(l) => self.val(l, x) / self.amax,
                None => 1.0,
            };
            o[0] = r.clamp(0.0, 1.0) as f32;
            o[1] = g.clamp(0.0, 1.0) as f32;
            o[2] = b.clamp(0.0, 1.0) as f32;
            o[3] = a.clamp(0.0, 1.0) as f32;
        }
    }
}

enum RawInner {
    /// Frame decoded as is (YCbCr) and its conversion, done on demand.
    Yuv(ff::frame::Video, YuvPlan),
    /// Already converted (formats that went through swscale).
    Rgba(Vec<f32>),
}

/// Decoded frame, not yet converted: each row segment is converted on demand
/// (in parallel, straight into the destination: no intermediate rgba image).
pub struct RawFrame {
    pub width: u32,
    pub height: u32,
    inner: RawInner,
}

// read-only once decoded: shareable between threads
unsafe impl Send for RawFrame {}
unsafe impl Sync for RawFrame {}

impl RawFrame {
    /// Pixels x0.. of row y as rgba (file values, 0..1); `out`: n × 4 floats.
    pub fn span(&self, y: usize, x0: usize, out: &mut [f32]) {
        match &self.inner {
            RawInner::Yuv(f, plan) => plan.span(f, y, x0, out),
            RawInner::Rgba(v) => {
                let i = (y * self.width as usize + x0) * 4;
                out.copy_from_slice(&v[i..i + out.len()]);
            }
        }
    }

    /// The whole frame as interleaved rgba.
    pub fn to_rgba(&self) -> Vec<f32> {
        use rayon::prelude::*;
        let w = self.width as usize;
        let mut rgba = vec![0f32; w * self.height as usize * 4];
        rgba.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| self.span(y, 0, row));
        rgba
    }
}

/// Codec of an H.264 / HEVC stream in "Annex B" (00 00 01 + NAL header), from the
/// first video packets: HEVC if a VPS / SPS / PPS or an HEVC IRAP picture is found.
fn sniff_codec(input: &mut ff::format::context::Input, stream: usize) -> Option<ffi::AVCodecID> {
    let mut seen = 0;
    for (st, packet) in input.packets() {
        if st.index() != stream {
            continue;
        }
        let d = packet.data()?;
        let (mut hevc, mut avc) = (0, 0);
        for i in 0..d.len().saturating_sub(4) {
            if d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1 {
                let b = d[i + 3];
                if b & 0x80 == 0 {
                    let t = (b >> 1) & 0x3f;
                    if (32..=34).contains(&t) || (16..=21).contains(&t) {
                        hevc += 1;
                    }
                    if matches!(b & 0x1f, 5 | 7 | 8 | 9) && b & 0x60 != 0 || b == 0x09 {
                        avc += 1;
                    }
                }
            }
            if i > 4096 {
                break;
            }
        }
        if hevc > 0 && hevc >= avc {
            return Some(ffi::AVCodecID::AV_CODEC_ID_HEVC);
        }
        if avc > 0 {
            return Some(ffi::AVCodecID::AV_CODEC_ID_H264);
        }
        seen += 1;
        if seen > 4 {
            break;
        }
    }
    None
}

type Shared = Arc<Mutex<Decoder>>;

/// Decoder for the file (at most 6 open: the oldest are closed).
fn open_decoder(path: &Path) -> Result<Shared> {
    static OPEN: OnceLock<Mutex<(HashMap<PathBuf, Shared>, Vec<PathBuf>)>> = OnceLock::new();
    let cache = OPEN.get_or_init(Default::default);
    let key = path.to_path_buf();
    {
        let mut g = cache.lock().unwrap();
        if let Some(d) = g.0.get(&key).cloned() {
            g.1.retain(|p| *p != key);
            g.1.push(key);
            return Ok(d);
        }
    }
    // opened outside the lock: a slow open (a share, a big file) must not hold up every other file
    let opened = Arc::new(Mutex::new(Decoder::open(path, false)?));
    let mut g = cache.lock().unwrap();
    // the same file opened by another thread meanwhile: that one is kept, this one dropped
    if let Some(d) = g.0.get(&key).cloned() {
        g.1.retain(|p| *p != key);
        g.1.push(key);
        return Ok(d);
    }
    g.0.insert(key.clone(), opened.clone());
    g.1.push(key);
    while g.1.len() > 6 {
        let old = g.1.remove(0);
        g.0.remove(&old);
    }
    Ok(opened)
}

/// Independent reader for a video (its own decoder): for background read-ahead
/// decoding, which reads frames in order without disturbing the displayed frame.
pub struct Reader(Decoder);

impl Reader {
    pub fn open(path: &Path) -> Result<Reader> {
        Ok(Reader(Decoder::open(path, true)?))
    }

    pub fn info(&self) -> &VideoInfo {
        &self.0.info
    }

    /// Frame `frame` (1..=frames), decoded; reading in order does no seeking.
    pub fn frame(&mut self, frame: i32) -> Result<RawFrame> {
        self.0.frame(frame as i64 - 1)
    }
}

/// Video header (size, frame count, codec, colour).
pub fn probe(path: &Path) -> Result<VideoInfo> {
    Ok(open_decoder(path)?.lock().unwrap().info.clone())
}

/// Frame `frame` (1..=frames; out of range: the first / last), decoded, to be converted on
/// demand (`RawFrame::span`).
pub fn read_frame_raw(path: &Path, frame: i32) -> Result<RawFrame> {
    let d = open_decoder(path)?;
    let mut d = d.lock().unwrap();
    d.frame(frame as i64 - 1)
}

/// Frame `frame` (1..=frames; out of range: the first / last) as rgba float.
pub fn read_frame(path: &Path, frame: i32) -> Result<Frame> {
    let f = read_frame_raw(path, frame)?;
    let t = std::time::Instant::now();
    let rgba = f.to_rgba();
    if std::env::var_os("GEAR_COMP_VIDEO_TIMING").is_some() {
        eprintln!("YCbCr → RGB conversion: {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(Frame { width: f.width, height: f.height, rgba })
}

/// FFmpeg version (libavutil).
pub fn version() -> String {
    if !available() {
        return "FFmpeg missing".into();
    }
    let v = ff::util::version();
    format!("libavutil {}.{}.{}", v >> 16, (v >> 8) & 255, v & 255)
}

/// Does `p` name a URL or an FFmpeg protocol (`http://…`, `concat:…`, `data:…`) rather than a
/// file? A drive letter (`C:`) is one character and stays a file.
pub fn is_protocol(p: &str) -> bool {
    if p.contains("://") {
        return true;
    }
    match p.split_once(':') {
        Some((scheme, _)) => scheme.len() >= 2 && scheme.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')),
        None => false,
    }
}

#[cfg(test)]
mod seek_tests {
    use super::*;

    /// An MP4 of `n` frames (a ramp moving 3 pixels a frame) in MPEG-4 part 2,
    /// a keyframe every 12 frames, two B-frames between the others: the B-frames shown just
    /// before a keyframe are decoded after it (as most H.264 / HEVC camera files do). None
    /// when this FFmpeg has no MPEG-4 encoder.
    fn b_frame_clip(path: &Path, n: i64) -> Option<()> {
        init().ok()?;
        let codec = ff::encoder::find(ff::codec::Id::MPEG4)?;
        let (w, h) = (64u32, 32u32);
        let mut octx = ff::format::output(&path).ok()?;
        let global = octx.format().flags().contains(ff::format::Flags::GLOBAL_HEADER);
        let mut enc = ff::codec::context::Context::new_with_codec(codec).encoder().video().ok()?;
        enc.set_width(w);
        enc.set_height(h);
        enc.set_format(ff::format::Pixel::YUV420P);
        enc.set_time_base(ff::Rational::new(1, 24));
        enc.set_frame_rate(Some(ff::Rational::new(24, 1)));
        enc.set_gop(12);
        enc.set_max_b_frames(2);
        if global {
            enc.set_flags(ff::codec::Flags::GLOBAL_HEADER);
        }
        let mut encoder = enc.open_as(codec).ok()?;
        {
            let mut st = octx.add_stream(codec).ok()?;
            st.set_time_base(ff::Rational::new(1, 24));
            if unsafe { ffi::avcodec_parameters_from_context((*st.as_mut_ptr()).codecpar, encoder.as_ptr()) } < 0 {
                return None;
            }
        }
        octx.write_header().ok()?;
        let st_tb = octx.stream(0)?.time_base();
        let mut drain = |encoder: &mut ff::encoder::video::Encoder, octx: &mut ff::format::context::Output| {
            let mut pkt = ff::Packet::empty();
            while encoder.receive_packet(&mut pkt).is_ok() {
                pkt.set_stream(0);
                pkt.set_duration(1);
                pkt.rescale_ts(ff::Rational::new(1, 24), st_tb);
                pkt.write_interleaved(octx).unwrap();
            }
        };
        for k in 0..n {
            let mut f = ff::frame::Video::new(ff::format::Pixel::YUV420P, w, h);
            // a ramp moving 3 pixels a frame (no scene cut: the encoder keeps its B-frames)
            let stride = f.stride(0);
            for (y, row) in f.data_mut(0).chunks_mut(stride).take(h as usize).enumerate() {
                for (x, v) in row.iter_mut().take(w as usize).enumerate() {
                    *v = (40 + (x as i64 * 2 + y as i64 + k * 3) % 160) as u8;
                }
            }
            f.data_mut(1).fill(128);
            f.data_mut(2).fill(128);
            f.set_pts(Some(k));
            encoder.send_frame(&f).ok()?;
            drain(&mut encoder, &mut octx);
        }
        encoder.send_eof().ok()?;
        drain(&mut encoder, &mut octx);
        octx.write_trailer().ok()?;
        Some(())
    }

    /// Any frame read on its own (after a jump) is the frame read in order: the frames just
    /// before a keyframe came out as the keyframe (frame 24 of a clip with a keyframe every 12
    /// showed frame 25) once a seek had landed on that keyframe.
    #[test]
    fn a_frame_after_a_jump_is_the_frame_in_order() {
        if !available() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("adam_video_seek_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("b_frames.mp4");
        if b_frame_clip(&path, 40).is_none() {
            eprintln!("no MPEG-4 encoder in this FFmpeg: skipped");
            return;
        }
        let mut r = Reader::open(&path).unwrap();
        let n = r.info().frames;
        assert_eq!(n, 40);
        let in_order: Vec<Vec<f32>> = (1..=n).map(|f| r.frame(f).unwrap().to_rgba()).collect();
        // every frame is its own
        assert!(in_order.windows(2).all(|p| p[0] != p[1]));
        let mut wrong = Vec::new();
        // the frames around each keyframe (1, 13, 25, 37) and a few others
        for f in [1, 2, 6, 10, 11, 12, 13, 14, 22, 23, 24, 25, 30, 35, 36, 37, 39, 40] {
            // from another frame first, so that the frame is reached by a jump
            let mut r = Reader::open(&path).unwrap();
            r.frame((f * 7) % n + 1).unwrap();
            let got = r.frame(f).unwrap().to_rgba();
            if got != in_order[f as usize - 1] {
                wrong.push((f, in_order.iter().position(|x| *x == got).map(|i| i + 1)));
            }
        }
        // and the shared decoder of the Reads, jumping around
        for f in [24, 3, 36, 12, 25, 23, 37, 1, 40] {
            let got = read_frame_raw(&path, f).unwrap().to_rgba();
            if got != in_order[f as usize - 1] {
                wrong.push((f, in_order.iter().position(|x| *x == got).map(|i| i + 1)));
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert!(wrong.is_empty(), "frames read after a jump (frame, the frame shown instead): {wrong:?}");
    }

    /// A clip whose header gives a frame count past the 32-bit frames (a damaged AVI: the top byte
    /// of its 6 frames became 0xFF) is read: the count was cut to 32 bits, came out below zero
    /// (-16 777 210), and every frame read panicked ("assertion failed: min <= max").
    #[test]
    fn a_frame_count_past_32_bits_is_held() {
        if !available() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("adam_video_count_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("six.avi");
        if b_frame_clip(&path, 6).is_none() {
            eprintln!("no MPEG-4 encoder in this FFmpeg: skipped");
            return;
        }
        // the stream header's length (dwLength, 32 bytes into "strh"'s data): 6 → 0xFF000006
        let mut b = std::fs::read(&path).unwrap();
        let at = b.windows(4).position(|s| s == b"strh").unwrap() + 8 + 32;
        assert_eq!(u32::from_le_bytes(b[at..at + 4].try_into().unwrap()), 6);
        b[at + 3] = 0xFF;
        let damaged = dir.join("damaged.avi");
        std::fs::write(&damaged, &b).unwrap();
        let info = probe(&damaged).unwrap();
        let first = std::panic::catch_unwind(|| read_frame_raw(&damaged, 1).map(|f| (f.width, f.height)));
        let ok = read_frame_raw(&path, 1).map(|f| (f.width, f.height));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(info.frames >= 1, "{} frames", info.frames);
        assert_eq!(first.expect("no panic").unwrap(), (64, 32));
        assert_eq!(ok.unwrap(), (64, 32));
    }
}

#[cfg(test)]
mod protocol_tests {
    #[test]
    fn urls_and_protocols_are_not_files() {
        for p in ["http://example.com/a.mp4", "concat:a.mp4|b.mp4", "data:video/mp4;base64,AAAA", "rtmp://x/y", "file:///c/a.mp4"] {
            assert!(super::is_protocol(p), "{p}");
        }
        for p in ["C:/clips/a.mp4", r"X:\clips\a.mp4", "/mnt/studio/a.mp4", "clips/a.mp4", "//nas/clips/a.mp4"] {
            assert!(!super::is_protocol(p), "{p}");
        }
    }
}

#[cfg(test)]
mod chroma_row_tests {
    use super::*;

    /// Blue of the first pixel of each row of an 8 x 8 frame in `format` whose Cb rows go from 100
    /// to 160 (luma and Cr flat), read the way decoded frames are.
    fn blues(format: ff::format::Pixel) -> Vec<f32> {
        let mut f = ff::frame::Video::new(format, 8, 8);
        let ch = 8 >> unsafe { ff::ffi::av_pix_fmt_desc_get(format.into()).as_ref() }.unwrap().log2_chroma_h;
        for (p, v) in [(0usize, 126u8), (2, 128)] {
            f.data_mut(p).fill(v);
        }
        let s = f.stride(1);
        for r in 0..ch {
            let v = (100 + 60 * r / (ch - 1).max(1)) as u8;
            f.data_mut(1)[r * s..(r + 1) * s].fill(v);
        }
        let plan = YuvPlan::new(&f, ff::color::Space::BT709, ff::color::Range::MPEG).unwrap();
        (0..8)
            .map(|y| {
                let mut out = [0f32; 4];
                plan.span(&f, y, 0, &mut out);
                out[2]
            })
            .collect()
    }

    /// 4:1:0 (one chroma row for four image rows): the chroma goes from one row to the next the
    /// way the rows lie, as in 4:2:0. It went back up on the third row of each four (read with
    /// the 4:2:0 neighbour rule: the row above on even rows).
    #[test]
    fn chroma_rows_of_4_1_0_follow_the_image_rows() {
        for format in [ff::format::Pixel::YUV410P, ff::format::Pixel::YUV420P] {
            let b = blues(format);
            assert!(b.windows(2).all(|w| w[1] >= w[0]), "{format:?}: {b:?}");
            assert!(b[7] > b[0] + 0.3, "{format:?}: {b:?}");
        }
        // 4:1:0: rows 2 to 5 between the two chroma rows, 1/8, 3/8, 5/8 and 7/8 of the way
        let b = blues(ff::format::Pixel::YUV410P);
        let (lo, hi) = (b[0], b[7]);
        for (y, t) in [(1, 0.0), (2, 0.125), (3, 0.375), (4, 0.625), (5, 0.875), (6, 1.0)] {
            assert!((b[y] - (lo + (hi - lo) * t)).abs() < 1e-4, "row {y}: {b:?}");
        }
    }
}
