//! Video writing through FFmpeg: QuickTime ProRes (422 Proxy / LT / 422 / HQ, 4444 with alpha),
//! DNxHR (LB / SQ / HQ / HQX / 444) in MOV or MXF, and H.264 in MP4 for review.
//!
//! A `VideoWriter` takes display-referred rgba float frames (already through the output
//! transform), converts them to the encoder's YCbCr layout itself (the matrix and range the
//! file declares, chroma filtered and co-sited like the reader expects), and appends them in
//! order. The file is written under a temporary name in the same folder and takes its final
//! name only when `finish` succeeds; a writer dropped before that removes its temporary file.

use crate::init;
use anyhow::{anyhow, bail, Context as _, Result};
use ff::ffi;
use ffmpeg_next as ff;
use rayon::prelude::*;
use std::path::{Path, PathBuf};

/// File container of a video preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    Mov,
    Mxf,
    Mp4,
}

impl Container {
    /// File extension.
    pub fn ext(self) -> &'static str {
        match self {
            Container::Mov => "mov",
            Container::Mxf => "mxf",
            Container::Mp4 => "mp4",
        }
    }

    pub(crate) fn open_output(self, path: &Path) -> Result<ff::format::context::Output, ff::Error> {
        if self == Self::Mxf {
            return ff::format::output_as(path, self.ext());
        }
        // Buffer the temporary MOV or MP4 to avoid small writes on a network share.
        // This leaves packet sizes and the muxer's interleaving unchanged.
        let mut options = ff::Dictionary::new();
        options.set("pkt_size", &(4 * 1024 * 1024).to_string());
        ff::format::output_as_with(path, self.ext(), options)
    }
}

/// Codec of a video preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodec {
    /// Apple ProRes through `prores_ks`, profile 0 Proxy, 1 LT, 2 422, 3 HQ, 4 4444, 5 4444 XQ. Profiles 4 and 5 carry alpha.
    ProRes(u8),
    /// Avid DNxHR through `dnxhd`, profile 1 LB, 2 SQ, 3 HQ, 4 HQX, 5 444.
    DnxHr(u8),
    /// H.264 with the first encoder of `h264_encoders` that opens.
    H264,
}

/// A video output a Write can choose: container and codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Preset {
    /// Name stored in the scene (the Write's format).
    pub name: &'static str,
    /// What the interface shows.
    pub label: &'static str,
    pub container: Container,
    pub codec: VideoCodec,
}

/// Keep a peak twice the target within a signed 32-bit bit rate.
pub const MAX_H264_KBPS: u32 = i32::MAX as u32 / 2000;

/// H.264 requests for one review output. Leave both unset for the usual
/// encoder order and size-based rate. Quality mode belongs to Media Foundation.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReviewH264 {
    pub kbps: Option<u32>,
    pub mf_quality: Option<u32>,
}

impl Preset {
    /// Omit the target to let the writer calculate it from frame size and speed.
    pub fn check_h264_kbps(&self, kbps: Option<u32>) -> Result<()> {
        if let Some(k) = kbps {
            if self.codec != VideoCodec::H264 {
                bail!("h264_kbps requires an H.264 output");
            }
            if !(1..=MAX_H264_KBPS).contains(&k) {
                bail!("h264_kbps must be in 1..={MAX_H264_KBPS}");
            }
        }
        Ok(())
    }

    /// Validate a manifest without opening an encoder or creating an output.
    pub fn check_review_h264(&self, options: ReviewH264) -> Result<()> {
        self.check_h264_kbps(options.kbps)?;
        if let Some(quality) = options.mf_quality {
            if self.codec != VideoCodec::H264 {
                bail!("h264_mf_quality requires an H.264 output");
            }
            if options.kbps.is_some() {
                bail!("choose either h264_kbps or h264_mf_quality per output");
            }
            if !(1..=100).contains(&quality) {
                bail!("h264_mf_quality must be in 1..=100");
            }
        }
        Ok(())
    }

    /// Does the file carry an alpha channel (ProRes 4444 or 4444 XQ)?
    pub fn has_alpha(&self) -> bool {
        matches!(self.codec, VideoCodec::ProRes(4 | 5))
    }
}

const fn p(name: &'static str, label: &'static str, container: Container, codec: VideoCodec) -> Preset {
    Preset { name, label, container, codec }
}

/// Every video preset, in the order the Write offers them.
pub const PRESETS: [Preset; 17] = [
    p("mov_prores_proxy", "ProRes 422 Proxy (.mov)", Container::Mov, VideoCodec::ProRes(0)),
    p("mov_prores_lt", "ProRes 422 LT (.mov)", Container::Mov, VideoCodec::ProRes(1)),
    p("mov_prores422", "ProRes 422 (.mov)", Container::Mov, VideoCodec::ProRes(2)),
    p("mov_prores422hq", "ProRes 422 HQ (.mov)", Container::Mov, VideoCodec::ProRes(3)),
    p("mov_prores4444", "ProRes 4444 with alpha (.mov)", Container::Mov, VideoCodec::ProRes(4)),
    p("mov_prores4444xq", "ProRes 4444 XQ with alpha (.mov)", Container::Mov, VideoCodec::ProRes(5)),
    p("mov_dnxhr_lb", "DNxHR LB (.mov)", Container::Mov, VideoCodec::DnxHr(1)),
    p("mov_dnxhr_sq", "DNxHR SQ (.mov)", Container::Mov, VideoCodec::DnxHr(2)),
    p("mov_dnxhr_hq", "DNxHR HQ (.mov)", Container::Mov, VideoCodec::DnxHr(3)),
    p("mov_dnxhr_hqx", "DNxHR HQX 10-bit (.mov)", Container::Mov, VideoCodec::DnxHr(4)),
    p("mov_dnxhr_444", "DNxHR 444 10-bit (.mov)", Container::Mov, VideoCodec::DnxHr(5)),
    p("mxf_dnxhr_lb", "DNxHR LB (.mxf)", Container::Mxf, VideoCodec::DnxHr(1)),
    p("mxf_dnxhr_sq", "DNxHR SQ (.mxf)", Container::Mxf, VideoCodec::DnxHr(2)),
    p("mxf_dnxhr_hq", "DNxHR HQ (.mxf)", Container::Mxf, VideoCodec::DnxHr(3)),
    p("mxf_dnxhr_hqx", "DNxHR HQX 10-bit (.mxf)", Container::Mxf, VideoCodec::DnxHr(4)),
    p("mxf_dnxhr_444", "DNxHR 444 10-bit (.mxf)", Container::Mxf, VideoCodec::DnxHr(5)),
    p("mp4_h264", "H.264 for review (.mp4)", Container::Mp4, VideoCodec::H264),
];

/// The preset of a Write format name, if it is a video one.
pub fn preset(name: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.name == name)
}

/// Colour primaries a file declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Primaries {
    #[default]
    Unspecified,
    Bt709,
    Bt2020,
    /// Display P3 (D65 white).
    P3D65,
    /// DCI-P3 (DCI white).
    P3Dci,
}

/// Transfer characteristic a file declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Transfer {
    #[default]
    Unspecified,
    /// Rec.709 (also what Rec.1886 displays are tagged with).
    Bt709,
    Srgb,
    Gamma22,
    Linear,
    /// SMPTE ST 2084 (PQ).
    Pq,
    /// ARIB STD-B67 (HLG).
    Hlg,
}

/// YCbCr matrix of the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Matrix {
    #[default]
    Bt709,
    Bt2020,
    Bt601,
}

/// What a file says about its colour: primaries, transfer, YCbCr matrix and range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ColorTags {
    pub primaries: Primaries,
    pub transfer: Transfer,
    pub matrix: Matrix,
    /// Full range (0-1023 in 10 bits) instead of video range (64-940). ProRes, DNxHR and
    /// review H.264 are video range.
    pub full_range: bool,
}

impl ColorTags {
    /// Rec.709 primaries, transfer and matrix, video range.
    pub fn rec709() -> ColorTags {
        ColorTags { primaries: Primaries::Bt709, transfer: Transfer::Bt709, matrix: Matrix::Bt709, full_range: false }
    }

    fn ff_primaries(&self) -> ff::color::Primaries {
        use ff::color::Primaries as P;
        match self.primaries {
            Primaries::Unspecified => P::Unspecified,
            Primaries::Bt709 => P::BT709,
            Primaries::Bt2020 => P::BT2020,
            Primaries::P3D65 => P::SMPTE432,
            Primaries::P3Dci => P::SMPTE431,
        }
    }

    fn ff_transfer(&self) -> ff::color::TransferCharacteristic {
        use ff::color::TransferCharacteristic as T;
        match self.transfer {
            Transfer::Unspecified => T::Unspecified,
            Transfer::Bt709 => T::BT709,
            Transfer::Srgb => T::IEC61966_2_1,
            Transfer::Gamma22 => T::GAMMA22,
            Transfer::Linear => T::Linear,
            Transfer::Pq => T::SMPTE2084,
            Transfer::Hlg => T::ARIB_STD_B67,
        }
    }

    fn ff_space(&self) -> ff::color::Space {
        match self.matrix {
            Matrix::Bt709 => ff::color::Space::BT709,
            Matrix::Bt2020 => ff::color::Space::BT2020NCL,
            Matrix::Bt601 => ff::color::Space::SMPTE170M,
        }
    }

    fn ff_range(&self) -> ff::color::Range {
        if self.full_range {
            ff::color::Range::JPEG
        } else {
            ff::color::Range::MPEG
        }
    }

    /// (Kr, Kb) of the matrix.
    fn kr_kb(&self) -> (f32, f32) {
        match self.matrix {
            Matrix::Bt709 => (0.2126, 0.0722),
            Matrix::Bt2020 => (0.2627, 0.0593),
            Matrix::Bt601 => (0.299, 0.114),
        }
    }
}

/// What a video file is made of besides its frames.
#[derive(Clone, Debug)]
pub struct WriterSettings {
    pub width: u32,
    pub height: u32,
    /// Frame rate as an exact fraction: (24000, 1001) for 23.976, (25, 1)…
    pub fps: (i32, i32),
    /// Start time code "HH:MM:SS:FF" (";" before the frames for drop frame).
    pub timecode: Option<String>,
    pub color: ColorTags,
    /// Container metadata (title, comment…).
    pub metadata: Vec<(String, String)>,
    /// Application written as the stream's encoder name ("Gear Comp 0.1.0"); the FFmpeg encoder is added.
    pub encoder_tag: String,
}

impl Default for WriterSettings {
    fn default() -> Self {
        WriterSettings { width: 0, height: 0, fps: (24, 1), timecode: None, color: ColorTags::rec709(), metadata: Vec::new(), encoder_tag: "Gear Comp".into() }
    }
}

/// H.264 encoders tried in order (those this FFmpeg build has): the hardware ones (NVIDIA,
/// Apple, AMD, Intel), Windows Media Foundation, then OpenH264 (software, everywhere), and
/// last libx264 when the FFmpeg is a GPL build (Homebrew's: a Mac without VideoToolbox, such as
/// a virtual machine, has no other). `GEAR_COMP_H264_ENCODER` (names separated by commas) replaces
/// the list. The LGPL FFmpeg shipped with Gear Comp has no libx264; encoders that need hardware
/// frames (VAAPI, Vulkan, D3D12) are not used.
pub fn h264_encoders() -> Vec<String> {
    const ORDER: [&str; 7] = ["h264_nvenc", "h264_videotoolbox", "h264_amf", "h264_qsv", "h264_mf", "libopenh264", "libx264"];
    if init().is_err() {
        return Vec::new();
    }
    let want: Vec<String> = match std::env::var("GEAR_COMP_H264_ENCODER") {
        Ok(v) if !v.trim().is_empty() => v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
        _ => ORDER.iter().map(|s| s.to_string()).collect(),
    };
    want.into_iter().filter(|n| ff::encoder::find_by_name(n).is_some()).collect()
}

/// Can this machine write the preset? Err: why not (encoder missing from the FFmpeg build).
pub fn preset_available(preset: &Preset) -> Result<()> {
    init()?;
    match preset.codec {
        VideoCodec::ProRes(_) => ff::encoder::find_by_name("prores_ks").map(|_| ()).ok_or_else(|| anyhow!("this FFmpeg has no ProRes encoder (prores_ks)")),
        VideoCodec::DnxHr(_) => ff::encoder::find_by_name("dnxhd").map(|_| ()).ok_or_else(|| anyhow!("this FFmpeg has no DNxHR encoder (dnxhd)")),
        VideoCodec::H264 => {
            if h264_encoders().is_empty() {
                bail!("no H.264 encoder in this FFmpeg (tried NVENC, VideoToolbox, AMF, Quick Sync, Media Foundation, OpenH264, x264)")
            }
            Ok(())
        }
    }
}

/// Time code "HH:MM:SS:FF" of `frame` counted from 0 at `fps` (non drop frame; nominal rate
/// rounded: 30 frames a second for 29.97).
pub fn timecode_from_frame(frame: i64, fps: (i32, i32)) -> String {
    let rate = if fps.1 > 0 { (fps.0 as f64 / fps.1 as f64).round().max(1.0) as i64 } else { 24 };
    let f = frame.max(0);
    let (ff_, s) = (f % rate, f / rate);
    format!("{:02}:{:02}:{:02}:{:02}", (s / 3600) % 24, (s / 60) % 60, s % 60, ff_)
}

/// Temporary name of a video being written: `<name>.tmp-<process id>.<ext>` beside it (the
/// extension stays last so the file is recognisable).
pub fn temp_video_path(out: &Path) -> PathBuf {
    let stem = out.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let name = match out.extension() {
        Some(e) => format!("{stem}.tmp-{}.{}", std::process::id(), e.to_string_lossy()),
        None => format!("{stem}.tmp-{}", std::process::id()),
    };
    out.with_file_name(name)
}

/// Planar layout of the frames the encoder takes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    /// One plane per component: chroma subsampled by 2^sx horizontally, 2^sy vertically;
    /// `bits` 8 (one byte) or 10 (two bytes, little endian); optional alpha plane (full range).
    Planar { sx: u32, sy: u32, bits: u32, alpha: bool },
    /// 8-bit luma plane, then Cb Cr interleaved at 4:2:0 (Quick Sync).
    Nv12,
}

fn layout_of(pix: ff::format::Pixel) -> Option<Layout> {
    use ff::format::Pixel as P;
    Some(match pix {
        P::YUV422P10LE => Layout::Planar { sx: 1, sy: 0, bits: 10, alpha: false },
        P::YUV444P10LE => Layout::Planar { sx: 0, sy: 0, bits: 10, alpha: false },
        P::YUVA444P10LE => Layout::Planar { sx: 0, sy: 0, bits: 10, alpha: true },
        P::YUV422P => Layout::Planar { sx: 1, sy: 0, bits: 8, alpha: false },
        P::YUV420P => Layout::Planar { sx: 1, sy: 1, bits: 8, alpha: false },
        P::NV12 => Layout::Nv12,
        _ => return None,
    })
}

/// rgba → Y'CbCr for one frame: clamps to 0..1, applies the matrix, quantises to the range.
#[derive(Clone, Copy)]
struct Quant {
    kr: f32,
    kb: f32,
    kg: f32,
    full: bool,
}

impl Quant {
    /// Y' (0..1), Cb, Cr (-0.5..0.5) of a pixel.
    #[inline]
    fn ycc(&self, p: &[f32]) -> [f32; 3] {
        let c = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        let (r, g, b) = (c(p[0]), c(p[1]), c(p[2]));
        let y = self.kr * r + self.kg * g + self.kb * b;
        [y, (b - y) / (2.0 * (1.0 - self.kb)), (r - y) / (2.0 * (1.0 - self.kr))]
    }

    /// Code value of luma (`chroma` false) or chroma at `bits`.
    #[inline]
    fn code(&self, v: f32, chroma: bool, bits: u32) -> u16 {
        let max = ((1u32 << bits) - 1) as f32;
        let m = (1u32 << (bits - 8)) as f32;
        let x = match (self.full, chroma) {
            (true, false) => v * max,
            (true, true) => 128.0 * m + v * max,
            (false, false) => 16.0 * m + 219.0 * m * v,
            (false, true) => 128.0 * m + 224.0 * m * v,
        };
        // video range: the codes reserved for synchronisation (0-3 and 1020-1023 in 10 bits) are not used
        let (lo, hi) = if self.full { (0.0, max) } else { (m, max - m) };
        x.round().clamp(lo, hi) as u16
    }
}

#[inline]
fn put(row: &mut [u8], x: usize, v: u16, wide: bool) {
    if wide {
        row[2 * x..2 * x + 2].copy_from_slice(&v.to_le_bytes());
    } else {
        row[x] = v as u8;
    }
}

/// Chroma (Cb, Cr) at chroma column `k` of image row `y`: [1 2 1] / 4 around pixel k·2^sx
/// (co-sited, as ProRes, DNxHR and H.264 site 4:2:2 / 4:2:0 chroma), or the pixel itself.
#[inline]
fn chroma_at(q: &Quant, rgba: &[f32], w: usize, y: usize, k: usize, sx: u32) -> [f32; 2] {
    let px = |x: usize| {
        let i = (y * w + x) * 4;
        let v = q.ycc(&rgba[i..i + 4]);
        [v[1], v[2]]
    };
    if sx == 0 {
        return px(k);
    }
    let x = k << sx;
    let c = px(x.min(w - 1));
    let l = px(x.saturating_sub(1));
    let r = px((x + 1).min(w - 1));
    [(l[0] + 2.0 * c[0] + r[0]) * 0.25, (l[1] + 2.0 * c[1] + r[1]) * 0.25]
}

/// Fills the encoder frame from interleaved rgba (rows from the top).
fn fill_frame(frame: &mut ff::frame::Video, layout: Layout, q: Quant, rgba: &[f32], w: usize, h: usize) {
    let (bits, sx, sy, alpha) = match layout {
        Layout::Planar { sx, sy, bits, alpha } => (bits, sx, sy, alpha),
        Layout::Nv12 => (8, 1, 1, false),
    };
    let wide = bits > 8;
    let cw = (w + (1 << sx) - 1) >> sx;
    let ch = (h + (1 << sy) - 1) >> sy;
    // luma
    let stride = frame.stride(0);
    frame.data_mut(0).par_chunks_mut(stride).take(h).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let i = (y * w + x) * 4;
            put(row, x, q.code(q.ycc(&rgba[i..i + 4])[0], false, bits), wide);
        }
    });
    // chroma of chroma row j: the rows it covers averaged (4:2:0: halfway between two rows)
    let chroma_row = |j: usize, k: usize| -> [f32; 2] {
        let a = chroma_at(&q, rgba, w, (j << sy).min(h - 1), k, sx);
        if sy == 0 {
            return a;
        }
        let b = chroma_at(&q, rgba, w, ((j << sy) + 1).min(h - 1), k, sx);
        [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
    };
    if layout == Layout::Nv12 {
        let stride = frame.stride(1);
        frame.data_mut(1).par_chunks_mut(stride).take(ch).enumerate().for_each(|(j, row)| {
            for k in 0..cw {
                let c = chroma_row(j, k);
                row[2 * k] = q.code(c[0], true, 8) as u8;
                row[2 * k + 1] = q.code(c[1], true, 8) as u8;
            }
        });
        return;
    }
    for plane in [1usize, 2] {
        let stride = frame.stride(plane);
        frame.data_mut(plane).par_chunks_mut(stride).take(ch).enumerate().for_each(|(j, row)| {
            for k in 0..cw {
                put(row, k, q.code(chroma_row(j, k)[plane - 1], true, bits), wide);
            }
        });
    }
    if alpha {
        let stride = frame.stride(3);
        let max = ((1u32 << bits) - 1) as f32;
        frame.data_mut(3).par_chunks_mut(stride).take(h).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let a = rgba[(y * w + x) * 4 + 3];
                let a = if a.is_finite() { a.clamp(0.0, 1.0) } else { 0.0 };
                put(row, x, (a * max).round() as u16, wide);
            }
        });
    }
}

struct Inner {
    soundtrack: Option<crate::soundtrack::Soundtrack>,
    octx: ff::format::context::Output,
    encoder: ff::encoder::video::Encoder,
    frame: ff::frame::Video,
    stream: usize,
    enc_tb: ff::Rational,
    st_tb: ff::Rational,
}

impl Inner {
    /// Packets the encoder has ready, into the file.
    fn drain(&mut self) -> Result<()> {
        loop {
            let mut pkt = ff::Packet::empty();
            match self.encoder.receive_packet(&mut pkt) {
                Ok(()) => {
                    pkt.set_stream(self.stream);
                    pkt.rescale_ts(self.enc_tb, self.st_tb);
                    pkt.write_interleaved(&mut self.octx).map_err(|e| anyhow!("writing a packet: {e}"))?;
                }
                Err(ff::Error::Eof) => return Ok(()),
                Err(ff::Error::Other { errno }) if errno == ff::util::error::EAGAIN => return Ok(()),
                Err(e) => bail!("encoding: {e}"),
            }
        }
    }
}

/// A video file being written (see the module's comment).
pub struct VideoWriter {
    inner: Option<Inner>,
    path: PathBuf,
    tmp: PathBuf,
    encoder_name: String,
    layout: Layout,
    quant: Quant,
    width: u32,
    height: u32,
    frames: i64,
}

// The FFmpeg contexts are only touched by the writer's owner, one call at a time.
unsafe impl Send for VideoWriter {}

impl VideoWriter {
    /// Opens `path` for `preset`. H.264 tries `h264_encoders` in order until one opens.
    pub fn open(path: &Path, preset: &Preset, s: &WriterSettings) -> Result<VideoWriter> {
        Self::open_using(path, preset, s, None)
    }

    /// `open` with the FFmpeg encoder chosen (H.264: "h264_mf", "libopenh264"…); None: the usual one.
    pub fn open_using(path: &Path, preset: &Preset, s: &WriterSettings, encoder: Option<&str>) -> Result<VideoWriter> {
        Self::open_impl(path, preset, s, encoder, None, ReviewH264::default())
    }

    /// Interleave a 48 kHz stereo PCM16 or PCM24 WAV, exactly as long as the frame range.
    /// MOV keeps PCM, MP4 uses AAC. A count mismatch never publishes a partial movie.
    pub fn open_with_soundtrack(path: &Path, preset: &Preset, s: &WriterSettings, wav: &Path, frames: u32) -> Result<VideoWriter> {
        Self::open_review(path, preset, s, wav, frames, None)
    }

    /// Like `open_with_soundtrack`, with an optional H.264 video target in decimal kbit/s.
    /// The encoder chooses the actual rate. Audio settings are unchanged.
    pub fn open_review(path: &Path, preset: &Preset, s: &WriterSettings, wav: &Path, frames: u32, h264_kbps: Option<u32>) -> Result<VideoWriter> {
        Self::open_review_with(path, preset, s, wav, frames, ReviewH264 { kbps: h264_kbps, mf_quality: None })
    }

    /// Request the Windows Media Foundation archive quality mode or a bit rate.
    /// A named quality request must fail if that encoder cannot be opened.
    pub fn open_review_with(path: &Path, preset: &Preset, s: &WriterSettings, wav: &Path, frames: u32, h264: ReviewH264) -> Result<VideoWriter> {
        Self::open_review_job(path, preset, s, Some((wav, frames)), h264)
    }

    /// Use the same review encoder and quality options for pictures with or without a mix.
    /// A mix includes its expected picture count. None writes only the video track.
    pub fn open_review_job(path: &Path, preset: &Preset, s: &WriterSettings, mix: Option<(&Path, u32)>, h264: ReviewH264) -> Result<VideoWriter> {
        preset.check_review_h264(h264)?;
        let encoder = h264.mf_quality.map(|_| "h264_mf");
        Self::open_impl(path, preset, s, encoder, mix, h264)
    }

    fn open_impl(
        path: &Path,
        preset: &Preset,
        s: &WriterSettings,
        encoder: Option<&str>,
        mix: Option<(&Path, u32)>,
        h264: ReviewH264,
    ) -> Result<VideoWriter> {
        init()?;
        if s.width == 0 || s.height == 0 {
            bail!("video: empty image ({}x{})", s.width, s.height);
        }
        if s.fps.0 <= 0 || s.fps.1 <= 0 {
            bail!("video: frame rate {}/{} is not valid", s.fps.0, s.fps.1);
        }
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let tmp = temp_video_path(path);
        let names: Vec<String> = match (encoder, preset.codec) {
            (Some(e), _) => vec![e.to_string()],
            (None, VideoCodec::ProRes(_)) => vec!["prores_ks".into()],
            (None, VideoCodec::DnxHr(_)) => vec!["dnxhd".into()],
            (None, VideoCodec::H264) => h264_encoders(),
        };
        if names.is_empty() {
            preset_available(preset)?;
        }
        let mut errors = Vec::new();
        for name in &names {
            match open_with(&tmp, preset, s, name, mix, h264) {
                Ok((inner, layout)) => {
                    let (kr, kb) = s.color.kr_kb();
                    let quant = Quant { kr, kb, kg: 1.0 - kr - kb, full: s.color.full_range };
                    return Ok(VideoWriter { inner: Some(inner), path: path.to_path_buf(), tmp, encoder_name: name.clone(), layout, quant, width: s.width, height: s.height, frames: 0 });
                }
                Err(e) => {
                    errors.push(format!("{name}: {e:#}"));
                    let _ = std::fs::remove_file(&tmp);
                }
            }
        }
        Err(anyhow!("{}: cannot open the {} encoder ({})", path.display(), preset.label, errors.join("; ")))
    }

    /// The FFmpeg encoder in use ("prores_ks", "h264_nvenc"…).
    pub fn encoder_name(&self) -> &str {
        &self.encoder_name
    }

    /// Final path of the file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Frames written so far.
    pub fn frames(&self) -> i64 {
        self.frames
    }

    /// Appends one frame: interleaved rgba float, rows from the top, display-referred (0..1;
    /// clamped). Alpha is used only by presets that carry it, as straight alpha.
    pub fn push_frame(&mut self, rgba: &[f32]) -> Result<()> {
        self.push_frame_with_intra_request(rgba, false)
    }

    /// Append a frame, optionally asking the encoder to code this picture independently.
    /// Useful at a cut or at the end of a fade. Some hardware encoders can ignore requests.
    pub fn push_frame_with_intra_request(&mut self, rgba: &[f32], intra: bool) -> Result<()> {
        let (w, h) = (self.width as usize, self.height as usize);
        if rgba.len() != w * h * 4 {
            bail!("video: frame of {} values, {}x{} rgba expected (the image size changed during the render?)", rgba.len(), w, h);
        }
        let (layout, quant, pts) = (self.layout, self.quant, self.frames);
        let inner = self.inner.as_mut().ok_or_else(|| anyhow!("video already finished"))?;
        // the encoder may still hold the previous frame's buffer: a new one if so
        if unsafe { ffi::av_frame_make_writable(inner.frame.as_mut_ptr()) } < 0 {
            bail!("video: frame allocation failed");
        }
        fill_frame(&mut inner.frame, layout, quant, rgba, w, h);
        inner.frame.set_pts(Some(pts));
        // The frame is reused. Clear a previous picture's request on ordinary frames.
        inner.frame.set_kind(if intra { ff::picture::Type::I } else { ff::picture::Type::None });
        inner.encoder.send_frame(&inner.frame).map_err(|e| anyhow!("encoding frame {}: {e}", pts + 1))?;
        inner.drain()?;
        if let Some(track) = &mut inner.soundtrack {
            track.through(&mut inner.octx, self.frames + 1)?;
        }
        self.frames += 1;
        Ok(())
    }

    /// Ends the file (encoder flushed, index written) and gives it its final name.
    pub fn finish(mut self) -> Result<PathBuf> {
        let mut inner = self.inner.take().ok_or_else(|| anyhow!("video already finished"))?;
        if self.frames == 0 {
            drop(inner);
            let _ = std::fs::remove_file(&self.tmp);
            bail!("{}: no frame was written", self.path.display());
        }
        let r = (|| -> Result<()> {
            inner.encoder.send_eof().map_err(|e| anyhow!("encoding: {e}"))?;
            inner.drain()?;
            if let Some(track) = &mut inner.soundtrack {
                track.finish(&mut inner.octx, self.frames)?;
            }
            inner.octx.write_trailer().map_err(|e| anyhow!("writing the end of {}: {e}", self.tmp.display()))?;
            Ok(())
        })();
        // the file is closed before it is renamed
        drop(inner);
        let r = r.and_then(|_| {
            adam_core::platform::rename_replacing(&self.tmp, &self.path)
                .with_context(|| format!("renaming {} to {} (is the old clip open in a player or a Read?)", self.tmp.display(), self.path.display()))
        });
        if r.is_err() {
            let _ = std::fs::remove_file(&self.tmp);
        }
        r.map(|_| self.path.clone())
    }
}

impl Drop for VideoWriter {
    /// Not finished (render cancelled or failed): the temporary file goes.
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            drop(inner);
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// Use a common movie clock for whole pictures and 48 kHz samples. The default
/// millisecond edit list can cut the tail by a fraction of a frame.
pub(crate) fn mp4_header(rate_num: i32) -> ff::Dictionary<'static> {
    let factor = ff::Rational(rate_num, 48_000).reduce().numerator();
    let scale = factor.checked_mul(48_000).unwrap_or(48_000);
    dict(&[("movflags", "+write_colr+faststart".into()), ("movie_timescale", scale.to_string())])
}

fn dict(pairs: &[(&str, String)]) -> ff::Dictionary<'static> {
    let mut d = ff::Dictionary::new();
    for (k, v) in pairs {
        d.set(k, v);
    }
    d
}

// About 0.2 bit per pixel by default (10 Mb/s at 1080p24).
fn h264_target(s: &WriterSettings, h264_kbps: Option<u32>) -> usize {
    match h264_kbps {
        Some(k) => k as usize * 1000,
        None => (s.width as f64 * s.height as f64 * s.fps.0 as f64 / s.fps.1 as f64 * 0.2).max(1e6) as usize,
    }
}

/// Opens the muxer and the encoder `name` on `tmp`, header written.
fn open_with(tmp: &Path, preset: &Preset, s: &WriterSettings, name: &str, mix: Option<(&Path, u32)>, h264: ReviewH264) -> Result<(Inner, Layout)> {
    let codec = ff::encoder::find_by_name(name).ok_or_else(|| anyhow!("not in this FFmpeg build"))?;
    let pix = match preset.codec {
        VideoCodec::ProRes(4 | 5) => ff::format::Pixel::YUVA444P10LE,
        VideoCodec::ProRes(_) => ff::format::Pixel::YUV422P10LE,
        VideoCodec::DnxHr(4) => ff::format::Pixel::YUV422P10LE,
        VideoCodec::DnxHr(5) => ff::format::Pixel::YUV444P10LE,
        VideoCodec::DnxHr(_) => ff::format::Pixel::YUV422P,
        VideoCodec::H264 => {
            let formats: Vec<ff::format::Pixel> = codec.video().ok().and_then(|v| v.formats()).map(|f| f.collect()).unwrap_or_default();
            if formats.is_empty() || formats.contains(&ff::format::Pixel::YUV420P) {
                ff::format::Pixel::YUV420P
            } else if formats.contains(&ff::format::Pixel::NV12) {
                ff::format::Pixel::NV12
            } else {
                bail!("takes neither yuv420p nor nv12 frames")
            }
        }
    };
    let layout = layout_of(pix).ok_or_else(|| anyhow!("pixel format {pix:?} not handled"))?;
    if matches!(layout, Layout::Planar { sy: 1, .. } | Layout::Nv12) && (s.width % 2 != 0 || s.height % 2 != 0) {
        bail!("H.264 needs an even width and height ({}x{}): crop or reformat by one pixel", s.width, s.height);
    }
    // ProRes 4:2:2 (Proxy to HQ): FFmpeg's encoder spoils the last columns of an odd width (a green
    // edge at 33, 257, 1921 pixels: width 16k + 1), and its other ProRes encoder refuses one
    if matches!((preset.codec, layout), (VideoCodec::ProRes(_), Layout::Planar { sx: 1, .. })) && s.width % 2 != 0 {
        bail!("ProRes 422 needs an even width ({}x{}): crop or reformat by one pixel, or write ProRes 4444", s.width, s.height);
    }
    if matches!(preset.codec, VideoCodec::DnxHr(_)) && (s.width < 256 || s.height < 120) {
        bail!("DNxHR needs an image of at least 256x120 ({}x{})", s.width, s.height);
    }
    let fps = ff::Rational::new(s.fps.0, s.fps.1);
    let enc_tb = ff::Rational::new(s.fps.1, s.fps.0);
    let mut octx = preset.container.open_output(tmp).map_err(|e| anyhow!("creating {}: {e}", tmp.display()))?;
    let global = octx.format().flags().contains(ff::format::Flags::GLOBAL_HEADER);

    let mut enc = ff::codec::context::Context::new_with_codec(codec).encoder().video()?;
    enc.set_width(s.width);
    enc.set_height(s.height);
    enc.set_format(pix);
    enc.set_time_base(enc_tb);
    enc.set_frame_rate(Some(fps));
    enc.set_aspect_ratio(ff::Rational::new(1, 1));
    enc.set_colorspace(s.color.ff_space());
    enc.set_color_range(s.color.ff_range());
    enc.set_color_primaries(s.color.ff_primaries());
    enc.set_color_transfer_characteristic(s.color.ff_transfer());
    if global {
        enc.set_flags(ff::codec::Flags::GLOBAL_HEADER);
    }
    enc.set_threading(ff::threading::Config { kind: ff::threading::Type::Frame, count: 0 });
    let mut opts: Vec<(&str, String)> = Vec::new();
    match preset.codec {
        VideoCodec::ProRes(p) => {
            if p == 5 {
                opts.push(("profile", "4444xq".into()));
                // Choose the encoder's default matrix explicitly. Its automatic
                // XQ choice can give the same pictures as ordinary 4444.
                opts.push(("quant_mat", "default".into()));
            } else {
                opts.push(("profile", ["proxy", "lt", "standard", "hq", "4444"][p.min(4) as usize].into()));
            }
            // the vendor most ProRes readers and QC tools expect in the frame header
            opts.push(("vendor", "apl0".into()));
        }
        VideoCodec::DnxHr(p) => opts.push(("profile", ["dnxhd", "dnxhr_lb", "dnxhr_sq", "dnxhr_hq", "dnxhr_hqx", "dnxhr_444"][p.min(5) as usize].into())),
        VideoCodec::H264 => {
            let rate = h264_target(s, h264.kbps);
            enc.set_bit_rate(rate);
            enc.set_max_bit_rate(rate * 2);
            enc.set_gop((s.fps.0 as f64 / s.fps.1 as f64).round().max(1.0) as u32);
            match name {
                "h264_mf" => {
                    if let Some(q) = h264.mf_quality {
                        opts.push(("rate_control", "quality".into()));
                        opts.push(("quality", q.to_string()));
                        opts.push(("scenario", "archive".into()));
                    }
                }
                "h264_nvenc" => {
                    opts.push(("preset", "p5".into()));
                    opts.push(("tune", "hq".into()));
                    opts.push(("profile", "high".into()));
                    // a requested intra picture is an IDR: a plain I is not a seek point
                    opts.push(("forced-idr", "1".into()));
                }
                "h264_videotoolbox" => opts.push(("profile", "high".into())),
                "libopenh264" => opts.push(("profile", "high".into())),
                "libx264" => {
                    opts.push(("preset", "medium".into()));
                    opts.push(("profile", "high".into()));
                }
                _ => {}
            }
        }
    }
    let encoder = enc.open_as_with(codec, dict(&opts)).map_err(|e| anyhow!("opening the encoder: {e}"))?;

    let stream = {
        let mut st = octx.add_stream(codec).map_err(|e| anyhow!("adding the stream: {e}"))?;
        st.set_time_base(enc_tb);
        st.set_avg_frame_rate(fps);
        st.set_rate(fps);
        let r = unsafe { ffi::avcodec_parameters_from_context((*st.as_mut_ptr()).codecpar, encoder.as_ptr()) };
        if r < 0 {
            bail!("stream parameters: {}", ff::Error::from(r));
        }
        let tag = format!("{} {name}", s.encoder_tag.trim());
        st.set_metadata(dict(&[("encoder", tag.chars().take(31).collect())]));
        st.index()
    };
    let mut meta: Vec<(&str, String)> = s.metadata.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    if let Some(tc) = s.timecode.as_ref().filter(|t| !t.is_empty()) {
        meta.push(("timecode", tc.clone()));
    }
    octx.set_metadata(dict(&meta));
    // colour atom in QuickTime / MP4; MP4 index at the start (plays while it downloads)
    let header = match preset.container {
        Container::Mov => dict(&[("movflags", "+write_colr".into())]),
        Container::Mp4 => mp4_header(s.fps.0),
        Container::Mxf => dict(&[]),
    };
    let soundtrack = mix.map(|(wav, frames)| crate::soundtrack::Soundtrack::open(&mut octx, preset.container, wav, frames, s.fps)).transpose()?;
    octx.write_header_with(header).map_err(|e| anyhow!("writing the header: {e}"))?;
    let st_tb = octx.stream(stream).map(|s| s.time_base()).unwrap_or(enc_tb);

    let mut frame = ff::frame::Video::new(pix, s.width, s.height);
    unsafe {
        let f = frame.as_mut_ptr();
        (*f).color_range = s.color.ff_range().into();
        (*f).colorspace = s.color.ff_space().into();
        (*f).color_primaries = s.color.ff_primaries().into();
        (*f).color_trc = s.color.ff_transfer().into();
    }
    Ok((Inner { soundtrack, octx, encoder, frame, stream, enc_tb, st_tb }, layout))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h264_rate_is_per_output_and_preserves_the_default() {
        let hd = WriterSettings { width: 1920, height: 1080, ..Default::default() };
        assert_eq!(h264_target(&hd, None), 9_953_280);
        assert_eq!(h264_target(&hd, Some(40_000)), 40_000_000);
        let proxy = WriterSettings { width: 320, height: 180, ..Default::default() };
        assert_eq!(h264_target(&proxy, None), 1_000_000);
        assert_eq!(h264_target(&proxy, Some(512)), 512_000);
        assert!(h264_target(&hd, Some(MAX_H264_KBPS)) * 2 <= i32::MAX as usize);
    }

    /// A moving gradient (and, for alpha, a ramp of transparency), display-referred 0..1.
    fn gradient(w: u32, h: u32, t: u32) -> Vec<f32> {
        (0..w * h)
            .flat_map(|i| {
                let (x, y) = ((i % w) as f32 / w as f32, (i / w) as f32 / h as f32);
                let r = (x + t as f32 * 0.03).fract();
                [r, y, 0.25 + 0.5 * x * y, 0.2 + 0.8 * x]
            })
            .collect()
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("adam_video_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Writes 10 frames of a moving gradient with `preset` (and `encoder` if given), reads them
    /// back with Gear Comp's reader and checks frame count, size, exact frame rate, colour tags,
    /// time code, alpha and colours within the codec's error. Returns the encoder used and the
    /// worst mean colour error.
    fn round_trip(dir: &Path, preset: &Preset, encoder: Option<&str>) -> Result<(String, f32)> {
        let (w, h) = (256u32, 144u32);
        let path = dir.join(format!("clip_{}_{}.{}", preset.name, encoder.unwrap_or("default"), preset.container.ext()));
        let s = WriterSettings { width: w, height: h, fps: (24000, 1001), timecode: Some("01:00:10:05".into()), encoder_tag: "Gear Comp test".into(), ..Default::default() };
        let mut wr = VideoWriter::open_using(&path, preset, &s, encoder)?;
        let used = wr.encoder_name().to_string();
        for t in 0..10 {
            wr.push_frame(&gradient(w, h, t))?;
        }
        assert!(temp_video_path(&path).exists());
        assert_eq!(wr.finish()?, path);
        let name = format!("{} ({used})", preset.name);
        assert!(!temp_video_path(&path).exists(), "{name}: temporary file left");
        let info = crate::Reader::open(&path)?.info().clone();
        assert_eq!((info.width, info.height, info.frames), (w, h, 10), "{name}");
        assert!((info.fps - 24000.0 / 1001.0).abs() < 1e-6, "{name}: fps {}", info.fps);
        assert_eq!(info.has_alpha, preset.has_alpha(), "{name}");
        assert_eq!(info.matrix, "BT709", "{name}");
        // (MXF stores no range for DNxHR 444: read as video range, the default)
        assert!(info.range == "MPEG" || (info.range == "Unspecified" && preset.container == Container::Mxf), "{name}: range {}", info.range);
        assert_eq!(info.timecode.as_deref(), Some("01:00:10:05"), "{name}");
        // colours: mean error over frames 1, 5 and 10 (the wrap-around edge of the moving
        // gradient, a hard step, left out); alpha exact to its quantisation
        let mean_tol = match preset.codec {
            VideoCodec::ProRes(0) | VideoCodec::DnxHr(1) => 0.012,
            VideoCodec::H264 => 0.02,
            _ => 0.006,
        };
        let mut reader = crate::Reader::open(&path)?;
        let mut worst_mean = 0f32;
        for t in [0u32, 4, 9] {
            let f = reader.frame(t as i32 + 1)?.to_rgba();
            let want = gradient(w, h, t);
            let kept: Vec<f32> = f.chunks(4).zip(want.chunks(4)).filter(|(_, b)| b[0] > 0.04 && b[0] < 0.96).map(|(a, b)| (0..3).map(|c| (a[c] - b[c]).abs()).sum::<f32>() / 3.0).collect();
            let mean = kept.iter().sum::<f32>() / kept.len() as f32;
            assert!(mean < mean_tol, "{name} frame {}: mean error {mean}", t + 1);
            worst_mean = worst_mean.max(mean);
            if preset.has_alpha() {
                let worst = f.chunks(4).zip(want.chunks(4)).map(|(a, b)| (a[3] - b[3]).abs()).fold(0f32, f32::max);
                // 10-bit codes, stored by ProRes at its own alpha depth
                assert!(worst <= 1.0 / 1023.0, "{name}: alpha error {worst}");
            } else {
                assert!(f.chunks(4).all(|p| p[3] == 1.0), "{name}: alpha");
            }
        }
        eprintln!("{name}: {} bytes, mean colour error {worst_mean:.5}", std::fs::metadata(&path)?.len());
        Ok((used, worst_mean))
    }

    /// Every preset this FFmpeg can write, then every H.264 encoder that opens on this machine.
    #[test]
    fn presets_round_trip() {
        if !crate::available() {
            eprintln!("FFmpeg DLLs missing: skipped");
            return;
        }
        let dir = temp_dir("presets");
        let mut tested = Vec::new();
        for preset in PRESETS.iter() {
            if let Err(e) = preset_available(preset) {
                eprintln!("{}: {e}: skipped", preset.name);
                continue;
            }
            round_trip(&dir, preset, None).unwrap_or_else(|e| panic!("{}: {e:#}", preset.name));
            tested.push(preset.name);
        }
        assert!(tested.contains(&"mov_prores422") && tested.contains(&"mxf_dnxhr_hq"), "{tested:?}");
        let h264 = preset("mp4_h264").unwrap();
        for enc in h264_encoders() {
            match round_trip(&dir, h264, Some(&enc)) {
                Ok(_) => {}
                // hardware encoders listed by the build but absent from this machine
                Err(e) if e.to_string().contains("cannot open") => eprintln!("{enc}: not usable here ({e:#})"),
                Err(e) => panic!("{enc}: {e:#}"),
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Three consecutive requests between GOP boundaries must all be seek points.
    #[test]
    #[ignore = "requires FFmpeg with h264_nvenc and a working NVIDIA encoder"]
    fn nvenc_intra_requests_are_key_packets() -> Result<()> {
        let dir = temp_dir("nvenc_idr");
        let path = dir.join("idr.mp4");
        let s = WriterSettings { width: 256, height: 144, fps: (24, 1), ..Default::default() };
        let mut wr = VideoWriter::open_using(&path, preset("mp4_h264").unwrap(), &s, Some("h264_nvenc"))?;
        for t in 0..20 {
            wr.push_frame_with_intra_request(&gradient(s.width, s.height, t), (7..=9).contains(&t))?;
        }
        wr.finish()?;

        // B pictures can change packet order. Check the MP4 sync samples by presentation time.
        let mut input = ff::format::input(&path)?;
        let mut keys = Vec::new();
        let mut count = 0;
        for (stream, mut packet) in input.packets() {
            count += 1;
            if packet.is_key() {
                packet.rescale_ts(stream.time_base(), ff::Rational(s.fps.1, s.fps.0));
                keys.push(packet.pts().expect("missing key picture timestamp"));
            }
        }
        drop(input);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(count, 20);
        for t in [0, 7, 8, 9] {
            assert!(keys.contains(&t), "frame {t} missing from key pictures {keys:?}");
        }
        assert!(keys.len() < count, "ordinary frames also forced to IDR");
        Ok(())
    }

    /// A writer dropped before `finish` (cancel, error) leaves nothing behind; a finished one
    /// replaces an older file of the same name.
    #[test]
    fn cancelled_leaves_nothing() {
        if !crate::available() {
            return;
        }
        let dir = temp_dir("cancel");
        let path = dir.join("c.mov");
        std::fs::write(&path, b"old").unwrap();
        let preset = preset("mov_prores_proxy").unwrap();
        let s = WriterSettings { width: 64, height: 32, fps: (25, 1), ..Default::default() };
        let mut wr = VideoWriter::open(&path, preset, &s).unwrap();
        wr.push_frame(&gradient(64, 32, 0)).unwrap();
        assert!(wr.push_frame(&[0.0; 16]).is_err(), "wrong size refused");
        drop(wr);
        assert!(!temp_video_path(&path).exists());
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        let wr = VideoWriter::open(&path, preset, &s).unwrap();
        assert!(wr.finish().is_err(), "no frame: an error, not an empty file");
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        let mut wr = VideoWriter::open(&path, preset, &s).unwrap();
        wr.push_frame(&gradient(64, 32, 0)).unwrap();
        wr.finish().unwrap();
        assert_eq!(crate::Reader::open(&path).map(|r| r.info().frames).ok(), Some(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn names_and_timecodes() {
        assert_eq!(temp_video_path(Path::new("X:/a/shot_v01.mov")), PathBuf::from(format!("X:/a/shot_v01.tmp-{}.mov", std::process::id())));
        assert_eq!(timecode_from_frame(1001, (24, 1)), "00:00:41:17");
        assert_eq!(timecode_from_frame(86400, (24000, 1001)), "01:00:00:00");
        assert_eq!(timecode_from_frame(25 * 3600 + 3, (25, 1)), "01:00:00:03");
        assert!(preset("mov_prores4444").unwrap().has_alpha());
        assert!(preset("mov_prores4444xq").unwrap().has_alpha());
        assert!(preset("exr16").is_none());
        let names: std::collections::HashSet<_> = PRESETS.iter().map(|p| p.name).collect();
        assert_eq!(names.len(), PRESETS.len());
        assert!(PRESETS.iter().all(|p| p.name.starts_with(p.container.ext())));
    }

    /// ProRes 4:2:2 at an odd width is refused before any file is made (FFmpeg's encoder wrote a
    /// broken last column: green at 33 pixels wide); an even width, and 4444 at an odd one, are
    /// written and read back whole, last column included.
    #[test]
    fn prores_422_odd_width_refused() {
        if !crate::available() {
            return;
        }
        let dir = temp_dir("odd");
        // smooth colours: an error at the edge is the codec's, not the chroma subsampling's
        let image = |w: u32, h: u32| -> Vec<f32> { (0..w * h).flat_map(|i| [0.3 + 0.2 * (i % w) as f32 / w as f32, 0.5, 0.45, 1.0]).collect() };
        for name in ["mov_prores_proxy", "mov_prores_lt", "mov_prores422", "mov_prores422hq"] {
            let path = dir.join(format!("{name}.mov"));
            let s = WriterSettings { width: 33, height: 16, fps: (25, 1), ..Default::default() };
            let e = VideoWriter::open(&path, preset(name).unwrap(), &s).err().unwrap_or_else(|| panic!("{name}: 33 pixels wide accepted"));
            assert!(format!("{e:#}").contains("even width"), "{name}: {e:#}");
            assert!(!path.exists() && !temp_video_path(&path).exists(), "{name}: file left");
        }
        for (name, w) in [("mov_prores422", 34u32), ("mov_prores4444", 33), ("mov_prores4444", 257), ("mov_prores4444xq", 257)] {
            let path = dir.join(format!("{name}_{w}.mov"));
            let s = WriterSettings { width: w, height: 16, fps: (25, 1), ..Default::default() };
            let mut wr = VideoWriter::open(&path, preset(name).unwrap(), &s).unwrap();
            let want = image(w, 16);
            wr.push_frame(&want).unwrap();
            wr.finish().unwrap();
            let got = crate::Reader::open(&path).unwrap().frame(1).unwrap().to_rgba();
            let worst = got.chunks(4).zip(want.chunks(4)).map(|(a, b)| (0..3).map(|c| (a[c] - b[c]).abs()).fold(0f32, f32::max)).fold(0f32, f32::max);
            assert!(worst < 0.03, "{name} {w} wide: worst error {worst}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
