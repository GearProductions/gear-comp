//! Check a completed review against its WAV, including films made from PNGs.
//! The picture track supplies the clock. Only the sound needs decoding.
use super::{mix, EncodedMix, RATE, TIME_BASE};
use crate::{take::mix::Meter as MixMeter, MixSummary};
use anyhow::{ensure, Context, Result};
use ff::format::{sample::Type, Sample};
use ffmpeg_next as ff;
use serde::Serialize;
use std::path::Path;

const AAC_FRAME: i64 = 1024;
const WINDOW: i64 = RATE as i64 / 2;

/// All lengths count stereo pairs. Padding is coded AAC tail, even when
/// the decoder has already removed it from decoded_samples.
#[derive(Serialize)]
pub struct AudioCheck {
    pub codec: &'static str,
    pub frames: u32,
    pub fps: [i32; 2],
    pub audio_hz: u32,
    pub wav_bits: u16,
    pub samples: i64,
    pub packets: i64,
    pub priming: i64,
    pub decoded_samples: i64,
    pub padding: i64,
    pub aac_packets_verified: bool,
    pub channels: [ChannelCheck; 2],
}

#[derive(Serialize)]
pub struct ChannelCheck {
    pub peak: f64,
    pub rms: f64,
    pub silent: bool,
    pub full_scale_samples: u64,
    pub error_rms: f64,
    pub within_tolerance: bool,
    pub correlation: Option<f64>,
}

#[derive(Default)]
struct Meter {
    reference: f64,
    decoded: f64,
    cross: f64,
    error: f64,
    peak: f64,
    full_scale: u64,
    previous: Option<(f64, f64)>,
    earlier: f64,
    later: f64,
    block: [f64; 2],
    noisy_block: bool,
}

impl Meter {
    fn add(&mut self, x: f64, y: f64, full_scale: f64) {
        self.reference += x * x;
        self.decoded += y * y;
        self.cross += x * y;
        let err = (x - y).powi(2);
        self.error += err;
        self.block[0] += x * x;
        self.block[1] += err;
        self.peak = self.peak.max(y.abs());
        self.full_scale += u64::from(y >= full_scale || y <= -1.);
        // Compare neighbouring alignments on the same pairs. A shift of a low
        // note can have very little total error, even at the wrong sample.
        if let Some((a, b)) = self.previous.replace((x, y)) {
            self.earlier += (x - b).powi(2) - (a - b).powi(2);
            self.later += (a - y).powi(2) - err;
        }
    }

    fn end_block(&mut self) {
        let [signal, error] = std::mem::take(&mut self.block);
        // Catch a local mute or replacement that would disappear in the total.
        // Leave headroom for codec noise entering a quiet block at a cut.
        self.noisy_block |= error > signal * 0.30f64.powi(2) + WINDOW as f64 * 1e-6;
    }

    fn finish(&self, ch: usize, samples: i64, packets_match: bool) -> Result<ChannelCheck> {
        let n = samples as f64;
        // Broadband noise can have a large coding error at any level. If we
        // matched every AAC packet, report this separately from mix identity.
        let within_tolerance = !self.noisy_block && self.error <= self.reference * 0.20f64.powi(2) + n * 1e-10;
        ensure!(self.reference == 0. || self.decoded > 0., "unexpected silence in channel {ch}");
        ensure!(
            packets_match || within_tolerance,
            "AAC level or content mismatch in channel {ch}. For noisy material, retry --exact-aac with the export encoder"
        );
        for (difference, hint) in [(self.earlier, "early"), (self.later, "late")] {
            ensure!(difference >= -0.15 * self.error - n * 1e-12, "AAC channel {ch} sounds {hint}, a one-sample shift fits better");
        }
        let norm = (self.reference * self.decoded).sqrt();
        Ok(ChannelCheck {
            peak: self.peak,
            rms: (self.decoded / n).sqrt(),
            silent: self.peak == 0.,
            full_scale_samples: self.full_scale,
            error_rms: (self.error / n).sqrt(),
            within_tolerance,
            correlation: (norm > 0.).then(|| (self.cross / norm).clamp(-1., 1.)),
        })
    }
}

impl EncodedMix {
    // Pull just enough source audio to compare one AAC packet, including the
    // encoder's delayed output. Nothing is written and no movie is re-encoded.
    fn next_packet(&mut self) -> Result<Option<ff::Packet>> {
        let mut packet = ff::Packet::empty();
        loop {
            match self.encoder.receive_packet(&mut packet) {
                Ok(()) => return Ok(Some(packet)),
                Err(ff::Error::Eof) => return Ok(None),
                Err(ff::Error::Other { errno }) if errno == ff::util::error::EAGAIN => {
                    if self.cursor < self.source.duration() {
                        self.send_block()?;
                    } else {
                        self.encoder.send_eof()?;
                    }
                }
                Err(e) => return Err(e).context("encoding AAC for comparison"),
            }
        }
    }
}

// Validate the compressed clock independently of the frames returned by the
// decoder. A packet can be fully consumed as priming without yielding a frame.
fn decode(
    file: &mut ff::format::context::Input,
    index: usize,
    mut decoder: ff::decoder::Audio,
    aac: bool,
    samples: i64,
    mut encoded: Option<EncodedMix>,
    mut visit: impl FnMut(&ff::frame::Audio) -> Result<()>,
) -> Result<(i64, i64)> {
    let mut frame = ff::frame::Audio::empty();
    let (mut cursor, mut priming, mut packets) = (0, 0, 0i64);
    loop {
        let mut packet = ff::Packet::empty();
        let eof = match packet.read(file) {
            Err(ff::Error::Eof) => true,
            result => {
                result.context("reading review audio")?;
                if packet.stream() != index {
                    continue;
                }
                false
            }
        };
        if eof {
            if let Some(encoder) = &mut encoded {
                ensure!(encoder.next_packet()?.is_none(), "missing final AAC packet");
            }
            decoder.send_eof()?;
        } else {
            let pts = packet.pts().context("missing audio timestamp")?;
            if aac && packets == 0 && pts == -AAC_FRAME {
                priming = -pts;
                cursor = pts;
            }
            ensure!(!packet.is_corrupt() && packet.size() > 0, "bad audio packet at {cursor}");
            ensure!(pts == cursor && packet.dts() == Some(pts) && packet.duration() > 0, "bad audio timing at {cursor}");
            ensure!(!aac || packet.duration() == (samples - cursor).min(AAC_FRAME), "unexpected AAC duration at {cursor}");
            if let Some(encoder) = &mut encoded {
                let expected = encoder.next_packet()?.context("unexpected extra AAC packet")?;
                ensure!(expected.pts() == Some(pts) && expected.data() == packet.data(), "AAC packet mismatch at sample pair {pts}");
            }
            cursor = cursor.checked_add(packet.duration()).context("audio timestamp overflow")?;
            ensure!(cursor <= samples, "audio past end of mix");
            packets += 1;
            decoder.send_packet(&packet)?;
        }
        loop {
            match decoder.receive_frame(&mut frame) {
                Err(ff::Error::Other { errno }) if !eof && errno == ff::util::error::EAGAIN => break,
                Err(ff::Error::Eof) if eof => break,
                result => result.context("decoding review audio")?,
            }
            visit(&frame)?;
        }
        if eof {
            break;
        }
    }
    ensure!(cursor == samples, "audio packets end at {cursor}, expected {samples}");
    Ok((packets, priming))
}

/// Read a Gear review movie in one pass. PCM must match exactly. For AAC,
/// check the clocks and signals at zero lag. With the same encoder build,
/// exact_aac also compares every compressed payload against a fresh encode.
pub fn verify_soundtrack(movie: &Path, wav: &Path, exact_aac: bool) -> Result<AudioCheck> {
    verify(movie, wav, exact_aac, None)
}

/// The reference and what is heard on the picture clock, measured on the same samples.
#[derive(Serialize)]
pub struct SoundtrackMix {
    pub wav: MixSummary,
    pub movie: MixSummary,
}

/// Verify as in `verify_soundtrack` and measure both mixes during that same read.
pub fn verify_soundtrack_mix(movie: &Path, wav: &Path, exact_aac: bool) -> Result<(AudioCheck, SoundtrackMix)> {
    let mut meters = [MixMeter::new(2), MixMeter::new(2)];
    let check = verify(movie, wav, exact_aac, Some(&mut meters))?;
    let count = u64::try_from(check.samples)?;
    let [reference, decoded] = meters;
    Ok((check, SoundtrackMix { wav: reference.finish(count), movie: decoded.finish(count) }))
}

fn verify(movie: &Path, wav: &Path, exact_aac: bool, mut mixes: Option<&mut [MixMeter; 2]>) -> Result<AudioCheck> {
    ensure!(!crate::is_protocol(&movie.to_string_lossy()) && movie.is_file(), "expected a local movie file");
    let ext = movie.extension().context("expected MOV or MP4")?;
    ensure!(ext.eq_ignore_ascii_case("mov") || ext.eq_ignore_ascii_case("mp4"), "expected MOV or MP4");
    crate::init()?;
    let mut file = ff::format::input(movie)?;
    ensure!(file.format().name().split(',').any(|s| s == "mov"), "expected MOV or MP4");
    let track = |kind| {
        let mut streams = file.streams().filter(|s| s.parameters().medium() == kind);
        let stream = streams.next().with_context(|| format!("missing {kind:?} track"))?;
        ensure!(streams.next().is_none(), "multiple {kind:?} tracks");
        Ok::<_, anyhow::Error>(stream)
    };
    let video = track(ff::media::Type::Video)?;
    let audio = track(ff::media::Type::Audio)?;
    let aac = audio.parameters().id() == ff::codec::Id::AAC;
    ensure!(aac || !exact_aac, "--exact-aac requires an AAC track");
    let frames = u32::try_from(video.frames())?;
    let ff::Rational(num, den) = video.avg_frame_rate();
    ensure!(frames > 0 && num > 0 && den > 0 && video.start_time() == 0, "expected a known picture clock starting at zero");
    let mut reference = mix(wav, frames, (num, den))?;
    let samples = i64::from(reference.duration());
    let tb = video.time_base();
    let end = i128::from(video.duration()) * i128::from(tb.0) * i128::from(RATE);
    ensure!(tb.0 > 0 && tb.1 > 0 && (end + i128::from(tb.1 / 2)) / i128::from(tb.1) == i128::from(samples), "picture duration differs from WAV");
    let bits = reference.spec().bits_per_sample;
    let scale = f64::from(1u32 << (bits - 1));
    let (id, codec, format) = match (aac, bits) {
        (true, _) => (ff::codec::Id::AAC, "aac", Sample::F32(Type::Planar)),
        (false, 24) => (ff::codec::Id::PCM_S24LE, "pcm_s24le", Sample::I32(Type::Packed)),
        _ => (ff::codec::Id::PCM_S16LE, "pcm_s16le", Sample::I16(Type::Packed)),
    };
    ensure!(audio.parameters().id() == id, "expected {codec}, found {:?}", audio.parameters().id());
    let index = audio.index();
    let mut decoder = ff::codec::context::Context::from_parameters(audio.parameters())?.decoder().audio()?;
    decoder.set_packet_time_base(TIME_BASE);
    ensure!(decoder.channels() == 2 && decoder.rate() == RATE, "expected stereo 48 kHz");
    ensure!(audio.time_base() == TIME_BASE && audio.start_time() == 0 && audio.duration() == samples, "audio track timing mismatch");
    for mut stream in file.streams_mut().filter(|s| s.index() != index) {
        // SAFETY: this input owns the live stream, exclusively borrowed here.
        // Let the MOV demuxer skip the large interleaved picture payloads.
        unsafe { (*stream.as_mut_ptr()).discard = ff::ffi::AVDiscard::AVDISCARD_ALL };
    }

    let mut meters = [Meter::default(), Meter::default()];
    let encoded = if exact_aac { Some(EncodedMix::open(mix(wav, frames, (num, den))?, true, true)?) } else { None };
    let mut source = reference.samples::<i32>();
    let mut decoded = 0i64;
    let full_scale = if aac { 1. } else { 1. - scale.recip() };
    let (packets, priming) = decode(&mut file, index, decoder, aac, samples, encoded, |frame| {
        ensure!(!frame.is_corrupt() && frame.pts() == Some(decoded), "decoded audio timing mismatch at {decoded}");
        ensure!(frame.channels() == 2 && frame.rate() == RATE && frame.format() == format && frame.planes() > 0, "audio format changed");
        for i in 0..frame.samples() {
            if decoded >= samples {
                decoded += (frame.samples() - i) as i64;
                break;
            }
            for (ch, meter) in meters.iter_mut().enumerate() {
                let x = f64::from(source.next().context("short WAV")??) / scale;
                let y = match format {
                    Sample::F32(_) => f64::from(frame.plane::<f32>(ch)[i]),
                    Sample::I32(_) => f64::from(frame.plane::<i32>(0)[2 * i + ch]) / 2147483648.,
                    Sample::I16(_) => f64::from(frame.plane::<i16>(0)[2 * i + ch]) / 32768.,
                    _ => unreachable!(),
                };
                ensure!(y.is_finite(), "non-finite sample at {decoded}");
                ensure!(aac || x == y, "PCM mismatch at sample pair {decoded}, channel {ch}");
                meter.add(x, y, full_scale);
                // The same stereo pairs as the comparison, after priming and before any coded tail.
                if let Some([reference, playback]) = mixes.as_deref_mut() {
                    reference.add(decoded as u64, ch, x);
                    playback.add(decoded as u64, ch, y);
                }
                if (decoded + 1) % WINDOW == 0 || decoded + 1 == samples {
                    meter.end_block();
                }
            }
            decoded += 1;
        }
        Ok(())
    })?;
    // The movie edit list removes the end of the last AAC frame. Depending
    // on decoder version it may already be trimmed from the returned samples.
    let padding = if aac { packets * AAC_FRAME - priming - samples } else { 0 };
    ensure!(source.next().is_none(), "incomplete mix after {decoded} sample pairs");
    ensure!(decoded == samples || decoded == samples + padding, "unexpected decoded length {decoded}");
    let channels = [meters[0].finish(0, samples, exact_aac)?, meters[1].finish(1, samples, exact_aac)?];
    Ok(AudioCheck {
        codec,
        frames,
        fps: [num, den],
        audio_hz: RATE,
        wav_bits: bits,
        samples,
        packets,
        priming,
        decoded_samples: decoded,
        padding,
        aac_packets_verified: exact_aac,
        channels,
    })
}
