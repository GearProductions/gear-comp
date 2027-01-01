//! Read a newly encoded movie once, verifying the edit clock and the mix.
//! Lossy pictures need a separate visual conform against the source plates.
use super::{layout, verify::pcm, Pictures};
use crate::{init, soundtrack::mix, Preset};
use anyhow::{bail, ensure, Context, Result};
use ffmpeg_next as ff;
use serde::Serialize;
use std::path::Path;

#[derive(Serialize)]
pub struct DeliveryCheck {
    pub video_packets: u32,
    pub keyframes: u32,
    pub audio_sample_pairs: u32,
    pub pcm_exact: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aac: Option<AacComparison>,
}

/// Left and right, aligned at the declared presentation times. Silence
/// has no signal-to-noise ratio. A zero residual has no finite dB value.
#[derive(Serialize)]
pub struct AacComparison {
    pub signal_dbfs: [Option<f64>; 2],
    pub error_dbfs: [Option<f64>; 2],
    pub snr_db: [Option<f64>; 2],
}

#[derive(Default)]
struct Meter {
    source: [f64; 2],
    error: [f64; 2],
    pairs: i64,
}

impl Meter {
    fn receive(
        &mut self,
        decoder: &mut ff::decoder::Audio,
        samples: &mut impl Iterator<Item = hound::Result<i32>>,
        scale: f64,
        expected: i64,
    ) -> Result<()> {
        loop {
            let mut frame = ff::frame::Audio::empty();
            match decoder.receive_frame(&mut frame) {
                Err(ff::Error::Other { errno }) if errno == ff::util::error::EAGAIN => return Ok(()),
                Err(ff::Error::Eof) => return Ok(()),
                Err(e) => bail!("decoding AAC at sample pair {}: {e}", self.pairs),
                Ok(()) => {}
            }
            ensure!(
                frame.format() == ff::format::Sample::F32(ff::format::sample::Type::Planar)
                    && frame.planes() == 2
                    && frame.rate() == 48_000
                    && !frame.is_corrupt(),
                "expected stereo planar AAC decode at 48 kHz"
            );
            let pts = frame.pts().context("missing decoded audio timestamp")?;
            // Only the movie's presentation interval belongs to the mix.
            // Priming can begin before zero. A final block can include padding.
            let end = pts.checked_add(i64::try_from(frame.samples())?).context("AAC timestamp overflow")?;
            if end <= 0 {
                continue;
            }
            ensure!(pts.max(0) == self.pairs && self.pairs < expected, "bad decoded AAC timing at sample pair {}, got {pts}", self.pairs);
            let channels = [frame.plane::<f32>(0), frame.plane::<f32>(1)];
            while self.pairs < end.min(expected) {
                let i = (self.pairs - pts) as usize;
                for (ch, channel) in channels.iter().enumerate() {
                    let got = f64::from(channel[i]);
                    ensure!(got.is_finite(), "non-finite AAC at sample pair {}, channel {ch}", self.pairs);
                    let wanted = f64::from(samples.next().context("unexpected extra audio")??) * scale;
                    self.source[ch] += wanted * wanted;
                    self.error[ch] += (got - wanted) * (got - wanted);
                }
                self.pairs += 1;
            }
        }
    }

    fn result(&self) -> AacComparison {
        let db = |power: f64| (power > 0.).then(|| 10. * (power / self.pairs as f64).log10());
        let signal_dbfs = self.source.map(db);
        let error_dbfs = self.error.map(db);
        let snr_db = std::array::from_fn(|i| Some(signal_dbfs[i]? - error_dbfs[i]?));
        AacComparison { signal_dbfs, error_dbfs, snr_db }
    }
}

/// Check an existing PNG-job delivery, using the same preset and WAV as
/// the writer. Compare PCM exactly. With AAC, check timing, decode every
/// sample and report the aligned error without prescribing a mix threshold.
pub fn verify_delivery(path: &Path, preset: &Preset, dimensions: (u32, u32), frames: u32, fps: [i32; 2], wav: &Path) -> Result<DeliveryCheck> {
    verify(path, preset, dimensions, frames, fps, Some(wav))
}

/// Verify the picture clock, codec and dimensions, and reject even an empty audio track.
pub fn verify_silent_delivery(path: &Path, preset: &Preset, dimensions: (u32, u32), frames: u32, fps: [i32; 2]) -> Result<DeliveryCheck> {
    verify(path, preset, dimensions, frames, fps, None)
}

fn verify(path: &Path, preset: &Preset, dimensions: (u32, u32), frames: u32, fps: [i32; 2], wav: Option<&Path>) -> Result<DeliveryCheck> {
    init()?;
    // the ProRes codec tag each MOV preset writes
    let (aac, prores) = match preset.name {
        "mp4_h264" => (true, None),
        "mov_prores422hq" => (false, Some((*b"apch", "ProRes 422 HQ"))),
        "mov_prores4444" => (false, Some((*b"ap4h", "ProRes 4444"))),
        "mov_prores4444xq" => (false, Some((*b"ap4x", "ProRes 4444 XQ"))),
        _ => bail!("unsupported review preset"),
    };
    let mut movie = Pictures::open_track(path, fps, aac)?;
    ensure!(!movie.mxf && movie.length == frames, "expected {frames} pictures, got {}", movie.length);
    let params = layout(&movie.params).0;
    ensure!(
        params.contains(&("width", i64::from(dimensions.0))) && params.contains(&("height", i64::from(dimensions.1))),
        "expected {} by {} pictures",
        dimensions.0,
        dimensions.1
    );
    if let Some((tag, name)) = prores {
        ensure!(movie.params.id() == ff::codec::Id::PRORES && params.contains(&("codec tag", i64::from(u32::from_le_bytes(tag)))), "expected {name}");
    }
    let mut keyframes = 0;
    let picture = |i, packet: ff::Packet| {
        if packet.is_key() {
            keyframes += 1;
        }
        if !aac {
            ensure!(packet.is_key() && packet.pts() == packet.dts(), "expected independent ProRes packet {i}");
        }
        Ok(())
    };
    let Some(wav) = wav else {
        ensure!(!movie.input.streams().any(|s| s.parameters().medium() == ff::media::Type::Audio), "unexpected audio track on silent review");
        movie.review_streams(picture, |_| Ok(()))?;
        return Ok(DeliveryCheck { video_packets: frames, keyframes, audio_sample_pairs: 0, pcm_exact: false, aac: None });
    };
    let mut source = mix(wav, frames, (fps[0], fps[1]))?;
    let bits = source.spec().bits_per_sample;
    let expected = i64::from(source.duration());
    let (index, mut decoder) = {
        let mut streams = movie.input.streams().filter(|s| s.parameters().medium() == ff::media::Type::Audio);
        let track = streams.next().context("missing output mix")?;
        ensure!(streams.next().is_none(), "multiple output mixes");
        let codec = match (aac, bits) {
            (true, _) => ff::codec::Id::AAC,
            (_, 24) => ff::codec::Id::PCM_S24LE,
            _ => ff::codec::Id::PCM_S16LE,
        };
        ensure!(track.parameters().id() == codec, "expected {codec:?} output audio");
        let mut decoder = ff::codec::context::Context::from_parameters(track.parameters())?.decoder().audio()?;
        // the decoder shifts a frame trimmed by a priming that is not a whole AAC frame only when
        // it knows the packets' time base
        decoder.set_packet_time_base(track.time_base());
        ensure!(decoder.channels() == 2 && decoder.rate() == 48_000, "expected stereo 48 kHz");
        ensure!(
            track.time_base() == ff::Rational(1, 48_000) && track.start_time() == 0 && track.duration() == expected,
            "expected output audio at zero for {expected} pairs, got {} for {}",
            track.start_time(),
            track.duration()
        );
        (track.index(), decoder)
    };
    let mut samples = source.samples::<i32>();
    let mut meter = Meter::default();
    let scale = 1. / f64::from(1u32 << (bits - 1));
    movie.review_streams(
        picture,
        |packet| {
            if packet.stream() != index {
                return Ok(());
            }
            if aac {
                ensure!(!packet.is_corrupt() && packet.size() > 0, "bad AAC packet at sample pair {}", meter.pairs);
                decoder.send_packet(packet).context("sending AAC packet")?;
                meter.receive(&mut decoder, &mut samples, scale, expected)?;
            } else {
                meter.pairs = pcm(packet, usize::from(bits / 8), meter.pairs, &mut samples)?;
            }
            Ok(())
        },
    )?;
    if aac {
        decoder.send_eof()?;
        meter.receive(&mut decoder, &mut samples, scale, expected)?;
    }
    ensure!(meter.pairs == expected && samples.next().is_none(), "incomplete mix after {} sample pairs", meter.pairs);
    Ok(DeliveryCheck { video_packets: frames, keyframes, audio_sample_pairs: meter.pairs as u32, pcm_exact: !aac, aac: aac.then(|| meter.result()) })
}
