//! Decode a local music take once, before placing excerpts in a score. The source clock
//! stays intact. A float WAV keeps peaks above unity until the editor chooses a gain.
use crate::{init, is_protocol, temp_video_path, ScoreMode};
use anyhow::{bail, ensure, Context, Result};
use ff::format::Sample;
use ffmpeg_next as ff;
use serde::{Deserialize, Serialize};
use std::{
    f64::consts::TAU,
    fs,
    io::BufWriter,
    path::{Path, PathBuf},
};
pub(crate) mod mix;
pub use mix::MixSummary;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewTake {
    pub source: PathBuf,
    pub output: PathBuf,
    /// Optional metering intervals on the file clock. Omit for a compact receipt.
    pub window_ms: Option<u32>,
    /// Also measure loudness, peak between samples and cancellation at 48 kHz.
    #[serde(default)]
    pub measure_mix: bool,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct TakeSummary {
    pub audio_hz: u32,
    pub channels: u16,
    pub samples: u64,
    pub peak: f64,
    pub rms: f64,
    pub window_ms: Option<u32>,
    /// Rows of [first sample, full, low, high]. The last window may be short.
    pub levels: Vec<(u64, f32, f32, f32)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mix: Option<MixSummary>,
}

struct Meters {
    hz: u32,
    channels: u16,
    window: Option<u32>,
    peak: f64,
    square: f64,
    count: u64,
    start: u64,
    levels: Vec<(u64, f32, f32, f32)>,
    sums: [f64; 3],
    state: [[f64; 2]; 2],
    alpha: [f64; 2],
    mix: Option<Box<mix::Meter>>,
}

impl Meters {
    fn new(hz: u32, channels: u16, window: Option<u32>, measure_mix: bool) -> Self {
        Self {
            hz,
            channels,
            window,
            peak: 0.,
            square: 0.,
            count: 0,
            start: 0,
            levels: vec![],
            sums: [0.; 3],
            state: [[0.; 2]; 2],
            alpha: [145., 3200.].map(|cut| 1. - (-TAU * cut / f64::from(hz)).exp()),
            mix: measure_mix.then(|| Box::new(mix::Meter::new(channels))),
        }
    }

    fn add(&mut self, channel: usize, sample: f64) {
        self.peak = self.peak.max(sample.abs());
        self.square += sample * sample;
        if let Some(meter) = &mut self.mix {
            meter.add(self.count, channel, sample);
        }
        if self.window.is_some() {
            let state = &mut self.state[channel];
            for (v, alpha) in state.iter_mut().zip(self.alpha) {
                *v += (sample - *v) * alpha;
            }
            self.sums[0] += sample * sample;
            self.sums[1] += state[0] * state[0];
            self.sums[2] += (sample - state[1]).powi(2);
        }
    }

    fn step(&mut self) -> Result<()> {
        self.count += 1;
        if let Some(window) = self.window {
            let next = ((self.levels.len() as u64 + 1) * u64::from(self.hz) * u64::from(window) + 500) / 1000;
            if self.count >= next {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.window.is_some() && self.count > self.start {
            ensure!(self.levels.len() < 1_000_000, "too many meter windows, increase window_ms");
            let n = (self.count - self.start) as f64 * f64::from(self.channels);
            let [full, low, high] = self.sums.map(|sum| (sum / n).sqrt() as f32);
            self.levels.push((self.start, full, low, high));
            self.start = self.count;
            self.sums = [0.; 3];
        }
        Ok(())
    }

    fn finish(mut self) -> Result<TakeSummary> {
        ensure!(self.count > 0, "no decoded audio");
        self.flush()?;
        Ok(TakeSummary {
            audio_hz: self.hz,
            channels: self.channels,
            samples: self.count,
            peak: self.peak,
            rms: (self.square / (self.count as f64 * f64::from(self.channels))).sqrt(),
            window_ms: self.window,
            levels: self.levels,
            mix: self.mix.map(|meter| meter.finish(self.count)),
        })
    }
}

impl ReviewTake {
    pub fn run(&self, dir: &Path, mode: ScoreMode) -> Result<TakeSummary> {
        init()?;
        let source = dir.join(&self.source);
        let output = dir.join(&self.output);
        ensure!(!is_protocol(&self.source.to_string_lossy()) && source.is_file(), "expected a local recording");
        ensure!(output.extension().is_some_and(|s| s.eq_ignore_ascii_case("wav")), "expected .wav output");
        ensure!(self.window_ms.is_none_or(|v| (5..=60_000).contains(&v)), "expected window_ms in 5..60000");
        if mode != ScoreMode::Verify {
            ensure!(!output.try_exists()?, "choose a new output file for the take");
        }
        let mut opts = ff::Dictionary::new();
        opts.set("protocol_whitelist", "file");
        opts.set("format_whitelist", "mp3,wav");
        let mut file = ff::format::input_with_dictionary(&source, opts).context("opening a local MP3 or WAV")?;
        let stream = file.streams().best(ff::media::Type::Audio).context("missing audio stream")?;
        let index = stream.index();
        let mut decoder = ff::codec::context::Context::from_parameters(stream.parameters())?.decoder().audio()?;
        decoder.set_packet_time_base(stream.time_base());
        let (hz, channels) = (decoder.rate(), decoder.channels());
        ensure!((8_000..=384_000).contains(&hz) && matches!(channels, 1 | 2), "expected mono or stereo at 8 to 384 kHz");
        ensure!(
            !self.measure_mix || hz == 48_000,
            "measure_mix requires a 48000 Hz take, got {hz} Hz. Measure the rendered score or omit measure_mix"
        );
        let spec = hound::WavSpec { channels, sample_rate: hz, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut reference = if mode == ScoreMode::Verify {
            let reader = hound::WavReader::open(&output)?;
            ensure!(reader.spec() == spec, "wrong WAV format");
            Some(reader.into_samples::<f32>())
        } else {
            None
        };
        let temp = temp_video_path(&output);
        let created = if mode == ScoreMode::Export { Some(fs::File::create_new(&temp)?) } else { None };
        let result = (|| {
            let mut writer = created.map(|file| hound::WavWriter::new(BufWriter::new(file), spec)).transpose()?;
            let mut meters = Meters::new(hz, channels, self.window_ms, self.measure_mix);
            let mut frame = ff::frame::Audio::empty();
            loop {
                let mut packet = ff::Packet::empty();
                let eof = match packet.read(&mut file) {
                    Err(ff::Error::Eof) => true,
                    read => {
                        read.context("reading take")?;
                        if packet.stream() != index {
                            continue;
                        }
                        ensure!(!packet.is_corrupt() && packet.size() > 0, "bad audio packet");
                        false
                    }
                };
                if eof {
                    decoder.send_eof()?;
                } else {
                    decoder.send_packet(&packet)?;
                }
                loop {
                    match decoder.receive_frame(&mut frame) {
                        Err(ff::Error::Other { errno }) if !eof && errno == ff::util::error::EAGAIN => break,
                        Err(ff::Error::Eof) if eof => break,
                        result => result.context("decoding take")?,
                    }
                    ensure!(!frame.is_corrupt() && frame.rate() == hz && frame.channels() == channels, "damaged take or changed layout");
                    // The score reader holds at most 2^28 scalar samples across all its recordings.
                    ensure!((meters.count + frame.samples() as u64) * u64::from(channels) <= 1 << 28, "take exceeds score buffer");
                    for i in 0..frame.samples() {
                        for ch in 0..usize::from(channels) {
                            let (plane, offset) = if frame.is_planar() { (ch, i) } else { (0, i * usize::from(channels) + ch) };
                            let value = match frame.format() {
                                Sample::F32(_) => frame.plane::<f32>(plane)[offset],
                                Sample::I16(_) => f32::from(frame.plane::<i16>(plane)[offset]) / 32768.,
                                Sample::I32(_) => frame.plane::<i32>(plane)[offset] as f32 / 2147483648.,
                                format => bail!("unsupported sample format {format:?}"),
                            };
                            ensure!(value.is_finite(), "non-finite sample at {}", meters.count);
                            if let Some(wav) = &mut writer {
                                wav.write_sample(value)?;
                            }
                            if let Some(wav) = &mut reference {
                                let got = wav.next().context("short WAV")??;
                                ensure!(value.to_bits() == got.to_bits(), "take differs at sample {}, channel {ch}", meters.count);
                            }
                            meters.add(ch, f64::from(value));
                        }
                        meters.step()?;
                    }
                }
                if eof {
                    break;
                }
            }
            let summary = meters.finish()?;
            if let Some(mut wav) = reference {
                ensure!(wav.next().is_none(), "extra samples in WAV");
            }
            if let Some(wav) = writer {
                wav.finalize()?;
                // Publish without replacing a file created by another take meanwhile.
                adam_core::platform::rename_new(&temp, &output).with_context(|| format!("publishing {}", output.display()))?;
            }
            Ok(summary)
        })();
        if mode == ScoreMode::Export {
            let _ = fs::remove_file(temp);
        }
        result
    }
}
