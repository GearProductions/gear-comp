//! A sample-accurate stereo mix for the MOV and MP4 writers. Read at most one audio
//! block ahead and interleave on the picture clock, even at fractional frame rates.
use crate::Container;
use anyhow::{anyhow, bail, ensure, Context, Result};
use ff::{format::context::Output, ChannelLayout, Rational};
use ffmpeg_next as ff;
use std::{fs::File, io::BufReader, path::Path};

mod verify;
pub use verify::{verify_soundtrack, verify_soundtrack_mix, AudioCheck, ChannelCheck, SoundtrackMix};

const RATE: u32 = 48_000;
const TIME_BASE: Rational = Rational(1, RATE as i32);
type Wav = hound::WavReader<BufReader<File>>;

fn sample_count(frames: u32, fps: (i32, i32)) -> Result<u32> {
    sample_count_at(frames, fps, RATE)
}

/// Sample frames covering `frames` pictures at `fps`, rounded once over the whole span.
/// The same rule accepts a soundtrack and sizes a generated one, so they cannot disagree.
pub(crate) fn sample_count_at(frames: u32, fps: (i32, i32), rate: u32) -> Result<u32> {
    ensure!(fps.0 > 0 && fps.1 > 0, "invalid frame rate");
    let num = fps.0 as u128;
    let count = (u128::from(frames) * u128::from(rate) * fps.1 as u128 + num / 2) / num;
    count.try_into().context("soundtrack too long for a WAV")
}

pub(crate) fn mix(path: &Path, frames: u32, fps: (i32, i32)) -> Result<Wav> {
    let source = Wav::open(path).with_context(|| format!("reading {}", path.display()))?;
    let spec = source.spec();
    ensure!(
        spec.channels == 2 && spec.sample_rate == RATE && matches!(spec.bits_per_sample, 16 | 24) && spec.sample_format == hound::SampleFormat::Int,
        "{}: expected a 48 kHz stereo PCM16 or PCM24 WAV",
        path.display()
    );
    let expected = sample_count(frames, fps)?;
    ensure!(
        expected > 0 && source.duration() == expected,
        "{}: expected {expected} samples per channel for {frames} frames, got {}",
        path.display(),
        source.duration()
    );
    Ok(source)
}

pub(crate) struct Soundtrack {
    mix: EncodedMix,
    stream: usize,
    fps: (i32, i32),
    frames: u32,
}

// The writer and packet verifier must use the same encoder and input blocks.
struct EncodedMix {
    encoder: ff::encoder::audio::Encoder,
    source: Wav,
    cursor: u32,
    aac: bool,
}

impl EncodedMix {
    fn open(source: Wav, aac: bool, global_header: bool) -> Result<Self> {
        use ff::format::{sample::Type, Sample};
        let (name, format) = match (aac, source.spec().bits_per_sample) {
            (true, _) => ("aac", Sample::F32(Type::Planar)),
            (false, 24) => ("pcm_s24le", Sample::I32(Type::Packed)),
            _ => ("pcm_s16le", Sample::I16(Type::Packed)),
        };
        let codec = ff::encoder::find_by_name(name).ok_or_else(|| anyhow!("missing audio encoder: {name}"))?;
        let mut audio = ff::codec::context::Context::new_with_codec(codec).encoder().audio()?;
        audio.set_rate(RATE as i32);
        audio.set_time_base(TIME_BASE);
        audio.set_channel_layout(ChannelLayout::STEREO);
        audio.set_format(format);
        if aac {
            audio.set_bit_rate(256_000);
        }
        if global_header {
            audio.set_flags(ff::codec::Flags::GLOBAL_HEADER);
        }
        let encoder = audio.open_as(codec).context("opening soundtrack encoder")?;
        Ok(Self { source, encoder, cursor: 0, aac })
    }

    fn send_block(&mut self) -> Result<()> {
        let size = match self.encoder.frame_size() {
            0 => 1024,
            n => n,
        };
        let n = (self.source.duration() - self.cursor).min(size);
        let mut audio = ff::frame::Audio::new(self.encoder.format(), n as usize, ChannelLayout::STEREO);
        ensure!(audio.planes() >= if self.aac { 2 } else { 1 }, "could not allocate audio frame");
        audio.set_rate(RATE);
        audio.set_pts(Some(i64::from(self.cursor)));
        let bits = self.source.spec().bits_per_sample;
        let scale = 1.0 / (1 << (bits - 1)) as f32;
        let mut samples = self.source.samples::<i32>();
        for i in 0..n as usize {
            let left = samples.next().context("short WAV")??;
            let right = samples.next().context("short WAV")??;
            if self.aac {
                audio.plane_mut::<f32>(0)[i] = left as f32 * scale;
                audio.plane_mut::<f32>(1)[i] = right as f32 * scale;
            } else if bits == 24 {
                // Hound returns the signed value in the low 24 bits.
                // FFmpeg takes the high 24 bits of packed S32 samples.
                audio.plane_mut::<(i32, i32)>(0)[i] = (left << 8, right << 8);
            } else {
                audio.plane_mut::<(i16, i16)>(0)[i] = (left as i16, right as i16);
            }
        }
        self.encoder.send_frame(&audio)?;
        self.cursor += n;
        Ok(())
    }
}

impl Soundtrack {
    pub fn open(out: &mut Output, container: Container, path: &Path, frames: u32, fps: (i32, i32)) -> Result<Self> {
        ensure!(container != Container::Mxf, "soundtracks require MOV or MP4");
        let source = mix(path, frames, fps)?;
        let global_header = out.format().flags().contains(ff::format::Flags::GLOBAL_HEADER);
        let mix = EncodedMix::open(source, container == Container::Mp4, global_header)?;
        let mut st = out.add_stream(mix.encoder.codec())?;
        st.set_time_base(TIME_BASE);
        st.set_parameters(&mix.encoder);
        Ok(Self { stream: st.index(), mix, fps, frames })
    }

    fn drain(&mut self, out: &mut Output) -> Result<()> {
        let tb = out.stream(self.stream).context("audio stream missing")?.time_base();
        loop {
            let mut packet = ff::Packet::empty();
            match self.mix.encoder.receive_packet(&mut packet) {
                Ok(()) => {
                    packet.set_stream(self.stream);
                    packet.rescale_ts(TIME_BASE, tb);
                    packet.write_interleaved(out).context("writing soundtrack packet")?;
                }
                Err(ff::Error::Eof) => return Ok(()),
                Err(ff::Error::Other { errno }) if errno == ff::util::error::EAGAIN => return Ok(()),
                Err(e) => bail!("encoding soundtrack: {e}"),
            }
        }
    }

    pub fn through(&mut self, out: &mut Output, frames: i64) -> Result<()> {
        ensure!(frames <= i64::from(self.frames), "picture exceeds soundtrack length");
        let target = sample_count(frames as u32, self.fps)?;
        while self.mix.cursor < target {
            self.mix.send_block()?;
            self.drain(out)?;
        }
        Ok(())
    }

    pub fn finish(&mut self, out: &mut Output, frames: i64) -> Result<()> {
        ensure!(frames == i64::from(self.frames), "expected {} frames for soundtrack, wrote {frames}", self.frames);
        self.mix.encoder.send_eof()?;
        self.drain(out)
    }
}

/// Verify WAV metadata against the cut without opening a codec or writing a destination.
pub fn check_soundtrack(path: &Path, frames: u32, fps: (i32, i32)) -> Result<()> {
    mix(path, frames, fps).map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fractional_fps_rounds_the_total_once() {
        assert_eq!(sample_count(1, (30000, 1001)).unwrap(), 1602);
        assert_eq!(sample_count(5, (30000, 1001)).unwrap(), 8008);
        assert_eq!(sample_count(24_000, (24000, 1001)).unwrap(), 48_048_000);
        assert!(sample_count(u32::MAX, (1, i32::MAX)).is_err());
    }
}
