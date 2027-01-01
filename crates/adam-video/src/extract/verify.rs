//! Read an existing review in packet order. Keep at most one expected picture and one
//! output packet, even when the edit selects most of a long master.
use super::{good, replaced, Container, Pictures, Prepared, ReviewExtract};
use anyhow::{ensure, Context, Result};
use ffmpeg_next as ff;
use std::path::Path;

/// Check a PCM packet on the edit sample clock and compare each signed integer.
pub(super) fn pcm(packet: &ff::Packet, bytes: usize, mut pairs: i64, samples: &mut impl Iterator<Item=hound::Result<i32>>) -> Result<i64> {
    let data = packet.data().context("missing PCM payload")?;
    ensure!(!packet.is_corrupt() && !data.is_empty() && data.len().is_multiple_of(bytes * 2), "bad PCM block at sample pair {pairs}");
    let duration = i64::try_from(data.len() / (bytes * 2))?;
    ensure!(
        packet.pts() == Some(pairs) && packet.dts() == Some(pairs) && packet.duration() == duration,
        "bad PCM timing at sample pair {pairs}"
    );
    for (i, sample) in data.chunks_exact(bytes).enumerate() {
        let expected = samples.next().context("unexpected extra audio")??.to_le_bytes();
        ensure!(sample == &expected[..bytes], "PCM mismatch at sample pair {}, channel {}", pairs + (i / 2) as i64, i % 2);
    }
    pairs += duration;
    Ok(pairs)
}

impl ReviewExtract {
    /// Verify the selected H.264 video of an MP4 revision. This compares
    /// packets in decode order and says nothing about the re-encoded AAC.
    pub fn verify_mp4_pictures(&self, dir: &Path) -> Result<u32> {
        ensure!(self.source.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp4")), "expected an MP4 revision, use --verify for MOV");
        self.verify_avc(self.prepare(dir, Some(&dir.join(&self.soundtrack)))?, false)
    }

    /// Compare a previously exported MOV with the selected input pictures and the
    /// conformed PCM mix. No encoding, temp file or output writes.
    pub fn verify(&self, dir: &Path) -> Result<u32> {
        let wav = dir.join(&self.soundtrack);
        let prepared = self.prepare(dir, Some(&wav))?;
        // an MP4 sound revision keeps its video packets as they are and encodes the mix as AAC, which
        // decodes to close but not identical samples: there is no exact copy to check
        ensure!(
            prepared.container == Container::Mov,
            "--verify checks MOV picture copies and their PCM mix; an MP4 sound revision (AAC) cannot be verified sample for sample"
        );
        self.verify_intra(prepared, Some(&wav))
    }
}

impl ReviewExtract<()> {
    /// Compare every selected picture, including its timing, and reject any audio track.
    pub fn verify_silent(&self, dir: &Path) -> Result<u32> {
        let prepared = self.prepare(dir, None)?;
        if prepared.container == Container::Mp4 {
            self.verify_avc(prepared, true)
        } else {
            self.verify_intra(prepared, None)
        }
    }
}

fn video_only(out: &Pictures) -> Result<()> {
    ensure!(out.input.streams().count() == 1, "unexpected extra track on silent review");
    Ok(())
}

impl<Track> ReviewExtract<Track> {
    fn verify_avc(&self, prepared: Prepared<'_>, silent: bool) -> Result<u32> {
        let Prepared { master: mut source, replacement, output, count, .. } = prepared;
        let mut out = Pictures::open_track(&output, self.fps, true)?;
        if silent {
            video_only(&out)?;
        }
        ensure!(out.length == count, "expected {count} MP4 pictures, found {}", out.length);
        ensure!(super::layout(&source.params) == super::layout(&out.params), "MP4 video stream headers differ");
        let ticks = source.ticks;
        // selected_packets checks the entire master and patch, including unselected
        // ranges, while yielding the expected edit in output order.
        let checked = source.selected_packets(&self.windows, replacement, |i, expected| {
            let packet = out.video_packet()?.with_context(|| format!("missing output video packet {i}"))?;
            // Both tracks have the same frame rate. Compare exact fractions of a frame
            // so that different stream timescales cannot hide a shifted B picture.
            let equal = |a: Option<i64>, b: Option<i64>| match (a, b) {
                (Some(a), Some(b)) => i128::from(a) * i128::from(out.ticks) == i128::from(b) * i128::from(ticks),
                _ => false,
            };
            ensure!(
                packet.duration() == out.ticks && equal(expected.pts(), packet.pts()) && equal(expected.dts(), packet.dts()),
                "MP4 video timing mismatch at packet {i}"
            );
            ensure!(
                !packet.is_corrupt() && expected.is_key() == packet.is_key() && expected.data() == packet.data(),
                "MP4 picture mismatch at packet {i}"
            );
            Ok(())
        })?;
        ensure!(checked == i64::from(count), "expected {count} MP4 pictures, checked {checked}");
        ensure!(out.video_packet()?.is_none(), "unexpected extra MP4 picture");
        Ok(count)
    }

    fn verify_intra(&self, prepared: Prepared<'_>, wav: Option<&Path>) -> Result<u32> {
        let Prepared { mut master, mut replacement, output, count, .. } = prepared;
        ensure!(output.is_file(), "missing review output: {}", output.display());
        let mut out = Pictures::open(&output, self.fps)?;
        ensure!(!out.mxf && out.length == count, "expected a MOV of {count} pictures");
        ensure!(out.params.id() == master.params.id(), "output video codec differs from the master");
        let mut mix = wav.map(hound::WavReader::open).transpose()?;
        let mut pcm_track = if let Some(mix) = &mut mix {
            let expected_pairs = i64::from(mix.duration());
            let bytes = usize::from(mix.spec().bits_per_sample / 8);
            let codec = if bytes == 3 { ff::codec::Id::PCM_S24LE } else { ff::codec::Id::PCM_S16LE };
            let mut tracks = out.input.streams().filter(|s| s.parameters().medium() == ff::media::Type::Audio);
            let audio = tracks.next().context("missing output mix")?;
            ensure!(tracks.next().is_none(), "multiple output mixes");
            ensure!(audio.parameters().id() == codec, "expected {codec:?} output audio");
            let format = ff::codec::context::Context::from_parameters(audio.parameters())?.decoder().audio()?;
            ensure!(format.channels() == 2 && format.rate() == 48_000, "expected stereo 48 kHz");
            ensure!(
                audio.time_base() == ff::Rational(1, 48_000) && audio.start_time() == 0 && audio.duration() == expected_pairs,
                "output mix timing mismatch"
            );
            Some((audio.index(), bytes, expected_pairs, mix.samples::<i32>()))
        } else {
            video_only(&out)?;
            None
        };
        let mut selected = self.windows.iter().flat_map(|&[a, b]| a..=b);
        let mut pairs = 0i64;
        let mut pictures = 0u32;
        loop {
            let mut packet = ff::Packet::empty();
            match packet.read(&mut out.input) {
                Err(ff::Error::Eof) => break,
                status => status.context("reading review packet")?,
            }
            if packet.stream() == out.index {
                let frame = selected.next().context("unexpected extra picture")?;
                let stamp = i64::from(pictures) * out.ticks;
                ensure!(
                    good(&packet) && packet.pts() == Some(stamp) && packet.dts() == Some(stamp) && packet.duration() == out.ticks,
                    "bad flags or timing at output picture {pictures}"
                );
                // the picture expected there, and where it comes from (named in a mismatch)
                let (expected, origin) = match &mut replacement {
                    Some((source, ranges)) => match replaced(ranges, frame) {
                        Some(i) => (source.read(i, true)?, format!(", replacement picture {i}")),
                        None => (master.read(frame, true)?, String::new()),
                    },
                    None => (master.read(frame, true)?, String::new()),
                };
                ensure!(packet.data() == expected.data(), "picture mismatch at output {pictures}, master frame {frame}{origin}");
                pictures += 1;
            } else if let Some((index, bytes, _, samples)) = &mut pcm_track {
                if packet.stream() == *index {
                    pairs = pcm(&packet, *bytes, pairs, samples)?;
                }
            }
        }
        ensure!(pictures == count, "expected {count} pictures, found {pictures}");
        if let Some((_, _, expected_pairs, mut samples)) = pcm_track {
            ensure!(pairs == expected_pairs && samples.next().is_none(), "incomplete mix after {pairs} sample pairs");
        }
        Ok(pictures)
    }
}
