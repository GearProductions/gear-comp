//! A reference click track to check picture and sound sync of a review movie.
//! The WAV has exactly the length the soundtrack check expects for the same pictures.
use crate::soundtrack::sample_count_at;
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

/// Length of one click in seconds, and the decay time constant of its envelope.
const CLICK_SECONDS: f64 = 0.002;
const DECAY_SECONDS: f64 = 0.0005;
const CLICK_HZ: f64 = 1000.0;

pub struct ClickTrack<'a> {
    /// Zero-based picture indices, ascending and unique.
    pub frames: &'a [u32],
    pub fps: (i32, i32),
    /// Number of pictures the track covers.
    pub length: u32,
    pub rate: u32,
    pub bits: u16,
    pub level_db: f64,
}

#[derive(Debug, PartialEq)]
pub struct ClickSummary {
    pub onsets: Vec<u32>,
    pub samples: u32,
    pub duration: f64,
}

/// `76,91,119` or `10-20,30`: a range is every picture from the first to the last, inclusive.
/// `length` is the number of pictures: a range past it is refused before it is spelled out, so a
/// mistyped one never fills the memory.
pub fn parse_frame_list(text: &str, length: u32) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let number = |s: &str| s.trim().parse::<u32>().with_context(|| format!("invalid frame index \"{s}\""));
        match part.split_once('-').filter(|(a, _)| !a.is_empty()) {
            Some((a, b)) => {
                let (a, b) = (number(a)?, number(b)?);
                ensure!(a <= b, "descending frame range {part}");
                ensure!(b < length, "frame {b} is outside the {length} pictures");
                out.extend(a..=b);
            }
            None => out.push(number(part)?),
        }
    }
    ensure!(!out.is_empty(), "no frames given");
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// `25`, `25/1` or `24000/1001`.
pub fn parse_fps(text: &str) -> Result<(i32, i32)> {
    let number = |s: &str| s.trim().parse::<i32>().ok().filter(|&n| n > 0).with_context(|| format!("invalid frame rate \"{text}\""));
    Ok(match text.split_once('/') {
        Some((n, d)) => (number(n)?, number(d)?),
        None => (number(text)?, 1),
    })
}

/// Sample index of the first sample of picture `frame`.
fn onset(frame: u32, fps: (i32, i32), rate: u32) -> Result<u32> {
    sample_count_at(frame, fps, rate)
}

/// Write the track. The first sample of each click is exactly at the onset of its picture.
pub fn write_click_track(path: &Path, track: &ClickTrack, force: bool) -> Result<ClickSummary> {
    ensure!(!track.frames.is_empty(), "no frames given");
    ensure!(matches!(track.bits, 16 | 24), "--bits must be 16 or 24");
    ensure!(track.rate >= 8000 && track.rate <= 384_000, "--rate must be in 8000..=384000");
    ensure!(track.level_db.is_finite() && track.level_db <= 0.0, "--level must be 0 dBFS or below");
    ensure!(track.length > 0, "--length must be at least one picture");
    if let Some(&bad) = track.frames.iter().find(|&&f| f >= track.length) {
        bail!("frame {bad} is outside the {} pictures", track.length);
    }
    ensure!(force || !path.try_exists()?, "{} exists; use --force to replace it", path.display());
    let total = sample_count_at(track.length, track.fps, track.rate)?;
    // a WAV counts its bytes in 32 bits: two channels, and room for its header
    ensure!(u64::from(total) * 2 * u64::from(track.bits / 8) < u64::from(u32::MAX) - 1024, "track too long for a WAV");
    let onsets = track.frames.iter().map(|&f| onset(f, track.fps, track.rate)).collect::<Result<Vec<_>>>()?;
    let peak = f64::from((1u32 << (track.bits - 1)) - 1);
    let amplitude = 10f64.powf(track.level_db / 20.0) * peak;
    let width = (CLICK_SECONDS * f64::from(track.rate)).round() as u32;
    let mut mono = vec![0f64; total as usize];
    for &start in &onsets {
        for k in 0..width {
            let Some(slot) = mono.get_mut((start + k) as usize) else { break };
            let t = f64::from(k) / f64::from(track.rate);
            *slot += amplitude * (std::f64::consts::TAU * CLICK_HZ * t).cos() * (-t / DECAY_SECONDS).exp();
        }
    }
    // Write beside the destination and rename, so a failure leaves any old file alone.
    let temp = path.with_extension("wav.part");
    let spec = hound::WavSpec { channels: 2, sample_rate: track.rate, bits_per_sample: track.bits, sample_format: hound::SampleFormat::Int };
    let written = (|| -> Result<()> {
        let mut wav = hound::WavWriter::create(&temp, spec).with_context(|| format!("creating {}", temp.display()))?;
        for &v in &mono {
            let v = v.round().clamp(-peak, peak) as i32;
            wav.write_sample(v)?;
            wav.write_sample(v)?;
        }
        Ok(wav.finalize()?)
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&temp);
        return Err(e);
    }
    // (a rename replaces the old file in one step, on Windows too)
    if let Err(e) = adam_core::platform::rename_replacing(&temp, path) {
        let _ = std::fs::remove_file(&temp);
        return Err(e).with_context(|| format!("writing {}", path.display()));
    }
    Ok(ClickSummary { onsets, samples: total, duration: f64::from(total) / f64::from(track.rate) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_and_rates_parse() {
        assert_eq!(parse_frame_list("91, 76,119,76", 200).unwrap(), [76, 91, 119]);
        assert_eq!(parse_frame_list("10-12,20", 200).unwrap(), [10, 11, 12, 20]);
        assert!(parse_frame_list("", 200).is_err() && parse_frame_list("-3", 200).is_err() && parse_frame_list("5-2", 200).is_err());
        assert!(parse_frame_list("0-4294967295", 200).is_err() && parse_frame_list("10-200", 200).is_err());
        assert_eq!(parse_fps("25").unwrap(), (25, 1));
        assert_eq!(parse_fps("24000/1001").unwrap(), (24000, 1001));
        assert!(parse_fps("0").is_err() && parse_fps("25/0").is_err() && parse_fps("x").is_err());
    }
}
