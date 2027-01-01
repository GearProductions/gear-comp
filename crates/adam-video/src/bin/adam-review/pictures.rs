//! Optional delivery readback against the very same samples as the review writer.
//! RGB is in display code values. One row of decoded floats per worker suffices.
use adam_video::{RawFrame, ReviewReader};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::Path;

#[derive(Default, Clone, Copy)]
struct Error {
    sum: f64,
    absolute: f64,
    squared: f64,
    peak: f64,
}

impl Error {
    fn add(&mut self, other: Self) {
        self.sum += other.sum;
        self.absolute += other.absolute;
        self.squared += other.squared;
        self.peak = self.peak.max(other.peak);
    }

    fn result(self, count: f64) -> Value {
        json!({
            "bias": self.sum / count, "mae": self.absolute / count,
            "rmse": (self.squared / count).sqrt(), "max_abs": self.peak
        })
    }
}

type Channels = [Error; 4];

fn difference(reference: &[f32], decoded: &[f32]) -> Channels {
    let mut row = Channels::default();
    for (a, b) in reference.as_chunks::<4>().0.iter().zip(decoded.as_chunks::<4>().0) {
        for c in 0..4 {
            let e = f64::from(b[c]) - f64::from(a[c]);
            row[c].sum += e;
            row[c].absolute += e.abs();
            row[c].squared += e * e;
            row[c].peak = row[c].peak.max(e.abs());
        }
    }
    row
}

fn rgb(channels: Channels) -> Error {
    let mut error = Error::default();
    for &c in &channels[..3] {
        error.add(c);
    }
    error
}

fn measure(frame: &RawFrame, reference: &[f32], rows: &mut Vec<Channels>) -> Result<Channels> {
    let stride = frame.width as usize * 4;
    ensure!(stride != 0 && reference.len() == stride * frame.height as usize, "decoded picture size changed");
    reference
        .par_chunks_exact(stride)
        .enumerate()
        .map_init(
            || vec![0.0; stride],
            |line, (y, source)| {
                frame.span(y, 0, line);
                difference(source, line)
            },
        )
        .collect_into_vec(rows);
    // Always fold in scanline order, independent of the number of threads.
    let mut picture = Channels::default();
    for row in rows.iter() {
        for c in 0..4 {
            picture[c].add(row[c]);
        }
    }
    ensure!(picture.iter().all(|e| e.squared.is_finite()), "non-finite picture samples");
    Ok(picture)
}

pub(super) struct Measurement<'a> {
    reader: ReviewReader,
    path: &'a Path,
    alpha: bool,
    rows: Vec<Channels>,
    total: Channels,
    worst: Option<(usize, f64)>,
}

impl<'a> Measurement<'a> {
    pub(super) fn open(path: &'a Path, dimensions: (u32, u32), count: u32, fps: [i32; 2], alpha: bool) -> Result<Self> {
        let reader = ReviewReader::open(path, fps).with_context(|| path.display().to_string())?;
        let info = reader.info();
        ensure!((info.width, info.height) == dimensions, "wrong decoded dimensions in {}", path.display());
        ensure!(info.frames > 0 && info.frames as u32 == count, "wrong decoded picture count in {}", path.display());
        ensure!(!alpha || info.has_alpha, "missing alpha in {}", path.display());
        Ok(Self { reader, path, alpha, rows: Vec::new(), total: Channels::default(), worst: None })
    }

    pub(super) fn push(&mut self, index: usize, reference: &[f32]) -> Result<()> {
        let i = i32::try_from(index + 1)?;
        let place = || format!("measuring {} at frame {i}", self.path.display());
        let decoded = self.reader.picture().with_context(place)?.context("missing decoded picture").with_context(place)?;
        ensure!((decoded.width, decoded.height) == (self.reader.info().width, self.reader.info().height), "{}: dimensions changed", place());
        let picture = measure(&decoded, reference, &mut self.rows).with_context(place)?;
        for (sum, e) in self.total.iter_mut().zip(picture) {
            sum.add(e);
        }
        let squared = rgb(picture).squared;
        if self.worst.is_none_or(|(_, old)| squared > old) {
            self.worst = Some((index, squared));
        }
        Ok(())
    }

    pub(super) fn result(mut self) -> Result<Value> {
        ensure!(self.reader.picture()?.is_none(), "unexpected extra picture in {}", self.path.display());
        let info = self.reader.info();
        let pixels = u64::from(info.width) * u64::from(info.height);
        let count = pixels.checked_mul(info.frames as u64).context("too many pixels")?;
        let (index, squared) = self.worst.context("no measured frames")?;
        let [red, green, blue, alpha] = self.total;
        let mut out = json!({
            "frames": info.frames, "pixels": count,
            "stream": { "format": info.pix_fmt, "chroma": info.chroma, "matrix": info.matrix, "range": info.range,
                        "transfer": info.transfer, "primaries": info.primaries },
            "rgb": rgb(self.total).result(3.0 * count as f64),
            "red": red.result(count as f64), "green": green.result(count as f64), "blue": blue.result(count as f64),
            "worst_rgb": { "index": index, "rmse": (squared / (3.0 * pixels as f64)).sqrt() },
        });
        if self.alpha {
            out["alpha"] = alpha.result(count as f64);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channels_are_signed_decoded_minus_plate_and_alpha_is_separate() {
        let channels = difference(&[0.0, 0.75, 0.25, 1.0, 0.5, 0.25, 0.0, 0.0], &[0.25, 0.25, 0.25, 0.0, 0.25, 0.25, 0.0, 1.0]);
        assert_eq!(channels[0].result(2.0), json!({"bias":0.0, "mae":0.25, "rmse":0.25, "max_abs":0.25}));
        assert_eq!(channels[1].sum, -0.5);
        assert_eq!(channels[3].peak, 1.0);
        let all = rgb(channels);
        assert_eq!(all.peak, 0.5);
        assert_eq!(all.result(6.0)["rmse"], 0.25);
        assert_eq!(all.absolute, 1.0);
    }
}
