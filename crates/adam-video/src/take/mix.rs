//! Optional delivery checks for the 48 kHz score clock. State is continuous
//! across decoder packets and independent of the take's RMS windows.
use serde::Serialize;
use std::f64::consts::PI;

#[derive(Debug, Serialize, PartialEq)]
pub struct MixSummary {
    pub integrated_lufs: Option<f64>,
    pub blocks: usize,
    pub gated_blocks: usize,
    pub peak_4x: f64,
    pub peak_4x_dbfs: Option<f64>,
    /// Time in quarter samples, relative to the first decoded sample.
    pub peak_4x_quarter: u64,
    pub peak_channel: usize,
    pub correlation: Option<f64>,
    pub mono_rms: f64,
}

const STEP: u64 = 4800;

// ITU-R BS.1770-5, Annex 1, Tables 1 and 2. The two biquads use
// transposed direct form II. These coefficients apply only at 48 kHz.
#[derive(Default)]
struct Weight {
    shelf: [f64; 2],
    high_pass: [f64; 2],
}

impl Weight {
    fn apply(&mut self, x: f64) -> f64 {
        let v = 1.53512485958697 * x + self.shelf[0];
        self.shelf[0] = -2.69169618940638 * x + 1.69065929318241 * v + self.shelf[1];
        self.shelf[1] = 1.19839281085285 * x - 0.73248077421585 * v;
        let y = v + self.high_pass[0];
        self.high_pass[0] = -2. * v + 1.99004745483398 * y + self.high_pass[1];
        self.high_pass[1] = v - 0.99007225036621 * y;
        y
    }
}

fn gated(blocks: &[f64]) -> (usize, Option<f64>) {
    let absolute = 10_f64.powf((-70. + 0.691) / 10.);
    let average = |threshold: f64| {
        let mut count = 0;
        let mut total = 0.;
        for &energy in blocks {
            if energy > threshold {
                count += 1;
                total += energy;
            }
        }
        (count, total / count.max(1) as f64)
    };
    let (_, first) = average(absolute);
    let (count, energy) = average(absolute.max(first * 0.1));
    (count, (count > 0).then(|| -0.691 + 10. * energy.log10()))
}

// Three interpolated points between adjacent samples. Blackman-windowed
// sinc, with each phase normalized independently for unity DC response.
const TAPS: usize = 32;
const HALF: usize = TAPS / 2;

fn phases() -> [[f64; TAPS]; 3] {
    [0.25, 0.5, 0.75].map(|fraction| {
        let mut taps = std::array::from_fn(|i| {
            let x = PI * (i as f64 - (HALF - 1) as f64 - fraction);
            let u = x / HALF as f64;
            (x.sin() / x) * (0.42 + 0.5 * u.cos() + 0.08 * (2. * u).cos())
        });
        let sum: f64 = taps.iter().sum();
        for tap in &mut taps {
            *tap /= sum;
        }
        taps
    })
}

#[derive(Default)]
struct Peak {
    value: f64,
    quarter: u64,
    channel: usize,
}

impl Peak {
    fn check(&mut self, sample: f64, quarter: u64, channel: usize) {
        let value = sample.abs();
        if value > self.value || (value == self.value && (quarter, channel) < (self.quarter, self.channel)) {
            *self = Self { value, quarter, channel };
        }
    }
}

pub(crate) struct Meter {
    channels: usize,
    weights: [Weight; 2],
    slices: [f64; 4],
    blocks: Vec<f64>,
    squares: [f64; 2],
    left: f64,
    product: f64,
    mono: f64,
    peak: Peak,
    kernel: [[f64; TAPS]; 3],
    ring: [[f64; TAPS * 2]; 2],
}

impl Meter {
    pub(crate) fn new(channels: u16) -> Self {
        Self {
            channels: usize::from(channels),
            weights: Default::default(),
            slices: [0.; 4],
            blocks: vec![],
            squares: [0.; 2],
            left: 0.,
            product: 0.,
            mono: 0.,
            peak: Peak::default(),
            kernel: phases(),
            ring: [[0.; TAPS * 2]; 2],
        }
    }

    fn interpolate(&mut self, frame: u64, channel: usize, sample: f64) {
        // Double the ring to give each dot product a contiguous window.
        let slot = frame as usize % TAPS;
        let ring = &mut self.ring[channel];
        ring[slot] = sample;
        ring[slot + TAPS] = sample;
        if let Some(start) = frame.checked_sub(HALF as u64) {
            let values = &ring[slot + 1..slot + 1 + TAPS];
            for (p, taps) in self.kernel.iter().enumerate() {
                let v = values.iter().zip(taps).map(|(x, k)| x * k).sum();
                self.peak.check(v, start * 4 + p as u64 + 1, channel);
            }
        }
    }

    pub(crate) fn add(&mut self, frame: u64, channel: usize, sample: f64) {
        self.peak.check(sample, 4 * frame, channel);
        self.interpolate(frame, channel, sample);
        self.squares[channel] += sample * sample;
        if channel == 0 {
            self.left = sample;
        } else {
            self.product += self.left * sample;
            self.mono += ((self.left + sample) * 0.5).powi(2);
        }

        // Every complete 100 ms slice ends one 400 ms block after the first three.
        self.slices[3] += self.weights[channel].apply(sample).powi(2);
        if channel + 1 == self.channels && (frame + 1).is_multiple_of(STEP) {
            if frame + 1 >= 4 * STEP {
                self.blocks.push(self.slices.iter().sum::<f64>() / (4 * STEP) as f64);
            }
            self.slices.rotate_left(1);
            self.slices[3] = 0.;
        }
    }

    pub(crate) fn finish(mut self, count: u64) -> MixSummary {
        // Supply future samples as zeros. Only evaluate points strictly
        // between the first and last samples and never pad the loudness gate.
        for frame in count..count + HALF as u64 - 1 {
            for channel in 0..self.channels {
                self.interpolate(frame, channel, 0.);
            }
        }
        let (gated_blocks, integrated_lufs) = gated(&self.blocks);
        let norm = (self.squares[0] * self.squares[1]).sqrt();
        let mono = if self.channels == 1 { self.squares[0] } else { self.mono };
        MixSummary {
            integrated_lufs,
            blocks: self.blocks.len(),
            gated_blocks,
            peak_4x: self.peak.value,
            peak_4x_dbfs: (self.peak.value > 0.).then(|| 20. * self.peak.value.log10()),
            peak_4x_quarter: self.peak.quarter,
            peak_channel: self.peak.channel,
            correlation: (norm > 0.).then(|| (self.product / norm).clamp(-1., 1.)),
            mono_rms: (mono / count as f64).sqrt(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_gates_use_linear_energy() {
        let (count, lufs) = gated(&[1., 0.5, 0.01, 1e-8, 0.]);
        assert_eq!(count, 2);
        assert_eq!(lufs, Some(-0.691 + 10. * 0.75_f64.log10()));
        assert_eq!(gated(&[0., 1e-8]), (0, None));
    }

    #[test]
    fn final_interval_counts_even_in_a_two_sample_clip() {
        let mut meter = Meter::new(1);
        meter.add(0, 0, 1.);
        meter.add(1, 0, 1.);
        let result = meter.finish(2);
        assert!(result.peak_4x > 1.25);
        assert_eq!(result.peak_4x_quarter, 2);
        assert_eq!(result.integrated_lufs, None);
        assert_eq!(result.correlation, None);
        assert_eq!(result.mono_rms, 1.);
    }
}
