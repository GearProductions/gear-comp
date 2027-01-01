//! Stereo cues on the review picture clock. Tones, noise and bowed or plucked strings.
//! Accumulate in short blocks so a long sparse job does not allocate the whole WAV.
use crate::{soundtrack::sample_count_at, temp_video_path};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    f64::consts::{PI, TAU},
    fs,
    io::{BufReader, BufWriter},
    path::{Path, PathBuf},
};

mod bow;
mod pluck;
mod recording;
use recording::{Recording, Takes};

const RATE: u32 = 48_000;
const HZ: f64 = RATE as f64;
const BLOCK: usize = 4096;
// Amortize file operations on shared storage for long sequential reads and writes.
const WAV_BUFFER: usize = 256 * 1024;
const PCM_MAX: f64 = 8_388_607.;
// Leave room for sub-LSB roundoff at full scale, but never saturate PCM.
const OVERLOAD: f64 = 1. + 0.5 / PCM_MAX;
/// Samples of cues and recordings one score may ask to compute (about a minute or two of work).
const MAX_WORK: u64 = 1 << 34;

fn read_wav(path: &Path, capacity: usize) -> Result<hound::WavReader<BufReader<fs::File>>> {
    fs::File::open(path)
        .map_err(hound::Error::from)
        .and_then(|file| hound::WavReader::new(BufReader::with_capacity(capacity, file)))
        .with_context(|| format!("reading {}", path.display()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewScore {
    pub length: u32,
    pub fps: [i32; 2],
    pub output: PathBuf,
    #[serde(default)]
    math: Math,
    #[serde(default)]
    gain_db: f64,
    #[serde(default)]
    room_seconds: f64,
    #[serde(default)]
    fade_out_ms: f64,
    #[serde(default)]
    cues: Vec<Cue>,
    #[serde(default)]
    recordings: Vec<Recording>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cue {
    frame: u32,
    #[serde(default)]
    offset: u32,
    hz: f64,
    end_hz: Option<f64>,
    bow: Option<Box<bow::Bow>>,
    pluck: Option<Box<pluck::Pluck>>,
    duration_ms: f64,
    gain_db: f64,
    #[serde(default)]
    muted: bool,
    #[serde(default)]
    pan: f64,
    #[serde(default)]
    attack_ms: f64,
    #[serde(default)]
    decay_ms: f64,
    #[serde(default)]
    release_ms: f64,
    #[serde(default)]
    phase: f64,
    #[serde(default)]
    bandwidth_hz: f64,
    #[serde(default)]
    seed: u32,
    #[serde(default)]
    send: f64,
}

#[derive(Debug, Default, PartialEq)]
pub struct ScoreSummary {
    pub cues: usize,
    pub recordings: usize,
    pub samples: u32,
    pub peak: f64,
    pub peak_sample: u32,
    pub rms: f64,
}

#[derive(Clone, Copy, PartialEq)]
pub enum ScoreMode {
    Check,
    Export,
    Verify,
}

// Keep existing mixes on their original platform math. Even one bit
// in a pole or rotation can change a later quantized sample.
#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Math {
    #[default]
    Native,
    Portable,
}

impl Math {
    fn gain(self, db: f64) -> Result<f64> {
        ensure!((-180.0..=24.).contains(&db), "gain_db must be in -180..=24");
        Ok(self.pow10(db / 20.))
    }

    // Keep validating the stored fader position even when the channel is silent.
    fn channel_gain(self, db: f64, muted: bool) -> Result<f64> {
        let level = self.gain(db)?;
        Ok(if muted { 0. } else { level })
    }

    fn pow10(self, x: f64) -> f64 {
        match self {
            Self::Native => 10f64.powf(x),
            Self::Portable => libm::pow(10., x),
        }
    }

    fn exp(self, x: f64) -> f64 {
        match self {
            Self::Native => x.exp(),
            Self::Portable => libm::exp(x),
        }
    }

    fn sin_cos(self, x: f64) -> (f64, f64) {
        match self {
            Self::Native => x.sin_cos(),
            Self::Portable => libm::sincos(x),
        }
    }
}

fn samples(ms: f64) -> usize {
    (ms * (HZ / 1000.)).round() as usize
}

fn smooth(x: f64) -> f64 {
    x * x * (3. - 2. * x)
}

struct Mode {
    math: Math,
    start: usize,
    end: usize,
    attack: usize,
    release: usize,
    decay: f64,
    level: f64,
    pan: [f64; 2],
    send: f64,
    hz: f64,
    slope: f64,
    phase: f64,
    seed: u32,
    pole: f64,
    noise: [f64; 2],
    bowed: Option<Box<bow::Voice>>,
    plucked: Option<pluck::Voice>,
}

impl Cue {
    fn prepare(&self, score: &ReviewScore, total: usize) -> Result<Mode> {
        let (start, length) = score.place(self.frame, self.offset, self.duration_ms, total)?;
        let end_hz = self.end_hz.unwrap_or(self.hz);
        ensure!([self.hz, end_hz].into_iter().all(|v| v > 0. && v < HZ / 2.), "hz and end_hz must be above 0 and below 24000");
        ensure!((-1.0..=1.).contains(&self.pan), "pan must be in -1..=1");
        ensure!((0.0..=1.).contains(&self.phase), "phase must be in 0..=1 cycles");
        ensure!((0.0..=HZ / 2.).contains(&self.bandwidth_hz), "bandwidth_hz must be in 0..=24000");
        ensure!(self.phase == 0. || self.bandwidth_hz == 0., "phase applies only to tones");
        ensure!(self.seed == 0 || self.bandwidth_hz > 0., "seed applies only to noise");
        if self.pluck.is_some() {
            ensure!(self.bow.is_none(), "choose either pluck or bow");
            ensure!(self.end_hz.is_none() && self.phase == 0. && self.bandwidth_hz == 0., "pluck cannot use end_hz, phase or bandwidth_hz");
        }
        if self.bow.is_some() {
            ensure!(self.end_hz.is_none() && self.phase == 0. && self.bandwidth_hz == 0., "bow cannot use end_hz, phase or bandwidth_hz");
        }
        ensure!((0.0..=1.).contains(&self.send), "send must be in 0..=1");
        ensure!(self.send == 0. || score.room_seconds > 0., "set room_seconds to use send");
        ensure!((0.0..=self.duration_ms).contains(&self.attack_ms), "attack_ms outside cue");
        ensure!((0.0..=self.duration_ms).contains(&self.release_ms), "release_ms outside cue");
        ensure!(self.decay_ms >= 0., "negative decay_ms");
        let pole = score.math.exp(-PI * self.bandwidth_hz / HZ);
        ensure!(self.bandwidth_hz == 0. || pole < 1., "bandwidth_hz is below numerical resolution");
        Ok(Mode {
            math: score.math,
            start,
            end: start + length,
            attack: samples(self.attack_ms),
            release: samples(self.release_ms),
            decay: if self.decay_ms == 0. { 1. } else { score.math.exp(-1000. / (self.decay_ms * HZ)) },
            level: score.math.channel_gain(self.gain_db, self.muted)?,
            pan: [((1. - self.pan) * 0.5).sqrt(), ((1. + self.pan) * 0.5).sqrt()],
            send: self.send,
            hz: self.hz,
            slope: (end_hz - self.hz) / length as f64,
            phase: self.phase,
            seed: self.seed,
            pole,
            noise: [0.; 2],
            plucked: self.pluck.as_ref().map(|p| p.prepare(self.hz, score.math)).transpose()?,
            bowed: self.bow.as_ref().map(|b| b.prepare(self.hz, length, score.math)).transpose()?,
        })
    }
}

fn random(seed: &mut u32) -> f64 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    f64::from(*seed as i32) / 2147483648.
}

impl Mode {
    fn add(&mut self, block: usize, mix: &mut [[f64; 3]]) {
        let start = self.start.max(block);
        let end = self.end.min(block + mix.len());
        let len = self.end - self.start;
        let strength = (1. - self.pole * self.pole).sqrt();
        // Integrate the linear sweep at the midpoint of each sample. Re-anchor
        // once per block to bound drift without trigonometry per sample.
        let t = (start - self.start) as f64;
        let (mut s, mut c) = self.math.sin_cos(TAU * (self.phase + t * (self.hz + self.slope * t * 0.5) / HZ));
        let offset = if self.pole == 1. { 0.5 } else { 0. };
        let (mut ds, mut dc) = self.math.sin_cos(TAU * (self.hz + self.slope * (t + offset)) / HZ);
        let (rs, rc) = self.math.sin_cos(TAU * self.slope / HZ);
        for (i, dst) in (start - self.start..end - self.start).zip(&mut mix[start - block..end - block]) {
            let value = if let Some(voice) = &mut self.bowed {
                voice.next(i)
            } else if let Some(voice) = &mut self.plucked {
                voice.next()
            } else if self.pole == 1. {
                let v = s;
                (s, c) = (s * dc + c * ds, c * dc - s * ds);
                v
            } else {
                // Rotate a damped pair driven by two independent noise samples. Keep
                // the variance independent of bandwidth as the resonance narrows.
                let [x, y] = self.noise;
                let a = self.pole * (dc * x - ds * y) + strength * random(&mut self.seed);
                let b = self.pole * (ds * x + dc * y) + strength * random(&mut self.seed);
                self.noise = [a, b];
                a
            };
            if self.slope != 0. {
                (ds, dc) = (ds * rc + dc * rs, dc * rc - ds * rs);
            }
            let mut v = value * self.level;
            if i < self.attack {
                v *= smooth(i as f64 / self.attack as f64);
            } else {
                self.level *= self.decay;
            }
            if i >= len - self.release {
                v *= smooth((len - i - 1) as f64 / self.release as f64);
            }
            dst[0] += v * self.pan[0];
            dst[1] += v * self.pan[1];
            dst[2] += v * self.send;
        }
    }
}

// A damped, orthogonal feedback network. Each path loses 60 dB in the requested
// time at low frequencies. Different projections of the return feed left and right.
struct Room {
    lines: [Vec<f64>; 8],
    pos: [usize; 8],
    low: [f64; 8],
    feedback: [f64; 8],
    rumble: f64,
}

impl Room {
    fn new(seconds: f64, math: Math) -> Self {
        let delays = [1277, 1543, 1789, 1987, 2239, 2459, 2819, 3259];
        Self {
            lines: delays.map(|d| vec![0.; d]),
            feedback: delays.map(|d| math.pow10(-3. * d as f64 / (HZ * seconds))),
            pos: [0; 8],
            low: [0.; 8],
            rumble: 0.,
        }
    }

    fn process(&mut self, v: &mut [f64; 3]) {
        self.rumble += 0.012 * (v[2] - self.rumble);
        if self.rumble.abs() < 1e-40 {
            self.rumble = 0.;
        }
        let mut a = std::array::from_fn::<_, 8, _>(|i| self.lines[i][self.pos[i]]);
        for step in [1, 2, 4] {
            for block in a.chunks_exact_mut(step * 2) {
                for i in 0..step {
                    (block[i], block[i + step]) = (block[i] + block[i + step], block[i] - block[i + step]);
                }
            }
        }
        let scale = 1. / 8f64.sqrt();
        v[0] += scale * a[1];
        v[1] += scale * a[2];
        for (i, tap) in a.into_iter().enumerate() {
            self.low[i] += 0.52 * (tap - self.low[i]);
            if self.low[i].abs() < 1e-40 {
                self.low[i] = 0.;
            }
            self.lines[i][self.pos[i]] = scale * (v[2] - self.rumble + self.low[i] * self.feedback[i]);
            self.pos[i] += 1;
            if self.pos[i] == self.lines[i].len() {
                self.pos[i] = 0;
            }
        }
    }
}

// A lane keeps the oscillator state of its own cues. Reduce the four buffers in
// the same order regardless of the number of threads. The room runs only once.
#[derive(Default)]
struct Lane {
    active: Vec<Mode>,
    mix: Vec<[f64; 3]>,
}

impl Lane {
    fn fill(&mut self, base: usize, n: usize) {
        self.mix.resize(n, [0.; 3]);
        self.mix.fill([0.; 3]);
        self.active.retain_mut(|mode| {
            mode.add(base, &mut self.mix);
            mode.end > base + n
        });
    }
}

impl ReviewScore {
    /// First sample and length of a sound that starts `offset` samples into picture `frame`.
    fn place(&self, frame: u32, offset: u32, duration_ms: f64, total: usize) -> Result<(usize, usize)> {
        let [n, d] = self.fps;
        ensure!(frame < self.length, "frame {frame} outside the cut");
        let boundary = sample_count_at(frame, (n, d), RATE)?;
        let next = sample_count_at(frame + 1, (n, d), RATE)?;
        ensure!(offset < next - boundary, "offset outside frame {frame}");
        let start = (boundary + offset) as usize;
        let length = samples(duration_ms);
        ensure!(length > 0 && length <= total - start, "duration_ms must fit in the cut and span at least one sample");
        Ok((start, length))
    }

    /// Validate and measure the actual mix. Only Export writes a destination.
    pub fn run(&self, dir: &Path, mode: ScoreMode) -> Result<ScoreSummary> {
        self.run_inner(dir, mode, false, |_| Ok(()))
    }

    /// Render to a new name. Even a file created during rendering is left intact.
    pub fn export_new(&self, dir: &Path) -> Result<ScoreSummary> {
        self.run_inner(dir, ScoreMode::Export, true, |_| Ok(()))
    }

    /// Audition unsaved edits. Use the same mix and overload check as a PCM24 export,
    /// then round it to a stereo PCM16 WAV in memory for the system sound device.
    /// Limit this one operation to five minutes (about 58 MB).
    pub fn preview_wav(&self, dir: &Path) -> Result<(ScoreSummary, Vec<u8>)> {
        let [n, d] = self.fps;
        ensure!(sample_count_at(self.length, (n, d), RATE)? <= RATE * 300, "preview limited to five minutes");
        let mut bytes = vec![];
        let spec = hound::WavSpec { channels: 2, sample_rate: RATE, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut writer = hound::WavWriter::new(std::io::Cursor::new(&mut bytes), spec)?;
        let summary = self.run_inner(dir, ScoreMode::Check, false, |v| {
            let sample = ((v + 128) >> 8).min(i32::from(i16::MAX)) as i16;
            Ok(writer.write_sample(sample)?)
        })?;
        writer.finalize()?;
        Ok((summary, bytes))
    }

    fn run_inner(&self, dir: &Path, mode: ScoreMode, new_only: bool, check: impl FnMut(i32) -> Result<()>) -> Result<ScoreSummary> {
        let output = dir.join(&self.output);
        ensure!(output.extension().is_some_and(|s| s.eq_ignore_ascii_case("wav")), "expected .wav output");
        let [n, d] = self.fps;
        let total = sample_count_at(self.length, (n, d), RATE)?;
        ensure!(total > 0, "empty cut");
        ensure!(u64::from(total) * 6 < u64::from(u32::MAX) - 1024, "score too long for a WAV");
        ensure!(!self.cues.is_empty() || !self.recordings.is_empty(), "empty score");
        ensure!((0.0..=20.).contains(&self.room_seconds), "room_seconds must be in 0..=20");
        ensure!(self.fade_out_ms >= 0. && samples(self.fade_out_ms) <= total as usize, "fade_out_ms outside cut");
        let master = self.math.gain(self.gain_db)?;
        ensure!(self.cues.iter().filter(|c| c.bow.is_some()).count() <= 1024, "at most 1024 bowed cues in a score");
        ensure!(self.cues.iter().filter(|c| c.pluck.is_some()).count() <= 4096, "at most 4096 plucked cues in a score");
        let mut modes = self
            .cues
            .iter()
            .enumerate()
            .map(|(i, cue)| cue.prepare(self, total as usize).with_context(|| format!("cue {i}")))
            .collect::<Result<Vec<_>>>()?;
        modes.sort_by_key(|m| m.start);
        let mut takes = Takes::plan(self, dir, &output, total as usize)?;
        // the samples summed: a few kilobytes of score could ask for days of work
        let work = modes.iter().map(|m| {
            let weight = if m.bowed.is_some() { 16 } else if m.plucked.is_some() { 32 } else { 1 };
            (m.end - m.start) as u64 * weight
        }).sum::<u64>() + takes.work();
        ensure!(work <= MAX_WORK, "the cues and recordings add up to {work} samples to compute, more than {MAX_WORK}: fewer or shorter ones");
        takes.load(self.math)?;
        let spec = hound::WavSpec { channels: 2, sample_rate: RATE, bits_per_sample: 24, sample_format: hound::SampleFormat::Int };
        if mode == ScoreMode::Check {
            return self.render(modes, takes, total, master, check);
        }
        if mode == ScoreMode::Verify {
            let mut reader = read_wav(&output, WAV_BUFFER)?;
            ensure!(reader.spec() == spec && reader.duration() == total, "expected {total} stereo samples at 48 kHz, PCM24");
            let mut samples = reader.samples::<i32>();
            let mut i = 0u32;
            return self.render(modes, takes, total, master, |v| {
                let actual = samples.next().context("short WAV")??;
                ensure!(v == actual, "WAV differs at sample {}, channel {}", i / 2, i % 2);
                i += 1;
                Ok(())
            });
        }

        // a fresh name: one a killed run left (a process id Windows gave again) is never reused nor removed
        let base = temp_video_path(&output);
        let (tmp, file) = (0..100)
            .map(|k| if k == 0 { base.clone() } else { base.with_extension(format!("{k}.wav")) })
            .find_map(|t| fs::File::create_new(&t).ok().map(|f| (t, f)))
            .with_context(|| format!("creating {}", base.display()))?;
        let result = (|| {
            let mut writer = hound::WavWriter::new(BufWriter::with_capacity(WAV_BUFFER, file), spec)?;
            let summary = self.render(modes, takes, total, master, |v| Ok(writer.write_sample(v)?))?;
            writer.finalize()?;
            let published =
                if new_only { adam_core::platform::rename_new(&tmp, &output) } else { adam_core::platform::rename_replacing(&tmp, &output) };
            published.with_context(|| format!("publishing {}", output.display()))?;
            Ok(summary)
        })();
        if result.is_err() || new_only {
            let _ = fs::remove_file(tmp);
        }
        result
    }

    fn render(&self, modes: Vec<Mode>, mut takes: Takes, total: u32, master: f64, mut write: impl FnMut(i32) -> Result<()>) -> Result<ScoreSummary> {
        let mut stats = ScoreSummary { cues: modes.len(), recordings: takes.len(), samples: total, ..Default::default() };
        let mut first_clip: Option<usize> = None;
        let total = total as usize;
        let fade = samples(self.fade_out_ms);
        let mut room = (self.room_seconds > 0.).then(|| Room::new(self.room_seconds, self.math));
        let work: u64 = modes.iter().map(|m| (m.end - m.start) as u64).sum();
        let lanes = if work > 20 * total as u64 && work > 2_000_000 { 4 } else { 1 };
        let mut workers: Vec<_> = (0..lanes).map(|_| Lane::default()).collect();
        let mut pending = modes.into_iter().enumerate().peekable();
        for base in (0..total).step_by(BLOCK) {
            let n = BLOCK.min(total - base);
            while let Some((i, mode)) = pending.next_if(|(_, m)| m.start < base + n) {
                workers[i % lanes].active.push(mode);
            }
            if lanes == 1 {
                workers[0].fill(base, n);
            } else {
                workers.par_iter_mut().for_each(|lane| lane.fill(base, n));
            }
            let (first, rest) = workers.split_first_mut().unwrap();
            for lane in rest {
                for (v, add) in first.mix.iter_mut().zip(&lane.mix) {
                    for j in 0..3 {
                        v[j] += add[j];
                    }
                }
            }
            // After the cues, whose own sum stays the same with or without recordings.
            takes.add(base, &mut first.mix);
            for (i, v) in first.mix.iter_mut().enumerate() {
                if let Some(room) = &mut room {
                    room.process(v);
                }
                let left = total - base - i - 1;
                let level = if left < fade { master * smooth(left as f64 / fade as f64) } else { master };
                for sample in [v[0] * level, v[1] * level] {
                    if sample.abs() >= OVERLOAD && first_clip.is_none() {
                        first_clip = Some(base + i);
                    }
                    if sample.abs() > stats.peak {
                        stats.peak = sample.abs();
                        stats.peak_sample = (base + i) as u32;
                    }
                    stats.rms += sample * sample;
                    if stats.peak < OVERLOAD {
                        write((sample * PCM_MAX).round() as i32)?;
                    }
                }
            }
        }
        stats.rms = (stats.rms / (2. * total as f64)).sqrt();
        ensure!(
            stats.peak < OVERLOAD,
            "mix clips from sample {} (peak at sample {}). Lower gain_db by at least {:.2} dB",
            first_clip.unwrap_or(stats.peak_sample as usize),
            stats.peak_sample,
            (2000. * stats.peak.log10()).ceil() / 100.
        );
        Ok(stats)
    }
}
