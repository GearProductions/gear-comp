//! Recorded sounds on the score clock. A take that advances one source sample per mix
//! sample plays the file as it is. Any other goes through a tapered sinc. Each output
//! sample depends only on its own position, so blocks and threads cannot change it.
use super::{read_wav, samples, smooth, Math, ReviewScore, HZ, PCM_MAX, WAV_BUFFER};
use anyhow::{ensure, Context, Result};
use hound::Sample;
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    collections::HashMap,
    f64::consts::PI,
    io::Read,
    ops::Range,
    path::{Path, PathBuf},
};

/// Source samples, counting each channel, one score may hold in memory (1 GiB).
const MAX_HELD: usize = 1 << 28;
/// Mix samples computed by one task.
const SPLIT: usize = 512;
/// Zero crossings on each side of the sinc, and table steps between two of them.
const SIDE: usize = 64;
const FINE: usize = 1024;
/// Cutoff relative to the lower Nyquist limit of source and mix, and the Kaiser taper.
/// Designed to pass 90 % of that limit and to be about 100 dB down at the limit.
const CUTOFF: f64 = 0.95;
const BETA: f64 = 10.;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Recording {
    frame: u32,
    #[serde(default)]
    offset: u32,
    file: PathBuf,
    #[serde(default)]
    source_in: u32,
    duration_ms: f64,
    #[serde(default = "one")]
    speed: f64,
    #[serde(default)]
    gain_db: f64,
    #[serde(default)]
    muted: bool,
    #[serde(default)]
    pan: f64,
    #[serde(default)]
    attack_ms: f64,
    #[serde(default)]
    release_ms: f64,
    #[serde(default)]
    send: f64,
}

fn one() -> f64 {
    1.
}

/// One file. Store the stretches its takes read back to back in file order.
struct Source {
    path: PathBuf,
    spec: hound::WavSpec,
    frames: usize,
    used: Vec<Range<usize>>,
    packed: usize,
    /// PCM in 24-bit steps, which f32 holds exactly, or the file's own floats.
    data: Vec<f32>,
}

impl Source {
    fn open(path: &Path) -> Result<Self> {
        let wav = read_wav(path, 8192)?;
        let spec = wav.spec();
        let format = match spec.sample_format {
            hound::SampleFormat::Int => matches!(spec.bits_per_sample, 16 | 24),
            hound::SampleFormat::Float => spec.bits_per_sample == 32,
        };
        ensure!(
            format && matches!(spec.channels, 1 | 2) && (8000..=384_000).contains(&spec.sample_rate),
            "{}: expected a mono or stereo WAV in PCM16, PCM24 or 32-bit float, at 8 to 384 kHz",
            path.display()
        );
        Ok(Self { path: path.to_path_buf(), spec, frames: wav.duration() as usize, used: Vec::new(), packed: 0, data: Vec::new() })
    }

    fn channels(&self) -> usize {
        usize::from(self.spec.channels)
    }

    fn held(&self) -> usize {
        self.packed * self.channels()
    }

    /// Takes arrive in order of their first needed frame, including the filter wings.
    /// Return the number of skipped frames before this stretch.
    fn include(&mut self, used: Range<usize>) -> usize {
        if let Some(last) = self.used.last_mut() {
            if used.start <= last.end {
                self.packed += used.end.saturating_sub(last.end);
                last.end = last.end.max(used.end);
                return last.end - self.packed;
            }
        }
        let skipped = used.start - self.packed;
        self.packed += used.len();
        self.used.push(used);
        skipped
    }

    /// Full scale of the mix for one unit of `data`.
    fn unit(&self) -> f64 {
        match self.spec.sample_format {
            hound::SampleFormat::Int => 1. / PCM_MAX,
            hound::SampleFormat::Float => 1.,
        }
    }

    fn load(&mut self) -> Result<()> {
        let channels = self.channels();
        // Avoid reading a large buffer at every seek for many tiny takes.
        let capacity = (self.held() / self.used.len() * 4).clamp(8192, WAV_BUFFER);
        let wav = read_wav(&self.path, capacity)?;
        ensure!(wav.spec() == self.spec && wav.duration() as usize == self.frames, "the file changed during the run");
        // Hound 3.5.1 can decode 24 bits in four bytes, but WavReader::seek
        // assumes three. At this point the reader is at the start of the data
        // chunk. Its byte length and the validated sample count give the stride.
        let samples = wav.len();
        let mut reader = wav.into_inner();
        reader.seek_relative(-8)?;
        let mut id = [0; 4];
        let mut length = [0; 4];
        reader.read_exact(&mut id)?;
        reader.read_exact(&mut length)?;
        ensure!(id == *b"data" && samples > 0, "missing WAV samples");
        let bytes = u32::from_le_bytes(length) / samples;
        ensure!((2..=4).contains(&bytes), "unsupported WAV sample width");
        let bits = self.spec.bits_per_sample;
        let format = self.spec.sample_format;
        self.data.reserve_exact(self.held());
        let mut position = 0;
        for used in &self.used {
            if used.start != position {
                reader.seek_relative((used.start - position) as i64 * channels as i64 * i64::from(bytes))?;
            }
            let count = used.len() * channels;
            if format == hound::SampleFormat::Float {
                for i in 0..count {
                    let v = f32::read(&mut reader, format, bytes as u16, bits)?;
                    ensure!(v.is_finite(), "sample {} is not a finite number", used.start + i / channels);
                    self.data.push(v);
                }
            } else {
                let shift = 24 - bits;
                for _ in 0..count {
                    let v = i32::read(&mut reader, format, bytes as u16, bits)?;
                    // The lowest PCM code is one step past the mix's full scale.
                    self.data.push((v << shift).max(-(PCM_MAX as i32)) as f32);
                }
            }
            position = used.end;
        }
        Ok(())
    }
}

struct Take {
    source: usize,
    start: usize,
    end: usize,
    attack: usize,
    release: usize,
    from: usize,
    skipped: usize,
    /// Source samples per mix sample.
    step: f64,
    cutoff: f64,
    /// Source samples the sinc covers on each side. Zero plays the file as it is.
    reach: usize,
    /// Number of outputs until the same fractional source position may recur.
    period: usize,
    level: [f64; 2],
    send: f64,
}

impl Recording {
    fn prepare(&self, score: &ReviewScore, index: usize, source: &Source, total: usize) -> Result<Take> {
        let (start, length) = score.place(self.frame, self.offset, self.duration_ms, total)?;
        ensure!((0.25..=4.).contains(&self.speed), "speed must be in 0.25..=4");
        ensure!((-1.0..=1.).contains(&self.pan), "pan must be in -1..=1");
        ensure!((0.0..=1.).contains(&self.send), "send must be in 0..=1");
        ensure!(self.send == 0. || score.room_seconds > 0., "set room_seconds to use send");
        ensure!((0.0..=self.duration_ms).contains(&self.attack_ms), "attack_ms outside recording");
        ensure!((0.0..=self.duration_ms).contains(&self.release_ms), "release_ms outside recording");
        let from = self.source_in as usize;
        ensure!(from < source.frames, "source_in {from} is past the end of the file ({} samples)", source.frames);
        let step = f64::from(source.spec.sample_rate) * self.speed / HZ;
        let left = (source.frames - from) as f64;
        let last = (length - 1) as f64 * step;
        ensure!(last < left, "duration_ms runs past the end of the file, {:.3} ms after source_in at this speed", left / step / (HZ / 1000.));
        let (cutoff, reach) = if step == 1. {
            (1., 0)
        } else {
            let cutoff = CUTOFF / step.max(1.);
            (cutoff, (SIDE as f64 / cutoff) as usize)
        };
        let gain = score.math.channel_gain(self.gain_db, self.muted)? * source.unit();
        // Mono pans like a cue. Stereo is a balance on the same curve, untouched at centre.
        let mono = source.spec.channels == 1;
        let pan = [1. - self.pan, 1. + self.pan].map(|v| f64::sqrt(if mono { v * 0.5 } else { v.min(1.) }));
        // For example, 44.1 kHz to 48 kHz advances by 147 samples every
        // 160 outputs. A period is only a hint: the actual offset is checked
        // before each reuse to preserve the original floating-point result.
        let period = if reach == 0 { 0 } else { (1..=SPLIT / 2).find(|&n| (n as f64 * step).fract() == 0.).unwrap_or(0) };
        Ok(Take {
            source: index,
            start,
            end: start + length,
            attack: samples(self.attack_ms),
            release: samples(self.release_ms),
            from,
            skipped: 0,
            step,
            cutoff,
            reach,
            period,
            level: pan.map(|v| v * gain),
            // the room takes the mean of the two channels
            send: self.send * gain * 0.5,
        })
    }
}

struct Weights {
    first: f64,
    values: Vec<f64>,
}

impl Take {
    fn needed(&self, frames: usize) -> Range<usize> {
        if self.reach == 0 {
            return self.from..self.from + (self.end - self.start);
        }
        let last = (self.end - self.start - 1) as f64 * self.step;
        self.from.saturating_sub(self.reach)..(self.from + last as usize + self.reach + 2).min(frames)
    }

    fn add(&self, source: &Source, kernel: &[f64], base: usize, mix: &mut [[f64; 3]]) {
        let start = self.start.max(base);
        let end = self.end.min(base + mix.len());
        if start >= end {
            return;
        }
        let len = self.end - self.start;
        // Visit equal phases together within this worker's chunk. Each output
        // remains independent, and takes still add to it in their original order.
        let repeat = self.period > 0 && end - start > self.period;
        let stride = if repeat { self.period } else { 1 };
        let mut row = repeat.then(|| Weights { first: f64::NAN, values: Vec::with_capacity(2 * self.reach + 2) });
        for phase in 0..stride {
            for at in (start + phase..end).step_by(stride) {
                let i = at - self.start;
                let dst = &mut mix[at - base];
                let [a, b] = self.read(source, kernel, i, row.as_mut());
                let mut fade = 1.;
                if i < self.attack {
                    fade *= smooth(i as f64 / self.attack as f64);
                }
                if i >= len - self.release {
                    fade *= smooth((len - i - 1) as f64 / self.release as f64);
                }
                dst[0] += fade * self.level[0] * a;
                dst[1] += fade * self.level[1] * b;
                dst[2] += fade * self.send * (a + b);
            }
        }
    }

    /// Left and right of the source at sample `i` of the take. Silence surrounds the file.
    fn read(&self, source: &Source, kernel: &[f64], i: usize, row: Option<&mut Weights>) -> [f64; 2] {
        let ch = source.channels();
        let held = |at: Range<usize>| &source.data[(at.start - self.skipped) * ch..(at.end - self.skipped) * ch];
        if self.reach == 0 {
            let frame = held(self.from + i..self.from + i + 1);
            return [f64::from(frame[0]), f64::from(frame[ch - 1])];
        }
        let t = i as f64 * self.step;
        let whole = t as usize;
        let n = self.from + whole;
        let from = n.saturating_sub(self.reach);
        let to = (n + self.reach + 2).min(source.frames);
        let first = from as f64 - n as f64 - (t - whole as f64);
        let scale = self.cutoff * FINE as f64;
        let weight = |k: usize| {
            let x = (first + k as f64).abs() * scale;
            let j = x as usize;
            kernel[j] + (kernel[j + 1] - kernel[j]) * (x - j as f64)
        };
        let mut sum = [0.; 2];
        let mut add = |frame: &[f32], h: f64| {
            sum[0] += h * f64::from(frame[0]);
            sum[1] += h * f64::from(frame[ch - 1]);
        };
        let frames = held(from..to).chunks_exact(ch);
        if let Some(row) = row {
            // At either file edge we may see only part of the filter.
            if row.first != first || row.values.len() < frames.len() {
                row.first = first;
                row.values.clear();
                row.values.extend((0..frames.len()).map(weight));
            }
            for (frame, &h) in frames.zip(&row.values) {
                add(frame, h);
            }
        } else {
            for (k, frame) in frames.enumerate() {
                add(frame, weight(k));
            }
        }
        sum.map(|v| v * self.cutoff)
    }
}

/// One side of the Kaiser-tapered sinc. The zeros at the end cover the source sample
/// a take may read just past the taper.
fn kernel(math: Math) -> Vec<f64> {
    // the modified Bessel function of order zero, by its series
    let bessel = |x: f64| -> f64 {
        let (mut sum, mut term) = (1f64, 1f64);
        for k in 1..=32 {
            let r = x / f64::from(2 * k);
            term *= r * r;
            sum += term;
        }
        sum
    };
    let peak = bessel(BETA);
    let mut table = vec![0.; (SIDE + 1) * FINE + 1];
    table[0] = 1.;
    for (i, h) in table.iter_mut().enumerate().take(SIDE * FINE).skip(1) {
        let u = i as f64 / FINE as f64;
        let edge = u / SIDE as f64;
        *h = math.sin_cos(PI * u).0 / (PI * u) * bessel(BETA * (1. - edge * edge).sqrt()) / peak;
    }
    table
}

/// Every take of a score in order of start, with each file held once.
#[derive(Default)]
pub(super) struct Takes {
    takes: Vec<Take>,
    sources: Vec<Source>,
    /// Source of each path, as the job spells it and as the disk resolves it.
    files: HashMap<PathBuf, usize>,
    kernel: Vec<f64>,
    next: usize,
    playing: Vec<usize>,
}

impl Takes {
    /// Check the recordings against the cut and the headers of their files. Reads no sound.
    pub(super) fn plan(score: &ReviewScore, dir: &Path, output: &Path, total: usize) -> Result<Self> {
        let mut all = Self::default();
        for (i, recording) in score.recordings.iter().enumerate() {
            let take = all
                .source(dir.join(&recording.file), output)
                .and_then(|s| recording.prepare(score, s, &all.sources[s], total))
                .with_context(|| format!("recording {i}"))?;
            all.takes.push(take);
        }
        all.takes.sort_by_key(|t| t.start);
        // Plan reads separately. Mixing must keep score order for simultaneous takes.
        let mut order: Vec<_> = all.takes.iter_mut().collect();
        order.sort_unstable_by_key(|t| (t.source, t.from.saturating_sub(t.reach)));
        for take in order {
            let source = &mut all.sources[take.source];
            take.skipped = source.include(take.needed(source.frames));
        }
        Ok(all)
    }

    fn source(&mut self, path: PathBuf, output: &Path) -> Result<usize> {
        if let Some(&i) = self.files.get(&path) {
            return Ok(i);
        }
        let real = path.canonicalize().with_context(|| format!("reading {}", path.display()))?;
        let i = match self.files.get(&real) {
            Some(&i) => i,
            None => {
                // an export would replace the recording with the mix
                ensure!(!output.canonicalize().is_ok_and(|o| o == real), "{} is also the output", path.display());
                self.sources.push(Source::open(&path)?);
                self.sources.len() - 1
            }
        };
        self.files.insert(real, i);
        self.files.insert(path, i);
        Ok(i)
    }

    pub(super) fn len(&self) -> usize {
        self.takes.len()
    }

    /// Work in samples of a cue. Four source samples under the sinc count as one.
    pub(super) fn work(&self) -> u64 {
        self.takes.iter().map(|t| (t.end - t.start) as u64 * (1 + t.reach as u64 / 2)).sum()
    }

    pub(super) fn load(&mut self, math: Math) -> Result<()> {
        let held: usize = self.sources.iter().map(Source::held).sum();
        ensure!(held <= MAX_HELD, "the recordings need {held} source samples in memory, more than {MAX_HELD}: use shorter parts or trimmed files");
        if self.takes.iter().any(|t| t.reach > 0) {
            self.kernel = kernel(math);
        }
        for source in &mut self.sources {
            source.load().with_context(|| source.path.display().to_string())?;
        }
        Ok(())
    }

    /// Add the takes that play during this block. Blocks come in order.
    pub(super) fn add(&mut self, base: usize, mix: &mut [[f64; 3]]) {
        let end = base + mix.len();
        while self.takes.get(self.next).is_some_and(|t| t.start < end) {
            self.playing.push(self.next);
            self.next += 1;
        }
        if self.playing.is_empty() {
            return;
        }
        let all = &*self;
        mix.par_chunks_mut(SPLIT).enumerate().for_each(|(k, part)| {
            for &i in &all.playing {
                let take = &all.takes[i];
                take.add(&all.sources[take.source], &all.kernel, base + k * SPLIT, part);
            }
        });
        self.playing.retain(|&i| self.takes[i].end > end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_file_used_twice_is_held_once_without_the_gap() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("adam_takes_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub"))?;
        let spec = hound::WavSpec { channels: 2, sample_rate: 48_000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut wav = hound::WavWriter::create(dir.join("take.wav"), spec)?;
        for i in 0..2000i32 {
            wav.write_sample(i)?;
        }
        wav.finalize()?;
        let score: ReviewScore = serde_json::from_value(json!({
            "length":24,"fps":[24,1],"output":"mix.wav",
            "recordings":[
                {"frame":3,"file":"take.wav","source_in":400,"duration_ms":2},
                {"frame":1,"file":"sub/../take.wav","source_in":100,"duration_ms":1}
            ]
        }))?;
        let mut takes = Takes::plan(&score, &dir, &dir.join("mix.wav"), 48_000)?;
        takes.load(Math::Native)?;
        std::fs::remove_dir_all(&dir)?;
        assert_eq!(takes.takes.iter().map(|t| t.start).collect::<Vec<_>>(), [2000, 6000]);
        assert_eq!(takes.sources.len(), 1);
        let source = &takes.sources[0];
        assert_eq!(source.used, [100..148, 400..496]);
        assert_eq!((source.data.len(), source.data[0], source.data[287]), (288, 200. * 256., 991. * 256.));
        assert_eq!(takes.takes[1].read(source, &[], 0, None), [800. * 256., 801. * 256.]);
        Ok(())
    }

    #[test]
    fn packed_takes_match_the_whole_file_at_both_edges_and_overlap() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("adam_filter_wings_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("source.wav");
        let spec = hound::WavSpec { channels: 2, sample_rate: 44_100, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut wav = hound::WavWriter::create(&path, spec)?;
        for i in 0..12_000 {
            wav.write_sample((i % 79) as f32 / 128.)?;
        }
        wav.finalize()?;
        let score: ReviewScore = serde_json::from_value(json!({
            "length":24,"fps":[24,1],"output":"mix.wav",
            "recordings":[
                {"frame":0,"file":"source.wav","source_in":4000,"duration_ms":1},
                {"frame":0,"file":"source.wav","source_in":0,"duration_ms":1},
                {"frame":0,"file":"source.wav","source_in":5955,"duration_ms":1},
                {"frame":0,"file":"source.wav","source_in":4090,"duration_ms":1,"speed":4},
                {"frame":0,"file":"source.wav","source_in":73,"duration_ms":1}
            ]
        }))?;
        let mut takes = Takes::plan(&score, &dir, &dir.join("mix.wav"), 48_000)?;
        takes.load(Math::Portable)?;
        let mut dense = Source::open(&path)?;
        dense.include(0..6000);
        dense.load()?;
        std::fs::remove_dir_all(&dir)?;
        let source = &takes.sources[0];
        assert_eq!(source.used.len(), 3);
        assert!(source.held() < dense.held() / 4);
        assert_eq!(takes.takes.iter().map(|t| t.from).collect::<Vec<_>>(), [4000, 0, 5955, 4090, 73]);
        for take in &mut takes.takes {
            let packed: Vec<_> = (0..48).map(|i| take.read(source, &takes.kernel, i, None)).collect();
            take.skipped = 0;
            for (i, pair) in packed.iter().enumerate() {
                assert_eq!(*pair, take.read(&dense, &takes.kernel, i, None));
            }
        }
        Ok(())
    }

    #[test]
    fn reusing_exact_phases_matches_independent_reads_including_fades_and_file_edges() -> Result<()> {
        for (rate, channels, speed, period) in
            [(44_100, 2, 1., 160), (48_000, 1, 1., 0), (96_000, 2, 1., 1), (32_000, 1, 0.75, 2), (47_999, 2, 1., 0)]
        {
            let score: ReviewScore = serde_json::from_value(json!({
                "length":24,"fps":[24,1],"output":"mix.wav","room_seconds":0.4,
                "recordings":[{"frame":1,"offset":17,"file":"voice.wav","speed":speed,"duration_ms":500,
                    "attack_ms":12,"release_ms":21,"pan":0.2,"send":0.3}]
            }))?;
            let spec = hound::WavSpec { channels, sample_rate: rate, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
            let frames = (f64::from(rate) * speed / 2.) as usize;
            let source = Source {
                path: PathBuf::new(),
                spec,
                frames,
                used: Vec::new(),
                packed: frames,
                data: (0..frames * usize::from(channels)).map(|i| (i % 79) as f32 / 128.).collect(),
            };
            let mut take = score.recordings[0].prepare(&score, 0, &source, 48_000)?;
            assert_eq!(take.period, period);
            for math in [Math::Native, Math::Portable] {
                let kernel = kernel(math);
                let mut reference = vec![[0.12, -0.07, 0.3]; 28_000];
                let mut actual = reference.clone();
                take.period = 0;
                take.add(&source, &kernel, 0, &mut reference);
                take.period = period;
                for (i, dst) in actual.chunks_mut(SPLIT).enumerate() {
                    take.add(&source, &kernel, i * SPLIT, dst);
                }
                for (i, (cached, direct)) in actual.iter().zip(&reference).enumerate() {
                    assert_eq!(cached.map(f64::to_bits), direct.map(f64::to_bits), "{rate} Hz, output {i}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn padded_pcm24_uses_four_bytes_per_sample_for_both_seeks() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("adam_padded_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("source.wav");
        let spec = hound::WavSpec { channels: 1, sample_rate: 48_000, bits_per_sample: 24, sample_format: hound::SampleFormat::Int };
        let mut wav = hound::WavWriter::new_with_spec_ex(std::fs::File::create(&path)?, hound::WavSpecEx { spec, bytes_per_sample: 4 })?;
        for i in 0..1000 {
            wav.write_sample(i)?;
        }
        wav.finalize()?;
        let mut source = Source::open(&path)?;
        assert_eq!(source.include(2..10), 2);
        assert_eq!(source.include(400..422), 392);
        source.load()?;
        std::fs::remove_dir_all(&dir)?;
        assert_eq!(source.held(), 30);
        assert_eq!(source.data[0], 2.);
        assert_eq!(source.data[8], 400.);
        assert_eq!(source.data[29], 421.);
        Ok(())
    }

    #[test]
    fn float_errors_keep_file_positions_after_a_gap() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("adam_gap_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("source.wav");
        let spec = hound::WavSpec { channels: 2, sample_rate: 48_000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut wav = hound::WavWriter::create(&path, spec)?;
        for i in 0..20_000 {
            wav.write_sample(if matches!(i, 2000 | 16_013) { f32::NAN } else { 0. })?;
        }
        wav.finalize()?;
        let mut source = Source::open(&path)?;
        source.include(1..501);
        source.include(8000..9000);
        let error = source.load().unwrap_err();
        std::fs::remove_dir_all(&dir)?;
        assert_eq!(error.to_string(), "sample 8006 is not a finite number");
        Ok(())
    }
}
