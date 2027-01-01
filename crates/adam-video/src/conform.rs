//! Cut the original stereo mix at the inclusive film windows in a Gear Cut plan.
//! The picture count can differ from the selected duration on holds and transitions.
use crate::{
    extract::total,
    soundtrack::{mix, sample_count_at},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fs, io::BufWriter, path::Path};

#[derive(Deserialize)]
struct Plan {
    ok: bool,
    rate: f64,
    length: u32,
    selected: u32,
    windows: Vec<[u32; 2]>,
}

pub struct ConformedSound {
    pub frames: u32,
    pub fps: (i32, i32),
    pub samples: u32,
    pub bits: u16,
}

/// Make a fresh review WAV from a whole-film mix. An explicit fraction is required
/// for non-integer rates: the plan's rate is a floating point number.
pub fn conform_soundtrack(plan: &Path, source: &Path, output: &Path, fps: Option<(i32, i32)>) -> Result<ConformedSound> {
    let text = fs::read_to_string(plan).with_context(|| format!("reading {}", plan.display()))?;
    let plan: Plan = serde_json::from_str(text.trim_start_matches('\u{feff}')).context("reading Gear Cut plan")?;
    ensure!(plan.ok && plan.selected > 0, "expected a successful, nonempty Gear Cut plan");
    ensure!(total(&plan.windows, plan.length)? == plan.selected, "plan windows disagree with selected frame count");
    ensure!(plan.rate > 0. && plan.rate <= 48_000., "invalid plan rate");
    let fps = match fps {
        Some((n, d)) => {
            ensure!(n > 0 && d > 0, "invalid frame rate");
            let rate = f64::from(n) / f64::from(d);
            // Accept the conventional decimal spellings (29.97 for 30000/1001, etc.).
            ensure!((rate - plan.rate).abs() <= rate * 0.000002 && rate <= 48_000., "--fps disagrees with plan rate");
            (n, d)
        }
        None => {
            ensure!(plan.rate.fract() == 0., "non-integer plan rate needs exact --fps, e.g. 30000/1001");
            (plan.rate as i32, 1)
        }
    };
    let mut wav = mix(source, plan.length, fps)?;
    let spec = wav.spec();
    let at = |f| sample_count_at(f, fps, spec.sample_rate);
    let summary = ConformedSound { frames: plan.selected, fps, samples: at(plan.selected)?, bits: spec.bits_per_sample };
    ensure!(output.extension().is_some_and(|s| s.eq_ignore_ascii_case("wav")), "expected a .wav output");
    let file = fs::File::create_new(output).with_context(|| format!("expected a new file at {}", output.display()))?;
    let result = (|| -> Result<()> {
        let mut out = hound::WavWriter::new(BufWriter::new(file), spec)?;
        let mut windows = plan.windows.into_iter().peekable();
        let mut frames = 0;
        while let Some([a, mut b]) = windows.next() {
            // Adjacent windows are continuous. Never round their internal join twice.
            while let Some([_, end]) = windows.next_if(|next| next[0] == b + 1) {
                b = end;
            }
            let start = at(a)?;
            let available = at(b + 1)? - start;
            let written = at(frames)?;
            frames += b + 1 - a;
            let needed = at(frames)? - written;
            wav.seek(start)?;
            let mut input = wav.samples::<i32>();
            let mut pair = [0; 2];
            // Round on the cumulative output clock. A fractional-rate splice can
            // use one fewer pair or repeat the last one, never audio from the gap.
            for i in 0..needed {
                if i < available {
                    for sample in &mut pair {
                        *sample = input.next().context("short WAV")??;
                    }
                }
                for sample in pair {
                    out.write_sample(sample)?;
                }
            }
        }
        Ok(out.finalize()?)
    })();
    if let Err(e) = result {
        let _ = fs::remove_file(output);
        return Err(e);
    }
    Ok(summary)
}
