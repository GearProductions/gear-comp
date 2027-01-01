//! Velocity at a pickup after releasing a stretched string from rest.
//! A bank of damped rotations advances continuously across mixer blocks.
use super::{Math, HZ, PI, TAU};
use anyhow::{ensure, Result};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pluck {
    position: f64,
    width: Option<f64>,
    pickup: Option<f64>,
    stiffness: Option<f64>,
    ring_seconds: Option<f64>,
    damping: Option<f64>,
}

struct Partial {
    x: f64,
    y: f64,
    cos: f64,
    sin: f64,
}

pub(super) struct Voice {
    modes: Vec<Partial>,
}

impl Pluck {
    pub fn prepare(&self, hz: f64, math: Math) -> Result<Voice> {
        let a = self.position;
        let h = self.width.unwrap_or(0.) * 0.5;
        let b = self.pickup.unwrap_or(0.21);
        let stiffness = self.stiffness.unwrap_or(0.0001);
        let ring = self.ring_seconds.unwrap_or(3.);
        let damping = self.damping.unwrap_or(0.018);
        ensure!((20.0..=6000.).contains(&hz), "pluck hz must be in 20..=6000");
        ensure!((0.02..=0.98).contains(&a), "pluck position must be in 0.02..=0.98");
        ensure!(h >= 0. && a - h > 0. && a + h < 1., "pluck width must be non-negative and fit inside the string");
        ensure!((0.02..=0.98).contains(&b), "pluck pickup must be in 0.02..=0.98");
        ensure!((0.0..=0.01).contains(&stiffness), "pluck stiffness must be in 0..=0.01");
        ensure!((0.01..=30.).contains(&ring), "pluck ring_seconds must be in 0.01..=30");
        ensure!((0.0..=1.).contains(&damping), "pluck damping must be in 0..=1");

        let mut modes = Vec::new();
        let mut peak = 0.;
        for n in 1..=64 {
            let square = f64::from(n * n);
            let k = PI * f64::from(n);
            // Stiffness stretches the overtones. Keep the requested fundamental.
            let ratio = f64::from(n) * ((1. + stiffness * square) / (1. + stiffness)).sqrt();
            let freq = hz * ratio;
            if freq >= HZ * 0.5 {
                break;
            }
            // The held displacement of a point pull is triangular. Uniform
            // pressure over a finite width averages the sine basis across it.
            // Differentiate in time for velocity, then sample at the pickup.
            let width = if k * h < 1e-8 { 1. } else { math.sin_cos(k * h).0 / (k * h) };
            let x = width * math.sin_cos(k * a).0 * math.sin_cos(k * b).0 * ratio / square;
            let loss = math.pow10(-3. * (1. + damping * (square - 1.)) / (ring * HZ));
            let (sin, cos) = math.sin_cos(TAU * freq / HZ);
            modes.push(Partial { x, y: 0., cos: cos * loss, sin: sin * loss });
            peak += x.abs();
        }
        // The fundamental never vanishes within the permitted ranges.
        // Bound each voice at unity even for a pickup near the bridge.
        for mode in &mut modes {
            mode.x /= peak;
        }
        Ok(Voice { modes })
    }
}

impl Voice {
    pub fn next(&mut self) -> f64 {
        let mut out = 0.;
        for m in &mut self.modes {
            out += m.y;
            (m.x, m.y) = (m.x * m.cos - m.y * m.sin, m.x * m.sin + m.y * m.cos);
        }
        // Modes below -240 dB can be retired long before denormals.
        while self.modes.last().is_some_and(|m| m.x * m.x + m.y * m.y < 1e-24) {
            self.modes.pop();
        }
        out
    }
}
