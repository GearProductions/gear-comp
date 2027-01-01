//! A bowed string for a cue. Two travelling velocity waves meet under the bow.
//! The contact sticks near the speed of the hair and slips as the gap grows.
//! The bridge and body keep ringing across changes of pitch or direction.
use super::{random, samples, Math, HZ};
use anyhow::{ensure, Result};
use serde::Deserialize;
use std::f64::consts::{PI, TAU};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Bow {
    speed: f64,
    pressure: f64,
    position: Option<f64>,
    body_scale: Option<f64>,
    grain: Option<f64>,
    #[serde(default)]
    seed: u32,
    #[serde(default)]
    keys: Vec<Key>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Key {
    at_ms: f64,
    hz: f64,
    speed: f64,
    pressure: f64,
    position: Option<f64>,
}

#[derive(Clone, Copy)]
struct Point {
    sample: usize,
    hz: f64,
    speed: f64,
    pressure: f64,
    position: f64,
}

impl Point {
    fn new(sample: usize, hz: f64, speed: f64, pressure: f64, position: f64) -> Result<Self> {
        ensure!((60.0..=1600.0).contains(&hz), "bow hz must be in 60..=1600");
        ensure!((-1.0..=1.0).contains(&speed), "bow speed must be in -1..=1");
        ensure!((0.0..=1.0).contains(&pressure), "bow pressure must be in 0..=1");
        ensure!((0.05..=0.4).contains(&position), "bow position must be in 0.05..=0.4");
        Ok(Self { sample, hz, speed, pressure, position })
    }
}

/// Fractional round-trip delay from the bow to one end of the string and back.
/// The lengths add up to one period at twice the audio sample rate. The
/// reflected wave changes sign, losing more of the higher frequencies.
struct Arm {
    line: Vec<f64>,
    head: usize,
    last: f64,
}

impl Arm {
    fn new() -> Self {
        Self { line: vec![0.; 2048], head: 0, last: 0. }
    }

    fn receive(&mut self, delay: f64) -> f64 {
        // Account for the phase lag of the two-tap loss filter.
        let d = delay - 0.32;
        let mask = self.line.len() - 1;
        let i = self.head.wrapping_sub(d as usize) & mask;
        let a = self.line[i];
        let b = self.line[i.wrapping_sub(1) & mask];
        let incoming = a + (b - a) * d.fract();
        let reflected = -0.986 * (0.68 * incoming + 0.32 * self.last);
        self.last = incoming;
        reflected
    }

    fn send(&mut self, v: f64) {
        self.line[self.head] = v;
        self.head = (self.head + 1) & (self.line.len() - 1);
    }
}

/// One damped body mode driven by the motion at the bridge.
struct Resonance {
    a: f64,
    b: f64,
    gain: f64,
    y: f64,
    prev: f64,
}

impl Resonance {
    fn new(math: Math, frequency: f64, bandwidth: f64, gain: f64) -> Self {
        let r = math.exp(-PI * bandwidth / HZ);
        let a = 2. * r * math.sin_cos(TAU * frequency / HZ).1;
        Self { a, b: -r * r, gain: gain * (1. - r), y: 0., prev: 0. }
    }

    fn step(&mut self, motion: f64) -> f64 {
        let y = self.a * self.y + self.b * self.prev + self.gain * motion;
        self.prev = self.y;
        self.y = y;
        y
    }
}

pub(super) struct Voice {
    points: Vec<Point>,
    cursor: usize,
    bridge: Arm,
    finger: Arm,
    grain: f64,
    seed: u32,
    body: [Resonance; 9],
    prev: [f64; 2],
}

impl Bow {
    pub(super) fn prepare(&self, hz: f64, length: usize, math: Math) -> Result<Box<Voice>> {
        let position = self.position.unwrap_or(0.13);
        let scale = self.body_scale.unwrap_or(1.);
        let grain = self.grain.unwrap_or(0.35);
        ensure!(self.keys.len() <= 65536, "at most 65536 keys in a bow");
        ensure!((0.5..=2.0).contains(&scale), "bow body_scale must be in 0.5..=2");
        ensure!((0.0..=1.0).contains(&grain), "bow grain must be in 0..=1");
        let mut points = vec![Point::new(0, hz, self.speed, self.pressure, position)?];
        for (i, key) in self.keys.iter().enumerate() {
            let at = samples(key.at_ms);
            ensure!(at > points[i].sample && at <= length, "bow key {i}: at_ms must advance by at least a sample and stay within the cue");
            points.push(Point::new(at, key.hz, key.speed, key.pressure, key.position.unwrap_or(position))?);
        }
        let body = [
            (341., 98., 0.74),
            (518., 113., 1.06),
            (764., 147., 0.83),
            (1189., 246., 0.72),
            (1819., 375., 0.66),
            (2570., 440., 0.91),
            (3140., 590., 0.97),
            (4690., 870., 0.57),
            (6810., 1470., 0.28),
        ]
        .map(|(f, width, gain)| Resonance::new(math, f * scale, width * scale, gain));
        Ok(Box::new(Voice { points, cursor: 0, bridge: Arm::new(), finger: Arm::new(), grain, seed: self.seed, body, prev: [0.; 2] }))
    }
}

impl Voice {
    pub(super) fn next(&mut self, i: usize) -> f64 {
        if self.points.get(self.cursor + 1).is_some_and(|p| p.sample <= i) {
            self.cursor += 1;
        }
        let p = self.points[self.cursor];
        let q = self.points.get(self.cursor + 1).copied().unwrap_or(p);
        let t = (i - p.sample) as f64 / (q.sample - p.sample).max(1) as f64;
        let hz = p.hz + (q.hz - p.hz) * t;
        let speed = p.speed + (q.speed - p.speed) * t;
        let pressure = p.pressure + (q.pressure - p.pressure) * t;
        let position = p.position + (q.position - p.position) * t;
        let period = 2. * HZ / hz;
        let mut out = 0.;
        for _ in 0..2 {
            let at_bridge = self.bridge.receive(period * position);
            let at_finger = self.finger.receive(period * (1. - position));
            let grain = random(&mut self.seed) * self.grain;
            let gap = speed * 0.32 - (at_bridge + at_finger);
            let grip = pressure * (0.44 + 0.043 * grain);
            let force = if grip == 0. {
                0.
            } else {
                let slip = (gap.abs() / grip - 1.).max(0.);
                gap / (1. + 10. * slip * slip)
            };
            self.bridge.send(at_finger + force);
            self.finger.send(at_bridge + force);
            out += 0.5 * (at_bridge + grain * speed.abs() * pressure * 0.023);
        }
        let motion = out - self.prev[1];
        self.prev = [out, self.prev[0]];
        self.body.iter_mut().map(|m| m.step(motion)).sum::<f64>() + 0.12 * out
    }
}
