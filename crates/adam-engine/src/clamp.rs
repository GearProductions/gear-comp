//! Clamp (inf and NaN included).
//!
//! Per selected channel, on value `v`:
//! - below the minimum → `min_clamp_to` (if enabled) otherwise the minimum. The test is `v < min` when the
//!   maximum is active, `v <= min` when it is not;
//! - otherwise, above the maximum → `max_clamp_to` otherwise the maximum; a NaN counts as above.
//!
//! The minimum is applied before the maximum (minimum > maximum: the minimum wins).
//! `unpremult`: rgb is divided by alpha clamped to 0..1 (or 1 − alpha with `invert_unpremult`)
//! if non-zero, then multiplied back; alpha is then not processed.
//! Mask (inverted then `fringe`: 4 m (1 − m)) × mix; mix 0 and 1 are exact (an inf stays inf).

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ClampParams {
    /// r, g, b, a processed.
    pub channels: [bool; 4],
    pub minimum: [f32; 4],
    pub minimum_enable: bool,
    pub maximum: [f32; 4],
    pub maximum_enable: bool,
    pub min_clamp_to: [f32; 4],
    pub min_clamp_to_enable: bool,
    pub max_clamp_to: [f32; 4],
    pub max_clamp_to_enable: bool,
    pub unpremult: bool,
    pub invert_unpremult: bool,
    pub mix: f32,
    pub mask_invert: bool,
    pub fringe: bool,
}

impl Default for ClampParams {
    fn default() -> Self {
        ClampParams {
            channels: [true; 4],
            minimum: [0.0; 4],
            minimum_enable: true,
            maximum: [1.0; 4],
            maximum_enable: true,
            min_clamp_to: [0.0; 4],
            min_clamp_to_enable: false,
            max_clamp_to: [1.0; 4],
            max_clamp_to_enable: false,
            unpremult: false,
            invert_unpremult: false,
            mix: 1.0,
            mask_invert: false,
            fringe: false,
        }
    }
}

impl ClampParams {
    /// One channel (`c` = 0..3): the clamped value.
    pub fn clamp_value(&self, c: usize, v: f32) -> f32 {
        let lo = self.minimum_enable && if self.maximum_enable { v < self.minimum[c] } else { v <= self.minimum[c] };
        if lo {
            return if self.min_clamp_to_enable { self.min_clamp_to[c] } else { self.minimum[c] };
        }
        if self.maximum_enable && !(v <= self.maximum[c]) {
            return if self.max_clamp_to_enable { self.max_clamp_to[c] } else { self.maximum[c] };
        }
        v
    }

    /// One pixel (kernel reference); `mask`: mask alpha (1 without mask).
    pub fn apply(&self, src: [f32; 4], mask: f32) -> [f32; 4] {
        let mut u = 1.0;
        let mut x = src;
        if self.unpremult {
            u = if self.invert_unpremult { 1.0 - src[3] } else { src[3] }.clamp(0.0, 1.0);
            if u > 0.0 {
                for v in &mut x[..3] {
                    *v /= u;
                }
            }
        }
        let mut out = src;
        for c in 0..4 {
            if !self.channels[c] || (self.unpremult && c == 3) {
                continue;
            }
            let v = self.clamp_value(c, x[c]);
            out[c] = if self.unpremult { v * u } else { v };
        }
        let mut m = mask.clamp(0.0, 1.0);
        if self.mask_invert {
            m = 1.0 - m;
        }
        if self.fringe {
            m = 4.0 * m * (1.0 - m);
        }
        m *= self.mix.clamp(0.0, 1.0);
        if m >= 1.0 {
            out
        } else if m <= 0.0 {
            src
        } else {
            [0, 1, 2, 3].map(|c| src[c] * (1.0 - m) + out[c] * m)
        }
    }

    /// Kernel parameters: 16 values (min, max, min_clamp_to, max_clamp_to), mix, then a
    /// flags word.
    pub fn words(&self) -> Vec<u32> {
        let mut v: Vec<u32> = [self.minimum, self.maximum, self.min_clamp_to, self.max_clamp_to].iter().flatten().map(|x| x.to_bits()).collect();
        v.push(self.mix.to_bits());
        let mut f = 0u32;
        for c in 0..4 {
            f |= (self.channels[c] as u32) << c;
        }
        for (k, b) in [
            self.minimum_enable,
            self.maximum_enable,
            self.min_clamp_to_enable,
            self.max_clamp_to_enable,
            self.unpremult,
            self.invert_unpremult,
            self.mask_invert,
            self.fringe,
        ]
        .into_iter()
        .enumerate()
        {
            f |= (b as u32) << (4 + k);
        }
        v.push(f);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bornes_habituelles() {
        let mut c = ClampParams { min_clamp_to_enable: true, min_clamp_to: [7.0; 4], max_clamp_to_enable: true, max_clamp_to: [9.0; 4], ..Default::default() };
        // equality: the minimum is not replaced when the maximum is active, it is otherwise
        assert_eq!(c.clamp_value(0, 0.0), 0.0);
        assert_eq!(c.clamp_value(0, 1.0), 1.0);
        assert_eq!(c.clamp_value(0, f32::NAN), 9.0);
        assert_eq!(c.clamp_value(0, f32::NEG_INFINITY), 7.0);
        c.maximum_enable = false;
        assert_eq!(c.clamp_value(0, 0.0), 7.0);
        assert!(c.clamp_value(0, f32::NAN).is_nan());
        // minimum > maximum: the minimum wins
        let c = ClampParams { minimum: [0.8; 4], maximum: [0.2; 4], ..Default::default() };
        assert_eq!(c.clamp_value(0, 0.5), 0.8);
        assert_eq!(c.clamp_value(0, 0.9), 0.2);
    }

    #[test]
    fn unpremult_borne() {
        let c = ClampParams { unpremult: true, ..Default::default() };
        // alpha > 1 counts as 1; alpha is not processed
        assert_eq!(c.apply([2.0, 0.5, -1.0, 1.5], 1.0), [1.0, 0.5, 0.0, 1.5]);
        assert_eq!(c.apply([0.3, 0.1, 0.0, 0.25], 1.0), [0.25, 0.1, 0.0, 0.25]);
        // exact mix 1: an input inf does not become NaN where it is not processed
        let c = ClampParams { channels: [true, true, true, false], ..Default::default() };
        assert_eq!(c.apply([0.5, 0.5, 0.5, f32::INFINITY], 1.0)[3], f32::INFINITY);
    }
}
