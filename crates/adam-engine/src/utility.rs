//! Everyday utility nodes: Premult / Unpremult, Switch, Dissolve, FrameHold, FrameRange, Keyer
//! and Sharpen. Their settings, the computation of one pixel as the kernels do it (the reference
//! the GPU parity examples check against) and the frame arithmetic of the time nodes.

/// Premult and Unpremult: the colour multiplied (Premult) or divided (Unpremult) by the alpha of
/// the input. Unpremult leaves a pixel whose alpha is 0 unchanged (no division by zero).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PremultParams {
    /// Also every other layer of the input (AOVs, P, N…), all their channels, by the rgba alpha.
    /// Cryptomatte layers are never touched (their IDs must stay exact).
    pub all_layers: bool,
    /// The alpha is taken as 1 − alpha.
    pub invert: bool,
}

impl PremultParams {
    /// Does the node change layer `layer` (otherwise it passes through)?
    pub fn handles(&self, layer: &str) -> bool {
        layer == crate::RGBA || (self.all_layers && !layer.to_ascii_lowercase().starts_with("crypto"))
    }

    /// One pixel of a layer: the first `n` channels multiplied (or divided) by `alpha`. On the
    /// rgba layer `n` is 3 (the alpha itself is kept).
    pub fn apply(&self, px: [f32; 4], alpha: f32, unpremult: bool, n: usize) -> [f32; 4] {
        let a = if self.invert { 1.0 - alpha } else { alpha };
        let mut out = px;
        for v in out.iter_mut().take(n) {
            if !unpremult {
                *v *= a;
            } else if a != 0.0 {
                *v /= a;
            }
        }
        out
    }
}

/// Inputs of a Switch.
pub const SWITCH_INPUTS: usize = 6;

/// Switch: passes one of its inputs through, untouched (every layer, the format, the frame range).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct SwitchParams {
    /// Input shown, rounded to the nearest and limited to the inputs (animatable).
    pub which: f32,
}

impl SwitchParams {
    /// The input passed through.
    pub fn input(&self) -> usize {
        if self.which.is_finite() {
            self.which.round().clamp(0.0, (SWITCH_INPUTS - 1) as f32) as usize
        } else {
            0
        }
    }
}

/// Dissolve: a cross-fade from input 0 (which = 0) to input 1 (which = 1), limited to the mask.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct DissolveParams {
    /// 0: input 0, 1: input 1, in between a mix (animatable).
    pub which: f32,
    pub mask_invert: bool,
}

impl DissolveParams {
    /// Weight of input 1, between 0 and 1.
    pub fn amount(&self) -> f32 {
        if self.which.is_nan() {
            0.0
        } else {
            self.which.clamp(0.0, 1.0)
        }
    }

    /// One pixel (kernel reference); `mask`: mask alpha (1 without mask). Exact at 0 and 1.
    pub fn apply(&self, a: [f32; 4], b: [f32; 4], mask: f32) -> [f32; 4] {
        let mut m = mask.clamp(0.0, 1.0);
        if self.mask_invert {
            m = 1.0 - m;
        }
        let t = self.amount() * m;
        if t <= 0.0 {
            a
        } else if t >= 1.0 {
            b
        } else {
            [0, 1, 2, 3].map(|c| a[c] + (b[c] - a[c]) * t)
        }
    }
}

/// FrameHold: every output frame shows the same input frame (or, with an increment, one frame
/// every `increment` frames).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct FrameHoldParams {
    /// Input frame held (animatable).
    pub frame: f32,
    /// Hold the first frame of the input's range instead of `frame`.
    pub first_of_input: bool,
    /// 0: one frame held for the whole shot; N ≥ 1: a new frame every N frames from the held one.
    pub increment: f32,
}

impl Default for FrameHoldParams {
    fn default() -> Self {
        FrameHoldParams { frame: 1.0, first_of_input: false, increment: 0.0 }
    }
}

impl FrameHoldParams {
    /// Input frame shown at output frame `f`; `input_first`: first frame of the input's range.
    pub fn source_frame(&self, f: i32, input_first: Option<i32>) -> i32 {
        let held = if self.frame.is_finite() { self.frame.round() as i32 } else { 1 };
        let base = if self.first_of_input { input_first.unwrap_or(held) } else { held };
        let inc = if self.increment.is_finite() { self.increment.round() as i32 } else { 0 };
        if inc >= 1 {
            // (in 64 bits, held at the 32-bit limits: wrapped around, a frame far before the held
            // one showed one far after it)
            let (f, base, inc) = (f as i64, base as i64, inc as i64);
            (base + (f - base).div_euclid(inc) * inc).clamp(i32::MIN as i64, i32::MAX as i64) as i32
        } else {
            base
        }
    }
}

/// FrameRange: the frame range is set to `first`..`last` (what the timeline and the farm see);
/// outside it the nearest end frame is shown (held), or black.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct FrameRangeParams {
    pub first: i32,
    pub last: i32,
    /// Black outside the range instead of the end frames held.
    pub black_outside: bool,
}

impl Default for FrameRangeParams {
    fn default() -> Self {
        FrameRangeParams { first: 1, last: 100, black_outside: false }
    }
}

impl FrameRangeParams {
    /// The range, ends in order.
    pub fn range(&self) -> (i32, i32) {
        (self.first.min(self.last), self.first.max(self.last))
    }

    /// Input frame shown at output frame `f` (None: black).
    pub fn source_frame(&self, f: i32) -> Option<i32> {
        let (a, b) = self.range();
        if (f < a || f > b) && self.black_outside {
            None
        } else {
            Some(f.clamp(a, b))
        }
    }
}

/// Keyer operations (index = `KeyerParams::operation`).
pub const KEYER_OPS: [&str; 10] = ["luminance", "red", "green", "blue", "alpha", "saturation", "max", "min", "greenscreen", "bluescreen"];
/// Keyer outputs (index = `KeyerParams::output`).
pub const KEYER_OUTPUTS: [&str; 3] = ["alpha", "premultiplied", "matte"];
/// Luminance weights of ACEScg (AP1 primaries), the working space.
pub const ACESCG_LUMA: [f32; 3] = [0.272_228_7, 0.674_081_8, 0.053_689_5];

/// Keyer: an alpha from one value of the pixel (luminance, a channel, saturation…) through a
/// soft range: 0 below `range[0]`, rising to 1 at `range[1]`, 1 up to `range[2]`, falling back to
/// 0 at `range[3]`. Equal ends make a hard edge on the low side and no falloff on the high side
/// (the default 0, 1, 1, 1 keeps everything above 1 at 1).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct KeyerParams {
    pub operation: u32,
    /// low soft, low, high, high soft.
    pub range: [f32; 4],
    pub invert: bool,
    /// 0: key into the alpha (rgb untouched), 1: premultiplied (rgb × key), 2: the key in all four
    /// channels.
    pub output: u32,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for KeyerParams {
    fn default() -> Self {
        KeyerParams { operation: 0, range: [0.0, 1.0, 1.0, 1.0], invert: false, output: 0, mix: 1.0, mask_invert: false }
    }
}

impl KeyerParams {
    /// The value keyed (operation on the pixel).
    pub fn value(&self, px: [f32; 4]) -> f32 {
        let [r, g, b, a] = px;
        match self.operation {
            1 => r,
            2 => g,
            3 => b,
            4 => a,
            5 => {
                let mx = r.max(g).max(b);
                let mn = r.min(g).min(b);
                if mx > 0.0 {
                    (mx - mn) / mx
                } else {
                    0.0
                }
            }
            6 => r.max(g).max(b),
            7 => r.min(g).min(b),
            8 => g - r.max(b),
            9 => b - r.max(g),
            _ => ACESCG_LUMA[0] * r + ACESCG_LUMA[1] * g + ACESCG_LUMA[2] * b,
        }
    }

    /// The range made consistent (each end at least the previous one).
    pub fn ordered_range(&self) -> [f32; 4] {
        let [a, b, c, d] = self.range;
        let b = b.max(a);
        let c = c.max(b);
        [a, b, c, d.max(c)]
    }

    /// Key of value `v`, between 0 and 1.
    pub fn key(&self, v: f32) -> f32 {
        let [a, b, c, d] = self.ordered_range();
        let k = if v.is_nan() || v < a {
            0.0
        } else if v < b {
            (v - a) / (b - a)
        } else if v <= c || d <= c {
            1.0
        } else if v < d {
            (d - v) / (d - c)
        } else {
            0.0
        };
        if self.invert {
            1.0 - k
        } else {
            k
        }
    }

    /// One pixel (kernel reference); `mask`: mask alpha (1 without mask).
    pub fn apply(&self, px: [f32; 4], mask: f32) -> [f32; 4] {
        let k = self.key(self.value(px));
        let out = match self.output {
            1 => [px[0] * k, px[1] * k, px[2] * k, k],
            2 => [k; 4],
            _ => [px[0], px[1], px[2], k],
        };
        let mut m = mask.clamp(0.0, 1.0);
        if self.mask_invert {
            m = 1.0 - m;
        }
        m *= self.mix.clamp(0.0, 1.0);
        if m >= 1.0 {
            out
        } else if m <= 0.0 {
            px
        } else {
            [0, 1, 2, 3].map(|c| px[c] + (out[c] - px[c]) * m)
        }
    }

    /// Kernel parameters (Job.p): operation, range, invert, output, mix, invert mask.
    pub fn job_params(&self) -> [f32; 16] {
        let mut p = [0.0f32; 16];
        p[0] = self.operation as f32;
        p[1..5].copy_from_slice(&self.ordered_range());
        p[5] = self.invert as u32 as f32;
        p[6] = self.output as f32;
        p[7] = self.mix;
        p[8] = self.mask_invert as u32 as f32;
        p
    }
}

/// Sharpen (unsharp mask): each chosen channel pushed away from its blur,
/// value + amount × (value − blur). The blur is the Blur node's (same `size`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct SharpenParams {
    /// Size of the blur, in pixels (as the Blur node's size).
    pub size: f32,
    pub amount: f32,
    /// r, g, b, a (rgb by default).
    pub channels: [bool; 4],
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for SharpenParams {
    fn default() -> Self {
        SharpenParams { size: 3.0, amount: 1.0, channels: [true, true, true, false], mix: 1.0, mask_invert: false }
    }
}

impl SharpenParams {
    /// One pixel (kernel reference): `blur` is the blurred pixel, `mask` the mask alpha.
    pub fn apply(&self, px: [f32; 4], blur: [f32; 4], mask: f32) -> [f32; 4] {
        let mut out = px;
        for c in 0..4 {
            if self.channels[c] {
                out[c] = px[c] + self.amount * (px[c] - blur[c]);
            }
        }
        let mut m = mask.clamp(0.0, 1.0);
        if self.mask_invert {
            m = 1.0 - m;
        }
        m *= self.mix.clamp(0.0, 1.0);
        if m >= 1.0 {
            out
        } else if m <= 0.0 {
            px
        } else {
            [0, 1, 2, 3].map(|c| px[c] + (out[c] - px[c]) * m)
        }
    }

    /// Kernel parameters (Job.p): amount, channels, mix, invert mask.
    pub fn job_params(&self) -> [f32; 16] {
        let mut p = [0.0f32; 16];
        p[0] = self.amount;
        for c in 0..4 {
            p[1 + c] = self.channels[c] as u32 as f32;
        }
        p[5] = self.mix;
        p[6] = self.mask_invert as u32 as f32;
        p
    }
}

/// Largest Median radius (7 × 7 window): the window is gathered pixel by pixel on the card.
pub const MEDIAN_MAX_RADIUS: u32 = 3;

/// Median: each chosen channel replaced by the median of its square neighbourhood (noise, dust
/// and fireflies removed, edges kept). Edges of the image clamped. `specks_only`: only the pixels
/// that shine alone take the median, every other one is left exactly as it is (a render keeps its
/// grain and its fine detail).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct MedianParams {
    /// Radius in pixels: 1 = 3 × 3, 2 = 5 × 5, 3 = 7 × 7 (smaller on reduced views).
    pub size: f32,
    /// r, g, b, a.
    pub channels: [bool; 4],
    pub mix: f32,
    pub mask_invert: bool,
    /// Only isolated bright pixels (fireflies) are replaced.
    pub specks_only: bool,
    /// Specks: how many times brighter than the median of its window a pixel must be…
    pub speck_ratio: f32,
    /// …and by how much more (scene-linear), so that the noise of the blacks is left alone.
    pub speck_margin: f32,
    /// Specks: a pixel with more neighbours than this at least half as bright is a line or a
    /// highlight, not a speck: kept.
    pub speck_neighbours: f32,
}

impl Default for MedianParams {
    fn default() -> Self {
        MedianParams { size: 1.0, channels: [true; 4], mix: 1.0, mask_invert: false, specks_only: false, speck_ratio: 4.0, speck_margin: 0.1, speck_neighbours: 2.0 }
    }
}

impl MedianParams {
    /// Radius at level `level` (the window shrinks with the image), 0 to MEDIAN_MAX_RADIUS.
    pub fn radius(&self, level: u32) -> u32 {
        if !self.size.is_finite() {
            return 0;
        }
        (self.size.max(0.0) / (1u32 << level) as f32).round().min(MEDIAN_MAX_RADIUS as f32) as u32
    }

    /// Median of `v` (odd length) as the kernel finds it: selection of the smallest values up to
    /// the middle one (same comparisons, same result even with NaN).
    pub fn median(v: &mut [f32]) -> f32 {
        let mid = v.len() / 2;
        for k in 0..=mid {
            let mut m = k;
            for i in k + 1..v.len() {
                if v[i] < v[m] {
                    m = i;
                }
            }
            v.swap(k, m);
        }
        v[mid]
    }

    /// Brightness of a pixel for the specks: its largest colour channel.
    pub fn brightness(p: [f32; 4]) -> f32 {
        let m = if p[1] > p[0] { p[1] } else { p[0] };
        if p[2] > m {
            p[2]
        } else {
            m
        }
    }

    /// Whether the middle pixel of `win` (its window, odd length) is a speck (kernel reference).
    pub fn is_speck(&self, win: &[[f32; 4]]) -> bool {
        let mid = win.len() / 2;
        let mut b: Vec<f32> = win.iter().map(|p| Self::brightness(*p)).collect();
        let own = b[mid];
        let near = b.iter().enumerate().filter(|(i, v)| *i != mid && **v > 0.5 * own).count();
        let med = Self::median(&mut b);
        own > self.speck_ratio * med + self.speck_margin && near as f32 <= self.speck_neighbours
    }

    /// One pixel (kernel reference): `px` the pixel, `med` the medians of its window, `mask` the
    /// mask alpha.
    pub fn apply(&self, px: [f32; 4], med: [f32; 4], mask: f32) -> [f32; 4] {
        let out = [0, 1, 2, 3].map(|c| if self.channels[c] { med[c] } else { px[c] });
        let mut m = mask.clamp(0.0, 1.0);
        if self.mask_invert {
            m = 1.0 - m;
        }
        m *= self.mix.clamp(0.0, 1.0);
        if m >= 1.0 {
            out
        } else if m <= 0.0 {
            px
        } else {
            [0, 1, 2, 3].map(|c| px[c] + (out[c] - px[c]) * m)
        }
    }

    /// Kernel parameters (Job.p): radius at `level`, channels, mix, invert mask, then the specks:
    /// on, ratio, margin, neighbours.
    pub fn job_params(&self, level: u32) -> [f32; 16] {
        let mut p = [0.0f32; 16];
        p[0] = self.radius(level) as f32;
        for c in 0..4 {
            p[1 + c] = self.channels[c] as u32 as f32;
        }
        p[5] = self.mix;
        p[6] = self.mask_invert as u32 as f32;
        p[7] = self.specks_only as u32 as f32;
        p[8] = self.speck_ratio;
        p[9] = self.speck_margin;
        p[10] = self.speck_neighbours;
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn premult_and_unpremult() {
        let p = PremultParams::default();
        assert_eq!(p.apply([0.5, 1.0, 2.0, 0.5], 0.5, false, 3), [0.25, 0.5, 1.0, 0.5]);
        assert_eq!(p.apply([0.25, 0.5, 1.0, 0.5], 0.5, true, 3), [0.5, 1.0, 2.0, 0.5]);
        // alpha 0: Unpremult leaves the pixel as it is (no inf, no NaN)
        assert_eq!(p.apply([0.3, 0.2, 0.1, 0.0], 0.0, true, 3), [0.3, 0.2, 0.1, 0.0]);
        // other layers: every channel
        assert_eq!(p.apply([1.0, 2.0, 3.0, 4.0], 0.5, false, 4), [0.5, 1.0, 1.5, 2.0]);
        let inv = PremultParams { invert: true, ..Default::default() };
        assert_eq!(inv.apply([1.0, 1.0, 1.0, 0.25], 0.25, false, 3), [0.75, 0.75, 0.75, 0.25]);
        assert!(p.handles("rgba") && !p.handles("N"));
        let all = PremultParams { all_layers: true, ..Default::default() };
        assert!(all.handles("N") && !all.handles("crypto_object00"));
    }

    #[test]
    fn switch_input() {
        let s = |w: f32| SwitchParams { which: w }.input();
        assert_eq!(s(0.0), 0);
        assert_eq!(s(1.4), 1);
        assert_eq!(s(1.6), 2);
        assert_eq!(s(-3.0), 0);
        assert_eq!(s(99.0), SWITCH_INPUTS - 1);
        assert_eq!(s(f32::NAN), 0);
    }

    #[test]
    fn dissolve_ends_exact() {
        let a = [1.0, 2.0, 3.0, 1.0];
        let b = [f32::INFINITY, 0.0, 0.0, 0.0];
        assert_eq!(DissolveParams { which: 0.0, ..Default::default() }.apply(a, b, 1.0), a);
        assert_eq!(DissolveParams { which: 1.0, ..Default::default() }.apply(a, b, 1.0), b);
        let half = DissolveParams { which: 0.5, ..Default::default() }.apply(a, [0.0; 4], 1.0);
        assert_eq!(half, [0.5, 1.0, 1.5, 0.5]);
        // mask 0: input 0; inverted mask 0: the dissolve
        assert_eq!(DissolveParams { which: 1.0, ..Default::default() }.apply(a, b, 0.0), a);
        assert_eq!(DissolveParams { which: 1.0, mask_invert: true }.apply(a, b, 0.0), b);
    }

    #[test]
    fn frame_hold_frames() {
        let h = FrameHoldParams { frame: 1012.0, ..Default::default() };
        assert_eq!(h.source_frame(1001, Some(1001)), 1012);
        assert_eq!(h.source_frame(2000, None), 1012);
        let first = FrameHoldParams { first_of_input: true, ..h.clone() };
        assert_eq!(first.source_frame(1050, Some(1001)), 1001);
        assert_eq!(first.source_frame(1050, None), 1012);
        // every 4 frames from 1012, before it too
        let step = FrameHoldParams { increment: 4.0, ..h };
        assert_eq!(step.source_frame(1012, None), 1012);
        assert_eq!(step.source_frame(1015, None), 1012);
        assert_eq!(step.source_frame(1016, None), 1016);
        assert_eq!(step.source_frame(1011, None), 1008);
    }

    /// Far from the held frame, near the 32-bit limits: the step is counted without wrapping
    /// around (a frame far before the held one showed one far after it), and a frame before the first
    /// there is is held at it.
    #[test]
    fn frame_hold_steps_near_the_limits() {
        let step = FrameHoldParams { frame: 1.0, increment: 10.0, ..Default::default() };
        assert_eq!(step.source_frame(i32::MIN, None), i32::MIN);
        assert_eq!(step.source_frame(i32::MIN + 8, None), i32::MIN);
        assert_eq!(step.source_frame(i32::MIN + 9, None), -2147483639);
        assert_eq!(step.source_frame(i32::MAX, None), 2147483641);
        let far = FrameHoldParams { frame: i32::MAX as f32, increment: 3.0, ..Default::default() };
        assert_eq!(far.source_frame(-5, None), -5);
        let low = FrameHoldParams { frame: i32::MIN as f32, increment: 7.0, ..Default::default() };
        assert_eq!(low.source_frame(i32::MAX, None), 2147483644);
        // ordinary frames as before
        assert_eq!(step.source_frame(-5, None), -9);
        assert_eq!(step.source_frame(25, None), 21);
    }

    #[test]
    fn frame_range_frames() {
        let r = FrameRangeParams { first: 10, last: 20, black_outside: false };
        assert_eq!(r.source_frame(5), Some(10));
        assert_eq!(r.source_frame(15), Some(15));
        assert_eq!(r.source_frame(25), Some(20));
        let b = FrameRangeParams { black_outside: true, ..r };
        assert_eq!(b.source_frame(5), None);
        assert_eq!(b.source_frame(20), Some(20));
        // ends given backwards
        assert_eq!(FrameRangeParams { first: 20, last: 10, black_outside: false }.range(), (10, 20));
    }

    #[test]
    fn keyer_range() {
        let k = KeyerParams { range: [0.2, 0.4, 0.6, 0.8], ..Default::default() };
        assert_eq!(k.key(0.1), 0.0);
        assert!((k.key(0.3) - 0.5).abs() < 1e-6);
        assert_eq!(k.key(0.5), 1.0);
        assert!((k.key(0.7) - 0.5).abs() < 1e-6);
        assert_eq!(k.key(0.9), 0.0);
        assert_eq!(k.key(f32::NAN), 0.0);
        // default 0, 1, 1, 1: a ramp up to 1, then 1 (no falloff on the high side)
        let d = KeyerParams::default();
        assert_eq!(d.key(0.25), 0.25);
        assert_eq!(d.key(4.0), 1.0);
        assert_eq!(d.key(-1.0), 0.0);
        // hard low edge
        let hard = KeyerParams { range: [0.5, 0.5, 1.0, 1.0], ..Default::default() };
        assert_eq!(hard.key(0.49), 0.0);
        assert_eq!(hard.key(0.5), 1.0);
        let inv = KeyerParams { invert: true, ..d.clone() };
        assert_eq!(inv.key(0.25), 0.75);
    }

    #[test]
    fn keyer_operations_and_outputs() {
        let px = [0.2, 0.8, 0.4, 0.5];
        let op = |o: u32| KeyerParams { operation: o, ..Default::default() }.value(px);
        assert!((op(0) - (0.2 * ACESCG_LUMA[0] + 0.8 * ACESCG_LUMA[1] + 0.4 * ACESCG_LUMA[2])).abs() < 1e-6);
        assert_eq!(op(2), 0.8);
        assert_eq!(op(4), 0.5);
        assert!((op(5) - 0.75).abs() < 1e-6);
        assert_eq!(op(6), 0.8);
        assert_eq!(op(7), 0.2);
        assert!((op(8) - 0.4).abs() < 1e-6);
        assert!((op(9) + 0.4).abs() < 1e-6);
        let g = KeyerParams { operation: 2, ..Default::default() };
        assert_eq!(g.apply(px, 1.0), [0.2, 0.8, 0.4, 0.8]);
        let pre = KeyerParams { output: 1, ..g.clone() };
        let o = pre.apply(px, 1.0);
        assert!((o[0] - 0.16).abs() < 1e-6 && o[3] == 0.8);
        assert_eq!(KeyerParams { output: 2, ..g.clone() }.apply(px, 1.0), [0.8; 4]);
        assert_eq!(g.apply(px, 0.0), px);
    }

    use crate::{Graph, NodeKind, Source};

    /// Every new node saved in a scene and read back: same settings, same inputs.
    #[test]
    fn scene_roundtrip() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let kinds = [
            NodeKind::Premult(Box::new(PremultParams { all_layers: true, invert: false })),
            NodeKind::Unpremult(Box::new(PremultParams { all_layers: false, invert: true })),
            NodeKind::Switch(Box::new(SwitchParams { which: 2.0 })),
            NodeKind::Dissolve(Box::new(DissolveParams { which: 0.25, mask_invert: true })),
            NodeKind::FrameHold(Box::new(FrameHoldParams { frame: 1012.0, first_of_input: true, increment: 2.0 })),
            NodeKind::FrameRange(Box::new(FrameRangeParams { first: 1001, last: 1100, black_outside: true })),
            NodeKind::Keyer(Box::new(KeyerParams { operation: 8, range: [0.1, 0.2, 0.7, 0.9], invert: true, output: 1, mix: 0.5, mask_invert: true })),
            NodeKind::Sharpen(Box::new(SharpenParams { size: 5.0, amount: 0.7, channels: [true; 4], mix: 0.9, mask_invert: false })),
            NodeKind::Median(Box::new(MedianParams { size: 2.0, channels: [true, false, true, false], mix: 0.75, mask_invert: true, specks_only: true, speck_ratio: 3.0, speck_margin: 0.2, speck_neighbours: 1.0 })),
        ];
        let ids: Vec<usize> = kinds.iter().map(|k| g.add(k.label(), k.clone(), vec![Some(r)], [0.0, 100.0])).collect();
        let back = Graph::from_ron_str(&g.to_ron_string()).unwrap();
        for (id, k) in ids.iter().zip(&kinds) {
            let n = back.get(*id).unwrap();
            assert_eq!(&n.kind, k);
            assert_eq!(n.inputs.len(), k.input_names().len(), "{}", k.label());
            assert_eq!(n.inputs[0], Some(r));
        }
        // settings missing from an older file take their defaults
        let mut text = g.to_ron_string();
        text = text.replace("Keyer((operation:8,", "Keyer((");
        let back = Graph::from_ron_str(&text).unwrap();
        let NodeKind::Keyer(kp) = &back.get(ids[6]).unwrap().kind else { panic!() };
        assert_eq!(kp.operation, 0);
    }

    /// A Switch is its chosen input for the format, the layers and the upstream Read; the
    /// choice can be animated.
    #[test]
    fn switch_follows_its_input() {
        let sources = vec![std::sync::Arc::new(Source::synthetic(64, 32)), std::sync::Arc::new(Source::synthetic(128, 96))];
        let mut g = Graph::default();
        let a = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let b = g.add("Read2", NodeKind::read(1, String::new()), vec![], [0.0, 0.0]);
        let s = g.add("Switch1", NodeKind::Switch(Box::default()), vec![Some(a), Some(b)], [0.0, 0.0]);
        assert_eq!(g.get(s).unwrap().inputs.len(), SWITCH_INPUTS);
        assert_eq!(g.size(s, &sources), (64, 32));
        assert_eq!(g.source_of(s), Some(0));
        let mut c = crate::Curve::default();
        c.set_key(1.0, 0.0);
        c.set_key(10.0, 1.0);
        c.keys[0].interp = crate::Interp::Constant;
        g.get_mut(s).unwrap().anim.insert("/kind/Switch/which".into(), c);
        g.apply_anim(12.0);
        assert_eq!(g.size(s, &sources), (128, 96));
        assert_eq!(g.source_of(s), Some(1));
        assert_eq!(g.layers(s, &sources), g.layers(b, &sources));
        // an unconnected choice: nothing
        g.get_mut(s).unwrap().anim.clear();
        if let NodeKind::Switch(sp) = &mut g.get_mut(s).unwrap().kind {
            sp.which = 4.0;
        }
        assert_eq!(g.source_of(s), None);
        // deleting the Switch reconnects what followed to the chosen input
        if let NodeKind::Switch(sp) = &mut g.get_mut(s).unwrap().kind {
            sp.which = 1.0;
        }
        let d = g.add("Dot1", NodeKind::Dot, vec![Some(s)], [0.0, 0.0]);
        g.remove_healing(s);
        assert_eq!(g.get(d).unwrap().inputs[0], Some(b));
    }

    /// Premult on every layer keeps the input's layers (and their float format).
    #[test]
    fn premult_layers() {
        let sources = vec![std::sync::Arc::new(Source::synthetic(64, 64))];
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let p = g.add("Premult1", NodeKind::Premult(Box::new(PremultParams { all_layers: true, invert: false })), vec![Some(r)], [0.0, 0.0]);
        let names = |id| g.layers(id, &sources).into_iter().map(|l| (l.name, l.float)).collect::<Vec<_>>();
        let (a, b) = (names(r), names(p));
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            if x.0 != crate::RGBA {
                assert_eq!(x, y);
            }
        }
    }

    /// FrameRange: the frame shown is part of its fingerprint (two frames beyond the end are the
    /// same image, two frames inside are not).
    #[test]
    fn frame_range_fingerprint() {
        let sources = vec![std::sync::Arc::new(Source::synthetic(16, 16))];
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let fr = g.add("FrameRange1", NodeKind::FrameRange(Box::new(FrameRangeParams { first: 1, last: 10, black_outside: false })), vec![Some(r)], [0.0, 0.0]);
        let hash_at = |g: &mut Graph, f: i32| {
            g.frame = f;
            g.rehash(&sources);
            g.get(fr).unwrap().hash
        };
        assert_eq!(hash_at(&mut g, 12), hash_at(&mut g, 40));
        assert_ne!(hash_at(&mut g, 3), hash_at(&mut g, 4));
        let fh = g.add("FrameHold1", NodeKind::FrameHold(Box::default()), vec![Some(r)], [0.0, 0.0]);
        let hold_at = |g: &mut Graph, f: i32| {
            g.frame = f;
            g.rehash(&sources);
            g.get(fh).unwrap().hash
        };
        assert_eq!(hold_at(&mut g, 3), hold_at(&mut g, 4));
    }

    #[test]
    fn median_values() {
        assert_eq!(MedianParams::median(&mut [5.0, 1.0, 9.0, 3.0, 7.0]), 5.0);
        assert_eq!(MedianParams::median(&mut [0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 0.0);
        assert_eq!(MedianParams::median(&mut [2.0]), 2.0);
        let m = MedianParams::default();
        assert_eq!(m.radius(0), 1);
        assert_eq!(m.radius(1), 1);
        assert_eq!(m.radius(2), 0);
        assert_eq!(MedianParams { size: 10.0, ..Default::default() }.radius(0), MEDIAN_MAX_RADIUS);
        let rgb = MedianParams { channels: [true, true, true, false], mix: 0.5, ..Default::default() };
        assert_eq!(rgb.apply([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], 1.0), [0.5, 0.5, 0.5, 1.0]);
    }

    #[test]
    fn median_specks() {
        let m = MedianParams { size: 2.0, specks_only: true, ..Default::default() };
        let grey = |v: f32| [v, v, v, 1.0];
        let window = |bright: &[usize], v: f32| -> Vec<[f32; 4]> { (0..25).map(|i| if bright.contains(&i) { grey(v) } else { grey(0.2) }).collect() };
        assert!(m.is_speck(&window(&[12], 1800.0)), "a pixel alone");
        assert!(m.is_speck(&window(&[12, 13], 50.0)), "a pair");
        assert!(!m.is_speck(&window(&[10, 11, 12, 13, 14], 50.0)), "a line one pixel wide is kept");
        assert!(!m.is_speck(&window(&[12], 0.3)), "the grain is kept");
        assert!(!m.is_speck(&window(&[11], 1800.0)), "the neighbour of a speck is kept");
        assert!(!m.is_speck(&window(&[], 0.0)), "a flat area is kept");
        // a colour alone is enough
        let mut red = window(&[], 0.0);
        red[12] = [9.0, 0.2, 0.2, 1.0];
        assert!(m.is_speck(&red));
        // scenes written before the option: every pixel takes the median, as before
        let old: MedianParams = serde_json::from_str(r#"{"size":2.0,"mix":0.5}"#).unwrap();
        assert!(!old.specks_only && old.job_params(0)[7] == 0.0);
    }

    #[test]
    fn sharpen_pixel() {
        let s = SharpenParams::default();
        assert_eq!(s.apply([0.5, 0.5, 0.5, 1.0], [0.25, 0.5, 1.0, 0.0], 1.0), [0.75, 0.5, 0.0, 1.0]);
        let two = SharpenParams { amount: 2.0, mix: 0.5, ..Default::default() };
        assert_eq!(two.apply([1.0, 0.0, 0.0, 1.0], [0.5, 0.0, 0.0, 1.0], 1.0), [1.5, 0.0, 0.0, 1.0]);
    }
}
