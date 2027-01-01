//! ChromaKeyer. Colour-difference key (classic screen-difference
//! method):
//! - the screen colour S is desaturated by the gain (S' = m + (S − m) / gain, m = 0.333 × sum);
//! - the main component of S' / bias is compared with the other two, weighted by the balance
//!   (the smaller gets 1 − balance): d(c) = c_p − ((1 − b) c_low + b c_high);
//! - screen amount k = gain × d(C / bias) / d(S' / bias), ≥ 0;
//! - foreground F = max(C − k_despill S, 0) (the despill, with its own bias);
//! - alpha = max(1 − k, max(C − k S)); the chroma gain reduces k by 0.666 × the maximum gap between
//!   the chromaticities (c / sum) of the pixel and of the screen;
//! - white / black points: an S-curve (`curve`) between the two;
//! - edge replacement: colour × u(alpha), u = 4a(1 − a) (hard), triangle (linear),
//!   1 − √(1 − triangle) (soft); "add-in matte fix": u + (1 − u) × alpha added by the points.
//!
//! In addition: a clean plate ("plate" input: per-pixel screen colour, for
//! badly lit screens), an inside mask and an exclusion (garbage) mask, a
//! "matte" view and a status view (black = transparent, white = opaque, grey = partial, blue = inside
//! mask, red = exclusion).

/// Views (the first two: standard).
pub const CHROMAKEY_VIEWS: [&str; 4] = ["final result", "intermediate result", "matte", "status"];
/// Inside mask taken from the source alpha.
pub const CHROMAKEY_INSIDE: [&str; 2] = ["ignore", "source alpha"];
/// Edge colour replacement.
pub const CHROMAKEY_REPLACE: [&str; 4] = ["ignore", "edge hard color", "edge linear color", "edge soft color"];

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ChromaKeyParams {
    pub screen: [f32; 3],
    pub screen_gain: f32,
    pub screen_balance: f32,
    pub chroma_gain: f32,
    pub white_point: f32,
    pub black_point: f32,
    pub alpha_bias: [f32; 3],
    pub inside: u32,
    pub override_despill: bool,
    pub despill_bias: [f32; 3],
    pub replace: u32,
    pub replace_alpha_diff: bool,
    pub replace_color: [f32; 3],
    pub replace_amount: f32,
    pub premultiply: bool,
    pub view: u32,
    pub inside_invert: bool,
    pub garbage_invert: bool,
}

impl Default for ChromaKeyParams {
    fn default() -> Self {
        ChromaKeyParams {
            screen: [0.1, 0.5, 0.15],
            screen_gain: 1.0,
            screen_balance: 0.5,
            chroma_gain: 0.0,
            white_point: 1.0,
            black_point: 0.0,
            alpha_bias: [0.5; 3],
            inside: 0,
            override_despill: false,
            despill_bias: [0.5; 3],
            replace: 0,
            replace_alpha_diff: false,
            replace_color: [1.0; 3],
            replace_amount: 1.0,
            premultiply: true,
            view: 0,
            inside_invert: false,
            garbage_invert: false,
        }
    }
}

/// S-curve of the white / black points: a hyperbolic tangent around 0.5, which passes 0 and 1 by
/// 0.00125 so that a matte reaches them before the ends. Kernel: `ck_curve`.
pub fn curve(x: f32) -> f32 {
    0.5 + 0.51 * (4.75 * (x.clamp(0.0, 1.0) - 0.5)).tanh()
}

impl ChromaKeyParams {
    /// Colour-difference weights (already divided by the bias): k = gain × (w · C) / (w · S').
    pub fn weights(&self, bias: [f32; 3]) -> [f32; 3] {
        let b = bias.map(|v| v.max(1e-6));
        let sg = self.screen_gained(self.screen);
        let sw = [sg[0] / b[0], sg[1] / b[1], sg[2] / b[2]];
        let p = if sw[0] >= sw[1] && sw[0] >= sw[2] {
            0
        } else if sw[1] >= sw[2] {
            1
        } else {
            2
        };
        let (o0, o1) = match p {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let (lo, hi) = if sw[o0] <= sw[o1] { (o0, o1) } else { (o1, o0) };
        let bal = self.screen_balance;
        let mut w = [0.0f32; 3];
        w[p] = 1.0 / b[p];
        w[lo] = -(1.0 - bal) / b[lo];
        w[hi] = -bal / b[hi];
        w
    }

    /// Screen colour desaturated by the gain.
    pub fn screen_gained(&self, s: [f32; 3]) -> [f32; 3] {
        let g = self.screen_gain.max(1e-4);
        let m = 0.333 * (s[0] + s[1] + s[2]);
        s.map(|v| m + (v - m) / g)
    }

    fn despill_weights(&self) -> [f32; 3] {
        self.weights(if self.override_despill { self.despill_bias } else { self.alpha_bias })
    }

    /// Words of the kernel's aux block (k_chromakey): 17 f32 then 10 flags.
    pub fn words(&self, plate: bool, inside: bool, garbage: bool) -> Vec<u32> {
        let wa = self.weights(self.alpha_bias);
        let wd = self.despill_weights();
        #[rustfmt::skip]
        let f = [
            self.screen[0], self.screen[1], self.screen[2], self.screen_gain.max(1e-4),
            wa[0], wa[1], wa[2], self.chroma_gain,
            wd[0], wd[1], wd[2], self.white_point,
            self.replace_color[0], self.replace_color[1], self.replace_color[2], self.replace_amount,
            self.black_point,
        ];
        let mut v: Vec<u32> = f.iter().map(|x| x.to_bits()).collect();
        let flags = [
            self.inside,
            self.replace,
            self.replace_alpha_diff as u32,
            self.premultiply as u32,
            self.view,
            plate as u32,
            inside as u32,
            garbage as u32,
            self.inside_invert as u32,
            self.garbage_invert as u32,
        ];
        v.extend_from_slice(&flags);
        v
    }

    /// One pixel on the CPU (kernel reference). `plate`: local screen colour;
    /// `inside` / `garbage`: mask alphas, already inverted if needed (0 without mask).
    pub fn pixel(&self, c: [f32; 4], plate: Option<[f32; 3]>, inside: f32, garbage: f32) -> [f32; 4] {
        let s = plate.unwrap_or(self.screen);
        let sg = self.screen_gained(s);
        let g = self.screen_gain.max(1e-4);
        let dot = |w: [f32; 3], v: [f32; 3]| w[0] * v[0] + w[1] * v[1] + w[2] * v[2];
        let amount = |w: [f32; 3]| {
            let den = dot(w, sg);
            if den.abs() < 1e-12 {
                0.0
            } else {
                (g * dot(w, [c[0], c[1], c[2]]) / den).max(0.0)
            }
        };
        let (ka, kd) = (amount(self.weights(self.alpha_bias)), amount(self.despill_weights()));
        let f = [0, 1, 2].map(|i| (c[i] - kd * s[i]).max(0.0));
        let (sc, ss) = (c[0] + c[1] + c[2], s[0] + s[1] + s[2]);
        let e = if sc > 1e-12 && ss > 1e-12 { 0.666 * (0..3).map(|i| (c[i] / sc - s[i] / ss).abs()).fold(0.0, f32::max) } else { 0.0 };
        let k2 = (ka - self.chroma_gain * e).max(0.0);
        let res = (0..3).map(|i| (c[i] - k2 * s[i]).max(0.0)).fold(0.0, f32::max);
        let mut a0 = (1.0 - k2).max(res).clamp(0.0, 1.0);
        if self.inside == 1 {
            a0 = 1.0 - (1.0 - a0) * (1.0 - c[3].clamp(0.0, 1.0));
        }
        a0 = 1.0 - (1.0 - a0) * (1.0 - inside.clamp(0.0, 1.0));
        let (wp, bp) = (self.white_point, self.black_point);
        let mut a = a0;
        if wp < 1.0 || bp > 0.0 {
            let x = (a0 - bp) / (wp - bp).max(1e-6);
            a = if x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else {
                (a0 - bp + (1.0 - wp + bp) * curve(x)).clamp(0.0, 1.0)
            };
        }
        a *= 1.0 - garbage.clamp(0.0, 1.0);
        match self.view {
            1 => return [c[0], c[1], c[2], a],
            2 => return [a, a, a, a],
            _ => {}
        }
        let mut out = f;
        if self.replace > 0 {
            let t = 1.0 - (1.0 - 2.0 * a).abs();
            let mut u = match self.replace {
                1 => 1.0 - (1.0 - t) * (1.0 - t),
                2 => t,
                _ => 1.0 - (1.0 - t).max(0.0).sqrt(),
            };
            if self.replace_alpha_diff {
                u += (1.0 - u) * (a - a0).max(0.0);
            }
            for (o, rc) in out.iter_mut().zip(self.replace_color) {
                *o += self.replace_amount * u * rc;
            }
        }
        if self.premultiply {
            out = out.map(|v| v * a);
        }
        [out[0], out[1], out[2], a]
    }
}
