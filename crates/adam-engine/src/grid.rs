//! Grid (black-box measured: error ≤ 5e-6 over 23 settings):
//! - lines `size` pixels wide, spaced by (format − size) / number, starting from
//!   `translate` and repeated endlessly; exact coverage of each pixel (box filter), vertical
//!   and horizontal lines combined with screen (a = ax + ay − ax·ay);
//! - invert, opacity; solid colour or ramp between two points (linear, smooth0 = t²,
//!   smooth1 = 1 − (1 − t)², smooth = t²(3 − 2t)), read at the pixel's bottom-left corner;
//! - output: colour × a over the input; "replace" and "premult" channels take
//!   colour × a alone (the input disappears); selected output channels (rgba, rgb, alpha).
//!
//! Gear Comp coordinates (y down, lines counted from the top): same grid as with y up
//! with translate.y = height − size.y − translate.y (y up), and the ramp points
//! flipped (y = height − y up).
//!
//! In addition: grid projected into the scene through the position pass (P): ground (XZ),
//! wall (XY or YZ) or all three planes; spacing and origin in scene units, rotation around
//! the plane normal, strokes in scene units or in pixels (constant on screen), a
//! major line every N lines. Strokes smoothed according to the pixel footprint in the
//! scene (P differences with neighbouring pixels); background without P (0, 0, 0) left as is.

/// Grid source.
pub const GRID_SOURCES: [&str; 2] = ["image (pixel grid)", "P pass (3D)"];
/// Planes of the projected grid.
pub const GRID_PLANES: [&str; 4] = ["floor (XZ)", "wall (XY)", "wall (YZ)", "all three planes"];
/// Colour ramp.
pub const GRID_RAMPS: [&str; 5] = ["none", "linear", "smooth0", "smooth1", "smooth"];
/// Output channels and "premult" channels.
pub const GRID_OUTPUTS: [&str; 3] = ["rgba", "rgb", "alpha"];
pub const GRID_PREMULTS: [&str; 4] = ["none", "rgba", "rgb", "alpha"];

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GridParams {
    /// Number of cells (x, y) and line width (pixels).
    pub number: [f32; 2],
    pub size: [f32; 2],
    pub translate: [f32; 2],
    pub output: u32,
    pub premult: u32,
    pub replace: bool,
    pub invert: bool,
    pub opacity: f32,
    pub ramp: u32,
    pub color: [f32; 4],
    pub color0: [f32; 4],
    pub p0: [f32; 2],
    pub p1: [f32; 2],
    pub mix: f32,
    pub mask_invert: bool,
    /// 0 image, 1 P pass.
    pub source: u32,
    pub layer: String,
    pub plane: u32,
    /// Grid spacing on X, Y, Z (scene units).
    pub spacing: [f32; 3],
    pub origin: [f32; 3],
    /// Degrees, around the plane normal (around Y for the ground and the three planes).
    pub rotate: f32,
    pub line_width: f32,
    /// Stroke width in pixels (otherwise in scene units).
    pub width_px: bool,
    /// A major line every `major_every` lines (0: none), `major_scale` times wider.
    pub major_every: u32,
    pub major_scale: f32,
    /// Pixel clicked for the origin (marker in the viewer).
    pub pick: Option<[f32; 2]>,
}

impl Default for GridParams {
    fn default() -> Self {
        GridParams {
            number: [10.0, 10.0],
            size: [1.0, 1.0],
            translate: [0.0, 0.0],
            output: 0,
            premult: 0,
            replace: false,
            invert: false,
            opacity: 1.0,
            ramp: 0,
            color: [1.0; 4],
            color0: [0.0; 4],
            p0: [100.0, 100.0],
            p1: [100.0, 400.0],
            mix: 1.0,
            mask_invert: false,
            source: 0,
            layer: "P".into(),
            plane: 0,
            spacing: [100.0; 3],
            origin: [0.0; 3],
            rotate: 0.0,
            line_width: 1.5,
            width_px: true,
            major_every: 0,
            major_scale: 2.0,
            pick: None,
        }
    }
}

/// Coverage of a pixel interval [x0, x1] (full-resolution pixels) by the lines
/// [t + k·s, t + k·s + size] of an axis (averaged over the interval).
pub fn axis_cover(x0: f32, x1: f32, n: f32, size: f32, t: f32, len: f32) -> f32 {
    let size = size.max(0.0);
    let n = n.max(1e-4);
    let s = ((len - size) / n).max(1e-4);
    let k0 = ((x0 - size - t) / s).floor();
    let k1 = ((x1 - t) / s).floor();
    let w = (x1 - x0).max(1e-6);
    if k1 - k0 > 64.0 {
        // pixel much wider than the cells (very zoomed-out view): average density
        return (size / s).min(1.0);
    }
    let mut c = 0.0;
    let mut k = k0;
    // at most 65 lines (k1 - k0 <= 64). The count is what ends the loop: far from the origin
    // k + 1.0 is k again (a float past 2^24 has no room for 1)
    for _ in 0..66 {
        if !(k <= k1) {
            break;
        }
        let st = t + k * s;
        c += ((x1.min(st + size)) - x0.max(st)).max(0.0);
        k += 1.0;
    }
    (c / w).min(1.0)
}

/// Coverage of a scene coordinate `q` (spacing `s`) by a stroke, the pixel footprint
/// being `fw` (scene units): half-width `hw`, major lines widened.
pub fn p_line_cover(q: f32, fw: f32, s: f32, hw: f32, major_every: u32, major_scale: f32) -> f32 {
    let s = s.max(1e-6);
    let k = (q / s).round();
    let mut hw = hw.max(0.0);
    if major_every > 0 && (k.rem_euclid(major_every as f32)) == 0.0 {
        hw *= major_scale.max(0.0);
    }
    if fw >= s {
        // several lines in the pixel: average density
        return (2.0 * hw / s).min(1.0);
    }
    let d = (q - k * s).abs();
    if fw < 1e-9 {
        return if d <= hw { 1.0 } else { 0.0 };
    }
    ((d + 0.5 * fw).min(hw) - (d - 0.5 * fw).max(-hw)).max(0.0) / fw
}

impl GridParams {
    /// Traced scene coordinates (relative to the origin, rotated) and their spacings: 2 or 3.
    pub fn p_coords(&self, p: [f32; 3]) -> ([f32; 3], [f32; 3], usize) {
        let (c, s) = (self.rotate.to_radians().cos(), self.rotate.to_radians().sin());
        let d = [p[0] - self.origin[0], p[1] - self.origin[1], p[2] - self.origin[2]];
        let rot = |a: f32, b: f32| (c * a - s * b, s * a + c * b);
        let sp = self.spacing;
        match self.plane {
            1 => {
                let (u, v) = rot(d[0], d[1]);
                ([u, v, 0.0], [sp[0], sp[1], 1.0], 2)
            }
            2 => {
                let (u, v) = rot(d[1], d[2]);
                ([u, v, 0.0], [sp[1], sp[2], 1.0], 2)
            }
            3 => {
                let (u, w) = rot(d[0], d[2]);
                ([u, d[1], w], [sp[0], sp[1], sp[2]], 3)
            }
            _ => {
                let (u, v) = rot(d[0], d[2]);
                ([u, v, 0.0], [sp[0], sp[2], 1.0], 2)
            }
        }
    }

    /// Alpha of the projected grid at the pixel with position `p`, neighbours in x (left, right) and
    /// in y (up, down) when they exist and have a position; `px_scale` = full-resolution
    /// pixels per pixel (2^level).
    pub fn p_alpha(&self, p: [f32; 3], nx: [Option<[f32; 3]>; 2], ny: [Option<[f32; 3]>; 2], px_scale: f32) -> f32 {
        if p == [0.0; 3] || !p.iter().all(|v| v.is_finite()) {
            return 0.0;
        }
        let (q, s, n) = self.p_coords(p);
        // smallest difference of the two sides (an object edge does not count)
        let diff = |nb: [Option<[f32; 3]>; 2], i: usize| -> f32 {
            let mut best: Option<f32> = None;
            for o in nb.iter().flatten() {
                if *o == [0.0; 3] {
                    continue;
                }
                let dq = (self.p_coords(*o).0[i] - q[i]).abs();
                best = Some(best.map_or(dq, |b: f32| b.min(dq)));
            }
            best.unwrap_or(0.0)
        };
        let mut keep = 1.0;
        for i in 0..n {
            let fw = diff(nx, i) + diff(ny, i);
            let hw = if self.width_px { 0.5 * self.line_width * fw / px_scale.max(1.0) } else { 0.5 * self.line_width };
            keep *= 1.0 - p_line_cover(q[i], fw, s[i], hw, self.major_every, self.major_scale);
        }
        1.0 - keep
    }

    /// Alpha of the image grid at pixel (px, py) of level `level` (w × h full-resolution image).
    pub fn image_alpha(&self, px: u32, py: u32, level: u32, w: u32, h: u32) -> f32 {
        let sc = (1u32 << level) as f32;
        let (x0, y0) = (px as f32 * sc, py as f32 * sc);
        let ax = axis_cover(x0, x0 + sc, self.number[0], self.size[0], self.translate[0], w as f32);
        let ay = axis_cover(y0, y0 + sc, self.number[1], self.size[1], self.translate[1], h as f32);
        ax + ay - ax * ay
    }

    /// Colour at full-resolution pixel (x, y) (ramp sample point).
    pub fn color_at(&self, x: f32, y: f32) -> [f32; 4] {
        if self.ramp == 0 {
            return self.color;
        }
        let d = [self.p1[0] - self.p0[0], self.p1[1] - self.p0[1]];
        let dd = d[0] * d[0] + d[1] * d[1];
        let t = if dd > 0.0 { (((x - self.p0[0]) * d[0] + (y - self.p0[1]) * d[1]) / dd).clamp(0.0, 1.0) } else { 0.0 };
        let f = match self.ramp {
            2 => t * t,
            3 => 1.0 - (1.0 - t) * (1.0 - t),
            4 => t * t * (3.0 - 2.0 * t),
            _ => t,
        };
        [0, 1, 2, 3].map(|i| self.color0[i] + (self.color[i] - self.color0[i]) * f)
    }

    /// Ramp sample point for pixel (px, py) of the level (bottom-left corner of the
    /// pixel at level 0; centre of the block at other levels).
    pub fn ramp_point(px: u32, py: u32, level: u32) -> (f32, f32) {
        let sc = (1u32 << level) as f32;
        ((px as f32 + 0.5) * sc - 0.5, (py as f32 + 0.5) * sc + 0.5)
    }

    /// Composited image: shape `g` (before invert), input `src`, colour `c`, mask `mask`.
    pub fn composite(&self, g: f32, src: [f32; 4], c: [f32; 4], mask: f32) -> [f32; 4] {
        let g = if self.invert { 1.0 - g } else { g };
        let a = g * self.opacity;
        let out_ch: &[usize] = match self.output {
            1 => &[0, 1, 2],
            2 => &[3],
            _ => &[0, 1, 2, 3],
        };
        let pm_ch: &[usize] = match self.premult {
            1 => &[0, 1, 2, 3],
            2 => &[0, 1, 2],
            3 => &[3],
            _ => &[],
        };
        let mut o = src;
        for &ch in out_ch {
            o[ch] = if self.replace || pm_ch.contains(&ch) { c[ch] * a } else { c[ch] * a + src[ch] * (1.0 - a) };
        }
        let m = (self.mix * mask).clamp(0.0, 1.0);
        [0, 1, 2, 3].map(|i| src[i] + (o[i] - src[i]) * m)
    }

    /// Words of the kernel's aux block (k_grid): 32 f32 then 12 flags.
    pub fn words(&self, w: u32, h: u32, p_float: bool, has_p: bool) -> Vec<u32> {
        let r = self.rotate.to_radians();
        #[rustfmt::skip]
        let f: [f32; 32] = [
            self.number[0], self.number[1], self.size[0], self.size[1],
            self.translate[0], self.translate[1], self.opacity, self.mix,
            self.color[0], self.color[1], self.color[2], self.color[3],
            self.color0[0], self.color0[1], self.color0[2], self.color0[3],
            self.p0[0], self.p0[1], self.p1[0], self.p1[1],
            self.spacing[0], self.spacing[1], self.spacing[2], self.origin[0],
            self.origin[1], self.origin[2], r.cos(), r.sin(),
            self.line_width, self.major_scale, w as f32, h as f32,
        ];
        let mut v: Vec<u32> = f.iter().map(|x| x.to_bits()).collect();
        v.extend_from_slice(&[
            self.output,
            self.premult,
            self.replace as u32,
            self.invert as u32,
            self.ramp,
            self.mask_invert as u32,
            self.source,
            self.plane,
            self.width_px as u32,
            self.major_every,
            p_float as u32,
            has_p as u32,
        ]);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lines far from the origin (translate 1e9: the line numbers are past 2^24, where a float
    /// has no room for + 1) or a NaN: the count of lines ends the loop.
    #[test]
    fn coverage_far_from_the_origin_ends() {
        for t in [1e9, -1e9, 3e38, f32::NAN] {
            let c = axis_cover(5.0, 6.0, 10.0, 1.0, t, 64.0);
            assert!(c.is_nan() || (0.0..=1.0).contains(&c), "translate {t}: {c}");
        }
        // near the origin nothing changes: lines 1 px wide every 6.3 px from 0
        assert_eq!(axis_cover(0.0, 1.0, 10.0, 1.0, 0.0, 64.0), 1.0);
        assert_eq!(axis_cover(3.0, 4.0, 10.0, 1.0, 0.0, 64.0), 0.0);
        assert!((axis_cover(6.0, 7.0, 10.0, 1.0, 0.0, 64.0) - 0.7).abs() < 1e-4);
    }
}
