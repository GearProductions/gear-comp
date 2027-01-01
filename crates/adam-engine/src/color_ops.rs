//! Gear Comp's shared colour operations, CPU side: same formulas as `color_ops.wgsl` (GPU).
//! A single implementation per operation, called by every node that needs it;
//! the reference formulas are those of Grade (GearGrading). Non-regression:
//! `examples/color_ops_check.rs` (renders compared bit for bit).

/// "GearFilm" operations (Digital Film knobs), on the developed image.
pub mod gearfilm;

/// Gain of an exposure of `ev` stops: 2^ev.
pub fn exposure_gain(ev: f32) -> f32 {
    2f32.powf(ev)
}

/// Exposure: × 2^ev.
pub fn exposure(c: [f32; 3], ev: f32) -> [f32; 3] {
    let k = exposure_gain(ev);
    c.map(|v| v * k)
}

/// Luminance: weighted sum of the channels (the node's weights).
pub fn luma(c: [f32; 3], w: [f32; 3]) -> f32 {
    w[0] * c[0] + w[1] * c[1] + w[2] * c[2]
}

/// Saturation: deviation from luminance × factor (1 = unchanged, 0 = grey).
pub fn saturation(c: [f32; 3], f: f32, w: [f32; 3]) -> [f32; 3] {
    let y = luma(c, w);
    c.map(|v| y + (v - y) * f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposition() {
        assert_eq!(exposure_gain(1.0), 2.0);
        assert_eq!(exposure([0.18, 0.5, 1.0], -1.0), [0.09, 0.25, 0.5]);
    }
}
