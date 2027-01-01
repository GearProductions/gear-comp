use crate::image_io::InputSpace::Srgb;

fn channel(x: f32) -> (f32, f32) {
    (x, Srgb.decode_value(x))
}

// Keep HSV hue in linear light. Scale each channel's distance from the peak by the same gain.
fn vibrance(channels: [(f32, f32); 3], amount: f32) -> [f32; 3] {
    let rgb = channels.map(|(x, _)| x);
    let [r, g, b] = channels.map(|(_, linear)| linear);
    let v = r.max(g).max(b);
    let m = r.min(g).min(b);
    // Avoid rounding unchanged colours through the sRGB curve.
    if amount == 0.0 || v == m || (amount > 0.0 && m == 0.0) {
        return rgb;
    }
    let s = (v - m) / v;
    // Fade the adjustment into black below 1/16 linear.
    let light = 1.0 - (1.0 - 16.0 * v).max(0.0).powi(2);
    // Move the peak most at intermediate saturations, with less lift as it approaches white.
    let delta = light * (1.0 - v) * m * s * (2.0 - s * (1.0 - s));
    let apply = |a: f32| {
        if a == 0.0 {
            return rgb;
        }
        let (gain, lift) = if a > 0.0 {
            // Protect red through orange, tapering to zero at -60 and 45 degrees and at full saturation.
            let h = (g - b) / (v - m);
            let warm = if r == v { (1.0 + h).min(3.0 - 4.0 * h).clamp(0.0, 1.0) * (1.0 - s * s) } else { 0.0 };
            let t = a * (1.0 - warm * (1.0 - a));
            // Limit the boost near white and at high saturation. Warm hues get a lower ceiling.
            let boost = (5.0 / 6.0 - warm * (5.0 / 6.0 - 3.0 / 7.0)) * light * (1.0 - s) * (1.0 - m);
            (1.0 / (1.0 - t * boost), 0.25 * t)
        } else {
            // Strong colours retain up to three quarters of their saturation at the lowest setting.
            let keep = light * s * (1.0 + s) * 0.5;
            ((1.0 + a * (1.0 - keep)) * (1.0 + 0.25 * a), a)
        };
        let peak = v + lift * delta;
        [r, g, b].map(|x| Srgb.encode((peak * (1.0 - gain * ((v - x) / v))).clamp(0.0, 1.0)))
    };

    // Interpolate ten-point slider steps in document values to ease zero channels out of black.
    let step = amount / 10.0;
    let lo = step.floor();
    let f = step - lo;
    let x = apply(lo / 10.0);
    if f == 0.0 {
        return x;
    }
    let y = apply((lo + 1.0) / 10.0);
    [0, 1, 2].map(|i| x[i] + f * (y[i] - x[i]))
}

/// Photo Vibrance in document values, 33³ RGB triples with red slowest for tetrahedral interpolation.
pub fn vibrance_table(amount: f32) -> Vec<f32> {
    let a = amount.clamp(-100.0, 100.0);
    let axis: [_; 33] = std::array::from_fn(|i| channel(i as f32 / 32.0));
    let sample = |r, g, b| vibrance([axis[r], axis[g], axis[b]], a);
    let mut out = vec![[0.0; 3]; 33 * 33 * 33];
    let mut put = |r, g, b, rgb| out[(r * 33 + g) * 33 + b] = rgb;
    // Reuse the same colour in all six orders. Only a boost with red highest can depend on hue.
    for i in 0..33 {
        for j in i..33 {
            for k in j..33 {
                let [lo, mid, hi] = sample(i, j, k);
                put(i, j, k, [lo, mid, hi]);
                put(i, k, j, [lo, hi, mid]);
                put(j, i, k, [mid, lo, hi]);
                put(j, k, i, [mid, hi, lo]);
                if a > 0.0 && k > j {
                    put(k, i, j, sample(k, i, j));
                    put(k, j, i, sample(k, j, i));
                } else {
                    put(k, i, j, [hi, lo, mid]);
                    put(k, j, i, [hi, mid, lo]);
                }
            }
        }
    }
    out.into_flattened()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chroma([r, g, b]: [f32; 3]) -> f32 {
        r.max(g).max(b) - r.min(g).min(b)
    }

    #[test]
    fn cube_preserves_greys_and_chroma_increases_with_amount() {
        let mut previous = vec![0.0; 33 * 33 * 33];
        for amount in (-100..=100).step_by(5) {
            let cube = vibrance_table(amount as f32);
            assert_eq!(cube.len(), previous.len() * 3);
            for (i, triple) in cube.chunks_exact(3).enumerate() {
                let input = [i / (33 * 33), i / 33 % 33, i % 33].map(|x| x as f32 / 32.0);
                let rgb: [f32; 3] = triple.try_into().unwrap();
                if amount == 0 || chroma(input) == 0.0 {
                    assert_eq!(rgb, input);
                }
                assert!(rgb.iter().all(|x| (0.0..=1.0).contains(x)));
                assert!(chroma(rgb) >= previous[i], "{input:?} at {amount}");
                previous[i] = chroma(rgb);
            }
        }
    }

    #[test]
    fn boost_protects_warm_colours() {
        for a in [25.0, 50.0, 100.0] {
            let warm = vibrance([0.75, 0.6, 0.5].map(channel), a);
            let cool = vibrance([0.5, 0.6, 0.75].map(channel), a);
            assert!(chroma(warm) < chroma(cool));
        }
    }

    #[test]
    fn continuous_across_red_and_grey() {
        for a in [-100.0, 50.0, 100.0] {
            for ramp in [|t| [0.75, t, 0.5], |t| [t, 0.5, 0.5]] {
                let mut last = vibrance(ramp(0.0).map(channel), a);
                for i in 1..=4096 {
                    let next = vibrance(ramp(i as f32 / 4096.0).map(channel), a);
                    assert!((0..3).all(|c| (next[c] - last[c]).abs() < 1.0 / 255.0));
                    last = next;
                }
            }
        }
    }
}
