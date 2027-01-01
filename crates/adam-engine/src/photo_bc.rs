// One stop of gain per 110 points. Join the straight line at half output to white
// with a cubic Hermite segment. Roll off the white slope at 12 times the gain increase,
// keeping a minimum slope of 0.1 so the curve stays invertible.
fn lift(amount: f64) -> impl Fn(f64) -> f64 {
    let gain = (amount / 110.0).exp2();
    let knee = 0.5 / gain;
    let white = (1.0 / (1.0 + 12.0 * (gain - 1.0))).max(0.1);
    move |x| {
        let t = ((x - knee) / (1.0 - knee)).max(0.0);
        gain * x + t * t * ((1.0 - knee) * (gain - white) * (1.0 - t) - (gain - 1.0) * (3.0 - 2.0 * t))
    }
}

fn brightness_step(amount: f32, darken: bool) -> [f32; 256] {
    if amount == 0.0 {
        return [0.0; 256];
    }
    // Apply the excess in a second pass so the shoulder never turns down.
    let first = lift(amount.min(100.0) as f64);
    let second = lift((amount - 100.0).max(0.0) as f64);
    let up = |x| second(first(x));
    std::array::from_fn(|i| {
        if i == 0 || i == 255 {
            return 0.0;
        }
        let x = i as f64 / 255.0;
        if !darken {
            return (up(x) - x) as f32;
        }
        // Bisect the same curve for the 24 bits of an f32 significand.
        let (mut lo, mut hi) = (0.0, x);
        for _ in 0..24 {
            let mid = (lo + hi) * 0.5;
            if up(mid) < x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        ((lo + hi) * 0.5 - x) as f32
    })
}

pub(crate) fn brightness(amount: f32) -> [f32; 256] {
    // Blend in document values, with finer slider steps near zero.
    let a = amount.abs().min(150.0);
    let step = if a < 20.0 {
        10.0
    } else if a < 60.0 {
        20.0
    } else {
        30.0
    };
    let lo = (a / step).floor() * step;
    let low = brightness_step(lo, amount < 0.0);
    if a == lo {
        return low;
    }
    let high = brightness_step(lo + step, amount < 0.0);
    let f = (a - lo) / step;
    std::array::from_fn(|i| low[i] + f * (high[i] - low[i]))
}

// Compress the key's light to dark ratio. Below 0.71, bias the pivot further
// towards the shadows, down to a minimum of 18% of the range.
fn pivot(key: f32) -> f32 {
    let dark = (0.71 - key).max(0.0);
    let ratio = 1.18 * ((1.0 - key) / key).powf(0.455);
    (1.0 / (1.0 + ratio * (1.8 * dark * dark).exp())).max(0.18)
}

// Bend each side of the pivot separately. The shadow correction fades out quadratically
// at the pivot, with a short ramp from black to keep zero fixed.
fn bend(p: f32, boost: bool) -> impl Fn(f32) -> f32 {
    // Limit the shadow tilt as the highlight range shrinks. When deepening shadows,
    // double the toe width and halve the downward tilt.
    let full_width = 0.07;
    let full_tilt = 0.25;
    let ratio = (p / (1.0 - p)).min(5.0);
    let (slope, tilt, width, depth) = if boost {
        (0.76, 0.155 * ratio - full_tilt * 0.5, full_width, full_width * (1.0 - p))
    } else {
        (0.6, 0.155 * ratio.max(1.0) - full_tilt, full_width * 0.5, 0.125 * (0.83 - p))
    };
    let toe = depth.clamp(0.016, 0.052);
    // A low pivot gives more highlight lift, with half the weight when reducing contrast.
    let lift = 0.014 * (1.0 / p - 2.0);
    move |x| {
        if x < p {
            let u = 1.0 - x / p;
            -slope * x * u + (tilt * x - toe * (x / width).min(1.0)) * u * u
        } else {
            let v = (x - p) / (1.0 - p);
            let gain = if boost { slope + lift } else { 0.57 + 0.23 * v + 0.5 * lift };
            gain * v * (1.0 - x)
        }
    }
}

pub(crate) fn contrast(amount: f32, key: f32, early: bool) -> [f32; 256] {
    let a = amount.clamp(-50.0, 100.0) / 100.0;
    if a == 0.0 {
        return [0.0; 256];
    }
    if early {
        // Two parabolas with equal slope at mid-grey.
        return std::array::from_fn(|i| {
            let x = i as f32 / 255.0;
            0.76 * a * (2.0 * x - 1.0) * x.min(1.0 - x)
        });
    }
    // Blend curves over broad steps in dark images and finer steps near white,
    // where the pivot moves fastest. Use mid-grey for an unknown key.
    let k = if key >= 0.0 { key.clamp(0.04, 0.982) } else { 0.735 };
    let (start, end, steps) = if k < 0.39 {
        (0.04, 0.39, 1.0)
    } else if k < 0.885 {
        (0.39, 0.885, 6.0)
    } else {
        (0.885, 0.982, 2.0)
    };
    let step = (end - start) / steps;
    let t = (k - start) / step;
    let i = t.floor().min(steps - 1.0);
    let f = t - i;
    let left = bend(pivot(start + i * step), a >= 0.0);
    let right = bend(pivot(start + (i + 1.0) * step), a >= 0.0);
    std::array::from_fn(|i| {
        let x = i as f32 / 255.0;
        let y = left(x);
        let change = y + f * (right(x) - y);
        // A strong boost can exhaust the shadows. Hold them at black.
        (a * change).max(-x)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_curve(delta: [f32; 256]) {
        assert_eq!(delta[0], 0.0);
        assert_eq!(delta[255], 0.0);
        let mut last = 0.0;
        for (i, d) in delta.into_iter().enumerate() {
            let y = i as f32 / 255.0 + d;
            assert!(y >= last, "decrease at {i} from {last} to {y}");
            last = y;
        }
    }

    #[test]
    fn identity_and_monotone_ramps() {
        assert_eq!(brightness(0.0), [0.0; 256]);
        let mut last = f32::NEG_INFINITY;
        for b in -150..=150 {
            let curve = brightness(b as f32);
            check_curve(curve);
            assert!(curve.iter().all(|d| d * b as f32 >= 0.0));
            assert!(curve[128] > last);
            last = curve[128];
        }
        for early in [false, true] {
            for i in -1..=100 {
                let key = i as f32 / 100.0;
                assert_eq!(contrast(0.0, key, early), [0.0; 256]);
                for c in (-50..=100).step_by(5) {
                    check_curve(contrast(c as f32, key, early));
                }
            }
        }
    }

    #[test]
    fn only_modern_contrast_follows_the_image() {
        for c in [-50.0, 100.0] {
            assert_eq!(contrast(c, 0.0, true), contrast(c, 1.0, true));
            assert!(contrast(c, 0.0, false)[128] * c > 0.0);
            assert!(contrast(c, 1.0, false)[128] * c < 0.0);
        }
    }

    #[test]
    fn contrast_steepens_the_midtones() {
        for early in [false, true] {
            let mut last = f32::NEG_INFINITY;
            for c in -50..=100 {
                let d = contrast(c as f32, 0.6, early);
                let rise = d[144] - d[111];
                assert!(rise > last);
                last = rise;
            }
        }
    }

    fn close(a: [f32; 256], b: [f32; 256]) {
        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1.0 / 255.0));
    }

    #[test]
    fn continuous_in_key_and_setting() {
        for c in [-50.0, 100.0] {
            let mut last = contrast(c, 0.0, false);
            for i in 1..=4096 {
                let next = contrast(c, i as f32 / 4096.0, false);
                close(last, next);
                last = next;
            }
        }
        for i in -150..=150 {
            let a = i as f32;
            close(brightness(a - 0.001), brightness(a + 0.001));
            for early in [false, true] {
                close(contrast(a - 0.001, 0.5, early), contrast(a + 0.001, 0.5, early));
            }
        }
    }
}
