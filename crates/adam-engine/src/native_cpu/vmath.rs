//! exp2, log2, pow, cos and floor of f32 without a branch or a call (the Cephes polynomials):
//! in a loop over a few pixels the compiler makes them SIMD, where the system's functions are a
//! call per value (a dozen of them per pixel made the Grade slower than lavapipe, which runs its
//! own approximations 8 pixels at a time). Within one ulp of Rust's functions (the test below):
//! lavapipe's are not Rust's either, the kernels match it to a half's last bit all the same.

#[inline(always)]
fn sel(c: bool, a: f32, b: f32) -> f32 {
    if c {
        a
    } else {
        b
    }
}

/// 2^k for an integer k in [-126, 127], from its bits.
#[inline(always)]
fn pow2i(k: i32) -> f32 {
    f32::from_bits(((k + 127) << 23) as u32)
}

/// 1.5 × 2^23: x + it − it rounds x (|x| < 2^22) to an integer, ties to even (SSE2 has no
/// rounding instruction).
const ROUND: f32 = 12582912.0;

/// 2^x; 0 below −150, inf above 128, NaN kept.
#[inline(always)]
pub(super) fn exp2(x: f32) -> f32 {
    let xc = sel(x > 129.0, 129.0, x);
    let xc = sel(xc < -151.0, -151.0, xc);
    let t = xc + ROUND;
    let n = t - ROUND;
    let f = xc - n;
    let p = ((((1.535336188319500e-4 * f + 1.339887440266574e-3) * f + 9.618437357674640e-3) * f + 5.550332471162809e-2) * f + 2.402264791363012e-1)
        * f
        + 6.931472028550421e-1;
    // n from t's bits; 2^n in two factors (each a normal f32 for n in [−151, 129])
    let ni = t.to_bits() as i32 - ROUND.to_bits() as i32;
    let a = ni >> 1;
    (1.0 + f * p) * pow2i(a) * pow2i(ni - a)
}

/// log2(x); −inf for 0, NaN below 0 and for NaN, inf for inf.
#[inline(always)]
pub(super) fn log2(x: f32) -> f32 {
    // subnormals scaled by 2^24 first
    let sub = x < f32::MIN_POSITIVE;
    let xs = sel(sub, x * 16777216.0, x);
    let bits = xs.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 126 - sel(sub, 24.0, 0.0) as i32;
    // mantissa in [0.5, 1), then in [sqrt(1/2), sqrt(2)) − 1
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f00_0000);
    let small = m < std::f32::consts::FRAC_1_SQRT_2;
    let e = e - small as i32;
    let xm = sel(small, m + m - 1.0, m - 1.0);
    let z = xm * xm;
    let mut y = 7.0376836292e-2;
    y = y * xm - 1.1514610310e-1;
    y = y * xm + 1.1676998740e-1;
    y = y * xm - 1.2420140846e-1;
    y = y * xm + 1.4249322787e-1;
    y = y * xm - 1.6668057665e-1;
    y = y * xm + 2.0000714765e-1;
    y = y * xm - 2.4999993993e-1;
    y = y * xm + 3.3333331174e-1;
    let y = xm * (z * y) - 0.5 * z;
    // log2(1 + xm) = (xm + y) / ln 2, the factor split as 1 + LOG2EA
    const LOG2EA: f32 = 0.442_695_04;
    let r = xm * LOG2EA + y * LOG2EA + y + xm + e as f32;
    let r = sel(x == f32::INFINITY, x, r);
    let r = sel(x == 0.0, f32::NEG_INFINITY, r);
    sel(x < 0.0 || x.is_nan(), f32::NAN, r)
}

/// ln(x) = log2(x) × ln 2 (within 2 ulps).
#[inline(always)]
pub(super) fn ln(x: f32) -> f32 {
    log2(x) * std::f32::consts::LN_2
}

/// WGSL `pow` as lavapipe computes it: exp2(y × log2 x) (NaN for x < 0, 0^0 NaN too).
#[inline(always)]
pub(super) fn pow(x: f32, y: f32) -> f32 {
    exp2(y * log2(x))
}

/// cos(x) (to the last bit for |x| up to a few thousand; inf and NaN give NaN).
#[inline(always)]
pub(super) fn cos(x: f32) -> f32 {
    let ax = x.abs();
    let ac = sel(ax < 1e7, ax, 0.0);
    // the octant (even), and x reduced to [−π/4, π/4] (π/4 in three parts)
    // SAFETY: 0 <= ac × 4/π < 2^31
    let j = unsafe { (ac * std::f32::consts::FRAC_2_PI * 2.0).to_int_unchecked::<i32>() };
    let j = j + (j & 1);
    let y = j as f32;
    let r = ((ac - y * 0.78515625) - y * 2.418_756_5e-4) - y * 3.774_895e-8;
    let j = j & 7;
    let z = r * r;
    let c = ((2.443315711809948e-5 * z - 1.388731625493765e-3) * z + 4.166664568298827e-2) * z * z - 0.5 * z + 1.0;
    let s = ((-1.9515295891e-4 * z + 8.3321608736e-3) * z - 1.6666654611e-1) * z * r + r;
    // octant 0: cos r, 2: −sin r, 4: −cos r, 6: sin r
    let v = sel(j == 2 || j == 6, s, c);
    let v = sel(j == 2 || j == 4, -v, v);
    sel(ax.is_finite(), v, f32::NAN)
}

/// sin(x) = cos(x − π/2) (π/2 in two parts).
#[inline(always)]
pub(super) fn sin(x: f32) -> f32 {
    cos((x - 1.570_796_4) + 4.371_139e-8)
}

/// atan2(y, x) in (−π, π] (the Cephes polynomial of atan on [0, tan π/8], within 2 ulps of
/// Rust's away from 0); atan2(0, 0) = 0.
#[inline(always)]
pub(super) fn atan2(y: f32, x: f32) -> f32 {
    let (ax, ay) = (x.abs(), y.abs());
    let (mn, mx) = (ax.min(ay), ax.max(ay));
    let a = sel(mx > 0.0, mn / mx, 0.0);
    // a in [0, 1]: above tan π/8, atan a = π/4 + atan((a − 1) / (a + 1))
    let big = a > 0.414_213_57;
    let t = sel(big, (a - 1.0) / (a + 1.0), a);
    let z = t * t;
    let p = (((8.053_744_5e-2 * z - 1.387_768_6e-1) * z + 1.997_771_1e-1) * z - 3.333_294_9e-1) * z * t + t;
    let r = p + sel(big, std::f32::consts::FRAC_PI_4, 0.0);
    let r = sel(ay > ax, std::f32::consts::FRAC_PI_2 - r, r);
    let r = sel(x < 0.0, std::f32::consts::PI - r, r);
    sel(y < 0.0, -r, r)
}

/// floor(x).
#[inline(always)]
pub(super) fn floor(x: f32) -> f32 {
    // SAFETY: clamped to ±1e9 (NaN to −1e9 by `max`)
    let t = unsafe { x.max(-1e9).min(1e9).to_int_unchecked::<i32>() } as f32;
    let f = sel(t > x, t - 1.0, t);
    // x itself when an integer (−0 keeps its sign); from 2^23 on, every f32 is one
    sel(x.abs() < 8388608.0 && f != x, f, x)
}

#[cfg(test)]
mod tests {
    fn ulps(a: f32, b: f32) -> u64 {
        if a == b || (a.is_nan() && b.is_nan()) {
            return 0;
        }
        (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs()
    }

    /// Within one ulp of the exact values over their whole range (cos: where it is not near 0,
    /// to an ulp of 1e-3 there), pow within the rounding of y × log2 x; the special values alike.
    /// Exact: computed in f64, for a system's own f32 functions differ from one Windows to another.
    #[test]
    fn as_close_as_f32_allows() {
        let mut worst = [0u64; 6];
        // every 997th f32 from 0 to the largest (subnormals included), both signs
        for bits in (1..0x7f80_0000u32).step_by(997) {
            let x = f32::from_bits(bits);
            for v in [x, -x] {
                worst[0] = worst[0].max(ulps(super::log2(v), (v as f64).log2() as f32));
                worst[5] = worst[5].max(ulps(super::ln(v), (v as f64).ln() as f32));
                worst[1] = worst[1].max(ulps(super::exp2(v.max(-160.0).min(160.0)), (v.max(-160.0).min(160.0) as f64).exp2() as f32));
                if v.abs() < 1e4 {
                    let (a, b) = (super::cos(v), (v as f64).cos() as f32);
                    worst[2] = worst[2].max(if b.abs() < 1e-3 { ((a - b).abs() > 1.2e-10) as u64 * 99 } else { ulps(a, b) });
                    worst[3] = worst[3].max(ulps(super::floor(v), v.floor()));
                }
                if v > 0.0 && v < 1e6 {
                    // f32's exp2(y × log2 x) (lavapipe's too): the rounding of log2 x and of the
                    // product, ~1e-7 of t = y × log2 x each, × ln 2 in the result: ~1.4 |t| ulps
                    let tol = |y: f32| 2 + ((y * v.log2()).abs() * 2.0) as u64;
                    for y in [0.45f32, 2.4, 6.0] {
                        worst[4] = worst[4].max(ulps(super::pow(v, y), (v as f64).powf(y as f64) as f32).saturating_sub(tol(y)));
                    }
                }
            }
        }
        assert!(worst[..4].iter().all(|&u| u <= 1) && worst[4] == 0 && worst[5] <= 2, "log2, exp2, cos, floor, pow, ln: {worst:?}");
        let (inf, nan) = (f32::INFINITY, f32::NAN);
        assert_eq!([super::log2(0.0), super::log2(inf), super::exp2(-200.0), super::exp2(200.0), super::pow(0.0, 2.0)], [-inf, inf, 0.0, inf, 0.0]);
        assert_eq!([super::exp2(-140.5), super::floor(-0.5), super::floor(1e10), super::floor(-3.0)], [(-140.5f32).exp2(), -1.0, 1e10, -3.0]);
        assert!(super::floor(-0.0).is_sign_negative());
        // sin and atan2 (perceptual Color Mixer): a turn of angles, every quadrant
        let mut worst_trig = 0f32;
        for k in -2000..=2000 {
            let x = k as f32 * 0.0031;
            worst_trig = worst_trig.max((super::sin(x) - x.sin()).abs());
            for r in [1e-3f32, 0.7, 40.0] {
                let (yy, xx) = (r * x.sin(), r * x.cos());
                worst_trig = worst_trig.max((super::atan2(yy, xx) - yy.atan2(xx)).abs());
            }
        }
        assert!(worst_trig < 4e-7, "sin, atan2: {worst_trig}");
        assert_eq!([super::atan2(0.0, 0.0), super::atan2(0.0, 1.0)], [0.0, 0.0]);
        for v in [super::log2(-1.0), super::log2(nan), super::exp2(nan), super::cos(inf), super::cos(nan), super::pow(-1.0, 2.0), super::floor(nan)] {
            assert!(v.is_nan());
        }
    }
}
