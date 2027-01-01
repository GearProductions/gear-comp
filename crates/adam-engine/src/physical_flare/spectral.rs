//! Spectral helpers for the physical camera: CIE 1931 colour matching
//! functions, the Rec.709 weight of a wavelength, and glass dispersion.
//!
//! The camera samples one wavelength per path when the lens disperses light
//! (chromatic aberration); the path's RGB weight is the wavelength's Rec.709
//! colour, normalised so a flat spectrum stays white on average. The same
//! weights colour the diffraction pattern (bloom) and the flare ghosts.

/// Visible range sampled by the camera (nm).
pub const LAMBDA_MIN: f32 = 380.0;
pub const LAMBDA_MAX: f32 = 720.0;
/// Fraunhofer lines used to specify dispersion: F (blue), d (yellow), C (red).
pub const LAMBDA_F: f32 = 486.13;
pub const LAMBDA_D: f32 = 587.56;
pub const LAMBDA_C: f32 = 656.27;

fn lobe(x: f32, mu: f32, s1: f32, s2: f32) -> f32 {
    let t = (x - mu) / if x < mu { s1 } else { s2 };
    (-0.5 * t * t).exp()
}

/// CIE 1931 2° colour matching functions, multi-lobe fit of Wyman, Sloan
/// and Shirley 2013 ("Simple Analytic Approximations to the CIE XYZ Color
/// Matching Functions").
pub fn cie_xyz(lambda: f32) -> [f32; 3] {
    let x = 1.056 * lobe(lambda, 599.8, 37.9, 31.0) + 0.362 * lobe(lambda, 442.0, 16.0, 26.7) - 0.065 * lobe(lambda, 501.1, 20.4, 26.2);
    let y = 0.821 * lobe(lambda, 568.8, 46.9, 40.5) + 0.286 * lobe(lambda, 530.9, 16.3, 31.1);
    let z = 1.217 * lobe(lambda, 437.0, 11.8, 36.0) + 0.681 * lobe(lambda, 459.0, 26.0, 13.8);
    [x, y, z]
}

/// Linear Rec.709 colour of a monochromatic wavelength, negative lobes
/// clipped (spectral colours lie outside the gamut), unnormalised.
pub fn wavelength_rec709_raw(lambda: f32) -> [f32; 3] {
    let [x, y, z] = cie_xyz(lambda);
    [
        (3.2406 * x - 1.5372 * y - 0.4986 * z).max(0.0),
        (-0.9689 * x + 1.8758 * y + 0.0415 * z).max(0.0),
        (0.0557 * x - 0.2040 * y + 1.0570 * z).max(0.0),
    ]
}

/// Mean of `wavelength_rec709_raw` over the sampled range, per channel.
pub fn wavelength_rec709_mean() -> [f32; 3] {
    static MEAN: std::sync::OnceLock<[f32; 3]> = std::sync::OnceLock::new();
    *MEAN.get_or_init(mean_uncached)
}

fn mean_uncached() -> [f32; 3] {
    const N: usize = 1024;
    let mut s = [0.0f64; 3];
    for i in 0..N {
        let l = LAMBDA_MIN + (LAMBDA_MAX - LAMBDA_MIN) * (i as f32 + 0.5) / N as f32;
        let c = wavelength_rec709_raw(l);
        for k in 0..3 {
            s[k] += c[k] as f64;
        }
    }
    s.map(|v| (v / N as f64) as f32)
}

/// RGB weight of a wavelength sampled uniformly in [LAMBDA_MIN, LAMBDA_MAX]:
/// averages to (1, 1, 1), so white light stays white.
pub fn wavelength_weight(lambda: f32, mean: [f32; 3]) -> [f32; 3] {
    let c = wavelength_rec709_raw(lambda);
    [c[0] / mean[0], c[1] / mean[1], c[2] / mean[2]]
}

/// Relative dispersion of a glass: (n(λ) − n_d) / (n_F − n_C) for a Cauchy
/// glass n = A + B / λ². 0 at the d line, about +0.5 at F, −0.5 at C, so an
/// aberration specified between F and C scales by this.
pub fn relative_dispersion(lambda: f32) -> f32 {
    let inv2 = |l: f32| 1.0 / (l * l);
    (inv2(lambda) - inv2(LAMBDA_D)) / (inv2(LAMBDA_F) - inv2(LAMBDA_C))
}

/// Refractive index at `lambda` of a glass given by its index n_d and Abbe
/// number V_d = (n_d − 1) / (n_F − n_C) (Cauchy model). V ≤ 0: no dispersion.
pub fn glass_index(n_d: f32, abbe: f32, lambda: f32) -> f32 {
    if abbe <= 0.0 || n_d <= 1.0 {
        return n_d;
    }
    n_d + (n_d - 1.0) / abbe * relative_dispersion(lambda)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_average_to_white() {
        let mean = wavelength_rec709_mean();
        let n = 4000;
        let mut s = [0.0f32; 3];
        for i in 0..n {
            let l = LAMBDA_MIN + (LAMBDA_MAX - LAMBDA_MIN) * (i as f32 + 0.5) / n as f32;
            let w = wavelength_weight(l, mean);
            for k in 0..3 {
                s[k] += w[k] / n as f32;
            }
        }
        for v in s {
            assert!((v - 1.0).abs() < 1e-3, "{s:?}");
        }
        // Red at 650 nm, green at 540, blue at 450.
        let r = wavelength_weight(650.0, mean);
        let g = wavelength_weight(540.0, mean);
        let b = wavelength_weight(450.0, mean);
        assert!(r[0] > r[1] && r[0] > r[2]);
        assert!(g[1] > g[0] && g[1] > g[2]);
        assert!(b[2] > b[0] && b[2] > b[1]);
    }

    #[test]
    fn dispersion_lines() {
        assert!(relative_dispersion(LAMBDA_D).abs() < 1e-6);
        let fc = relative_dispersion(LAMBDA_F) - relative_dispersion(LAMBDA_C);
        assert!((fc - 1.0).abs() < 1e-5);
        // BK7: n_d 1.5168, V 64.17 -> n_F - n_C = 0.00806.
        let d = glass_index(1.5168, 64.17, LAMBDA_F) - glass_index(1.5168, 64.17, LAMBDA_C);
        assert!((d - 0.00806).abs() < 1e-4, "{d}");
    }
}
