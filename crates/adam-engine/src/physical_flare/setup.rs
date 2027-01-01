//! Flare and bloom setup shared by the CPU passes (cpu.rs): the lens laid out for the
//! ghost tracer, the bloom's transfer function, the pass sizes. Taken from Gear Render
//! (gear-pt post.rs), unchanged but for the module paths. Some sizes are the GPU passes'.
#![allow(dead_code)]

use super::camera::Camera;
use super::optics::{self, Otf};
use super::spectral;
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

/// Largest FFT line (fft.comp MAX_N).
pub const MAX_FFT: u32 = 2048;
/// Wavelengths summed into the transfer function.
const LAMBDAS: usize = 16;
/// Wavelength bands the ghosts are traced in (flare.glsl FLARE_BANDS).
pub const FLARE_BANDS: usize = 6;
pub const FLARE_MAX_SURFACES: usize = 48;
pub const FLARE_MAX_GHOSTS: usize = 32;
/// Ray grid per ghost: cells per side.
pub const FLARE_GRID: u32 = 64;
/// The probe's grid over the front element (flare_trace.comp PROBE_GRID).
pub(crate) const FLARE_PROBE: u32 = 48;
/// Viewport: ghosts kept this long while the image converges.
const FLARE_REFRESH: std::time::Duration = std::time::Duration::from_millis(250);
/// Extended sources (flare.glsl): patch of PATCH_P^2 texels + 1365 cells
/// + a header per image source; ghost kernel atlas of 8 x 4 tiles of 256.
pub(crate) const PATCH_STRIDE: u64 = 2 + 256 * 256;
pub(crate) const ATLAS_TILE: u32 = 512;
pub(crate) const ATLAS_COLS: u32 = 4;
pub(crate) const ATLAS_ROWS: u32 = 2;
/// Convolution grid per ghost (flare.glsl FLARE_N), and ghosts per batch
/// (FLARE_GRIDS: the atlas tiles and grids held at once).
pub const FLARE_N: u32 = 512;
/// Ghost selection: ghosts are ranked by brightness per pixel as if at
/// least this radius (pixels), and kept down to 1e-4 of the best.
const GHOST_MIN_PX: f32 = 16.0;
pub(crate) const FLARE_BATCH: u32 = 8;
/// Most sources from the image (flare_sources.comp `taken`).
pub const FLARE_MAX_SOURCES: u32 = 8;
/// Sources from the scene's lights outside the image (flare_sources.comp).
pub const FLARE_SCENE_SLOTS: u32 = 4;
/// Veiling glare halo: core radius of its 1/r³ falloff, share of the image
/// diagonal.
const SCATTER_CORE: f32 = 0.003;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FlareSurface {
    pub z: f32,
    pub radius: f32,
    pub semi: f32,
    pub flags: u32,
    pub n: [f32; FLARE_BANDS],
    pub coat_scale: f32,
    pub pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FlareParams {
    pub s: [FlareSurface; FLARE_MAX_SURFACES],
    pub ghosts: [[u32; 4]; 64],
    pub bands: [[f32; 4]; FLARE_BANDS],
    pub layers: [[f32; 4]; 3],
    pub surface_count: u32,
    pub ghost_count: u32,
    pub layer_count: u32,
    pub source_count: u32,
    pub stop_index: u32,
    pub z_sensor: f32,
    pub z_pupil: f32,
    pub stop_radius: f32,
    pub pupil_area: f32,
    pub focal: f32,
    pub sensor_w: f32,
    pub sensor_h: f32,
    pub width: u32,
    pub height: u32,
    pub blades: u32,
    pub rotation: f32,
    pub intensity: f32,
    pub grid: u32,
    pub pad: [f32; 2],
}

/// Sizes of the passes for one image size.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Layout {
    pub w: u32,
    pub h: u32,
    /// Downsampling of the spread light.
    pub scale: u32,
    pub low: (u32, u32),
    pub grid: (u32, u32),
    pub ghost: (u32, u32),
}

impl Layout {
    pub fn new(w: u32, h: u32) -> Layout {
        Layout::with_max(w, h, MAX_FFT)
    }

    /// The layout with FFT grids up to `max_fft` (a larger grid: the spread light and the
    /// ghosts' sources less downsampled, for a final image).
    pub fn with_max(w: u32, h: u32, max_fft: u32) -> Layout {
        // The grid pads the image by a quarter against wrap-around.
        let mut scale = 1;
        loop {
            let (lw, lh) = (w.div_ceil(scale), h.div_ceil(scale));
            let (gw, gh) = (((lw as f32 * 1.25) as u32).next_power_of_two(), ((lh as f32 * 1.25) as u32).next_power_of_two());
            if (gw <= max_fft && gh <= max_fft) || scale >= 16 {
                return Layout {
                    w,
                    h,
                    scale,
                    low: (lw, lh),
                    grid: (gw.min(max_fft), gh.min(max_fft)),
                    ghost: (lw.div_ceil(2).max(1), lh.div_ceil(2).max(1)),
                };
            }
            scale *= 2;
        }
    }
}

/// The lens for the ghost tracer: the prescription scaled to the camera,
/// per-band indices, the coating, and the ghosts worth tracing (paraxial
/// estimate of their brightness per pixel: reflectances over their area),
/// for an image of w x h with `sources` source slots. Shared by the GPU
/// and CPU post effects.
pub fn flare_params(cam: &Camera, w: u32, h: u32, sources: u32) -> FlareParams {
    let fl = &cam.post.flare;
    let ph = &cam.physical;
    let sys = optics::lens_system(fl.lens, cam.focal_length, cam.f_stop);
    let design = optics::prescription(fl.lens);
    let pitch = cam.horizontal_aperture / w as f32;
    // Ghosts by brightness per pixel (paraxial, 550 nm).
    let mut ghosts: Vec<(f32, optics::GhostPath)> = optics::ghost_paths(&design, cam.f_stop, spectral::LAMBDA_D)
        .into_iter()
        .map(|g| {
            let r = optics::surface_reflectance(&design, g.surfaces.0, fl.coating, 550.0) * optics::surface_reflectance(&design, g.surfaces.1, fl.coating, 550.0);
            // Its brightness per pixel, as if at least GHOST_MIN_PX across: a
            // nearly focused ghost (a few pixels) is extremely bright per
            // pixel, and ranked by that alone it left only its few nearest
            // rivals within the threshold below (5 of 45 on a Double Gauss).
            let r_px = (g.radius * cam.focal_length / pitch).max(GHOST_MIN_PX);
            (r * g.pupil_share / (r_px * r_px), g)
        })
        .filter(|(b, _)| *b > 0.0 && b.is_finite())
        .collect();
    ghosts.sort_by(|a, b| b.0.total_cmp(&a.0));
    let best = ghosts.first().map_or(0.0, |g| g.0);
    ghosts.retain(|(b, _)| *b >= best * 1e-4);
    ghosts.truncate(FLARE_MAX_GHOSTS);
    let bands = wavelength_bands(FLARE_BANDS);
    let mut prm = FlareParams::zeroed();
    let n = sys.surfaces.len().min(FLARE_MAX_SURFACES);
    for k in 0..n {
        let sf = &sys.surfaces[k];
        let before = if k == 0 { 1.0 } else { sys.surfaces[k - 1].n_d };
        let coated = !sf.stop && (before > 1.0) != (sf.n_d > 1.0);
        let mut nb = [1.0f32; FLARE_BANDS];
        for (b, (lambda, _)) in bands.iter().enumerate() {
            nb[b] = spectral::glass_index(sf.n_d, sf.abbe, *lambda);
        }
        // Varied coatings: each surface tuned to its own wavelength in
        // 470 - 630 nm (golden-ratio spread over the surfaces).
        let coat_scale = if fl.varied_coatings { (470.0 + 160.0 * (k as f32 * 0.618_034 + 0.3).fract()) / 550.0 } else { 1.0 };
        prm.s[k] = FlareSurface { z: sys.z[k], radius: sf.radius, semi: sf.semi_aperture, flags: sf.stop as u32 | (coated as u32) << 1, n: nb, coat_scale, pad: 0.0 };
    }
    let front = sys.surfaces[0].semi_aperture;
    for (i, (_, g)) in ghosts.iter().enumerate() {
        // Rays that cross the stop before reflecting: only the entrance
        // pupil matters; otherwise the whole front element.
        let half = if g.surfaces.1 > sys.stop_index { sys.pupil_radius * 1.25 } else { front * 1.05 };
        // m: the ghost's magnification (paraxial): where it moves when
        // the source does, for extended sources.
        prm.ghosts[i] = [g.surfaces.0 as u32, g.surfaces.1 as u32, half.to_bits(), g.m.to_bits()];
    }
    for (b, (lambda, wgt)) in bands.iter().enumerate() {
        prm.bands[b] = [wgt[0], wgt[1], wgt[2], *lambda];
    }
    let layers = optics::coating_layers(fl.coating);
    for (i, (n, d)) in layers.iter().take(3).enumerate() {
        prm.layers[i] = [*n as f32, *d as f32, 0.0, 0.0];
    }
    prm.surface_count = n as u32;
    prm.ghost_count = ghosts.len() as u32;
    prm.layer_count = layers.len().min(3) as u32;
    prm.source_count = sources;
    prm.stop_index = sys.stop_index as u32;
    prm.z_sensor = sys.z_sensor;
    prm.z_pupil = sys.z_pupil;
    prm.stop_radius = sys.stop_radius;
    prm.pupil_area = std::f32::consts::PI * sys.pupil_radius * sys.pupil_radius;
    prm.focal = cam.focal_length;
    prm.sensor_w = cam.horizontal_aperture;
    prm.sensor_h = cam.horizontal_aperture * h as f32 / w as f32;
    prm.width = w;
    prm.height = h;
    prm.blades = if ph.blades >= 3 { ph.blades } else { 0 };
    prm.rotation = ph.blade_rotation.to_radians();
    prm.intensity = fl.intensity.max(0.0);
    prm.grid = FLARE_GRID;
    prm
}

/// The share of colour `c` that blooms (post_prep.comp bloom_bright): its
/// luminance above `t`, faded in quadratically over t -/+ knee x t.
pub fn bloom_bright(c: [f32; 3], t: f32, knee: f32) -> [f32; 3] {
    if t <= 0.0 {
        return c;
    }
    let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    if l <= 0.0 {
        return [0.0; 3];
    }
    let k = (knee * t).max(1e-6);
    let soft = (l - t + k).clamp(0.0, 2.0 * k);
    let over = (soft * soft / (4.0 * k)).max(l - t).max(0.0);
    c.map(|v| v * over / l)
}

/// The lens's transfer function on the bloom FFT grid: per bin, the
/// aperture OTF at the sampled wavelengths (the diffraction PSF's spectrum)
/// times the veiling glare's, minus the PSF's centre tap; and the share of
/// the light the PSF spreads out of a pixel (per channel). Shared by the
/// GPU and CPU post effects.
pub fn bloom_transfer(cam: &Camera, l: &Layout, otf: &Otf) -> (Vec<[f32; 4]>, [f32; 3]) {
    let b = &cam.post.bloom;
    let (nx, ny) = l.grid;
    // Pixel pitch of the low-res image, mm.
    let pitch = cam.horizontal_aperture / l.low.0 as f32;
    let n = cam.f_stop.max(0.5);
    let lambdas = sampled_wavelengths();
    let sigma = b.scatter.clamp(0.0, 1.0);
    let diag_low = ((l.low.0 * l.low.0 + l.low.1 * l.low.1) as f32).sqrt();
    let core = SCATTER_CORE * diag_low;
    let wrap = |k: u32, n: u32| if k < n / 2 { k as f32 / n as f32 } else { (k as f32 - n as f32) / n as f32 };
    // Streaks (a star filter): lines through each light, the light fading
    // as exp(-|t| / L) along each (L in low-res pixels), a pixel wide; the
    // line's spectrum is 1 / (1 + (2π f∥ L)²), a Gaussian across. `share`
    // of the light goes into them, the lens's spread keeps the rest (both
    // pass 1 at f = 0: energy kept).
    let lines = (b.streaks / 2).max(b.streaks.min(1));
    let share = if lines > 0 { b.streak_intensity.clamp(0.0, 1.0) } else { 0.0 };
    let len = (b.streak_length.max(0.0) * diag_low).max(0.5);
    let dirs: Vec<(f32, f32)> = (0..lines)
        .map(|i| {
            let a = b.streak_angle.to_radians() + std::f32::consts::PI * i as f32 / lines as f32;
            (a.cos(), a.sin())
        })
        .collect();
    // Each streak tapers as a star filter's does, bright near the light
    // then a long faint tail: three exponentials (lengths 0.08, 0.3 and 1
    // of L, shares 0.55, 0.3, 0.15); a single one stays flat over most of
    // its length on a bright light.
    const TAPER: [(f32, f32); 3] = [(0.08, 0.55), (0.3, 0.3), (1.0, 0.15)];
    let streak = |fx: f32, fy: f32| {
        let mut t = 0.0;
        for &(c, s) in &dirs {
            let (fa, fp) = (fx * c + fy * s, -fx * s + fy * c);
            let across = (-2.0 * std::f32::consts::PI * std::f32::consts::PI * 0.5 * 0.5 * fp * fp).exp();
            let along: f32 = TAPER
                .iter()
                .map(|&(k, share)| {
                    let w = std::f32::consts::TAU * fa * len * k;
                    share / (1.0 + w * w)
                })
                .sum();
            t += across * along;
        }
        t / dirs.len().max(1) as f32
    };
    let mut k: Vec<[f32; 4]> = (0..ny)
        .into_par_iter()
        .flat_map_iter(|ky| {
            let fy = wrap(ky, ny);
            let lambdas = &lambdas;
            (0..nx).map(move |kx| {
                let fx = wrap(kx, nx);
                // The transfer function at a frequency (cycles per pixel).
                let at = |fx: f32, fy: f32| {
                    let nu = (fx * fx + fy * fy).sqrt();
                    let mut c = [0.0f32; 3];
                    for (lambda, w) in lambdas {
                        // Diffraction: the pupil's shift (radii) is
                        // 2 λ N ν, ν in cycles per mm.
                        let s = 2.0 * lambda * 1e-6 * n * b.diffraction_scale / pitch;
                        let o = otf.eval(s * fx, s * fy);
                        // Veiling glare, scattered by the surfaces'
                        // micro-roughness (Rayleigh-Rice, smooth
                        // surfaces): its share grows as 1/λ² (bluer) and
                        // its spread as λ (wider in the red). The halo
                        // a / (2π (r² + a²)^{3/2}) has the spectrum
                        // exp(-2π a |ν|).
                        let k = 550.0 / lambda;
                        let sig = (sigma * k * k).min(1.0);
                        let a = core / k;
                        let scatter = 1.0 - sig + sig * (-std::f32::consts::TAU * a * nu).exp();
                        for ch in 0..3 {
                            c[ch] += w[ch] * o * scatter;
                        }
                    }
                    if share > 0.0 {
                        let t = streak(fx, fy);
                        for v in &mut c {
                            *v = (1.0 - share) * *v + share * t;
                        }
                    }
                    c
                };
                // The grid's spectrum is periodic: near the Nyquist
                // frequency blend in the neighbouring alias (weights
                // adding up to 1), so it stays continuous there and the
                // kernel does not ring along the axes.
                let ax = alias_weights(fx);
                let ay = alias_weights(fy);
                let mut c = [0.0f32; 3];
                for (mx, wx) in ax.iter().flatten() {
                    for (my, wy) in ay.iter().flatten() {
                        let v = at(fx + mx, fy + my);
                        for ch in 0..3 {
                            c[ch] += wx * wy * v[ch];
                        }
                    }
                }
                [c[0], c[1], c[2], 0.0]
            })
        })
        .collect();
    // The PSF's centre tap stays in place (img * (1 - spread)); the
    // grid carries the rest.
    let count = k.len() as f64;
    let mut centre = [0.0f64; 3];
    for v in &k {
        for ch in 0..3 {
            centre[ch] += v[ch] as f64 / count;
        }
    }
    for v in k.iter_mut() {
        for ch in 0..3 {
            v[ch] -= centre[ch] as f32;
        }
    }
    let spread = centre.map(|c| (1.0 - c) as f32);
    (k, spread)
}

/// Weights of a frequency f (cycles per sample, in [-1/2, 1/2)) and of its
/// nearest alias f -+ 1: 1 and 0 below 3/8, a cos² crossfade to 1/2 / 1/2 at
/// the Nyquist frequency (they add up to 1 and match across it).
fn alias_weights(f: f32) -> [Option<(f32, f32)>; 2] {
    const LO: f32 = 0.375;
    let a = f.abs();
    if a <= LO {
        return [Some((0.0, 1.0)), None];
    }
    let t = ((a - LO) / (0.5 - LO)).min(1.0);
    let w_alias = 0.5 * (std::f32::consts::FRAC_PI_2 * t).sin().powi(2);
    [Some((0.0, 1.0 - w_alias)), Some((-f.signum(), w_alias))]
}

/// The wavelengths summed over and their RGB weights, normalised so each
/// channel's weights add up to 1 (white light stays white).
fn sampled_wavelengths() -> Vec<(f32, [f32; 3])> {
    let mean = spectral::wavelength_rec709_mean();
    let mut v: Vec<(f32, [f32; 3])> = (0..LAMBDAS)
        .map(|i| {
            let lambda = spectral::LAMBDA_MIN + (spectral::LAMBDA_MAX - spectral::LAMBDA_MIN) * (i as f32 + 0.5) / LAMBDAS as f32;
            (lambda, spectral::wavelength_weight(lambda, mean))
        })
        .collect();
    for ch in 0..3 {
        let sum: f32 = v.iter().map(|x| x.1[ch]).sum();
        for x in v.iter_mut() {
            x.1[ch] /= sum;
        }
    }
    v
}

/// `n` wavelength bands across the visible range and their RGB weights,
/// each channel's adding up to 1.
fn wavelength_bands(n: usize) -> Vec<(f32, [f32; 3])> {
    let mean = spectral::wavelength_rec709_mean();
    // Weights integrated over each band.
    let (lo, hi) = (400.0f32, 700.0f32);
    let mut v: Vec<(f32, [f32; 3])> = (0..n)
        .map(|b| {
            let (a, z) = (lo + (hi - lo) * b as f32 / n as f32, lo + (hi - lo) * (b + 1) as f32 / n as f32);
            let mut w = [0.0f32; 3];
            for k in 0..16 {
                let l = a + (z - a) * (k as f32 + 0.5) / 16.0;
                let c = spectral::wavelength_weight(l, mean);
                for ch in 0..3 {
                    w[ch] += c[ch];
                }
            }
            (0.5 * (a + z), w)
        })
        .collect();
    for ch in 0..3 {
        let sum: f32 = v.iter().map(|x| x.1[ch]).sum();
        for x in v.iter_mut() {
            x.1[ch] /= sum.max(1e-12);
        }
    }
    v
}

#[cfg(test)]
mod bloom_tests {
    use super::bloom_bright;

    #[test]
    fn the_threshold_fades_in_without_a_step() {
        // Nothing well below, all but the threshold well above, continuous
        // through the knee.
        assert_eq!(bloom_bright([0.5; 3], 1.0, 0.5), [0.0; 3]);
        let hi = bloom_bright([3.0; 3], 1.0, 0.5);
        assert!((hi[0] - 2.0).abs() < 1e-5);
        let mut last = 0.0;
        for i in 0..=400 {
            let l = i as f32 * 0.005;
            let v = bloom_bright([l; 3], 1.0, 0.5)[0];
            assert!(v >= last - 1e-6 && v - last < 0.01, "at {l}: {last} -> {v}");
            last = v;
        }
        // No threshold: everything.
        assert_eq!(bloom_bright([0.2, 0.3, 0.4], 0.0, 0.5), [0.2, 0.3, 0.4]);
    }
}
