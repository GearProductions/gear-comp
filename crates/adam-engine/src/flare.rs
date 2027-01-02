//! GearFlare: physical lens flare (port of GearFlare v2, studio Gear tool).
//!
//! The pseudo-random draws of the "virtual prescription" (fract(sin(n) × 43758.5453))
//! amplify the slightest sine difference: they are all computed here on the CPU, in f32 like
//! the original GearFlare kernel, and passed to the GPU as tables. Coordinates of points A / B: image pixels
//! (y down); the kernel works in the original frame (y up) to keep
//! the elements' orientation exactly.

use std::path::PathBuf;

pub const FLARE_PRESETS: [&str; 11] = ["Modern Prime", "Canon K-35 (cine 70s)", "Cooke S4/i 50mm", "Zeiss Master Prime 50", "Helios 44-2 58mm", "Super Takumar 50/1.4", "Canon EF 50mm f/1.2L", "Leica Summilux-M 50 ASPH", "Panavision C-Series 40 (ana)", "LOMO round-front 35 (ana)", "Angenieux 25-250 zoom"];

pub const FLARE_VIEWS: [&str; 4] = ["Result", "Flare only", "Veil only", "Flare + veil"];
pub const PSF_ROUND_LEVELS: [f32; 4] = [0.0, 0.34, 0.67, 1.0];
pub const N_VEIL: u32 = 5;
pub const NOISE_N: usize = 16384;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct FlareParams {
    /// Selected factory lens (empty = none), shown in the menu.
    pub optic: String,
    /// A: the light source in the image; B: the optical centre (ghost axis).
    pub hotspot: [f32; 2],
    pub aim: [f32; 2],
    /// 0 diffraction (library PSF), 1 procedural rays.
    pub star_model: u32,
    pub brightness: f32,
    pub scale: f32,
    pub tint: [f32; 3],
    pub lens_seed: i32,
    pub coating_q: f32,
    pub fstop: f32,
    pub blades: i32,
    pub blade_round: f32,
    pub iris_rot: f32,
    pub ana_squeeze: f32,
    pub auto_amount: f32,
    pub auto_radius: f32,
    pub auto_ref: f32,
    pub core_int: f32,
    pub core_size: f32,
    pub core_halo: f32,
    pub star_int: f32,
    pub star_length: f32,
    pub dirt_int: f32,
    pub ghost_count: i32,
    pub ghost_int: f32,
    pub ghost_size: f32,
    pub ghost_spread: f32,
    pub ghost_disp: f32,
    pub ghost_ring: f32,
    pub halo_int: f32,
    pub halo_radius: f32,
    pub halo_thick: f32,
    /// Halo tint (multiplier, Gear Comp addition); white = GearFlare.
    pub halo_tint: [f32; 3],
    /// Strength of the halo's spectral drift (blue inside → red outside): 0 white, 1 strong;
    /// 0.45 = GearFlare.
    pub halo_spectrum: f32,
    pub corona_int: f32,
    pub corona_length: f32,
    pub corona_density: i32,
    pub streak_int: f32,
    pub streak_length: f32,
    pub streak_thick: f32,
    pub streak_tint: [f32; 3],
    pub veil_int: f32,
    pub veil_size: f32,
    pub veil_falloff: f32,
    pub veil_tint: [f32; 3],
    pub flare_enable: bool,
    pub veil_enable: bool,
    /// 0 result, 1 flare only, 2 veil only, 3 flare + veil.
    pub view: u32,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for FlareParams {
    fn default() -> Self {
        FlareParams {
            optic: String::new(),
            hotspot: [0.0, 0.0],
            aim: [0.0, 0.0],
            star_model: 0,
            brightness: 1.0,
            scale: 1.0,
            tint: [1.0, 1.0, 1.0],
            lens_seed: 1,
            coating_q: 2.0,
            fstop: 5.6,
            blades: 9,
            blade_round: 0.15,
            iris_rot: 12.0,
            ana_squeeze: 1.0,
            auto_amount: 0.35,
            auto_radius: 20.0,
            auto_ref: 1.0,
            core_int: 1.0,
            core_size: 1.6,
            core_halo: 1.0,
            star_int: 0.3,
            star_length: 16.0,
            dirt_int: 0.2,
            ghost_count: 28,
            ghost_int: 0.6,
            ghost_size: 4.5,
            ghost_spread: 1.0,
            ghost_disp: 0.8,
            ghost_ring: 0.6,
            halo_int: 0.07,
            halo_radius: 11.0,
            halo_thick: 1.5,
            halo_tint: [1.0, 1.0, 1.0],
            halo_spectrum: 0.45,
            corona_int: 0.5,
            corona_length: 9.0,
            corona_density: 150,
            streak_int: 0.0,
            streak_length: 60.0,
            streak_thick: 1.0,
            streak_tint: [0.55, 0.75, 1.35],
            veil_int: 1.0,
            veil_size: 4.0,
            veil_falloff: 0.6,
            veil_tint: [1.0, 1.0, 1.0],
            flare_enable: true,
            veil_enable: true,
            view: 0,
            mix: 1.0,
            mask_invert: false,
        }
    }
}

/// Sine of the original GearFlare (CPU), rebuilt by measurement: Cephes sinf (octants, three-part
/// reduction), but single-pass reduction beyond 8192 — hence a sine off
/// by ~1e-4 for large arguments (high lens seeds). Bit-identical on
/// 616 / 620 recorded values, within 1 ulp on the others. Essential: the draw
/// fract(sin(n) × 43758) amplifies the slightest difference.
pub fn gear_sin(xx: f32) -> f32 {
    let mut x = xx;
    let mut sign = 1.0f32;
    if x < 0.0 {
        x = -x;
        sign = -1.0;
    }
    let mut j = (1.273_239_5_f32 * x) as i64;
    let mut y = j as f32;
    if j & 1 == 1 {
        j += 1;
        y += 1.0;
    }
    j &= 7;
    if j > 3 {
        sign = -sign;
        j -= 4;
    }
    let r = if x > 8192.0 {
        x - y * std::f32::consts::FRAC_PI_4
    } else {
        ((x - y * 0.785_156_25) - y * 2.418_756_5e-4) - y * 3.774_895e-8
    };
    let z = r * r;
    let v = if j == 1 || j == 2 {
        ((2.443_315_7e-5 * z - 1.388_731_6e-3) * z + 4.166_664_6e-2) * z * z - 0.5 * z + 1.0
    } else {
        ((-1.951_529_6e-4 * z + 8.332_161e-3) * z - 1.666_665_5e-1) * z * r + r
    };
    sign * v
}

pub fn hash1(n: f32) -> f32 {
    let x = gear_sin(n) * 43758.5453f32;
    x - x.floor()
}

fn lerpf(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn coat_r(lam: f32, lam0: f32) -> f32 {
    let r1 = -0.15966f32;
    let r2 = -0.04828f32;
    let c = (std::f32::consts::PI * lam0 / lam).cos();
    let num = r1 * r1 + r2 * r2 + 2.0 * r1 * r2 * c;
    let den = 1.0 + r1 * r1 * r2 * r2 + 2.0 * r1 * r2 * c;
    num / den
}

fn surf_r(lam: f32, lam0: f32, q: f32) -> f32 {
    let rc = coat_r(lam, lam0);
    let r = lerpf(0.0426, rc, q.clamp(0.0, 1.0));
    let multi = lerpf(1.0, 0.15, (q - 1.0).clamp(0.0, 1.0));
    r * multi
}

/// Precomputed tables for the kernel (all f32).
pub struct FlareTables {
    /// Per ghost: t, R, normalized energy, defocus, rim, decentring, tint r, g, b, 0.
    pub ghosts: Vec<f32>,
    pub noise: Vec<f32>,
    pub halo_ang: Vec<f32>,
    pub streak_ang: Vec<f32>,
    /// Per ray: gain, width (draws).
    pub spikes: Vec<f32>,
    /// Per crown needle: length, gain, width (draws).
    pub corona: Vec<f32>,
    pub dirt_da: f32,
    pub unit: f32,
}

impl FlareParams {
    pub fn preset(name: &str) -> FlareParams {
        let mut p = FlareParams::default();
        match name {
            "Canon K-35 (cine 70s)" => {
                p.lens_seed = 35;
                p.coating_q = 1.3;
                p.fstop = 1.4;
                p.blades = 15;
                p.blade_round = 0.8;
                p.ghost_count = 30;
                p.ghost_int = 0.75;
                p.ghost_size = 5.2;
                p.veil_int = 1.6;
                p.halo_int = 0.22;
                p.corona_int = 0.55;
                p.star_int = 0.25;
                p.core_size = 2.0;
                p.tint = [1.0, 0.95, 0.86];
                p.veil_tint = [1.0, 0.96, 0.88];
            }
            "Cooke S4/i 50mm" => {
                p.lens_seed = 54;
                p.coating_q = 1.8;
                p.fstop = 2.0;
                p.blades = 8;
                p.blade_round = 0.1;
                p.ghost_count = 22;
                p.ghost_int = 0.5;
                p.veil_int = 1.0;
                p.halo_int = 0.1;
                p.corona_int = 0.4;
                p.star_int = 0.3;
                p.tint = [1.0, 0.975, 0.94];
            }
            "Zeiss Master Prime 50" => {
                p.lens_seed = 13;
                p.coating_q = 2.0;
                p.fstop = 1.4;
                p.blades = 9;
                p.blade_round = 0.85;
                p.ghost_count = 10;
                p.ghost_int = 0.25;
                p.veil_int = 0.5;
                p.halo_int = 0.04;
                p.corona_int = 0.15;
                p.star_int = 0.15;
                p.dirt_int = 0.05;
                p.core_size = 1.3;
            }
            "Helios 44-2 58mm" => {
                p.lens_seed = 44;
                p.coating_q = 0.6;
                p.fstop = 2.0;
                p.blades = 8;
                p.blade_round = 0.05;
                p.ghost_count = 24;
                p.ghost_int = 1.0;
                p.ghost_ring = 0.75;
                p.ghost_size = 5.0;
                p.veil_int = 2.2;
                p.halo_int = 0.35;
                p.corona_int = 0.6;
                p.star_int = 0.35;
                p.star_length = 20.0;
                p.core_size = 2.1;
                p.tint = [1.0, 0.93, 0.82];
                p.veil_tint = [1.0, 0.94, 0.84];
            }
            "Super Takumar 50/1.4" => {
                p.lens_seed = 50;
                p.coating_q = 0.55;
                p.fstop = 1.4;
                p.blades = 6;
                p.blade_round = 0.1;
                p.ghost_count = 34;
                p.ghost_int = 0.95;
                p.ghost_size = 5.6;
                p.veil_int = 2.0;
                p.halo_int = 0.3;
                p.corona_int = 0.55;
                p.star_int = 0.3;
                p.core_size = 2.2;
                p.tint = [1.0, 0.94, 0.78];
                p.veil_tint = [1.0, 0.95, 0.8];
            }
            "Canon EF 50mm f/1.2L" => {
                p.lens_seed = 12;
                p.coating_q = 1.8;
                p.fstop = 1.2;
                p.blades = 8;
                p.blade_round = 0.65;
                p.ghost_count = 18;
                p.ghost_int = 0.45;
                p.ghost_disp = 1.2;
                p.veil_int = 0.9;
                p.halo_int = 0.08;
                p.corona_int = 0.3;
                p.star_int = 0.25;
            }
            "Leica Summilux-M 50 ASPH" => {
                p.lens_seed = 11;
                p.coating_q = 1.9;
                p.fstop = 1.4;
                p.blades = 9;
                p.blade_round = 0.7;
                p.ghost_count = 12;
                p.ghost_int = 0.3;
                p.ghost_ring = 0.8;
                p.veil_int = 0.6;
                p.halo_int = 0.05;
                p.corona_int = 0.2;
                p.star_int = 0.2;
            }
            "Panavision C-Series 40 (ana)" => {
                p.lens_seed = 68;
                p.coating_q = 0.8;
                p.fstop = 2.8;
                p.ana_squeeze = 2.0;
                p.blades = 10;
                p.blade_round = 0.9;
                p.ghost_count = 26;
                p.ghost_int = 0.7;
                p.veil_int = 1.6;
                p.streak_int = 0.45;
                p.streak_length = 80.0;
                p.halo_int = 0.15;
                p.corona_int = 0.35;
                p.star_int = 0.18;
                p.core_size = 1.3;
                p.tint = [1.0, 0.97, 0.92];
            }
            "LOMO round-front 35 (ana)" => {
                p.lens_seed = 72;
                p.coating_q = 0.55;
                p.fstop = 2.5;
                p.ana_squeeze = 2.0;
                p.blades = 16;
                p.blade_round = 0.9;
                p.ghost_count = 28;
                p.ghost_int = 0.85;
                p.veil_int = 2.4;
                p.streak_int = 0.5;
                p.streak_length = 75.0;
                p.halo_int = 0.25;
                p.corona_int = 0.45;
                p.star_int = 0.15;
                p.core_size = 1.8;
                p.tint = [1.0, 0.96, 0.9];
                p.veil_tint = [1.0, 0.97, 0.9];
            }
            "Angenieux 25-250 zoom" => {
                p.lens_seed = 62;
                p.coating_q = 0.9;
                p.fstop = 3.5;
                p.blades = 8;
                p.blade_round = 0.2;
                p.ghost_count = 56;
                p.ghost_int = 0.8;
                p.ghost_spread = 1.4;
                p.ghost_size = 4.2;
                p.veil_int = 1.8;
                p.halo_int = 0.2;
                p.corona_int = 0.4;
                p.star_int = 0.25;
                p.tint = [1.0, 0.95, 0.88];
                p.veil_tint = [1.0, 0.96, 0.9];
            }
            _ => {}
        }
        p
    }

    /// Library PSF file closest to the iris (like `_select_psf`).
    pub fn psf_file(&self) -> Option<PathBuf> {
        let b = self.blades.clamp(4, 16);
        let li = (0..PSF_ROUND_LEVELS.len())
            .min_by(|&a, &c| (PSF_ROUND_LEVELS[a] - self.blade_round).abs().total_cmp(&(PSF_ROUND_LEVELS[c] - self.blade_round).abs()))
            .unwrap_or(0);
        let name = format!("psf_b{b}_r{li}.exr");
        let mut dirs: Vec<PathBuf> = Vec::new();
        if let Some(d) = std::env::var_os("GEAR_COMP_PSF_LIB") {
            dirs.push(PathBuf::from(d));
        }
        dirs.extend(crate::install::find("data/psf_lib"));
        dirs.into_iter().map(|d| d.join(&name)).find(|p| p.is_file())
    }

    /// Virtual prescription and draws, in f32 like the original kernel (`init` and `process`).
    pub fn tables(&self, w: f32) -> FlareTables {
        let unit = (w / 100.0) * self.scale.max(0.001);
        let seed_f = self.lens_seed as f32;
        let gdraw = |i: i32, k: f32| hash1(i as f32 * 17.9137f32 + k * 7.311f32 + seed_f * 131.17f32);
        let q = self.coating_q;
        let ghost_t = |i: i32| lerpf(-0.45, 2.30, gdraw(i, 1.0).powf(0.8)) * self.ghost_spread;
        let ghost_r = |i: i32| {
            let u = gdraw(i, 2.0);
            (unit * self.ghost_size * lerpf(0.35, 2.4, u * u)).max(1.5)
        };
        let ghost_e = |i: i32, r: f32| {
            let l0a = lerpf(420.0, 680.0, gdraw(i, 3.0));
            let l0b = lerpf(420.0, 680.0, gdraw(i, 4.0));
            let ra = surf_r(510.0, l0a, q);
            let rb = surf_r(510.0, l0b, q);
            let rr = r / (unit * self.ghost_size).max(1.0);
            (ra * rb) / (rr * rr).max(0.04)
        };
        let n = self.ghost_count.max(0);
        let mut g_norm = 1e-6f32;
        for i in 0..n {
            g_norm += ghost_e(i, ghost_r(i));
        }
        let (lam_r, lam_g, lam_b) = (650.0f32, 510.0f32, 475.0f32);
        let mut ghosts = Vec::with_capacity(n as usize * 10);
        for i in 0..n {
            let t = ghost_t(i);
            let r = ghost_r(i);
            let mut e = ghost_e(i, r) / g_norm;
            if e < 1e-5 {
                e = 0.0;
            }
            let defoc = gdraw(i, 5.0);
            let rim_c = gdraw(i, 6.0);
            let jit = (gdraw(i, 7.0) - 0.5) * 0.008 * w;
            let l0a = lerpf(420.0, 680.0, gdraw(i, 3.0));
            let l0b = lerpf(420.0, 680.0, gdraw(i, 4.0));
            let mut tint = [lam_r, lam_g, lam_b].map(|l| surf_r(l, l0a, q) * surf_r(l, l0b, q));
            let mx = tint[0].max(tint[1]).max(tint[2].max(1e-6));
            tint = tint.map(|c| c * (1.0 / mx));
            let hue_exp = 1.0 + q.clamp(0.0, 2.0) * 0.7;
            tint = tint.map(|c| c.powf(hue_exp));
            let k = q.clamp(0.0, 1.0);
            tint = tint.map(|c| lerpf(1.0, c, k));
            ghosts.extend_from_slice(&[t, r, e, defoc, rim_c, jit, tint[0], tint[1], tint[2], 0.0]);
        }
        let noise = (0..NOISE_N).map(|i| hash1(i as f32 * 3.917f32 + 0.37f32)).collect();
        let halo_ang = (0..48).map(|i| hash1(i as f32 * 3.17f32 + seed_f * 31.7f32)).collect();
        let streak_ang = (0..24).map(|i| hash1(i as f32 * 3.17f32 + seed_f * 3.3f32)).collect();
        let m = if self.blades % 2 == 0 { self.blades } else { self.blades * 2 }.max(1);
        let mut spikes = Vec::new();
        for idx in 0..m {
            let x = idx as f32;
            spikes.extend_from_slice(&[hash1(x * 12.71f32 + seed_f * 7.3f32), hash1(x * 5.13f32 + seed_f)]);
        }
        let kc = self.corona_density.max(16);
        let mut corona = Vec::new();
        for idx in 0..kc {
            let x = idx as f32;
            corona.extend_from_slice(&[hash1(x * 9.77f32 + seed_f * 23.3f32), hash1(x * 4.31f32 + seed_f * 17.9f32), hash1(x * 6.53f32 + seed_f * 5.7f32)]);
        }
        FlareTables { ghosts, noise, halo_ang, streak_ang, spikes, corona, dirt_da: hash1(seed_f * 3.7f32 + 11.1f32) * std::f32::consts::PI, unit }
    }

    /// rgb weights of veil octave k (normalized falloff × tint × intensity, 4 % at 1).
    pub fn veil_rgb(&self, k: u32) -> [f32; 3] {
        let n = N_VEIL as i32;
        let f = self.veil_falloff;
        let w = if f > 0.999 { 1.0 / n as f32 } else { f.powi(k as i32) * (1.0 - f) / (1.0 - f.powi(n)) };
        self.veil_tint.map(|c| w * c * self.veil_int * 0.04)
    }
}

#[cfg(test)]
mod tests {
    use super::gear_sin;

    #[test]
    fn gear_sin_matches_samples() {
        // recorded reference values (original GearFlare, CPU)
        assert_eq!(gear_sin(10044.831), -0.916_277_95);
        assert_eq!(gear_sin(1256.4414), -0.194_409_25);
    }
}
