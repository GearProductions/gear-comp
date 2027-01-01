//! Caustics: port of the live look of GearCaustics (studio Gear tools). Caustics the path
//! tracer misses (light focused by clear coat, glass, mirrors, rims) are
//! baked from the USD scene into an EXR texture (one layer per group × band), then laid
//! onto the render and shaped live, without rebaking:
//!
//! texture → band mix (gains, tints, sharpness, exposure) → blur (softness) →
//! threshold / contrast → dispersion (red enlarged, blue shrunk around the car) →
//! ripple → glow → ground transform → onto the render (camera mode: enlargement;
//! ground mode: through the P pass) → × ground albedo / π → ground mask → added to the render.
//!
//! Filters, blurs and order of operations: those of the GearCaustics group (measured, cubic =
//! Hermite, blur = Gaussian). The bake itself remains GearCaustics'
//! (Python gc_* engine; next to the bake file a .json describes the texture).

use serde::{Deserialize, Serialize};
use std::path::Path;

pub const GROUPS: [&str; 4] = ["rims", "glass", "paint", "mirrors"];
pub const GROUP_LABELS: [&str; 4] = ["Jantes", "Vitres", "Peinture", "Miroirs"];
pub const BANDS: [&str; 3] = ["fine", "mid", "broad"];

/// GearCaustics live parameters (same names, same ranges, same defaults).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CausticsParams {
    pub exposure: f32,
    /// Gain and tint per group (rims, glass, paint, mirrors).
    pub gain: [f32; 4],
    pub tint: [[f32; 3]; 4],
    /// Band balance: > 0 strengthens the fine band, < 0 softens.
    pub sharpness: f32,
    /// Texture blur, in cm on the ground.
    pub softness: f32,
    pub threshold: f32,
    pub contrast: f32,
    /// Chromatic dispersion (red enlarged, blue shrunk around the car).
    pub dispersion: f32,
    /// Ripple: amplitude (cm), size (cm), seed.
    pub ripple_amount: f32,
    pub ripple_size: f32,
    pub ripple_seed: f32,
    /// Hot-spot glow: intensity, radius (cm).
    pub glow_amount: f32,
    pub glow_size: f32,
    /// Ground transform: X / Z slide (cm), rotation (degrees), scale, around the car.
    pub xf_tx: f32,
    pub xf_tz: f32,
    pub xf_rotate: f32,
    pub xf_scale: f32,
    /// Ground height tolerance (cm) for the ground mask.
    pub floor_tol: f32,
    /// Ground response: 0 diffuse albedo + specular, 1 diffuse albedo, 2 constant colour.
    pub albedo_mode: u32,
    pub albedo_color: [f32; 3],
    /// Position layer (P).
    pub p_layer: String,
    /// View: 0 result, 1 caustics only.
    pub view: u32,
    pub mix: f32,
    pub mask_invert: bool,
    // ---- bake (GearCaustics engine, launched by Gear Comp) ----
    /// USD scene of the render (husk:usd_file metadata).
    pub usd: String,
    /// Scene lights (analysis): enabled, gain.
    pub lights: Vec<CausticsLight>,
    /// Virtual lights (do not exist in the render).
    pub virtual_lights: [VirtualLight; 3],
    /// 0 draft, 1 final.
    pub quality: u32,
    /// 0 render image space, 1 ground map.
    pub map_mode: u32,
    /// Bake resolution in render mode: 0 full, 1 half, 2 quarter.
    pub map_res: u32,
    pub focus: f32,
    /// Roughness per group (multiplier).
    pub rough: [f32; 4],
    pub bake_count: u32,
}

/// A scene light, as described by the GearCaustics analysis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CausticsLight {
    pub name: String,
    pub on: bool,
    pub gain: f32,
    pub usable: bool,
    pub default_on: bool,
    /// Apparent size (degrees).
    pub angle: f32,
    pub reason: String,
}

impl Default for CausticsLight {
    fn default() -> Self {
        CausticsLight { name: String::new(), on: false, gain: 1.0, usable: true, default_on: false, angle: 0.0, reason: String::new() }
    }
}

/// Virtual light placed by azimuth / elevation / distance around the car.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VirtualLight {
    pub on: bool,
    pub azimuth: f32,
    pub elevation: f32,
    pub distance: f32,
    pub size: f32,
    pub intensity: f32,
    pub color: [f32; 3],
}

impl Default for VirtualLight {
    fn default() -> Self {
        VirtualLight { on: false, azimuth: -60.0, elevation: 30.0, distance: 600.0, size: 15.0, intensity: 5.0, color: [1.0; 3] }
    }
}

impl Default for CausticsParams {
    fn default() -> Self {
        CausticsParams {
            exposure: 0.0,
            gain: [1.0; 4],
            tint: [[1.0; 3]; 4],
            sharpness: 0.0,
            softness: 0.0,
            threshold: 0.0,
            contrast: 1.0,
            dispersion: 0.0,
            ripple_amount: 0.0,
            ripple_size: 40.0,
            ripple_seed: 0.0,
            glow_amount: 0.0,
            glow_size: 8.0,
            xf_tx: 0.0,
            xf_tz: 0.0,
            xf_rotate: 0.0,
            xf_scale: 1.0,
            floor_tol: 1.5,
            albedo_mode: 0,
            albedo_color: [0.5; 3],
            p_layer: "P".into(),
            view: 0,
            mix: 1.0,
            mask_invert: false,
            usd: String::new(),
            lights: Vec::new(),
            virtual_lights: Default::default(),
            quality: 0,
            map_mode: 0,
            map_res: 1,
            focus: 1.0,
            rough: [1.0; 4],
            bake_count: 0,
        }
    }
}

impl CausticsParams {
    /// Fine and wide band weights from sharpness (GearCaustics BandMix expression).
    pub fn band_weights(&self) -> (f32, f32) {
        let s = self.sharpness;
        (1.0 + 2.0 * s.max(0.0) + s.min(0.0), 1.0 - s.max(0.0) * 0.8)
    }

    pub fn xform_identity(&self) -> bool {
        self.xf_tx == 0.0 && self.xf_tz == 0.0 && self.xf_rotate == 0.0 && self.xf_scale == 1.0
    }
}

/// Description of the baked texture (the .json GearCaustics writes next to the EXR).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct CausticsBake {
    #[serde(default)]
    pub mode: String,
    pub x0: f32,
    pub x1: f32,
    pub z0: f32,
    pub z1: f32,
    pub y: f32,
    /// Size of a texel on the ground (cm).
    pub texel: f32,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub car_px: Option<[f32; 2]>,
    #[serde(default)]
    pub car_center: Option<[f32; 3]>,
    #[serde(default)]
    pub ref_level: Option<f32>,
    #[serde(default)]
    pub quality: String,
}

impl CausticsBake {
    /// The .json next to the texture.
    pub fn load(exr: &Path) -> Option<CausticsBake> {
        let text = std::fs::read_to_string(exr.with_extension("json")).ok()?;
        serde_json::from_str(&text).ok()
    }

    /// Texture in the render's image space (otherwise: ground map, read through the P pass).
    pub fn camera(&self) -> bool {
        self.mode == "camera"
    }

    pub fn texel(&self) -> f32 {
        self.texel.max(1e-3)
    }

    pub fn ref_level(&self) -> f32 {
        self.ref_level.unwrap_or(1.0).max(1e-6)
    }

    /// Car centre in texture pixels (y up).
    pub fn car_center_px(&self) -> [f32; 2] {
        match (self.camera(), self.car_px, self.car_center) {
            (true, Some(p), _) => p,
            (false, _, Some(c)) => [(c[0] - self.x0) / self.texel(), self.height as f32 - (c[2] - self.z0) / self.texel()],
            _ => [self.width as f32 * 0.5, self.height as f32 * 0.5],
        }
    }
}

/// Name of a group × band layer in the texture (e.g. `rims_fine`).
pub fn band_layer(g: usize, b: usize) -> String {
    format!("{}_{}", GROUPS[g], BANDS[b])
}
