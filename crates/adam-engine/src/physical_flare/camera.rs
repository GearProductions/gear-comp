use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

/// Physical camera. Units: millimetres for focal length and apertures (USD
/// convention, scene-unit independent), scene units for distances.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub name: String,
    /// Camera-to-world. Camera looks down -Z with +Y up.
    pub transform: Mat4,
    pub focal_length: f32,
    pub horizontal_aperture: f32,
    pub vertical_aperture: f32,
    pub clip_near: f32,
    pub clip_far: f32,
    /// Lens f-number. Sets the aperture of the depth of field (when
    /// `depth_of_field`), the physical exposure, the diffraction pattern
    /// (bloom) and the flare ghosts' size.
    pub f_stop: f32,
    /// Thin-lens depth of field (USD: `fStop` > 0).
    #[serde(default)]
    pub depth_of_field: bool,
    pub focus_distance: f32,
    /// Exposure compensation in stops (USD `exposure`).
    pub exposure: f32,
    /// Exposure triangle, aperture shape, vignetting, chromatic aberration.
    #[serde(default)]
    pub physical: PhysicalCamera,
    /// Bloom / glare and flare, applied to the beauty after rendering.
    #[serde(default)]
    pub post: PostEffects,
    /// Locked: its framing (transform, focal length) is not
    /// changed in the viewer; navigating while looking through it leaves it
    /// for the free view.
    #[serde(default)]
    pub locked: bool,
    /// Source Camera prim.
    #[serde(skip)]
    pub usd_path: Option<String>,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            name: "camera".into(),
            transform: Mat4::IDENTITY,
            focal_length: 50.0,
            horizontal_aperture: 36.0,
            vertical_aperture: 24.0,
            clip_near: 0.01,
            clip_far: 1e6,
            f_stop: 5.6,
            depth_of_field: false,
            focus_distance: 5.0,
            exposure: 0.0,
            physical: PhysicalCamera::default(),
            post: PostEffects::default(),
            locked: false,
            usd_path: None,
        }
    }
}

/// What a real camera body and lens add to the ideal thin lens. Every
/// effect here is simulated in the camera rays (path traced), not painted
/// on afterwards.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhysicalCamera {
    /// Expose with ISO, shutter and f-number (USD `exposure:iso`,
    /// `exposure:time`, `exposure:fNumber`). Off: only `exposure` applies.
    /// On, the scene's lights must be in physical units (nits, lux).
    pub physical_exposure: bool,
    pub iso: f32,
    /// Exposure time in seconds.
    pub shutter: f32,
    /// White balance: the colour temperature (K) rendered white. None: off.
    pub white_balance: Option<f32>,
    /// Aperture blades (0: perfectly round). Shapes bokeh and the
    /// diffraction spikes of the bloom (2 per blade, or 1 per blade pair).
    pub blades: u32,
    /// Rotation of the aperture polygon, degrees.
    pub blade_rotation: f32,
    /// cos⁴ falloff of the image irradiance away from the optical axis.
    pub natural_vignetting: bool,
    /// Mechanical vignetting by the lens barrel (cat's-eye bokeh): 0 none,
    /// 1 when the image corners are fully shaded.
    pub optical_vignetting: f32,
    /// Lateral colour: magnification difference between blue (F, 486 nm)
    /// and red (C, 656 nm), a fraction (0.002 = 0.2 %).
    pub lateral_ca: f32,
    /// Axial colour: focal length difference between red (C) and blue (F),
    /// mm (an uncorrected singlet: focal length / Abbe number).
    pub axial_ca: f32,
}

impl Default for PhysicalCamera {
    fn default() -> Self {
        Self {
            physical_exposure: false,
            iso: 100.0,
            shutter: 1.0 / 125.0,
            white_balance: None,
            blades: 0,
            blade_rotation: 0.0,
            natural_vignetting: false,
            optical_vignetting: 0.0,
            lateral_ca: 0.0,
            axial_ca: 0.0,
        }
    }
}

impl PhysicalCamera {
    /// Paths carry one wavelength (dispersion in the lens).
    pub fn spectral(&self) -> bool {
        self.lateral_ca != 0.0 || self.axial_ca != 0.0
    }
}

/// Effects of the lens on the finished image: light the optics scatter
/// across the frame. Applied to the beauty (display and EXR), before the
/// view transform; the AOVs stay clean.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PostEffects {
    pub bloom: Bloom,
    pub flare: Flare,
}

impl PostEffects {
    pub fn any(&self) -> bool {
        self.bloom.enabled || self.flare.enabled
    }
}

/// Bloom / glare: the image convolved with the lens's point spread
/// function. Its core and the star spikes are the Fraunhofer diffraction of
/// the aperture (shape from the blades, size from the f-number and the
/// wavelength); the wide halo is light scattered by the glass and the
/// barrel (veiling glare).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Bloom {
    pub enabled: bool,
    /// Scale of the diffraction pattern: 1 is physical for the sensor's
    /// pixel pitch; larger exaggerates the star.
    pub diffraction_scale: f32,
    /// Share of the light scattered into the wide halo (veiling glare;
    /// a few % on real lenses).
    pub scatter: f32,
    /// Multiplier on the light moved out of each pixel (1: energy
    /// conserving, physical).
    pub intensity: f32,
    /// What blooms: the whole image (physical), or the lights the camera
    /// sees (straight on or through glass), each by its bloom weight.
    pub source: BloomSource,
    /// Only light above this (scene linear, after the camera's exposure)
    /// blooms, faded in over `knee` (a share of the threshold): 0 all.
    pub threshold: f32,
    pub knee: f32,
    /// Streaks (a star filter): this many through each light
    /// (0: none), turned by `streak_angle` degrees, `streak_length` long
    /// (share of the image's diagonal over which they fade by e), carrying
    /// `streak_intensity` of the light that blooms.
    pub streaks: u32,
    pub streak_angle: f32,
    pub streak_length: f32,
    pub streak_intensity: f32,
}

impl Default for Bloom {
    fn default() -> Self {
        Self {
            enabled: false,
            diffraction_scale: 1.0,
            scatter: 0.02,
            intensity: 1.0,
            source: BloomSource::Image,
            threshold: 0.0,
            knee: 0.5,
            streaks: 0,
            streak_angle: 0.0,
            streak_length: 0.05,
            streak_intensity: 0.2,
        }
    }
}

/// What the bloom spreads ([`Bloom::source`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BloomSource {
    /// The whole image: every light diffracts (physical).
    #[default]
    Image,
    /// The lights and emissive surfaces the camera sees, each by its bloom
    /// weight (the GPU's; the CPU renders the whole image).
    Lights,
}

impl BloomSource {
    pub const ALL: [BloomSource; 2] = [BloomSource::Image, BloomSource::Lights];

    pub fn label(self) -> &'static str {
        match self {
            BloomSource::Image => "Whole image",
            BloomSource::Lights => "Lights",
        }
    }

    pub fn token(self) -> &'static str {
        match self {
            BloomSource::Image => "image",
            BloomSource::Lights => "lights",
        }
    }

    pub fn from_token(t: &str) -> Option<BloomSource> {
        Self::ALL.into_iter().find(|s| s.token() == t)
    }
}

/// Flare: ghosts, light reflected twice between the lens surfaces,
/// traced through the lens prescription per wavelength (shape, clipping by
/// the elements, dispersion), coloured by the coatings at each ray's angle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Flare {
    pub enabled: bool,
    /// Multiplier on the ghosts (1: physical reflectances).
    pub intensity: f32,
    pub lens: LensDesign,
    pub coating: Coating,
    /// Each surface's coating tuned to its own wavelength (470 - 630 nm),
    /// as lens makers do: ghosts of different colours. Off: all at 550 nm.
    pub varied_coatings: bool,
    /// Lights that cast ghosts: the brightest spots of the image (nearby
    /// spots merge into one light).
    pub sources: u32,
}

impl Default for Flare {
    fn default() -> Self {
        Self { enabled: false, intensity: 1.0, lens: LensDesign::DoubleGauss, coating: Coating::SingleLayer, varied_coatings: true, sources: 4 }
    }
}

pub use super::lens::LensDesign;

/// Anti-reflection coating of every glass-air surface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Coating {
    /// Bare glass: about 4 % per surface, bright neutral ghosts.
    Uncoated,
    /// Quarter-wave MgF2 at 550 nm: about 1.3 %, magenta / green ghosts.
    #[default]
    SingleLayer,
    /// Modern multi-coating: about 0.3 %, faint coloured ghosts.
    MultiLayer,
}

impl Coating {
    pub const ALL: [Coating; 3] = [Coating::Uncoated, Coating::SingleLayer, Coating::MultiLayer];
    pub fn label(self) -> &'static str {
        match self {
            Coating::Uncoated => "Uncoated",
            Coating::SingleLayer => "Single layer (MgF2)",
            Coating::MultiLayer => "Multi-coated",
        }
    }
    pub fn token(self) -> &'static str {
        match self {
            Coating::Uncoated => "uncoated",
            Coating::SingleLayer => "singleLayer",
            Coating::MultiLayer => "multiLayer",
        }
    }
    pub fn from_token(t: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.token() == t)
    }
}

/// Sensor (film back) sizes, width x height in mm.
pub const SENSOR_PRESETS: [(&str, f32, f32); 7] = [
    ("Full frame 35 mm", 36.0, 24.0),
    ("Super 35", 24.89, 18.66),
    ("APS-C", 23.6, 15.6),
    ("Micro Four Thirds", 17.3, 13.0),
    ("1 inch", 13.2, 8.8),
    ("Medium format 44x33", 43.8, 32.9),
    ("Large format 65", 54.12, 25.58),
];

impl Camera {
    pub fn position(&self) -> Vec3 {
        self.transform.transform_point3(Vec3::ZERO)
    }
    pub fn forward(&self) -> Vec3 {
        self.transform.transform_vector3(-Vec3::Z).normalize()
    }
    pub fn up(&self) -> Vec3 {
        self.transform.transform_vector3(Vec3::Y).normalize()
    }
    pub fn right(&self) -> Vec3 {
        self.transform.transform_vector3(Vec3::X).normalize()
    }

    pub fn look_at(mut self, eye: Vec3, target: Vec3, up: Vec3) -> Self {
        self.transform = glam::camera::rh::view::look_at_mat4(eye, target, up).inverse();
        self
    }

    /// Horizontal field of view in radians.
    pub fn fov_x(&self) -> f32 {
        2.0 * (self.horizontal_aperture * 0.5 / self.focal_length).atan()
    }

    /// Image scale of the exposure (USD imaging ratio): `2^exposure`, times
    /// `time · (iso / 100) / f-number²` with physical exposure, times the
    /// white balance gains. Multiplies the beauty and the lighting AOVs.
    pub fn imaging_gain(&self) -> [f32; 3] {
        let p = &self.physical;
        let mut g = 2f32.powf(self.exposure);
        if p.physical_exposure {
            g *= p.shutter.max(0.0) * p.iso.max(0.0) / 100.0 / self.f_stop.max(0.5).powi(2);
        }
        // (white balance: Gear Render's renderer setting; Gear Comp's image is already balanced)
        let wb = [1.0f32; 3];
        wb.map(|v| v * g)
    }

    /// Exposure value at ISO 100 of the physical exposure settings.
    pub fn ev100(&self) -> f32 {
        let p = &self.physical;
        (self.f_stop.max(0.5).powi(2) / p.shutter.max(1e-6)).log2() - (p.iso.max(1.0) / 100.0).log2()
    }

    /// Camera that frames a bounding sphere.
    pub fn framing(center: Vec3, radius: f32, aspect: f32) -> Self {
        let mut cam = Camera::default();
        cam.vertical_aperture = cam.horizontal_aperture / aspect;
        let fov = cam.fov_x().min(2.0 * (cam.vertical_aperture * 0.5 / cam.focal_length).atan());
        let dist = radius / (fov * 0.5).sin() * 1.1;
        let dir = Vec3::new(0.6, 0.35, 0.72).normalize();
        let eye = center + dir * dist;
        cam.focus_distance = dist;
        cam.clip_near = (dist * 1e-4).max(1e-4);
        cam.clip_far = dist * 1e3;
        cam.look_at(eye, center, Vec3::Y)
    }
}
