//! Digital Film settings: GearFilm's structure and default values
//! (`gearfilm/pipeline.py`, DEFAULT_PARAMS), with the same field names, to read
//! its JSON presets directly.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

macro_rules! module {
    ($(#[$m:meta])* $name:ident { $($(#[$fm:meta])* $f:ident : $t:ty = $d:expr),* $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
        #[serde(default)]
        pub struct $name { $($(#[$fm])* pub $f: $t),* }
        impl Default for $name {
            fn default() -> Self { Self { $($f: $d),* } }
        }
    };
}

module!(Film {
    enabled: bool = true,
    stock: String = "kodak_portra_400".into(),
    /// Film stock curve (tones and colours). Off: GearFilm neutral render (the image as
    /// displayed), the film stock only keeps its grain, halo, blur and B&W.
    curve: bool = true,
    intensity: f32 = 100.0,
    push: f32 = 0.0,
});
module!(Bloom { enabled: bool = false, amount: f32 = 50.0, threshold: f32 = 80.0, radius: f32 = 50.0, saturation: f32 = 100.0 });
module!(Halation {
    enabled: bool = false,
    amount: f32 = 70.0,
    threshold: f32 = 15.0,
    radius: f32 = 15.0,
    spread: f32 = 25.0,
    hue: f32 = 50.0,
    no_remjet: bool = false,
});
module!(Compression { enabled: bool = false, impact: f32 = 50.0, white_point: f32 = 100.0, range: f32 = 25.0, color_density: f32 = 50.0 });
module!(Expand { enabled: bool = false, blacks: f32 = 0.0, whites: f32 = 100.0, mode: String = "color".into() });
module!(Print {
    enabled: bool = false,
    media: String = "paper_color".into(),
    exposure: f32 = 0.0,
    contrast: f32 = 0.0,
    density: f32 = 0.0,
    saturation: f32 = 100.0,
    silver: f32 = 0.0,
});
module!(ColorHead {
    enabled: bool = false,
    yellow: f32 = 0.0,
    magenta: f32 = 0.0,
    cyan: f32 = 0.0,
    preserve: bool = true,
    tone_shadows: f32 = 0.0,
    tone_midtones: f32 = 0.0,
    tone_highlights: f32 = 0.0,
});
module!(BwFilter { enabled: bool = false, filter: String = "yellow".into(), intensity: f32 = 100.0 });
module!(BwMixer { enabled: bool = false, red: f32 = 0.0, yellow: f32 = 0.0, green: f32 = 0.0, cyan: f32 = 0.0, blue: f32 = 0.0, magenta: f32 = 0.0 });
module!(Grain {
    enabled: bool = true,
    /// "film": the grain of the selected film stock, otherwise the identifier of another film stock
    source: String = "film".into(),
    intensity: f32 = 100.0,
    size: f32 = 1.0,
    /// 0 for fixed granularity, 1 for size-dependent granularity and wide grain on a lattice.
    model: u32 = 0,
    format: String = "24x36".into(),
    custom_mm: f32 = 36.0,
    mono: bool = false,
    seed: u32 = 0,
});
module!(Contrast { enabled: bool = false, global: f32 = 0.0, highlights: f32 = 0.0, midtones: f32 = 0.0, shadows: f32 = 0.0, micro: f32 = 0.0 });
module!(ColorSat { enabled: bool = false, saturation: f32 = 0.0, vibrance: f32 = 0.0 });
module!(Hsl3 { h: f32 = 0.0, s: f32 = 0.0, l: f32 = 0.0 });
module!(ToneCurve { enabled: bool = false, master: f32 = 1.0, red: f32 = 1.0, green: f32 = 1.0, blue: f32 = 1.0, fade: f32 = 0.0 });
module!(Toning {
    enabled: bool = false,
    mode: String = "single".into(),
    style: String = "sepia".into(),
    intensity: f32 = 100.0,
    hl_hue: f32 = 45.0,
    hl_sat: f32 = 30.0,
    sh_hue: f32 = 220.0,
    sh_sat: f32 = 30.0,
    balance: f32 = 0.0,
});
module!(Blur { enabled: bool = false, mode: String = "vignette".into(), radius: f32 = 30.0, size: f32 = 100.0, roundness: f32 = 50.0, transition: f32 = 50.0, blend: f32 = 100.0 });
module!(Vignette { enabled: bool = false, amount: f32 = -30.0, midfield: f32 = 50.0, roundness: f32 = 50.0, transition: f32 = 50.0 });
module!(LightLeak { enabled: bool = false, position: String = "left".into(), style: String = "warm".into(), opacity: f32 = 50.0, seed: u32 = 0 });
module!(Texture { enabled: bool = false, kind: String = "dust".into(), opacity: f32 = 50.0, seed: u32 = 0 });
module!(Frame {
    enabled: bool = false,
    kind: String = "35mm".into(),
    outside: bool = true,
    scale: f32 = 1.0,
    seed: u32 = 0,
    label: String = "GEARFILM 400".into(),
});

/// The HSL module: "enabled" plus one entry per colour (master, red, yellow…).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub struct Hsl {
    #[serde(default)]
    pub enabled: bool,
    #[serde(flatten)]
    pub colors: BTreeMap<String, Hsl3>,
}

module!(
    /// All Digital Film settings (those of GearFilm).
    DigitalFilmParams {
    /// Gear Comp works in scene linear: "linear" (the image has no rendering curve)
    input_mode: String = "linear".into(),
    /// Display-referred chain: the film stock receives the image rendered for the display (OCIO view
    /// `display` / `view`, empty = the default one) and the result comes back to ACEScg through the inverse
    /// view. Otherwise: linear scene exposure (real film latitude).
    display_mode: bool = true,
    display: String = String::new(),
    view: String = String::new(),
    exposure: f32 = 0.0,
    film: Film = Film::default(),
    bloom: Bloom = Bloom::default(),
    halation: Halation = Halation::default(),
    compression: Compression = Compression::default(),
    expand: Expand = Expand::default(),
    print: Print = Print::default(),
    color_head: ColorHead = ColorHead::default(),
    bw_filter: BwFilter = BwFilter::default(),
    bw_mixer: BwMixer = BwMixer::default(),
    grain: Grain = Grain::default(),
    contrast: Contrast = Contrast::default(),
    color: ColorSat = ColorSat::default(),
    hsl: Hsl = Hsl::default(),
    tone_curve: ToneCurve = ToneCurve::default(),
    toning: Toning = Toning::default(),
    blur: Blur = Blur::default(),
    vignette: Vignette = Vignette::default(),
    light_leak: LightLeak = LightLeak::default(),
    texture: Texture = Texture::default(),
    frame: Frame = Frame::default(),
    /// Selected preset (display only) and animated grain (one seed per sequence frame).
    preset: String = String::new(),
    animate_grain: bool = false,
    /// Grain node: only the grain acts (that of a chosen film stock), added to the image, which
    /// is otherwise left as it is.
    grain_only: bool = false,
});

/// GearFilm-style recursive merge (`pipeline.merge`): `over` replaces `base` key by key.
pub fn merge(base: &mut serde_json::Value, over: &serde_json::Value) {
    match (base, over) {
        (serde_json::Value::Object(b), serde_json::Value::Object(o)) => {
            for (k, v) in o {
                match b.get_mut(k) {
                    Some(bv) if bv.is_object() && v.is_object() => merge(bv, v),
                    _ => {
                        b.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (b, o) => *b = o.clone(),
    }
}

impl DigitalFilmParams {
    /// New Grain node: Portra 400 grain.
    pub fn grain_node() -> Self {
        let mut p = DigitalFilmParams { grain_only: true, ..Default::default() };
        p.grain.enabled = true;
        p.grain.source = "kodak_portra_400".into();
        p
    }

    /// Settings actually applied by a Grain node: everything off except the grain (and the display
    /// chain, so the image stays the viewer's).
    pub fn grain_only_params(&self) -> Self {
        let mut v = serde_json::to_value(DigitalFilmParams::default()).unwrap_or_default();
        if let Some(o) = v.as_object_mut() {
            for (_, m) in o.iter_mut() {
                if let Some(mo) = m.as_object_mut() {
                    if mo.contains_key("enabled") {
                        mo.insert("enabled".into(), serde_json::Value::Bool(false));
                    }
                }
            }
        }
        let mut p: DigitalFilmParams = serde_json::from_value(v).unwrap_or_default();
        p.grain = self.grain.clone();
        p.animate_grain = self.animate_grain;
        p.input_mode = self.input_mode.clone();
        // same chain as Digital Film (grain on the displayed image): in linear, the grain of
        // highlights beyond white became coarse
        p.display_mode = self.display_mode;
        p.display = self.display.clone();
        p.view = self.view.clone();
        p.film.enabled = false;
        p.grain_only = true;
        p
    }

    /// Settings of a GearFilm preset: the default values, then those of the preset.
    pub fn from_preset(preset_params: &serde_json::Value) -> Self {
        let mut v = serde_json::to_value(DigitalFilmParams::default()).unwrap_or_default();
        merge(&mut v, preset_params);
        let mut p: DigitalFilmParams = serde_json::from_value(v).unwrap_or_default();
        p.input_mode = "linear".into();
        p
    }
}

/// A GearFilm preset (built-in library).
#[derive(Clone, Debug, Deserialize)]
pub struct Preset {
    /// French name, also its identifier (kept in the scenes).
    pub name: String,
    pub category: String,
    #[serde(default)]
    pub description: String,
    /// English name, group and description.
    #[serde(default)]
    pub name_en: String,
    #[serde(default)]
    pub category_en: String,
    #[serde(default)]
    pub description_en: String,
    pub params: serde_json::Value,
}

impl Preset {
    fn pick<'a>(french: bool, fr: &'a str, en: &'a str) -> &'a str {
        if french || en.is_empty() {
            fr
        } else {
            en
        }
    }
    /// Name, group and description in the interface language.
    pub fn label(&self, french: bool) -> &str {
        Self::pick(french, &self.name, &self.name_en)
    }
    pub fn group(&self, french: bool) -> &str {
        Self::pick(french, &self.category, &self.category_en)
    }
    pub fn about(&self, french: bool) -> &str {
        Self::pick(french, &self.description, &self.description_en)
    }
}

/// GearFilm presets, in library order.
pub fn presets() -> &'static Vec<Preset> {
    static P: std::sync::OnceLock<Vec<Preset>> = std::sync::OnceLock::new();
    P.get_or_init(|| serde_json::from_str(include_str!("../../data/gearfilm/presets.json")).unwrap_or_default())
}
