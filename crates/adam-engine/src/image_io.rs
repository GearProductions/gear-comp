//! Reading of "non-EXR" images (PNG, JPEG, TIFF, DPX): decoding, input colour space
//! (sRGB, Adobe RGB (1998), linear; detected from the header and ICC profile), conversion to
//! premultiplied linear ACEScg, like a read as "sRGB - Texture".

use crate::dfilm::color::{self, M3};
use anyhow::{anyhow, Result};
use std::path::Path;

/// Colour space of an input image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum InputSpace {
    Srgb,
    AdobeRgb,
    /// Linear values with sRGB / Rec.709 primaries (float TIFF…).
    LinearRec709,
    /// Already in linear ACEScg.
    AcesCg,
    /// Rec.709 video (gamma 2.4, BT.1886), like "Rec.1886 Rec.709 - Display" in the ACES config.
    Rec709Video,
    /// ARRI LogC3 (EI 800), ARRI Wide Gamut 3 (classic ALEXA, Mini, LF, 65, AMIRA).
    ArriLogC3,
    /// ARRI LogC4, ARRI Wide Gamut 4 (ALEXA 35).
    ArriLogC4,
    /// Sony S-Log3, S-Gamut3.Cine (VENICE, BURANO, FX…).
    SonySLog3Cine,
    /// Sony S-Log3, S-Gamut3.
    SonySLog3,
    /// "Output - ACES - Rec.709" of the ACES config: image made for a Rec.709 display through
    /// the ACES 2.0 SDR view, brought back to the scene (inverse view, computed by OCIO).
    OutputAcesRec709,
    /// "Output - ACES - sRGB": the same for an sRGB display.
    OutputAcesSrgb,
    /// Linear values with Adobe RGB (1998) primaries: a 32-bit Photoshop document (always
    /// linear) or float TIFF whose profile is Adobe RGB.
    LinearAdobeRgb,
}

impl InputSpace {
    pub const ALL: [InputSpace; 12] = [
        InputSpace::Srgb,
        InputSpace::AdobeRgb,
        InputSpace::LinearRec709,
        InputSpace::LinearAdobeRgb,
        InputSpace::AcesCg,
        InputSpace::Rec709Video,
        InputSpace::ArriLogC3,
        InputSpace::ArriLogC4,
        InputSpace::SonySLog3Cine,
        InputSpace::SonySLog3,
        InputSpace::OutputAcesRec709,
        InputSpace::OutputAcesSrgb,
    ];

    pub fn label(self) -> &'static str {
        match self {
            InputSpace::Srgb => "sRGB",
            InputSpace::AdobeRgb => "Adobe RGB (1998)",
            InputSpace::LinearRec709 => "Linear Rec.709",
            InputSpace::AcesCg => "ACEScg",
            InputSpace::Rec709Video => "Rec.709 (video, gamma 2.4)",
            InputSpace::ArriLogC3 => "ARRI LogC3 (EI 800) / AWG3",
            InputSpace::ArriLogC4 => "ARRI LogC4 / AWG4",
            InputSpace::SonySLog3Cine => "Sony S-Log3 / S-Gamut3.Cine",
            InputSpace::SonySLog3 => "Sony S-Log3 / S-Gamut3",
            InputSpace::OutputAcesRec709 => "Output - ACES - Rec.709",
            InputSpace::OutputAcesSrgb => "Output - ACES - sRGB",
            InputSpace::LinearAdobeRgb => "Linear Adobe RGB (1998)",
        }
    }

    /// Code stored in the Read's settings (0 = automatic).
    pub fn code(self) -> f32 {
        match self {
            InputSpace::Srgb => 1.0,
            InputSpace::AdobeRgb => 2.0,
            InputSpace::LinearRec709 => 3.0,
            InputSpace::AcesCg => 4.0,
            InputSpace::Rec709Video => 5.0,
            InputSpace::ArriLogC3 => 6.0,
            InputSpace::ArriLogC4 => 7.0,
            InputSpace::SonySLog3Cine => 8.0,
            InputSpace::SonySLog3 => 9.0,
            InputSpace::OutputAcesRec709 => 10.0,
            InputSpace::OutputAcesSrgb => 11.0,
            InputSpace::LinearAdobeRgb => 12.0,
        }
    }

    pub fn from_code(c: f32) -> Option<InputSpace> {
        match c.round() as i32 {
            1 => Some(InputSpace::Srgb),
            2 => Some(InputSpace::AdobeRgb),
            3 => Some(InputSpace::LinearRec709),
            4 => Some(InputSpace::AcesCg),
            5 => Some(InputSpace::Rec709Video),
            6 => Some(InputSpace::ArriLogC3),
            7 => Some(InputSpace::ArriLogC4),
            8 => Some(InputSpace::SonySLog3Cine),
            9 => Some(InputSpace::SonySLog3),
            10 => Some(InputSpace::OutputAcesRec709),
            11 => Some(InputSpace::OutputAcesSrgb),
            12 => Some(InputSpace::LinearAdobeRgb),
            _ => None,
        }
    }

    /// Matrix (linear RGB of this space → ACEScg) and transfer function.
    pub(crate) fn to_acescg(self) -> M3 {
        // already the working space: nothing to convert (a caller of from_acescg, such as an
        // export to ACEScg, got the sRGB matrix before)
        if self == InputSpace::AcesCg {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }
        let ap1 = color::rgb_to_xyz([(0.713, 0.293), (0.165, 0.830), (0.128, 0.044)], (0.32168, 0.33767));
        let aces_white = [0.32168 / 0.33767, 1.0, (1.0 - 0.32168 - 0.33767) / 0.33767];
        let d65 = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];
        let prim = match self {
            InputSpace::AdobeRgb | InputSpace::LinearAdobeRgb => [(0.64, 0.33), (0.21, 0.71), (0.15, 0.06)],
            // primaries published by ARRI (D65 white)
            InputSpace::ArriLogC3 => [(0.6840, 0.3130), (0.2210, 0.8480), (0.0861, -0.1020)],
            InputSpace::ArriLogC4 => [(0.7347, 0.2653), (0.1424, 0.8576), (0.0991, -0.0308)],
            // primaries published by Sony (D65 white)
            InputSpace::SonySLog3Cine => [(0.766, 0.275), (0.225, 0.800), (0.089, -0.087)],
            InputSpace::SonySLog3 => [(0.730, 0.280), (0.140, 0.855), (0.100, -0.050)],
            _ => [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)],
        };
        let src = color::rgb_to_xyz(prim, (0.3127, 0.3290));
        color::mul(&color::inv(&ap1), &color::mul(&color::adaptation(d65, aces_white), &src))
    }

    /// Matrix linear ACEScg → linear RGB of this space (the inverse of `to_acescg`), rows first.
    pub fn from_acescg(self) -> [[f32; 3]; 3] {
        let m = color::inv(&self.to_acescg());
        [[m[0][0] as f32, m[0][1] as f32, m[0][2] as f32], [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32], [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32]]
    }

    /// A linear value of this space encoded as the space's files store it (sRGB curve, Adobe RGB
    /// gamma 563 / 256, Rec.709 video gamma 2.4; linear spaces as they are).
    pub fn encode(self, v: f32) -> f32 {
        match self {
            InputSpace::Srgb | InputSpace::OutputAcesSrgb => {
                if v <= 0.0031308 {
                    v * 12.92
                } else {
                    1.055 * v.powf(1.0 / 2.4) - 0.055
                }
            }
            InputSpace::AdobeRgb => v.max(0.0).powf(256.0 / 563.0),
            InputSpace::Rec709Video | InputSpace::OutputAcesRec709 => v.max(0.0).powf(1.0 / 2.4),
            _ => v,
        }
    }

    /// Name of the space in the OCIO config when Gear Comp converts it through OCIO (spaces that a
    /// curve per channel and a matrix cannot express).
    pub fn ocio_name(self) -> Option<&'static str> {
        match self {
            InputSpace::OutputAcesRec709 => Some("Output - ACES - Rec.709"),
            InputSpace::OutputAcesSrgb => Some("Output - ACES - sRGB"),
            _ => None,
        }
    }

    /// Display of the ACES configs whose ACES view an "Output - ACES" space undoes, for the configs
    /// that have no space of that name: the ACES ones for OCIO 2, the one shipped with Gear Comp
    /// included, have displays and views instead.
    fn aces_display(self) -> Option<&'static str> {
        match self {
            InputSpace::OutputAcesRec709 => Some("Rec.1886 Rec.709 - Display"),
            InputSpace::OutputAcesSrgb => Some("sRGB - Display"),
            _ => None,
        }
    }

    /// Space used without OCIO: the video curve of the display of an "Output - ACES" space.
    pub fn without_ocio(self) -> InputSpace {
        match self {
            InputSpace::OutputAcesRec709 => InputSpace::Rec709Video,
            InputSpace::OutputAcesSrgb => InputSpace::Srgb,
            s => s,
        }
    }

    pub(crate) fn decode_value(self, v: f32) -> f32 {
        match self {
            InputSpace::Srgb => {
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            }
            InputSpace::AdobeRgb => v.max(0.0).powf(563.0 / 256.0),
            InputSpace::Rec709Video => v.max(0.0).powf(2.4),
            InputSpace::ArriLogC3 => logc3_to_linear(v),
            InputSpace::ArriLogC4 => logc4_to_linear(v),
            InputSpace::SonySLog3Cine | InputSpace::SonySLog3 => slog3_to_linear(v),
            _ => v,
        }
    }
}

/// Transfer curve of the space as a table (65,536 intervals over 0..1, linear
/// interpolation) for video values, always between 0 and 1: much faster than the
/// formula (power, exponential). Deviation from the formula < 1e-6 relative (see the test).
pub struct TransferLut {
    v: Vec<f32>,
}

impl TransferLut {
    const N: usize = 65536;

    pub fn get(space: InputSpace) -> &'static TransferLut {
        use std::sync::OnceLock;
        static LUTS: [OnceLock<TransferLut>; 16] = [const { OnceLock::new() }; 16];
        LUTS[space.code() as usize % 16].get_or_init(|| TransferLut { v: (0..=Self::N).map(|i| space.decode_value(i as f32 / Self::N as f32)).collect() })
    }

    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        let f = x.clamp(0.0, 1.0) * Self::N as f32;
        let i = (f as usize).min(Self::N - 1);
        let t = f - i as f32;
        self.v[i] + (self.v[i + 1] - self.v[i]) * t
    }
}

/// ARRI LogC3, EI 800 (formula published by ARRI, "ALEXA Log C Curve").
pub fn logc3_to_linear(t: f32) -> f32 {
    let (cut, a, b, c, d, e, f) = (0.010591f64, 5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809);
    let t = t as f64;
    (if t > e * cut + f { (10f64.powf((t - d) / c) - b) / a } else { (t - f) / e }) as f32
}

/// ARRI LogC4 (formula published by ARRI, "ARRI LogC4 Logarithmic Color Space").
pub fn logc4_to_linear(t: f32) -> f32 {
    let a = (2f64.powi(18) - 16.0) / 117.45;
    let b = (1023.0 - 95.0) / 1023.0;
    let c = 95.0 / 1023.0;
    let s = (7.0 * 2f64.ln() * 2f64.powf(7.0 - 14.0 * c / b)) / (a * b);
    let tt = (2f64.powf(14.0 * (-c / b) + 6.0) - 64.0) / a;
    let t = t as f64;
    (if t >= 0.0 { (2f64.powf(14.0 * (t - c) / b + 6.0) - 64.0) / a } else { t * s + tt }) as f32
}

/// Sony S-Log3 (formula published by Sony, "Technical Summary for S-Gamut3.Cine/S-Log3").
pub fn slog3_to_linear(t: f32) -> f32 {
    let x = t as f64 * 1023.0;
    (if x >= 171.2102946929 { 10f64.powf((x - 420.0) / 261.5) * (0.18 + 0.01) - 0.01 } else { (x - 95.0) * 0.01125 / (171.2102946929 - 95.0) }) as f32
}

/// Samples per axis of the OCIO cube (see `SpaceCube`).
pub const CUBE_N: u32 = 97;

/// A space converted by OCIO, as a 3D table on the [0, 1]³ cube of file values (r fastest),
/// tetrahedral interpolation. Values outside the cube are clamped to it, like the 0..1 range of
/// the config's "Output - …" spaces.
pub struct SpaceCube {
    n: usize,
    rgb: Vec<[f32; 3]>,
}

impl SpaceCube {
    fn new(l: adam_ocio::Lut3d) -> SpaceCube {
        SpaceCube { n: l.size as usize, rgb: l.data.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect() }
    }

    /// The table of `space` in the config at `cfg`: its space of that name, else its display's ACES
    /// view undone.
    fn bake(cfg: &str, space: InputSpace) -> anyhow::Result<SpaceCube> {
        let by_name = space
            .ocio_name()
            .ok_or_else(|| anyhow!("not a space of the OCIO config"))
            .and_then(|name| adam_ocio::bake_colorspace(cfg, name, "", CUBE_N));
        match (by_name, space.aces_display()) {
            (Err(_), Some(display)) => adam_ocio::bake_undo_aces_view(cfg, display, CUBE_N),
            (l, _) => l,
        }
        .map(SpaceCube::new)
    }

    /// The table of `space` (computed once); None without an OCIO config or if the config has
    /// neither such a space nor an ACES view for its display.
    pub fn get(space: InputSpace) -> Option<&'static SpaceCube> {
        use std::sync::OnceLock;
        static CUBES: [OnceLock<Option<SpaceCube>>; 16] = [const { OnceLock::new() }; 16];
        let name = space.ocio_name()?;
        CUBES[space.code() as usize % 16]
            .get_or_init(|| {
                let cfg = adam_ocio::find_config(None)?;
                SpaceCube::bake(&cfg, space).inspect_err(|e| eprintln!("OCIO “{name}” : {e}")).ok()
            })
            .as_ref()
    }

    #[inline]
    pub fn eval(&self, c: [f32; 3]) -> [f32; 3] {
        let n = self.n;
        let f = (n - 1) as f32;
        let pos = c.map(|v| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) * f });
        let i = pos.map(|v| (v as usize).min(n - 2));
        let t = [pos[0] - i[0] as f32, pos[1] - i[1] as f32, pos[2] - i[2] as f32];
        let at = |dr: usize, dg: usize, db: usize| self.rgb[((i[2] + db) * n + i[1] + dg) * n + i[0] + dr];
        let c000 = at(0, 0, 0);
        let c111 = at(1, 1, 1);
        // tetrahedral interpolation: path through the corners in decreasing order of the fractions
        let (a, b, w) = if t[0] >= t[1] {
            if t[1] >= t[2] {
                (at(1, 0, 0), at(1, 1, 0), [t[0], t[1], t[2]])
            } else if t[0] >= t[2] {
                (at(1, 0, 0), at(1, 0, 1), [t[0], t[2], t[1]])
            } else {
                (at(0, 0, 1), at(1, 0, 1), [t[2], t[0], t[1]])
            }
        } else if t[2] > t[1] {
            (at(0, 0, 1), at(0, 1, 1), [t[2], t[1], t[0]])
        } else if t[2] > t[0] {
            (at(0, 1, 0), at(0, 1, 1), [t[1], t[2], t[0]])
        } else {
            (at(0, 1, 0), at(1, 1, 0), [t[1], t[0], t[2]])
        };
        let mut o = [0.0f32; 3];
        for k in 0..3 {
            o[k] = c000[k] + w[0] * (a[k] - c000[k]) + w[1] * (b[k] - a[k]) + w[2] * (c111[k] - b[k]);
        }
        o
    }
}

/// Conversion of file values to linear ACEScg for one input space: a curve per channel then a
/// matrix, or the OCIO cube. Without OCIO, an "Output - ACES" space falls back on the video
/// curve of its display (`InputSpace::without_ocio`).
pub enum SpaceConv {
    Curve { lut: &'static TransferLut, m: [[f32; 3]; 3], aces: bool },
    Cube(&'static SpaceCube),
}

impl SpaceConv {
    pub fn get(space: InputSpace) -> SpaceConv {
        if let Some(c) = SpaceCube::get(space) {
            return SpaceConv::Cube(c);
        }
        let space = space.without_ocio();
        SpaceConv::Curve { lut: TransferLut::get(space), m: color::to_f32(&space.to_acescg()), aces: space == InputSpace::AcesCg }
    }

    /// File values (0..1) → linear ACEScg (not premultiplied).
    #[inline]
    pub fn apply(&self, p: [f32; 3]) -> [f32; 3] {
        match self {
            SpaceConv::Curve { lut, m, aces } => {
                let lin = [lut.eval(p[0]), lut.eval(p[1]), lut.eval(p[2])];
                if *aces {
                    lin
                } else {
                    color::apply_f32(m, lin)
                }
            }
            SpaceConv::Cube(c) => c.eval(p),
        }
    }
}

/// Decoded image: values as stored (0..1 for integers), rgba, no conversion.
#[derive(Clone)]
pub struct Decoded {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<f32>,
    pub has_alpha: bool,
    /// Floating-point data (float TIFF): linear by default.
    pub float: bool,
    pub icc: Option<Vec<u8>>,
    /// Space declared by the file's header (PNG or DPX), if any.
    pub space: Option<InputSpace>,
}

pub fn is_image_path(path: &Path) -> bool {
    matches!(path.extension().map(|e| e.to_string_lossy().to_lowercase()).as_deref(), Some("png" | "jpg" | "jpeg" | "tif" | "tiff" | "dpx" | "psd" | "psb"))
}

/// Space declared by the header (PNG or DPX), else from the ICC profile (description), otherwise
/// sRGB (or linear for float).
pub fn detect_space(d: &Decoded) -> InputSpace {
    d.space.unwrap_or_else(|| space_from_icc(d.icc.as_deref(), d.float))
}

/// Colour space of an image from its ICC profile (Adobe RGB, ACEScg), else sRGB; floating-point
/// data is linear (linear Adobe RGB, linear Rec.709).
pub fn space_from_icc(icc: Option<&[u8]>, float: bool) -> InputSpace {
    if let Some(icc) = icc {
        let txt: String = icc.iter().filter(|b| b.is_ascii_graphic() || **b == b' ').map(|b| *b as char).collect();
        // the description may also be UTF-16 ("mluc" tag): strip the zeros
        let txt16: String = icc.iter().filter(|b| **b != 0).map(|b| *b as char).collect();
        if txt.contains("Adobe RGB") || txt16.contains("Adobe RGB") || txt.contains("AdobeRGB") || txt16.contains("Compatible with Adobe RGB") {
            return if float { InputSpace::LinearAdobeRgb } else { InputSpace::AdobeRgb };
        }
        if txt.contains("ACEScg") || txt16.contains("ACEScg") {
            return InputSpace::AcesCg;
        }
    }
    if float {
        InputSpace::LinearRec709
    } else {
        InputSpace::Srgb
    }
}

/// Image decoded as stored: 8 or 16 bits per sample, 1 (grey), 2 (grey + alpha), 3 (rgb) or
/// 4 (rgba) samples per pixel, rows one after the other. Converted straight into tiles: a 6K
/// frame weighs 57 MB here against 300 MB as a float rgba image, which is what made the
/// conversion of many frames at once crawl (memory traffic, not computation).
pub struct Packed {
    pub width: u32,
    pub height: u32,
    pub samples: usize,
    pub sixteen: bool,
    pub buf: Vec<u8>,
    pub icc: Option<Vec<u8>>,
    pub space: Option<InputSpace>,
}

impl Packed {
    /// Colour space from the header or ICC profile, else sRGB.
    pub fn space(&self) -> InputSpace {
        self.space.unwrap_or_else(|| space_from_icc(self.icc.as_deref(), false))
    }

    pub fn has_alpha(&self) -> bool {
        self.samples == 2 || self.samples == 4
    }

    /// rgba (file values, 0..1) of pixels x0.. of row y; `out`: n × 4 floats.
    pub fn span(&self, y: usize, x0: usize, out: &mut [f32]) {
        let n = out.len() / 4;
        let s = self.samples;
        let start = (y * self.width as usize + x0) * s;
        if self.sixteen {
            let src = &self.buf[start * 2..(start + n * s) * 2];
            let get = |i: usize| u16::from_be_bytes([src[i * 2], src[i * 2 + 1]]) as f32 / 65535.0;
            for (k, p) in out.chunks_exact_mut(4).enumerate() {
                let i = k * s;
                p.copy_from_slice(&match s {
                    1 => [get(i), get(i), get(i), 1.0],
                    2 => [get(i), get(i), get(i), get(i + 1)],
                    3 => [get(i), get(i + 1), get(i + 2), 1.0],
                    _ => [get(i), get(i + 1), get(i + 2), get(i + 3)],
                });
            }
        } else {
            let src = &self.buf[start..start + n * s];
            let get = |i: usize| src[i] as f32 / 255.0;
            for (k, p) in out.chunks_exact_mut(4).enumerate() {
                let i = k * s;
                p.copy_from_slice(&match s {
                    1 => [get(i), get(i), get(i), 1.0],
                    2 => [get(i), get(i), get(i), get(i + 1)],
                    3 => [get(i), get(i + 1), get(i + 2), 1.0],
                    _ => [get(i), get(i + 1), get(i + 2), get(i + 3)],
                });
            }
        }
    }
}

fn ext_of(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

/// The image format the first bytes of a file say, whatever its extension.
fn sniffed(head: &[u8]) -> Option<&'static str> {
    if head.starts_with(&[0x89, b'P', b'N', b'G']) {
        Some("png")
    } else if head.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("jpg")
    } else if head.starts_with(b"II*\0") || head.starts_with(b"MM\0*") {
        Some("tif")
    } else if head.starts_with(b"SDPX") || head.starts_with(b"XPDS") {
        Some("dpx")
    } else if head.starts_with(b"8BPS") {
        Some("psd")
    } else {
        None
    }
}

/// The format to decode an image with: the one its bytes say when the extension is an image
/// one that does not match (a PNG saved as .jpg opens as it does elsewhere), else `ext`.
fn real_ext(ext: &str, head: &[u8]) -> String {
    match sniffed(head) {
        Some(f) if matches!(ext, "png" | "jpg" | "jpeg" | "tif" | "tiff" | "dpx" | "psd" | "psb") => f.to_string(),
        _ => ext.to_string(),
    }
}

/// `real_ext` of a file, from its first bytes.
fn real_ext_of(path: &Path) -> String {
    use std::io::Read;
    let ext = ext_of(path);
    let mut head = [0u8; 8];
    let n = std::fs::File::open(path).and_then(|mut f| f.read(&mut head)).unwrap_or(0);
    real_ext(&ext, &head[..n])
}

/// The whole file, read again twice if the read fails (a network share drops a read now and
/// then); a missing file is reported at once.
pub fn read_retry(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut last = None;
    for k in 0..3u64 {
        match std::fs::read(path) {
            Ok(b) => return Ok(b),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(e),
            Err(e) => {
                last = Some(e);
                std::thread::sleep(std::time::Duration::from_millis(150 * (k + 1)));
            }
        }
    }
    Err(last.unwrap())
}

/// PNG, JPEG or 8/16-bit PSD as stored (see `Packed`) from the file's bytes; None for the other formats
/// (use `decode_bytes`).
pub fn decode_packed_bytes(ext: &str, bytes: &[u8]) -> Result<Option<Packed>> {
    match real_ext(ext, bytes).as_str() {
        "png" => decode_png_packed(bytes).map(Some),
        "jpg" | "jpeg" => decode_jpeg_packed(bytes).map(Some),
        "psd" | "psb" => crate::psd::decode_packed(bytes),
        _ => Ok(None),
    }
}

/// PNG, JPEG or 8/16-bit PSD as stored (see `Packed`); None for the other formats (use `decode`).
pub fn decode_packed(path: &Path) -> Result<Option<Packed>> {
    let ext = real_ext_of(path);
    if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "psd" | "psb") {
        return Ok(None);
    }
    // PSD: only 8 / 16-bit greyscale or RGB is kept as stored (not read for nothing otherwise)
    if ext == "psd" {
        use std::io::Read;
        let mut head = Vec::new();
        std::fs::File::open(path)?.take(26).read_to_end(&mut head)?;
        if !crate::psd::packable(&crate::psd::header(&head)?) {
            return Ok(None);
        }
    }
    let bytes = if ext == "psd" { crate::psd::read_flat(path)? } else { read_retry(path)? };
    decode_packed_bytes(&ext, &bytes)
}

pub fn decode_bytes(ext: &str, bytes: &[u8]) -> Result<Decoded> {
    let ext = real_ext(ext, bytes);
    match ext.as_str() {
        "png" => decode_png(bytes),
        "jpg" | "jpeg" => decode_jpeg(bytes),
        "tif" | "tiff" => decode_tiff(bytes),
        "dpx" => crate::dpx::decode(bytes),
        "psd" | "psb" => crate::psd::decode(bytes),
        _ => Err(anyhow!("unsupported format: .{ext}")),
    }
}

pub fn decode(path: &Path) -> Result<Decoded> {
    let bytes = if is_psd(path) { crate::psd::read_flat(path)? } else { read_retry(path)? };
    decode_bytes(&ext_of(path), &bytes).map_err(|e| anyhow!("{}: {e}", path.display()))
}

/// A Photoshop file (PSD / PSB), by its first bytes when its extension is an image one.
pub fn is_psd(path: &Path) -> bool {
    real_ext_of(path) == "psd" || matches!(ext_of(path).as_str(), "psd" | "psb")
}

/// Size and any known colour space from a PNG or TIFF header. None for other
/// formats and unreadable files.
pub fn header_info(path: &Path) -> Option<(u32, u32, Option<InputSpace>)> {
    let ext = real_ext_of(path);
    let f = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    match ext.as_str() {
        "png" => {
            let mut dec = png::Decoder::new(f);
            dec.set_transformations(png::Transformations::EXPAND);
            let r = dec.read_info().ok()?;
            // A known space allows a lazy Read. Check the same bound as the packed
            // decoder before giving that Read the dimensions.
            if r.output_buffer_size()? as u64 / 1100 > std::fs::metadata(path).ok()?.len() {
                return None;
            }
            Some((r.info().width, r.info().height, png_space(r.info())))
        }
        "tif" | "tiff" => {
            let mut dec = tiff::decoder::Decoder::new(f).ok()?;
            let (w, h) = dec.dimensions().ok()?;
            // a size its data cannot hold (a damaged file) is not given: the image is then decoded,
            // which says so (`decode_tiff`); given, a render asked for the whole image at once
            let least = w as u64 * h as u64 * dec.colortype().ok()?.bit_depth() as u64 / 8;
            let len = std::fs::metadata(path).ok()?.len();
            if least > len.saturating_mul(TIFF_MOST_PER_BYTE as u64).max(1 << 20) {
                return None;
            }
            let icc = dec.get_tag_u8_vec(tiff::tags::Tag::IccProfile).ok();
            // SampleFormat 3: floating point
            let float = dec.get_tag_u32_vec(tiff::tags::Tag::SampleFormat).ok().and_then(|v| v.first().copied()) == Some(3);
            Some((w, h, Some(space_from_icc(icc.as_deref(), float))))
        }
        // PSD: header and image resources (the ICC profile), not the pixels
        "psd" | "psb" => crate::psd::info_of_file(path).ok(),
        _ => None,
    }
}

/// Per-channel bit depth of a PNG / JPEG / TIFF image, read from the header ("8 bits",
/// "16 bits", "float 32 bits"…).
pub fn file_bits(path: &Path) -> Option<String> {
    let ext = real_ext_of(path);
    let f = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    match ext.as_str() {
        "png" => {
            let r = png::Decoder::new(f).read_info().ok()?;
            Some(format!("{} bits", r.info().bit_depth as u8))
        }
        // baseline JPEG: 8 bits (12-bit is not read by Gear Comp)
        "jpg" | "jpeg" => Some("8 bits".into()),
        "tif" | "tiff" => {
            let mut d = tiff::decoder::Decoder::new(f).ok()?;
            let bits = d.colortype().ok()?.bit_depth();
            let fmt = d.find_tag_unsigned::<u16>(tiff::tags::Tag::SampleFormat).ok().flatten().unwrap_or(1);
            Some(match fmt {
                3 if bits == 16 => "half 16 bits".to_string(),
                3 => format!("float {bits} bits"),
                _ => format!("{bits} bits"),
            })
        }
        "dpx" => {
            use std::io::Read;
            let mut head = Vec::with_capacity(2048);
            f.take(2048).read_to_end(&mut head).ok()?;
            crate::dpx::header(&head).ok().map(|h| format!("{} bits", h.bits))
        }
        "psd" | "psb" => {
            use std::io::Read;
            let mut head = Vec::with_capacity(26);
            f.take(26).read_to_end(&mut head).ok()?;
            crate::psd::header(&head).ok().map(|h| crate::psd::bits_label(&h))
        }
        _ => None,
    }
}

/// Rec.709 primaries and D65 in PNG's units of 1/100000.
pub fn png_rec709_chromaticities() -> png::SourceChromaticities {
    let xy = |x, y| (png::ScaledFloat::from_scaled(x), png::ScaledFloat::from_scaled(y));
    png::SourceChromaticities {
        white: xy(31270, 32900),
        red: xy(64000, 33000),
        green: xy(30000, 60000),
        blue: xy(15000, 6000),
    }
}

/// A PNG's file gamma is the reciprocal of the display exponent. A gamma alone
/// tells us nothing about the primaries. Leave stronger colour declarations alone.
fn png_space(info: &png::Info<'_>) -> Option<InputSpace> {
    (info.srgb.is_none()
        && info.icc_profile.is_none()
        && info.coding_independent_code_points.is_none()
        && matches!(info.gama_chunk?.into_scaled(), 41666 | 41667)
        && info.chrm_chunk? == png_rec709_chromaticities())
    .then_some(InputSpace::Rec709Video)
}

fn decode_png_packed(bytes: &[u8]) -> Result<Packed> {
    // no size limit: studio outputs often exceed the default ones
    let mut dec = png::Decoder::new_with_limits(std::io::Cursor::new(bytes), png::Limits { bytes: usize::MAX });
    dec.set_transformations(png::Transformations::EXPAND);
    let mut r = dec.read_info()?;
    let space = png_space(r.info());
    let icc = r.info().icc_profile.as_ref().map(|c| c.to_vec());
    let size = r.output_buffer_size().ok_or_else(|| anyhow!("PNG too big"))?;
    // deflate packs at most about 1032 bytes in one: a header whose size the file's data
    // cannot hold is damaged, and its buffer (terabytes) would stop the program
    if size / 1100 > bytes.len() {
        return Err(anyhow!("damaged PNG: {} x {} pixels cannot come from {} bytes", r.info().width, r.info().height, bytes.len()));
    }
    let mut buf = vec![0; size];
    let info = r.next_frame(&mut buf)?;
    let samples = info.color_type.samples();
    let sixteen = info.bit_depth == png::BitDepth::Sixteen;
    buf.truncate(info.width as usize * info.height as usize * samples * if sixteen { 2 } else { 1 });
    Ok(Packed { width: info.width, height: info.height, samples, sixteen, buf, icc, space })
}

/// `w` x `h` pixels (the product in 32 bits wrapped past 4 billion pixels).
fn pixel_count(w: u32, h: u32) -> usize {
    w as usize * h as usize
}

fn decode_png(bytes: &[u8]) -> Result<Decoded> {
    let p = decode_png_packed(bytes)?;
    let Packed { width: w, height: h, samples: ch, sixteen, buf, icc, space } = p;
    let n = pixel_count(w, h);
    let get = |i: usize| -> f32 {
        if sixteen {
            u16::from_be_bytes([buf[i * 2], buf[i * 2 + 1]]) as f32 / 65535.0
        } else {
            buf[i] as f32 / 255.0
        }
    };
    // rows in parallel: a 6K frame is 19 million samples
    use rayon::prelude::*;
    let mut rgba = vec![0f32; n * 4];
    let wd = w as usize;
    rgba.par_chunks_mut(wd * 4).enumerate().for_each(|(y, row)| {
        let base = y * wd;
        for (x, px) in row.chunks_exact_mut(4).enumerate() {
            let p = base + x;
            let (r, g, b, a) = match ch {
                1 => (get(p), get(p), get(p), 1.0),
                2 => (get(p * 2), get(p * 2), get(p * 2), get(p * 2 + 1)),
                3 => (get(p * 3), get(p * 3 + 1), get(p * 3 + 2), 1.0),
                _ => (get(p * 4), get(p * 4 + 1), get(p * 4 + 2), get(p * 4 + 3)),
            };
            px.copy_from_slice(&[r, g, b, a]);
        }
    });
    Ok(Decoded { width: w, height: h, rgba, has_alpha: ch == 2 || ch == 4, float: false, icc, space })
}

/// The most a JPEG's data decodes to, per byte of the file: every 8 x 8 block of each component costs
/// at least one bit (its DC value), 192 bytes of rgb for a grey block; with room to spare.
const JPEG_MOST_PER_BYTE: u64 = 2048;

/// A JPEG's size from its header, refused when its data cannot make it: the decoder fills what is
/// missing, so a damaged size (a 784-byte file saying 60000 x 60000) was decoded into 10.8 GB, then
/// 58 GB of floats, for minutes, or stopped the program where the memory was not there.
fn jpeg_size_checked<T: zune_jpeg::zune_core::bytestream::ZByteReaderTrait>(dec: &mut zune_jpeg::JpegDecoder<T>, len: usize) -> Result<(usize, usize)> {
    dec.decode_headers().map_err(|e| anyhow!("JPEG: {e}"))?;
    let (w, h) = dec.dimensions().ok_or_else(|| anyhow!("JPEG without a size"))?;
    if w as u64 * h as u64 * 3 > (len as u64).saturating_mul(JPEG_MOST_PER_BYTE).max(1 << 20) {
        return Err(anyhow!("JPEG: a {w} x {h} image from {len} bytes of data (a damaged file)"));
    }
    Ok((w, h))
}

/// JPEG as stored: 8-bit rgb.
fn decode_jpeg_packed(bytes: &[u8]) -> Result<Packed> {
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let opts = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB).set_max_width(usize::MAX).set_max_height(usize::MAX);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), opts);
    jpeg_size_checked(&mut dec, bytes.len())?;
    let mut px = dec.decode().map_err(|e| anyhow!("JPEG: {e}"))?;
    let (w, h) = dec.dimensions().ok_or_else(|| anyhow!("JPEG without a size"))?;
    if px.len() < w * h * 3 {
        return Err(anyhow!("JPEG: truncated data"));
    }
    px.truncate(w * h * 3);
    Ok(Packed { width: w as u32, height: h as u32, samples: 3, sixteen: false, buf: px, icc: dec.icc_profile(), space: None })
}

fn decode_jpeg(bytes: &[u8]) -> Result<Decoded> {
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let opts = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB).set_max_width(usize::MAX).set_max_height(usize::MAX);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), opts);
    jpeg_size_checked(&mut dec, bytes.len())?;
    let px = dec.decode().map_err(|e| anyhow!("JPEG: {e}"))?;
    let (w, h) = dec.dimensions().ok_or_else(|| anyhow!("JPEG without a size"))?;
    let icc = dec.icc_profile();
    let n = w * h;
    let mut rgba = vec![1f32; n * 4];
    for p in 0..n {
        for c in 0..3 {
            rgba[p * 4 + c] = px[p * 3 + c] as f32 / 255.0;
        }
    }
    Ok(Decoded { width: w as u32, height: h as u32, rgba, has_alpha: false, float: false, icc, space: None })
}

fn decode_tiff(bytes: &[u8]) -> Result<Decoded> {
    decode_tiff_limited(bytes).map_err(|e| match e.downcast_ref::<tiff::TiffError>() {
        Some(tiff::TiffError::LimitsExceeded) => anyhow!("TIFF: its sizes ask for more than {} bytes of data can hold (a damaged file)", bytes.len()),
        _ => e,
    })
}

/// The most a TIFF's data decodes to, per byte of the file: LZW, the compression that gives the most,
/// makes at most 4096 bytes of a code of 9 bits or more (deflate: 1032).
const TIFF_MOST_PER_BYTE: usize = 4096;

fn decode_tiff_limited(bytes: &[u8]) -> Result<Decoded> {
    use tiff::decoder::{Decoder, DecodingResult};
    // no size limit of the library's own (10,000 × 7,500 in 16 bits exceeds its default, 256 MB), but
    // no more than the file's bytes can hold: a damaged size (one byte of the width changed) asked for
    // 115 GB and the program stopped ("memory allocation failed"), the work since the last save lost
    let mut limits = tiff::decoder::Limits::unlimited();
    limits.decoding_buffer_size = bytes.len().saturating_mul(TIFF_MOST_PER_BYTE).max(1 << 20);
    limits.intermediate_buffer_size = bytes.len().max(1 << 20);
    limits.ifd_value_size = bytes.len().max(1 << 20);
    let mut dec = Decoder::new(std::io::Cursor::new(bytes))?.with_limits(limits);
    let (w, h) = dec.dimensions()?;
    let ct = dec.colortype()?;
    let icc = dec.get_tag_u8_vec(tiff::tags::Tag::IccProfile).ok();
    // whether the first sample past the colour is alpha (1: premultiplied, 2: straight)
    let extra: Vec<u16> = dec.find_tag_unsigned_vec(tiff::tags::Tag::ExtraSamples).ok().flatten().unwrap_or_default();
    let alpha_band = matches!(extra.first(), Some(1 | 2));
    // Every plane of the image: a TIFF saved "per channel" (planar) keeps its channels one after the other, and
    // `read_image` gives the first of them only (the red one read as RGB ran past its end: a panic).
    let mut img = DecodingResult::U8(Vec::new());
    let planar = dec.read_image_to_buffer(&mut img)?.planes > 1;
    let ch = match ct {
        tiff::ColorType::Gray(_) => 1,
        tiff::ColorType::GrayA(_) => 2,
        // grey with more bands: the library does not tell grey and alpha from two bands (a grey TIFF
        // with alpha was refused); the second band is alpha when the file says so
        tiff::ColorType::Multiband { num_samples: 2.., .. } if alpha_band => 2,
        tiff::ColorType::Multiband { num_samples: 2.., .. } => 1,
        tiff::ColorType::RGB(_) => 3,
        tiff::ColorType::RGBA(_) => 4,
        other => return Err(anyhow!("TIFF: unsupported color type ({other:?})")),
    };
    let (vals, float): (Vec<f32>, bool) = match img {
        // grey of 1, 2 or 4 bits (a bilevel mask): rows packed from the high bits, each starting on a
        // new byte (the image was refused: too few values)
        DecodingResult::U8(v) if matches!(ct, tiff::ColorType::Gray(1 | 2 | 4)) => (unpack_grey(&v, w as usize, h as usize, ct.bit_depth() as usize)?, false),
        DecodingResult::U8(v) => (v.iter().map(|x| *x as f32 / 255.0).collect(), false),
        DecodingResult::U16(v) => (v.iter().map(|x| *x as f32 / 65535.0).collect(), false),
        DecodingResult::U32(v) => (v.iter().map(|x| *x as f32 / u32::MAX as f32).collect(), false),
        DecodingResult::F32(v) => (v, true),
        DecodingResult::F64(v) => (v.iter().map(|x| *x as f32).collect(), true),
        DecodingResult::F16(v) => (v.iter().map(|x| x.to_f32()).collect(), true),
        _ => return Err(anyhow!("TIFF: unsupported bit depth")),
    };
    let n = w as usize * h as usize;
    // values a pixel has as the library gives them (grey with a band that is not alpha: two, one shown)
    let stride = (vals.len() / n.max(1)).max(ch);
    if vals.len() < n * stride {
        return Err(anyhow!("TIFF: {} of the {} values of a {w} x {h} image with {stride} channels were read", vals.len(), n * stride));
    }
    let mut rgba = vec![1f32; n * 4];
    let mut one = [0f32; 4];
    for p in 0..n {
        // (per channel: the pixel's values are `n` apart; else side by side)
        let s: &[f32] = if planar {
            for (c, v) in one.iter_mut().enumerate().take(ch) {
                *v = vals[c * n + p];
            }
            &one[..ch]
        } else {
            &vals[p * stride..p * stride + ch]
        };
        let (r, g, b, a) = match ch {
            1 => (s[0], s[0], s[0], 1.0),
            2 => (s[0], s[0], s[0], s[1]),
            3 => (s[0], s[1], s[2], 1.0),
            _ => (s[0], s[1], s[2], s[3]),
        };
        rgba[p * 4..p * 4 + 4].copy_from_slice(&[r, g, b, a]);
    }
    // premultiplied alpha (ExtraSamples 1): the colour made straight, as the other formats give it
    // (`to_acescg` premultiplies every image: this one was premultiplied twice, its edges too dark)
    if extra.first() == Some(&1) && (ch == 2 || ch == 4) {
        for p in rgba.chunks_exact_mut(4).filter(|p| p[3] > 0.0) {
            let a = p[3];
            p[0] /= a;
            p[1] /= a;
            p[2] /= a;
        }
    }
    Ok(Decoded { width: w, height: h, rgba, has_alpha: ch == 2 || ch == 4, float, icc, space: None })
}

/// Grey samples of `bits` bits (1, 2 or 4) packed from the high bits, rows starting on a new byte,
/// as values 0..1.
fn unpack_grey(v: &[u8], w: usize, h: usize, bits: usize) -> Result<Vec<f32>> {
    let row = (w * bits).div_ceil(8);
    if v.len() < row * h {
        return Err(anyhow!("TIFF: {} of the {} bytes of a {w} x {h} image of {bits} bits were read", v.len(), row * h));
    }
    let max = (1u32 << bits) - 1;
    Ok((0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                let k = x * bits;
                ((v[y * row + k / 8] as u32 >> (8 - bits - k % 8)) & max) as f32 / max as f32
            })
        })
        .collect())
}

/// decoded rgba → premultiplied linear ACEScg (in place). `lut`: values between 0 and 1
/// (integer images): transfer curve through the table, much faster than the formula.
pub fn to_acescg(rgba: &mut [f32], space: InputSpace, lut: bool) {
    use rayon::prelude::*;
    if let Some(c) = SpaceCube::get(space) {
        rgba.par_chunks_mut(4).for_each(|p| {
            let v = c.eval([p[0], p[1], p[2]]);
            let a = p[3];
            p[0] = v[0] * a;
            p[1] = v[1] * a;
            p[2] = v[2] * a;
        });
        return;
    }
    let space = space.without_ocio();
    let m = color::to_f32(&space.to_acescg());
    let table = lut.then(|| TransferLut::get(space));
    rgba.par_chunks_mut(4).for_each(|p| {
        let lin = match table {
            Some(t) => [t.eval(p[0]), t.eval(p[1]), t.eval(p[2])],
            None => [p[0], p[1], p[2]].map(|v| space.decode_value(v)),
        };
        let c = if space == InputSpace::AcesCg { lin } else { color::apply_f32(&m, lin) };
        let a = p[3];
        p[0] = c[0] * a;
        p[1] = c[1] * a;
        p[2] = c[2] * a;
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pixel_count_does_not_wrap_in_32_bits() {
        assert_eq!(pixel_count(65536, 65536), 1usize << 32);
        assert_eq!(pixel_count(70_000, 70_000), 4_900_000_000);
    }

    /// ACEScg is the working space: both matrices are the identity.
    #[test]
    fn acescg_converts_to_itself() {
        let to = InputSpace::AcesCg.to_acescg();
        let from = InputSpace::AcesCg.from_acescg();
        for i in 0..3 {
            for j in 0..3 {
                let id = if i == j { 1.0 } else { 0.0 };
                assert!((to[i][j] - id).abs() < 1e-12, "to_acescg[{i}][{j}] = {}", to[i][j]);
                assert!((from[i][j] - id as f32).abs() < 1e-6, "from_acescg[{i}][{j}] = {}", from[i][j]);
            }
        }
        // a neighbour keeps its real matrix
        assert!((InputSpace::LinearRec709.to_acescg()[0][0] - 1.0).abs() > 0.1);
    }

    /// A JPEG whose size its data cannot make (four bytes of its frame header changed) is refused as
    /// damaged: the decoder filled what was missing, so a 159-byte file said 4000 x 4000 and opened as
    /// that (60000 x 60000: 10.8 GB, then 58 GB of floats, for minutes). The file as written opens.
    #[test]
    fn a_damaged_jpeg_size_is_refused() {
        // a 16 x 8 grey JPEG (made with an optimised table, so its data is as small as it gets)
        let hex = "ffd8ffe000104a46494600010100000100010000ffdb0043000302020302020303030304030304050805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffc0000b080008001001011100ffc40014000100000000000000000000000000000000ffc40014100100000000000000000000000000000000ffda0008010100003f000fffd9";
        let good: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
        let d = decode_bytes("jpg", &good).unwrap();
        assert_eq!((d.width, d.height), (16, 8));
        assert_eq!(decode_packed_bytes("jpg", &good).unwrap().map(|p| (p.width, p.height)), Some((16, 8)));
        // the frame header (SOF0): height then width, big-endian, five bytes in
        let mut b = good.clone();
        let sof = b.windows(2).position(|s| s == [0xFF, 0xC0]).unwrap();
        b[sof + 5..sof + 7].copy_from_slice(&4000u16.to_be_bytes());
        b[sof + 7..sof + 9].copy_from_slice(&4000u16.to_be_bytes());
        for r in [decode_bytes("jpg", &b).map(|_| ()), decode_packed_bytes("jpg", &b).map(|_| ())] {
            let e = r.err().expect("refused");
            assert!(e.to_string().contains("damaged"), "{e}");
        }
    }

    #[test]
    fn png_tag_requires_both_chunks_and_no_stronger_declaration() {
        let mut i = png::Info::with_size(1, 1);
        i.gama_chunk = Some(png::ScaledFloat::from_scaled(41667));
        assert_eq!(png_space(&i), None);
        let mut xy = png_rec709_chromaticities();
        xy.green.0 = png::ScaledFloat::from_scaled(21000);
        i.chrm_chunk = Some(xy);
        assert_eq!(png_space(&i), None);
        i.chrm_chunk = Some(png_rec709_chromaticities());
        assert_eq!(png_space(&i), Some(InputSpace::Rec709Video));
        i.gama_chunk = None;
        assert_eq!(png_space(&i), None);
        i.gama_chunk = Some(png::ScaledFloat::from_scaled(45455));
        assert_eq!(png_space(&i), None);
        i.gama_chunk = Some(png::ScaledFloat::from_scaled(41666));
        assert_eq!(png_space(&i), Some(InputSpace::Rec709Video));
        i.srgb = Some(png::SrgbRenderingIntent::Perceptual);
        assert_eq!(png_space(&i), None);
        i.srgb = None;
        i.icc_profile = Some(std::borrow::Cow::Borrowed(b"profile"));
        assert_eq!(png_space(&i), None);
        i.icc_profile = None;
        i.coding_independent_code_points = Some(png::CodingIndependentCodePoints {
            color_primaries: 1,
            transfer_function: 13,
            matrix_coefficients: 0,
            is_video_full_range_image: true,
        });
        assert_eq!(png_space(&i), None);
    }

    #[test]
    fn png_tag_does_not_make_an_impossible_size_a_lazy_read() {
        let mut data = Vec::new();
        {
            let mut e = png::Encoder::new(&mut data, 1, 1);
            e.set_color(png::ColorType::Rgba);
            e.set_depth(png::BitDepth::Sixteen);
            e.set_source_gamma(png::ScaledFloat::from_scaled(41667));
            e.set_source_chromaticities(png_rec709_chromaticities());
            e.write_header().unwrap().write_image_data(&[0; 8]).unwrap();
        }
        let path = std::env::temp_dir().join(format!("png_tag_size_{}.png", std::process::id()));
        std::fs::write(&path, &data).unwrap();
        assert_eq!(header_info(&path), Some((1, 1, Some(InputSpace::Rec709Video))));
        data[16..20].copy_from_slice(&2000u32.to_be_bytes());
        data[20..24].copy_from_slice(&2000u32.to_be_bytes());
        let mut crc = flate2::Crc::new();
        crc.update(&data[12..29]);
        data[29..33].copy_from_slice(&crc.sum().to_be_bytes());
        std::fs::write(&path, &data).unwrap();
        assert_eq!(header_info(&path), None);
        std::fs::remove_file(path).unwrap();
    }

    /// An image made for a display, read in its "Output - ACES" space then shown through that
    /// display's ACES view: the same picture, with configs that have no space of that name.
    #[test]
    fn output_aces_spaces_undo_the_view_of_the_ocio_2_configs() {
        for (config, view) in [
            ("ocio://cg-config-v2.2.0_aces-v1.3_ocio-v2.4", "ACES 1.0 - SDR Video"),
            ("ocio://cg-config-v4.0.0_aces-v2.0_ocio-v2.5", "ACES 2.0 - SDR 100 nits (Rec.709)"),
        ] {
            for space in [InputSpace::OutputAcesRec709, InputSpace::OutputAcesSrgb] {
                let cube = SpaceCube::bake(config, space).unwrap();
                // greys, then colours as pictures have them
                let mut codes: Vec<[f32; 3]> = (0..=40).map(|i| [i as f32 / 40.0; 3]).collect();
                for i in 0..4096usize {
                    let c = [i % 16, (i / 16) % 16, i / 256].map(|k| k as f32 / 15.0);
                    let (lo, hi) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
                    if hi <= 0.95 && lo >= 0.25 * hi {
                        codes.push(c);
                    }
                }
                let mut px: Vec<f32> = codes.iter().flat_map(|c| cube.eval(*c).into_iter().chain([1.0])).collect();
                assert!(px.iter().all(|v| v.is_finite()));
                adam_ocio::apply_display_parallel(config, space.aces_display().unwrap(), view, &mut px).unwrap();
                let off: Vec<f32> =
                    codes.iter().zip(px.chunks(4)).map(|(c, p)| (0..3).map(|k| (p[k] - c[k]).abs()).fold(0.0, f32::max) * 255.0).collect();
                let (mean, most) = (off.iter().sum::<f32>() / off.len() as f32, off.iter().copied().fold(0.0, f32::max));
                println!("{config} {space:?}: {} colours, {mean:.3} of 255 on average, {most:.2} at most", off.len());
                assert!(mean < 0.25 && most < 2.0, "{config} {space:?}: {mean} on average, {most} at most");
            }
        }
        // a config without such a display: said, not guessed
        assert!(adam_ocio::bake_undo_aces_view("ocio://cg-config-v2.2.0_aces-v1.3_ocio-v2.4", "Projector", 5).is_err());
    }

    fn png_2x1() -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut e = png::Encoder::new(&mut out, 2, 1);
            e.set_color(png::ColorType::Rgb);
            e.set_depth(png::BitDepth::Eight);
            e.write_header().unwrap().write_image_data(&[255, 0, 0, 0, 0, 255]).unwrap();
        }
        out
    }

    /// A PNG whose header gives a size its data cannot hold (a million pixels a side in a
    /// file of a few dozen bytes, its checksum right) is refused as damaged: the buffer for
    /// that size (3 TB) was asked for first and stopped the program.
    #[test]
    fn a_png_with_a_size_its_data_cannot_hold_is_refused() {
        let mut png = png_2x1();
        // IHDR's data follows the 8-byte signature, the length and the tag
        png[16..20].copy_from_slice(&1_000_000u32.to_be_bytes());
        png[20..24].copy_from_slice(&1_000_000u32.to_be_bytes());
        let mut crc = flate2::Crc::new();
        crc.update(&png[12..29]);
        png[29..33].copy_from_slice(&crc.sum().to_be_bytes());
        let err = decode_png_packed(&png).err().expect("a million pixels a side from a few bytes");
        assert!(err.to_string().contains("damaged"), "{err}");
        // a real image still opens
        let p = decode_png_packed(&png_2x1()).unwrap();
        assert_eq!((p.width, p.height, p.samples), (2, 1, 3));
    }

    /// A file whose extension lies about its content (a PNG saved as .jpg, a JPEG as .png)
    /// opens from what its bytes say, as it does in other programs.
    #[test]
    fn an_image_opens_whatever_its_extension_says() {
        let png = png_2x1();
        assert_eq!(real_ext("jpg", &png), "png");
        assert_eq!(real_ext("png", &[0xFF, 0xD8, 0xFF, 0xE0, 0, 16, b'J', b'F']), "jpg");
        assert_eq!(real_ext("exr", &png), "exr", "not an image extension: left alone");
        assert_eq!(real_ext("png", b"garbage!"), "png", "unknown bytes: the extension");
        assert_eq!(real_ext("psb", b"8BPS\0\x02"), "psd", "a PSB reads with the PSD decoder");
        let d = decode_bytes("jpg", &png).unwrap();
        assert_eq!((d.width, d.height), (2, 1));
        let pk = decode_packed_bytes("jpeg", &png).unwrap().expect("packed");
        assert_eq!((pk.width, pk.height), (2, 1));
        let dir = std::env::temp_dir().join(format!("adam_sniff_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("named_wrong.jpg");
        std::fs::write(&f, &png).unwrap();
        assert_eq!(header_info(&f).map(|(w, h, _)| (w, h)), Some((2, 1)));
        assert_eq!(file_bits(&f).as_deref(), Some("8 bits"));
        assert_eq!(decode_packed(&f).unwrap().map(|p| p.width), Some(2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A TIFF whose sizes ask for more than its data can hold (one byte of its width changed) is
    /// refused as damaged: the library was let allocate whatever the header said (115 GB for the
    /// file the fuzzing changed) and the program stopped. A flat image deflated many times still opens.
    #[test]
    fn a_damaged_tiff_size_is_an_error_not_a_crash() {
        let encode = |w: u32, h: u32, deflate: bool| -> Vec<u8> {
            let mut out = std::io::Cursor::new(Vec::new());
            {
                let mut enc = tiff::encoder::TiffEncoder::new(&mut out).unwrap();
                if deflate {
                    enc = enc.with_compression(tiff::encoder::Compression::Deflate(tiff::encoder::DeflateLevel::Best));
                }
                let px = vec![40u8; (w * h * 3) as usize];
                enc.write_image::<tiff::encoder::colortype::RGB8>(w, h, &px).unwrap();
            }
            out.into_inner()
        };
        let mut b = encode(17, 9, false);
        // the width entry of the first directory (tag 256), made 0xFF000011 wide
        let ifd = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let n = u16::from_le_bytes([b[ifd], b[ifd + 1]]) as usize;
        let e = (0..n).map(|k| ifd + 2 + 12 * k).find(|&e| u16::from_le_bytes([b[e], b[e + 1]]) == 256).unwrap();
        b[e + 2..e + 4].copy_from_slice(&4u16.to_le_bytes());
        b[e + 4..e + 8].copy_from_slice(&1u32.to_le_bytes());
        b[e + 8..e + 12].copy_from_slice(&0xFF00_0011u32.to_le_bytes());
        let err = decode_bytes("tif", &b).err().expect("refused");
        assert!(err.to_string().contains("damaged"), "{err}");
        // opened as a Read: its header does not give that size, the file is refused (a render asked
        // for 616 GB for the whole image before reading it)
        let dir = std::env::temp_dir().join(format!("adam_damaged_tiff_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("damaged.tif");
        std::fs::write(&f, &b).unwrap();
        assert_eq!(header_info(&f), None);
        let err = crate::Source::open_image(&f, None).err().expect("refused");
        assert!(format!("{err:#}").contains("damaged"), "{err:#}");
        let _ = std::fs::remove_dir_all(&dir);
        // accepted: the file as written, and a flat 3000 x 3000 image deflated many times
        assert_eq!(decode_bytes("tif", &encode(17, 9, false)).map(|d| (d.width, d.height)).unwrap(), (17, 9));
        let flat = encode(3000, 3000, true);
        assert!(flat.len() * 100 < 3000 * 3000 * 3, "{} bytes", flat.len());
        let d = decode_bytes("tif", &flat).unwrap();
        assert_eq!((d.width, d.height, d.rgba[4 * 4_500_000]), (3000, 3000, 40.0 / 255.0));
    }

    #[test]
    fn courbes_arri() {
        // 18 % middle grey: 0.391007 in LogC3 EI 800, 0.278396 in LogC4 (ARRI values)
        assert!((logc3_to_linear(0.391007) - 0.18).abs() < 1e-5);
        assert!((logc4_to_linear(0.278396) - 0.18).abs() < 1e-5);
        // S-Log3: 18 % grey at code 420 / 1023, black (0 %) at code 95 / 1023
        assert!((slog3_to_linear(420.0 / 1023.0) - 0.18).abs() < 1e-5);
        assert!(slog3_to_linear(95.0 / 1023.0).abs() < 1e-6);
        assert!((slog3_to_linear(171.2102946929 / 1023.0) - 0.01125).abs() < 1e-5);
        // continuity at the joins
        assert!((logc3_to_linear(5.367655 * 0.010591 + 0.092809) - 0.010591).abs() < 1e-5);
        assert!(logc4_to_linear(0.0).abs() < 1e-6 || logc4_to_linear(0.0) < 0.0);
        // curve table: relative deviation from the formula (above black)
        for space in InputSpace::ALL {
            let lut = TransferLut::get(space);
            let mut worst = 0f64;
            for k in 0..200_000 {
                let x = k as f32 / 200_000.0;
                let (a, b) = (lut.eval(x) as f64, space.decode_value(x) as f64);
                worst = worst.max((a - b).abs() / b.abs().max(1e-3));
            }
            assert!(worst < 1e-5, "{space:?}: difference {worst:e}");
        }
    }

    /// A 2 x 2 RGB TIFF, 8 bits, not compressed: `planar` keeps each channel in a strip of its own.
    fn tiny_tiff(planar: bool) -> Vec<u8> {
        // pixels: red, green / blue, white
        let px: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]];
        let data: Vec<u8> = if planar { (0..3).flat_map(|c| px.iter().map(move |p| p[c])).collect() } else { px.iter().flatten().copied().collect() };
        let strips: Vec<(u32, u32)> = if planar { (0..3).map(|c| (8 + 4 * c, 4)).collect() } else { vec![(8, 12)] };
        let mut f = vec![b'I', b'I', 42, 0];
        let extra_at = 8 + data.len() as u32; // bits per sample, then the strips' offsets and sizes when there are three
        let ifd_at = extra_at + 6 + if planar { 24 } else { 0 };
        f.extend(ifd_at.to_le_bytes());
        f.extend(&data);
        for _ in 0..3 {
            f.extend(8u16.to_le_bytes());
        }
        if planar {
            for (o, _) in &strips {
                f.extend(o.to_le_bytes());
            }
            for (_, l) in &strips {
                f.extend(l.to_le_bytes());
            }
        }
        let n = strips.len() as u32;
        let (offsets, counts) = if planar { (extra_at + 6, extra_at + 18) } else { (strips[0].0, strips[0].1) };
        // tag, type (3 short, 4 long), count, value or offset; in the order of their tags
        let tags: [(u16, u16, u32, u32); 10] = [
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 3, extra_at),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, n, offsets),
            (277, 3, 1, 3),
            (278, 4, 1, 2),
            (279, 4, n, counts),
            (284, 3, 1, if planar { 2 } else { 1 }),
        ];
        f.extend((tags.len() as u16).to_le_bytes());
        for (tag, ty, count, v) in tags {
            f.extend(tag.to_le_bytes());
            f.extend(ty.to_le_bytes());
            f.extend(count.to_le_bytes());
            f.extend(v.to_le_bytes());
        }
        f.extend(0u32.to_le_bytes());
        f
    }

    /// A 2 x 2 RGBA TIFF at 16 bits (alpha as ExtraSamples), pixel by pixel or per channel.
    fn rgba16_tiff(planar: bool) -> Vec<u8> {
        // red, green at half alpha / blue, white transparent
        let px: [[u16; 4]; 4] = [[65535, 0, 0, 65535], [0, 65535, 0, 32768], [0, 0, 65535, 65535], [65535, 65535, 65535, 0]];
        let samples: Vec<u16> = if planar { (0..4).flat_map(|c| px.iter().map(move |p| p[c])).collect() } else { px.iter().flatten().copied().collect() };
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let strips: Vec<(u32, u32)> = if planar { (0..4).map(|c| (8 + 8 * c, 8)).collect() } else { vec![(8, 32)] };
        let mut f = vec![b'I', b'I', 42, 0];
        let extra_at = 8 + data.len() as u32; // bits per sample, then the strips' offsets and sizes when there are four
        let ifd_at = extra_at + 8 + if planar { 32 } else { 0 };
        f.extend(ifd_at.to_le_bytes());
        f.extend(&data);
        for _ in 0..4 {
            f.extend(16u16.to_le_bytes());
        }
        if planar {
            for (o, _) in &strips {
                f.extend(o.to_le_bytes());
            }
            for (_, l) in &strips {
                f.extend(l.to_le_bytes());
            }
        }
        let n = strips.len() as u32;
        let (offsets, counts) = if planar { (extra_at + 8, extra_at + 24) } else { (strips[0].0, strips[0].1) };
        let tags: [(u16, u16, u32, u32); 11] = [
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 4, extra_at),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, n, offsets),
            (277, 3, 1, 4),
            (278, 4, 1, 2),
            (279, 4, n, counts),
            (284, 3, 1, if planar { 2 } else { 1 }),
            (338, 3, 1, 2),
        ];
        f.extend((tags.len() as u16).to_le_bytes());
        for (tag, ty, count, v) in tags {
            f.extend(tag.to_le_bytes());
            f.extend(ty.to_le_bytes());
            f.extend(count.to_le_bytes());
            f.extend(v.to_le_bytes());
        }
        f.extend(0u32.to_le_bytes());
        f
    }

    /// 16 bits with an alpha channel, per channel: the same picture as pixel by pixel, alpha kept.
    #[test]
    fn a_16_bit_rgba_tiff_saved_per_channel_keeps_its_alpha() {
        let (a, b) = (decode_tiff(&rgba16_tiff(false)).unwrap(), decode_tiff(&rgba16_tiff(true)).unwrap());
        assert_eq!((b.width, b.height), (2, 2));
        assert_eq!(a.rgba, b.rgba);
        let alpha: Vec<f32> = b.rgba.chunks(4).map(|p| (p[3] * 100.0).round() / 100.0).collect();
        assert_eq!(alpha, [1.0, 0.5, 1.0, 0.0]);
    }

    /// A 10 x 2 grey TIFF of `bits` bits a pixel, rows `rows` packed from the high bits (each row
    /// whole bytes), 0 black (`white_is_zero`: 0 white).
    fn packed_grey_tiff(bits: u16, rows: [&[u8]; 2], white_is_zero: bool) -> Vec<u8> {
        let data: Vec<u8> = rows.concat();
        let mut f = vec![b'I', b'I', 42, 0];
        let ifd_at = 8 + data.len() as u32;
        f.extend(ifd_at.to_le_bytes());
        f.extend(&data);
        // tag, type (3 short, 4 long), count, value; in the order of their tags
        let tags: [(u16, u16, u32, u32); 9] = [
            (256, 4, 1, 10),
            (257, 4, 1, 2),
            (258, 3, 1, bits as u32),
            (259, 3, 1, 1),
            (262, 3, 1, if white_is_zero { 0 } else { 1 }),
            (273, 4, 1, 8),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, data.len() as u32),
        ];
        f.extend((tags.len() as u16).to_le_bytes());
        for (tag, ty, count, v) in tags {
            f.extend(tag.to_le_bytes());
            f.extend(ty.to_le_bytes());
            f.extend(count.to_le_bytes());
            f.extend(v.to_le_bytes());
        }
        f.extend(0u32.to_le_bytes());
        f
    }

    /// Grey of 1, 2 and 4 bits (a bilevel mask): the library gives the rows packed, and the image
    /// was refused (too few values); each pixel is unpacked from its bits, a row starting on a new
    /// byte.
    #[test]
    fn tiff_grey_of_fewer_than_8_bits() {
        let grey = |d: &Decoded| d.rgba.chunks(4).map(|p| p[0]).collect::<Vec<f32>>();
        // 1 bit: 1011001110 / 0100110001 (each row 2 bytes, the last 6 bits padding)
        let one = packed_grey_tiff(1, [&[0b1011_0011, 0b1000_0000], &[0b0100_1100, 0b0100_0000]], false);
        let d = decode_tiff(&one).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((d.width, d.height, d.has_alpha), (10, 2, false));
        let bits = [1., 0., 1., 1., 0., 0., 1., 1., 1., 0., 0., 1., 0., 0., 1., 1., 0., 0., 0., 1.];
        assert_eq!(grey(&d), bits);
        assert!(d.rgba.chunks(4).all(|p| p[0] == p[1] && p[1] == p[2] && p[3] == 1.0));
        // 0 white: the same bits the other way
        let d = decode_tiff(&packed_grey_tiff(1, [&[0b1011_0011, 0b1000_0000], &[0b0100_1100, 0b0100_0000]], true)).unwrap();
        assert_eq!(grey(&d), bits.map(|v| 1.0 - v));
        // 2 and 4 bits: 0..3 and 0..15 over 0..1
        let d = decode_tiff(&packed_grey_tiff(2, [&[0b0001_1011, 0b1110_0100, 0b1100_0000], &[0; 3]], false)).unwrap();
        assert_eq!(grey(&d)[..10], [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0, 1.0, 0.0]);
        let d = decode_tiff(&packed_grey_tiff(4, [&[0x0F, 0x50, 0xA3, 0x00, 0xF0], &[0xFF; 5]], false)).unwrap();
        assert_eq!(grey(&d)[..10], [0.0, 1.0, 1.0 / 3.0, 0.0, 2.0 / 3.0, 0.2, 0.0, 0.0, 1.0, 0.0]);
        assert!(grey(&d)[10..].iter().all(|&v| v == 1.0));
    }

    /// A TIFF saved per channel opens as the same picture as one saved pixel by pixel (it stopped the program).
    #[test]
    fn a_tiff_saved_per_channel_reads_as_one_saved_per_pixel() {
        let (a, b) = (decode_tiff(&tiny_tiff(false)).unwrap(), decode_tiff(&tiny_tiff(true)).unwrap());
        assert_eq!((a.width, a.height, b.width, b.height), (2, 2, 2, 2));
        assert_eq!(a.rgba, [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(a.rgba, b.rgba);
    }

    /// A 2 x 1 TIFF of colour type `C` with one band more, of kind `extra`, samples `data`.
    fn tiff_with_a_band_more<C: tiff::encoder::colortype::ColorType>(extra: tiff::tags::ExtraSamples, data: &[C::Inner]) -> Vec<u8>
    where
        [C::Inner]: tiff::encoder::TiffValue,
    {
        let mut out = std::io::Cursor::new(Vec::new());
        {
            let mut enc = tiff::encoder::TiffEncoder::new(&mut out).unwrap();
            let mut img = enc.new_image::<C>(2, 1).unwrap();
            img.extra_samples(&[extra]).unwrap();
            img.write_data(data).unwrap();
        }
        out.into_inner()
    }

    /// Grey with alpha, in 8 and 16 bits: the library gives it as two bands, not as grey and
    /// alpha (it was refused: "unsupported color type"); a second band the file does not call
    /// alpha is not shown; RGB with such a band as before.
    #[test]
    fn tiff_grey_with_alpha_and_a_band_more() {
        use tiff::encoder::colortype::{Gray16, Gray8, RGB8};
        use tiff::tags::ExtraSamples::{UnassociatedAlpha, Unspecified};
        let v = |x: u8| x as f32 / 255.0;
        let d = decode_tiff(&tiff_with_a_band_more::<Gray8>(UnassociatedAlpha, &[51, 255, 204, 128])).unwrap_or_else(|e| panic!("{e}"));
        assert!(d.has_alpha);
        assert_eq!(d.rgba, [v(51), v(51), v(51), 1.0, v(204), v(204), v(204), v(128)]);
        let d = decode_tiff(&tiff_with_a_band_more::<Gray16>(UnassociatedAlpha, &[13107, 65535, 52428, 0])).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(d.rgba, [0.2, 0.2, 0.2, 1.0, 0.8, 0.8, 0.8, 0.0]);
        let d = decode_tiff(&tiff_with_a_band_more::<Gray8>(Unspecified, &[51, 7, 204, 9])).unwrap_or_else(|e| panic!("{e}"));
        assert!(!d.has_alpha);
        assert_eq!(d.rgba, [v(51), v(51), v(51), 1.0, v(204), v(204), v(204), 1.0]);
        let d = decode_tiff(&tiff_with_a_band_more::<RGB8>(Unspecified, &[255, 0, 0, 7, 0, 255, 0, 9])).unwrap_or_else(|e| panic!("{e}"));
        assert!(!d.has_alpha);
        assert_eq!(d.rgba, [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    }

    /// A TIFF whose alpha is said to be premultiplied (ExtraSamples 1, as some compositing programs write it) reads as
    /// straight colour, which the Read premultiplies once: it was premultiplied a second time
    /// (half-transparent edges came out too dark). Straight alpha (ExtraSamples 2) as before.
    #[test]
    fn a_tiff_with_premultiplied_alpha_is_premultiplied_once() {
        use tiff::encoder::colortype::{RGB16, RGB8};
        use tiff::tags::ExtraSamples::{AssociatedAlpha, UnassociatedAlpha};
        // red at half alpha, premultiplied (128, 0, 0, 128); a transparent pixel (0, 0, 0, 0)
        let d = decode_tiff(&tiff_with_a_band_more::<RGB8>(AssociatedAlpha, &[128, 0, 0, 128, 0, 0, 0, 0])).unwrap_or_else(|e| panic!("{e}"));
        assert!(d.has_alpha);
        assert_eq!(d.rgba, [1.0, 0.0, 0.0, 128.0 / 255.0, 0.0, 0.0, 0.0, 0.0]);
        let d = decode_tiff(&tiff_with_a_band_more::<RGB16>(AssociatedAlpha, &[13107, 0, 26214, 32768, 0, 0, 0, 65535])).unwrap_or_else(|e| panic!("{e}"));
        let a = 32768.0 / 65535.0;
        assert_eq!(d.rgba, [(13107.0 / 65535.0) / a, 0.0, (26214.0 / 65535.0) / a, a, 0.0, 0.0, 0.0, 1.0]);
        let d = decode_tiff(&tiff_with_a_band_more::<RGB8>(UnassociatedAlpha, &[255, 0, 0, 128, 0, 0, 0, 0])).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(d.rgba, [1.0, 0.0, 0.0, 128.0 / 255.0, 0.0, 0.0, 0.0, 0.0]);
    }
}
