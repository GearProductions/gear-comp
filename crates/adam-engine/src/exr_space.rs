//! The colour space of an EXR, as its header tells it, and what a Read does with it.
//!
//! An EXR may name its colour space in a text attribute, give its primaries (`chromaticities`),
//! both, or neither. A Read made now goes by it (`exr_space` = `auto`); a Read of a scene made
//! before this setting existed has none, and its pixels stay as they are in the file. A space
//! chosen by the user comes before the file's. Only the colour layers are converted, to ACEScg:
//! never depth, normals, Cryptomatte or other data.

use crate::format_plugins::{Primaries, AP0, AP1, AWG4, D65, IDENTITY, P3_D65, REC2020, REC709};
use crate::{CryptoManifest, LayerDesc, Source, RGBA, RGBA_F32};

/// The setting of a Read that goes by the file's tag.
pub const AUTO: &str = "auto";

/// The linear spaces a Read can be told its EXR is in: (setting, name shown).
pub const SPACES: [(&str, &str); 6] = [
    ("acescg", "ACEScg"),
    ("aces2065-1", "ACES2065-1"),
    ("lin_rec709", "Linear Rec.709 (sRGB)"),
    ("lin_p3d65", "Linear P3-D65"),
    ("lin_rec2020", "Linear Rec.2020"),
    ("lin_awg4", "Linear ARRI Wide Gamut 4"),
];

fn primaries(id: &str) -> Option<&'static Primaries> {
    Some(match id {
        "acescg" => &AP1,
        "aces2065-1" => &AP0,
        "lin_rec709" => &REC709,
        "lin_p3d65" => &P3_D65,
        "lin_rec2020" => &REC2020,
        "lin_awg4" => &AWG4,
        _ => return None,
    })
}

/// The linear space a name means without any doubt: the setting's own names, the interchange
/// ids and the usual names of the ACES configs. “linear” or “scene_linear” alone say nothing of
/// the primaries, so they are not in it.
pub fn known(name: &str) -> Option<&'static str> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "acescg" | "lin_ap1_scene" | "lin_ap1" | "aces - acescg" => "acescg",
        "aces2065-1" | "aces2065_1" | "lin_ap0_scene" | "lin_ap0" | "aces - aces2065-1" => "aces2065-1",
        "lin_rec709"
        | "lin_rec709_scene"
        | "lin_srgb"
        | "linear rec.709 (srgb)"
        | "linear srgb"
        | "utility - linear - srgb"
        | "utility - linear - rec.709" => "lin_rec709",
        "lin_p3d65" | "lin_p3d65_scene" | "linear p3-d65" | "utility - linear - p3-d65" => "lin_p3d65",
        "lin_rec2020" | "lin_rec2020_scene" | "linear rec.2020" | "utility - linear - rec.2020" => "lin_rec2020",
        "lin_awg4" | "lin_awg4_scene" | "lin_arri_wide_gamut_4" | "linear arri wide gamut 4" => "lin_awg4",
        _ => return None,
    })
}

/// The name shown for a space of `SPACES`.
pub fn label(id: &str) -> &str {
    SPACES.iter().find(|(s, _)| *s == id).map_or(id, |(_, l)| l)
}

/// What an EXR's header says of its colours.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExrTag {
    /// The colour space it names (empty: none).
    pub name: String,
    /// The name is of a file Gear Comp wrote. No Write names a space of its own: until this
    /// setting came they copied the name of the EXR read, whatever the scene did to its pixels.
    pub copied: bool,
    /// `chromaticities`: red, green, blue, white (x, y each).
    pub chromaticities: Option<[f32; 8]>,
}

/// The attributes that name a colour space, the standard one first.
const NAMES: [&str; 3] = ["colorinteropid", "oiio:colorspace", "colorspace"];

/// The interchange id of a part that holds no colour.
const DATA: &str = "data";

/// The attribute every EXR of a Write has; the second one is of the files written before the
/// program took its name, which still need their colours read right.
const WRITTEN_HERE: [&str; 2] = ["gear-comp/version", "adam/version"];

impl ExrTag {
    /// What the header of one part says.
    fn of_part(p: &adam_exr::PartInfo) -> ExrTag {
        let named = |want: &str| {
            p.text_attributes.iter().find(|(k, v)| k.eq_ignore_ascii_case(want) && !v.trim().is_empty() && !v.trim().eq_ignore_ascii_case("unknown"))
        };
        let name = NAMES.iter().find_map(|n| named(n)).map(|(_, v)| v.trim().to_string()).unwrap_or_default();
        let copied = !name.is_empty() && p.text_attributes.iter().any(|(k, _)| WRITTEN_HERE.contains(&k.as_str()));
        ExrTag { name, copied, chromaticities: p.chromaticities }
    }

    /// The tag of each part of a file: its own; what it does not say, as the first part that says
    /// it (some writers tag the first part alone). A part that is data says nothing of the others.
    pub fn of_parts(parts: &[adam_exr::PartInfo]) -> Vec<Option<ExrTag>> {
        let own: Vec<ExrTag> = parts.iter().map(ExrTag::of_part).collect();
        let named = own.iter().find(|t| !t.name.is_empty() && !t.name.eq_ignore_ascii_case(DATA)).cloned().unwrap_or_default();
        let chromaticities = own.iter().find_map(|t| t.chromaticities);
        own.into_iter()
            .map(|t| {
                let chromaticities = t.chromaticities.or(chromaticities);
                ExrTag { chromaticities, ..if t.name.is_empty() { named.clone() } else { t } }
            })
            .map(|t| (t != ExrTag::default()).then_some(t))
            .collect()
    }

    /// Does it name another space than its pixels, which a Write made ACEScg, are in?
    fn of_its_source(&self) -> bool {
        self.copied && known(&self.name) != Some("acescg")
    }

    /// The tag in words, for the panel.
    pub fn text(&self) -> String {
        match (self.name.as_str(), &self.chromaticities) {
            ("", Some(c)) => from_chromaticities(c).map_or_else(|| "chromaticities".into(), |(l, _)| l),
            (n, _) => n.to_string(),
        }
    }
}

type Matrix = [[f32; 3]; 3];

/// Primaries → (name shown, matrix to ACEScg). Known primaries are recognised within the
/// rounding writers give them, and then converted with the exact ones.
fn from_chromaticities(c: &[f32; 8]) -> Option<(String, Matrix)> {
    let v: [f64; 8] = c.map(f64::from);
    let near = |p: &Primaries| [p.red, p.green, p.blue, p.white].concat().iter().zip(&v).all(|(a, b)| (a - b).abs() < 6e-4);
    if let Some((id, name)) = SPACES.iter().find(|(id, _)| primaries(id).is_some_and(near)) {
        return Some((name.to_string(), matrix(id)));
    }
    let p = Primaries { red: [v[0], v[1]], green: [v[2], v[3]], blue: [v[4], v[5]], white: [v[6], v[7]] };
    // the triangle must have an area and the white a luminance
    let area = (v[2] - v[0]) * (v[5] - v[1]) - (v[4] - v[0]) * (v[3] - v[1]);
    if v.iter().any(|x| !x.is_finite()) || area.abs() < 1e-3 || [v[1], v[3], v[5]].iter().any(|y| y.abs() < 1e-6) || v[7] < 1e-3 {
        return None;
    }
    let m = p.to_acescg();
    let white = if (v[6] - D65[0]).abs() < 6e-4 && (v[7] - D65[1]).abs() < 6e-4 { ", D65" } else { "" };
    m.iter().flatten().all(|x| x.is_finite()).then(|| (format!("primaries of the file{white}"), m))
}

fn matrix(id: &str) -> Matrix {
    match primaries(id) {
        Some(p) if id != "acescg" => p.to_acescg(),
        _ => IDENTITY,
    }
}

/// Why a Read takes its EXR in the space it does.
#[derive(Clone, Debug, PartialEq)]
pub enum Why {
    /// Chosen in the Read.
    Chosen,
    /// Named by the file.
    Name,
    /// The file's chromaticities.
    Chromaticities,
    /// The file has no tag: taken as ACEScg.
    NoTag,
    /// The Read has no such setting (a scene made before it): the file has a tag, not used.
    NotUsed(String),
    /// The file names a space that is not linear, or that is not known: not converted.
    Unknown(String),
    /// Gear Comp wrote the file, and the space it names is that of the EXR it was made from:
    /// taken as ACEScg.
    Copied(String),
    /// The file's chromaticities do not make a colour space: not converted.
    BadChromaticities,
}

/// The space a Read takes its EXR in.
#[derive(Clone, Debug, PartialEq)]
pub struct Taken {
    /// Its name (ACEScg when nothing is converted).
    pub space: String,
    pub why: Why,
    /// To ACEScg; None: the pixels stay as they are in the file, to the bit.
    pub matrix: Option<Matrix>,
}

/// What a Read whose setting is `choice` does with a file tagged `tag`.
pub fn taken(choice: &str, tag: Option<&ExrTag>) -> Taken {
    let as_is = |why| Taken { space: "ACEScg".into(), why, matrix: None };
    let to = |space: String, m: Matrix, why| Taken { space, why, matrix: (m != IDENTITY).then_some(m) };
    if choice.is_empty() {
        return as_is(match tag {
            None => Why::NoTag,
            Some(t) if t.of_its_source() => Why::Copied(t.name.clone()),
            Some(t) => Why::NotUsed(t.text()),
        });
    }
    if choice != AUTO {
        return match known(choice) {
            Some(id) => to(label(id).into(), matrix(id), Why::Chosen),
            None => as_is(Why::Unknown(choice.into())),
        };
    }
    let Some(tag) = tag else { return as_is(Why::NoTag) };
    if tag.of_its_source() {
        return as_is(Why::Copied(tag.name.clone()));
    }
    if let Some(id) = known(&tag.name) {
        return to(label(id).into(), matrix(id), Why::Name);
    }
    // “linear” alone: the primaries say the rest, when the file gives them
    let open = matches!(tag.name.to_ascii_lowercase().as_str(), "" | "linear" | "scene_linear");
    match (&tag.chromaticities, open) {
        (Some(c), true) => from_chromaticities(c).map_or_else(|| as_is(Why::BadChromaticities), |(l, m)| to(l, m, Why::Chromaticities)),
        _ => as_is(Why::Unknown(tag.name.clone())),
    }
}

/// Does this text attribute name a colour space? A Write leaves it out of what it copies from
/// the file read: its own pixels are in the space of the scene.
pub fn names_a_space(attribute: &str) -> bool {
    NAMES.iter().any(|n| attribute.eq_ignore_ascii_case(n))
}

/// The layers of an EXR that are images, each with the tag of its part (`tags`: layer by layer).
/// A layer whose part says it is data is none, but for the main image, which the user may know
/// better.
pub(crate) fn colour_layers(layers: &[LayerDesc], crypto: &[CryptoManifest], tags: &[Option<ExrTag>]) -> Vec<(String, Option<ExrTag>)> {
    let data = |t: &Option<ExrTag>| t.as_ref().is_some_and(|t| t.name.eq_ignore_ascii_case(DATA));
    layers
        .iter()
        .zip(tags)
        .filter(|(l, t)| is_colour(l) && (l.name == RGBA || !data(t)) && !crate::is_crypto_layer(&l.name, layers, crypto))
        .map(|(l, t)| (l.name.clone(), t.clone()))
        .collect()
}

/// Red, green and blue, and not a name that tells data (`rgba_f32`, the image kept in 32-bit for
/// maps and other data, is one).
fn is_colour(l: &LayerDesc) -> bool {
    if l.name == RGBA_F32 || !l.channels.iter().take(3).map(String::as_str).eq(["R", "G", "B"]) {
        return false;
    }
    if l.name == RGBA {
        return true;
    }
    // normals and positions by their letter: N, Ng, N_world, Pcam…
    let own = l.name.rsplit('.').next().unwrap_or(&l.name);
    let letter = own.strip_prefix(['N', 'P']).map(|r| r.trim_start_matches('_').to_ascii_lowercase());
    if letter.is_some_and(|r| ["", "g", "s", "cam", "camera", "world", "object", "obj", "ref", "eye", "view", "tangent"].contains(&r.as_str())) {
        return false;
    }
    let n = l.name.to_ascii_lowercase();
    let leaf = n.rsplit('.').next().unwrap_or(&n);
    const PASSES: [&str; 9] = ["tangent", "rest", "bary", "stmap", "distort", "worldn", "worldp", "world_n", "world_p"];
    if PASSES.iter().any(|p| leaf.contains(p)) {
        return false;
    }
    // (an albedo is no light, but it is a colour)
    leaf.contains("albedo") || !(crate::lightmix::is_utility(&l.name) || crate::lightmix::is_utility(leaf))
}

impl Source {
    /// The matrix to ACEScg for layer `layer` read with the setting `choice`; None: as it is.
    pub fn exr_matrix(&self, choice: &str, layer: &str) -> Option<Matrix> {
        if choice.is_empty() {
            return None;
        }
        let (_, tag) = self.exr_colour.iter().find(|(l, _)| l == layer)?;
        taken(choice, tag.as_ref()).matrix
    }

    /// What the header says of the main image (without one: of the first colour layer).
    pub fn exr_tag(&self) -> Option<&ExrTag> {
        self.exr_colour.iter().find(|(l, _)| l == RGBA).or(self.exr_colour.first()).and_then(|(_, t)| t.as_ref())
    }

    /// Does a colour layer go to ACEScg by its part's tag in another way than the main image?
    pub fn exr_parts_differ(&self) -> bool {
        let main = taken(AUTO, self.exr_tag()).matrix;
        self.exr_colour.iter().any(|(_, t)| taken(AUTO, t.as_ref()).matrix != main)
    }

    /// What of the file's tags is not converted, in words, each once.
    pub(crate) fn exr_told(&self, choice: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        if choice.is_empty() {
            return out;
        }
        for (_, t) in &self.exr_colour {
            let text = match taken(choice, t.as_ref()).why {
                Why::Unknown(name) => format!("colour space “{name}” is not converted (not linear, or not known): the pixels are taken as ACEScg"),
                Why::Copied(name) => format!("written by Gear Comp with the colour space name of its source, “{name}”: the pixels are taken as ACEScg (if they were passed through unconverted, choose the file's space)"),
                Why::BadChromaticities => "the file's chromaticities do not make a colour space: the pixels are taken as ACEScg".to_string(),
                _ => continue,
            };
            if !out.contains(&text) {
                out.push(text);
            }
        }
        out
    }

    /// An EXR file (or one frame of an EXR sequence)?
    pub fn is_exr(&self) -> bool {
        matches!(self.kind, crate::SourceKind::Exr { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tag(name: &str, c: Option<[f32; 8]>) -> ExrTag {
        ExrTag { name: name.into(), copied: false, chromaticities: c }
    }

    const C709: [f32; 8] = [0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290];

    /// The published linear Rec.709 → ACEScg matrix (Bradford).
    const M709: Matrix = [[0.613_097, 0.339_523, 0.047_379], [0.070_194, 0.916_354, 0.013_452], [0.020_616, 0.109_570, 0.869_815]];

    fn close(a: &Matrix, b: &Matrix) -> bool {
        a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| (x - y).abs() < 2e-5)
    }

    #[test]
    fn a_read_without_the_setting_changes_nothing() {
        let t = tag("lin_rec709_scene", Some(C709));
        let r = taken("", Some(&t));
        assert_eq!((r.matrix, r.why), (None, Why::NotUsed("lin_rec709_scene".into())));
    }

    #[test]
    fn the_name_then_the_chromaticities() {
        let r = taken(AUTO, Some(&tag("", Some(C709))));
        assert_eq!((r.space.as_str(), &r.why), ("Linear Rec.709 (sRGB)", &Why::Chromaticities));
        assert!(close(&r.matrix.unwrap(), &M709), "{:?}", r.matrix);
        // a known name comes first
        let r = taken(AUTO, Some(&tag("ACEScg", Some(C709))));
        assert_eq!((r.matrix, r.why), (None, Why::Name));
        // “linear” leaves it to the primaries, and says nothing without them
        assert_eq!(taken(AUTO, Some(&tag("Linear", Some(C709)))).why, Why::Chromaticities);
        assert_eq!(taken(AUTO, Some(&tag("Linear", None))).why, Why::Unknown("Linear".into()));
        // the user's choice before both
        let r = taken("acescg", Some(&tag("lin_rec709_scene", Some(C709))));
        assert_eq!((r.matrix, r.why), (None, Why::Chosen));
    }

    #[test]
    fn what_is_not_known_is_told_and_left_as_it_is() {
        for n in ["srgb_texture", "ARRI LogC4", "my show space"] {
            let r = taken(AUTO, Some(&tag(n, Some(C709))));
            assert_eq!((r.matrix, r.why), (None, Why::Unknown(n.into())));
        }
        let flat = [0.0; 8];
        assert_eq!(taken(AUTO, Some(&tag("", Some(flat)))).why, Why::BadChromaticities);
        assert_eq!(taken(AUTO, None).why, Why::NoTag);
    }

    /// The name in a file Gear Comp wrote is of the EXR it was made from: not gone by, unless it
    /// says what the pixels are anyway. The user's choice still comes first.
    #[test]
    fn a_name_copied_by_a_write_is_not_gone_by() {
        let copied = |name: &str, c| ExrTag { copied: true, ..tag(name, c) };
        for n in ["lin_rec709_scene", "srgb_texture", "Linear"] {
            for choice in [AUTO, ""] {
                let r = taken(choice, Some(&copied(n, Some(C709))));
                assert_eq!((r.space.as_str(), r.matrix, r.why), ("ACEScg", None, Why::Copied(n.into())));
            }
        }
        let t = copied("lin_rec709_scene", None);
        let r = taken("lin_rec709", Some(&t));
        assert!(r.why == Why::Chosen && close(&r.matrix.unwrap(), &M709));
        let r = taken(AUTO, Some(&copied("lin_ap1_scene", None)));
        assert_eq!((r.matrix, r.why), (None, Why::Name));
    }

    /// ACEScg primaries as a writer rounds them: the pixels are not touched at all.
    #[test]
    fn rounded_acescg_is_acescg() {
        let c = [0.713, 0.293, 0.165, 0.83, 0.128, 0.044, 0.3217, 0.3377];
        assert_eq!(taken(AUTO, Some(&tag("", Some(c)))).matrix, None);
    }

    /// Every space keeps white white, unknown primaries included.
    #[test]
    fn white_stays_white() {
        let odd = [0.66, 0.32, 0.25, 0.65, 0.14, 0.05, 0.3127, 0.3290];
        let ms = SPACES.iter().map(|(id, _)| matrix(id)).chain([taken(AUTO, Some(&tag("", Some(odd)))).matrix.unwrap()]);
        for m in ms {
            for r in m {
                assert!((r.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{m:?}");
            }
        }
        assert!(SPACES.iter().all(|(id, l)| known(id) == Some(*id) && known(l) == Some(*id)));
    }

    #[test]
    fn colour_layers_only() {
        let l = |n: &str, c: &[&str]| LayerDesc { name: n.into(), channels: c.iter().map(|x| x.to_string()).collect(), float: true };
        let rgb = ["R", "G", "B"];
        for n in [RGBA, "diffuse_direct", "albedo", "emission", "Painting", "Neon", "ViewLayer.Combined", "lg_key"] {
            assert!(is_colour(&l(n, &rgb)), "{n}");
        }
        for n in [
            "N",
            "P",
            "normal",
            "depth",
            "crypto_object00",
            "motionvector",
            "ViewLayer.Normal",
            "beauty.N",
            "stmap",
            "uv",
            "N_world",
            "Pcam",
            "Ng",
            "worldN",
            RGBA_F32,
        ] {
            assert!(!is_colour(&l(n, &rgb)), "{n}");
        }
        assert!(!is_colour(&l("diffuse", &["X", "Y", "Z"])) && !is_colour(&l("depth", &["Z"])));
        // a Cryptomatte by its ranks, whatever its name
        let rgba = ["R", "G", "B", "A"];
        let all = [l("diffuse", &rgb), l("objects00", &rgba), l("objects01", &rgba)];
        let named = |t: &[Option<ExrTag>; 3]| colour_layers(&all, &[], t).into_iter().map(|(l, _)| l).collect::<Vec<_>>();
        assert_eq!(named(&[None, None, None]), ["diffuse"]);
        // a part that says it is data
        assert!(named(&[Some(tag("data", None)), None, None]).is_empty());
    }
}
