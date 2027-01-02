//! The layers of a PSD / PSB: their list (names, folders, visibility) and the image they make
//! with some of them shown or hidden.
//!
//! Composition follows Photoshop's: layers bottom to top, each blended onto what is below with
//! its blend mode, opacity × fill opacity, transparency and layer mask; clipped layers only show
//! where their base layer does; a pass-through folder blends its layers straight onto what is
//! below, any other folder blends them together first. Values as stored (the document's colour
//! space, not linear), as Photoshop blends them.
//!
//! Not rendered: adjustment and fill layers, layer styles (shadows, strokes…), vector masks,
//! a layer mask's feather, blend-if ranges. With the file's own visibility, the file's flattened image is used instead
//! (exact); a different visibility recomposes the image from the layers.

use super::{colour_count, header, layer_info, long_key, sections, to_signature, unpack_bits, unpredict, Reader, MODE_CMYK, MODE_RGB};
use crate::image_io::{Decoded, Packed};
use anyhow::{anyhow, bail, Result};
use rayon::prelude::*;

/// One layer or folder, as Photoshop's layer panel lists them (top to bottom).
#[derive(Clone, Debug, PartialEq)]
pub struct LayerInfo {
    /// Photoshop's layer id (kept across saves): what a Read's choices refer to.
    pub id: u32,
    pub name: String,
    /// Folder nesting: 0 at the top level.
    pub depth: usize,
    pub folder: bool,
    /// Folder shown open in Photoshop's panel.
    pub open: bool,
    /// Visible in the file.
    pub visible: bool,
    /// False: an adjustment or fill layer, which Gear Comp does not render.
    pub rendered: bool,
    /// Blend mode key ("norm", "mul ", "pass"…; see `blend_name`).
    pub blend: [u8; 4],
    /// Opacity and fill opacity, 0..255.
    pub opacity: u8,
    pub fill: u8,
    /// Clipped to the layer below.
    pub clipped: bool,
    /// Layer mask: Some(on in the file), None without one.
    pub mask: Option<bool>,
    /// The layer mask's density (0..1) and feather (pixels), kept in the file as parameters beside its
    /// pixels (the pixels are the mask itself; the density lifts it towards white where it is
    /// applied, `m' = 1 − (1 − m) · density`). None: not given (100 %, no feather).
    pub mask_density: Option<f32>,
    pub mask_feather: Option<f64>,
    /// The same parameters of its vector mask.
    pub vector_mask_density: Option<f32>,
    pub vector_mask_feather: Option<f64>,
    /// An adjustment layer: its settings (or its key when not read yet).
    pub adjustment: Option<super::Adjustment>,
    /// Its layer style's Drop Shadow, shown or switched off (`on`).
    pub drop_shadow: Option<DropShadow>,
    /// Its layer style's Color Overlay, shown or switched off (`on`).
    pub color_overlay: Option<ColorOverlay>,
    /// Its colour label in the Layers panel (`lclr`): 0 none, 1 red, 2 orange, 3 yellow, 4 green,
    /// 5 blue, 6 violet, 7 grey.
    pub color: u8,
    /// Its vector mask (`vmsk` / `vsms`): a shape layer's path, or a mask of its own.
    pub vector_mask: Option<super::paths::VectorMask>,
    /// Its locks (`lspf`), as the reference writes them: bit 0 transparent pixels, 1 image pixels,
    /// 2 position, 3 auto-nesting into artboards and frames, 31 all (the others it had before kept
    /// beside it).
    pub lock: u32,
}

/// A layer's Color Overlay: `color` (0..255) blended by `mode` at `opacity` (0..1) onto the layer's
/// colour, inside its shape, not faded by its fill.
#[derive(Clone, Debug, PartialEq)]
pub struct ColorOverlay {
    pub mode: [u8; 4],
    pub color: [f32; 3],
    pub opacity: f32,
    /// Shown; false: kept in the style, switched off.
    pub on: bool,
}

/// A layer style's effect of one kind (`one`, or the first of its list `multi`): the first one that
/// is on, else the first one there, switched off; and whether it shows (the style's master switch
/// on too). An effect the style marks as not present is not there.
fn effect_of<'a>(v: &'a super::descriptor::DVal, one: &str, multi: &str) -> Option<(&'a super::descriptor::DVal, bool)> {
    use super::descriptor::DVal;
    let present = |o: &&DVal| !matches!(o.get("present"), Some(DVal::Bool(false)));
    let on = |o: &&DVal| matches!(o.get("enab"), Some(DVal::Bool(true)));
    let e = match v.get(multi) {
        Some(DVal::List(l)) => l.iter().filter(present).find(on).or_else(|| l.iter().find(present))?,
        _ => v.get(one).filter(present)?,
    };
    let master = !matches!(v.get("masterFXSwitch"), Some(DVal::Bool(false)));
    Some((e, master && on(&e)))
}

impl ColorOverlay {
    /// The Color Overlay of a layer style (`lfx2` block), if any: the first one that is on, else one
    /// switched off (the style switched off: all its effects are).
    pub fn from_effects(d: &[u8]) -> Option<ColorOverlay> {
        use super::descriptor::DVal;
        let v = super::descriptor::parse(d.get(4..)?)?;
        let (so, on) = effect_of(&v, "SoFi", "solidFillMulti")?;
        let mode = match so.get("Md  ") {
            Some(DVal::Enum(_, m)) => style_mode(m),
            _ => *b"norm",
        };
        let color = so.get("Clr ").map(|c| ["Rd  ", "Grn ", "Bl  "].map(|k| c.get(k).and_then(DVal::num).unwrap_or(0.0) as f32)).unwrap_or([0.0; 3]);
        let opacity = so.get("Opct").and_then(DVal::num).unwrap_or(100.0) as f32 / 100.0;
        Some(ColorOverlay { mode, color, opacity, on })
    }
}

/// A layer style (`lfx2` block) holding these effects, their angles their own.
pub fn effects_block(shadow: Option<&DropShadow>, overlay: Option<&ColorOverlay>) -> Vec<u8> {
    use super::descriptor::DVal;
    let mut items = vec![("Scl ".to_string(), DVal::Unit("#Prc".into(), 100.0)), ("masterFXSwitch".to_string(), DVal::Bool(true))];
    if let Some(s) = shadow {
        items.push(("DrSh".into(), s.descriptor()));
    }
    if let Some(o) = overlay {
        let mode = style_mode_name(o.mode);
        items.push((
            "SoFi".into(),
            DVal::Obj(
                "SoFi".into(),
                vec![
                    ("enab".into(), DVal::Bool(o.on)),
                    ("present".into(), DVal::Bool(true)),
                    ("showInDialog".into(), DVal::Bool(true)),
                    ("Md  ".into(), DVal::Enum("BlnM".into(), mode.into())),
                    ("Clr ".into(), DVal::Obj("RGBC".into(), vec![("Rd  ".into(), DVal::Doub(o.color[0] as f64)), ("Grn ".into(), DVal::Doub(o.color[1] as f64)), ("Bl  ".into(), DVal::Doub(o.color[2] as f64))])),
                    ("Opct".into(), DVal::Unit("#Prc".into(), (o.opacity * 100.0) as f64)),
                ],
            ),
        ));
    }
    let mut out = 0u32.to_be_bytes().to_vec();
    out.extend(super::descriptor::encode(&DVal::Obj("null".into(), items)));
    out
}

/// The descriptor name of a blend key, as the layer styles write it.
fn style_mode_name(key: [u8; 4]) -> &'static str {
    STYLE_MODES.iter().find(|(_, k)| *k == key).map(|(n, _)| *n).unwrap_or("normal")
}

/// A layer's Drop Shadow. Measured: the layer's alpha, moved by `distance` towards the opposite of the
/// light (`angle`, counter-clockwise from the right), grown by `spread · size` and blurred by two boxes
/// of width `size · (1 − spread)` (a triangle of that half-width), in `color`, blended by `mode` at
/// `opacity` under the layer.
#[derive(Clone, Debug, PartialEq)]
pub struct DropShadow {
    /// Blend mode key ("mul ", "norm"…).
    pub mode: [u8; 4],
    /// 0..255.
    pub color: [f32; 3],
    /// 0..1.
    pub opacity: f32,
    /// Degrees: the document's global light when `global`.
    pub angle: f32,
    pub global: bool,
    /// Pixels.
    pub distance: f32,
    /// 0..1.
    pub spread: f32,
    /// Pixels.
    pub size: f32,
    /// The layer knocks the shadow out under it (only seen through a fill below 100 %).
    pub knockout: bool,
    /// Shown; false: kept in the style, switched off.
    pub on: bool,
}

impl Default for DropShadow {
    fn default() -> Self {
        DropShadow {
            mode: *b"mul ",
            color: [0.0; 3],
            opacity: 0.75,
            angle: 120.0,
            global: true,
            distance: 5.0,
            spread: 0.0,
            size: 5.0,
            knockout: true,
            on: true,
        }
    }
}

/// The layer styles' blend modes as written (descriptor names) and their keys.
const STYLE_MODES: [(&str, [u8; 4]); 27] = [
    ("normal", *b"norm"), ("dissolve", *b"diss"), ("darken", *b"dark"), ("multiply", *b"mul "), ("colorBurn", *b"idiv"), ("linearBurn", *b"lbrn"), ("darkerColor", *b"dkCl"),
    ("lighten", *b"lite"), ("screen", *b"scrn"), ("colorDodge", *b"div "), ("linearDodge", *b"lddg"), ("lighterColor", *b"lgCl"), ("overlay", *b"over"), ("softLight", *b"sLit"),
    ("hardLight", *b"hLit"), ("vividLight", *b"vLit"), ("linearLight", *b"lLit"), ("pinLight", *b"pLit"), ("hardMix", *b"hMix"), ("difference", *b"diff"), ("exclusion", *b"smud"),
    ("blendSubtraction", *b"fsub"), ("blendDivide", *b"fdiv"), ("hue", *b"hue "), ("saturation", *b"sat "), ("color", *b"colr"), ("luminosity", *b"lum "),
];

/// The blend key of a layer style's mode (its descriptor name, older or newer).
fn style_mode(name: &str) -> [u8; 4] {
    match name {
        "Nrml" | "normal" => *b"norm",
        "Dslv" | "dissolve" => *b"diss",
        "Drkn" | "darken" => *b"dark",
        "Mltp" | "multiply" => *b"mul ",
        "CBrn" | "colorBurn" => *b"idiv",
        "linearBurn" => *b"lbrn",
        "darkerColor" => *b"dkCl",
        "Lghn" | "lighten" => *b"lite",
        "Scrn" | "screen" => *b"scrn",
        "CDdg" | "colorDodge" => *b"div ",
        "linearDodge" => *b"lddg",
        "lighterColor" => *b"lgCl",
        "Ovrl" | "overlay" => *b"over",
        "SftL" | "softLight" => *b"sLit",
        "HrdL" | "hardLight" => *b"hLit",
        "vividLight" => *b"vLit",
        "linearLight" => *b"lLit",
        "pinLight" => *b"pLit",
        "hardMix" => *b"hMix",
        "Dfrn" | "difference" => *b"diff",
        "Xclu" | "exclusion" => *b"smud",
        "blendSubtraction" => *b"fsub",
        "blendDivide" => *b"fdiv",
        "H   " | "hue" => *b"hue ",
        "Strt" | "saturation" => *b"sat ",
        "Clr " | "color" => *b"colr",
        "Lmns" | "luminosity" => *b"lum ",
        _ => *b"norm",
    }
}

impl DropShadow {
    /// A layer style holding this Drop Shadow alone (`lfx2` block), its angle its own.
    pub fn to_effects(&self) -> Vec<u8> {
        effects_block(Some(self), None)
    }

    /// Its descriptor in a layer style.
    fn descriptor(&self) -> super::descriptor::DVal {
        use super::descriptor::DVal;
        let unit = |u: &str, v: f32| DVal::Unit(u.into(), v as f64);
        let mode = style_mode_name(self.mode);
        DVal::Obj(
            "DrSh".into(),
            vec![
                ("enab".into(), DVal::Bool(self.on)),
                ("present".into(), DVal::Bool(true)),
                ("showInDialog".into(), DVal::Bool(true)),
                ("Md  ".into(), DVal::Enum("BlnM".into(), mode.into())),
                ("Clr ".into(), DVal::Obj("RGBC".into(), vec![("Rd  ".into(), DVal::Doub(self.color[0] as f64)), ("Grn ".into(), DVal::Doub(self.color[1] as f64)), ("Bl  ".into(), DVal::Doub(self.color[2] as f64))])),
                ("Opct".into(), unit("#Prc", self.opacity * 100.0)),
                ("uglg".into(), DVal::Bool(false)),
                ("lagl".into(), unit("#Ang", self.angle)),
                ("Dstn".into(), unit("#Pxl", self.distance)),
                ("Ckmt".into(), unit("#Pxl", self.spread * 100.0)),
                ("blur".into(), unit("#Pxl", self.size)),
                ("Nose".into(), unit("#Prc", 0.0)),
                ("AntA".into(), DVal::Bool(false)),
                ("layerConceals".into(), DVal::Bool(self.knockout)),
            ],
        )
    }

    /// The Drop Shadow of a layer style (`lfx2` block, its version first): the first one that is on,
    /// else one switched off (the style switched off: all its effects are); its angle the document's
    /// `global_angle` when it follows it.
    pub fn from_effects(d: &[u8], global_angle: f32) -> Option<DropShadow> {
        use super::descriptor::DVal;
        let v = super::descriptor::parse(d.get(4..)?)?;
        let scale = v.get("Scl ").and_then(DVal::num).unwrap_or(100.0) as f32 / 100.0;
        let (ds, on) = effect_of(&v, "DrSh", "dropShadowMulti")?;
        let num = |k: &str, d: f64| ds.get(k).and_then(DVal::num).unwrap_or(d) as f32;
        let mut s = DropShadow { on, ..DropShadow::default() };
        if let Some(DVal::Enum(_, m)) = ds.get("Md  ") {
            s.mode = style_mode(m);
        }
        if let Some(c) = ds.get("Clr ") {
            s.color = ["Rd  ", "Grn ", "Bl  "].map(|k| c.get(k).and_then(DVal::num).unwrap_or(0.0) as f32);
        }
        s.opacity = num("Opct", 75.0) / 100.0;
        s.global = matches!(ds.get("uglg"), Some(DVal::Bool(true)));
        s.angle = if s.global { global_angle } else { num("lagl", 120.0) };
        s.distance = num("Dstn", 5.0) * scale;
        s.spread = (num("Ckmt", 0.0) / 100.0).clamp(0.0, 1.0);
        s.size = num("blur", 5.0) * scale;
        s.knockout = !matches!(ds.get("layerConceals"), Some(DVal::Bool(false)));
        Some(s)
    }
}

/// The name Photoshop's menu gives a blend mode key.
pub fn blend_name(key: &[u8; 4]) -> &'static str {
    match key {
        b"pass" => "Pass Through",
        b"norm" => "Normal",
        b"diss" => "Dissolve",
        b"dark" => "Darken",
        b"mul " => "Multiply",
        b"idiv" => "Color Burn",
        b"lbrn" => "Linear Burn",
        b"dkCl" => "Darker Color",
        b"lite" => "Lighten",
        b"scrn" => "Screen",
        b"div " => "Color Dodge",
        b"lddg" => "Linear Dodge (Add)",
        b"lgCl" => "Lighter Color",
        b"over" => "Overlay",
        b"sLit" => "Soft Light",
        b"hLit" => "Hard Light",
        b"vLit" => "Vivid Light",
        b"lLit" => "Linear Light",
        b"pLit" => "Pin Light",
        b"hMix" => "Hard Mix",
        b"diff" => "Difference",
        b"smud" => "Exclusion",
        b"fsub" => "Subtract",
        b"fdiv" => "Divide",
        b"hue " => "Hue",
        b"sat " => "Saturation",
        b"colr" => "Color",
        b"lum " => "Luminosity",
        _ => "Normal",
    }
}

/// The blend mode key of a name from `blend_name` ("norm" for an unknown name).
pub fn blend_key(name: &str) -> [u8; 4] {
    const KEYS: [&[u8; 4]; 28] = [
        b"pass", b"norm", b"diss", b"dark", b"mul ", b"idiv", b"lbrn", b"dkCl", b"lite", b"scrn", b"div ", b"lddg", b"lgCl", b"over", b"sLit", b"hLit", b"vLit", b"lLit", b"pLit",
        b"hMix", b"diff", b"smud", b"fsub", b"fdiv", b"hue ", b"sat ", b"colr", b"lum ",
    ];
    KEYS.iter().find(|k| blend_name(k) == name).map(|k| **k).unwrap_or(*b"norm")
}

/// What a Read changes in a PSD, by Photoshop layer id: layers and folders shown or hidden,
/// layer masks on or off. The rest as in the file; nothing changed: the file's flattened image.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PsdView {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shown: Vec<(u32, bool)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub masks: Vec<(u32, bool)>,
    /// One layer alone, by id, cut to its rectangle (see `layer_alone`): its own pixels, straight
    /// colours, nothing applied (no opacity, blend mode, mask or clipping), for an editor that keeps
    /// the layers apart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solo: Option<u32>,
    /// The layer mask of one layer alone, by id, cut to its rectangle: grey, also in alpha.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solo_mask: Option<u32>,
}

impl PsdView {
    pub fn is_empty(&self) -> bool {
        self.shown.is_empty() && self.masks.is_empty() && self.solo.is_none() && self.solo_mask.is_none()
    }

    /// Layer `id` alone (see `solo`).
    pub fn alone(id: u32) -> PsdView {
        PsdView { solo: Some(id), ..Default::default() }
    }

    /// The mask of layer `id` alone (see `solo_mask`).
    pub fn mask_alone(id: u32) -> PsdView {
        PsdView { solo_mask: Some(id), ..Default::default() }
    }

    fn get(v: &[(u32, bool)], id: u32) -> Option<bool> {
        v.iter().find(|x| x.0 == id).map(|x| x.1)
    }

    /// Layer `l` shown here.
    pub fn is_shown(&self, l: &LayerInfo) -> bool {
        Self::get(&self.shown, l.id).unwrap_or(l.visible)
    }

    /// Layer `l`'s mask on here (false without a mask).
    pub fn mask_on(&self, l: &LayerInfo) -> bool {
        l.mask.is_some_and(|f| Self::get(&self.masks, l.id).unwrap_or(f))
    }

    /// The same view with layer `id` shown or hidden.
    pub fn with_shown(mut self, id: u32, on: bool) -> PsdView {
        self.shown.retain(|x| x.0 != id);
        self.shown.push((id, on));
        self
    }

    /// The same view with the mask of layer `id` on or off.
    pub fn with_mask(mut self, id: u32, on: bool) -> PsdView {
        self.masks.retain(|x| x.0 != id);
        self.masks.push((id, on));
        self
    }

    /// Only the choices that differ from the file (`layers`), sorted: the same image always
    /// gets the same view (and cache names).
    pub fn normalized(mut self, layers: &[LayerInfo]) -> PsdView {
        let file = |id: u32| layers.iter().find(|l| l.id == id);
        self.shown.retain(|&(id, on)| file(id).is_some_and(|l| l.visible != on));
        self.masks.retain(|&(id, on)| file(id).is_some_and(|l| l.mask.is_some_and(|f| f != on)));
        self.shown.sort_unstable();
        self.masks.sort_unstable();
        self
    }
}

/// A composed image: 16 bits per channel (8 and 16-bit files), or float (32-bit files).
pub enum Pixels {
    Packed(Packed),
    Float(Decoded),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Rect {
    top: i32,
    left: i32,
    bottom: i32,
    right: i32,
}

impl Rect {
    fn read(r: &mut Reader) -> Result<Rect> {
        let mut v = [0i32; 4];
        for x in &mut v {
            *x = r.u32()? as i32;
        }
        Ok(Rect { top: v[0], left: v[1], bottom: v[2], right: v[3] })
    }
    // (In 64 bits: a damaged rectangle's sides, -2^31 to 2^31, overflowed 32.)
    fn width(&self) -> usize {
        (self.right as i64 - self.left as i64).max(0) as usize
    }
    fn height(&self) -> usize {
        (self.bottom as i64 - self.top as i64).max(0) as usize
    }
}

/// Keys of adjustment and fill layers (no pixels of their own to show). (A vector mask is not one:
/// a pixel layer may have one.)
const ADJUSTMENTS: [&[u8; 4]; 22] = [
    b"levl", b"curv", b"brit", b"blnc", b"hue2", b"hue ", b"selc", b"mixr", b"grdm", b"phfl", b"expA", b"vibA", b"thrs", b"post", b"nvrt", b"CgEd",
    b"clrL", b"blwh", b"SoCo", b"GdFl", b"PtFl", b"brst",
];

/// A layer's mask parameters: its user (pixel) mask's density (1 byte, 0..255) and feather (an
/// 8-byte double, pixels), its vector mask's density and feather. In the mask data, flags bit 4
/// says they are there; a byte follows saying which ones (bits 0..3, in that order), then their
/// values.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct MaskParams {
    pub density: Option<u8>,
    pub feather: Option<f64>,
    pub vector_density: Option<u8>,
    pub vector_feather: Option<f64>,
}

impl MaskParams {
    /// From the mask data `m` (from its rectangle on, after its length). The PSD file format
    /// specification puts them right after the flags (what the reference writes for a pixel mask);
    /// some writers put them after the "real" mask's flags, colour and rectangle (18 bytes further
    /// on): they are read where they fit the data's length.
    pub(super) fn read(m: &[u8]) -> MaskParams {
        if m.len() < 19 || m[17] & 16 == 0 {
            return MaskParams::default();
        }
        let after_flags = Self::parse(m, 18).filter(|&(_, end)| {
            let rest = m.len() - end;
            rest < 4 || (18..22).contains(&rest)
        });
        after_flags.or_else(|| Self::parse(m, 36).filter(|&(_, end)| m.len() - end < 4)).map_or_else(MaskParams::default, |(p, _)| p)
    }

    fn parse(m: &[u8], at: usize) -> Option<(MaskParams, usize)> {
        let bits = *m.get(at)?;
        if bits & 0xF0 != 0 || bits == 0 {
            return None;
        }
        let mut at = at + 1;
        let byte = |on: bool, at: &mut usize| -> Option<Option<u8>> {
            if !on {
                return Some(None);
            }
            *at += 1;
            m.get(*at - 1).map(|&v| Some(v))
        };
        let density = byte(bits & 1 != 0, &mut at)?;
        let double = |on: bool, at: &mut usize| -> Option<Option<f64>> {
            if !on {
                return Some(None);
            }
            *at += 8;
            m.get(*at - 8..*at).map(|v| Some(f64::from_be_bytes(v.try_into().unwrap())).filter(|f| f.is_finite()))
        };
        let feather = double(bits & 2 != 0, &mut at)?;
        let vector_density = byte(bits & 4 != 0, &mut at)?;
        let vector_feather = double(bits & 8 != 0, &mut at)?;
        Some((MaskParams { density, feather, vector_density, vector_feather }, at))
    }

    /// The parameters byte and the values, as `read` reads them (empty: none given).
    pub(super) fn encode(&self) -> Vec<u8> {
        let mut bits = 0u8;
        let mut out = vec![0];
        if let Some(d) = self.density {
            bits |= 1;
            out.push(d);
        }
        if let Some(f) = self.feather {
            bits |= 2;
            out.extend(f.to_be_bytes());
        }
        if let Some(d) = self.vector_density {
            bits |= 4;
            out.push(d);
        }
        if let Some(f) = self.vector_feather {
            bits |= 8;
            out.extend(f.to_be_bytes());
        }
        if bits == 0 {
            return Vec::new();
        }
        out[0] = bits;
        out
    }
}

/// A layer record.
struct Record {
    rect: Rect,
    /// (channel id, start in the layer info, length) of the data with its compression: 0, 1,
    /// 2(, 3) colours, -1 transparency, -2 layer mask, -3 the "real" mask (vector and pixel masks
    /// combined; not used).
    channels: Vec<(i16, usize, usize)>,
    blend: [u8; 4],
    opacity: u8,
    fill: u8,
    clipping: bool,
    hidden: bool,
    /// Layer mask: rectangle, colour outside it (0 or 255), flags (bit 1: disabled, bit 2: inverted).
    mask: Option<(Rect, u8, u8)>,
    /// Its mask parameters (density, feather).
    mask_params: MaskParams,
    name: String,
    id: Option<u32>,
    /// Folder marker: 1 / 2 open / closed folder (its top), 3 its end (below its layers).
    section: u32,
    adjustment: bool,
    /// The adjustment key and its data, and the CgEd descriptor (the modern Brightness / Contrast).
    adjust: Option<([u8; 4], Vec<u8>)>,
    cged: Option<Vec<u8>>,
    /// The layer style (`lfx2`).
    lfx: Option<Vec<u8>>,
    /// The colour label (`lclr`).
    color: u8,
    /// The vector mask's block (`vmsk`, or `vsms`).
    vmask: Option<Vec<u8>>,
    /// The locks (`lspf`).
    lock: u32,
}

/// The records of `li` (the layer info from its count on), and where their channel data is.
fn records(li: &[u8], big: bool) -> Result<Vec<Record>> {
    let mut r = Reader { b: li, at: 0 };
    let count = (r.u16()? as i16).unsigned_abs() as usize;
    let mut recs = Vec::with_capacity(count);
    let mut lens = Vec::with_capacity(count);
    for _ in 0..count {
        let rect = Rect::read(&mut r)?;
        let n = r.u16()? as usize;
        let mut ch = Vec::with_capacity(n);
        for _ in 0..n {
            let id = r.u16()? as i16;
            ch.push((id, r.len(big)?));
        }
        if r.take(4)? != b"8BIM" {
            bail!("PSD: damaged layer record");
        }
        let mut blend: [u8; 4] = r.take(4)?.try_into().unwrap();
        let opacity = r.u8()?;
        let clipping = r.u8()? != 0;
        let flags = r.u8()?;
        r.u8()?;
        let extra_len = r.u32()? as usize;
        let mut e = Reader { b: r.take(extra_len)?, at: 0 };
        let mask_len = e.u32()? as usize;
        let mdata = e.take(mask_len)?;
        let mut m = Reader { b: mdata, at: 0 };
        let mask = if mask_len >= 18 { Some((Rect::read(&mut m)?, m.u8()?, m.u8()?)) } else { None };
        let mask_params = MaskParams::read(mdata);
        let ranges = e.u32()? as usize;
        e.take(ranges)?;
        // Pascal name, padded to 4 bytes (length byte included)
        let nl = e.u8()? as usize;
        let mut name: String = e.take(nl)?.iter().map(|&c| c as char).collect();
        e.take((4 - (nl + 1) % 4) % 4).ok();
        let (mut id, mut section, mut fill, mut adjustment) = (None, 0, 255, false);
        let (mut adjust, mut cged, mut lfx) = (None, None, None);
        let mut color = 0u8;
        let mut vmask = None;
        let mut lock = 0u32;
        while to_signature(&mut e) {
            e.at += 4;
            let key: [u8; 4] = e.take(4)?.try_into().unwrap();
            let n = e.len(big && long_key(&key))?;
            let d = e.take(n)?;
            let u32_at = |k: usize| d.get(k..k + 4).map(|v| u32::from_be_bytes(v.try_into().unwrap()));
            match &key {
                b"luni" => {
                    if let Some(len) = u32_at(0) {
                        let units: Vec<u16> = d[4..].chunks_exact(2).take(len as usize).map(|c| u16::from_be_bytes([c[0], c[1]])).collect();
                        name = String::from_utf16_lossy(&units).trim_end_matches('\0').to_string();
                    }
                }
                b"lyid" => id = u32_at(0),
                b"lsct" | b"lsdk" => {
                    section = u32_at(0).unwrap_or(0);
                    // a folder's blend mode is here (the record's own key is not the one shown)
                    if d.len() >= 12 && &d[4..8] == b"8BIM" {
                        blend = d[8..12].try_into().unwrap();
                    }
                }
                b"iOpa" => fill = d.first().copied().unwrap_or(255),
                b"lfx2" => lfx = Some(d.to_vec()),
                b"lclr" => color = d.get(1).copied().filter(|&c| c <= 7).unwrap_or(0),
                b"vmsk" | b"vsms" => vmask = Some(d.to_vec()),
                b"lspf" => lock = u32_at(0).unwrap_or(0),
                b"CgEd" => {
                    adjustment = true;
                    cged = Some(d.to_vec());
                }
                k if ADJUSTMENTS.contains(&k) => {
                    adjustment = true;
                    if adjust.is_none() {
                        adjust = Some((*k, d.to_vec()));
                    }
                }
                _ => {}
            }
        }
        recs.push(Record {
            rect,
            channels: Vec::new(),
            blend,
            opacity,
            fill,
            clipping,
            hidden: flags & 2 != 0,
            mask,
            mask_params,
            name,
            id,
            section,
            adjustment,
            adjust,
            cged,
            lfx,
            color,
            vmask,
            lock,
        });
        lens.push(ch);
    }
    // channel data, record after record, after the records
    let mut at = r.at;
    for (rec, ch) in recs.iter_mut().zip(lens) {
        for (id, n) in ch {
            rec.channels.push((id, at, n));
            at += n;
        }
    }
    Ok(recs)
}

/// The layer tree: records bottom to top, a folder's layers between its end marker (below) and
/// its own record (above).
enum Node {
    Layer(usize),
    Folder(usize, Vec<Node>),
}

impl Node {
    fn index(&self) -> usize {
        match self {
            Node::Layer(i) | Node::Folder(i, _) => *i,
        }
    }
}

fn tree(recs: &[Record]) -> Vec<Node> {
    let mut stack: Vec<Vec<Node>> = vec![Vec::new()];
    for (i, r) in recs.iter().enumerate() {
        match r.section {
            3 => stack.push(Vec::new()),
            1 | 2 => {
                let kids = if stack.len() > 1 { stack.pop().unwrap() } else { Vec::new() };
                stack.last_mut().unwrap().push(Node::Folder(i, kids));
            }
            _ => stack.last_mut().unwrap().push(Node::Layer(i)),
        }
    }
    // an end marker without its folder: its layers stay where they are
    while stack.len() > 1 {
        let kids = stack.pop().unwrap();
        stack.last_mut().unwrap().extend(kids);
    }
    stack.pop().unwrap()
}

fn layer_id(recs: &[Record], i: usize) -> u32 {
    recs[i].id.unwrap_or(0x8000_0000 | i as u32)
}

/// The layers of a file, top to bottom; `b`: the file, or its start (see `layers_of_file`).
pub fn layers(b: &[u8]) -> Result<Vec<LayerInfo>> {
    let s = sections(b, true)?;
    let li = layer_info(s.layers, s.h.big);
    if li.is_empty() {
        return Ok(Vec::new());
    }
    let recs = records(li, s.h.big)?;
    let mut out = Vec::new();
    fn walk(nodes: &[Node], recs: &[Record], depth: usize, angle: f32, size: (u32, u32), out: &mut Vec<LayerInfo>) {
        for n in nodes.iter().rev() {
            let i = n.index();
            let r = &recs[i];
            let folder = matches!(n, Node::Folder(..));
            out.push(LayerInfo {
                id: layer_id(recs, i),
                name: r.name.clone(),
                depth,
                folder,
                open: r.section == 1,
                visible: !r.hidden,
                rendered: folder || (!r.adjustment && r.rect.width() > 0 && r.rect.height() > 0),
                blend: r.blend,
                opacity: r.opacity,
                fill: r.fill,
                clipped: r.clipping,
                mask: r.mask.map(|m| m.2 & 2 == 0),
                mask_density: r.mask_params.density.map(|d| d as f32 / 255.0),
                mask_feather: r.mask_params.feather,
                vector_mask_density: r.mask_params.vector_density.map(|d| d as f32 / 255.0),
                vector_mask_feather: r.mask_params.vector_feather,
                adjustment: r.adjust.as_ref().map(|(k, d)| super::adjust::parse(k, d, r.cged.as_deref())),
                drop_shadow: r.lfx.as_deref().and_then(|d| DropShadow::from_effects(d, angle)),
                color_overlay: r.lfx.as_deref().and_then(ColorOverlay::from_effects),
                color: r.color,
                vector_mask: r.vmask.as_deref().and_then(|d| super::paths::parse_vector_mask(d, size.0, size.1)),
                lock: r.lock,
            });
            if let Node::Folder(_, kids) = n {
                walk(kids, recs, depth + 1, angle, size, out);
            }
        }
    }
    walk(&tree(&recs), &recs, 0, s.global_angle, (s.h.width, s.h.height), &mut out);
    Ok(out)
}

/// `layers` of a file read from its start only, as far as the layer records go (a few MB of a
/// file of several GB).
pub fn layers_of_file(path: &std::path::Path) -> Result<Vec<LayerInfo>> {
    super::from_start(path, layers)
}

/// A small picture of a layer or of its mask over the whole document, as Photoshop's panel shows
/// them: rgba 8 bits for the screen, a grey checkerboard where the layer is transparent.
#[derive(Clone, Debug, PartialEq)]
pub struct Thumb {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Thumbnails of a file's layers, at most `size` pixels wide or high, top to bottom: `each`
/// gets the layer id, its picture (pixel layers) and its mask's (layers with a mask), and
/// returns false to stop. Each layer's channels are read from the file one layer at a time (not
/// the whole file at once).
pub fn thumbnails(path: &std::path::Path, size: u32, mut each: impl FnMut(u32, Option<Thumb>, Option<Thumb>) -> bool) -> Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let (h, li_at, recs) = super::from_start(path, |b| {
        let s = sections(b, true)?;
        let li = layer_info(s.layers, s.h.big);
        if li.is_empty() {
            return Ok((s.h, 0, Vec::new()));
        }
        Ok((s.h, li.as_ptr() as usize - b.as_ptr() as usize, records(li, s.h.big)?))
    })?;
    let colours = colour_count(h.mode)?;
    let k = size as f32 / h.width.max(h.height) as f32;
    let (tw, th) = (((h.width as f32 * k).round() as usize).max(1), ((h.height as f32 * k).round() as usize).max(1));
    let mut f = std::fs::File::open(path)?;
    let file_len = f.metadata()?.len();
    let mut read = |at: usize, n: usize| -> Result<Vec<u8>> {
        f.seek(SeekFrom::Start((li_at + at) as u64))?;
        // a damaged length (up to 2^64 in a big document) must not size the buffer: it has to fit
        // in the file
        if (li_at as u64).saturating_add(at as u64).saturating_add(n as u64) > file_len {
            bail!("PSD: a layer's channel runs past the end of the file (a damaged file)");
        }
        let mut v = vec![0; n];
        f.read_exact(&mut v)?;
        Ok(v)
    };
    // document pixel under a thumbnail pixel
    let doc = |tx: usize, ty: usize| (((tx as f32 + 0.5) / k) as i32, ((ty as f32 + 0.5) / k) as i32);
    let shown = |v: f32| (if h.depth == 32 { v.max(0.0).powf(1.0 / 2.2) } else { v }).clamp(0.0, 1.0);
    for (i, r) in recs.iter().enumerate().rev() {
        if r.section == 3 {
            continue;
        }
        let folder = matches!(r.section, 1 | 2);
        let chan = |id: i16| r.channels.iter().find(|c| c.0 == id).copied();
        let (w, ht) = (r.rect.width(), r.rect.height());
        let mut picture = None;
        // a layer whose pixels do not read (damaged): no thumbnail, the other layers' go on
        // (the colour planes, the transparency's)
        type Planes = (Vec<Vec<u8>>, Option<Vec<u8>>);
        let planes = (!folder && !r.adjustment && w > 0 && ht > 0)
            .then(|| -> Result<Planes> {
                let mut cols = Vec::new();
                for c in 0..colours {
                    let Some((_, at, n)) = chan(c as i16) else { break };
                    let plane = channel(&read(at, n)?, w, ht, h.depth, h.big, h.blank_cap())?;
                    if is_blank_plane(&plane, w, ht) {
                        bail!("PSD: a blank layer: nothing to show");
                    }
                    cols.push(plane);
                }
                let alpha = match chan(-1) {
                    Some((_, at, n)) => Some(channel(&read(at, n)?, w, ht, h.depth, h.big, h.blank_cap())?),
                    None => None,
                };
                if alpha.as_ref().is_some_and(|a| is_blank_plane(a, w, ht)) {
                    bail!("PSD: a blank layer: nothing to show");
                }
                Ok((cols, alpha))
            })
            .and_then(Result::ok);
        if let Some((cols, alpha)) = planes {
            if cols.len() == colours {
                let mut rgba = Vec::with_capacity(tw * th * 4);
                for ty in 0..th {
                    for tx in 0..tw {
                        let (x, y) = doc(tx, ty);
                        let inside = x >= r.rect.left && x < r.rect.right && y >= r.rect.top && y < r.rect.bottom;
                        let idx = if inside { (y - r.rect.top) as usize * w + (x - r.rect.left) as usize } else { 0 };
                        let a = if !inside { 0.0 } else { alpha.as_ref().map_or(1.0, |p| sample(h.depth, p, idx)).clamp(0.0, 1.0) };
                        let c = to_rgb(h.mode, |c| if inside { sample(h.depth, &cols[c], idx) } else { 0.0 });
                        let check = if (tx / 4 + ty / 4) % 2 == 0 { 0.8 } else { 0.6 };
                        for v in c {
                            rgba.push(((shown(v) * a + check * (1.0 - a)) * 255.0).round() as u8);
                        }
                        rgba.push(255);
                    }
                }
                picture = Some(Thumb { width: tw as u32, height: th as u32, rgba });
            }
        }
        let mut mask = None;
        if let (Some((mr, outside, flags)), Some((_, at, n))) = (r.mask, chan(-2)) {
            // (a damaged mask: no mask thumbnail)
            let Ok(plane) = read(at, n).and_then(|d| channel(&d, mr.width(), mr.height(), h.depth, h.big, h.blank_cap())) else {
                if !each(layer_id(&recs, i), picture, None) {
                    break;
                }
                continue;
            };
            let mut rgba = Vec::with_capacity(tw * th * 4);
            for ty in 0..th {
                for tx in 0..tw {
                    let (x, y) = doc(tx, ty);
                    let inside = x >= mr.left && x < mr.right && y >= mr.top && y < mr.bottom && !plane.is_empty();
                    let mut v = if inside { sample(h.depth, &plane, (y - mr.top) as usize * mr.width() + (x - mr.left) as usize) } else { outside as f32 / 255.0 };
                    if flags & 4 != 0 {
                        v = 1.0 - v;
                    }
                    let g = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                    rgba.extend([g, g, g, 255]);
                }
            }
            mask = Some(Thumb { width: tw as u32, height: th as u32, rgba });
        }
        if !each(layer_id(&recs, i), picture, mask) {
            break;
        }
    }
    Ok(())
}

/// A channel's pixels as stored (big-endian samples), `w` × `h`. No compression makes more
/// than about a thousand bytes of one (zip at best): a damaged file's rectangle (2^31 a side)
/// over a few bytes of data asked for more memory than there is, and the program stopped.
/// 8, 16 or 32 bits: 1-bit pixels read as none, and their samples past the end.
fn channel(data: &[u8], w: usize, h: usize, depth: u16, big: bool, blank_cap: usize) -> Result<Vec<u8>> {
    if !matches!(depth, 8 | 16 | 32) {
        bail!("PSD: {depth}-bit layers are not read");
    }
    let bps = depth as usize / 8;
    let row = w.saturating_mul(bps);
    // A channel with no pixel data (none, or its compression alone: an empty layer as some
    // writers save it) is blank, up to a few times the document's size (a damaged rectangle must
    // not ask for gigabytes); one with data no more than ~1000 times it.
    let blank = data.len() <= 2;
    let most = if blank { blank_cap } else { data.len().saturating_mul(1100).max(1 << 16) };
    // A blank channel past the cap has no pixels to hold: it comes back empty (`is_blank_plane`),
    // whatever its rectangle (a layer may extend far beyond the canvas).
    if blank && row.checked_mul(h).is_some_and(|n| n > most) {
        return Ok(Vec::new());
    }
    let need = row.checked_mul(h).filter(|n| *n <= most);
    let need = need.ok_or_else(|| anyhow!("PSD: a layer of {w} x {h} pixels from {} bytes of data (a damaged file)", data.len()))?;
    let mut out = vec![0u8; need];
    if out.is_empty() || blank {
        return Ok(out);
    }
    let mut r = Reader { b: data, at: 0 };
    match r.u16()? {
        0 => {
            let n = out.len().min(data.len() - 2);
            out[..n].copy_from_slice(&data[2..2 + n]);
        }
        1 => {
            let mut counts = Vec::with_capacity(h);
            for _ in 0..h {
                counts.push(if big { r.u32()? as usize } else { r.u16()? as usize });
            }
            for (k, o) in out.chunks_exact_mut(row).enumerate() {
                unpack_bits(r.take(counts[k])?, o)?;
            }
        }
        c @ (2 | 3) => {
            use std::io::Read;
            flate2::read::ZlibDecoder::new(&data[2..]).read_exact(&mut out).map_err(|e| anyhow!("PSD: zip layer data: {e}"))?;
            if c == 3 {
                unpredict(&mut out, row, w, depth);
            }
        }
        c => bail!("PSD: unknown compression {c}"),
    }
    Ok(out)
}

/// Is `plane` what `channel` gives a blank channel too big to hold (nothing, for a `w` x `h` rectangle with pixels)?
fn is_blank_plane(plane: &[u8], w: usize, h: usize) -> bool {
    plane.is_empty() && w.saturating_mul(h) > 0
}

/// Sample `i` of a channel's pixels, 0..1 (float: as stored).
fn sample(depth: u16, p: &[u8], i: usize) -> f32 {
    match depth {
        8 => p[i] as f32 / 255.0,
        16 => u16::from_be_bytes([p[i * 2], p[i * 2 + 1]]) as f32 / 65535.0,
        _ => f32::from_be_bytes(p[i * 4..i * 4 + 4].try_into().unwrap()),
    }
}

/// RGB of a pixel from its colour channels `v(0..)` in colour mode `mode`.
fn to_rgb(mode: u16, v: impl Fn(usize) -> f32) -> [f32; 3] {
    match mode {
        MODE_RGB => [v(0), v(1), v(2)],
        // stored as 1 − ink
        MODE_CMYK => {
            let k = v(3);
            [v(0) * k, v(1) * k, v(2) * k]
        }
        _ => [v(0); 3],
    }
}

struct MaskPix {
    rect: Rect,
    plane: Vec<u8>,
    outside: f32,
    invert: bool,
    /// Its density (1: as painted).
    density: f32,
}

/// A shown layer's decoded channels.
#[derive(Default)]
struct Pix {
    colours: Vec<Vec<u8>>,
    alpha: Option<Vec<u8>>,
    mask: Option<MaskPix>,
}

struct Ctx {
    recs: Vec<Record>,
    pix: Vec<Option<Pix>>,
    shown: Vec<bool>,
    depth: u16,
    mode: u16,
    width: usize,
}

impl Ctx {
    fn sample(&self, p: &[u8], i: usize) -> f32 {
        sample(self.depth, p, i)
    }

    fn mask_at(&self, m: &MaskPix, x: i32, y: i32) -> f32 {
        let r = m.rect;
        let v = if x >= r.left && x < r.right && y >= r.top && y < r.bottom && !m.plane.is_empty() {
            self.sample(&m.plane, (y - r.top) as usize * r.width() + (x - r.left) as usize)
        } else {
            m.outside
        };
        let v = if m.invert { 1.0 - v } else { v };
        if m.density == 1.0 {
            v
        } else {
            1.0 - (1.0 - v) * m.density
        }
    }

    fn mask_of(&self, i: usize, x: i32, y: i32) -> f32 {
        match self.pix[i].as_ref().and_then(|p| p.mask.as_ref()) {
            Some(m) => self.mask_at(m, x, y),
            None => 1.0,
        }
    }

    /// Composes `nodes` (bottom to top) onto row `y` of `buf` (premultiplied rgba).
    fn draw(&self, nodes: &[Node], y: i32, buf: &mut [[f32; 4]]) {
        // the current clipping base: shown, and where it covers (None: everywhere)
        let mut base: (bool, Option<Vec<f32>>) = (true, None);
        for n in nodes {
            let i = n.index();
            let rec = &self.recs[i];
            if rec.clipping {
                if !base.0 || !self.shown[i] {
                    continue;
                }
                self.node(n, y, buf, base.1.as_deref());
            } else if !self.shown[i] {
                base = (false, None);
            } else {
                base = (true, self.node(n, y, buf, None));
            }
        }
    }

    /// Draws one layer or folder; returns where it covers (for the layers clipped to it).
    fn node(&self, n: &Node, y: i32, buf: &mut [[f32; 4]], clip: Option<&[f32]>) -> Option<Vec<f32>> {
        let i = n.index();
        let rec = &self.recs[i];
        let w = self.width as i32;
        let op = rec.opacity as f32 / 255.0;
        match n {
            Node::Folder(_, kids) if &rec.blend == b"pass" => {
                let masked = self.pix[i].as_ref().is_some_and(|p| p.mask.is_some());
                if op >= 1.0 && !masked && clip.is_none() {
                    self.draw(kids, y, buf);
                } else {
                    let before = buf.to_vec();
                    self.draw(kids, y, buf);
                    for x in 0..w {
                        let k = op * self.mask_of(i, x, y) * clip.map_or(1.0, |c| c[x as usize]);
                        let (d, b) = (&mut buf[x as usize], before[x as usize]);
                        for c in 0..4 {
                            d[c] = b[c] + (d[c] - b[c]) * k;
                        }
                    }
                }
                None
            }
            Node::Folder(_, kids) => {
                let mut tmp = vec![[0f32; 4]; self.width];
                self.draw(kids, y, &mut tmp);
                let mut cov = vec![0f32; self.width];
                for x in 0..w {
                    let s = tmp[x as usize];
                    if s[3] <= 0.0 {
                        continue;
                    }
                    let m = self.mask_of(i, x, y);
                    cov[x as usize] = s[3] * m;
                    let a = s[3] * m * op * clip.map_or(1.0, |c| c[x as usize]);
                    blend_into(&mut buf[x as usize], [s[0] / s[3], s[1] / s[3], s[2] / s[3]], a, &rec.blend, self.depth < 32);
                }
                Some(cov)
            }
            Node::Layer(_) => {
                let mut cov = vec![0f32; self.width];
                let Some(p) = &self.pix[i] else { return Some(cov) };
                let r = rec.rect;
                if y < r.top || y >= r.bottom || p.colours.is_empty() {
                    return Some(cov);
                }
                let op = op * rec.fill as f32 / 255.0;
                let row = (y - r.top) as usize * r.width();
                for x in r.left.max(0)..r.right.min(w) {
                    let k = row + (x - r.left) as usize;
                    let a = p.alpha.as_ref().map_or(1.0, |a| self.sample(a, k)) * self.mask_of(i, x, y);
                    cov[x as usize] = a;
                    let a = a * op * clip.map_or(1.0, |c| c[x as usize]);
                    if a <= 0.0 {
                        continue;
                    }
                    let v = |c: usize| p.colours.get(c).map_or(0.0, |pl| self.sample(pl, k));
                    let cs = to_rgb(self.mode, v);
                    blend_into(&mut buf[x as usize], cs, a, &rec.blend, self.depth < 32);
                }
                Some(cov)
            }
        }
    }
}

fn lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

fn clip_color(c: [f32; 3]) -> [f32; 3] {
    let l = lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    let mut c = c;
    if n < 0.0 {
        c = c.map(|v| l + (v - l) * l / (l - n).max(1e-9));
    }
    if x > 1.0 {
        c = c.map(|v| l + (v - l) * (1.0 - l) / (x - l).max(1e-9));
    }
    c
}

fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    clip_color(c.map(|v| v + d))
}

fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let (n, x) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
    if x <= n {
        return [0.0; 3];
    }
    c.map(|v| (v - n) * s / (x - n))
}

/// Photoshop's blend modes (`b` below, `s` the layer), straight colours.
fn blend(mode: &[u8; 4], b: [f32; 3], s: [f32; 3], clamp: bool) -> [f32; 3] {
    let sep = |f: &dyn Fn(f32, f32) -> f32| [f(b[0], s[0]), f(b[1], s[1]), f(b[2], s[2])];
    let cl = |v: f32| if clamp { v.clamp(0.0, 1.0) } else { v };
    let dodge = |b: f32, s: f32| if b <= 0.0 { 0.0 } else if s >= 1.0 { 1.0 } else { (b / (1.0 - s)).min(1.0) };
    let burn = |b: f32, s: f32| if b >= 1.0 { 1.0 } else if s <= 0.0 { 0.0 } else { 1.0 - ((1.0 - b) / s).min(1.0) };
    let hard = |b: f32, s: f32| if s <= 0.5 { b * 2.0 * s } else { let t = 2.0 * s - 1.0; b + t - b * t };
    match mode {
        b"mul " => sep(&|b, s| b * s),
        b"scrn" => sep(&|b, s| b + s - b * s),
        b"over" => sep(&|b, s| hard(s, b)),
        b"hLit" => sep(&hard),
        b"sLit" => sep(&|b, s| {
            if s <= 0.5 {
                b - (1.0 - 2.0 * s) * b * (1.0 - b)
            } else {
                let d = if b <= 0.25 { ((16.0 * b - 12.0) * b + 4.0) * b } else { b.sqrt() };
                b + (2.0 * s - 1.0) * (d - b)
            }
        }),
        b"dark" => sep(&|b, s| b.min(s)),
        b"lite" => sep(&|b, s| b.max(s)),
        b"diff" => sep(&|b, s| (b - s).abs()),
        b"smud" => sep(&|b, s| b + s - 2.0 * b * s),
        b"lddg" => sep(&|b, s| cl(b + s)),
        b"lbrn" => sep(&|b, s| cl(b + s - 1.0)),
        b"fsub" => sep(&|b, s| cl(b - s)),
        b"fdiv" => sep(&|b, s| if s <= 0.0 { 1.0 } else { cl(b / s) }),
        b"div " => sep(&dodge),
        b"idiv" => sep(&burn),
        b"vLit" => sep(&|b, s| if s <= 0.5 { burn(b, 2.0 * s) } else { dodge(b, 2.0 * s - 1.0) }),
        b"lLit" => sep(&|b, s| cl(b + 2.0 * s - 1.0)),
        b"pLit" => sep(&|b, s| if s <= 0.5 { b.min(2.0 * s) } else { b.max(2.0 * s - 1.0) }),
        b"hMix" => sep(&|b, s| if b + s >= 1.0 { 1.0 } else { 0.0 }),
        b"dkCl" => if lum(s) < lum(b) { s } else { b },
        b"lgCl" => if lum(s) > lum(b) { s } else { b },
        b"hue " => set_lum(set_sat(s, sat(b)), lum(b)),
        b"sat " => set_lum(set_sat(b, sat(s)), lum(b)),
        b"colr" => set_lum(s, lum(b)),
        b"lum " => set_lum(b, lum(s)),
        // normal, dissolve (drawn as normal), unknown
        _ => s,
    }
}

/// Source-over with a blend mode: `d` premultiplied, `cs` straight, `a` the layer's coverage.
fn blend_into(d: &mut [f32; 4], cs: [f32; 3], a: f32, mode: &[u8; 4], clamp: bool) {
    let ab = d[3];
    let cb = if ab > 0.0 { [d[0] / ab, d[1] / ab, d[2] / ab] } else { [0.0; 3] };
    let bl = if ab > 0.0 { blend(mode, cb, cs, clamp) } else { cs };
    for c in 0..3 {
        d[c] = a * (1.0 - ab) * cs[c] + a * ab * bl[c] + (1.0 - a) * d[c];
    }
    d[3] = a + ab * (1.0 - a);
}

/// A layer, or a layer's mask, that holds no pixels (an empty rectangle: a mask added and never painted,
/// say): the error `Source::open_psd_layer` gives for it, apart from a file that could not be read
/// (`downcast_ref::<NoPixels>()`). `outside`: what a mask is worth everywhere then (1 shows the whole layer,
/// 0 hides it); 0 for pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoPixels {
    pub id: u32,
    pub outside: f32,
}

impl std::fmt::Display for NoPixels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PSD: layer {} has no pixels", self.id)
    }
}

impl std::error::Error for NoPixels {}

/// Layer `id` alone, cut to its rectangle: its pixels (straight colours, nothing of its opacity, blend
/// mode, mask or clipping applied) or, `mask`, its layer mask (grey in the colours and in alpha, inverted
/// if the file says so). Returns the pixels, the rectangle in document coordinates (left, top, right,
/// bottom; it may reach outside the document; empty for a mask without pixels) and, for a mask, its value
/// outside the rectangle (0 or 1; 0 for pixels).
pub fn layer_alone(b: &[u8], id: u32, mask: bool) -> Result<(Pixels, [i32; 4], f32)> {
    let h = header(b)?;
    let s = sections(b, false)?;
    let colours = colour_count(h.mode)?;
    if !matches!(h.mode, 1 | 3 | 4 | 8) {
        bail!("PSD: the layers of this colour mode cannot be read");
    }
    let li = layer_info(s.layers, h.big);
    if li.is_empty() {
        bail!("PSD: this file has no layers");
    }
    let recs = records(li, h.big)?;
    let (_, r) = recs.iter().enumerate().find(|(i, _)| layer_id(&recs, *i) == id).ok_or_else(|| anyhow!("PSD: no layer {id}"))?;
    let read = |at: usize, n: usize| li.get(at..at + n).ok_or_else(|| anyhow!("PSD: layer data is truncated"));
    let depth = h.depth;
    // the rectangle, the pixel (straight rgba) at index k in it, the value outside it
    let (rect, at, outside): (Rect, Box<dyn Fn(usize) -> [f32; 4] + Sync>, f32) = if mask {
        let Some((mr, outside, flags)) = r.mask else { bail!("PSD: layer {id} has no mask") };
        let invert = flags & 4 != 0;
        let plane = match r.channels.iter().find(|c| c.0 == -2) {
            Some(&(_, at, n)) => channel(read(at, n)?, mr.width(), mr.height(), depth, h.big, h.blank_cap())?,
            None => Vec::new(),
        };
        let rect = if plane.is_empty() { Rect::default() } else { mr };
        let outside = outside as f32 / 255.0;
        let outside = if invert { 1.0 - outside } else { outside };
        let at = move |k: usize| {
            let v = sample(depth, &plane, k);
            let v = if invert { 1.0 - v } else { v };
            [v, v, v, v]
        };
        (rect, Box::new(at), outside)
    } else {
        let rect = r.rect;
        let (lw, lh) = (rect.width(), rect.height());
        let mut cols: Vec<Option<Vec<u8>>> = vec![None; colours];
        let mut alpha = None;
        for &(cid, at, n) in &r.channels {
            match cid {
                0..=3 if (cid as usize) < colours => cols[cid as usize] = Some(channel(read(at, n)?, lw, lh, depth, h.big, h.blank_cap())?),
                -1 => alpha = Some(channel(read(at, n)?, lw, lh, depth, h.big, h.blank_cap())?),
                _ => {}
            }
        }
        // a blank channel too big to hold: the layer has no pixels
        if cols.iter().flatten().chain(alpha.iter()).any(|p| is_blank_plane(p, lw, lh)) {
            cols = vec![None; colours];
        }
        let cols: Vec<Vec<u8>> = if cols.iter().all(|c| c.is_some()) { cols.into_iter().flatten().collect() } else { Vec::new() };
        let rect = if cols.is_empty() { Rect::default() } else { rect };
        let mode = h.mode;
        let at = move |k: usize| {
            let a = alpha.as_ref().map_or(1.0, |a| sample(depth, a, k));
            let c = to_rgb(mode, |c| cols.get(c).map_or(0.0, |pl| sample(depth, pl, k)));
            [c[0], c[1], c[2], a]
        };
        (rect, Box::new(at), 0.0)
    };
    let (w, ht) = (rect.width(), rect.height());
    let icc = s.icc.filter(|_| h.mode == MODE_RGB);
    let bounds = [rect.left, rect.top, rect.right, rect.bottom];
    if depth == 32 {
        let mut rgba = vec![0f32; w * ht * 4];
        rgba.par_chunks_mut((w * 4).max(1)).enumerate().for_each(|(y, out)| {
            for (x, o) in out.chunks_exact_mut(4).enumerate() {
                o.copy_from_slice(&at(y * w + x));
            }
        });
        return Ok((Pixels::Float(Decoded { width: w as u32, height: ht as u32, rgba, has_alpha: true, float: true, icc, space: None }), bounds, outside));
    }
    if depth == 8 {
        // 8 bits stay 8 bits (half the memory of 16: a 20 000 px layer is 0.7 GB less)
        let mut buf = vec![0u8; w * ht * 4];
        buf.par_chunks_mut((w * 4).max(1)).enumerate().for_each(|(y, out)| {
            for (x, o) in out.chunks_exact_mut(4).enumerate() {
                let p = at(y * w + x);
                for c in 0..4 {
                    o[c] = (p[c].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        });
        return Ok((Pixels::Packed(Packed { width: w as u32, height: ht as u32, samples: 4, sixteen: false, buf, icc, space: None }), bounds, outside));
    }
    let mut buf = vec![0u8; w * ht * 8];
    buf.par_chunks_mut((w * 8).max(1)).enumerate().for_each(|(y, out)| {
        for (x, o) in out.chunks_exact_mut(8).enumerate() {
            let p = at(y * w + x);
            for c in 0..4 {
                let v = (p[c].clamp(0.0, 1.0) * 65535.0).round() as u16;
                o[c * 2..c * 2 + 2].copy_from_slice(&v.to_be_bytes());
            }
        }
    });
    Ok((Pixels::Packed(Packed { width: w as u32, height: ht as u32, samples: 4, sixteen: true, buf, icc, space: None }), bounds, outside))
}

/// The image the layers make with the choices of `view` (the rest as in the file).
pub fn compose(b: &[u8], view: &PsdView) -> Result<Pixels> {
    compose_skipping(b, view).map(|c| c.0)
}

/// `compose`, and the names of the layers left out because their pixels do not read (damaged: a
/// size past what its data can make, data cut short). One such layer refused the whole file; now
/// the others are composed and the Read names it. When no layer is left to show, its error.
pub fn compose_skipping(b: &[u8], view: &PsdView) -> Result<(Pixels, Vec<String>)> {
    if let Some(id) = view.solo {
        return layer_alone(b, id, false).map(|r| (r.0, Vec::new()));
    }
    if let Some(id) = view.solo_mask {
        return layer_alone(b, id, true).map(|r| (r.0, Vec::new()));
    }
    let h = header(b)?;
    let s = sections(b, false)?;
    colour_count(h.mode)?;
    if !matches!(h.mode, 1 | 3 | 4 | 8) {
        bail!("PSD: the layers of this colour mode cannot be composed");
    }
    // the canvas the layers are composed on has the document's size: a damaged one (a height of
    // 2 399 141 889) asked for gigabytes and stopped the program, as the flattened image did
    super::canvas_from_data(&h, b.len().saturating_sub(s.image_at))?;
    let li = layer_info(s.layers, h.big);
    if li.is_empty() {
        bail!("PSD: this file has no layers");
    }
    let recs = records(li, h.big)?;
    let nodes = tree(&recs);
    // shown: the layer and every folder it is in
    let own: Vec<bool> = (0..recs.len()).map(|i| PsdView::get(&view.shown, layer_id(&recs, i)).unwrap_or(!recs[i].hidden)).collect();
    let mut shown = vec![false; recs.len()];
    fn mark(nodes: &[Node], own: &[bool], on: bool, shown: &mut [bool]) {
        for n in nodes {
            let i = n.index();
            shown[i] = on && own[i];
            if let Node::Folder(_, kids) = n {
                mark(kids, own, shown[i], shown);
            }
        }
    }
    mark(&nodes, &own, true, &mut shown);
    let colours = colour_count(h.mode)?;
    let read: Vec<Result<Option<Pix>>> = recs
        .par_iter()
        .enumerate()
        .map(|(i, r)| -> Result<Option<Pix>> {
            if !shown[i] || r.adjustment {
                return Ok(None);
            }
            let mut p = Pix::default();
            let (w, ht) = (r.rect.width(), r.rect.height());
            let mut cols: Vec<Option<Vec<u8>>> = vec![None; colours];
            for &(id, at, n) in &r.channels {
                let data = at.checked_add(n).and_then(|end| li.get(at..end)).ok_or_else(|| anyhow!("PSD: layer data is truncated"))?;
                match id {
                    0..=3 if (id as usize) < colours => cols[id as usize] = Some(channel(data, w, ht, h.depth, h.big, h.blank_cap())?),
                    -1 => p.alpha = Some(channel(data, w, ht, h.depth, h.big, h.blank_cap())?),
                    -2 => {
                        if let Some((mr, outside, flags)) = r.mask {
                            if PsdView::get(&view.masks, layer_id(&recs, i)).unwrap_or(flags & 2 == 0) {
                                let plane = channel(data, mr.width(), mr.height(), h.depth, h.big, h.blank_cap())?;
                                let density = r.mask_params.density.map_or(1.0, |d| d as f32 / 255.0);
                                p.mask = Some(MaskPix { rect: mr, plane, outside: outside as f32 / 255.0, invert: flags & 4 != 0, density });
                            }
                        }
                    }
                    _ => {}
                }
            }
            // a blank channel too big to hold: the layer draws nothing
            let blank = cols.iter().flatten().chain(p.alpha.iter()).any(|pl| is_blank_plane(pl, w, ht));
            if !blank && cols.iter().all(|c| c.is_some()) {
                p.colours = cols.into_iter().flatten().collect();
            }
            Ok(Some(p))
        })
        .collect();
    // a layer whose pixels do not read is left out, as if hidden, and named
    let mut skipped = Vec::new();
    let mut first = None;
    let pix: Vec<Option<Pix>> = read
        .into_iter()
        .enumerate()
        .map(|(i, p)| {
            p.unwrap_or_else(|e| {
                shown[i] = false;
                skipped.push(recs[i].name.clone());
                first.get_or_insert(e);
                None
            })
        })
        .collect();
    if let Some(e) = first.filter(|_| pix.iter().all(Option::is_none)) {
        return Err(e);
    }
    let ctx = Ctx { recs, pix, shown, depth: h.depth, mode: h.mode, width: h.width as usize };
    let (w, ht) = (h.width as usize, h.height as usize);
    let compose_row = |y: usize| {
        let mut row = vec![[0f32; 4]; w];
        ctx.draw(&nodes, y as i32, &mut row);
        // straight
        for p in &mut row {
            if p[3] > 0.0 {
                for c in 0..3 {
                    p[c] /= p[3];
                }
            }
        }
        row
    };
    let icc = s.icc.filter(|_| h.mode == MODE_RGB);
    if h.depth == 32 {
        let mut rgba = vec![0f32; w * ht * 4];
        rgba.par_chunks_mut(w * 4).enumerate().for_each(|(y, out)| {
            for (o, p) in out.chunks_exact_mut(4).zip(compose_row(y)) {
                o.copy_from_slice(&p);
            }
        });
        let has_alpha = rgba.par_chunks(4).any(|p| p[3] < 1.0);
        return Ok((Pixels::Float(Decoded { width: h.width, height: h.height, rgba, has_alpha, float: true, icc, space: None }), skipped));
    }
    let mut buf = vec![0u8; w * ht * 8];
    buf.par_chunks_mut(w * 8).enumerate().for_each(|(y, out)| {
        for (o, p) in out.chunks_exact_mut(8).zip(compose_row(y)) {
            for c in 0..4 {
                let v = (p[c].clamp(0.0, 1.0) * 65535.0).round() as u16;
                o[c * 2..c * 2 + 2].copy_from_slice(&v.to_be_bytes());
            }
        }
    });
    let has_alpha = buf.par_chunks(8).any(|p| u16::from_be_bytes([p[6], p[7]]) < 65535);
    let samples = if has_alpha {
        4
    } else {
        // opaque: rgb only (a quarter less memory)
        for i in 0..w * ht {
            buf.copy_within(i * 8..i * 8 + 6, i * 6);
        }
        buf.truncate(w * ht * 6);
        3
    };
    Ok((Pixels::Packed(Packed { width: h.width, height: h.height, samples, sixteen: true, buf, icc, space: None }), skipped))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::psd::tests::psd;

    /// A layer record and its raw channel data: `chans` (id, w × h samples, 8 bits).
    struct L<'a> {
        name: &'a str,
        id: u32,
        rect: (i32, i32, i32, i32),
        chans: Vec<(i16, Vec<u8>)>,
        blend: &'a [u8; 4],
        opacity: u8,
        clipping: bool,
        hidden: bool,
        section: Option<u32>,
        mask: Option<((i32, i32, i32, i32), u8)>,
    }

    fn layer<'a>(name: &'a str, id: u32, rect: (i32, i32, i32, i32), chans: Vec<(i16, Vec<u8>)>) -> L<'a> {
        L { name, id, rect, chans, blend: b"norm", opacity: 255, clipping: false, hidden: false, section: None, mask: None }
    }

    fn folder<'a>(name: &'a str, id: u32, section: u32, blend: &'a [u8; 4]) -> L<'a> {
        L { name, id, rect: (0, 0, 0, 0), chans: vec![], blend, opacity: 255, clipping: false, hidden: false, section: Some(section), mask: None }
    }

    /// Layer info (count, records, raw channel data), bottom layer first.
    fn layer_section(layers: &[L], merged_alpha: bool) -> Vec<u8> {
        let mut li = (if merged_alpha { -(layers.len() as i16) } else { layers.len() as i16 }).to_be_bytes().to_vec();
        for l in layers {
            let (t, le, b, r) = l.rect;
            for v in [t, le, b, r] {
                li.extend(v.to_be_bytes());
            }
            li.extend((l.chans.len() as u16).to_be_bytes());
            for (id, d) in &l.chans {
                li.extend(id.to_be_bytes());
                li.extend((d.len() as u32 + 2).to_be_bytes());
            }
            li.extend(b"8BIM");
            li.extend(l.blend);
            li.extend([l.opacity, l.clipping as u8, if l.hidden { 2 } else { 0 }, 0]);
            let mut extra = Vec::new();
            match l.mask {
                Some(((t, le, b, r), outside)) => {
                    extra.extend(20u32.to_be_bytes());
                    for v in [t, le, b, r] {
                        extra.extend(v.to_be_bytes());
                    }
                    extra.extend([outside, 0, 0, 0]);
                }
                None => extra.extend(0u32.to_be_bytes()),
            }
            extra.extend(0u32.to_be_bytes());
            // name "x" (Pascal, 4-byte padding), the real one in "luni"
            extra.extend([1, b'x', 0, 0]);
            let units: Vec<u16> = l.name.encode_utf16().collect();
            extra.extend(b"8BIMluni");
            extra.extend(((4 + units.len() * 2) as u32).to_be_bytes());
            extra.extend((units.len() as u32).to_be_bytes());
            for u in units {
                extra.extend(u.to_be_bytes());
            }
            extra.extend(b"8BIMlyid");
            extra.extend(4u32.to_be_bytes());
            extra.extend(l.id.to_be_bytes());
            if let Some(s) = l.section {
                extra.extend(b"8BIMlsct");
                extra.extend(4u32.to_be_bytes());
                extra.extend(s.to_be_bytes());
            }
            li.extend((extra.len() as u32).to_be_bytes());
            li.extend(extra);
        }
        for l in layers {
            for (_, d) in &l.chans {
                li.extend(0u16.to_be_bytes());
                li.extend(d);
            }
        }
        let mut sec = (li.len() as u32).to_be_bytes().to_vec();
        sec.extend(li);
        sec
    }

    /// An RGB 8-bit file of `w` × 1 with these layers and a white composite.
    fn file(w: u32, layers: &[L]) -> Vec<u8> {
        let mut img = 0u16.to_be_bytes().to_vec();
        img.extend(vec![255u8; w as usize * 3]);
        psd(false, 3, w, 1, 8, MODE_RGB, &[], &layer_section(layers, false), &img)
    }

    fn rgb(p: &Pixels) -> Vec<[u8; 4]> {
        let Pixels::Packed(p) = p else { panic!("packed") };
        let mut out = vec![0f32; p.width as usize * 4];
        p.span(0, 0, &mut out);
        out.chunks(4).map(|c| c.iter().map(|v| (v * 255.0).round() as u8).collect::<Vec<_>>().try_into().unwrap()).collect()
    }

    /// 2 × 1: red background, a green layer (id 2) on the right pixel; the flattened image is
    /// white (not what the layers make: tells which one is shown).
    pub(crate) fn red_green_file() -> Vec<u8> {
        file(2, &[layer("Red", 1, (0, 0, 1, 2), solid(2, 255, 0, 0)), layer("Green", 2, (0, 1, 1, 2), solid(1, 0, 255, 0))])
    }

    /// 2 x 1: red background, a damaged layer "Broken" (id 2: 2^30 a side over one pixel's data), a green
    /// layer (id 3) on the right pixel; the flattened image is white.
    pub(crate) fn red_broken_green_file() -> Vec<u8> {
        file(
            2,
            &[
                layer("Red", 1, (0, 0, 1, 2), solid(2, 255, 0, 0)),
                layer("Broken", 2, (0, 0, 1 << 30, 1 << 30), solid(1, 0, 0, 255)),
                layer("Green", 3, (0, 1, 1, 2), solid(1, 0, 255, 0)),
            ],
        )
    }

    /// A view showing or hiding these layers.
    fn v(shown: &[(u32, bool)]) -> PsdView {
        PsdView { shown: shown.to_vec(), ..Default::default() }
    }

    fn solid(w: usize, r: u8, g: u8, b: u8) -> Vec<(i16, Vec<u8>)> {
        vec![(0, vec![r; w]), (1, vec![g; w]), (2, vec![b; w])]
    }

    /// A real file's layers, composed as in the file against its flattened image, then without
    /// its top layer: GEAR_COMP_TEST_PSD=path [GEAR_COMP_TEST_PSD_PNG=preview.png] cargo test --release -p
    /// adam-engine --lib psd::layers::tests::real_layers -- --ignored --nocapture
    #[test]
    #[ignore]
    fn real_layers() {
        let path = std::env::var("GEAR_COMP_TEST_PSD").expect("GEAR_COMP_TEST_PSD");
        let t = std::time::Instant::now();
        let list = layers_of_file(std::path::Path::new(&path)).unwrap();
        println!("list {:.2} s", t.elapsed().as_secs_f32());
        for l in &list {
            println!("{}{} id {} {}{}", "  ".repeat(l.depth), l.name, l.id, if l.visible { "shown" } else { "hidden" }, if l.rendered { "" } else { " (not rendered)" });
        }
        let b = std::fs::read(&path).unwrap();
        let merged = crate::psd::decode_packed(&b).unwrap().unwrap();
        let t = std::time::Instant::now();
        let Pixels::Packed(p) = compose(&b, &v(&[])).unwrap() else { panic!("packed") };
        println!("composed {:.1} s, alpha {}", t.elapsed().as_secs_f32(), p.has_alpha());
        let (w, h) = (p.width as usize, p.height as usize);
        let (mut a, mut c) = (vec![0f32; w * 4], vec![0f32; w * 4]);
        let (mut max, mut sum, mut off) = (0f32, 0f64, 0usize);
        for y in (0..h).step_by(7) {
            merged.span(y, 0, &mut a);
            p.span(y, 0, &mut c);
            for (x, y) in a.iter().zip(&c) {
                let d = (x - y).abs();
                max = max.max(d);
                sum += d as f64;
                off += (d > 2.0 / 255.0) as usize;
            }
        }
        println!("against the flattened image: max {:.4}, mean {:.6}, {} samples off by more than 2/255", max, sum / (w * h.div_ceil(7) * 4) as f64, off);
        if let (Ok(out), Some(top)) = (std::env::var("GEAR_COMP_TEST_PSD_PNG"), list.first()) {
            let Pixels::Packed(p) = compose(&b, &v(&[(top.id, !top.visible)])).unwrap() else { panic!() };
            let (tw, step) = (800usize, w / 800);
            let th = h / step;
            let mut rgb = Vec::with_capacity(tw * th * 3);
            let mut px = vec![0f32; 4];
            for y in 0..th {
                for x in 0..tw {
                    p.span(y * step, x * step, &mut px);
                    rgb.extend(px[..3].iter().map(|v| (v * px[3] * 255.0).round() as u8));
                }
            }
            let mut e = png::Encoder::new(std::fs::File::create(out).unwrap(), tw as u32, th as u32);
            e.set_color(png::ColorType::Rgb);
            e.write_header().unwrap().write_image_data(&rgb).unwrap();
        }
    }

    /// Mask parameters where the reference writes them (a pixel mask's density and feather right
    /// after the flags: these bytes are a file of its own), after the "real" mask's fields as some
    /// writers put them, absent, damaged.
    #[test]
    fn mask_parameters_are_read_where_they_are() {
        let hex = |s: &str| (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect::<Vec<u8>>();
        let reference = hex("00000104000000240000027a00000287ff1003ff0000000000000000");
        assert_eq!(MaskParams::read(&reference), MaskParams { density: Some(255), feather: Some(0.0), ..Default::default() });
        // density 128, feather 2.5: the bytes `encode` writes
        let p = MaskParams { density: Some(128), feather: Some(2.5), ..Default::default() };
        let mut m = reference[..18].to_vec();
        m.extend(p.encode());
        assert_eq!(MaskParams::read(&m), p);
        // after the real mask's flags, colour and rectangle, padded
        let all = MaskParams { density: Some(10), feather: Some(1.0), vector_density: Some(200), vector_feather: Some(3.0) };
        let mut m = reference[..18].to_vec();
        m.extend([0u8; 18]);
        m.extend(all.encode());
        m.extend([0, 0]);
        assert_eq!(MaskParams::read(&m), all);
        // the vector mask's only, after the flags
        let v = MaskParams { vector_density: Some(64), ..Default::default() };
        let mut m = reference[..18].to_vec();
        m.extend(v.encode());
        m.extend([0, 0]);
        assert_eq!(MaskParams::read(&m), v);
        // flag off, plain 20 bytes, truncated: none
        let mut off = reference.clone();
        off[17] = 0;
        assert_eq!(MaskParams::read(&off), MaskParams::default());
        assert_eq!(MaskParams::read(&hex("00000104000000240000027a00000287ff000000")), MaskParams::default());
        assert_eq!(MaskParams::read(&reference[..22]), MaskParams::default());
        assert!(MaskParams::default().encode().is_empty());
    }

    #[test]
    fn an_empty_mask_is_not_a_read_failure() {
        // a mask added and never painted: an empty rectangle, black (hide all) or white (reveal all) outside
        for (outside, worth) in [(0u8, 0.0f32), (255, 1.0)] {
            let mut top = layer("Black", 2, (0, 1, 1, 2), solid(1, 0, 0, 0));
            top.chans.push((-2, vec![]));
            top.mask = Some(((0, 0, 0, 0), outside));
            let f = file(2, &[layer("White", 1, (0, 0, 1, 2), solid(2, 255, 255, 255)), top]);
            let e = crate::Source::open_psd_layer(std::path::Path::new("x.psd"), &f, None, &PsdView::mask_alone(2)).err().expect("no pixels");
            assert_eq!(e.downcast_ref::<NoPixels>(), Some(&NoPixels { id: 2, outside: worth }));
            assert_eq!(e.to_string(), "PSD: layer 2 has no pixels");
            // a file cut short is another error
            let cut = &f[..f.len() - 12];
            let e = crate::Source::open_psd_layer(std::path::Path::new("x.psd"), cut, None, &PsdView::alone(2)).err().expect("cut short");
            assert!(e.downcast_ref::<NoPixels>().is_none(), "{e}");
        }
    }

    #[test]
    fn a_damaged_layer_size_is_an_error_not_a_crash() {
        // a layer's rectangle 2^30 a side over a pixel's data: refused, not 2^60 bytes asked for
        let f = file(2, &[layer("Huge", 1, (0, 0, 1 << 30, 1 << 30), solid(1, 255, 0, 0))]);
        let e = compose(&f, &v(&[])).err().expect("refused");
        assert!(format!("{e:#}").contains("damaged"), "{e:#}");
        // sides past what 32 bits hold
        let r = Rect { top: i32::MIN, left: i32::MIN, bottom: i32::MAX, right: i32::MAX };
        assert_eq!((r.width(), r.height()), (u32::MAX as usize, u32::MAX as usize));
        // a large layer whose channels hold no pixel data (an empty layer) opens, blank
        let empty = vec![(0, vec![]), (1, vec![]), (2, vec![])];
        assert!(compose(&file(2, &[layer("Empty", 1, (0, 0, 1000, 1000), empty)]), &v(&[])).is_ok());
        // 1-bit pixels are refused, not read as none (and then past their end)
        assert!(channel(&[0, 0, 0xff], 8, 1, 1, false, 1 << 26).is_err());
    }

    #[test]
    fn a_damaged_layer_is_left_out_and_named() {
        // red background, a damaged layer (2^30 a side over one pixel's data), a green layer on the right pixel
        let f = red_broken_green_file();
        let (p, skipped) = compose_skipping(&f, &v(&[])).unwrap();
        assert_eq!(rgb(&p), vec![[255, 0, 0, 255], [0, 255, 0, 255]]);
        assert_eq!(skipped, vec!["Broken".to_string()]);
        assert!(compose(&f, &v(&[(3, false)])).is_ok());
        // the good layers alone, and their thumbnails; the damaged one alone is an error
        assert!(layer_alone(&f, 1, false).is_ok() && layer_alone(&f, 3, false).is_ok());
        assert!(layer_alone(&f, 2, false).is_err());
        let path = std::env::temp_dir().join(format!("adam_psd_damaged_{}.psd", std::process::id()));
        std::fs::write(&path, &f).unwrap();
        let mut got = Vec::new();
        let done = thumbnails(&path, 2, |id, pic, _| {
            got.push((id, pic.is_some()));
            true
        });
        let _ = std::fs::remove_file(&path);
        done.unwrap();
        assert_eq!(got, vec![(3, true), (2, false), (1, true)]);
        // the only layer to show damaged: its error, not a blank image
        assert!(compose(&f, &v(&[(1, false), (3, false)])).is_err());
    }

    #[test]
    fn a_blank_layer_far_bigger_than_the_document_opens_without_its_rectangle() {
        // 32768 x 32768 over no pixel data at all would be 1 GB a channel for a 2 x 1 document:
        // nothing is allocated for it, and the file still opens (a layer may extend far beyond the
        // canvas), the layer drawing nothing
        let empty = vec![(0, vec![]), (1, vec![]), (2, vec![])];
        let f = file(2, &[layer("Red", 1, (0, 0, 1, 2), solid(2, 255, 0, 0)), layer("Blank", 2, (0, 0, 1 << 15, 1 << 15), empty)]);
        let p = compose(&f, &v(&[])).unwrap();
        assert_eq!(rgb(&p), vec![[255, 0, 0, 255], [255, 0, 0, 255]]);
        assert!(layer_alone(&f, 1, false).is_ok());
        // its thumbnail is left out, the others' go on
        let path = std::env::temp_dir().join(format!("adam_psd_blankbig_{}.psd", std::process::id()));
        std::fs::write(&path, &f).unwrap();
        let mut got = Vec::new();
        let done = thumbnails(&path, 2, |id, pic, _| {
            got.push((id, pic.is_some()));
            true
        });
        let _ = std::fs::remove_file(&path);
        done.unwrap();
        assert_eq!(got, vec![(2, false), (1, true)]);
    }

    #[test]
    fn a_thumbnail_channel_longer_than_the_file_is_skipped_not_allocated() {
        let mut f = file(2, &[layer("Red", 1, (0, 0, 1, 2), solid(2, 255, 0, 0))]);
        // the first channel's stored length (after the rectangle, the channel count and its id)
        let rect: Vec<u8> = [0i32, 0, 1, 2].iter().flat_map(|v| v.to_be_bytes()).collect();
        let at = f.windows(16).position(|w| w == rect.as_slice()).unwrap() + 16 + 2 + 2;
        f[at..at + 4].copy_from_slice(&0xFFFF_FFF0u32.to_be_bytes());
        let path = std::env::temp_dir().join(format!("adam_psd_longchan_{}.psd", std::process::id()));
        std::fs::write(&path, &f).unwrap();
        let mut got = Vec::new();
        let done = thumbnails(&path, 2, |id, pic, _| {
            got.push((id, pic.is_some()));
            true
        });
        let _ = std::fs::remove_file(&path);
        done.unwrap();
        assert_eq!(got, vec![(1, false)]);
    }

    #[test]
    fn a_layer_alone_and_its_mask() {
        // white background; a black layer on the right pixel only, masked off there
        let mut top = layer("Black", 2, (0, 1, 1, 2), solid(1, 0, 0, 0));
        top.opacity = 128;
        top.blend = b"mul ";
        top.chans.push((-2, vec![0]));
        top.mask = Some(((0, 1, 1, 2), 255));
        let f = file(2, &[layer("White", 1, (0, 0, 1, 2), solid(2, 255, 255, 255)), top]);
        // the pixels, nothing applied, cut to the layer's rectangle (the right pixel): opaque black
        let (p, rect, outside) = layer_alone(&f, 2, false).unwrap();
        assert_eq!((rgb(&p), rect, outside), (vec![[0, 0, 0, 255]], [1, 0, 2, 1], 0.0));
        // the mask: black inside its rectangle (the right pixel), white outside
        let (m, rect, outside) = layer_alone(&f, 2, true).unwrap();
        assert_eq!((rgb(&m), rect, outside), (vec![[0, 0, 0, 0]], [1, 0, 2, 1], 1.0));
        assert_eq!(rgb(&compose(&f, &PsdView::alone(2)).unwrap()), vec![[0, 0, 0, 255]]);
        assert!(compose(&f, &PsdView::mask_alone(1)).is_err(), "no mask on the background");
        assert!(!PsdView::alone(2).is_empty());
    }

    #[test]
    fn masks_can_be_turned_off_and_views_keep_only_changes() {
        // white background, black layer masked off on the right pixel
        let mut top = layer("Black", 2, (0, 0, 1, 2), solid(2, 0, 0, 0));
        top.chans.push((-2, vec![255]));
        top.mask = Some(((0, 0, 1, 1), 0));
        let f = file(2, &[layer("White", 1, (0, 0, 1, 2), solid(2, 255, 255, 255)), top]);
        let on = PsdView::default().with_shown(1, true);
        assert_eq!(rgb(&compose(&f, &on).unwrap()), vec![[0, 0, 0, 255], [255, 255, 255, 255]]);
        let off = on.clone().with_mask(2, false);
        assert_eq!(rgb(&compose(&f, &off).unwrap()), vec![[0, 0, 0, 255], [0, 0, 0, 255]], "mask off: the whole layer");
        let list = layers(&f).unwrap();
        assert_eq!(list[0].mask, Some(true));
        assert!(!off.mask_on(&list[0]) && !off.mask_on(&list[1]));
        // as in the file: nothing kept
        assert!(on.normalized(&list).is_empty());
        assert_eq!(off.normalized(&list), PsdView { masks: vec![(2, false)], ..Default::default() });
    }

    #[test]
    fn thumbnails_show_each_layer_over_the_document() {
        let mut top = layer("Green", 2, (0, 1, 1, 2), solid(1, 0, 255, 0));
        top.chans.push((-2, vec![0]));
        top.mask = Some(((0, 1, 1, 2), 255));
        let f = file(2, &[layer("Red", 1, (0, 0, 1, 2), solid(2, 255, 0, 0)), top]);
        let p = std::env::temp_dir().join(format!("adam_psd_thumbs_{}.psd", std::process::id()));
        std::fs::write(&p, &f).unwrap();
        let mut got = Vec::new();
        thumbnails(&p, 2, |id, pic, mask| {
            got.push((id, pic, mask));
            true
        })
        .unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), vec![2, 1], "top first");
        let green = got[0].1.as_ref().unwrap();
        assert_eq!((green.width, green.height), (2, 1));
        // left: transparent (checkerboard), right: green
        assert_eq!(&green.rgba[..4], &[204, 204, 204, 255]);
        assert_eq!(&green.rgba[4..], &[0, 255, 0, 255]);
        // mask: white outside its rectangle, black inside
        assert_eq!(got[0].2.as_ref().unwrap().rgba, vec![255, 255, 255, 255, 0, 0, 0, 255]);
        assert!(got[1].2.is_none());
    }

    #[test]
    fn the_layer_list_follows_the_layer_panel() {
        // bottom to top: background, folder end, inside, folder "Group"
        let ls = [
            layer("Background", 1, (0, 0, 1, 2), solid(2, 0, 0, 0)),
            folder("</Layer group>", 2, 3, b"norm"),
            layer("Inside é", 3, (0, 0, 1, 2), solid(2, 9, 9, 9)),
            folder("Group", 4, 1, b"pass"),
        ];
        let v = layers(&file(2, &ls)).unwrap();
        let got: Vec<(&str, usize, bool)> = v.iter().map(|l| (l.name.as_str(), l.depth, l.folder)).collect();
        assert_eq!(got, vec![("Group", 0, true), ("Inside é", 1, false), ("Background", 0, false)]);
        assert_eq!(v[1].id, 3);
    }

    #[test]
    fn hiding_a_layer_shows_what_is_below() {
        // red background, green layer on the right pixel only
        let mut top = layer("Green", 2, (0, 1, 1, 2), solid(1, 0, 255, 0));
        top.opacity = 255;
        let ls = [layer("Red", 1, (0, 0, 1, 2), solid(2, 255, 0, 0)), top];
        let f = file(2, &ls);
        assert_eq!(rgb(&compose(&f, &v(&[])).unwrap()), vec![[255, 0, 0, 255], [0, 255, 0, 255]]);
        assert_eq!(rgb(&compose(&f, &v(&[(2, false)])).unwrap()), vec![[255, 0, 0, 255], [255, 0, 0, 255]]);
        // the background hidden: transparent where nothing else is
        let Pixels::Packed(p) = compose(&f, &v(&[(1, false)])).unwrap() else { panic!() };
        assert!(p.has_alpha());
        assert_eq!(rgb(&Pixels::Packed(p))[0][3], 0);
    }

    #[test]
    fn opacity_masks_and_blend_modes() {
        // grey 128 background; a white layer at 50 % in multiply… screen; a mask hides its right pixel
        let mut top = layer("White", 2, (0, 0, 1, 2), solid(2, 255, 255, 255));
        top.blend = b"mul ";
        top.chans.push((-2, vec![255]));
        top.mask = Some(((0, 0, 1, 1), 0));
        let ls = [layer("Grey", 1, (0, 0, 1, 2), solid(2, 128, 128, 128)), top];
        let got = rgb(&compose(&file(2, &ls), &v(&[(1, true)])).unwrap());
        assert_eq!(got, vec![[128, 128, 128, 255], [128, 128, 128, 255]], "multiply by white: unchanged");
        let mut top = layer("Black", 2, (0, 0, 1, 2), solid(2, 0, 0, 0));
        top.opacity = 128;
        top.chans.push((-2, vec![255]));
        top.mask = Some(((0, 0, 1, 1), 0));
        let ls = [layer("White", 1, (0, 0, 1, 2), solid(2, 255, 255, 255)), top];
        let got = rgb(&compose(&file(2, &ls), &v(&[(1, true)])).unwrap());
        assert_eq!(got, vec![[127, 127, 127, 255], [255, 255, 255, 255]], "half black where the mask shows it");
    }

    #[test]
    fn clipped_layers_and_folders() {
        // left pixel only on the base; the clipped red layer covers both: only the left turns red
        let mut base = layer("Base", 2, (0, 0, 1, 1), solid(1, 0, 0, 255));
        base.chans.push((-1, vec![255]));
        let mut red = layer("Red", 3, (0, 0, 1, 2), solid(2, 255, 0, 0));
        red.clipping = true;
        let ls = [layer("White", 1, (0, 0, 1, 2), solid(2, 255, 255, 255)), base, red];
        let f = file(2, &ls);
        assert_eq!(rgb(&compose(&f, &v(&[(1, true)])).unwrap()), vec![[255, 0, 0, 255], [255, 255, 255, 255]]);
        // the base hidden: its clipped layer too
        assert_eq!(rgb(&compose(&f, &v(&[(2, false)])).unwrap()), vec![[255, 255, 255, 255], [255, 255, 255, 255]]);

        // a hidden folder hides its layers; shown again, they show
        let mut g = folder("Group", 4, 1, b"pass");
        g.hidden = true;
        let ls = [layer("White", 1, (0, 0, 1, 1), solid(1, 255, 255, 255)), folder("end", 2, 3, b"norm"), layer("Black", 3, (0, 0, 1, 1), solid(1, 0, 0, 0)), g];
        let f = file(1, &ls);
        assert_eq!(rgb(&compose(&f, &v(&[(1, true)])).unwrap()), vec![[255, 255, 255, 255]]);
        assert_eq!(rgb(&compose(&f, &v(&[(4, true)])).unwrap()), vec![[0, 0, 0, 255]]);
    }
}

#[cfg(test)]
mod style_tests {
    use super::*;

    #[test]
    fn drop_shadow_round_trip() {
        let ds = DropShadow {
            mode: *b"scrn",
            color: [10.0, 20.0, 30.0],
            opacity: 0.4,
            angle: 45.0,
            global: false,
            distance: 12.0,
            spread: 0.25,
            size: 8.0,
            knockout: true,
            on: true,
        };
        assert_eq!(DropShadow::from_effects(&ds.to_effects(), 90.0), Some(ds.clone()));
        let co = ColorOverlay { mode: *b"mul ", color: [200.0, 100.0, 50.0], opacity: 0.6, on: true };
        let both = effects_block(Some(&ds), Some(&co));
        assert_eq!(DropShadow::from_effects(&both, 90.0), Some(ds));
        assert_eq!(ColorOverlay::from_effects(&both), Some(co));
    }

    /// An effect switched off stays in the style, off (it was dropped: on reading, the layer had no
    /// style left to switch on); the style's master switch off reads every effect off.
    #[test]
    fn a_switched_off_effect_is_kept_off() {
        use super::super::descriptor::{encode, DVal};
        let ds = DropShadow { distance: 9.0, global: false, on: false, ..DropShadow::default() };
        let co = ColorOverlay { mode: *b"norm", color: [0.0, 0.0, 255.0], opacity: 0.5, on: false };
        let both = effects_block(Some(&ds), Some(&co));
        assert_eq!(DropShadow::from_effects(&both, 90.0), Some(ds.clone()));
        assert_eq!(ColorOverlay::from_effects(&both), Some(co.clone()));
        // one on, one off
        let on = DropShadow { on: true, ..ds.clone() };
        let mixed = effects_block(Some(&on), Some(&co));
        assert_eq!(DropShadow::from_effects(&mixed, 90.0), Some(on.clone()));
        assert_eq!(ColorOverlay::from_effects(&mixed), Some(co.clone()));
        // the master switch off
        let style = |master: bool, items: Vec<(String, DVal)>| {
            let mut all = vec![("masterFXSwitch".to_string(), DVal::Bool(master))];
            all.extend(items);
            let mut out = 0u32.to_be_bytes().to_vec();
            out.extend(encode(&DVal::Obj("null".into(), all)));
            out
        };
        let shadow = |on: bool, distance: f32| ("DrSh".to_string(), DropShadow { on, distance, global: false, ..DropShadow::default() }.descriptor());
        assert_eq!(
            DropShadow::from_effects(&style(false, vec![shadow(true, 9.0)]), 90.0),
            Some(DropShadow { on: false, distance: 9.0, global: false, ..DropShadow::default() })
        );
        // a list of shadows: the first one on, else the first one there; one not present is not there
        let list = |items: Vec<DVal>| ("dropShadowMulti".to_string(), DVal::List(items));
        let (a, b) = (shadow(false, 3.0).1, shadow(true, 4.0).1);
        assert_eq!(DropShadow::from_effects(&style(true, vec![list(vec![a.clone(), b])]), 90.0).map(|s| (s.distance, s.on)), Some((4.0, true)));
        assert_eq!(DropShadow::from_effects(&style(true, vec![list(vec![a.clone()])]), 90.0).map(|s| (s.distance, s.on)), Some((3.0, false)));
        let DVal::Obj(cls, mut items) = a else { panic!() };
        for (k, v) in items.iter_mut() {
            if k == "present" {
                *v = DVal::Bool(false);
            }
        }
        assert_eq!(DropShadow::from_effects(&style(true, vec![list(vec![DVal::Obj(cls, items)])]), 90.0), None);
    }
}
