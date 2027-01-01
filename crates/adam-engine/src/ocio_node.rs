//! OCIO node: OpenColorIO in the graph, one node with four modes named after OpenColorIO's own
//! transforms (OCIOColorSpace, OCIOFileTransform, OCIOCDLTransform, OCIODisplay).
//!
//! - ColorSpace: colour space `src` → `dst` of the config (default ACEScg → ACEScg: identity;
//!   the graph's scene-linear space is ACEScg);
//! - File: a LUT or CDL file (.cube, .3dl, .csp, .clf, .spi1d, .spi3d, .cc, .ccc, .cdl…);
//! - Cdl: ASC CDL slope / offset / power / saturation (animatable knobs);
//! - Display: colour space `src` → a display / view (baked, see below).
//!
//! The transform runs on the GPU (`k_ocio`) as the stages of `adam_ocio::plan`: an exact matrix
//! for linear conversions, dense curves for log / gamma / 1D LUT parts, the file's own data for
//! a 3D LUT file, a sampled 3D LUT only for what remains (tone mapping of views…). A missing
//! LUT file or an unknown colour space lets the image through unchanged; the panel shows why.
//! Unpremultiply (default on): rgb ÷ alpha where alpha > 0, transform, × alpha.

use crate::{Engine, Node};
use adam_ocio::ops::{Interp, Spec};
use adam_ocio::plan::{self, Plan, Shaper};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Saved as a word ("colorspace", "file", "cdl", "display"), as the first OCIO node of the
/// studio builds wrote its mode: their scenes open unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OcioMode {
    #[default]
    ColorSpace,
    File,
    Cdl,
    Display,
}

impl serde::Serialize for OcioMode {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.key())
    }
}

impl<'de> serde::Deserialize<'de> for OcioMode {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        OcioMode::ALL.into_iter().find(|m| m.key().eq_ignore_ascii_case(&s)).ok_or_else(|| serde::de::Error::custom(format!("unknown OCIO mode {s:?}")))
    }
}

impl OcioMode {
    /// Word saved in scenes.
    pub fn key(self) -> &'static str {
        match self {
            OcioMode::ColorSpace => "colorspace",
            OcioMode::File => "file",
            OcioMode::Cdl => "cdl",
            OcioMode::Display => "display",
        }
    }

    pub const ALL: [OcioMode; 4] = [OcioMode::ColorSpace, OcioMode::File, OcioMode::Cdl, OcioMode::Display];

    /// Node label (named after OpenColorIO's transforms).
    pub fn label(self) -> &'static str {
        match self {
            OcioMode::ColorSpace => "OCIOColorSpace",
            OcioMode::File => "OCIOFileTransform",
            OcioMode::Cdl => "OCIOCDLTransform",
            OcioMode::Display => "OCIODisplay",
        }
    }

    /// Name in the panel.
    pub fn name(self) -> &'static str {
        match self {
            OcioMode::ColorSpace => "Colour space",
            OcioMode::File => "LUT / CDL file",
            OcioMode::Cdl => "CDL",
            OcioMode::Display => "Display / view",
        }
    }
}

/// LUT interpolation (OCIO's).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum OcioInterp {
    #[default]
    Default,
    Nearest,
    Linear,
    Tetrahedral,
}

impl OcioInterp {
    pub const ALL: [OcioInterp; 4] = [OcioInterp::Default, OcioInterp::Nearest, OcioInterp::Linear, OcioInterp::Tetrahedral];

    pub fn name(self) -> &'static str {
        match self {
            OcioInterp::Default => "default",
            OcioInterp::Nearest => "nearest",
            OcioInterp::Linear => "linear",
            OcioInterp::Tetrahedral => "tetrahedral",
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct OcioParams {
    pub mode: OcioMode,
    /// Input colour space (ColorSpace and Display modes).
    pub src: String,
    /// Output colour space (ColorSpace mode).
    pub dst: String,
    /// Display and view (Display mode).
    pub display: String,
    pub view: String,
    /// LUT / CDL file (File mode), the correction of a .ccc / .cdl collection (empty: the first).
    pub file: String,
    pub cccid: String,
    pub interp: OcioInterp,
    /// ASC CDL (Cdl mode).
    pub slope: [f32; 3],
    pub offset: [f32; 3],
    pub power: [f32; 3],
    pub saturation: f32,
    /// The inverse transform (ColorSpace mode: `dst` → `src`).
    pub inverse: bool,
    /// rgb ÷ alpha (where alpha > 0) before the transform, × alpha after.
    pub unpremult: bool,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for OcioParams {
    fn default() -> Self {
        OcioParams {
            mode: OcioMode::ColorSpace,
            src: "ACEScg".into(),
            dst: "ACEScg".into(),
            display: String::new(),
            view: String::new(),
            file: String::new(),
            cccid: String::new(),
            interp: OcioInterp::Default,
            slope: [1.0; 3],
            offset: [0.0; 3],
            power: [1.0; 3],
            saturation: 1.0,
            inverse: false,
            unpremult: true,
            mix: 1.0,
            mask_invert: false,
        }
    }
}

/// The config used by the graph: the same as the viewer's (OCIO variable, else the copy
/// shipped with Gear Comp), looked up once.
pub fn config_path() -> Option<String> {
    static C: OnceLock<Option<String>> = OnceLock::new();
    C.get_or_init(|| adam_ocio::find_config(None)).clone()
}

impl OcioParams {
    /// A node of `mode` with its defaults.
    pub fn with_mode(mode: OcioMode) -> Self {
        OcioParams { mode, ..Default::default() }
    }

    /// The OCIO transform the settings describe.
    pub fn spec(&self) -> Spec {
        let f = |v: [f32; 3]| v.map(|x| x as f64);
        // an empty colour space is the config's scene_linear role (the graph's working space)
        let space = |s: &String| {
            if s.is_empty() {
                config_path().map(|c| adam_ocio::ops::scene_linear(&c)).unwrap_or_else(|| "ACEScg".into())
            } else {
                s.clone()
            }
        };
        let (src, dst) = (space(&self.src), space(&self.dst));
        match self.mode {
            OcioMode::ColorSpace if self.inverse => Spec::ColorSpace { src: dst, dst: src },
            OcioMode::ColorSpace => Spec::ColorSpace { src, dst },
            OcioMode::File => Spec::File {
                path: self.file_path(),
                cccid: self.cccid.clone(),
                interp: match self.interp {
                    OcioInterp::Default => Interp::Default,
                    OcioInterp::Nearest => Interp::Nearest,
                    OcioInterp::Linear => Interp::Linear,
                    OcioInterp::Tetrahedral => Interp::Tetrahedral,
                },
                inverse: self.inverse,
            },
            OcioMode::Cdl => Spec::Cdl { slope: f(self.slope), offset: f(self.offset), power: f(self.power), sat: self.saturation as f64, inverse: self.inverse },
            OcioMode::Display => Spec::DisplayView { src, display: self.display.clone(), view: self.view.clone(), inverse: self.inverse },
        }
    }

    /// The LUT / CDL file as this workstation opens it (`paths::resolve`: shares, variables, and
    /// a network machine that is not trusted refused).
    pub fn file_path(&self) -> String {
        if self.file.is_empty() {
            return String::new();
        }
        crate::paths::resolve(&self.file, None)
    }

    /// Date and size of the LUT file (File mode): a file changed on disk is read again and the
    /// node's cached tiles are not reused.
    pub fn file_stamp(&self) -> String {
        if self.mode != OcioMode::File {
            return String::new();
        }
        let file = self.file_path();
        let resolved = || {
            let cfg = adam_ocio::ops::config(&config_path()?).ok()?;
            let path = cfg.find_file(&file).ok()?;
            // Inside an archive the file on disk is the config itself.
            Some(if path.is_file() { path } else { cfg.source.clone().into() })
        };
        let path = std::path::Path::new(&file);
        let relative = path.is_relative() && !file.starts_with(crate::paths::BLOCKED);
        let found = if relative { resolved() } else { None };
        match std::fs::metadata(found.as_deref().unwrap_or(path)) {
            Ok(m) => format!("{:?}|{}", m.modified().ok(), m.len()),
            Err(_) => "missing".into(),
        }
    }
}

/// A transform ready for the kernel: its plan and its tables as aux words.
pub struct Prepared {
    pub plan: Plan,
    pub pre: Option<Arc<Vec<u32>>>,
    pub post: Option<Arc<Vec<u32>>>,
    pub lut: Option<Arc<Vec<u32>>>,
    /// The GPU stages in words ("exact matrix"…).
    pub desc: String,
}

fn words(v: &[f32]) -> Arc<Vec<u32>> {
    Arc::new(v.iter().map(|x| x.to_bits()).collect())
}

/// The prepared transform of `p` (cached: plans of the latest settings; a file is read again
/// when it changes). Err: why the node lets the image through.
pub fn prepare(p: &OcioParams) -> Arc<Result<Prepared, String>> {
    prepare_stamped(p, &p.file_stamp())
}

/// `prepare` with the file's stamp given by the caller (`file_stamp` looks the file up on disk;
/// the interface learns it another way).
pub fn prepare_stamped(p: &OcioParams, stamp: &str) -> Arc<Result<Prepared, String>> {
    let cfg = config_path();
    let spec = p.spec();
    let key = plan_key(cfg.as_deref(), &spec, stamp);
    if let Some(r) = plan_cached(&key) {
        return r;
    }
    let r = Arc::new(build(cfg.as_deref(), &spec));
    if let Err(e) = r.as_ref() {
        eprintln!("OCIO node: {e} — image passed through");
    }
    let mut c = plan_cache().lock().unwrap();
    // animated CDLs make one plan per value: keep the latest ones only
    if c.len() >= 16 {
        c.clear();
    }
    c.insert(key, r.clone());
    r
}

type PlanCache = Mutex<HashMap<String, Arc<Result<Prepared, String>>>>;

fn plan_cache() -> &'static PlanCache {
    static CACHE: OnceLock<PlanCache> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

fn plan_key(cfg: Option<&str>, spec: &Spec, stamp: &str) -> String {
    format!("{cfg:?}|{spec:?}|{stamp}")
}

fn plan_cached(key: &str) -> Option<Arc<Result<Prepared, String>>> {
    plan_cache().lock().unwrap().get(key).cloned()
}

/// `prepare_stamped` for the interface's thread, which must not read a file: the plan when the
/// cache has it for this stamp; otherwise None, and a thread of its own builds it (reads and
/// parses the LUT) so that a later call finds it. One build at a time per plan.
pub fn prepare_background(p: &OcioParams, stamp: &str) -> Option<Arc<Result<Prepared, String>>> {
    static BUILDING: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    let cfg = config_path();
    let key = plan_key(cfg.as_deref(), &p.spec(), stamp);
    if let Some(r) = plan_cached(&key) {
        return Some(r);
    }
    {
        let mut g = BUILDING.lock().unwrap_or_else(|e| e.into_inner());
        if !g.get_or_insert_with(Default::default).insert(key.clone()) {
            return None;
        }
    }
    let (tp, ts, tkey) = (p.clone(), stamp.to_string(), key.clone());
    let spawned = std::thread::Builder::new().name("ocio-plan".into()).spawn(move || {
        let _ = prepare_stamped(&tp, &ts);
        if let Some(set) = BUILDING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            set.remove(&tkey);
        }
    });
    if spawned.is_err() {
        // no thread: built here after all, rather than never
        if let Some(set) = BUILDING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            set.remove(&key);
        }
        return Some(prepare_stamped(p, stamp));
    }
    None
}

/// `status` from `prepare_background`: None while the plan is being built on its thread.
pub fn status_background(p: &OcioParams, stamp: &str) -> Option<Result<String, String>> {
    prepare_background(p, stamp).map(|r| match r.as_ref() {
        Ok(pr) => Ok(pr.desc.clone()),
        Err(e) => Err(e.clone()),
    })
}

fn build(cfg: Option<&str>, spec: &Spec) -> Result<Prepared, String> {
    let plan = plan::build(cfg, spec, false).map_err(|e| e.to_string())?;
    Ok(Prepared {
        pre: plan.pre.as_ref().map(|c| words(&c.data)),
        post: plan.post.as_ref().map(|c| words(&c.data)),
        lut: plan.lut.as_ref().map(|l| words(&l.data)),
        desc: plan.describe(),
        plan,
    })
}

/// What the panel shows: the GPU stages, or why the image passes through.
pub fn status(p: &OcioParams) -> Result<String, String> {
    match prepare(p).as_ref() {
        Ok(pr) => Ok(pr.desc.clone()),
        Err(e) => Err(e.clone()),
    }
}

/// `status` for a caller that must not touch the disk itself (the interface's thread): the
/// file's stamp is `stamp`, as the caller learnt it (`issues::fs_state`), so the cache is asked
/// without a lookup of the file; a plan is only built, and the file read, when the cache has no
/// plan for that stamp.
pub fn status_stamped(p: &OcioParams, stamp: &str) -> Result<String, String> {
    match prepare_stamped(p, stamp).as_ref() {
        Ok(pr) => Ok(pr.desc.clone()),
        Err(e) => Err(e.clone()),
    }
}

/// Words of the kernel's header (see `k_ocio`); `offs`: aux offsets of the curves before,
/// the curves after and the 3D LUT.
pub fn header(pr: &Prepared, p: &OcioParams, offs: [u32; 3]) -> Vec<u32> {
    let plan = &pr.plan;
    let mut flags = 0u32;
    let mut h = vec![0u32; 23];
    if let Some(c) = &plan.pre {
        flags |= 1;
        h[14] = offs[0];
        h[15] = c.n as u32;
    }
    if let Some((m, b)) = &plan.matrix {
        flags |= 2;
        for k in 0..9 {
            h[2 + k] = m[k].to_bits();
        }
        for k in 0..3 {
            h[11 + k] = b[k].to_bits();
        }
    }
    if let Some(l) = &plan.lut {
        flags |= 4;
        if l.tetra {
            flags |= 64;
        }
        let (lo, hi) = match l.shaper {
            Shaper::Uniform { lo, hi } => (lo, hi),
            Shaper::Slog { lo, hi } => {
                flags |= 128;
                (lo, hi)
            }
        };
        if l.slog_out {
            flags |= 256;
        }
        h[18] = offs[2];
        h[19] = l.n as u32;
        h[20] = lo.to_bits();
        h[21] = hi.to_bits();
    }
    if let Some(c) = &plan.post {
        flags |= 8;
        h[16] = offs[1];
        h[17] = c.n as u32;
    }
    if p.unpremult {
        flags |= 16;
    }
    if p.mask_invert {
        flags |= 32;
    }
    h[0] = flags;
    h[1] = p.mix.to_bits();
    h[22] = plan::CURVE_S.to_bits();
    h
}

/// One pixel as the kernel computes it (`mask`: mask alpha, 1 without mask).
pub fn apply_pixel(plan: &Plan, p: &OcioParams, src: [f32; 4], mask: f32) -> [f32; 4] {
    let a = src[3];
    let unp = p.unpremult && a > 0.0;
    let mut v = [src[0], src[1], src[2]];
    if unp {
        v = v.map(|x| x / a);
    }
    v = plan.apply(v);
    if unp {
        v = v.map(|x| x * a);
    }
    let mut m = mask.clamp(0.0, 1.0);
    if p.mask_invert {
        m = 1.0 - m;
    }
    m *= p.mix.clamp(0.0, 1.0);
    if m <= 0.0 {
        src
    } else if m < 1.0 {
        [src[0] + (v[0] - src[0]) * m, src[1] + (v[1] - src[1]) * m, src[2] + (v[2] - src[2]) * m, a]
    } else {
        [v[0], v[1], v[2], a]
    }
}

impl Engine {
    /// Uploads the tables and the header of an OCIO node (after its inputs are evaluated):
    /// the header's aux offset. Tables are uploaded once per frame; if the header's upload
    /// restarted the aux buffer, the tables are uploaded again.
    pub(crate) fn ocio_push(&mut self, pr: &Prepared, p: &OcioParams) -> Option<u32> {
        for _ in 0..2 {
            let mut offs = [0u32; 3];
            for (k, t) in [&pr.pre, &pr.post, &pr.lut].into_iter().enumerate() {
                if let Some(t) = t {
                    offs[k] = self.push_aux_shared(t)?;
                }
            }
            let h = self.push_aux(&header(pr, p, offs))?;
            let kept = [&pr.pre, &pr.post, &pr.lut].into_iter().flatten().all(|t| self.aux_shared.contains_key(&(Arc::as_ptr(t) as usize)));
            if kept {
                return Some(h);
            }
        }
        None
    }
}

/// The same node settings in two configs can produce different tiles.
pub(crate) fn hash_extra(n: &Node) -> String {
    match &n.kind {
        crate::NodeKind::Ocio(p) => format!("{:?}|{}", config_path(), p.file_stamp()),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_identity_and_round_trip() {
        let p = OcioParams::default();
        assert_eq!(p.spec(), Spec::ColorSpace { src: "ACEScg".into(), dst: "ACEScg".into() });
        assert!(p.unpremult && p.mix == 1.0);
        // inverse colour space conversion swaps the spaces
        let q = OcioParams { dst: "ACEScct".into(), inverse: true, ..Default::default() };
        assert_eq!(q.spec(), Spec::ColorSpace { src: "ACEScct".into(), dst: "ACEScg".into() });
        // a scene with the node: saved and read back unchanged, old fields default
        let mut g = crate::Graph::default();
        let cdl = OcioParams { mode: OcioMode::Cdl, slope: [1.1, 1.0, 0.9], saturation: 0.8, ..Default::default() };
        g.add("OCIOCDLTransform1", crate::NodeKind::Ocio(Box::new(cdl.clone())), vec![None, None], [0.0, 0.0]);
        let text = g.to_ron_string();
        let back = crate::Graph::from_ron_str(&text).unwrap();
        let n = back.nodes.iter().flatten().next().unwrap();
        assert_eq!(n.kind, crate::NodeKind::Ocio(Box::new(cdl)));
        assert_eq!(n.kind.label(), "OCIOCDLTransform");
        assert_eq!(n.kind.input_names(), &["", "mask"]);
        let partial: OcioParams = ron::from_str("(mode: \"file\", file: \"a.cube\")").unwrap();
        assert_eq!(partial.mode, OcioMode::File);
        assert!(partial.unpremult && partial.saturation == 1.0);
    }

    /// A LUT on a network machine that is not trusted is never looked up.
    #[cfg(windows)]
    #[test]
    fn untrusted_network_lut_is_not_reached() {
        let p = OcioParams { mode: OcioMode::File, file: "//untrusted-lut-host/s/x.cube".into(), ..Default::default() };
        assert!(p.file_path().starts_with(crate::paths::BLOCKED));
        assert!(matches!(p.spec(), Spec::File { path, .. } if path.starts_with(crate::paths::BLOCKED)));
        assert_eq!(p.file_stamp(), "missing");
    }

    #[test]
    fn missing_file_passes_through_with_a_reason() {
        let p = OcioParams { mode: OcioMode::File, file: "no/such/lut.cube".into(), ..Default::default() };
        let e = status(&p).unwrap_err();
        assert!(e.contains("not found"), "{e}");
        assert_eq!(p.file_stamp(), "missing");
    }

    #[test]
    fn cdl_pixel_with_unpremult_mix_and_mask() {
        let p = OcioParams { mode: OcioMode::Cdl, slope: [2.0; 3], offset: [0.0; 3], ..Default::default() };
        let pr = prepare(&p);
        let pr = pr.as_ref().as_ref().unwrap();
        assert_eq!(pr.desc, "exact matrix");
        // slope 2 on a premultiplied pixel: (0.2 / 0.5 × 2) × 0.5
        let out = apply_pixel(&pr.plan, &p, [0.2, 0.1, 0.0, 0.5], 1.0);
        assert!((out[0] - 0.4).abs() < 1e-6 && (out[1] - 0.2).abs() < 1e-6 && out[3] == 0.5, "{out:?}");
        // half mask, then inverted mask at 1: unchanged
        let out = apply_pixel(&pr.plan, &p, [0.2, 0.1, 0.0, 1.0], 0.5);
        assert!((out[0] - 0.3).abs() < 1e-6, "{out:?}");
        let inv = OcioParams { mask_invert: true, ..p.clone() };
        assert_eq!(apply_pixel(&pr.plan, &inv, [0.2, 0.1, 0.0, 1.0], 1.0), [0.2, 0.1, 0.0, 1.0]);
        // header: matrix flag, unpremult, mix
        let h = header(pr, &p, [0; 3]);
        assert_eq!(h[0], 2 | 16);
        assert_eq!(f32::from_bits(h[1]), 1.0);
        assert_eq!(f32::from_bits(h[2]), 2.0);
    }

    /// A scene saved by the first OCIO node (mode as a word, no unpremult setting, no format
    /// version) opens with the same meaning: same mode, empty space = scene_linear, no unpremult.
    #[test]
    fn first_ocio_node_scenes_open_unchanged() {
        let zeros = "(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)";
        let node = |name: &str, kind: &str| format!("Some((name: \"{name}\", kind: {kind}, inputs: [None, None], params: {zeros}, disabled: false, pos: (0.0, 0.0)))");
        let text = format!(
            "(nodes: [{}, {}])",
            node("OCIO1", r#"Ocio((mode: "colorspace", src: "", dst: "ACEScct", display: "", view: "", inverse: false, range: "auto", mix: 0.5, mask_invert: true))"#),
            node("OCIO2", r#"Ocio((mode: "display", src: "", dst: "", display: "sRGB - Display", view: "ACES 2.0 - SDR 100 nits (Rec.709)", inverse: true, range: "auto", mix: 1.0, mask_invert: false))"#),
        );
        let g = crate::Graph::from_ron_str(&text).expect("scene of the first OCIO node");
        let get = |i: usize| match &g.get(i).unwrap().kind {
            crate::NodeKind::Ocio(p) => (**p).clone(),
            k => panic!("{k:?}"),
        };
        let (a, b) = (get(0), get(1));
        assert_eq!((a.mode, a.dst.as_str(), a.mix, a.mask_invert, a.unpremult), (OcioMode::ColorSpace, "ACEScct", 0.5, true, false));
        assert_eq!((b.mode, b.inverse, b.unpremult), (OcioMode::Display, true, false));
        // an empty source is the working space
        let Spec::ColorSpace { src, dst } = a.spec() else { panic!() };
        assert!(!src.is_empty() && dst == "ACEScct", "{src} → {dst}");
        // saved again: the mode stays a word, and a new scene keeps unpremult as set
        let saved = g.file_text().unwrap();
        assert!(saved.contains(r#"mode: "colorspace""#) && saved.contains(r#"mode: "display""#), "{saved}");
        let again = crate::Graph::from_ron_str(&saved).unwrap();
        let mut fresh = crate::Graph::default();
        fresh.add("OCIO3", crate::NodeKind::Ocio(Box::default()), vec![None, None], [0.0, 0.0]);
        let back = crate::Graph::from_ron_str(&fresh.file_text().unwrap()).unwrap();
        assert!(matches!(&back.get(0).unwrap().kind, crate::NodeKind::Ocio(p) if p.unpremult));
        assert!(matches!(&again.get(0).unwrap().kind, crate::NodeKind::Ocio(p) if !p.unpremult));
    }
}
