//! OCIO in the graph: what a config offers (colour spaces with their families, categories
//! and aliases, roles, looks) and the exact CPU processors of the OCIO node and of the
//! Write's output colour space: colour space → colour space, a LUT / CDL file
//! (FileTransform), or ASC CDL values (CDLTransform), each forward or inverse.

use anyhow::{anyhow, Context, Result};
use gear_ocio::build;
use gear_ocio::config::{Config, Reference};
use gear_ocio::cpu::Processor;
use gear_ocio::formats;
use gear_ocio::ops::{invert_ops, Cdl, Op};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

/// One colour space of a config.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ColorSpaceInfo {
    pub name: String,
    /// Family path ("Utility/Linear" style, split on the config's family separator).
    pub family: String,
    pub categories: Vec<String>,
    pub aliases: Vec<String>,
    pub description: String,
    /// Non-colour data (no conversion applies).
    pub is_data: bool,
    /// Linear-light and scene-referred (OCIO's isColorSpaceLinear).
    pub linear: bool,
    /// Display-referred (output of a view transform).
    pub display: bool,
}

/// What the graph needs to know about a config.
#[derive(Clone, Debug, Default)]
pub struct ConfigInfo {
    pub path: String,
    pub name: String,
    pub family_separator: char,
    pub colorspaces: Vec<ColorSpaceInfo>,
    /// (role, colour space), e.g. ("scene_linear", "ACEScg").
    pub roles: Vec<(String, String)>,
    pub looks: Vec<String>,
    /// Active displays and their views.
    pub displays: Vec<(String, Vec<String>)>,
}

impl ConfigInfo {
    /// The colour space of `role`, if the config has it.
    pub fn role(&self, role: &str) -> Option<&str> {
        self.roles.iter().find(|(r, _)| r == role).map(|(_, c)| c.as_str())
    }

    /// The canonical name of `name` (itself, one of its aliases, or a role), if known.
    pub fn canonical(&self, name: &str) -> Option<&str> {
        if let Some(c) = self.colorspaces.iter().find(|c| c.name == name || c.aliases.iter().any(|a| a == name)) {
            return Some(&c.name);
        }
        let cs = self.role(name)?;
        self.colorspaces.iter().find(|c| c.name == cs).map(|c| c.name.as_str())
    }

    /// Colour spaces grouped by family (first level of the family path, "Other" without one),
    /// families in the order they first appear in the config.
    pub fn by_family(&self) -> Vec<(String, Vec<&ColorSpaceInfo>)> {
        let mut out: Vec<(String, Vec<&ColorSpaceInfo>)> = Vec::new();
        for c in &self.colorspaces {
            let fam = c.family.split(self.family_separator).find(|s| !s.is_empty()).unwrap_or("Other").to_string();
            match out.iter_mut().find(|(f, _)| *f == fam) {
                Some((_, v)) => v.push(c),
                None => out.push((fam, vec![c])),
            }
        }
        out
    }
}

/// A cache with few entries, read by every thread.
type Few<K, V> = Mutex<Vec<Kept<K, V>>>;
type Kept<K, V> = (K, Arc<V>);

/// The config at `path` (a file, a `.ocioz` archive or an `ocio://` name), read again when the file
/// has changed.
pub fn config(path: &str) -> Result<Arc<Config>> {
    static CONFIGS: Few<(String, Option<SystemTime>), Config> = Mutex::new(Vec::new());
    let p = path.replace('\\', "/");
    let time = if p.starts_with("ocio://") { None } else { std::fs::metadata(&p).and_then(|m| m.modified()).ok() };
    let mut configs = CONFIGS.lock().unwrap();
    if let Some((_, c)) = configs.iter().find(|((q, t), _)| *q == p && *t == time) {
        return Ok(c.clone());
    }
    let c = Arc::new(Config::load(&p).with_context(|| format!("OCIO config {p}"))?);
    configs.retain(|((q, _), _)| *q != p);
    configs.push(((p, time), c.clone()));
    Ok(c)
}

/// Colour spaces, roles and looks of the config at `path` (read once, shared by all threads).
pub fn config_info(path: &str) -> Result<Arc<ConfigInfo>> {
    static INFOS: Few<String, ConfigInfo> = Mutex::new(Vec::new());
    let p = path.replace('\\', "/");
    if let Some((_, i)) = INFOS.lock().unwrap().iter().find(|(k, _)| *k == p) {
        return Ok(i.clone());
    }
    let cfg = config(&p)?;
    let colorspaces = cfg.colorspaces.iter().filter(|c| !c.inactive).map(|c| ColorSpaceInfo {
        name: c.name.clone(),
        family: c.family.clone(),
        categories: c.categories.clone(),
        aliases: c.aliases.clone(),
        description: c.description.trim().to_string(),
        is_data: c.is_data,
        linear: build::is_linear(&cfg, c, Reference::Scene).unwrap_or(false),
        display: c.reference == Reference::Display,
    });
    // (OCIO's order)
    let mut roles: Vec<_> = cfg.roles.iter().map(|(r, c)| (r.to_lowercase(), c.clone())).collect();
    roles.sort();
    let info = Arc::new(ConfigInfo {
        path: p.clone(),
        name: cfg.name.clone(),
        family_separator: cfg.family_separator.unwrap_or('/'),
        colorspaces: colorspaces.collect(),
        roles,
        looks: cfg.looks.iter().map(|l| l.name.clone()).collect(),
        displays: crate::displays(&cfg),
    });
    INFOS.lock().unwrap().push((p, info.clone()));
    Ok(info)
}

/// The graph's scene-linear colour space (role scene_linear, ACEScg by default).
pub fn scene_linear(path: &str) -> String {
    config(path).ok().and_then(|c| c.role("scene_linear").map(|s| s.name.clone())).unwrap_or_else(|| "ACEScg".into())
}

/// LUT interpolation of a FileTransform (OCIO's names). `Default` is OCIO's choice (linear). A
/// `.clf` or `.ctf` that names its own keeps it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Interp {
    #[default]
    Default,
    Nearest,
    Linear,
    Tetrahedral,
}

impl Interp {
    fn ocio(self) -> gear_ocio::ops::Interp {
        match self {
            Interp::Default | Interp::Linear => gear_ocio::ops::Interp::Linear,
            Interp::Nearest => gear_ocio::ops::Interp::Nearest,
            Interp::Tetrahedral => gear_ocio::ops::Interp::Tetrahedral,
        }
    }
}

/// LUT and CDL file formats (FileTransform), as lowercase extensions.
pub fn lut_extensions() -> Vec<String> {
    formats::EXTENSIONS.map(String::from).to_vec()
}

/// One OCIO transform of the graph.
#[derive(Clone, Debug, PartialEq)]
pub enum Spec {
    /// Colour space `src` → colour space `dst` of the config.
    ColorSpace { src: String, dst: String },
    /// LUT or CDL file (.cube, .3dl, .csp, .clf, .spi1d, .spi3d, .cc, .ccc, .cdl…), `cccid`:
    /// the correction to take from a .ccc / .cdl collection (empty: the first).
    File { path: String, cccid: String, interp: Interp, inverse: bool },
    /// ASC CDL (no clamping: OCIO's default style): out = (in × slope + offset) ^ power, then
    /// saturation around Rec.709 luma.
    Cdl { slope: [f64; 3], offset: [f64; 3], power: [f64; 3], sat: f64, inverse: bool },
    /// Colour space `src` → display / view of the config (or back, `inverse`), like the viewer.
    DisplayView { src: String, display: String, view: String, inverse: bool },
}

impl Spec {
    /// Colour spaces and views need a config; files and CDLs do not.
    pub fn needs_config(&self) -> bool {
        matches!(self, Spec::ColorSpace { .. } | Spec::DisplayView { .. })
    }
}

fn read_file(cfg: Option<&Config>, path: &str, cccid: &str, interp: Interp) -> Result<Arc<Vec<Op>>> {
    let args = formats::FileArgs { cccid: cccid.into(), interp: interp.ocio(), ..Default::default() };
    match cfg {
        Some(cfg) => build::file(cfg, path, &args),
        None => formats::read(path.as_ref(), &args, &formats::no_reference),
    }
}

/// Slope, offset, power, saturation.
pub type CdlValues = ([f64; 3], [f64; 3], [f64; 3], f64);

/// The values of a CDL file (.cc, .ccc, .cdl; `cccid`: which correction of a collection, empty:
/// the first).
pub fn read_cdl(path: &str, cccid: &str) -> Result<CdlValues> {
    match &read_file(None, path, cccid, Interp::Default)?[..] {
        [Op::Cdl(c)] => Ok((c.slope, c.offset, c.power, c.sat)),
        _ => Err(anyhow!("{path}: not a CDL file")),
    }
}

/// OCIO's operations for `spec`, before any simplification (`config`: path of the config; required
/// for colour spaces, not for files and CDLs).
pub fn op_list(config: Option<&str>, spec: &Spec) -> Result<Vec<Op>> {
    let cfg = config.map(self::config).transpose()?;
    let mut ops = Vec::new();
    match spec {
        Spec::ColorSpace { src, dst } => {
            let cfg = cfg.ok_or_else(|| anyhow!("no OCIO config: colour space conversion unavailable"))?;
            build::colorspace_names(&mut ops, &cfg, src, dst, true)?;
        }
        Spec::DisplayView { src, display, view, inverse } => {
            let cfg = cfg.ok_or_else(|| anyhow!("no OCIO config: display transform unavailable"))?;
            build::display_view(&mut ops, &cfg, src, display, view, false, true, *inverse)?;
        }
        Spec::File { path, cccid, interp, inverse } => {
            if path.trim().is_empty() {
                return Err(anyhow!("no LUT file chosen"));
            }
            let p = path.replace('\\', "/");
            if cfg.is_none() && !std::path::Path::new(&p).is_file() {
                return Err(anyhow!("LUT file not found: {p}"));
            }
            ops = read_file(cfg.as_deref(), &p, cccid, *interp)?.to_vec();
            if *inverse {
                ops = invert_ops(&ops).with_context(|| p)?;
            }
        }
        Spec::Cdl { slope, offset, power, sat, inverse } => {
            let c = Cdl { slope: *slope, offset: *offset, power: *power, sat: *sat, clamp: false, inverse: *inverse };
            ops = c.ops(cfg.map_or(2, |c| c.version.0))?;
            ops.iter().try_for_each(Op::validate)?;
        }
    }
    clean_3d_luts(&mut ops);
    Ok(ops)
}

/// A 3D LUT's NaN count as 0 and its infinities as the largest number, as in OpenColorIO: four LUTs
/// of the ACES 1.0.3 config have NaN where no light gives the output colour.
fn clean_3d_luts(ops: &mut [Op]) {
    for op in ops {
        let Op::Lut3d(lut) = op else { continue };
        if lut.values.iter().flatten().any(|v| !v.is_finite()) {
            for v in Arc::make_mut(lut).values.iter_mut().flatten() {
                *v = if v.is_nan() { 0.0 } else { v.clamp(-f32::MAX, f32::MAX) };
            }
        }
    }
}

/// The CPU processor of `spec`. Those of a config are kept: an ACES 2.0 view takes milliseconds.
pub fn processor(config: Option<&str>, spec: &Spec) -> Result<Arc<Processor>> {
    static KEPT: Few<(Arc<Config>, Spec), Processor> = Mutex::new(Vec::new());
    let new = || Processor::new(&op_list(config, spec)?).map(Arc::new);
    let Some(cfg) = config.filter(|_| spec.needs_config()).map(self::config).transpose()? else { return new() };
    // (`config` gives another Arc once the file has changed)
    let find = |kept: &[Kept<(Arc<Config>, Spec), Processor>]| kept.iter().find(|((c, s), _)| Arc::ptr_eq(c, &cfg) && s == spec).map(|(_, p)| p.clone());
    if let Some(p) = find(&KEPT.lock().unwrap()) {
        return Ok(p);
    }
    let p = new()?;
    let mut kept = KEPT.lock().unwrap();
    if kept.len() == 16 {
        kept.remove(0);
    }
    kept.push(((cfg.clone(), spec.clone()), p.clone()));
    Ok(p)
}

/// Is the transform the identity (e.g. ACEScg → ACEScg)?
pub fn is_no_op(config: Option<&str>, spec: &Spec) -> Result<bool> {
    Ok(op_list(config, spec)?.iter().all(Op::is_identity))
}

/// Applies `spec` exactly to RGBA f32 pixels (alpha untouched), on all cores.
pub fn apply_parallel(config: Option<&str>, spec: &Spec, rgba: &mut [f32]) -> Result<()> {
    run_parallel(&*processor(config, spec)?, rgba);
    Ok(())
}

fn for_each_chunk(rgba: &mut [f32], apply: impl Fn(&mut [f32]) + Sync + Send) {
    let chunk = (rgba.len() / 4).div_ceil(rayon::current_num_threads() * 4).max(4096) * 4;
    rgba.par_chunks_mut(chunk).for_each(apply);
}

/// Applies a processor to RGBA pixels on all cores.
pub(crate) fn run_parallel(p: &Processor, rgba: &mut [f32]) {
    if !p.is_empty() {
        for_each_chunk(rgba, |part| p.apply_interleaved(part, 4));
    }
}

/// Scene-linear (the config's scene_linear role) → `out_space`, exactly, for a premultiplied
/// RGBA image (a Write's output colour space): colours are divided by alpha (when it is
/// above 0) before the transform and multiplied by it again after, unless the transform is
/// linear without offset (then premultiplication commutes with it and nothing is divided).
pub fn scene_to_space_premult(config: &str, out_space: &str, rgba: &mut [f32]) -> Result<()> {
    let spec = Spec::ColorSpace { src: scene_linear(config), dst: out_space.to_string() };
    let p = processor(Some(config), &spec)?;
    if p.is_empty() {
        return Ok(());
    }
    // a matrix without offset: T(rgb / a) × a = T(rgb), nothing to divide
    let commutes = crate::plan::affine_of(&p).is_some_and(|(_, b)| b.iter().all(|x| x.abs() < 1e-7));
    if commutes {
        run_parallel(&p, rgba);
        return Ok(());
    }
    // The interleaved processor changes RGB only. Keep the two passes on the
    // same worker as the transform and read the original alpha in place.
    for_each_chunk(rgba, |part| {
        for pixel in part.as_chunks_mut::<4>().0 {
            let a = pixel[3];
            if a > 0.0 {
                pixel[0] /= a;
                pixel[1] /= a;
                pixel[2] /= a;
            }
        }
        p.apply_interleaved(part, 4);
        for pixel in part.as_chunks_mut::<4>().0 {
            let a = pixel[3];
            if a > 0.0 {
                pixel[0] *= a;
                pixel[1] *= a;
                pixel[2] *= a;
            }
        }
    });
    Ok(())
}
