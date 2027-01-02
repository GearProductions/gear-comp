//! OpenColorIO configs, transforms and views through gear-ocio.
//!
//! The viewer's display is a 3D LUT baked in a log domain (shaper) and applied by its shader; the
//! graph's transforms become the GPU stages of [`plan`].

pub mod ops;
pub mod plan;

use anyhow::{anyhow, Context, Result};
use gear_ocio::config::Config;
use gear_ocio::cpu::Processor;
use ops::{processor, run_parallel, Spec};
use std::path::Path;
use std::sync::Arc;

/// log2 shaper: t = (log2(x) - LO) / (HI - LO). Must match the shader.
pub const SHAPER_LO: f32 = -12.47; // log2(0.18) - 10 stops
pub const SHAPER_HI: f32 = 5.53; // log2(0.18) + 8 stops

pub struct Lut3d {
    pub size: u32,
    /// RGBA f32, index = ((b * n + g) * n + r) * 4: r varies fastest.
    pub data: Vec<f32>,
}

pub struct OcioDisplay {
    pub path: String,
    pub scene_linear: String,
    pub displays: Vec<(String, Vec<String>)>,
}

impl OcioDisplay {
    pub fn open(path: &Path) -> Result<Self> {
        let p = path.to_string_lossy().replace('\\', "/");
        let displays = displays(&*ops::config(&p)?);
        if displays.is_empty() {
            return Err(anyhow!("no display in the OCIO config"));
        }
        Ok(Self { scene_linear: ops::scene_linear(&p), path: p, displays })
    }

    pub fn default_display_view(&self) -> (String, String) {
        let (d, views) = &self.displays[0];
        (d.clone(), views.first().cloned().unwrap_or_default())
    }

    fn processor(&self, display: &str, view: &str) -> Result<Arc<Processor>> {
        processor(Some(&self.path), &view_spec(&self.path, display, view, false))
    }

    /// Applies display/view exactly on a small RGBA buffer (thumbnails).
    pub fn apply(&self, display: &str, view: &str, rgba: &mut [f32]) -> Result<()> {
        self.processor(display, view)?.apply_interleaved(rgba, 4);
        Ok(())
    }

    /// Bakes the 3D LUT scene_linear → display/view, `n` samples per axis.
    pub fn bake(&self, display: &str, view: &str, n: u32) -> Result<Lut3d> {
        let axis: Vec<f32> = (0..n).map(|i| (SHAPER_LO + i as f32 / (n - 1) as f32 * (SHAPER_HI - SHAPER_LO)).exp2()).collect();
        Ok(bake(&*self.processor(display, view)?, &axis))
    }
}

/// The active displays of a config, each with its active views.
fn displays(config: &Config) -> Vec<(String, Vec<String>)> {
    let views = |d| config.active_views(d, None).into_iter().map(|v| v.name).collect();
    config.active_displays().into_iter().map(|d| (d.name.clone(), views(d))).collect()
}

/// scene_linear → display / view, or back.
fn view_spec(config_path: &str, display: &str, view: &str, inverse: bool) -> Spec {
    Spec::DisplayView { src: ops::scene_linear(config_path), display: display.into(), view: view.into(), inverse }
}

/// `src` → `dst` (empty: the scene_linear role).
fn space_spec(config_path: &str, src: &str, dst: &str) -> Spec {
    let or_linear = |s: &str| if s.is_empty() { ops::scene_linear(config_path) } else { s.to_string() };
    Spec::ColorSpace { src: or_linear(src), dst: or_linear(dst) }
}

/// `p` on the cube whose values along each axis are `axis`, r fastest.
fn bake(p: &Processor, axis: &[f32]) -> Lut3d {
    let n = axis.len();
    let mut data: Vec<f32> = (0..n * n * n).flat_map(|i| [axis[i % n], axis[(i / n) % n], axis[i / (n * n)], 1.0]).collect();
    run_parallel(p, &mut data);
    Lut3d { size: n as u32, data }
}

/// Folders where Gear Comp's shipped files are looked for, in order: the exe's folder, the folder
/// around it when it is `bin` (a package: `bin/` beside `data/`), `Resources` in a macOS application
/// (`Contents/MacOS` holds the programs, `Contents/Resources` their files), the `GEAR_COMP_INSTALL` variable, then
/// an `Adam-install` folder beside one of the exe's parent folders (development builds, whose folder
/// has no `data/` next to the exe).
pub fn install_roots() -> Vec<std::path::PathBuf> {
    let exe = std::env::current_exe().ok();
    roots_of(exe.as_deref().and_then(|e| e.parent()), std::env::var_os("GEAR_COMP_INSTALL"))
}

fn roots_of(exe_dir: Option<&std::path::Path>, install: Option<std::ffi::OsString>) -> Vec<std::path::PathBuf> {
    let mut r = Vec::new();
    r.extend(exe_dir.map(|d| d.to_path_buf()));
    r.extend(exe_dir.filter(|d| d.ends_with("bin")).and_then(|d| d.parent()).map(|d| d.to_path_buf()));
    r.extend(exe_dir.filter(|d| d.ends_with("Contents/MacOS")).and_then(|d| d.parent()).map(|d| d.join("Resources")));
    if let Some(p) = install.filter(|p| !p.is_empty()) {
        r.push(std::path::PathBuf::from(p));
    }
    if let Some(d) = exe_dir {
        r.extend(d.ancestors().skip(1).map(|a| a.join("Adam-install")).find(|p| p.is_dir()));
    }
    r
}

// The render executable runs one job per process. Register its explicit config once, before
// any graph readers or workers run, without modifying the environment of the host application.
static PROCESS_CONFIG: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Set the process default at CLI startup. A second initialization returns the rejected path.
/// Applications rendering several jobs in one process should pass per-write settings as usual.
pub fn set_process_config(path: String) -> Result<(), String> {
    PROCESS_CONFIG.set(path)
}

/// Config path: explicit argument, process default, OCIO variable, then the config shipped with Gear Comp.
pub fn find_config(explicit: Option<&str>) -> Option<String> {
    if let Some(p) = explicit {
        return Some(p.to_string());
    }
    if let Some(p) = PROCESS_CONFIG.get() {
        return Some(p.clone());
    }
    if let Ok(p) = std::env::var("OCIO") {
        if !p.is_empty() {
            return Some(p);
        }
    }
    // copy shipped with Gear Comp
    install_roots()
        .into_iter()
        .map(|d| d.join("data/ocio/config.ocio"))
        .find(|p| p.is_file())
        .map(|p| p.to_string_lossy().replace('\\', "/"))
}

pub fn open_default(explicit: Option<&str>) -> Result<OcioDisplay> {
    let p = find_config(explicit).context("no OCIO config found")?;
    OcioDisplay::open(Path::new(&p))
}

/// Applies exactly (no LUT) the scene_linear → display/view transform
/// on an RGBA f32 buffer, on all cores.
pub fn apply_display_parallel(config_path: &str, display: &str, view: &str, rgba: &mut [f32]) -> Result<()> {
    transform_display(config_path, display, view, false, rgba)
}

/// Applies the `display` / `view` view (or its inverse: display codes → scene_linear)
/// to rgba pixels, on all cores.
pub fn transform_display(config_path: &str, display: &str, view: &str, inverse: bool, rgba: &mut [f32]) -> Result<()> {
    ops::apply_parallel(Some(config_path), &view_spec(config_path, display, view, inverse), rgba)
}

/// 3D LUT `src` colour space → `dst` (empty: the scene_linear role) on the [0, 1]³ cube (file
/// values of 8 / 16-bit images), `n` samples per axis, r fastest. Values outside are clamped by
/// the user (like the 0..1 range of the config's "Output - …" spaces).
pub fn bake_colorspace(config_path: &str, src: &str, dst: &str, n: u32) -> Result<Lut3d> {
    Ok(bake(&*processor(Some(config_path), &space_spec(config_path, src, dst))?, &unit_axis(n)))
}

/// 3D LUT that undoes the ACES view of `display`: the file values of an image made for that display
/// ([0, 1]³ cube, `n` samples per axis, r fastest) → scene_linear, so that the same view shows them
/// back as they are. An error when the config has no such display, or no ACES view for it.
pub fn bake_undo_aces_view(config_path: &str, display: &str, n: u32) -> Result<Lut3d> {
    let (display, views) = displays(&*ops::config(config_path)?)
        .into_iter()
        .find(|(d, _)| d.eq_ignore_ascii_case(display))
        .ok_or_else(|| anyhow!("no display “{display}” in the OCIO config"))?;
    let view = views.iter().find(|v| v.starts_with("ACES")).ok_or_else(|| anyhow!("no ACES view for the display “{display}” in the OCIO config"))?;
    Ok(bake(&*processor(Some(config_path), &view_spec(config_path, &display, view, true))?, &unit_axis(n)))
}

/// `n` values from 0 to 1, evenly spaced.
fn unit_axis(n: u32) -> Vec<f32> {
    let step = 1.0 / (n - 1) as f32;
    (0..n).map(|i| i as f32 * step).collect()
}

/// Exact `src` → `dst` (empty: scene_linear) conversion of rgba pixels, on all cores.
pub fn transform_colorspace(config_path: &str, src: &str, dst: &str, rgba: &mut [f32]) -> Result<()> {
    ops::apply_parallel(Some(config_path), &space_spec(config_path, src, dst), rgba)
}

/// Default view of the config (display, view).
pub fn default_display_view(config_path: &str) -> Option<(String, String)> {
    OcioDisplay::open(Path::new(config_path)).ok().map(|o| o.default_display_view())
}

#[cfg(test)]
mod tests {
    use super::roots_of;
    use std::path::{Path, PathBuf};

    #[test]
    fn a_package_keeps_its_files_beside_bin() {
        let package = Path::new("somewhere").join("package");
        let roots = |exe_dir: &str, install: &str| roots_of(Some(&package.join(exe_dir)), Some(install.into()));
        assert_eq!(roots("bin", ""), [package.join("bin"), package.clone()]);
        assert_eq!(roots("bin", "own"), [package.join("bin"), package.clone(), PathBuf::from("own")]);
        assert_eq!(roots("tools", ""), [package.join("tools")]);
    }

    #[test]
    fn a_macos_application_keeps_its_files_in_resources() {
        let contents = Path::new("Applications").join("Gear Comp.app").join("Contents");
        assert_eq!(roots_of(Some(&contents.join("MacOS")), None), [contents.join("MacOS"), contents.join("Resources")]);
    }
}
