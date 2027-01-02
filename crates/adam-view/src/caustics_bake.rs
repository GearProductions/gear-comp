//! Caustics baking from Gear Comp: the GearCaustics engine (gc_job.py, reading the
//! USD scene, photon shooting) runs in Gear Comp's Python (USD and numpy shipped), as a
//! subprocess. Gear Comp writes the job, follows the status file, then connects the
//! baked texture to the Caustics node.

use crate::i18n::{fill, t};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Engine files (copied locally: ~32 processes import them, the network share refuses).
const ENGINE_FILES: [&str; 6] = ["gc_job.py", "gc_env.py", "gc_scene.py", "gc_bake.py", "gc_mirror.py", "gc_exr.py"];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum JobKind {
    Scan,
    Bake,
}

pub struct Job {
    pub node: usize,
    pub kind: JobKind,
    child: std::process::Child,
    status: PathBuf,
    log: PathBuf,
    pub out: Option<PathBuf>,
    pub started: Instant,
}

/// End of a job: node, type, result (or error message), texture written.
pub struct Done {
    pub node: usize,
    pub kind: JobKind,
    pub result: Result<Value, String>,
    pub out: Option<PathBuf>,
}

#[derive(Default)]
pub struct Runner {
    pub job: Option<Job>,
    /// Progress (0..1) and message of the current job.
    pub progress: (f32, String),
    /// A bake is waiting for the scene analysis to finish (lights).
    pub bake_after_scan: Option<usize>,
}

/// Gear Comp's GearCaustics engine folder (source: data/caustics): `GEAR_COMP_GEARCAUSTICS`,
/// otherwise the copy shipped with Gear Comp (data/caustics).
pub fn engine_src_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("GEAR_COMP_GEARCAUSTICS") {
        return PathBuf::from(d);
    }
    adam_engine::install::find("data/caustics").unwrap_or_else(|| PathBuf::from("data/caustics"))
}

/// Local GearCaustics folder (engine, jobs, scene cache, default bakes): `%LOCALAPPDATA%\GearCaustics`
/// on Windows, in Gear Comp's data folder elsewhere and in an isolated session (`--home`).
pub fn local_root() -> PathBuf {
    local_root_for(cfg!(windows), adam_core::platform::session_home().is_some(), std::env::var_os("LOCALAPPDATA").map(PathBuf::from), adam_core::platform::data_dir())
}

/// `local_root` from what it depends on: the system, an isolated session, `%LOCALAPPDATA%` and
/// Gear Comp's data folder.
fn local_root_for(windows: bool, isolated: bool, local_app_data: Option<PathBuf>, data_dir: PathBuf) -> PathBuf {
    if windows && !isolated {
        local_app_data.unwrap_or_else(std::env::temp_dir).join("GearCaustics")
    } else {
        data_dir.join("GearCaustics")
    }
}

/// Local copy of the engine, refreshed when a file changes.
fn engine_dir() -> std::io::Result<PathBuf> {
    let dst = local_root().join("engine");
    std::fs::create_dir_all(&dst)?;
    let src = engine_src_dir();
    for name in ENGINE_FILES {
        let (s, d) = (src.join(name), dst.join(name));
        let sm = std::fs::metadata(&s)?;
        let same = std::fs::metadata(&d).map(|dm| dm.len() == sm.len() && dm.modified().ok() == sm.modified().ok()).unwrap_or(false);
        if !same {
            std::fs::copy(&s, &d)?;
        }
    }
    Ok(dst)
}

/// Path written by the farm (render metadata) → this workstation's path (share table).
fn map_path(p: &str) -> String {
    adam_engine::paths::resolve(p, None)
}

/// The USD the render comes from (husk writes it into the EXR metadata). A render stitched
/// from tiles (itilestitch) or rewritten (oiiotool) loses it: the tiles, when still next to
/// it, are asked in its place.
pub fn usd_from_render(exr: &Path) -> Option<String> {
    usd_in(exr).or_else(|| tiles_of(exr).iter().find_map(|t| usd_in(t)))
}

fn usd_in(exr: &Path) -> Option<String> {
    let info = adam_exr::info(exr).ok()?;
    info.parts.iter().flat_map(|p| p.text_attributes.iter()).find(|(k, _)| k == "husk:usd_file").map(|(_, v)| map_path(v))
}

/// The first tiles of a stitched render (`<name>_tile_NNN.exr` next to it), if any are left.
fn tiles_of(exr: &Path) -> Vec<PathBuf> {
    let (Some(dir), Some(stem)) = (exr.parent(), exr.file_stem()) else { return Vec::new() };
    let prefix = format!("{}_tile_", stem.to_string_lossy()).to_lowercase();
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
            name.starts_with(&prefix) && name.ends_with(".exr")
        })
        .collect();
    v.sort();
    v.truncate(3);
    v
}

/// Render camera for an "image space" bake: worldToNDC and bake size.
pub fn camera_from_render(exr: &Path, draft: bool, map_res: u32) -> Option<Value> {
    let info = adam_exr::info(exr).ok()?;
    let find = |name: &str| info.parts.iter().flat_map(|p| p.matrices.iter()).find(|(k, _)| k == name).map(|(_, m)| *m);
    let m = find("worldToNDC")?;
    // a render rewritten after its tiles were stitched can carry worldToCamera under this name:
    // no perspective left, the bake would land outside the image
    if !is_projection(&m) || find("worldToCamera") == Some(m) {
        return None;
    }
    let dw = info.parts.first()?.display_window;
    let (w, h) = (dw.width() as u32, dw.height() as u32);
    let div = if draft { 4 } else { [1, 2, 4][map_res.min(2) as usize] };
    Some(json!({"M": m.to_vec(), "width": (w / div).max(1), "height": (h / div).max(1), "render_width": w, "render_height": h}))
}

/// A worldToNDC worth the name: a perspective one divides by depth (its last column is not
/// (0, 0, 0, 1)); an orthographic one is not rigid (it scales to the -1..1 square).
fn is_projection(m: &[f32; 16]) -> bool {
    let affine = m[3].abs() < 1e-6 && m[7].abs() < 1e-6 && m[11].abs() < 1e-6;
    if !affine {
        return true;
    }
    let row = |r: usize| (m[r * 4] * m[r * 4] + m[r * 4 + 1] * m[r * 4 + 1] + m[r * 4 + 2] * m[r * 4 + 2]).sqrt();
    !(0..3).all(|r| (row(r) - 1.0).abs() < 1e-3)
}

/// Bakes already done for this USD scene (the .json next to each texture), most recent first.
pub fn bakes_for_usd(usd: &str, dirs: &[PathBuf]) -> Vec<PathBuf> {
    let norm = |s: &str| adam_engine::paths::key(&map_path(s));
    let want = norm(usd);
    let mut found: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
    for d in dirs {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.extension().is_none_or(|x| x != "json") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else { continue };
            let Ok(v) = serde_json::from_str::<Value>(&text) else { continue };
            let exr = p.with_extension("exr");
            if v.get("usd").and_then(|u| u.as_str()).map(norm) == Some(want.clone()) && exr.is_file() {
                found.push((e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), exr));
            }
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0));
    found.into_iter().map(|f| f.1).collect()
}

impl Runner {
    pub fn busy(&self) -> bool {
        self.job.is_some()
    }

    /// Launches an engine job (`job`: the gc_job.py dictionary, without `status`).
    pub fn start(&mut self, node: usize, kind: JobKind, mut job: Value, out: Option<PathBuf>) -> Result<(), String> {
        if self.job.is_some() {
            return Err(t("a bake or a scan is already running").into());
        }
        let py = adam_engine::install::python().ok_or(t("Gear Comp's Python not found (runtime/python in Gear Comp's folder): reinstall Gear Comp"))?;
        let eng = engine_dir().map_err(|e| fill(t("GearCaustics engine ({}): {}"), &[&engine_src_dir().display(), &e]))?;
        let jobs = local_root().join("jobs");
        std::fs::create_dir_all(&jobs).map_err(|e| e.to_string())?;
        let tag = format!("adam_{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0));
        let status = jobs.join(format!("{tag}_status.json"));
        let log = jobs.join(format!("{tag}.log"));
        job["status"] = json!(status.to_string_lossy().replace('\\', "/"));
        let job_path = jobs.join(format!("{tag}.json"));
        std::fs::write(&job_path, job.to_string()).map_err(|e| e.to_string())?;
        if let Some(o) = &out {
            if let Some(d) = o.parent() {
                let _ = std::fs::create_dir_all(d);
            }
        }
        let logf = std::fs::File::create(&log).map_err(|e| e.to_string())?;
        let mut cmd = adam_engine::install::python_command(&py);
        // numpy from Gear Comp's Python (not from another Python installed on the machine)
        if let Some(sp) = adam_engine::install::site_packages(&py) {
            cmd.env("GEARCAUSTICS_VENDOR", sp);
        }
        // the engine's local folder, the same as ours whatever the system
        cmd.env("GEARCAUSTICS_LOCAL", local_root());
        cmd.arg(eng.join("gc_job.py")).arg(&job_path).stdout(logf.try_clone().map_err(|e| e.to_string())?).stderr(logf);
        let child = cmd.spawn().map_err(|e| fill(t("engine launch failed: {}"), &[&e]))?;
        self.progress = (0.0, t("starting").into());
        self.job = Some(Job { node, kind, child, status, log, out, started: Instant::now() });
        Ok(())
    }

    pub fn cancel(&mut self) {
        if let Some(mut j) = self.job.take() {
            let _ = j.child.kill();
        }
        self.bake_after_scan = None;
    }

    /// To call every frame: progress, and the finished job if any.
    pub fn poll(&mut self) -> Option<Done> {
        let job = self.job.as_mut()?;
        let read = |p: &Path| std::fs::read_to_string(p).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
        if let Some(st) = read(&job.status) {
            let frac = st.get("progress").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let msg = st.get("message").and_then(|v| v.as_str()).unwrap_or("").to_string();
            self.progress = (frac, msg);
        }
        let finished = matches!(job.child.try_wait(), Ok(Some(_)));
        if !finished {
            return None;
        }
        let job = self.job.take()?;
        let st = read(&job.status);
        let result = match st {
            Some(st) if st.get("state").and_then(|v| v.as_str()) == Some("done") => Ok(st.get("result").cloned().unwrap_or(Value::Null)),
            Some(st) => Err(fill(
                t("{} (log: {})"),
                &[&st.get("message").and_then(|v| v.as_str()).unwrap_or(t("error")), &job.log.display()],
            )),
            None => Err(fill(t("the engine wrote no status, see {}"), &[&job.log.display()])),
        };
        Some(Done { node: job.node, kind: job.kind, result, out: job.out })
    }
}

#[cfg(test)]
mod tests {
    use super::{is_projection, local_root_for};
    use std::path::{Path, PathBuf};

    /// An isolated session (`gear-comp --home`) keeps the caustics' engine, jobs and bakes in its
    /// own data folder, never in the user's `%LOCALAPPDATA%`.
    #[test]
    fn an_isolated_session_keeps_the_caustics_folder_in_its_home() {
        let user = Some(PathBuf::from("user-local"));
        let [_, data, _] = adam_core::platform::home_layout(Path::new("session"));
        assert_eq!(local_root_for(true, true, user.clone(), data.clone()), data.join("GearCaustics"));
        assert!(local_root_for(true, true, user.clone(), data.clone()).starts_with("session"));
        assert_eq!(local_root_for(false, true, user.clone(), data.clone()), data.join("GearCaustics"));
        // the user's own session: where it always was
        assert_eq!(local_root_for(true, false, user, data.clone()), Path::new("user-local").join("GearCaustics"));
    }

    /// The worldToNDC of the stitched render (a rigid worldToCamera) is refused; a perspective
    /// one and an orthographic one pass.
    #[test]
    fn broken_world_to_ndc_is_refused() {
        let rigid = [0.951, -0.0208, -0.3086, 0.0, 0.0157, 0.9997, -0.0191, 0.0, -0.3089, -0.0133, -0.951, 0.0, 24.5, -79.25, 967.1, 1.0];
        assert!(!is_projection(&rigid));
        let persp = [1.8, 0.0, 0.0, 0.0, 0.0, 1.8, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, -2.0, 0.0];
        assert!(is_projection(&persp));
        let ortho = [0.01, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, -0.001, 0.0, 0.0, 0.0, 0.0, 1.0];
        assert!(is_projection(&ortho));
    }
}
