//! Files shipped with Gear Comp, in its install folder (next to the exe): standalone
//! Python with USD (`runtime/python`), data (`data/`: Flare PSFs, Caustics engine,
//! RAW camera database, OCIO config). No external dependency.
use std::path::PathBuf;

/// Where shipped files are looked for: see `adam_ocio::install_roots`.
fn roots() -> Vec<PathBuf> {
    adam_ocio::install_roots()
}

/// Shipped file or folder (`rel` relative to the install folder).
pub fn find(rel: &str) -> Option<PathBuf> {
    roots().into_iter().map(|d| d.join(rel)).find(|p| p.exists())
}

/// Gear Comp's Python (USD, numpy): `GEAR_COMP_PYTHON`, otherwise the one in the install folder
/// (`runtime/python/python.exe` on Windows, `runtime/python/bin/python3` elsewhere).
pub fn python() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("GEAR_COMP_PYTHON").map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(p);
    }
    find(if cfg!(windows) { "runtime/python/python.exe" } else { "runtime/python/bin/python3" })
}

/// The `site-packages` folder of a Python laid out like Gear Comp's (`Lib\site-packages` next to
/// python.exe on Windows, `lib/python3.X/site-packages` above `bin/` elsewhere).
pub fn site_packages(py: &std::path::Path) -> Option<PathBuf> {
    let dir = py.parent()?;
    if cfg!(windows) {
        return Some(dir.join("Lib").join("site-packages"));
    }
    let lib = dir.parent()?.join("lib");
    let mut v: Vec<PathBuf> = std::fs::read_dir(&lib).ok()?.flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("python3"))).collect();
    v.sort();
    v.pop().map(|p| p.join("site-packages"))
}

/// Python command isolated from the machine's environment (no PYTHONHOME / PYTHONPATH
/// from other software), without a console window.
pub fn python_command(py: &std::path::Path) -> std::process::Command {
    let mut cmd = std::process::Command::new(py);
    cmd.env_remove("PYTHONHOME").env_remove("PYTHONPATH").env_remove("PYTHONSTARTUP").env_remove("PXR_WORK_THREAD_LIMIT");
    adam_core::platform::no_console(&mut cmd);
    cmd
}

pub const PYTHON_MISSING: &str = "Gear Comp's Python not found (runtime/python in Gear Comp's folder): reinstall Gear Comp";
