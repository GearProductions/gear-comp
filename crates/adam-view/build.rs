//! The opening images (`assets/splash_fr.png`, `assets/splash_en.png`) are not in the
//! repository (`*.png` is ignored): they are embedded when present, otherwise the splash screen
//! draws a plain background. A fresh clone builds either way.
use std::path::PathBuf;

fn main() {
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("assets");
    for name in ["splash_fr.png", "splash_en.png"] {
        let src = dir.join(name);
        println!("cargo:rerun-if-changed={}", src.display());
        let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join(name);
        let bytes = std::fs::read(&src).unwrap_or_default();
        if bytes.is_empty() {
            println!("cargo:warning=assets/{name} missing: splash screen without its image");
        }
        std::fs::write(out, bytes).unwrap();
    }

    commit();

    if std::env::var("TARGET").unwrap_or_default().contains("windows-msvc") {
        println!("cargo:rustc-link-arg=/STACK:33554432");
    }
}

/// The commit the program is built from, for what it writes about itself (a window capture's
/// capture.json): GEAR_COMP_GIT_COMMIT when the build gives one, else asked of git, else none.
///
/// Built again whenever HEAD can have moved, without running on every build: cargo runs a build
/// script again on every build while a file it watches is missing, so only paths that exist are
/// watched. `HEAD` (always there) moves on a checkout and on a commit on a detached HEAD.
/// `logs/HEAD`, this worktree's own record of HEAD, grows on every commit, checkout and reset.
/// Only without it (reflogs off) the whole `refs/heads` folder is watched: it is shared by every
/// worktree of the repository, so a commit in any of them would build this crate again.
fn commit() {
    println!("cargo:rerun-if-env-changed=GEAR_COMP_GIT_COMMIT");
    let git = |args: &[&str]| {
        std::process::Command::new("git").args(args).output().ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).filter(|s| !s.is_empty())
    };
    let commit = std::env::var("GEAR_COMP_GIT_COMMIT").ok().filter(|c| !c.is_empty()).or_else(|| git(&["rev-parse", "--short=12", "HEAD"]));
    if let Some(c) = commit {
        println!("cargo:rustc-env=GEAR_COMP_GIT_COMMIT={c}");
    }
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    // (a relative path is the repository's own, from this crate's folder)
    let path = |p: &str| git(&["rev-parse", "--git-path", p]).map(PathBuf::from).map(|w| if w.is_absolute() { w } else { manifest.join(w) });
    let log = path("logs/HEAD").filter(|w| w.exists());
    let watched = [path("HEAD"), log.clone(), if log.is_none() { path("refs/heads") } else { None }];
    for w in watched.into_iter().flatten() {
        println!("cargo:rerun-if-changed={}", w.display());
    }
}
