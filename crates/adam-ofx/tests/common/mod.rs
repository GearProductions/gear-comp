//! What the integration tests share: the test plug-in binary, built once, laid out as a bundle.

#![allow(dead_code)]

use adam_ofx::scan::ARCH_DIR;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// The test plug-in binary, built once (its own target folder: the outer build's is locked).
pub fn testplugin() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("adam-ofx-testplugin").join("Cargo.toml");
        let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("ofx-testplugin-target");
        let st = Command::new(env!("CARGO"))
            .args(["build", "--quiet", "--manifest-path"])
            .arg(&manifest)
            .arg("--target-dir")
            .arg(&target)
            .status()
            .expect("cargo runs");
        assert!(st.success(), "the test plug-in builds");
        let name = if cfg!(windows) {
            "adam_ofx_testplugin.dll"
        } else if cfg!(target_os = "macos") {
            "libadam_ofx_testplugin.dylib"
        } else {
            "libadam_ofx_testplugin.so"
        };
        let p = target.join("debug").join(name);
        assert!(p.is_file(), "{} built", p.display());
        p
    })
}

/// A plug-in folder with the test binary as `<root>/Studio/Test.ofx.bundle/Contents/<arch>/Test.ofx`
/// (one folder down: bundles are looked for in sub-folders).
pub fn plugin_dir(name: &str) -> (PathBuf, PathBuf) {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("ofx-scan-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let arch = root.join("plugins").join("Studio").join("Test.ofx.bundle").join("Contents").join(ARCH_DIR);
    std::fs::create_dir_all(&arch).unwrap();
    let bin = arch.join("Test.ofx");
    std::fs::copy(testplugin(), &bin).unwrap();
    (root, bin)
}
