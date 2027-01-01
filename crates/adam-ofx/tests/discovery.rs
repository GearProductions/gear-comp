//! Discovery through the real `gear-comp-ofx-host`: the test plug-ins (crate adam-ofx-testplugin, built
//! here) laid out as a bundle in a temporary folder, scanned, described, cached. One of them
//! crashes while it describes itself: the scan reports it and keeps the other one.

mod common;

use adam_ofx::scan::{scan, ScanOptions};
use common::plugin_dir;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

fn options(root: &Path) -> ScanOptions {
    ScanOptions {
        host_exe: PathBuf::from(env!("CARGO_BIN_EXE_gear-comp-ofx-host")),
        cache_file: Some(root.join("cache").join("ofx_plugins.json")),
        dirs: vec![root.join("plugins"), root.join("missing folder")],
        timeout: Duration::from_secs(30),
    }
}

#[test]
fn scan_describes_caches_and_survives_a_crash() {
    let (root, bin) = plugin_dir("main");
    let opts = options(&root);

    let r = scan(&opts);
    assert_eq!(r.binaries, 1);
    assert_eq!(r.from_cache, 0);
    assert!(r.notes.is_empty(), "{:?}", r.notes);
    assert_eq!(r.plugins.len(), 3, "the good plug-ins survive the crashing one: {r:?}");
    let ids: Vec<&str> = r.plugins.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(ids, vec!["fr.gearproductions.test.Gain", "fr.gearproductions.test.GainOffset", "fr.gearproductions.test.Blend"]);
    assert_eq!(r.plugins[2].context, "General");
    let blend_clips: Vec<&str> = r.plugins[2].clips.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(blend_clips, vec!["Output", "Source", "Other", "Mask"]);
    let g = &r.plugins[0];
    assert_eq!(g.id, "fr.gearproductions.test.Gain");
    assert_eq!((g.version_major, g.version_minor), (1, 2));
    assert_eq!(g.index, 0);
    assert_eq!(g.label, "Gain");
    assert_eq!(g.grouping, "Gear Test/Colour");
    assert_eq!(g.group_path(), vec!["Gear Test", "Colour"]);
    assert_eq!(g.contexts, vec!["Filter", "General"]);
    assert_eq!(g.context, "Filter");
    assert!(g.supports_tiles);
    assert_eq!(g.thread_safety, "FullySafe");
    assert_eq!(g.pixel_depths, vec!["Float"]);
    assert_eq!(g.gpu_render_flags.opengl, "false");
    assert_eq!(g.gpu_render_flags.cuda, "");
    assert!(g.bundle_path.ends_with("Test.ofx.bundle"), "{}", g.bundle_path);
    assert_eq!(Path::new(&g.binary_path), bin.as_path());
    // the Filter context's clips (the General one adds a mask)
    let clips: Vec<(&str, bool, bool)> = g.clips.iter().map(|c| (c.name.as_str(), c.optional, c.is_mask)).collect();
    assert_eq!(clips, vec![("Output", false, false), ("Source", false, false)]);
    assert_eq!(g.clips[1].components, vec!["RGBA", "Alpha"]);
    // parameters, in definition order
    let names: Vec<(&str, &str)> = g.params.iter().map(|p| (p.name.as_str(), p.kind.as_str())).collect();
    assert_eq!(names, vec![("gain", "Double"), ("tint", "RGBA"), ("mode", "Choice"), ("invert", "Boolean"), ("controls", "Group"), ("Main", "Page")]);
    let gain = &g.params[0];
    assert_eq!(gain.label, "Gain");
    assert_eq!(gain.hint, "Multiplies every channel.");
    assert_eq!(gain.default, serde_json::json!(1.0));
    assert_eq!(gain.min, serde_json::json!(0.0));
    assert_eq!(gain.max, serde_json::json!(10.0));
    assert_eq!(gain.display_max, serde_json::json!(4.0));
    assert_eq!(gain.parent, "controls");
    assert_eq!(gain.page, "Main");
    assert!(gain.animates);
    assert_eq!(g.params[1].default, serde_json::json!([1.0, 0.5, 0.25, 1.0]));
    assert_eq!(g.params[2].options, vec!["Multiply", "Divide"]);
    assert_eq!(g.params[2].default, serde_json::json!(1));
    assert_eq!(g.params[3].default, serde_json::json!(true));
    assert_eq!(g.params[4].default, serde_json::Value::Null);

    // the crashing plug-in: reported, with its index, as a failure of the binary
    assert_eq!(r.failures.len(), 1, "{:?}", r.failures);
    let f = &r.failures[0];
    assert_eq!(f.index, Some(1));
    assert_eq!(Path::new(&f.binary), bin.as_path());
    assert!(f.reason.contains("host process"), "{}", f.reason);

    // second scan: everything from the cache, the same answers, no host started
    let r2 = scan(&ScanOptions { host_exe: root.join("no host here"), ..opts.clone() });
    assert_eq!(r2.from_cache, 1);
    assert!(r2.notes.is_empty(), "{:?}", r2.notes);
    assert_eq!(r2.plugins, r.plugins);
    assert_eq!(r2.failures, r.failures);

    // the binary changes (its size here): described again
    let mut bytes = std::fs::read(&bin).unwrap();
    bytes.extend_from_slice(&[0u8; 16]);
    std::fs::write(&bin, bytes).unwrap();
    let r3 = scan(&opts);
    assert_eq!(r3.from_cache, 0);
    assert_eq!(r3.plugins.len(), 3);
    assert_eq!(r3.failures.len(), 1);

    let _ = std::fs::remove_dir_all(&root);
}

/// The host program alone: a binary that is not a plug-in fails with a reason and a non-zero
/// exit, and `--describe --index 0` gives the good plug-in.
#[test]
fn host_program_answers() {
    let (root, bin) = plugin_dir("host");
    let host = env!("CARGO_BIN_EXE_gear-comp-ofx-host");
    let out = Command::new(host).arg("--describe").arg(&bin).args(["--index", "0"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: Vec<adam_ofx::PluginDesc> = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v.len(), 1);
    assert_eq!(v[0].id, "fr.gearproductions.test.Gain");

    let out = Command::new(host).arg("--count").arg(&bin).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "4");

    let junk = root.join("junk.ofx");
    std::fs::write(&junk, b"not a library").unwrap();
    let out = Command::new(host).arg("--describe").arg(&junk).output().unwrap();
    assert!(!out.status.success());
    assert!(!out.stderr.is_empty());
    let _ = std::fs::remove_dir_all(&root);
}
