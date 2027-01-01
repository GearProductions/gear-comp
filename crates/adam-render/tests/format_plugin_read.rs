//! A Read of a format plugin's clip, rendered by the engine on the processor (no graphics card):
//! the timeline takes the clip's frames, and the pixels are the plugin's, developed and brought
//! to ACEScg, at full resolution and at the reduced levels the viewer and proxies use.
//!
//! The test plugin is the crate adam-format-testplugin (built here); the numbers are its own.

use adam_engine::{format_plugins, NodeKind};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The test plugin's library, built in a target folder of its own (the outer build's is locked).
fn testplugin() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("adam-format-testplugin").join("Cargo.toml");
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("format-testplugin-good");
    let st = Command::new(env!("CARGO"))
        .args(["build", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target)
        .status()
        .expect("cargo runs");
    assert!(st.success(), "the test plugin builds");
    let lib = target.join("debug").join(adam_core::platform::library_file_name("adam_format_testplugin"));
    assert!(lib.is_file(), "{} built", lib.display());
    lib
}

/// The pixels of node `id` at `frame` and `level`: (width, height, RGBA rows from the top).
fn pixels(e: &mut adam_engine::Engine, id: usize, frame: i32, level: u32, dir: &Path) -> (usize, usize, Vec<f32>) {
    let file = dir.join(format!("f{frame}_l{level}.npy"));
    let args = serde_json::json!({ "id": id, "frame": frame, "level": level, "path": file.to_string_lossy(), "overwrite": true, "force": true });
    let r = adam_engine::agent_robust::export_pixels(e, &args).unwrap_or_else(|err| panic!("frame {frame} level {level}: {err}"));
    let a = adam_engine::npy::read(&file).unwrap();
    assert_eq!(a.shape, vec![r["height"].as_u64().unwrap() as usize, r["width"].as_u64().unwrap() as usize, 4]);
    (a.shape[1], a.shape[0], a.data)
}

#[test]
fn a_read_of_a_plugin_clip_renders_its_frames_at_every_level() {
    // (one test in this binary: the plugins are found once per process)
    std::env::set_var(format_plugins::ENV, testplugin());
    let (mut e, gpu) = match adam_render::headless_engine_on(Some(512), Some("cpu")) {
        Ok((e, _, gpu)) => (e, gpu),
        Err(err) => {
            eprintln!("skipped: {err}");
            return;
        }
    };
    assert!(gpu.contains("processor"), "{gpu}");
    eprintln!("on {gpu}");
    let dir = std::env::temp_dir().join(format!("adam_format_plugin_read_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("chart.tchart");
    std::fs::write(&file, b"x").unwrap();

    let (src, keep) = e.read_file(&file).unwrap();
    let read = e.graph.add("Read1", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    assert!(e.resolve_reads().is_empty());
    e.graph.rehash(&e.sources);
    assert_eq!(e.frame_range(), Some((1, 5)), "the timeline takes the clip's frames");
    assert_eq!(e.graph.size(read, &e.sources), (60, 44));

    let m = format_plugins::to_acescg("lin_rec709_scene").unwrap();
    for frame in [1, 4] {
        let v = [0.25 + 0.025 * (frame - 1) as f32, 0.5, 0.125];
        let want: [f32; 3] = std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2]);
        for level in [0u32, 1, 2] {
            let (w, h, px) = pixels(&mut e, read, frame, level, &dir);
            assert_eq!((w, h), (60usize.div_ceil(1 << level), 44usize.div_ceil(1 << level)), "level {level}");
            for (x, y) in [(0, 0), (w - 1, h - 1), (w / 2, h / 3)] {
                let o = (y * w + x) * 4;
                for c in 0..3 {
                    // (the engine's images are halves)
                    assert!((px[o + c] - want[c]).abs() < 1e-3, "frame {frame} level {level} ({x},{y}): {:?}, {want:?} expected", &px[o..o + 4]);
                }
                assert!((px[o + 3] - 1.0).abs() < 1e-6, "alpha, frame {frame} level {level} ({x},{y})");
            }
        }
    }
    assert!(e.frame_errors.is_empty(), "{:?}", e.frame_errors);

    // a numbered pattern of the plugin's files: the Read keeps the pattern and the timeline the
    // files' numbers (the clip of the first file, its frame 1 at that file's number)
    for n in [3, 4] {
        std::fs::write(dir.join(format!("take.{n:04}.tchart")), b"x").unwrap();
    }
    let (src, keep) = e.read_file(&dir.join("take.####.tchart")).unwrap();
    assert!(keep.ends_with("/take.####.tchart"), "{keep}");
    let take = e.graph.add("Read2", NodeKind::read(src, keep), vec![], [300.0, 0.0]);
    assert!(e.resolve_reads().is_empty());
    assert_eq!(e.read_range(take), Some((3, 7)));
    let v = [0.25 + 0.025, 0.5, 0.125];
    let want: [f32; 3] = std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2]);
    let (_, _, px) = pixels(&mut e, take, 4, 1, &dir);
    for c in 0..3 {
        assert!((px[c] - want[c]).abs() < 1e-3, "frame 4 is the clip's frame 2: {:?}, {want:?} expected", &px[..4]);
    }
    // one of those files: a clip of its own (5 frames from 2 files, not the series)
    let (_, keep) = e.read_file(&dir.join("take.0004.tchart")).unwrap();
    assert!(keep.ends_with("/take.0004.tchart"), "{keep}");
    // a series the clip of one file covers (5 files, 5 frames): any file stands for the pattern,
    // the timeline at its number
    for n in 21..=25 {
        std::fs::write(dir.join(format!("shot.{n:04}.tchart")), b"x").unwrap();
    }
    let (_, keep) = e.read_file(&dir.join("shot.0023.tchart")).unwrap();
    assert!(keep.ends_with("/shot.####.tchart"), "{keep}");
    assert_eq!(e.graph.frame, 23);
    // a Read given the pattern itself (a scene, an agent): the same frames
    let d = dir.to_string_lossy().replace('\\', "/");
    let typed = e.graph.add("Read3", NodeKind::read(0, format!("{d}/shot.####.tchart")), vec![], [600.0, 0.0]);
    assert!(e.resolve_reads().is_empty());
    assert_eq!(e.read_range(typed), Some((21, 25)));
    e.set_frame(25);
    assert!(e.missing_reads.is_empty() && e.frame_errors.is_empty(), "{:?} {:?}", e.missing_reads, e.frame_errors);
    assert!(e.read_file(&dir.join("absent.####.tchart")).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
